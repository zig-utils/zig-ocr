//! AdamW optimizer with decoupled weight decay, linear warmup + cosine LR decay,
//! global L2 gradient clipping, backbone freezing, and EMA (Exponential Moving Average) weights.
const std = @import("std");
const ParamSlice = @import("../model/Network.zig").ParamSlice;

pub const Schedule = enum {
    cosine,
    constant,
};

pub const Config = struct {
    lr: f32 = 0.0005,
    weight_decay: f32 = 0.0001,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    eps: f32 = 1e-8,
    grad_clip: f32 = 5.0,
    warmup_steps: usize = 25,
    total_steps: usize = 1000,
    schedule: Schedule = .cosine,
    ema_decay: f32 = 0.0, // 0 = disabled, e.g. 0.995..0.999 for smoother HTR convergence
    freeze_backbone_steps: usize = 0,
};

pub const AdamW = struct {
    cfg: Config,
    params: []ParamSlice,
    m: [][]f32,
    v: [][]f32,
    ema: ?[][]f32,
    step_count: usize = 0,

    pub fn init(allocator: std.mem.Allocator, params: []ParamSlice, cfg: Config) !AdamW {
        const m = try allocator.alloc([]f32, params.len);
        errdefer allocator.free(m);
        const v = try allocator.alloc([]f32, params.len);
        errdefer allocator.free(v);
        const ema: ?[][]f32 = if (cfg.ema_decay > 0.0) try allocator.alloc([]f32, params.len) else null;

        for (params, 0..) |p, i| {
            m[i] = try allocator.alloc(f32, p.data.len);
            @memset(m[i], 0.0);
            v[i] = try allocator.alloc(f32, p.data.len);
            @memset(v[i], 0.0);
            if (ema) |e| e[i] = try allocator.dupe(f32, p.data);
        }
        return .{ .cfg = cfg, .params = params, .m = m, .v = v, .ema = ema };
    }

    pub fn deinit(self: *AdamW, allocator: std.mem.Allocator) void {
        for (self.m) |s| allocator.free(s);
        for (self.v) |s| allocator.free(s);
        allocator.free(self.m);
        allocator.free(self.v);
        if (self.ema) |e| {
            for (e) |s| allocator.free(s);
            allocator.free(e);
        }
        allocator.free(self.params);
    }

    pub fn currentLr(self: AdamW) f32 {
        const step_idx = self.step_count + 1;
        if (self.cfg.warmup_steps > 0 and step_idx <= self.cfg.warmup_steps) {
            return self.cfg.lr * (@as(f32, @floatFromInt(step_idx)) / @as(f32, @floatFromInt(self.cfg.warmup_steps)));
        }
        if (self.cfg.schedule == .constant or self.cfg.total_steps <= self.cfg.warmup_steps) {
            return self.cfg.lr;
        }
        const progress = std.math.clamp(
            @as(f64, @floatFromInt(step_idx - self.cfg.warmup_steps)) / @as(f64, @floatFromInt(@max(1, self.cfg.total_steps - self.cfg.warmup_steps))),
            0.0,
            1.0,
        );
        const cos_mult: f32 = @floatCast(0.5 * (1.0 + @cos(std.math.pi * progress)));
        return self.cfg.lr * (@max(0.02, cos_mult));
    }

    /// Perform one AdamW parameter update (scaling accumulated gradients by `inv_batch`).
    pub fn step(self: *AdamW, inv_batch: f32) f32 {
        self.step_count += 1;
        const lr = self.currentLr();
        const freeze_backbone = self.step_count <= self.cfg.freeze_backbone_steps;

        // 1. Global L2 norm for gradient clipping.
        var norm_sq: f64 = 0.0;
        for (self.params) |p| {
            if (freeze_backbone and !p.is_head) continue;
            for (p.grad) |g| {
                const sg = @as(f64, g) * @as(f64, inv_batch);
                norm_sq += sg * sg;
            }
        }
        const grad_norm: f32 = @floatCast(@sqrt(norm_sq));
        const clip_scale: f32 = if (self.cfg.grad_clip > 0.0 and grad_norm > self.cfg.grad_clip)
            self.cfg.grad_clip / (grad_norm + 1e-6)
        else
            1.0;

        const t_f: f64 = @floatFromInt(self.step_count);
        const bc1: f32 = @floatCast(1.0 - std.math.pow(f64, self.cfg.beta1, t_f));
        const bc2: f32 = @floatCast(1.0 - std.math.pow(f64, self.cfg.beta2, t_f));

        for (self.params, 0..) |p, pi| {
            if (freeze_backbone and !p.is_head) continue;
            const m_s = self.m[pi];
            const v_s = self.v[pi];
            const wd = if (p.decay) self.cfg.weight_decay else 0.0;

            for (p.data, p.grad, m_s, v_s) |*w, g_raw, *m_v, *v_v| {
                const g = g_raw * inv_batch * clip_scale;
                if (!std.math.isFinite(g)) continue;
                m_v.* = self.cfg.beta1 * m_v.* + (1.0 - self.cfg.beta1) * g;
                v_v.* = self.cfg.beta2 * v_v.* + (1.0 - self.cfg.beta2) * g * g;
                const m_hat = m_v.* / bc1;
                const v_hat = v_v.* / bc2;
                // Decoupled AdamW decay + adaptive step
                w.* = w.* * (1.0 - lr * wd) - lr * m_hat / (@sqrt(v_hat) + self.cfg.eps);
            }

            if (self.ema) |ema_all| {
                const decay = self.cfg.ema_decay;
                const one_minus = 1.0 - decay;
                for (ema_all[pi], p.data) |*ew, w| {
                    ew.* = decay * ew.* + one_minus * w;
                }
            }
        }
        return lr;
    }

    /// Swap live weights with EMA shadow weights (for validation / saving best EMA checkpoint).
    pub fn swapEma(self: *AdamW) void {
        const ema_all = self.ema orelse return;
        for (self.params, 0..) |p, pi| {
            for (p.data, ema_all[pi]) |*w, *ew| std.mem.swap(f32, w, ew);
        }
    }
};
