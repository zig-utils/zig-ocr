//! AdamW optimizer with decoupled weight decay, linear warmup + cosine LR decay,
//! global L2 gradient clipping, backbone freezing, and EMA (Exponential Moving Average) weights.
const std = @import("std");
const ParamSlice = @import("../model/Network.zig").ParamSlice;
const gemm = @import("../tensor/gemm.zig");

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
        // Ownership of params transfers on entry, including failed initialization.
        errdefer allocator.free(params);
        const m = try allocator.alloc([]f32, params.len);
        errdefer allocator.free(m);
        const v = try allocator.alloc([]f32, params.len);
        errdefer allocator.free(v);
        const ema: ?[][]f32 = if (cfg.ema_decay > 0.0) try allocator.alloc([]f32, params.len) else null;

        var initialized: usize = 0;
        errdefer {
            for (m[0..initialized]) |row| allocator.free(row);
            for (v[0..initialized]) |row| allocator.free(row);
            if (ema) |e| {
                for (e[0..initialized]) |row| allocator.free(row);
                allocator.free(e);
            }
        }
        for (params, 0..) |p, i| {
            m[i] = try allocator.alloc(f32, p.data.len);
            errdefer allocator.free(m[i]);
            @memset(m[i], 0.0);
            v[i] = try allocator.alloc(f32, p.data.len);
            errdefer allocator.free(v[i]);
            @memset(v[i], 0.0);
            if (ema) |e| e[i] = try allocator.dupe(f32, p.data);
            initialized += 1;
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
        const lr = self.currentLr();
        self.step_count += 1;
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

        const head = corrections(self.cfg, self.step_count);
        const backbone = corrections(self.cfg, @max(1, self.step_count -| self.cfg.freeze_backbone_steps));
        const Vec = gemm.Vec;
        const VL = gemm.VecLen;
        const scale_g_v: Vec = @splat(inv_batch * clip_scale);
        const b1_v: Vec = @splat(self.cfg.beta1);
        const om_b1_v: Vec = @splat(1.0 - self.cfg.beta1);
        const b2_v: Vec = @splat(self.cfg.beta2);
        const om_b2_v: Vec = @splat(1.0 - self.cfg.beta2);
        const lr_v: Vec = @splat(lr);
        const eps_v: Vec = @splat(self.cfg.eps);

        for (self.params, 0..) |p, pi| {
            if (freeze_backbone and !p.is_head) continue;
            const bc = if (p.is_head) head else backbone;
            const bc1 = bc[0];
            const bc2 = bc[1];
            const inv_bc1_v: Vec = @splat(1.0 / bc1);
            const inv_bc2_v: Vec = @splat(1.0 / bc2);
            const m_s = self.m[pi];
            const v_s = self.v[pi];
            const wd = if (p.decay) self.cfg.weight_decay else 0.0;
            const decay_mul_v: Vec = @splat(1.0 - lr * wd);

            var idx: usize = 0;
            while (idx + VL <= p.data.len) : (idx += VL) {
                const g_vec = @as(Vec, p.grad[idx..][0..VL].*) * scale_g_v;
                // Guard against non-finite gradients lane-wise via scalar fallback if needed.
                const finite_check = g_vec - g_vec;
                const ok_mask = finite_check == @as(Vec, @splat(0.0));
                if (@reduce(.And, ok_mask)) {
                    const m_new = b1_v * @as(Vec, m_s[idx..][0..VL].*) + om_b1_v * g_vec;
                    const v_new = b2_v * @as(Vec, v_s[idx..][0..VL].*) + om_b2_v * g_vec * g_vec;
                    m_s[idx..][0..VL].* = m_new;
                    v_s[idx..][0..VL].* = v_new;
                    const w_old: Vec = p.data[idx..][0..VL].*;
                    p.data[idx..][0..VL].* = w_old * decay_mul_v - lr_v * (m_new * inv_bc1_v) / (@sqrt(v_new * inv_bc2_v) + eps_v);
                } else {
                    for (idx..idx + VL) |k| {
                        const g = p.grad[k] * inv_batch * clip_scale;
                        if (!std.math.isFinite(g)) continue;
                        m_s[k] = self.cfg.beta1 * m_s[k] + (1.0 - self.cfg.beta1) * g;
                        v_s[k] = self.cfg.beta2 * v_s[k] + (1.0 - self.cfg.beta2) * g * g;
                        p.data[k] = p.data[k] * (1.0 - lr * wd) - lr * (m_s[k] / bc1) / (@sqrt(v_s[k] / bc2) + self.cfg.eps);
                    }
                }
            }
            while (idx < p.data.len) : (idx += 1) {
                const g = p.grad[idx] * inv_batch * clip_scale;
                if (!std.math.isFinite(g)) continue;
                m_s[idx] = self.cfg.beta1 * m_s[idx] + (1.0 - self.cfg.beta1) * g;
                v_s[idx] = self.cfg.beta2 * v_s[idx] + (1.0 - self.cfg.beta2) * g * g;
                p.data[idx] = p.data[idx] * (1.0 - lr * wd) - lr * (m_s[idx] / bc1) / (@sqrt(v_s[idx] / bc2) + self.cfg.eps);
            }

            if (self.ema) |ema_all| {
                const decay = self.cfg.ema_decay;
                const one_minus = 1.0 - decay;
                const dec_v: Vec = @splat(decay);
                const om_v: Vec = @splat(one_minus);
                const es = ema_all[pi];
                var ei: usize = 0;
                while (ei + VL <= p.data.len) : (ei += VL) {
                    es[ei..][0..VL].* = dec_v * @as(Vec, es[ei..][0..VL].*) + om_v * @as(Vec, p.data[ei..][0..VL].*);
                }
                while (ei < p.data.len) : (ei += 1) es[ei] = decay * es[ei] + one_minus * p.data[ei];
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

fn corrections(cfg: Config, steps: usize) [2]f32 {
    const t: f64 = @floatFromInt(steps);
    return .{ @floatCast(1.0 - std.math.pow(f64, cfg.beta1, t)), @floatCast(1.0 - std.math.pow(f64, cfg.beta2, t)) };
}

fn exerciseAdam(a: std.mem.Allocator) !void {
    var w: [2]f32 = @splat(1);
    var g: [2]f32 = @splat(1);
    const p = try a.alloc(ParamSlice, 2);
    for (p, 0..) |*param, i| param.* = .{ .data = w[i..][0..1], .grad = g[i..][0..1], .decay = false, .is_head = i == 1 };
    var opt = try AdamW.init(a, p, .{ .lr = 0.01, .warmup_steps = 10, .total_steps = 11, .ema_decay = 0.9, .freeze_backbone_steps = 9 });
    defer opt.deinit(a);
    try std.testing.expectApproxEqAbs(@as(f32, 0.001), opt.step(1), 1e-7);
    for (1..9) |_| _ = opt.step(1);
    try std.testing.expectEqual(@as(f32, 1), w[0]);
    try std.testing.expectEqual(@as(f32, 0.01), opt.step(1));
    try std.testing.expectApproxEqAbs(@as(f32, 0.99), w[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0002), opt.step(1), 1e-7);
}
test "AdamW warmup, independent backbone clock and allocation failures" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, exerciseAdam, .{});
}
