//! Unified executable CRNN / U-Net graph compiled from VGSL specs (Kraken & Tesseract).
//! Supports forward, cached forward + full analytical backward, parameter enumeration
//! (for AdamW & EMA), `--resize union` CTC head remapping, and `--freeze-backbone`.
const std = @import("std");
const Tensor = @import("../tensor/Tensor.zig").Tensor;
const Shape4 = @import("../tensor/Tensor.zig").Shape4;
const initXavierUniform = @import("../tensor/Tensor.zig").initXavierUniform;
const ops = @import("../tensor/ops.zig");
const rnn = @import("../tensor/rnn.zig");
const vgsl = @import("vgsl.zig");
const Codec = @import("codec.zig").Codec;
const ResizeMode = @import("codec.zig").ResizeMode;

pub const SegType = enum {
    bbox,
    baselines,
};

pub const InputNormMode = enum {
    kraken_invert, // [0, 1] then max(x) - x (Kraken .safetensors & .mlmodel)
    tesseract_signed, // (x / 127.5) - 1.0 (Tesseract .traineddata)
};

pub const Layer = union(enum) {
    conv2d: struct {
        name: []u8,
        spec: ops.Conv2dSpec,
        transposed: bool,
        weight: []f32,
        bias: []f32,
        dweight: []f32,
        dbias: []f32,
    },
    maxpool: struct {
        name: []u8,
        kh: usize,
        kw: usize,
        sy: usize,
        sx: usize,
    },
    groupnorm: struct {
        name: []u8,
        num_groups: usize,
        gamma: []f32,
        beta: []f32,
        dgamma: []f32,
        dbeta: []f32,
    },
    dropout: struct {
        name: []u8,
        p: f32,
        dim: u8,
    },
    lstm: struct {
        name: []u8,
        dir: rnn.Direction,
        axis: rnn.Axis,
        summarize: bool,
        fwd: rnn.LstmWeights,
        bwd: ?rnn.LstmWeights,
        dfwd: rnn.LstmWeights,
        dbwd: ?rnn.LstmWeights,
    },
    reshape: struct {
        name: []u8,
        /// Flattens height `H` into channels `C` -> `[N, C*H, 1, W]` (Kraken `S1(1x0)1,3`).
        collapse_height_to_channels: bool,
    },
    linear: struct {
        name: []u8,
        in_c: usize,
        out_c: usize,
        weight: []f32, // [out_c, in_c]
        bias: []f32, // [out_c]
        dweight: []f32,
        dbias: []f32,
        is_ctc_head: bool,
        weight_q8: ?@import("../tensor/Tensor.zig").QuantInt8Matrix = null,
    },

    pub fn name(self: Layer) []const u8 {
        return switch (self) {
            inline else => |l| l.name,
        };
    }

    pub fn deinit(self: *Layer, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .conv2d => |*l| {
                allocator.free(l.name);
                allocator.free(l.weight);
                allocator.free(l.bias);
                allocator.free(l.dweight);
                allocator.free(l.dbias);
            },
            .maxpool => |*l| allocator.free(l.name),
            .groupnorm => |*l| {
                allocator.free(l.name);
                allocator.free(l.gamma);
                allocator.free(l.beta);
                allocator.free(l.dgamma);
                allocator.free(l.dbeta);
            },
            .dropout => |*l| allocator.free(l.name),
            .lstm => |*l| {
                allocator.free(l.name);
                l.fwd.deinit(allocator);
                l.dfwd.deinit(allocator);
                if (l.bwd) |b| b.deinit(allocator);
                if (l.dbwd) |db| db.deinit(allocator);
            },
            .reshape => |*l| allocator.free(l.name),
            .linear => |*l| {
                allocator.free(l.name);
                allocator.free(l.weight);
                allocator.free(l.bias);
                allocator.free(l.dweight);
                allocator.free(l.dbias);
                if (l.weight_q8) |q| q.deinit(allocator);
            },
        }
    }
};

pub const LayerActivationCache = union(enum) {
    none,
    conv2d: struct { x: Tensor, y: Tensor },
    maxpool: struct { in_shape: Shape4, indices: []usize },
    groupnorm: ops.GroupNormCache,
    dropout: struct { mask: []f32 },
    lstm: struct { in_shape: Shape4, cache: rnn.RnnCache },
    reshape: Shape4,
    linear: Tensor, // input x

    pub fn deinit(self: *LayerActivationCache, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .none, .reshape => {},
            .conv2d => |*c| {
                c.x.deinit(allocator);
                c.y.deinit(allocator);
            },
            .maxpool => |*c| allocator.free(c.indices),
            .groupnorm => |*c| c.deinit(allocator),
            .dropout => |*c| allocator.free(c.mask),
            .lstm => |*c| c.cache.deinit(allocator),
            .linear => |*x| x.deinit(allocator),
        }
    }
};

pub const ForwardCache = struct {
    items: []LayerActivationCache,

    pub fn deinit(self: ForwardCache, allocator: std.mem.Allocator) void {
        for (self.items) |*item| item.deinit(allocator);
        allocator.free(self.items);
    }
};

pub const ParamSlice = struct {
    data: []f32,
    grad: []f32,
    is_head: bool,
    decay: bool, // false for biases & GroupNorm gamma/beta
};

pub const Network = struct {
    vgsl_spec: []u8,
    input_height: usize,
    input_width: usize,
    input_channels: usize,
    seg_type: SegType = .bbox,
    one_channel_mode: u8 = 'L', // 'L' grayscale or '1' binary
    pad: usize = 16,
    norm_mode: InputNormMode = .kraken_invert,
    codec: Codec,
    layers: []Layer,

    pub fn initFromVgsl(allocator: std.mem.Allocator, spec_str: []const u8, codec: Codec, seed: u64) !Network {
        const parsed = try vgsl.parse(allocator, spec_str);
        defer parsed.deinit(allocator);

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        var layers: std.ArrayList(Layer) = .empty;
        errdefer {
            for (layers.items) |*l| l.deinit(allocator);
            layers.deinit(allocator);
        }

        // Track tensor channels & height as we compile layers sequentially.
        var cur_c: usize = if (parsed.height == 1 and parsed.channels > 3) parsed.channels else parsed.channels;
        var cur_h: usize = if (parsed.height == 0) 48 else parsed.height;

        for (parsed.layers) |ls| {
            switch (ls) {
                .conv2d => |c| {
                    const spec = ops.Conv2dSpec{
                        .in_c = cur_c,
                        .out_c = c.out_c,
                        .kh = c.kh,
                        .kw = c.kw,
                        .sy = c.sy,
                        .sx = c.sx,
                        .dy = c.dy,
                        .dx = c.dx,
                        .same_pad = true,
                        .act = c.act,
                    };
                    const wlen = c.out_c * cur_c * c.kh * c.kw;
                    const weight = try allocator.alloc(f32, wlen);
                    initXavierUniform(rng, weight, cur_c * c.kh * c.kw, c.out_c * c.kh * c.kw);
                    const bias = try allocator.alloc(f32, c.out_c);
                    @memset(bias, 0.0);
                    const dweight = try allocator.alloc(f32, wlen);
                    @memset(dweight, 0.0);
                    const dbias = try allocator.alloc(f32, c.out_c);
                    @memset(dbias, 0.0);

                    try layers.append(allocator, .{ .conv2d = .{
                        .name = try allocator.dupe(u8, c.name),
                        .spec = spec,
                        .transposed = c.transposed,
                        .weight = weight,
                        .bias = bias,
                        .dweight = dweight,
                        .dbias = dbias,
                    } });
                    cur_c = c.out_c;
                    cur_h = if (c.transposed) cur_h * c.sy else (cur_h + c.sy - 1) / c.sy;
                },
                .maxpool => |m| {
                    try layers.append(allocator, .{ .maxpool = .{
                        .name = try allocator.dupe(u8, m.name),
                        .kh = m.kh,
                        .kw = m.kw,
                        .sy = m.sy,
                        .sx = m.sx,
                    } });
                    cur_h = @max(1, if (cur_h >= m.kh) (cur_h - m.kh) / m.sy + 1 else 1);
                },
                .groupnorm => |g| {
                    const gamma = try allocator.alloc(f32, cur_c);
                    @memset(gamma, 1.0);
                    const beta = try allocator.alloc(f32, cur_c);
                    @memset(beta, 0.0);
                    const dgamma = try allocator.alloc(f32, cur_c);
                    @memset(dgamma, 0.0);
                    const dbeta = try allocator.alloc(f32, cur_c);
                    @memset(dbeta, 0.0);
                    try layers.append(allocator, .{ .groupnorm = .{
                        .name = try allocator.dupe(u8, g.name),
                        .num_groups = g.num_groups,
                        .gamma = gamma,
                        .beta = beta,
                        .dgamma = dgamma,
                        .dbeta = dbeta,
                    } });
                },
                .dropout => |d| {
                    try layers.append(allocator, .{ .dropout = .{
                        .name = try allocator.dupe(u8, d.name),
                        .p = d.p,
                        .dim = d.dim,
                    } });
                },
                .reshape => |r| {
                    try layers.append(allocator, .{ .reshape = .{
                        .name = try allocator.dupe(u8, r.name),
                        .collapse_height_to_channels = true,
                    } });
                    cur_c = cur_c * cur_h;
                    cur_h = 1;
                },
                .lstm => |l| {
                    var fwd = try rnn.LstmWeights.init(allocator, cur_c, l.hidden);
                    initXavierUniform(rng, fwd.w_ih, cur_c, l.hidden);
                    initXavierUniform(rng, fwd.w_hh, l.hidden, l.hidden);
                    @memset(fwd.b_ih, 0.0);
                    @memset(fwd.b_hh, 0.0);
                    // Initialize forget-gate bias to +1.0 (Jozefowicz et al. — huge convergence win!)
                    @memset(fwd.b_hh[l.hidden .. 2 * l.hidden], 1.0);
                    var dfwd = try rnn.LstmWeights.init(allocator, cur_c, l.hidden);
                    dfwd.zero();

                    var bwd: ?rnn.LstmWeights = null;
                    var dbwd: ?rnn.LstmWeights = null;
                    if (l.dir == .bidirectional) {
                        var bw = try rnn.LstmWeights.init(allocator, cur_c, l.hidden);
                        initXavierUniform(rng, bw.w_ih, cur_c, l.hidden);
                        initXavierUniform(rng, bw.w_hh, l.hidden, l.hidden);
                        @memset(bw.b_ih, 0.0);
                        @memset(bw.b_hh, 0.0);
                        @memset(bw.b_hh[l.hidden .. 2 * l.hidden], 1.0);
                        bwd = bw;
                        var dbw = try rnn.LstmWeights.init(allocator, cur_c, l.hidden);
                        dbw.zero();
                        dbwd = dbw;
                    }

                    try layers.append(allocator, .{ .lstm = .{
                        .name = try allocator.dupe(u8, l.name),
                        .dir = l.dir,
                        .axis = l.axis,
                        .summarize = l.summarize,
                        .fwd = fwd,
                        .bwd = bwd,
                        .dfwd = dfwd,
                        .dbwd = dbwd,
                    } });
                    cur_c = if (l.dir == .bidirectional) 2 * l.hidden else l.hidden;
                    if (l.axis == .y and l.summarize) cur_h = 1;
                },
                .output => |o| {
                    const out_c = if (o.classes > 1) o.classes else @max(2, codec.numClasses());
                    const weight = try allocator.alloc(f32, out_c * cur_c);
                    initXavierUniform(rng, weight, cur_c, out_c);
                    const bias = try allocator.alloc(f32, out_c);
                    @memset(bias, 0.0);
                    const dweight = try allocator.alloc(f32, out_c * cur_c);
                    @memset(dweight, 0.0);
                    const dbias = try allocator.alloc(f32, out_c);
                    @memset(dbias, 0.0);

                    try layers.append(allocator, .{ .linear = .{
                        .name = try allocator.dupe(u8, o.name),
                        .in_c = cur_c,
                        .out_c = out_c,
                        .weight = weight,
                        .bias = bias,
                        .dweight = dweight,
                        .dbias = dbias,
                        .is_ctc_head = (o.dim == 1 and o.kind == 'c'),
                    } });
                    cur_c = out_c;
                },
            }
        }

        return .{
            .vgsl_spec = try allocator.dupe(u8, spec_str),
            .input_height = parsed.height,
            .input_width = parsed.width,
            .input_channels = parsed.channels,
            .codec = codec,
            .layers = try layers.toOwnedSlice(allocator),
        };
    }

    pub fn deinit(self: *Network, allocator: std.mem.Allocator) void {
        allocator.free(self.vgsl_spec);
        self.codec.deinit(allocator);
        for (self.layers) |*l| l.deinit(allocator);
        allocator.free(self.layers);
    }

    /// Total number of trainable float parameters.
    pub fn paramCount(self: Network) usize {
        var total: usize = 0;
        for (self.layers) |l| {
            switch (l) {
                .conv2d => |c| total += c.weight.len + c.bias.len,
                .groupnorm => |g| total += g.gamma.len + g.beta.len,
                .lstm => |r| {
                    total += r.fwd.w_ih.len + r.fwd.w_hh.len + r.fwd.b_ih.len + r.fwd.b_hh.len;
                    if (r.bwd) |b| total += b.w_ih.len + b.w_hh.len + b.b_ih.len + b.b_hh.len;
                },
                .linear => |lin| total += lin.weight.len + lin.bias.len,
                else => {},
            }
        }
        return total;
    }

    /// Enumerate all trainable parameter tensors & gradient buffers (for AdamW & EMA).
    pub fn collectParams(self: *Network, allocator: std.mem.Allocator) ![]ParamSlice {
        var list: std.ArrayList(ParamSlice) = .empty;
        errdefer list.deinit(allocator);
        for (self.layers) |*l| {
            switch (l.*) {
                .conv2d => |*c| {
                    try list.append(allocator, .{ .data = c.weight, .grad = c.dweight, .is_head = false, .decay = true });
                    try list.append(allocator, .{ .data = c.bias, .grad = c.dbias, .is_head = false, .decay = false });
                },
                .groupnorm => |*g| {
                    try list.append(allocator, .{ .data = g.gamma, .grad = g.dgamma, .is_head = false, .decay = false });
                    try list.append(allocator, .{ .data = g.beta, .grad = g.dbeta, .is_head = false, .decay = false });
                },
                .lstm => |*r| {
                    try list.append(allocator, .{ .data = r.fwd.w_ih, .grad = r.dfwd.w_ih, .is_head = false, .decay = true });
                    try list.append(allocator, .{ .data = r.fwd.w_hh, .grad = r.dfwd.w_hh, .is_head = false, .decay = true });
                    try list.append(allocator, .{ .data = r.fwd.b_ih, .grad = r.dfwd.b_ih, .is_head = false, .decay = false });
                    try list.append(allocator, .{ .data = r.fwd.b_hh, .grad = r.dfwd.b_hh, .is_head = false, .decay = false });
                    if (r.bwd) |*b| {
                        const db = &r.dbwd.?;
                        try list.append(allocator, .{ .data = b.w_ih, .grad = db.w_ih, .is_head = false, .decay = true });
                        try list.append(allocator, .{ .data = b.w_hh, .grad = db.w_hh, .is_head = false, .decay = true });
                        try list.append(allocator, .{ .data = b.b_ih, .grad = db.b_ih, .is_head = false, .decay = false });
                        try list.append(allocator, .{ .data = b.b_hh, .grad = db.b_hh, .is_head = false, .decay = false });
                    }
                },
                .linear => |*lin| {
                    try list.append(allocator, .{ .data = lin.weight, .grad = lin.dweight, .is_head = lin.is_ctc_head, .decay = true });
                    try list.append(allocator, .{ .data = lin.bias, .grad = lin.dbias, .is_head = lin.is_ctc_head, .decay = false });
                },
                else => {},
            }
        }
        return try list.toOwnedSlice(allocator);
    }

    pub fn zeroGrads(self: *Network) void {
        for (self.layers) |*l| {
            switch (l.*) {
                .conv2d => |*c| {
                    @memset(c.dweight, 0.0);
                    @memset(c.dbias, 0.0);
                },
                .groupnorm => |*g| {
                    @memset(g.dgamma, 0.0);
                    @memset(g.dbeta, 0.0);
                },
                .lstm => |*r| {
                    r.dfwd.zero();
                    if (r.dbwd) |*db| db.zero();
                },
                .linear => |*lin| {
                    @memset(lin.dweight, 0.0);
                    @memset(lin.dbias, 0.0);
                },
                else => {},
            }
        }
    }

    /// Transfer learning: resize the final CTC linear head (`--resize union|both|new`),
    /// preserving exact pretrained weights for shared characters and Xavier-initializing new ones!
    pub fn resizeOutputHead(self: *Network, allocator: std.mem.Allocator, target_codec: Codec, mode: ResizeMode, seed: u64) !void {
        const res = try self.codec.resize(allocator, target_codec, mode);
        defer allocator.free(res.old_for_new);

        self.codec.deinit(allocator);
        self.codec = res.codec;

        const new_classes = self.codec.numClasses();
        if (self.layers.len == 0) return;
        const last = &self.layers[self.layers.len - 1];
        if (last.* != .linear) return;

        const lin = &last.linear;
        const in_c = lin.in_c;
        const new_w = try allocator.alloc(f32, new_classes * in_c);
        const new_b = try allocator.alloc(f32, new_classes);
        const new_dw = try allocator.alloc(f32, new_classes * in_c);
        const new_db = try allocator.alloc(f32, new_classes);
        @memset(new_dw, 0.0);
        @memset(new_db, 0.0);

        var prng = std.Random.DefaultPrng.init(seed);
        initXavierUniform(prng.random(), new_w, in_c, new_classes);
        @memset(new_b, 0.0);

        for (res.old_for_new, 0..) |maybe_old, new_id| {
            if (maybe_old) |old_id| {
                if (old_id < lin.out_c) {
                    @memcpy(new_w[new_id * in_c .. (new_id + 1) * in_c], lin.weight[old_id * in_c .. (old_id + 1) * in_c]);
                    new_b[new_id] = lin.bias[old_id];
                }
            }
        }

        allocator.free(lin.weight);
        allocator.free(lin.bias);
        allocator.free(lin.dweight);
        allocator.free(lin.dbias);
        if (lin.weight_q8) |q| {
            q.deinit(allocator);
            lin.weight_q8 = null;
        }
        lin.weight = new_w;
        lin.bias = new_b;
        lin.dweight = new_dw;
        lin.dbias = new_db;
        lin.out_c = new_classes;

        // Update trailing `O1c<N>` in vgsl_spec string so saved checkpoints stay self-consistent.
        if (std.mem.lastIndexOf(u8, self.vgsl_spec, "O1c")) |pos| {
            const updated = try std.fmt.allocPrint(allocator, "{s}O1c{d}]", .{ self.vgsl_spec[0..pos], new_classes });
            allocator.free(self.vgsl_spec);
            self.vgsl_spec = updated;
        }
    }

    /// Post-training per-row symmetric INT8 quantization of all LSTM and Linear layers
    /// for 4x smaller memory footprint and faster SIMD dot-product inference!
    pub fn quantizeInt8(self: *Network, allocator: std.mem.Allocator) !void {
        const Q = @import("../tensor/Tensor.zig").QuantInt8Matrix;
        for (self.layers) |*l| {
            switch (l.*) {
                .lstm => |*r| {
                    try r.fwd.quantizeInt8(allocator);
                    if (r.bwd) |*b| try b.quantizeInt8(allocator);
                },
                .linear => |*lin| {
                    if (lin.weight_q8) |q| q.deinit(allocator);
                    lin.weight_q8 = try Q.quantizeFromF32(allocator, lin.weight, lin.out_c, lin.in_c);
                },
                else => {},
            }
        }
    }

    pub fn isQuantized(self: Network) bool {
        for (self.layers) |l| {
            switch (l) {
                .lstm => |r| if (r.fwd.w_hh_q8 != null) return true,
                .linear => |lin| if (lin.weight_q8 != null) return true,
                else => {},
            }
        }
        return false;
    }

    /// Forward pass returning raw output logits `[N, C_out, H_out, W_out]`.
    /// When `train_rng != null`, applies dropout & stores activations for exact `backward()`.
    pub fn forward(
        self: *const Network,
        allocator: std.mem.Allocator,
        input: Tensor,
        train_rng: ?std.Random,
    ) !struct { logits: Tensor, cache: ?ForwardCache } {
        const training = train_rng != null;
        var cur = try input.clone(allocator);
        errdefer cur.deinit(allocator);

        var caches: ?[]LayerActivationCache = null;
        if (training) {
            caches = try allocator.alloc(LayerActivationCache, self.layers.len);
            for (caches.?) |*c| c.* = .none;
        }
        errdefer if (caches) |cs| {
            for (cs) |*c| c.deinit(allocator);
            allocator.free(cs);
        };

        for (self.layers, 0..) |layer, li| {
            switch (layer) {
                .conv2d => |c| {
                    const next = if (c.transposed)
                        try ops.convTranspose2dForward(allocator, cur, c.weight, c.bias, c.spec)
                    else
                        try ops.conv2dForward(allocator, cur, c.weight, c.bias, c.spec);
                    if (training) {
                        caches.?[li] = .{ .conv2d = .{ .x = cur, .y = try next.clone(allocator) } };
                    } else {
                        cur.deinit(allocator);
                    }
                    cur = next;
                },
                .maxpool => |m| {
                    const in_shape = cur.shape;
                    const res = try ops.maxPool2dForward(allocator, cur, m.kh, m.kw, m.sy, m.sx, training);
                    cur.deinit(allocator);
                    if (training) {
                        caches.?[li] = .{ .maxpool = .{ .in_shape = in_shape, .indices = res.indices.? } };
                    }
                    cur = res.out;
                },
                .groupnorm => |g| {
                    const res = try ops.groupNormForward(allocator, cur, g.gamma, g.beta, g.num_groups, 1e-5, training);
                    cur.deinit(allocator);
                    if (training) {
                        caches.?[li] = .{ .groupnorm = res.cache.? };
                    }
                    cur = res.out;
                },
                .dropout => |d| {
                    if (training and d.p > 0.0 and d.p < 1.0) {
                        const mask = try allocator.alloc(f32, cur.data.len);
                        const scale = 1.0 / (1.0 - d.p);
                        const rng = train_rng.?;
                        for (cur.data, 0..) |*v, i| {
                            const keep: f32 = if (rng.float(f32) >= d.p) scale else 0.0;
                            mask[i] = keep;
                            v.* *= keep;
                        }
                        caches.?[li] = .{ .dropout = .{ .mask = mask } };
                    }
                },
                .reshape => {
                    const orig_shape = cur.shape;
                    if (training) caches.?[li] = .{ .reshape = orig_shape };
                    // Collapse H into C: [N, C, H, W] -> [N, C*H, 1, W] (zero-copy!).
                    cur.shape = .{ .n = orig_shape.n, .c = orig_shape.c * orig_shape.h, .h = 1, .w = orig_shape.w };
                },
                .lstm => |r| {
                    const in_shape = cur.shape;
                    const res = try rnn.vgslLstmForward(allocator, cur, r.fwd, r.bwd, r.dir, r.axis, r.summarize, training);
                    cur.deinit(allocator);
                    if (training) {
                        caches.?[li] = .{ .lstm = .{ .in_shape = in_shape, .cache = res.cache.? } };
                    }
                    cur = res.out;
                },
                .linear => |lin| {
                    const next = if (!training and lin.weight_q8 != null)
                        try ops.linearChannelForwardInt8(allocator, cur, lin.weight_q8.?, lin.bias, lin.out_c)
                    else
                        try ops.linearChannelForward(allocator, cur, lin.weight, lin.bias, lin.out_c);
                    if (training) {
                        caches.?[li] = .{ .linear = cur };
                    } else {
                        cur.deinit(allocator);
                    }
                    cur = next;
                },
            }
        }

        return .{
            .logits = cur,
            .cache = if (caches) |cs| .{ .items = cs } else null,
        };
    }

    /// Full reverse-mode backpropagation through the entire network.
    pub fn backward(self: *Network, allocator: std.mem.Allocator, dlogits: Tensor, cache: ForwardCache) !Tensor {
        var grad = try dlogits.clone(allocator);
        errdefer grad.deinit(allocator);

        var li: usize = self.layers.len;
        while (li > 0) {
            li -= 1;
            switch (self.layers[li]) {
                .linear => |*lin| {
                    const x = cache.items[li].linear;
                    const dx = try ops.linearChannelBackward(allocator, x, grad, lin.weight, lin.dweight, lin.dbias);
                    grad.deinit(allocator);
                    grad = dx;
                },
                .lstm => |*r| {
                    const lc = cache.items[li].lstm;
                    const dx = try rnn.vgslLstmBackward(
                        allocator,
                        lc.in_shape,
                        grad,
                        r.fwd,
                        r.bwd,
                        r.dir,
                        r.axis,
                        r.summarize,
                        lc.cache,
                        &r.dfwd,
                        if (r.dbwd != null) &r.dbwd.? else null,
                    );
                    grad.deinit(allocator);
                    grad = dx;
                },
                .reshape => {
                    grad.shape = cache.items[li].reshape;
                },
                .dropout => {
                    if (cache.items[li] == .dropout) {
                        const mask = cache.items[li].dropout.mask;
                        for (grad.data, mask) |*g, m| g.* *= m;
                    }
                },
                .groupnorm => |*g| {
                    const dx = try ops.groupNormBackward(allocator, grad, g.gamma, g.num_groups, cache.items[li].groupnorm, g.dgamma, g.dbeta);
                    grad.deinit(allocator);
                    grad = dx;
                },
                .maxpool => {
                    const mc = cache.items[li].maxpool;
                    const dx = try ops.maxPool2dBackward(allocator, mc.in_shape, grad, mc.indices);
                    grad.deinit(allocator);
                    grad = dx;
                },
                .conv2d => |*c| {
                    const cc = cache.items[li].conv2d;
                    const dx = try ops.conv2dBackward(allocator, cc.x, cc.y, grad, c.weight, c.spec, c.dweight, c.dbias);
                    grad.deinit(allocator);
                    grad = dx;
                },
            }
        }
        return grad;
    }
};

test "Network full CRNN forward + analytical backward matches finite differences" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromCorpus(a, &.{"abc"}, .nfc);
    var net = try Network.initFromVgsl(a, "[1,8,0,1 Cr3,3,4 Mp2,2 Gn2 S1(1x0)1,3 Lbx4 O1c4]", codec, 42);
    defer net.deinit(a);

    var prng = std.Random.DefaultPrng.init(99);
    const rng = prng.random();
    var x = try Tensor.init(a, .{ .n = 1, .c = 1, .h = 8, .w = 10 });
    defer x.deinit(a);
    for (x.data) |*v| v.* = rng.float(f32);

    net.zeroGrads();
    const fwd = try net.forward(a, x, rng);
    defer fwd.logits.deinit(a);
    defer fwd.cache.?.deinit(a);

    var dlogits = try Tensor.init(a, fwd.logits.shape);
    defer dlogits.deinit(a);
    for (dlogits.data) |*v| v.* = rng.float(f32) - 0.5;

    const dx = try net.backward(a, dlogits, fwd.cache.?);
    defer dx.deinit(a);

    // Check first Conv2d weight gradient end-to-end through Conv2d -> MaxPool -> GroupNorm -> Reshape -> BiLSTM -> Linear!
    const eps: f32 = 1e-3;
    const conv = &net.layers[0].conv2d;
    for (0..3) |wi| {
        const orig = conv.weight[wi];
        conv.weight[wi] = orig + eps;
        const fp = try net.forward(a, x, null);
        defer fp.logits.deinit(a);
        conv.weight[wi] = orig - eps;
        const fm = try net.forward(a, x, null);
        defer fm.logits.deinit(a);
        conv.weight[wi] = orig;

        var lp: f32 = 0;
        var lm: f32 = 0;
        for (fp.logits.data, fm.logits.data, dlogits.data) |vp, vm, g| {
            lp += vp * g;
            lm += vm * g;
        }
        try std.testing.expectApproxEqAbs((lp - lm) / (2.0 * eps), conv.dweight[wi], 5e-3);
    }
}
