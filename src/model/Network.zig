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
    tesseract_signed, // line-adaptive signed contrast (Tesseract .traineddata)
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
        dfwd: ?rnn.LstmWeights = null,
        dbwd: ?rnn.LstmWeights = null,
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
                if (l.dweight.len > 0) allocator.free(l.dweight);
                if (l.dbias.len > 0) allocator.free(l.dbias);
            },
            .maxpool => |*l| allocator.free(l.name),
            .groupnorm => |*l| {
                allocator.free(l.name);
                allocator.free(l.gamma);
                allocator.free(l.beta);
                if (l.dgamma.len > 0) allocator.free(l.dgamma);
                if (l.dbeta.len > 0) allocator.free(l.dbeta);
            },
            .dropout => |*l| allocator.free(l.name),
            .lstm => |*l| {
                allocator.free(l.name);
                l.fwd.deinit(allocator);
                if (l.dfwd) |df| df.deinit(allocator);
                if (l.bwd) |b| b.deinit(allocator);
                if (l.dbwd) |db| db.deinit(allocator);
            },
            .reshape => |*l| allocator.free(l.name),
            .linear => |*l| {
                allocator.free(l.name);
                if (l.weight.len > 0) allocator.free(l.weight);
                allocator.free(l.bias);
                if (l.dweight.len > 0) allocator.free(l.dweight);
                if (l.dbias.len > 0) allocator.free(l.dbias);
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
    pub const InferenceCache = @import("InferenceCache.zig");

    // Installed solely by the C handle while its weights are immutable.
    // A copied network cannot hit the original owner's entries.
    inference_cache: ?*InferenceCache = null,
    vgsl_spec: []u8,
    input_height: usize,
    input_width: usize,
    input_channels: usize,
    seg_type: SegType = .bbox,
    one_channel_mode: u8 = 'L', // 'L' grayscale or '1' binary
    pad: usize = 16,
    norm_mode: InputNormMode = .kraken_invert,
    tesseract_int_input: bool = false,
    codec: Codec,
    layers: []Layer,

    /// Tesseract runs the recurrent layers over the scaled line itself.
    /// Outside the image there is no evidence for either polarity. Use the
    /// zero mean of Tesseract's signed border distribution so that the
    /// convolution does not see a bright frame around every line.
    pub fn setTesseractInput(self: *Network) void {
        self.norm_mode = .tesseract_signed;
        self.pad = 0;
        if (self.layers.len > 0 and self.layers[0] == .conv2d) {
            self.layers[0].conv2d.spec.pad_value = 0;
        }
    }

    pub fn initFromVgsl(allocator: std.mem.Allocator, spec_str: []const u8, codec: Codec, seed: u64) !Network {
        const parsed = try vgsl.parse(allocator, spec_str);
        defer parsed.deinit(allocator);

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        var layers = try std.ArrayList(Layer).initCapacity(allocator, parsed.layers.len);
        errdefer {
            for (layers.items) |*l| l.deinit(allocator);
            layers.deinit(allocator);
        }

        // Track tensor channels & height as we compile layers sequentially.
        var cur_c: usize = if (parsed.height == 1 and parsed.channels > 3) parsed.channels else parsed.channels;
        var cur_h: usize = if (parsed.height == 0) 48 else parsed.height;

        for (parsed.layers, parsed.owned_names) |ls, *name| {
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
                    errdefer allocator.free(weight);
                    initXavierUniform(rng, weight, cur_c * c.kh * c.kw, c.out_c * c.kh * c.kw);
                    const bias = try allocator.alloc(f32, c.out_c);
                    @memset(bias, 0.0);

                    layers.appendAssumeCapacity(.{ .conv2d = .{
                        .name = name.*,
                        .spec = spec,
                        .transposed = c.transposed,
                        .weight = weight,
                        .bias = bias,
                        .dweight = &.{},
                        .dbias = &.{},
                    } });
                    cur_c = c.out_c;
                    cur_h = if (c.transposed) cur_h * c.sy else spec.padding(cur_h, 1).oh;
                },
                .maxpool => |m| {
                    layers.appendAssumeCapacity(.{ .maxpool = .{
                        .name = name.*,
                        .kh = m.kh,
                        .kw = m.kw,
                        .sy = m.sy,
                        .sx = m.sx,
                    } });
                    cur_h = @max(1, if (cur_h >= m.kh) (cur_h - m.kh) / m.sy + 1 else 1);
                },
                .groupnorm => |g| {
                    const gamma = try allocator.alloc(f32, cur_c);
                    errdefer allocator.free(gamma);
                    @memset(gamma, 1.0);
                    const beta = try allocator.alloc(f32, cur_c);
                    @memset(beta, 0.0);
                    layers.appendAssumeCapacity(.{ .groupnorm = .{
                        .name = name.*,
                        .num_groups = g.num_groups,
                        .gamma = gamma,
                        .beta = beta,
                        .dgamma = &.{},
                        .dbeta = &.{},
                    } });
                },
                .dropout => |d| {
                    layers.appendAssumeCapacity(.{ .dropout = .{
                        .name = name.*,
                        .p = d.p,
                        .dim = d.dim,
                    } });
                },
                .reshape => |r| {
                    if (r.part_b != 0 and r.part_b != cur_h) return error.UnsupportedLayer;
                    layers.appendAssumeCapacity(.{ .reshape = .{
                        .name = name.*,
                        .collapse_height_to_channels = true,
                    } });
                    cur_c = cur_c * cur_h;
                    cur_h = 1;
                },
                .lstm => |l| {
                    var fwd = try rnn.LstmWeights.init(allocator, cur_c, l.hidden);
                    errdefer fwd.deinit(allocator);
                    initXavierUniform(rng, fwd.w_ih, cur_c, l.hidden);
                    initXavierUniform(rng, fwd.w_hh, l.hidden, l.hidden);
                    @memset(fwd.b_ih, 0.0);
                    @memset(fwd.b_hh, 0.0);
                    // Initialize forget-gate bias to +1.0 (Jozefowicz et al. — huge convergence win!)
                    @memset(fwd.b_hh[l.hidden .. 2 * l.hidden], 1.0);

                    var bwd: ?rnn.LstmWeights = null;
                    if (l.dir == .bidirectional) {
                        var bw = try rnn.LstmWeights.init(allocator, cur_c, l.hidden);
                        initXavierUniform(rng, bw.w_ih, cur_c, l.hidden);
                        initXavierUniform(rng, bw.w_hh, l.hidden, l.hidden);
                        @memset(bw.b_ih, 0.0);
                        @memset(bw.b_hh, 0.0);
                        @memset(bw.b_hh[l.hidden .. 2 * l.hidden], 1.0);
                        bwd = bw;
                    }

                    layers.appendAssumeCapacity(.{ .lstm = .{
                        .name = name.*,
                        .dir = l.dir,
                        .axis = l.axis,
                        .summarize = l.summarize,
                        .fwd = fwd,
                        .bwd = bwd,
                        .dfwd = null,
                        .dbwd = null,
                    } });
                    cur_c = if (l.dir == .bidirectional) 2 * l.hidden else l.hidden;
                    if (l.axis == .y and l.summarize) cur_h = 1;
                },
                .output => |o| {
                    const out_c = if (o.classes > 1) o.classes else @max(2, codec.numClasses());
                    const weight = try allocator.alloc(f32, out_c * cur_c);
                    errdefer allocator.free(weight);
                    initXavierUniform(rng, weight, cur_c, out_c);
                    const bias = try allocator.alloc(f32, out_c);
                    @memset(bias, 0.0);

                    layers.appendAssumeCapacity(.{ .linear = .{
                        .name = name.*,
                        .in_c = cur_c,
                        .out_c = out_c,
                        .weight = weight,
                        .bias = bias,
                        .dweight = &.{},
                        .dbias = &.{},
                        .is_ctc_head = (o.dim == 1 and o.kind == 'c'),
                    } });
                    cur_c = out_c;
                },
            }
            // The completed layer now owns the parser's name allocation.
            name.* = &.{};
        }

        const spec = try allocator.dupe(u8, spec_str);
        errdefer allocator.free(spec);
        return .{
            .vgsl_spec = spec,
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

    /// Imported recognition heads can reserve trailing classes that never
    /// appear in a code. No component may refer beyond the physical head.
    pub fn bindImportedCodec(self: *Network, a: std.mem.Allocator) !void {
        const book = self.codec.book orelse return;
        if (self.layers.len == 0) return;
        const last = &self.layers[self.layers.len - 1];
        if (last.* != .linear or !last.linear.is_ctc_head) return;
        const classes = last.linear.out_c;
        if (self.codec.numClasses() > classes) return error.InvalidCodec;
        if (self.codec.numClasses() < classes) {
            const resized = try Codec.initFromMappings(a, book.entries, classes, self.codec.norm_form, book.kind);
            self.codec.deinit(a);
            self.codec = resized;
        }
    }

    pub fn validateRecognitionHead(self: *const Network) !void {
        if (self.layers.len == 0) return error.InvalidModel;
        const last = &self.layers[self.layers.len - 1];
        if (last.* != .linear or !last.linear.is_ctc_head or last.linear.out_c != self.codec.numClasses()) return error.InvalidModel;
    }

    pub fn validateRecognition(self: *const Network, logits: Tensor) !void {
        try self.validateRecognitionHead();
        if (logits.shape.n != 1 or logits.shape.h != 1 or logits.shape.w == 0 or logits.shape.c != self.codec.numClasses()) return error.InvalidModel;
    }

    /// Total number of trainable float parameters (works even for compact INT8-only models).
    pub fn paramCount(self: Network) usize {
        var total: usize = 0;
        for (self.layers) |l| {
            switch (l) {
                .conv2d => |c| total += c.weight.len + c.bias.len,
                .groupnorm => |g| total += g.gamma.len + g.beta.len,
                .lstm => |r| {
                    const g4 = 4 * r.fwd.hidden_size;
                    total += g4 * r.fwd.input_size + g4 * r.fwd.hidden_size + 2 * g4;
                    if (r.bwd) |b| total += g4 * b.input_size + g4 * b.hidden_size + 2 * g4;
                },
                .linear => |lin| total += lin.out_c * lin.in_c + lin.out_c,
                else => {},
            }
        }
        return total;
    }

    /// Exact resident RAM bytes occupied by this model's weight & gradient tensors.
    pub fn memoryBytes(self: Network) usize {
        var bytes: usize = 0;
        for (self.layers) |l| {
            switch (l) {
                .conv2d => |c| {
                    bytes += (c.weight.len + c.bias.len + c.dweight.len + c.dbias.len) * @sizeOf(f32);
                },
                .groupnorm => |g| {
                    bytes += (g.gamma.len + g.beta.len + g.dgamma.len + g.dbeta.len) * @sizeOf(f32);
                },
                .lstm => |r| {
                    bytes += (r.fwd.w_ih.len + r.fwd.w_hh.len + r.fwd.b_ih.len + r.fwd.b_hh.len) * @sizeOf(f32);
                    if (r.fwd.w_ih_q8) |q| bytes += q.weights.len + q.scales.len * @sizeOf(f32);
                    if (r.fwd.w_hh_q8) |q| bytes += q.weights.len + q.scales.len * @sizeOf(f32);
                    if (r.dfwd) |df| bytes += (df.w_ih.len + df.w_hh.len + df.b_ih.len + df.b_hh.len) * @sizeOf(f32);
                    if (r.bwd) |b| {
                        bytes += (b.w_ih.len + b.w_hh.len + b.b_ih.len + b.b_hh.len) * @sizeOf(f32);
                        if (b.w_ih_q8) |q| bytes += q.weights.len + q.scales.len * @sizeOf(f32);
                        if (b.w_hh_q8) |q| bytes += q.weights.len + q.scales.len * @sizeOf(f32);
                    }
                    if (r.dbwd) |db| bytes += (db.w_ih.len + db.w_hh.len + db.b_ih.len + db.b_hh.len) * @sizeOf(f32);
                },
                .linear => |lin| {
                    bytes += (lin.weight.len + lin.bias.len + lin.dweight.len + lin.dbias.len) * @sizeOf(f32);
                    if (lin.weight_q8) |q| bytes += q.weights.len + q.scales.len * @sizeOf(f32);
                },
                else => {},
            }
        }
        return bytes;
    }

    /// Reconstruct FP32 weights from INT8 quantized weights when needed (for fine-tuning or FP32/FP16 export).
    pub fn ensureFp32Weights(self: *Network, allocator: std.mem.Allocator) !void {
        const dequant = struct {
            fn run(a: std.mem.Allocator, q: @import("../tensor/Tensor.zig").QuantInt8Matrix) ![]f32 {
                const out = try a.alloc(f32, q.rows * q.cols);
                for (0..q.rows) |r| {
                    const s = q.scales[r];
                    const row_base = r * q.cols;
                    for (0..q.cols) |c| {
                        out[row_base + c] = @as(f32, @floatFromInt(q.weights[row_base + c])) * s;
                    }
                }
                return out;
            }
        }.run;

        for (self.layers) |*l| {
            switch (l.*) {
                .lstm => |*r| {
                    if (r.fwd.w_ih.len == 0) if (r.fwd.w_ih_q8) |q| {
                        r.fwd.w_ih = try dequant(allocator, q);
                    };
                    if (r.fwd.w_hh.len == 0) if (r.fwd.w_hh_q8) |q| {
                        r.fwd.w_hh = try dequant(allocator, q);
                    };
                    if (r.bwd) |*b| {
                        if (b.w_ih.len == 0) if (b.w_ih_q8) |q| {
                            b.w_ih = try dequant(allocator, q);
                        };
                        if (b.w_hh.len == 0) if (b.w_hh_q8) |q| {
                            b.w_hh = try dequant(allocator, q);
                        };
                    }
                },
                .linear => |*lin| {
                    if (lin.weight.len == 0) if (lin.weight_q8) |q| {
                        lin.weight = try dequant(allocator, q);
                    };
                },
                else => {},
            }
        }
    }

    /// Lazily allocate gradient buffers (skipped for inference-only models, cutting RAM by ~50%!).
    pub fn ensureGradBuffers(self: *Network, allocator: std.mem.Allocator) !void {
        try self.ensureFp32Weights(allocator);
        // Mutable parameters and EMA swaps invalidate all inference replicas.
        for (self.layers) |*layer| switch (layer.*) {
            .lstm => |*r| {
                r.fwd.discardInt8(allocator);
                if (r.bwd) |*b| b.discardInt8(allocator);
            },
            .linear => |*l| if (l.weight_q8) |q| {
                q.deinit(allocator);
                l.weight_q8 = null;
            },
            else => {},
        };
        for (self.layers) |*l| {
            switch (l.*) {
                .conv2d => |*c| {
                    if (c.dweight.len == 0) {
                        c.dweight = try allocator.alloc(f32, c.weight.len);
                        @memset(c.dweight, 0.0);
                    }
                    if (c.dbias.len == 0) {
                        c.dbias = try allocator.alloc(f32, c.bias.len);
                        @memset(c.dbias, 0.0);
                    }
                },
                .groupnorm => |*g| {
                    if (g.dgamma.len == 0) {
                        g.dgamma = try allocator.alloc(f32, g.gamma.len);
                        @memset(g.dgamma, 0.0);
                    }
                    if (g.dbeta.len == 0) {
                        g.dbeta = try allocator.alloc(f32, g.beta.len);
                        @memset(g.dbeta, 0.0);
                    }
                },
                .lstm => |*r| {
                    if (r.dfwd == null) {
                        var df = try rnn.LstmWeights.init(allocator, r.fwd.input_size, r.fwd.hidden_size);
                        df.zero();
                        r.dfwd = df;
                    }
                    if (r.bwd) |b| {
                        if (r.dbwd == null) {
                            var db = try rnn.LstmWeights.init(allocator, b.input_size, b.hidden_size);
                            db.zero();
                            r.dbwd = db;
                        }
                    }
                },
                .linear => |*lin| {
                    if (lin.dweight.len == 0) {
                        lin.dweight = try allocator.alloc(f32, lin.weight.len);
                        @memset(lin.dweight, 0.0);
                    }
                    if (lin.dbias.len == 0) {
                        lin.dbias = try allocator.alloc(f32, lin.bias.len);
                        @memset(lin.dbias, 0.0);
                    }
                },
                else => {},
            }
        }
    }

    /// Enumerate all trainable parameter tensors & gradient buffers (for AdamW & EMA).
    pub fn collectParams(self: *Network, allocator: std.mem.Allocator) ![]ParamSlice {
        try self.ensureGradBuffers(allocator);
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
                    const df = &r.dfwd.?;
                    try list.append(allocator, .{ .data = r.fwd.w_ih, .grad = df.w_ih, .is_head = false, .decay = true });
                    try list.append(allocator, .{ .data = r.fwd.w_hh, .grad = df.w_hh, .is_head = false, .decay = true });
                    try list.append(allocator, .{ .data = r.fwd.b_ih, .grad = df.b_ih, .is_head = false, .decay = false });
                    try list.append(allocator, .{ .data = r.fwd.b_hh, .grad = df.b_hh, .is_head = false, .decay = false });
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
                    if (c.dweight.len > 0) @memset(c.dweight, 0.0);
                    if (c.dbias.len > 0) @memset(c.dbias, 0.0);
                },
                .groupnorm => |*g| {
                    if (g.dgamma.len > 0) @memset(g.dgamma, 0.0);
                    if (g.dbeta.len > 0) @memset(g.dbeta, 0.0);
                },
                .lstm => |*r| {
                    if (r.dfwd) |*df| df.zero();
                    if (r.dbwd) |*db| db.zero();
                },
                .linear => |*lin| {
                    if (lin.dweight.len > 0) @memset(lin.dweight, 0.0);
                    if (lin.dbias.len > 0) @memset(lin.dbias, 0.0);
                },
                else => {},
            }
        }
    }

    /// Transfer learning: resize the final CTC linear head (`--resize union|both|new`),
    /// preserving exact pretrained weights for shared characters and Xavier-initializing new ones!
    pub fn resizeOutputHead(self: *Network, allocator: std.mem.Allocator, target_codec: Codec, mode: ResizeMode, seed: u64) !void {
        try self.ensureFp32Weights(allocator);
        const res = try self.codec.resize(allocator, target_codec, mode);
        defer allocator.free(res.old_for_new);

        errdefer res.codec.deinit(allocator);
        const new_classes = res.codec.numClasses();
        if (new_classes < 2 or new_classes > 65536 or self.layers.len == 0) return error.InvalidCodec;
        const last = &self.layers[self.layers.len - 1];
        if (last.* != .linear or !last.linear.is_ctc_head) return error.InvalidModel;
        // Only the terminal decimal count changes. Both O{name}1cN and O1c{name}N retain their names.
        const end = std.mem.trimEnd(u8, self.vgsl_spec, " \t\r\n]").len;
        const start = std.mem.trimEnd(u8, self.vgsl_spec[0..end], "0123456789").len;
        if (start == end) return error.InvalidVgsl;
        const updated = try std.fmt.allocPrint(allocator, "{s}{d}{s}", .{ self.vgsl_spec[0..start], new_classes, self.vgsl_spec[end..] });
        errdefer allocator.free(updated);

        const lin = &last.linear;
        const in_c = lin.in_c;
        const new_w = try allocator.alloc(f32, new_classes * in_c);
        errdefer allocator.free(new_w);
        const new_b = try allocator.alloc(f32, new_classes);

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

        if (lin.weight.len > 0) allocator.free(lin.weight);
        allocator.free(lin.bias);
        if (lin.dweight.len > 0) allocator.free(lin.dweight);
        if (lin.dbias.len > 0) allocator.free(lin.dbias);
        if (lin.weight_q8) |q| {
            q.deinit(allocator);
            lin.weight_q8 = null;
        }
        lin.weight = new_w;
        lin.bias = new_b;
        lin.dweight = &.{};
        lin.dbias = &.{};
        lin.out_c = new_classes;

        self.codec.deinit(allocator);
        self.codec = res.codec;
        allocator.free(self.vgsl_spec);
        self.vgsl_spec = updated;
    }

    /// Post-training per-row symmetric INT8 quantization of all LSTM and Linear layers
    /// for 4x smaller memory footprint and faster SIMD dot-product inference!
    pub fn quantizeInt8(self: *Network, allocator: std.mem.Allocator) !void {
        const Q = @import("../tensor/Tensor.zig").QuantInt8Matrix;
        for (self.layers) |*l| {
            switch (l.*) {
                .lstm => |*r| {
                    if (r.fwd.w_ih_q8 == null and r.fwd.w_ih.len > 0) try r.fwd.quantizeInt8(allocator);
                    if (r.bwd) |*b| {
                        if (b.w_ih_q8 == null and b.w_ih.len > 0) try b.quantizeInt8(allocator);
                    }
                },
                .linear => |*lin| {
                    if (lin.weight_q8 == null and lin.weight.len > 0) {
                        lin.weight_q8 = try Q.quantizeFromF32(allocator, lin.weight, lin.out_c, lin.in_c);
                    }
                },
                else => {},
            }
        }
    }

    /// Release redundant FP32 LSTM & Linear weights on an INT8-quantized inference model,
    /// slashing resident RAM by up to 4x (call `ensureFp32Weights` if fine-tuning later).
    pub fn dropRedundantFp32Weights(self: *Network, allocator: std.mem.Allocator) void {
        for (self.layers) |*l| {
            switch (l.*) {
                .lstm => |*r| {
                    if (r.fwd.w_ih_q8 != null and r.fwd.w_ih.len > 0) {
                        allocator.free(r.fwd.w_ih);
                        r.fwd.w_ih = &.{};
                    }
                    if (r.fwd.w_hh_q8 != null and r.fwd.w_hh.len > 0) {
                        allocator.free(r.fwd.w_hh);
                        r.fwd.w_hh = &.{};
                    }
                    if (r.bwd) |*b| {
                        if (b.w_ih_q8 != null and b.w_ih.len > 0) {
                            allocator.free(b.w_ih);
                            b.w_ih = &.{};
                        }
                        if (b.w_hh_q8 != null and b.w_hh.len > 0) {
                            allocator.free(b.w_hh);
                            b.w_hh = &.{};
                        }
                    }
                },
                .linear => |*lin| {
                    if (lin.weight_q8 != null and lin.weight.len > 0) {
                        allocator.free(lin.weight);
                        lin.weight = &.{};
                    }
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

    pub const ForwardOptions = struct {
        /// Run forward & backward directions of BiLSTM concurrently on 2 threads
        /// (ideal for single-line OCR; disable inside outer multi-line/batch workers).
        parallel_bidir: bool = false,
    };

    pub const ForwardOutput = struct {
        logits: Tensor,
        cache: ?ForwardCache,
    };

    /// Forward pass returning raw output logits `[N, C_out, H_out, W_out]`.
    /// When `train_rng != null`, applies dropout & stores activations for exact `backward()`.
    pub fn forward(
        self: *const Network,
        allocator: std.mem.Allocator,
        input: Tensor,
        train_rng: ?std.Random,
    ) !ForwardOutput {
        return self.forwardWithOptions(allocator, input, train_rng, .{});
    }

    pub fn forwardWithOptions(
        self: *const Network,
        allocator: std.mem.Allocator,
        input: Tensor,
        train_rng: ?std.Random,
        fopts: ForwardOptions,
    ) !ForwardOutput {
        const training = train_rng != null;
        const memo = if (training) null else self.inference_cache;
        const key = if (memo) |m| m.keyFor(self, input) else null;
        if (key) |k| {
            if (memo.?.lookup(allocator, k, input, fopts.parallel_bidir)) |copy|
                return .{ .logits = copy, .cache = null };
        }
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
                        // Transfer ownership only after the fallible copy succeeds.
                        // A partial cache entry would also free cur on error.
                        errdefer next.deinit(allocator);
                        const saved = try next.clone(allocator);
                        caches.?[li] = .{ .conv2d = .{ .x = cur, .y = saved } };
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
                    if (training) {
                        const res = try ops.groupNormForward(allocator, cur, g.gamma, g.beta, g.num_groups, 1e-5, true);
                        cur.deinit(allocator);
                        caches.?[li] = .{ .groupnorm = res.cache.? };
                        cur = res.out;
                    } else {
                        ops.groupNormInPlace(&cur, g.gamma, g.beta, g.num_groups, 1e-5);
                    }
                },
                .dropout => |d| {
                    if (training and d.p > 0.0 and d.p < 1.0) {
                        const mask = try allocator.alloc(f32, cur.data.len);
                        const scale = 1.0 / (1.0 - d.p);
                        const rng = train_rng.?;
                        const group = if (d.dim == 2) cur.shape.h * cur.shape.w else 1;
                        var offset: usize = 0;
                        while (offset < cur.data.len) {
                            const keep: f32 = if (rng.float(f32) >= d.p) scale else 0.0;
                            @memset(mask[offset..][0..group], keep);
                            for (cur.data[offset..][0..group]) |*v| v.* *= keep;
                            offset += group;
                        }
                        caches.?[li] = .{ .dropout = .{ .mask = mask } };
                    }
                },
                .reshape => {
                    const orig_shape = cur.shape;
                    if (training) caches.?[li] = .{ .reshape = orig_shape };
                    // Kraken VGSL `S1(1x0)1,3` permutes (N, C, H, W) -> (N, H, C, W) before
                    // collapsing into (N, H*C, 1, W) (`h * C + c` channel order).
                    if (orig_shape.c <= 1 or orig_shape.h <= 1) {
                        cur.shape = .{ .n = orig_shape.n, .c = orig_shape.c * orig_shape.h, .h = 1, .w = orig_shape.w };
                    } else {
                        const N = orig_shape.n;
                        const C = orig_shape.c;
                        const H = orig_shape.h;
                        const W = orig_shape.w;
                        var next = try Tensor.init(allocator, .{ .n = N, .c = H * C, .h = 1, .w = W });
                        for (0..N) |n| {
                            for (0..H) |h| {
                                for (0..C) |c| {
                                    const src_off = ((n * C + c) * H + h) * W;
                                    const dst_off = ((n * H + h) * C + c) * W;
                                    @memcpy(next.data[dst_off .. dst_off + W], cur.data[src_off .. src_off + W]);
                                }
                            }
                        }
                        cur.deinit(allocator);
                        cur = next;
                    }
                },
                .lstm => |r| {
                    const in_shape = cur.shape;
                    const res = try rnn.vgslLstmForwardWithOptions(allocator, cur, r.fwd, r.bwd, r.dir, r.axis, r.summarize, training, fopts.parallel_bidir);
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

        if (key) |k| memo.?.insert(k, input, fopts.parallel_bidir, cur);
        return .{
            .logits = cur,
            .cache = if (caches) |cs| .{ .items = cs } else null,
        };
    }

    /// Full reverse-mode backpropagation through the entire network.
    pub fn backward(self: *Network, allocator: std.mem.Allocator, dlogits: Tensor, cache: ForwardCache) !Tensor {
        try self.ensureGradBuffers(allocator);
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
                        &r.dfwd.?,
                        if (r.dbwd != null) &r.dbwd.? else null,
                    );
                    grad.deinit(allocator);
                    grad = dx;
                },
                .reshape => {
                    const orig_shape = cache.items[li].reshape;
                    if (orig_shape.c <= 1 or orig_shape.h <= 1) {
                        grad.shape = orig_shape;
                    } else {
                        const N = orig_shape.n;
                        const C = orig_shape.c;
                        const H = orig_shape.h;
                        const W = orig_shape.w;
                        var dx = try Tensor.init(allocator, orig_shape);
                        for (0..N) |n| {
                            for (0..C) |c| {
                                for (0..H) |h| {
                                    const src_off = ((n * H + h) * C + c) * W;
                                    const dst_off = ((n * C + c) * H + h) * W;
                                    @memcpy(dx.data[dst_off .. dst_off + W], grad.data[src_off .. src_off + W]);
                                }
                            }
                        }
                        grad.deinit(allocator);
                        grad = dx;
                    }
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
                    const backwardFn = if (c.transposed) &ops.convTranspose2dBackward else &ops.conv2dBackward;
                    const dx = try backwardFn(allocator, cc.x, cc.y, grad, c.weight, c.spec, c.dweight, c.dbias);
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

test "Network lazy gradients, compact INT8 drop/reconstruct, and parallel BiLSTM match" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromCorpus(a, &.{"abc"}, .nfc);
    var net = try Network.initFromVgsl(a, "[1,8,0,1 Cr3,3,4 Mp2,2 S1(1x0)1,3 Lbx16 O1c4]", codec, 7);
    defer net.deinit(a);

    // Inference-only init allocates ZERO gradient buffers!
    try std.testing.expectEqual(@as(usize, 0), net.layers[0].conv2d.dweight.len);
    const params_before = net.paramCount();

    var prng = std.Random.DefaultPrng.init(11);
    const rng = prng.random();
    var x = try Tensor.init(a, .{ .n = 1, .c = 1, .h = 8, .w = 40 });
    defer x.deinit(a);
    for (x.data) |*v| v.* = rng.float(f32);

    // Sequential vs parallel BiLSTM produce bit-identical logits!
    const seq_fwd = try net.forwardWithOptions(a, x, null, .{ .parallel_bidir = false });
    defer seq_fwd.logits.deinit(a);
    const par_fwd = try net.forwardWithOptions(a, x, null, .{ .parallel_bidir = true });
    defer par_fwd.logits.deinit(a);
    for (seq_fwd.logits.data, par_fwd.logits.data) |s, p| {
        try std.testing.expectApproxEqAbs(s, p, 1e-6);
    }

    // Compact INT8 drops FP32 weights while preserving paramCount and slashing resident RAM!
    const ram_fp32 = net.memoryBytes();
    try net.quantizeInt8(a);
    net.dropRedundantFp32Weights(a);
    try std.testing.expectEqual(params_before, net.paramCount());
    try std.testing.expect(net.memoryBytes() * 2 < ram_fp32);
    const q_fwd = try net.forwardWithOptions(a, x, null, .{ .parallel_bidir = true });
    defer q_fwd.logits.deinit(a);
    try std.testing.expectEqual(seq_fwd.logits.shape.w, q_fwd.logits.shape.w);

    // Lazy reconstruction restores FP32 weights + gradients on demand!
    try net.ensureGradBuffers(a);
    try std.testing.expect(!net.isQuantized());
    try std.testing.expect(net.layers[3].lstm.bwd.?.w_ih_q8 == null);
    try std.testing.expect(net.layers[0].conv2d.dweight.len > 0);
}

test "VGSL reshape and spatial dropout preserve channel order and shared masks" {
    const a = std.testing.allocator;
    var n = try Network.initFromVgsl(a, "[1,2,0,2 Do0.5,2 S1(1x2)1,3]", try Codec.initFromAlphabet(a, &.{}, .nfc), 1);
    defer n.deinit(a);
    const x = try Tensor.init(a, .{ .n = 1, .c = 2, .h = 2, .w = 2 });
    defer x.deinit(a);
    @memcpy(x.data, &[_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 });
    const out = try n.forward(a, x, null);
    defer out.logits.deinit(a);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 5, 6, 3, 4, 7, 8 }, out.logits.data);
    var rng = std.Random.DefaultPrng.init(8);
    const train = try n.forward(a, x, rng.random());
    defer train.logits.deinit(a);
    defer train.cache.?.deinit(a);
    const mask = train.cache.?.items[0].dropout.mask;
    for (mask, 0..) |v, i| try std.testing.expectEqual(mask[i / 4 * 4], v);
}

test "Tesseract convolution adds no signed contrast outside the crop" {
    const a = std.testing.allocator;
    var net = try Network.initFromVgsl(a, "[1,3,0,1 Cr3,3,1]", try Codec.initFromAlphabet(a, &.{}, .nfc), 1);
    defer net.deinit(a);
    net.setTesseractInput();
    @memset(net.layers[0].conv2d.weight, 1);
    @memset(net.layers[0].conv2d.bias, 0);
    const x = try Tensor.init(a, .{ .n = 1, .c = 1, .h = 3, .w = 3 });
    defer x.deinit(a);
    @memset(x.data, 0);
    x.data[4] = 1;
    const out = try net.forward(a, x, null);
    defer out.logits.deinit(a);
    const expected: [9]f32 = @splat(1);
    try std.testing.expectEqualSlices(f32, &expected, out.logits.data);
}

test "forward releases intermediate activations on every allocation failure" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromCorpus(a, &.{"abc"}, .nfc);
    var net = try Network.initFromVgsl(a, "[1,8,0,1 Cr3,3,4 Mp2,2 Gn2 S1(1x0)1,3 Lbx4 O1c4]", codec, 42);
    defer net.deinit(a);
    const x = try Tensor.initZero(a, .{ .n = 1, .c = 1, .h = 8, .w = 10 });
    defer x.deinit(a);

    for ([_]bool{ false, true }) |training| {
        try std.testing.checkAllAllocationFailures(a, struct {
            fn exercise(allocator: std.mem.Allocator, model: *const Network, input: Tensor, train: bool) !void {
                var prng = std.Random.DefaultPrng.init(99);
                const result = try model.forward(allocator, input, if (train) prng.random() else null);
                defer result.logits.deinit(allocator);
                if (result.cache) |cache| cache.deinit(allocator);
            }
        }.exercise, .{ &net, x, training });
    }
}

test "VGSL loading releases partial layers and transfers names only on success" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
        fn exercise(a: std.mem.Allocator) !void {
            var codec = try Codec.initFromAlphabet(a, &.{}, .nfc);
            var net = Network.initFromVgsl(a, "[1,8,0,1 Cr3,3,4 Mp2,2 Gn2 Do0.1,2 S1(1x0)1,3 Lbx4 O{old}1c{head}4]", codec, 42) catch |err| {
                codec.deinit(a);
                return err;
            };
            defer net.deinit(a);
            try std.testing.expectEqualStrings("head", net.layers[6].linear.name);
        }
    }.exercise, .{});
}
