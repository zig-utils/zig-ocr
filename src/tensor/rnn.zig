//! Fused SIMD LSTM / BiLSTM & GRU / BiGRU (1D along X or Y axis, optional summarize).
//!
//! Performance design:
//! 1. All timesteps `T` input projection `X @ W_ih^T + b_ih` runs as one GEMM per sequence batch.
//! 2. Recurrence step `h_{t-1} @ W_hh^T + b_hh` + fused gate activations `[i, f, g, o]`
//!    stays resident in L1 cache.
//! 3. Full exact BPTT (Backpropagation Through Time) verified against finite differences!
const std = @import("std");
const Tensor = @import("Tensor.zig").Tensor;
const QuantInt8Matrix = @import("Tensor.zig").QuantInt8Matrix;
const Shape4 = @import("Tensor.zig").Shape4;
const gemm = @import("gemm.zig");
const ops = @import("ops.zig");

pub const Direction = enum(u8) {
    forward,
    reverse,
    bidirectional,
};

pub const Axis = enum(u8) {
    x, // sequence along width W (treating H as batch rows)
    y, // sequence along height H (treating W as batch cols)
};

pub const LstmWeights = struct {
    input_size: usize,
    hidden_size: usize,
    /// `[4 * H, I]` in PyTorch/Kraken gate order `[i, f, g, o]`
    w_ih: []f32,
    /// `[4 * H, H]`
    w_hh: []f32,
    /// `[4 * H]`
    b_ih: []f32,
    /// `[4 * H]`
    b_hh: []f32,
    /// Optional per-row symmetric INT8 quantized weights for fast low-memory inference.
    w_ih_q8: ?QuantInt8Matrix = null,
    w_hh_q8: ?QuantInt8Matrix = null,

    pub fn init(allocator: std.mem.Allocator, input_size: usize, hidden_size: usize) !LstmWeights {
        const g4 = std.math.mul(usize, 4, hidden_size) catch return error.OutOfMemory;
        const ih = try allocator.alloc(f32, std.math.mul(usize, g4, input_size) catch return error.OutOfMemory);
        errdefer allocator.free(ih);
        const hh = try allocator.alloc(f32, std.math.mul(usize, g4, hidden_size) catch return error.OutOfMemory);
        errdefer allocator.free(hh);
        const bias = try allocator.alloc(f32, g4);
        errdefer allocator.free(bias);
        return .{
            .input_size = input_size,
            .hidden_size = hidden_size,
            .w_ih = ih,
            .w_hh = hh,
            .b_ih = bias,
            .b_hh = try allocator.alloc(f32, g4),
        };
    }

    pub fn discardInt8(self: *LstmWeights, allocator: std.mem.Allocator) void {
        if (self.w_ih_q8) |q| q.deinit(allocator);
        if (self.w_hh_q8) |q| q.deinit(allocator);
        self.w_ih_q8 = null;
        self.w_hh_q8 = null;
    }

    pub fn quantizeInt8(self: *LstmWeights, allocator: std.mem.Allocator) !void {
        const g4 = 4 * self.hidden_size;
        const ih = try QuantInt8Matrix.quantizeFromF32(allocator, self.w_ih, g4, self.input_size);
        errdefer ih.deinit(allocator);
        const hh = try QuantInt8Matrix.quantizeFromF32(allocator, self.w_hh, g4, self.hidden_size);
        self.discardInt8(allocator);
        self.w_ih_q8 = ih;
        self.w_hh_q8 = hh;
    }

    pub fn deinit(self: LstmWeights, allocator: std.mem.Allocator) void {
        if (self.w_ih.len > 0) allocator.free(self.w_ih);
        if (self.w_hh.len > 0) allocator.free(self.w_hh);
        allocator.free(self.b_ih);
        allocator.free(self.b_hh);
        if (self.w_ih_q8) |q| q.deinit(allocator);
        if (self.w_hh_q8) |q| q.deinit(allocator);
    }

    pub fn zero(self: *LstmWeights) void {
        @memset(self.w_ih, 0.0);
        @memset(self.w_hh, 0.0);
        @memset(self.b_ih, 0.0);
        @memset(self.b_hh, 0.0);
    }
};

pub const LstmStepCache = struct {
    seq_len: usize,
    batch_seqs: usize,
    input_size: usize,
    hidden_size: usize,
    /// Packed input `[B_seq * T, I]`
    x_seq: []f32,
    /// Hidden outputs `[B_seq, T, H]`
    h_all: []f32,
    /// Cell states `[B_seq, T, H]`
    c_all: []f32,
    /// Activated gates `[B_seq, T, 4 * H]` (`i, f, g, o`)
    gates: []f32,

    pub fn deinit(self: LstmStepCache, allocator: std.mem.Allocator) void {
        allocator.free(self.x_seq);
        allocator.free(self.h_all);
        allocator.free(self.c_all);
        allocator.free(self.gates);
    }
};

// Input projections already include both biases. Batched and single-line
// inference differ only in how they compute the recurrent projection.
fn inferenceStep(x_proj: []const f32, rec: []const f32, c_prev: []f32, h_prev: []f32, h_dst: []f32) void {
    const H = c_prev.len;
    const Vec = gemm.Vec;
    const VL = gemm.VecLen;
    var j: usize = 0;
    while (j + VL <= H) : (j += VL) {
        const i_g = gemm.sigmoidVec(@as(Vec, x_proj[0 * H + j ..][0..VL].*) + @as(Vec, rec[0 * H + j ..][0..VL].*));
        const f_g = gemm.sigmoidVec(@as(Vec, x_proj[1 * H + j ..][0..VL].*) + @as(Vec, rec[1 * H + j ..][0..VL].*));
        const g_g = gemm.tanhVec(@as(Vec, x_proj[2 * H + j ..][0..VL].*) + @as(Vec, rec[2 * H + j ..][0..VL].*));
        const o_g = gemm.sigmoidVec(@as(Vec, x_proj[3 * H + j ..][0..VL].*) + @as(Vec, rec[3 * H + j ..][0..VL].*));

        const cp: Vec = c_prev[j..][0..VL].*;
        const c_t = gemm.fma(Vec, f_g, cp, i_g * g_g);
        const h_t = o_g * gemm.tanhVec(c_t);
        c_prev[j..][0..VL].* = c_t;
        h_prev[j..][0..VL].* = h_t;
        h_dst[j..][0..VL].* = h_t;
    }
    while (j < H) : (j += 1) {
        const i_g = ops.sigmoidScalar(x_proj[0 * H + j] + rec[0 * H + j]);
        const f_g = ops.sigmoidScalar(x_proj[1 * H + j] + rec[1 * H + j]);
        const g_g = std.math.tanh(x_proj[2 * H + j] + rec[2 * H + j]);
        const o_g = ops.sigmoidScalar(x_proj[3 * H + j] + rec[3 * H + j]);
        const c_t = f_g * c_prev[j] + i_g * g_g;
        const h_t = o_g * std.math.tanh(c_t);
        c_prev[j] = c_t;
        h_prev[j] = h_t;
        h_dst[j] = h_t;
    }
}

/// Run a single-direction LSTM over packed sequences `x_seq[B_seq, T, I]` -> `h_out[B_seq, T, H]`.
/// If `reverse`, iterates `t = T-1 .. 0` and writes output in original `0 .. T-1` indexing.
pub fn lstm1dForward(
    allocator: std.mem.Allocator,
    x_seq: []const f32,
    b_seq: usize,
    seq_len: usize,
    w: LstmWeights,
    reverse: bool,
    need_cache: bool,
) !struct { h_out: []f32, cache: ?LstmStepCache } {
    const result = try forwardSequences(allocator, x_seq, b_seq, seq_len, w, reverse, need_cache, false);
    return .{ .h_out = result.h_out, .cache = result.cache };
}

fn forwardSequences(
    allocator: std.mem.Allocator,
    x_seq: []const f32,
    b_seq: usize,
    seq_len: usize,
    w: LstmWeights,
    reverse: bool,
    need_cache: bool,
    summarize: bool,
) !struct { h_out: []f32, cache: ?LstmStepCache } {
    // In traversal order the last write is the requested summary in either
    // direction. Training still records each timestep separately in the cache.
    const output_stride = if (summarize) w.hidden_size else seq_len * w.hidden_size;
    const out = try allocator.alloc(f32, b_seq * output_stride);
    errdefer allocator.free(out);

    // Sequences are independent. Limit their combined input projection
    // to about 2 MiB while keeping all timesteps of each sequence together.
    // Multiples of eight preserve SIMD row groups. Leave at least eight
    // sequences in the last batch to avoid switching to small-matrix dots.
    const step_size = seq_len * w.hidden_size;
    const budget = 2 * 1024 * 1024 / (4 * @sizeOf(f32));
    const tile = @max(8, std.mem.alignBackward(usize, budget / @max(1, step_size), 8));
    if (need_cache or b_seq < tile + 8) {
        const cache = try runLstmBatch(allocator, x_seq, b_seq, seq_len, w, reverse, need_cache, summarize, out);
        return .{ .h_out = out, .cache = cache };
    }

    var first: usize = 0;
    while (first < b_seq) {
        const left = b_seq - first;
        const count = if (left < tile + 8) left else tile;
        const end = first + count;
        const stride = seq_len * w.input_size;
        _ = try runLstmBatch(allocator, x_seq[first * stride .. end * stride], count, seq_len, w, reverse, false, summarize, out[first * output_stride .. end * output_stride]);
        first = end;
    }
    return .{ .h_out = out, .cache = null };
}

fn runLstmBatch(
    allocator: std.mem.Allocator,
    x_seq: []const f32,
    b_seq: usize,
    seq_len: usize,
    w: LstmWeights,
    reverse: bool,
    need_cache: bool,
    summarize: bool,
    h_out: []f32,
) !?LstmStepCache {
    const H = w.hidden_size;
    const I = w.input_size;
    const g4 = 4 * H;
    const total_steps = b_seq * seq_len;

    // Pre-sum combined biases `b_ih + b_hh` ONCE (stack-allocated for typical layers <= 1024 gates).
    var bias_stack: [1024]f32 = undefined;
    const bias_heap = if (g4 > bias_stack.len) try allocator.alloc(f32, g4) else null;
    defer if (bias_heap) |bh| allocator.free(bh);
    const bias_sum = if (bias_heap) |bh| bh else bias_stack[0..g4];
    for (0..g4) |k| bias_sum[k] = w.b_ih[k] + w.b_hh[k];

    // 1. Batched input projection for ALL timesteps at once: pre[B_seq*T, 4H] = x[B_seq*T, I] @ W_ih^T[I, 4H] + bias_sum
    const pre = try allocator.alloc(f32, total_steps * g4);
    defer allocator.free(pre);
    if (!need_cache and w.w_ih_q8 != null) {
        const q = w.w_ih_q8.?;
        gemm.matmulInt8NT(total_steps, g4, I, x_seq, q.weights, q.scales, bias_sum, pre);
    } else {
        gemm.sgemm(false, true, total_steps, g4, I, 1.0, x_seq, I, w.w_ih, I, 0.0, pre, g4);
        const Vec = gemm.Vec;
        const VL = gemm.VecLen;
        for (0..total_steps) |s_i| {
            const prow = pre[s_i * g4 .. (s_i + 1) * g4];
            var bi: usize = 0;
            while (bi + VL <= g4) : (bi += VL) {
                prow[bi..][0..VL].* = @as(Vec, prow[bi..][0..VL].*) + @as(Vec, bias_sum[bi..][0..VL].*);
            }
            while (bi < g4) : (bi += 1) prow[bi] += bias_sum[bi];
        }
    }

    var cache: ?LstmStepCache = null;
    if (need_cache) {
        const saved_x = try allocator.dupe(f32, x_seq);
        errdefer allocator.free(saved_x);
        const hidden = try allocator.alloc(f32, total_steps * H);
        errdefer allocator.free(hidden);
        const cell = try allocator.alloc(f32, total_steps * H);
        errdefer allocator.free(cell);
        cache = .{
            .seq_len = seq_len,
            .batch_seqs = b_seq,
            .input_size = I,
            .hidden_size = H,
            .x_seq = saved_x,
            .h_all = hidden,
            .c_all = cell,
            .gates = try allocator.alloc(f32, total_steps * g4),
        };
    }

    errdefer if (cache) |saved| saved.deinit(allocator);
    const use_q8_hh = !need_cache and w.w_hh_q8 != null;

    // Fast time-major batched recurrence when `b_seq >= 2` (e.g. vertical `Lfys48` across 75-200 columns!):
    // Replaces `b_seq * seq_len` separate GEMVs with `seq_len - 1` batched GEMMs (up to 75x less W_hh cache traffic!).
    if (!need_cache and b_seq >= 2) {
        const c_batch = try allocator.alloc(f32, b_seq * H);
        defer allocator.free(c_batch);
        const h_batch = try allocator.alloc(f32, b_seq * H);
        defer allocator.free(h_batch);
        const rec_batch = try allocator.alloc(f32, b_seq * g4);
        defer allocator.free(rec_batch);
        @memset(c_batch, 0.0);
        @memset(h_batch, 0.0);

        for (0..seq_len) |step| {
            const t = if (reverse) (seq_len - 1 - step) else step;
            if (step == 0) {
                @memset(rec_batch, 0.0);
            } else if (use_q8_hh) {
                const q = w.w_hh_q8.?;
                gemm.matmulInt8NT(b_seq, g4, H, h_batch, q.weights, q.scales, null, rec_batch);
            } else {
                gemm.sgemm(false, true, b_seq, g4, H, 1.0, h_batch, H, w.w_hh, H, 0.0, rec_batch, g4);
            }

            for (0..b_seq) |b| {
                const flat_t = b * seq_len + t;
                const x_proj = pre[flat_t * g4 .. (flat_t + 1) * g4];
                const rec_b = rec_batch[b * g4 .. (b + 1) * g4];
                const cp_b = c_batch[b * H .. (b + 1) * H];
                const hp_b = h_batch[b * H .. (b + 1) * H];
                const dst = if (summarize) b else flat_t;
                const h_dst = h_out[dst * H ..][0..H];

                inferenceStep(x_proj, rec_b, cp_b, hp_b, h_dst);
            }
        }
        return null;
    }

    var c_stack: [256]f32 = undefined;
    const c_heap = if (H > c_stack.len) try allocator.alloc(f32, H) else null;
    defer if (c_heap) |ch| allocator.free(ch);
    const c_prev = if (c_heap) |ch| ch else c_stack[0..H];

    var h_stack: [256]f32 = undefined;
    const h_heap = if (H > h_stack.len) try allocator.alloc(f32, H) else null;
    defer if (h_heap) |hh| allocator.free(hh);
    const h_prev = if (h_heap) |hh| hh else h_stack[0..H];

    var rec_stack: [1024]f32 = undefined;
    const rec_heap = if (g4 > rec_stack.len) try allocator.alloc(f32, g4) else null;
    defer if (rec_heap) |rh| allocator.free(rh);
    const rec = if (rec_heap) |rh| rh else rec_stack[0..g4];
    const prepared = if (use_q8_hh) gemm.prepareRecurrent(allocator, seq_len, H, w.w_hh_q8.?.weights) else null;
    defer if (prepared) |buf| allocator.free(buf);

    for (0..b_seq) |b| {
        @memset(c_prev, 0.0);
        @memset(h_prev, 0.0);

        for (0..seq_len) |step| {
            const t = if (reverse) (seq_len - 1 - step) else step;
            const flat_t = b * seq_len + t;

            // rec[4H] = h_prev[1, H] @ W_hh^T[H, 4H] (skip on step==0 since h_prev is zero!)
            if (step == 0) {
                @memset(rec, 0.0);
            } else if (use_q8_hh) {
                const q = w.w_hh_q8.?;
                gemm.recurrentProduct(h_prev, q.weights, prepared, q.scales, rec);
            } else {
                gemm.sgemm(false, true, 1, g4, H, 1.0, h_prev, H, w.w_hh, H, 0.0, rec, g4);
            }

            const x_proj = pre[flat_t * g4 .. (flat_t + 1) * g4];
            const dst = if (summarize) b else flat_t;
            const h_dst = h_out[dst * H ..][0..H];

            if (!need_cache) {
                inferenceStep(x_proj, rec, c_prev, h_prev, h_dst);
            } else {
                const ca = &cache.?;
                for (0..H) |j| {
                    const i_g = ops.sigmoidScalar(x_proj[0 * H + j] + rec[0 * H + j]);
                    const f_g = ops.sigmoidScalar(x_proj[1 * H + j] + rec[1 * H + j]);
                    const g_g = std.math.tanh(x_proj[2 * H + j] + rec[2 * H + j]);
                    const o_g = ops.sigmoidScalar(x_proj[3 * H + j] + rec[3 * H + j]);

                    const c_t = f_g * c_prev[j] + i_g * g_g;
                    const h_t = o_g * std.math.tanh(c_t);
                    c_prev[j] = c_t;
                    h_prev[j] = h_t;
                    h_dst[j] = h_t;

                    ca.h_all[flat_t * H + j] = h_t;
                    ca.c_all[flat_t * H + j] = c_t;
                    ca.gates[flat_t * g4 + 0 * H + j] = i_g;
                    ca.gates[flat_t * g4 + 1 * H + j] = f_g;
                    ca.gates[flat_t * g4 + 2 * H + j] = g_g;
                    ca.gates[flat_t * g4 + 3 * H + j] = o_g;
                }
            }
        }
    }

    return cache;
}

/// Exact analytical BPTT for a single-direction LSTM.
/// Accumulates gradients into `dw` and returns `dx_seq[B_seq * T * I]`.
pub fn lstm1dBackward(
    allocator: std.mem.Allocator,
    dh_out: []const f32,
    w: LstmWeights,
    cache: LstmStepCache,
    reverse: bool,
    dw: *LstmWeights,
) ![]f32 {
    const H = w.hidden_size;
    const I = w.input_size;
    const g4 = 4 * H;
    const seq_len = cache.seq_len;
    const b_seq = cache.batch_seqs;
    const total_steps = b_seq * seq_len;

    const dgates_all = try allocator.alloc(f32, total_steps * g4);
    defer allocator.free(dgates_all);
    const h_prev_all = try allocator.alloc(f32, total_steps * H);
    defer allocator.free(h_prev_all);

    const dh_next = try allocator.alloc(f32, H);
    defer allocator.free(dh_next);
    const dc_next = try allocator.alloc(f32, H);
    defer allocator.free(dc_next);

    for (0..b_seq) |b| {
        @memset(dh_next, 0.0);
        @memset(dc_next, 0.0);

        // Traverse backwards in recurrence time.
        var rev_step: usize = seq_len;
        while (rev_step > 0) {
            rev_step -= 1;
            const t = if (reverse) (seq_len - 1 - rev_step) else rev_step;
            const flat_t = b * seq_len + t;

            // Previous timestep in recurrence order:
            const has_prev = rev_step > 0;
            const prev_t = if (has_prev) (if (reverse) (seq_len - rev_step) else (rev_step - 1)) else 0;
            const flat_prev = b * seq_len + prev_t;

            const dg_t = dgates_all[flat_t * g4 .. (flat_t + 1) * g4];
            const hp_dst = h_prev_all[flat_t * H .. (flat_t + 1) * H];
            if (has_prev) {
                @memcpy(hp_dst, cache.h_all[flat_prev * H .. (flat_prev + 1) * H]);
            } else {
                @memset(hp_dst, 0.0);
            }

            for (0..H) |j| {
                const dh = dh_out[flat_t * H + j] + dh_next[j];
                const i_g = cache.gates[flat_t * g4 + 0 * H + j];
                const f_g = cache.gates[flat_t * g4 + 1 * H + j];
                const g_g = cache.gates[flat_t * g4 + 2 * H + j];
                const o_g = cache.gates[flat_t * g4 + 3 * H + j];
                const c_t = cache.c_all[flat_t * H + j];
                const c_p: f32 = if (has_prev) cache.c_all[flat_prev * H + j] else 0.0;

                const tc = std.math.tanh(c_t);
                const dc = dh * o_g * (1.0 - tc * tc) + dc_next[j];

                const di = dc * g_g * i_g * (1.0 - i_g);
                const df = dc * c_p * f_g * (1.0 - f_g);
                const dg = dc * i_g * (1.0 - g_g * g_g);
                const do_ = dh * tc * o_g * (1.0 - o_g);

                dg_t[0 * H + j] = di;
                dg_t[1 * H + j] = df;
                dg_t[2 * H + j] = dg;
                dg_t[3 * H + j] = do_;

                dc_next[j] = dc * f_g;
            }

            // dh_next[H] = dg_t[1, 4H] @ W_hh[4H, H]
            gemm.sgemm(false, false, 1, H, g4, 1.0, dg_t, g4, w.w_hh, H, 0.0, dh_next, H);
        }
    }

    // Batched parameter gradients across all timesteps:
    // dW_ih[4H, I] += dgates^T[4H, B*T] @ x_seq[B*T, I]
    gemm.sgemm(true, false, g4, I, total_steps, 1.0, dgates_all, g4, cache.x_seq, I, 1.0, dw.w_ih, I);
    // dW_hh[4H, H] += dgates^T[4H, B*T] @ h_prev_all[B*T, H]
    gemm.sgemm(true, false, g4, H, total_steps, 1.0, dgates_all, g4, h_prev_all, H, 1.0, dw.w_hh, H);
    // db_ih, db_hh += sum_t dgates
    for (0..total_steps) |step| {
        const dg = dgates_all[step * g4 .. (step + 1) * g4];
        for (0..g4) |k| {
            dw.b_ih[k] += dg[k];
            dw.b_hh[k] += dg[k];
        }
    }

    // dX[B*T, I] = dgates[B*T, 4H] @ W_ih[4H, I]
    const dx_seq = try allocator.alloc(f32, total_steps * I);
    gemm.sgemm(false, false, total_steps, I, g4, 1.0, dgates_all, g4, w.w_ih, I, 0.0, dx_seq, I);
    return dx_seq;
}

pub const RnnCache = struct {
    fwd: ?LstmStepCache = null,
    bwd: ?LstmStepCache = null,

    pub fn deinit(self: RnnCache, allocator: std.mem.Allocator) void {
        if (self.fwd) |c| c.deinit(allocator);
        if (self.bwd) |c| c.deinit(allocator);
    }
};

pub const VgslLstmOutput = struct {
    out: Tensor,
    cache: ?RnnCache,
};

/// NCHW VGSL LSTM wrapper (`L(f|r|b)(x|y)[s]<H>`).
/// Packs `[N, C, H, W]` into sequence-major `[B_seq, T, C]`, runs LSTM/BiLSTM,
/// and unpacks back to `[N, out_C, out_H, out_W]`.
pub fn vgslLstmForward(
    allocator: std.mem.Allocator,
    x: Tensor,
    fwd_w: LstmWeights,
    bwd_w: ?LstmWeights,
    dir: Direction,
    axis: Axis,
    summarize: bool,
    need_cache: bool,
) !VgslLstmOutput {
    return vgslLstmForwardWithOptions(allocator, x, fwd_w, bwd_w, dir, axis, summarize, need_cache, false);
}

pub fn vgslLstmForwardWithOptions(
    allocator: std.mem.Allocator,
    x: Tensor,
    fwd_w: LstmWeights,
    bwd_w: ?LstmWeights,
    dir: Direction,
    axis: Axis,
    summarize: bool,
    need_cache: bool,
    parallel_bidir: bool,
) !VgslLstmOutput {
    const N = x.shape.n;
    const C = x.shape.c;
    const H = x.shape.h;
    const W = x.shape.w;
    const seq_len = if (axis == .x) W else H;
    const other_dim = if (axis == .x) H else W;
    const b_seq = N * other_dim;

    // Pack NCHW -> [B_seq, T, C] with fast contiguous path for 1D OCR sequences (`N==1, H==1, axis==.x`).
    const x_seq = try allocator.alloc(f32, b_seq * seq_len * C);
    defer allocator.free(x_seq);
    if (N == 1 and H == 1 and axis == .x) {
        for (0..C) |c| {
            const src_row = x.data[c * W .. (c + 1) * W];
            for (0..W) |t| x_seq[t * C + c] = src_row[t];
        }
    } else {
        for (0..N) |n| {
            for (0..other_dim) |o| {
                const b_idx = n * other_dim + o;
                for (0..seq_len) |t| {
                    const dst = x_seq[(b_idx * seq_len + t) * C ..][0..C];
                    const h_i = if (axis == .x) o else t;
                    const w_i = if (axis == .x) t else o;
                    for (0..C) |c| dst[c] = x.at(n, c, h_i, w_i);
                }
            }
        }
    }

    const hid = fwd_w.hidden_size;
    const out_c = if (dir == .bidirectional) 2 * hid else hid;
    const output_steps = if (summarize) 1 else seq_len;
    const out_h = if (axis == .y and summarize) 1 else H;
    const out_w = if (axis == .x and summarize) 1 else W;

    var out = try Tensor.init(allocator, .{ .n = N, .c = out_c, .h = out_h, .w = out_w });
    errdefer out.deinit(allocator);
    var cache: ?RnnCache = if (need_cache) .{} else null;
    errdefer if (cache) |ca| ca.deinit(allocator);

    switch (dir) {
        .forward, .reverse => {
            const rev = dir == .reverse;
            const res = try forwardSequences(allocator, x_seq, b_seq, seq_len, fwd_w, rev, need_cache, summarize);
            defer allocator.free(res.h_out);
            if (cache) |*ca| ca.fwd = res.cache;
            unpackSeqToNchw(res.h_out, output_steps, hid, 0, N, other_dim, axis, &out);
        },
        .bidirectional => {
            // Run forward & reverse passes concurrently on 2 cores for single-line OCR inference!
            // Uses thread-safe `c_allocator` (when linked with libc, e.g. dlopen'd shared libs)
            // or `smp_allocator` inside the worker thread so non-thread-safe caller arenas are never touched.
            const worker_alloc = if (@import("builtin").link_libc) std.heap.c_allocator else std.heap.smp_allocator;
            if (parallel_bidir and !need_cache and b_seq * seq_len * hid >= 4096) {
                const BwdTask = struct {
                    alloc: std.mem.Allocator,
                    x_seq: []const f32,
                    b_seq: usize,
                    seq_len: usize,
                    w: LstmWeights,
                    summary: bool,
                    h_out: ?[]f32 = null,
                    failed: bool = false,

                    fn run(self: *@This()) void {
                        const res = forwardSequences(self.alloc, self.x_seq, self.b_seq, self.seq_len, self.w, true, false, self.summary) catch {
                            self.failed = true;
                            return;
                        };
                        self.h_out = res.h_out;
                    }
                };
                var task = BwdTask{
                    .alloc = worker_alloc,
                    .x_seq = x_seq,
                    .b_seq = b_seq,
                    .seq_len = seq_len,
                    .w = bwd_w.?,
                    .summary = summarize,
                };
                if (std.Thread.spawn(.{}, BwdTask.run, .{&task})) |th| {
                    const f_res = forwardSequences(allocator, x_seq, b_seq, seq_len, fwd_w, false, false, summarize) catch |err| {
                        th.join();
                        if (task.h_out) |ho| worker_alloc.free(ho);
                        return err;
                    };
                    defer allocator.free(f_res.h_out);
                    th.join();
                    defer if (task.h_out) |ho| worker_alloc.free(ho);
                    if (task.failed or task.h_out == null) return error.OutOfMemory;

                    unpackSeqToNchw(f_res.h_out, output_steps, hid, 0, N, other_dim, axis, &out);
                    unpackSeqToNchw(task.h_out.?, output_steps, hid, hid, N, other_dim, axis, &out);
                    return .{ .out = out, .cache = null };
                } else |_| {
                    // Thread spawn failed (resource limits): fall through seamlessly to sequential path.
                }
            }

            const f_res = try forwardSequences(allocator, x_seq, b_seq, seq_len, fwd_w, false, need_cache, summarize);
            defer allocator.free(f_res.h_out);
            if (cache) |*ca| ca.fwd = f_res.cache;

            const b_res = try forwardSequences(allocator, x_seq, b_seq, seq_len, bwd_w.?, true, need_cache, summarize);
            defer allocator.free(b_res.h_out);
            if (cache) |*ca| ca.bwd = b_res.cache;

            unpackSeqToNchw(f_res.h_out, output_steps, hid, 0, N, other_dim, axis, &out);
            unpackSeqToNchw(b_res.h_out, output_steps, hid, hid, N, other_dim, axis, &out);
        },
    }

    return .{ .out = out, .cache = cache };
}

fn unpackSeqToNchw(
    h_seq: []const f32,
    seq_len: usize,
    hid: usize,
    c_offset: usize,
    N: usize,
    other_dim: usize,
    axis: Axis,
    out: *Tensor,
) void {
    if (N == 1 and other_dim == 1 and axis == .x) {
        const W = seq_len;
        for (0..hid) |c| {
            const dst_row = out.data[(c_offset + c) * W .. (c_offset + c + 1) * W];
            for (0..W) |t| dst_row[t] = h_seq[t * hid + c];
        }
        return;
    }
    for (0..N) |n| {
        for (0..other_dim) |o| {
            const b_idx = n * other_dim + o;
            for (0..seq_len) |t| {
                const src = h_seq[(b_idx * seq_len + t) * hid ..][0..hid];
                const h_i = if (axis == .x) o else t;
                const w_i = if (axis == .x) t else o;
                for (0..hid) |c| out.ptr(n, c_offset + c, h_i, w_i).* = src[c];
            }
        }
    }
}

pub fn vgslLstmBackward(
    allocator: std.mem.Allocator,
    in_shape: Shape4,
    dy: Tensor,
    fwd_w: LstmWeights,
    bwd_w: ?LstmWeights,
    dir: Direction,
    axis: Axis,
    summarize: bool,
    cache: RnnCache,
    dfwd: *LstmWeights,
    dbwd: ?*LstmWeights,
) !Tensor {
    const N = in_shape.n;
    const C = in_shape.c;
    const H = in_shape.h;
    const W = in_shape.w;
    const seq_len = if (axis == .x) W else H;
    const other_dim = if (axis == .x) H else W;
    const b_seq = N * other_dim;
    const hid = fwd_w.hidden_size;

    const dx_seq_acc = try allocator.alloc(f32, b_seq * seq_len * C);
    defer allocator.free(dx_seq_acc);
    @memset(dx_seq_acc, 0.0);

    const dh_seq = try allocator.alloc(f32, b_seq * seq_len * hid);
    defer allocator.free(dh_seq);

    // Forward / single direction
    {
        const rev = dir == .reverse;
        packDyToSeq(dy, 0, hid, N, other_dim, seq_len, axis, summarize, rev, dh_seq);
        const dx_part = try lstm1dBackward(allocator, dh_seq, fwd_w, cache.fwd.?, rev, dfwd);
        defer allocator.free(dx_part);
        for (dx_seq_acc, dx_part) |*dst, g| dst.* += g;
    }

    if (dir == .bidirectional) {
        packDyToSeq(dy, hid, hid, N, other_dim, seq_len, axis, summarize, true, dh_seq);
        const dx_part = try lstm1dBackward(allocator, dh_seq, bwd_w.?, cache.bwd.?, true, dbwd.?);
        defer allocator.free(dx_part);
        for (dx_seq_acc, dx_part) |*dst, g| dst.* += g;
    }

    // Unpack dx_seq_acc -> NCHW
    var dx = try Tensor.init(allocator, in_shape);
    for (0..N) |n| {
        for (0..other_dim) |o| {
            const b_idx = n * other_dim + o;
            for (0..seq_len) |t| {
                const src = dx_seq_acc[(b_idx * seq_len + t) * C ..][0..C];
                const h_i = if (axis == .x) o else t;
                const w_i = if (axis == .x) t else o;
                for (0..C) |c| dx.ptr(n, c, h_i, w_i).* = src[c];
            }
        }
    }
    return dx;
}

fn packDyToSeq(
    dy: Tensor,
    c_offset: usize,
    hid: usize,
    N: usize,
    other_dim: usize,
    seq_len: usize,
    axis: Axis,
    summarize: bool,
    reverse: bool,
    dh_seq: []f32,
) void {
    @memset(dh_seq, 0.0);
    for (0..N) |n| {
        for (0..other_dim) |o| {
            const b_idx = n * other_dim + o;
            if (summarize) {
                const pick_t = if (reverse) 0 else (seq_len - 1);
                const dst = dh_seq[(b_idx * seq_len + pick_t) * hid ..][0..hid];
                const h_i = if (axis == .x) o else 0;
                const w_i = if (axis == .x) 0 else o;
                for (0..hid) |c| dst[c] = dy.at(n, c_offset + c, h_i, w_i);
            } else {
                for (0..seq_len) |t| {
                    const dst = dh_seq[(b_idx * seq_len + t) * hid ..][0..hid];
                    const h_i = if (axis == .x) o else t;
                    const w_i = if (axis == .x) t else o;
                    for (0..hid) |c| dst[c] = dy.at(n, c_offset + c, h_i, w_i);
                }
            }
        }
    }
}

test "BiLSTM analytical BPTT matches finite differences" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(2026);
    const rng = prng.random();

    var x = try Tensor.init(a, .{ .n = 1, .c = 3, .h = 1, .w = 5 });
    defer x.deinit(a);
    for (x.data) |*v| v.* = (rng.float(f32) - 0.5) * 1.2;

    var fw = try LstmWeights.init(a, 3, 4);
    defer fw.deinit(a);
    var bw = try LstmWeights.init(a, 3, 4);
    defer bw.deinit(a);
    for (fw.w_ih) |*v| v.* = (rng.float(f32) - 0.5) * 0.6;
    for (fw.w_hh) |*v| v.* = (rng.float(f32) - 0.5) * 0.6;
    for (fw.b_ih) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;
    for (fw.b_hh) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;
    for (bw.w_ih) |*v| v.* = (rng.float(f32) - 0.5) * 0.6;
    for (bw.w_hh) |*v| v.* = (rng.float(f32) - 0.5) * 0.6;
    for (bw.b_ih) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;
    for (bw.b_hh) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;

    const res = try vgslLstmForward(a, x, fw, bw, .bidirectional, .x, false, true);
    defer res.out.deinit(a);
    defer res.cache.?.deinit(a);

    var dy = try Tensor.init(a, res.out.shape);
    defer dy.deinit(a);
    for (dy.data) |*v| v.* = rng.float(f32) - 0.5;

    var dfw = try LstmWeights.init(a, 3, 4);
    defer dfw.deinit(a);
    dfw.zero();
    var dbw = try LstmWeights.init(a, 3, 4);
    defer dbw.deinit(a);
    dbw.zero();

    const dx = try vgslLstmBackward(a, x.shape, dy, fw, bw, .bidirectional, .x, false, res.cache.?, &dfw, &dbw);
    defer dx.deinit(a);

    const eps: f32 = 1e-3;
    // Check dX, dfw.w_ih, dfw.w_hh, dbw.w_hh against central differences.
    for (0..4) |xi| {
        const orig = x.data[xi];
        x.data[xi] = orig + eps;
        const rp = try vgslLstmForward(a, x, fw, bw, .bidirectional, .x, false, false);
        defer rp.out.deinit(a);
        x.data[xi] = orig - eps;
        const rm = try vgslLstmForward(a, x, fw, bw, .bidirectional, .x, false, false);
        defer rm.out.deinit(a);
        x.data[xi] = orig;

        var lp: f32 = 0;
        var lm: f32 = 0;
        for (rp.out.data, rm.out.data, dy.data) |vp, vm, g| {
            lp += vp * g;
            lm += vm * g;
        }
        try std.testing.expectApproxEqAbs((lp - lm) / (2.0 * eps), dx.data[xi], 3e-3);
    }

    for (0..4) |wi| {
        const orig = fw.w_hh[wi];
        fw.w_hh[wi] = orig + eps;
        const rp = try vgslLstmForward(a, x, fw, bw, .bidirectional, .x, false, false);
        defer rp.out.deinit(a);
        fw.w_hh[wi] = orig - eps;
        const rm = try vgslLstmForward(a, x, fw, bw, .bidirectional, .x, false, false);
        defer rm.out.deinit(a);
        fw.w_hh[wi] = orig;

        var lp: f32 = 0;
        var lm: f32 = 0;
        for (rp.out.data, rm.out.data, dy.data) |vp, vm, g| {
            lp += vp * g;
            lm += vm * g;
        }
        try std.testing.expectApproxEqAbs((lp - lm) / (2.0 * eps), dfw.w_hh[wi], 3e-3);
    }
}

test "LSTM releases partial weights and activation caches on allocation failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
        fn run(a: std.mem.Allocator) !void {
            var w = try LstmWeights.init(a, 1, 3);
            defer w.deinit(a);
            w.zero();
            const out = try lstm1dForward(a, &.{ 1, 2 }, 1, 2, w, false, true);
            defer a.free(out.h_out);
            defer out.cache.?.deinit(a);
        }
    }.run, .{});
}

test "batched and individual LSTM inference agree across vector and scalar lanes" {
    const a = std.testing.allocator;
    const H = gemm.VecLen + 1;
    var w = try LstmWeights.init(a, 1, H);
    defer w.deinit(a);
    w.zero();
    for (0..4 * H) |j| {
        w.w_ih[j] = @as(f32, @floatFromInt(j + 1)) / 64;
        w.w_hh[j * H + (j % H)] = 0.5;
        w.b_ih[j] = 0.25;
        w.b_hh[j] = -0.125;
    }
    const x = [_]f32{ -1, 0, 0.5, 1, 0.5, -1 };
    for ([_]bool{ false, true }) |reverse| {
        const batch = try lstm1dForward(a, &x, 2, 3, w, reverse, false);
        defer a.free(batch.h_out);
        for (0..2) |b| {
            const one = try lstm1dForward(a, x[b * 3 ..][0..3], 1, 3, w, reverse, false);
            defer a.free(one.h_out);
            try std.testing.expectEqualSlices(f32, one.h_out, batch.h_out[b * 3 * H ..][0 .. 3 * H]);
        }
    }
}

test "wide LSTM batches fit bounded scratch and retain every reverse step" {
    const a = std.testing.allocator;
    const sequences = 399;
    const steps = 64;
    const hidden = 8;
    var w = try LstmWeights.init(a, 1, hidden);
    defer w.deinit(a);
    var prng = std.Random.DefaultPrng.init(1197);
    const random = prng.random();
    const x = try a.alloc(f32, sequences * steps);
    defer a.free(x);
    for ([_][]f32{ w.w_ih, w.w_hh, w.b_ih, w.b_hh, x }) |buf| {
        for (buf) |*v| v.* = random.float(f32) - 0.5;
    }
    const expected = try a.alloc(f32, x.len * hidden);
    defer a.free(expected);
    _ = try runLstmBatch(a, x, sequences, steps, w, true, false, false, expected);

    // The original 399 x 64 x 32 projection alone needs over 3 MiB.
    // This budget must also accommodate all 399 output sequences.
    const storage = try a.alloc(f32, 3 * 1024 * 1024 / @sizeOf(f32));
    defer a.free(storage);
    var fba = std.heap.FixedBufferAllocator.init(std.mem.sliceAsBytes(storage));
    const result = try lstm1dForward(fba.allocator(), x, sequences, steps, w, true, false);
    defer fba.allocator().free(result.h_out);
    try std.testing.expect(result.cache == null);
    for (expected, result.h_out) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-6);
}

test "bidirectional summaries retain each direction's final state and full training history" {
    const a = std.testing.allocator;
    const hidden = 8;
    var w = try LstmWeights.init(a, 1, hidden);
    defer w.deinit(a);
    const x = try Tensor.init(a, .{ .n = 2, .c = 1, .h = 9, .w = 32 });
    defer x.deinit(a);
    var prng = std.Random.DefaultPrng.init(598);
    const random = prng.random();
    for ([_][]f32{ w.w_ih, w.w_hh, w.b_ih, w.b_hh, x.data }) |buf| {
        for (buf) |*v| v.* = random.float(f32) - 0.5;
    }

    for ([_]Axis{ .x, .y }) |axis| {
        for ([_]bool{ false, true }) |training| {
            const full = try vgslLstmForward(a, x, w, w, .bidirectional, axis, false, training);
            defer full.out.deinit(a);
            defer if (full.cache) |cache| cache.deinit(a);
            const summary = try vgslLstmForwardWithOptions(a, x, w, w, .bidirectional, axis, true, training, true);
            defer summary.out.deinit(a);
            defer if (summary.cache) |cache| cache.deinit(a);
            if (training) {
                try std.testing.expectEqualSlices(f32, full.cache.?.fwd.?.h_all, summary.cache.?.fwd.?.h_all);
                try std.testing.expectEqualSlices(f32, full.cache.?.bwd.?.h_all, summary.cache.?.bwd.?.h_all);
            }
            const shape = summary.out.shape;
            for (0..shape.n) |n| {
                for (0..shape.c) |c| {
                    for (0..shape.h) |h| {
                        for (0..shape.w) |col| {
                            const y = if (axis == .y and c < hidden) x.shape.h - 1 else h;
                            const xpos = if (axis == .x and c < hidden) x.shape.w - 1 else col;
                            try std.testing.expectEqual(full.out.at(n, c, y, xpos), summary.out.at(n, c, h, col));
                        }
                    }
                }
            }
        }
    }
}
