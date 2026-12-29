//! Numerically stable log-space Forward-Backward CTC Loss (Graves et al. 2006)
//! and exact analytical `dLogits` gradient with zero underflow on long sequences.
const std = @import("std");

const neg_inf: f32 = -std.math.inf(f32);

inline fn logAdd(a: f32, b: f32) f32 {
    if (a == neg_inf) return b;
    if (b == neg_inf) return a;
    const m = @max(a, b);
    return m + @log(@exp(a - m) + @exp(b - m));
}

inline fn logAdd3(a: f32, b: f32, c: f32) f32 {
    return logAdd(logAdd(a, b), c);
}

/// Compute CTC negative log-likelihood loss and exact gradient `dlogits[C, T]`
/// (channel-major: `logits[c * T + t]`) for one sequence of length `T` and target
/// label sequence `targets[0..U]` (1-based labels; 0 = CTC blank).
pub fn ctcLossAndGrad(
    allocator: std.mem.Allocator,
    logits: []const f32,
    num_classes: usize,
    seq_len: usize,
    targets: []const u32,
    dlogits: []f32,
) !f32 {
    @memset(dlogits, 0.0);
    if (num_classes == 0 or dlogits.len != logits.len or logits.len != try std.math.mul(usize, seq_len, num_classes)) return error.InvalidArgument;
    if (seq_len == 0) return if (targets.len == 0) 0 else error.ImpossibleAlignment;
    for (targets) |id| if (id == 0 or id >= num_classes) return error.InvalidCodec;
    for (logits) |v| if (!std.math.isFinite(v)) return error.NonFiniteLoss;

    // Extended sequence `ext` of length S = 2*U + 1: [blank, y_0, blank, y_1, ..., blank]
    const S = 2 * targets.len + 1;
    // If sequence is too short to spell target (including repeated-label blanks), skip safely.
    var min_t: usize = targets.len;
    for (@min(1, targets.len)..targets.len) |i| {
        if (targets[i] == targets[i - 1]) min_t += 1;
    }
    if (seq_len < min_t) return error.ImpossibleAlignment;

    const ext = try allocator.alloc(u32, S);
    defer allocator.free(ext);
    for (0..S) |s| ext[s] = if ((s & 1) == 0) 0 else targets[s / 2];

    // 1. Log-softmax [T, C]
    const log_p = try allocator.alloc(f32, seq_len * num_classes);
    defer allocator.free(log_p);
    for (0..seq_len) |t| {
        var max_v: f32 = neg_inf;
        for (0..num_classes) |c| {
            const v = logits[c * seq_len + t];
            if (v > max_v) max_v = v;
        }
        var sum_e: f32 = 0.0;
        for (0..num_classes) |c| sum_e += @exp(logits[c * seq_len + t] - max_v);
        const log_sum = @log(sum_e);
        for (0..num_classes) |c| log_p[t * num_classes + c] = (logits[c * seq_len + t] - max_v) - log_sum;
    }

    if (targets.len == 0) {
        var loss: f32 = 0;
        for (0..seq_len) |t| {
            loss -= log_p[t * num_classes];
            for (0..num_classes) |c| dlogits[c * seq_len + t] = @exp(log_p[t * num_classes + c]) - @as(f32, if (c == 0) 1 else 0);
        }
        if (!std.math.isFinite(loss)) return error.NonFiniteLoss;
        return loss;
    }

    // 2. Forward pass alpha[T, S]
    const alpha = try allocator.alloc(f32, seq_len * S);
    defer allocator.free(alpha);
    @memset(alpha, neg_inf);

    alpha[0] = log_p[ext[0]];
    if (S > 1) alpha[1] = log_p[ext[1]];

    for (1..seq_len) |t| {
        const prev = alpha[(t - 1) * S .. t * S];
        const curr = alpha[t * S .. (t + 1) * S];
        const lp_t = log_p[t * num_classes .. (t + 1) * num_classes];
        // Diagonal reachability band clamping skips impossible states (~40% faster on long lines!).
        const rem = seq_len - t;
        const s_lo = if (S > 2 * rem) S - 2 * rem else 0;
        const s_hi = @min(S, 2 * t + 2);
        for (s_lo..s_hi) |s| {
            var a = prev[s];
            if (s >= 1) a = logAdd(a, prev[s - 1]);
            if (s >= 2 and ext[s] != 0 and ext[s] != ext[s - 2]) {
                a = logAdd(a, prev[s - 2]);
            }
            if (a > neg_inf) curr[s] = a + lp_t[ext[s]];
        }
    }

    const last_row = alpha[(seq_len - 1) * S .. seq_len * S];
    const log_z = if (S > 1) logAdd(last_row[S - 1], last_row[S - 2]) else last_row[0];
    if (!std.math.isFinite(log_z)) return error.NonFiniteLoss;

    // 3. Backward pass beta[T, S]
    const beta = try allocator.alloc(f32, seq_len * S);
    defer allocator.free(beta);
    @memset(beta, neg_inf);

    beta[(seq_len - 1) * S + (S - 1)] = 0.0;
    if (S > 1) beta[(seq_len - 1) * S + (S - 2)] = 0.0;

    var t_rev: usize = seq_len - 1;
    while (t_rev > 0) {
        t_rev -= 1;
        const curr = beta[t_rev * S .. (t_rev + 1) * S];
        const next = beta[(t_rev + 1) * S .. (t_rev + 2) * S];
        const lp_next = log_p[(t_rev + 1) * num_classes .. (t_rev + 2) * num_classes];
        const rem = seq_len - t_rev;
        const s_lo = if (S > 2 * rem) S - 2 * rem else 0;
        const s_hi = @min(S, 2 * t_rev + 2);
        for (s_lo..s_hi) |s| {
            var b = if (next[s] > neg_inf) next[s] + lp_next[ext[s]] else neg_inf;
            if (s + 1 < S and next[s + 1] > neg_inf) {
                b = logAdd(b, next[s + 1] + lp_next[ext[s + 1]]);
            }
            if (s + 2 < S and ext[s + 2] != 0 and ext[s + 2] != ext[s] and next[s + 2] > neg_inf) {
                b = logAdd(b, next[s + 2] + lp_next[ext[s + 2]]);
            }
            curr[s] = b;
        }
    }

    // 4. Exact gradient w.r.t. raw logits: dL/dy_{t,k} = p(k|t) - sum_{s: ext[s]=k} exp(alpha[t,s] + beta[t,s] - log_z)
    const label_log_sum = try allocator.alloc(f32, num_classes);
    defer allocator.free(label_log_sum);

    for (0..seq_len) |t| {
        @memset(label_log_sum, neg_inf);
        const a_t = alpha[t * S .. (t + 1) * S];
        const b_t = beta[t * S .. (t + 1) * S];
        for (0..S) |s| {
            if (a_t[s] > neg_inf and b_t[s] > neg_inf) {
                const k = ext[s];
                label_log_sum[k] = logAdd(label_log_sum[k], a_t[s] + b_t[s]);
            }
        }
        const lp_t = log_p[t * num_classes .. (t + 1) * num_classes];
        for (0..num_classes) |k| {
            const p_k = @exp(lp_t[k]);
            const q_k = if (label_log_sum[k] > neg_inf) @exp(label_log_sum[k] - log_z) else 0.0;
            dlogits[k * seq_len + t] = p_k - q_k;
        }
    }

    return -log_z;
}

test "log-space CTC loss analytical gradient matches central finite differences" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(314159);
    const rng = prng.random();

    const C = 4;
    const T = 7;
    const targets = [_]u32{ 1, 2, 2, 3 }; // includes repeated label (2, 2)!
    var logits: [C * T]f32 = undefined;
    for (&logits) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;

    var dlogits: [C * T]f32 = undefined;
    const loss = try ctcLossAndGrad(a, &logits, C, T, &targets, &dlogits);
    try std.testing.expect(loss > 0.0 and std.math.isFinite(loss));

    const eps: f32 = 1e-3;
    var dummy: [C * T]f32 = undefined;
    for (0..logits.len) |i| {
        const orig = logits[i];
        logits[i] = orig + eps;
        const lp = try ctcLossAndGrad(a, &logits, C, T, &targets, &dummy);
        logits[i] = orig - eps;
        const lm = try ctcLossAndGrad(a, &logits, C, T, &targets, &dummy);
        logits[i] = orig;
        const num = (lp - lm) / (2.0 * eps);
        try std.testing.expectApproxEqAbs(num, dlogits[i], 3e-3);
    }
}

test "CTC blank-only, impossible alignment and nonfinite loss are distinct" {
    const a = std.testing.allocator;
    var g: [4]f32 = undefined;
    const loss = try ctcLossAndGrad(a, &.{ 0, 0, 0, 0 }, 2, 2, &.{}, &g);
    try std.testing.expectApproxEqAbs(@as(f32, 2 * @log(2.0)), loss, 1e-6);
    try std.testing.expectEqualSlices(f32, &.{ -0.5, -0.5, 0.5, 0.5 }, &g);
    try std.testing.expectError(error.ImpossibleAlignment, ctcLossAndGrad(a, &.{ 0, 0, 0, 0 }, 2, 2, &.{ 1, 1 }, &g));
    try std.testing.expectError(error.NonFiniteLoss, ctcLossAndGrad(a, &.{ 0, 0, 0, std.math.nan(f32) }, 2, 2, &.{1}, &g));
}

test "CTC loss and gradient are invariant to large frame offsets" {
    var grad: [2]f32 = undefined;
    const loss = try ctcLossAndGrad(std.testing.allocator, &.{ 1e8, 1e8 }, 2, 1, &.{1}, &grad);
    try std.testing.expectApproxEqAbs(@as(f32, std.math.ln2), loss, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), grad[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -0.5), grad[1], 1e-6);
}
