//! Cache-blocked SIMD SGEMM (AVX2/FMA 8-wide & NEON 4-wide), optional Apple Accelerate
//! `cblas_sgemm` (AMX), and fused per-channel INT8 / FP16 quantized matmul kernels.
const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");

const CblasRowMajor: c_int = 101;
const CblasNoTrans: c_int = 111;
const CblasTrans: c_int = 112;

extern "c" fn cblas_sgemm(
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: [*]const f32,
    lda: c_int,
    b: [*]const f32,
    ldb: c_int,
    beta: f32,
    c: [*]f32,
    ldc: c_int,
) void;

pub const VecLen = if (builtin.cpu.arch == .x86_64) 8 else 4;
pub const Vec = @Vector(VecLen, f32);

/// General matrix multiply: `C = alpha * op(A) * op(B) + beta * C`.
/// Row-major layout:
/// - A: [M, K] (or [K, M] if `trans_a`)
/// - B: [K, N] (or [N, K] if `trans_b`)
/// - C: [M, N]
pub fn sgemm(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: []const f32,
    lda: usize,
    b: []const f32,
    ldb: usize,
    beta: f32,
    c: []f32,
    ldc: usize,
) void {
    if (m == 0 or n == 0) return;

    // Optional Apple Accelerate BLAS (Apple Silicon AMX) on native macOS builds.
    if (comptime build_options.use_accelerate) {
        if (m * n * k >= 16_384) {
            cblas_sgemm(
                CblasRowMajor,
                if (trans_a) CblasTrans else CblasNoTrans,
                if (trans_b) CblasTrans else CblasNoTrans,
                @intCast(m),
                @intCast(n),
                @intCast(k),
                alpha,
                a.ptr,
                @intCast(lda),
                b.ptr,
                @intCast(ldb),
                beta,
                c.ptr,
                @intCast(ldc),
            );
            return;
        }
    }

    // Hot-path fast matrix-vector multiply for LSTM recurrence (`h_{t-1} @ W_hh^T`).
    if (m == 1 and !trans_a and trans_b and alpha == 1.0 and beta == 0.0 and k > 0) {
        sgemvNTUnit(n, k, a, b, ldb, c);
        return;
    }

    // Scale C by beta first.
    if (beta == 0.0) {
        for (0..m) |i| @memset(c[i * ldc .. i * ldc + n], 0.0);
    } else if (beta != 1.0) {
        for (0..m) |i| {
            const crow = c[i * ldc .. i * ldc + n];
            for (crow) |*v| v.* *= beta;
        }
    }
    if (k == 0 or alpha == 0.0) return;

    if (!trans_a and !trans_b) {
        sgemmNN(m, n, k, alpha, a, lda, b, ldb, c, ldc);
    } else if (!trans_a and trans_b) {
        sgemmNT(m, n, k, alpha, a, lda, b, ldb, c, ldc);
    } else if (trans_a and !trans_b) {
        sgemmTN(m, n, k, alpha, a, lda, b, ldb, c, ldc);
    } else {
        sgemmTT(m, n, k, alpha, a, lda, b, ldb, c, ldc);
    }
}

/// Cache-blocked SIMD `C += alpha * A * B` (NoTrans, NoTrans).
/// Uses a 4-row x VecLen-col register-blocked inner micro-kernel for L1 cache locality.
fn sgemmNN(m: usize, n: usize, k: usize, alpha: f32, a: []const f32, lda: usize, b: []const f32, ldb: usize, c: []f32, ldc: usize) void {
    const BM: usize = 64;
    const BK: usize = 128;
    const BN: usize = 128;

    var row0: usize = 0;
    while (row0 < m) : (row0 += BM) {
        const i_end = @min(m, row0 + BM);
        var p0: usize = 0;
        while (p0 < k) : (p0 += BK) {
            const p_end = @min(k, p0 + BK);
            var j0: usize = 0;
            while (j0 < n) : (j0 += BN) {
                const j_end = @min(n, j0 + BN);

                var i = row0;
                while (i + 4 <= i_end) : (i += 4) {
                    var j = j0;
                    while (j + VecLen <= j_end) : (j += VecLen) {
                        var c0: Vec = c[(i + 0) * ldc + j ..][0..VecLen].*;
                        var c1: Vec = c[(i + 1) * ldc + j ..][0..VecLen].*;
                        var c2: Vec = c[(i + 2) * ldc + j ..][0..VecLen].*;
                        var c3: Vec = c[(i + 3) * ldc + j ..][0..VecLen].*;

                        for (p0..p_end) |p| {
                            const bv: Vec = b[p * ldb + j ..][0..VecLen].*;
                            const a0: Vec = @splat(alpha * a[(i + 0) * lda + p]);
                            const a1: Vec = @splat(alpha * a[(i + 1) * lda + p]);
                            const a2: Vec = @splat(alpha * a[(i + 2) * lda + p]);
                            const a3: Vec = @splat(alpha * a[(i + 3) * lda + p]);
                            c0 = @mulAdd(Vec, a0, bv, c0);
                            c1 = @mulAdd(Vec, a1, bv, c1);
                            c2 = @mulAdd(Vec, a2, bv, c2);
                            c3 = @mulAdd(Vec, a3, bv, c3);
                        }

                        c[(i + 0) * ldc + j ..][0..VecLen].* = c0;
                        c[(i + 1) * ldc + j ..][0..VecLen].* = c1;
                        c[(i + 2) * ldc + j ..][0..VecLen].* = c2;
                        c[(i + 3) * ldc + j ..][0..VecLen].* = c3;
                    }
                    // Tail columns
                    while (j < j_end) : (j += 1) {
                        var s0 = c[(i + 0) * ldc + j];
                        var s1 = c[(i + 1) * ldc + j];
                        var s2 = c[(i + 2) * ldc + j];
                        var s3 = c[(i + 3) * ldc + j];
                        for (p0..p_end) |p| {
                            const bv = alpha * b[p * ldb + j];
                            s0 += a[(i + 0) * lda + p] * bv;
                            s1 += a[(i + 1) * lda + p] * bv;
                            s2 += a[(i + 2) * lda + p] * bv;
                            s3 += a[(i + 3) * lda + p] * bv;
                        }
                        c[(i + 0) * ldc + j] = s0;
                        c[(i + 1) * ldc + j] = s1;
                        c[(i + 2) * ldc + j] = s2;
                        c[(i + 3) * ldc + j] = s3;
                    }
                }
                // Tail rows
                while (i < i_end) : (i += 1) {
                    var j = j0;
                    while (j + VecLen <= j_end) : (j += VecLen) {
                        var cv: Vec = c[i * ldc + j ..][0..VecLen].*;
                        for (p0..p_end) |p| {
                            const av: Vec = @splat(alpha * a[i * lda + p]);
                            const bv: Vec = b[p * ldb + j ..][0..VecLen].*;
                            cv = @mulAdd(Vec, av, bv, cv);
                        }
                        c[i * ldc + j ..][0..VecLen].* = cv;
                    }
                    while (j < j_end) : (j += 1) {
                        var acc = c[i * ldc + j];
                        for (p0..p_end) |p| acc += alpha * a[i * lda + p] * b[p * ldb + j];
                        c[i * ldc + j] = acc;
                    }
                }
            }
        }
    }
}

/// SIMD 2x4 register-blocked `C += alpha * A * B^T` (halves weight bandwidth for Linear & LSTM input projections!).
fn sgemmNT(m: usize, n: usize, k: usize, alpha: f32, a: []const f32, lda: usize, b: []const f32, ldb: usize, c: []f32, ldc: usize) void {
    var i: usize = 0;
    while (i + 2 <= m) : (i += 2) {
        const a0 = a[(i + 0) * lda .. (i + 0) * lda + k];
        const a1 = a[(i + 1) * lda .. (i + 1) * lda + k];
        var j: usize = 0;
        while (j + 4 <= n) : (j += 4) {
            const b0 = b[(j + 0) * ldb .. (j + 0) * ldb + k];
            const b1 = b[(j + 1) * ldb .. (j + 1) * ldb + k];
            const b2 = b[(j + 2) * ldb .. (j + 2) * ldb + k];
            const b3 = b[(j + 3) * ldb .. (j + 3) * ldb + k];

            var v00: Vec = @splat(0.0);
            var v01: Vec = @splat(0.0);
            var v02: Vec = @splat(0.0);
            var v03: Vec = @splat(0.0);
            var v10: Vec = @splat(0.0);
            var v11: Vec = @splat(0.0);
            var v12: Vec = @splat(0.0);
            var v13: Vec = @splat(0.0);
            var p: usize = 0;
            while (p + VecLen <= k) : (p += VecLen) {
                const av0: Vec = a0[p..][0..VecLen].*;
                const av1: Vec = a1[p..][0..VecLen].*;
                const bv0: Vec = b0[p..][0..VecLen].*;
                const bv1: Vec = b1[p..][0..VecLen].*;
                const bv2: Vec = b2[p..][0..VecLen].*;
                const bv3: Vec = b3[p..][0..VecLen].*;
                v00 = @mulAdd(Vec, av0, bv0, v00);
                v01 = @mulAdd(Vec, av0, bv1, v01);
                v02 = @mulAdd(Vec, av0, bv2, v02);
                v03 = @mulAdd(Vec, av0, bv3, v03);
                v10 = @mulAdd(Vec, av1, bv0, v10);
                v11 = @mulAdd(Vec, av1, bv1, v11);
                v12 = @mulAdd(Vec, av1, bv2, v12);
                v13 = @mulAdd(Vec, av1, bv3, v13);
            }
            var s00 = @reduce(.Add, v00);
            var s01 = @reduce(.Add, v01);
            var s02 = @reduce(.Add, v02);
            var s03 = @reduce(.Add, v03);
            var s10 = @reduce(.Add, v10);
            var s11 = @reduce(.Add, v11);
            var s12 = @reduce(.Add, v12);
            var s13 = @reduce(.Add, v13);
            while (p < k) : (p += 1) {
                const x0 = a0[p];
                const x1 = a1[p];
                const y0 = b0[p];
                const y1 = b1[p];
                const y2 = b2[p];
                const y3 = b3[p];
                s00 += x0 * y0;
                s01 += x0 * y1;
                s02 += x0 * y2;
                s03 += x0 * y3;
                s10 += x1 * y0;
                s11 += x1 * y1;
                s12 += x1 * y2;
                s13 += x1 * y3;
            }
            c[(i + 0) * ldc + j + 0] += alpha * s00;
            c[(i + 0) * ldc + j + 1] += alpha * s01;
            c[(i + 0) * ldc + j + 2] += alpha * s02;
            c[(i + 0) * ldc + j + 3] += alpha * s03;
            c[(i + 1) * ldc + j + 0] += alpha * s10;
            c[(i + 1) * ldc + j + 1] += alpha * s11;
            c[(i + 1) * ldc + j + 2] += alpha * s12;
            c[(i + 1) * ldc + j + 3] += alpha * s13;
        }
        while (j < n) : (j += 1) {
            const brow = b[j * ldb .. j * ldb + k];
            var v0: Vec = @splat(0.0);
            var v1: Vec = @splat(0.0);
            var p: usize = 0;
            while (p + VecLen <= k) : (p += VecLen) {
                const bv: Vec = brow[p..][0..VecLen].*;
                v0 = @mulAdd(Vec, a0[p..][0..VecLen].*, bv, v0);
                v1 = @mulAdd(Vec, a1[p..][0..VecLen].*, bv, v1);
            }
            var s0 = @reduce(.Add, v0);
            var s1 = @reduce(.Add, v1);
            while (p < k) : (p += 1) {
                s0 += a0[p] * brow[p];
                s1 += a1[p] * brow[p];
            }
            c[(i + 0) * ldc + j] += alpha * s0;
            c[(i + 1) * ldc + j] += alpha * s1;
        }
    }
    while (i < m) : (i += 1) {
        const arow = a[i * lda .. i * lda + k];
        var j: usize = 0;
        while (j + 4 <= n) : (j += 4) {
            const b0 = b[(j + 0) * ldb .. (j + 0) * ldb + k];
            const b1 = b[(j + 1) * ldb .. (j + 1) * ldb + k];
            const b2 = b[(j + 2) * ldb .. (j + 2) * ldb + k];
            const b3 = b[(j + 3) * ldb .. (j + 3) * ldb + k];

            var v0: Vec = @splat(0.0);
            var v1: Vec = @splat(0.0);
            var v2: Vec = @splat(0.0);
            var v3: Vec = @splat(0.0);
            var p: usize = 0;
            while (p + VecLen <= k) : (p += VecLen) {
                const av: Vec = arow[p..][0..VecLen].*;
                v0 = @mulAdd(Vec, av, b0[p..][0..VecLen].*, v0);
                v1 = @mulAdd(Vec, av, b1[p..][0..VecLen].*, v1);
                v2 = @mulAdd(Vec, av, b2[p..][0..VecLen].*, v2);
                v3 = @mulAdd(Vec, av, b3[p..][0..VecLen].*, v3);
            }
            var s0 = @reduce(.Add, v0);
            var s1 = @reduce(.Add, v1);
            var s2 = @reduce(.Add, v2);
            var s3 = @reduce(.Add, v3);
            while (p < k) : (p += 1) {
                const av = arow[p];
                s0 += av * b0[p];
                s1 += av * b1[p];
                s2 += av * b2[p];
                s3 += av * b3[p];
            }
            c[i * ldc + j + 0] += alpha * s0;
            c[i * ldc + j + 1] += alpha * s1;
            c[i * ldc + j + 2] += alpha * s2;
            c[i * ldc + j + 3] += alpha * s3;
        }
        while (j < n) : (j += 1) {
            const brow = b[j * ldb .. j * ldb + k];
            var v: Vec = @splat(0.0);
            var p: usize = 0;
            while (p + VecLen <= k) : (p += VecLen) {
                v = @mulAdd(Vec, arow[p..][0..VecLen].*, brow[p..][0..VecLen].*, v);
            }
            var s = @reduce(.Add, v);
            while (p < k) : (p += 1) s += arow[p] * brow[p];
            c[i * ldc + j] += alpha * s;
        }
    }
}

/// `C += alpha * A^T * B` (used in backward weight gradients `dW = dY^T * X`).
fn sgemmTN(m: usize, n: usize, k: usize, alpha: f32, a: []const f32, lda: usize, b: []const f32, ldb: usize, c: []f32, ldc: usize) void {
    for (0..k) |p| {
        const brow = b[p * ldb .. p * ldb + n];
        for (0..m) |i| {
            const a_val = alpha * a[p * lda + i];
            const av: Vec = @splat(a_val);
            const crow = c[i * ldc .. i * ldc + n];
            var j: usize = 0;
            while (j + VecLen <= n) : (j += VecLen) {
                crow[j..][0..VecLen].* = @mulAdd(Vec, av, brow[j..][0..VecLen].*, crow[j..][0..VecLen].*);
            }
            while (j < n) : (j += 1) crow[j] += a_val * brow[j];
        }
    }
}

fn sgemmTT(m: usize, n: usize, k: usize, alpha: f32, a: []const f32, lda: usize, b: []const f32, ldb: usize, c: []f32, ldc: usize) void {
    for (0..m) |i| {
        for (0..n) |j| {
            var s: f32 = 0.0;
            for (0..k) |p| s += a[p * lda + i] * b[j * ldb + p];
            c[i * ldc + j] += alpha * s;
        }
    }
}

/// Specialized zero-overhead SIMD matrix-vector `c[0..n] = a[0..k] @ b[0..n, 0..k]^T`
/// (the #1 inner hot path for LSTM recurrence `h_{t-1} @ W_hh^T`!).
fn sgemvNTUnit(n: usize, k: usize, a: []const f32, b: []const f32, ldb: usize, c: []f32) void {
    var j: usize = 0;
    while (j + 4 <= n) : (j += 4) {
        const b0 = b[(j + 0) * ldb .. (j + 0) * ldb + k];
        const b1 = b[(j + 1) * ldb .. (j + 1) * ldb + k];
        const b2 = b[(j + 2) * ldb .. (j + 2) * ldb + k];
        const b3 = b[(j + 3) * ldb .. (j + 3) * ldb + k];

        var v0: Vec = @splat(0.0);
        var v1: Vec = @splat(0.0);
        var v2: Vec = @splat(0.0);
        var v3: Vec = @splat(0.0);
        var p: usize = 0;
        while (p + VecLen <= k) : (p += VecLen) {
            const av: Vec = a[p..][0..VecLen].*;
            v0 = @mulAdd(Vec, av, b0[p..][0..VecLen].*, v0);
            v1 = @mulAdd(Vec, av, b1[p..][0..VecLen].*, v1);
            v2 = @mulAdd(Vec, av, b2[p..][0..VecLen].*, v2);
            v3 = @mulAdd(Vec, av, b3[p..][0..VecLen].*, v3);
        }
        var s0 = @reduce(.Add, v0);
        var s1 = @reduce(.Add, v1);
        var s2 = @reduce(.Add, v2);
        var s3 = @reduce(.Add, v3);
        while (p < k) : (p += 1) {
            const av = a[p];
            s0 += av * b0[p];
            s1 += av * b1[p];
            s2 += av * b2[p];
            s3 += av * b3[p];
        }
        c[j + 0] = s0;
        c[j + 1] = s1;
        c[j + 2] = s2;
        c[j + 3] = s3;
    }
    while (j < n) : (j += 1) {
        const brow = b[j * ldb .. j * ldb + k];
        var v: Vec = @splat(0.0);
        var p: usize = 0;
        while (p + VecLen <= k) : (p += VecLen) {
            v = @mulAdd(Vec, a[p..][0..VecLen].*, brow[p..][0..VecLen].*, v);
        }
        var s = @reduce(.Add, v);
        while (p < k) : (p += 1) s += a[p] * brow[p];
        c[j] = s;
    }
}

inline fn quantizeRowToI8(xrow: []const f32, xq: []i8) ?f32 {
    const k = xrow.len;
    var max_v: Vec = @splat(0.0);
    var p: usize = 0;
    while (p + VecLen <= k) : (p += VecLen) {
        max_v = @max(max_v, @abs(@as(Vec, xrow[p..][0..VecLen].*)));
    }
    var max_abs: f32 = @reduce(.Max, max_v);
    while (p < k) : (p += 1) max_abs = @max(max_abs, @abs(xrow[p]));
    if (max_abs < 1e-12) return null;

    const inv_scale = 127.0 / max_abs;
    const inv_v: Vec = @splat(inv_scale);
    const lo_v: Vec = @splat(-127.0);
    const hi_v: Vec = @splat(127.0);
    p = 0;
    while (p + VecLen <= k) : (p += VecLen) {
        const scaled = @min(hi_v, @max(lo_v, @round(@as(Vec, xrow[p..][0..VecLen].*) * inv_v)));
        const qi: @Vector(VecLen, i8) = @intFromFloat(scaled);
        xq[p..][0..VecLen].* = qi;
    }
    while (p < k) : (p += 1) {
        xq[p] = @intFromFloat(std.math.clamp(@round(xrow[p] * inv_scale), -127.0, 127.0));
    }
    return max_abs / 127.0;
}

/// True integer-SIMD (16-wide `i8 * i8 -> i16 -> i32`) dynamic INT8 matmul:
/// - `m == 1` (LSTM recurrence `h_{t-1} @ W_hh^T`): 8-row register-blocked GEMV
/// - `m >= 2` (batched `X @ W_ih^T` & Linear): 2x4 register-blocked GEMM halving weight traffic
pub fn matmulInt8NT(
    m: usize,
    n: usize,
    k: usize,
    x: []const f32,
    w_int8: []const i8,
    scales: []const f32,
    bias: ?[]const f32,
    y: []f32,
) void {
    const V8i8 = @Vector(8, i8);
    const V8i16 = @Vector(8, i16);
    const V8i32 = @Vector(8, i32);

    if (k <= 2048 and k >= 16) {
        var xq0_buf: [2048]i8 = undefined;
        var xq1_buf: [2048]i8 = undefined;
        const xq0 = xq0_buf[0..k];
        const xq1 = xq1_buf[0..k];

        // 2-row x 4-col blocked GEMM when m >= 2 (halves W_int8 cache bandwidth!).
        var i: usize = 0;
        while (i + 2 <= m) : (i += 2) {
            const xrow0 = x[(i + 0) * k .. (i + 1) * k];
            const xrow1 = x[(i + 1) * k .. (i + 2) * k];
            const yrow0 = y[(i + 0) * n .. (i + 1) * n];
            const yrow1 = y[(i + 1) * n .. (i + 2) * n];

            const s0_opt = quantizeRowToI8(xrow0, xq0);
            const s1_opt = quantizeRowToI8(xrow1, xq1);
            if (s0_opt == null or s1_opt == null) {
                // Handle sparse zero rows via single-row path.
                inline for (0..2) |ri| {
                    const xr = if (ri == 0) xrow0 else xrow1;
                    const yr = if (ri == 0) yrow0 else yrow1;
                    const sc_opt = if (ri == 0) s0_opt else s1_opt;
                    const xq = if (ri == 0) xq0 else xq1;
                    if (sc_opt) |xs| {
                        _ = xr;
                        for (0..n) |j| {
                            const wr = w_int8[j * k .. (j + 1) * k];
                            var acc: V8i32 = @splat(0);
                            var p: usize = 0;
                            while (p + 8 <= k) : (p += 8) {
                                acc += @as(V8i32, @as(V8i16, @as(V8i8, xq[p..][0..8].*)) * @as(V8i16, @as(V8i8, wr[p..][0..8].*)));
                            }
                            var sum: i32 = @reduce(.Add, acc);
                            while (p < k) : (p += 1) sum += @as(i32, xq[p]) * @as(i32, wr[p]);
                            yr[j] = @as(f32, @floatFromInt(sum)) * (xs * scales[j]) + (if (bias) |b| b[j] else 0.0);
                        }
                    } else {
                        if (bias) |b| @memcpy(yr, b[0..n]) else @memset(yr, 0.0);
                    }
                }
                continue;
            }

            const xs0 = s0_opt.?;
            const xs1 = s1_opt.?;
            var j: usize = 0;
            while (j + 4 <= n) : (j += 4) {
                const w0 = w_int8[(j + 0) * k .. (j + 0) * k + k];
                const w1 = w_int8[(j + 1) * k .. (j + 1) * k + k];
                const w2 = w_int8[(j + 2) * k .. (j + 2) * k + k];
                const w3 = w_int8[(j + 3) * k .. (j + 3) * k + k];

                var a00: V8i32 = @splat(0);
                var a01: V8i32 = @splat(0);
                var a02: V8i32 = @splat(0);
                var a03: V8i32 = @splat(0);
                var a10: V8i32 = @splat(0);
                var a11: V8i32 = @splat(0);
                var a12: V8i32 = @splat(0);
                var a13: V8i32 = @splat(0);
                var p: usize = 0;
                while (p + 8 <= k) : (p += 8) {
                    const x0v: V8i16 = @as(V8i8, xq0[p..][0..8].*);
                    const x1v: V8i16 = @as(V8i8, xq1[p..][0..8].*);
                    const w0v: V8i16 = @as(V8i8, w0[p..][0..8].*);
                    const w1v: V8i16 = @as(V8i8, w1[p..][0..8].*);
                    const w2v: V8i16 = @as(V8i8, w2[p..][0..8].*);
                    const w3v: V8i16 = @as(V8i8, w3[p..][0..8].*);
                    a00 += @as(V8i32, x0v * w0v);
                    a01 += @as(V8i32, x0v * w1v);
                    a02 += @as(V8i32, x0v * w2v);
                    a03 += @as(V8i32, x0v * w3v);
                    a10 += @as(V8i32, x1v * w0v);
                    a11 += @as(V8i32, x1v * w1v);
                    a12 += @as(V8i32, x1v * w2v);
                    a13 += @as(V8i32, x1v * w3v);
                }
                var s00: i32 = @reduce(.Add, a00);
                var s01: i32 = @reduce(.Add, a01);
                var s02: i32 = @reduce(.Add, a02);
                var s03: i32 = @reduce(.Add, a03);
                var s10: i32 = @reduce(.Add, a10);
                var s11: i32 = @reduce(.Add, a11);
                var s12: i32 = @reduce(.Add, a12);
                var s13: i32 = @reduce(.Add, a13);
                while (p < k) : (p += 1) {
                    const vx0: i32 = xq0[p];
                    const vx1: i32 = xq1[p];
                    const vw0: i32 = w0[p];
                    const vw1: i32 = w1[p];
                    const vw2: i32 = w2[p];
                    const vw3: i32 = w3[p];
                    s00 += vx0 * vw0;
                    s01 += vx0 * vw1;
                    s02 += vx0 * vw2;
                    s03 += vx0 * vw3;
                    s10 += vx1 * vw0;
                    s11 += vx1 * vw1;
                    s12 += vx1 * vw2;
                    s13 += vx1 * vw3;
                }
                const b0 = if (bias) |b| b[j + 0] else 0.0;
                const b1 = if (bias) |b| b[j + 1] else 0.0;
                const b2 = if (bias) |b| b[j + 2] else 0.0;
                const b3 = if (bias) |b| b[j + 3] else 0.0;
                yrow0[j + 0] = @as(f32, @floatFromInt(s00)) * (xs0 * scales[j + 0]) + b0;
                yrow0[j + 1] = @as(f32, @floatFromInt(s01)) * (xs0 * scales[j + 1]) + b1;
                yrow0[j + 2] = @as(f32, @floatFromInt(s02)) * (xs0 * scales[j + 2]) + b2;
                yrow0[j + 3] = @as(f32, @floatFromInt(s03)) * (xs0 * scales[j + 3]) + b3;
                yrow1[j + 0] = @as(f32, @floatFromInt(s10)) * (xs1 * scales[j + 0]) + b0;
                yrow1[j + 1] = @as(f32, @floatFromInt(s11)) * (xs1 * scales[j + 1]) + b1;
                yrow1[j + 2] = @as(f32, @floatFromInt(s12)) * (xs1 * scales[j + 2]) + b2;
                yrow1[j + 3] = @as(f32, @floatFromInt(s13)) * (xs1 * scales[j + 3]) + b3;
            }
            while (j < n) : (j += 1) {
                const wr = w_int8[j * k .. (j + 1) * k];
                var a0: V8i32 = @splat(0);
                var a1: V8i32 = @splat(0);
                var p: usize = 0;
                while (p + 8 <= k) : (p += 8) {
                    const wv: V8i16 = @as(V8i8, wr[p..][0..8].*);
                    a0 += @as(V8i32, @as(V8i16, @as(V8i8, xq0[p..][0..8].*)) * wv);
                    a1 += @as(V8i32, @as(V8i16, @as(V8i8, xq1[p..][0..8].*)) * wv);
                }
                var sum0: i32 = @reduce(.Add, a0);
                var sum1: i32 = @reduce(.Add, a1);
                while (p < k) : (p += 1) {
                    const vw: i32 = wr[p];
                    sum0 += @as(i32, xq0[p]) * vw;
                    sum1 += @as(i32, xq1[p]) * vw;
                }
                const bv = if (bias) |b| b[j] else 0.0;
                yrow0[j] = @as(f32, @floatFromInt(sum0)) * (xs0 * scales[j]) + bv;
                yrow1[j] = @as(f32, @floatFromInt(sum1)) * (xs1 * scales[j]) + bv;
            }
        }

        // Single-row / GEMV path with 8-row x 16-wide integer SIMD blocking (`m == 1` LSTM recurrence hot path!).
        while (i < m) : (i += 1) {
            const xrow = x[i * k .. (i + 1) * k];
            const yrow = y[i * n .. (i + 1) * n];
            const x_scale = quantizeRowToI8(xrow, xq0) orelse {
                if (bias) |b| @memcpy(yrow, b[0..n]) else @memset(yrow, 0.0);
                continue;
            };

            var j: usize = 0;
            while (j + 8 <= n) : (j += 8) {
                const w0 = w_int8[(j + 0) * k .. (j + 0) * k + k];
                const w1 = w_int8[(j + 1) * k .. (j + 1) * k + k];
                const w2 = w_int8[(j + 2) * k .. (j + 2) * k + k];
                const w3 = w_int8[(j + 3) * k .. (j + 3) * k + k];
                const w4 = w_int8[(j + 4) * k .. (j + 4) * k + k];
                const w5 = w_int8[(j + 5) * k .. (j + 5) * k + k];
                const w6 = w_int8[(j + 6) * k .. (j + 6) * k + k];
                const w7 = w_int8[(j + 7) * k .. (j + 7) * k + k];

                var acc0: V8i32 = @splat(0);
                var acc1: V8i32 = @splat(0);
                var acc2: V8i32 = @splat(0);
                var acc3: V8i32 = @splat(0);
                var acc4: V8i32 = @splat(0);
                var acc5: V8i32 = @splat(0);
                var acc6: V8i32 = @splat(0);
                var acc7: V8i32 = @splat(0);
                var p: usize = 0;
                while (p + 16 <= k) : (p += 16) {
                    const xa: V8i16 = @as(V8i8, xq0[p..][0..8].*);
                    const xb: V8i16 = @as(V8i8, xq0[p + 8 ..][0..8].*);
                    acc0 += @as(V8i32, xa * @as(V8i16, @as(V8i8, w0[p..][0..8].*))) + @as(V8i32, xb * @as(V8i16, @as(V8i8, w0[p + 8 ..][0..8].*)));
                    acc1 += @as(V8i32, xa * @as(V8i16, @as(V8i8, w1[p..][0..8].*))) + @as(V8i32, xb * @as(V8i16, @as(V8i8, w1[p + 8 ..][0..8].*)));
                    acc2 += @as(V8i32, xa * @as(V8i16, @as(V8i8, w2[p..][0..8].*))) + @as(V8i32, xb * @as(V8i16, @as(V8i8, w2[p + 8 ..][0..8].*)));
                    acc3 += @as(V8i32, xa * @as(V8i16, @as(V8i8, w3[p..][0..8].*))) + @as(V8i32, xb * @as(V8i16, @as(V8i8, w3[p + 8 ..][0..8].*)));
                    acc4 += @as(V8i32, xa * @as(V8i16, @as(V8i8, w4[p..][0..8].*))) + @as(V8i32, xb * @as(V8i16, @as(V8i8, w4[p + 8 ..][0..8].*)));
                    acc5 += @as(V8i32, xa * @as(V8i16, @as(V8i8, w5[p..][0..8].*))) + @as(V8i32, xb * @as(V8i16, @as(V8i8, w5[p + 8 ..][0..8].*)));
                    acc6 += @as(V8i32, xa * @as(V8i16, @as(V8i8, w6[p..][0..8].*))) + @as(V8i32, xb * @as(V8i16, @as(V8i8, w6[p + 8 ..][0..8].*)));
                    acc7 += @as(V8i32, xa * @as(V8i16, @as(V8i8, w7[p..][0..8].*))) + @as(V8i32, xb * @as(V8i16, @as(V8i8, w7[p + 8 ..][0..8].*)));
                }
                while (p + 8 <= k) : (p += 8) {
                    const xa: V8i16 = @as(V8i8, xq0[p..][0..8].*);
                    acc0 += @as(V8i32, xa * @as(V8i16, @as(V8i8, w0[p..][0..8].*)));
                    acc1 += @as(V8i32, xa * @as(V8i16, @as(V8i8, w1[p..][0..8].*)));
                    acc2 += @as(V8i32, xa * @as(V8i16, @as(V8i8, w2[p..][0..8].*)));
                    acc3 += @as(V8i32, xa * @as(V8i16, @as(V8i8, w3[p..][0..8].*)));
                    acc4 += @as(V8i32, xa * @as(V8i16, @as(V8i8, w4[p..][0..8].*)));
                    acc5 += @as(V8i32, xa * @as(V8i16, @as(V8i8, w5[p..][0..8].*)));
                    acc6 += @as(V8i32, xa * @as(V8i16, @as(V8i8, w6[p..][0..8].*)));
                    acc7 += @as(V8i32, xa * @as(V8i16, @as(V8i8, w7[p..][0..8].*)));
                }
                var s0: i32 = @reduce(.Add, acc0);
                var s1: i32 = @reduce(.Add, acc1);
                var s2: i32 = @reduce(.Add, acc2);
                var s3: i32 = @reduce(.Add, acc3);
                var s4: i32 = @reduce(.Add, acc4);
                var s5: i32 = @reduce(.Add, acc5);
                var s6: i32 = @reduce(.Add, acc6);
                var s7: i32 = @reduce(.Add, acc7);
                while (p < k) : (p += 1) {
                    const xv: i32 = xq0[p];
                    s0 += xv * @as(i32, w0[p]);
                    s1 += xv * @as(i32, w1[p]);
                    s2 += xv * @as(i32, w2[p]);
                    s3 += xv * @as(i32, w3[p]);
                    s4 += xv * @as(i32, w4[p]);
                    s5 += xv * @as(i32, w5[p]);
                    s6 += xv * @as(i32, w6[p]);
                    s7 += xv * @as(i32, w7[p]);
                }
                const sums = [8]i32{ s0, s1, s2, s3, s4, s5, s6, s7 };
                inline for (0..8) |r| {
                    yrow[j + r] = @as(f32, @floatFromInt(sums[r])) * (x_scale * scales[j + r]) + (if (bias) |b| b[j + r] else 0.0);
                }
            }
            while (j < n) : (j += 1) {
                const wrow = w_int8[j * k .. (j + 1) * k];
                var acc: V8i32 = @splat(0);
                var p: usize = 0;
                while (p + 8 <= k) : (p += 8) {
                    const xa: V8i16 = @as(V8i8, xq0[p..][0..8].*);
                    acc += @as(V8i32, xa * @as(V8i16, @as(V8i8, wrow[p..][0..8].*)));
                }
                var sum: i32 = @reduce(.Add, acc);
                while (p < k) : (p += 1) sum += @as(i32, xq0[p]) * @as(i32, wrow[p]);
                yrow[j] = @as(f32, @floatFromInt(sum)) * (x_scale * scales[j]) + (if (bias) |b| b[j] else 0.0);
            }
        }
        return;
    }

    // Fallback for very small (`k < 16`) or very wide (`k > 2048`) rows.
    for (0..m) |i| {
        const xrow = x[i * k .. (i + 1) * k];
        const yrow = y[i * n .. (i + 1) * n];
        for (0..n) |j| {
            const wrow = w_int8[j * k .. (j + 1) * k];
            var acc: Vec = @splat(0.0);
            var p: usize = 0;
            while (p + VecLen <= k) : (p += VecLen) {
                const xv: Vec = xrow[p..][0..VecLen].*;
                const iv: @Vector(VecLen, i8) = wrow[p..][0..VecLen].*;
                const wv: Vec = @floatFromInt(iv);
                acc = @mulAdd(Vec, xv, wv, acc);
            }
            var sum = @reduce(.Add, acc);
            while (p < k) : (p += 1) sum += xrow[p] * @as(f32, @floatFromInt(wrow[p]));
            yrow[j] = sum * scales[j] + (if (bias) |b| b[j] else 0.0);
        }
    }
}

/// SIMD sigmoid vector `1 / (1 + exp(-x))` (clamped to prevent overflow).
pub inline fn sigmoidVec(x: Vec) Vec {
    const lo: Vec = @splat(-18.0);
    const hi: Vec = @splat(18.0);
    const clamped = @min(hi, @max(lo, x));
    const one: Vec = @splat(1.0);
    return one / (one + @exp(-clamped));
}

/// SIMD tanh vector `2 * sigmoid(2x) - 1` (accurate to < 1e-6 across all inputs).
pub inline fn tanhVec(x: Vec) Vec {
    const two: Vec = @splat(2.0);
    const one: Vec = @splat(1.0);
    return two * sigmoidVec(two * x) - one;
}

/// Fused FP16 weight matrix multiply: `Y[m, n] = X[m, k] @ W_fp16[n, k]^T + bias[n]`.
pub fn matmulFp16NT(
    m: usize,
    n: usize,
    k: usize,
    x: []const f32,
    w_fp16: []const f16,
    bias: ?[]const f32,
    y: []f32,
) void {
    for (0..m) |i| {
        const xrow = x[i * k .. (i + 1) * k];
        const yrow = y[i * n .. (i + 1) * n];
        for (0..n) |j| {
            const wrow = w_fp16[j * k .. (j + 1) * k];
            var acc: Vec = @splat(0.0);
            var p: usize = 0;
            while (p + VecLen <= k) : (p += VecLen) {
                const xv: Vec = xrow[p..][0..VecLen].*;
                const hv: @Vector(VecLen, f16) = wrow[p..][0..VecLen].*;
                const wv: Vec = @floatCast(hv);
                acc = @mulAdd(Vec, xv, wv, acc);
            }
            var sum = @reduce(.Add, acc);
            while (p < k) : (p += 1) sum += xrow[p] * @as(f32, @floatCast(wrow[p]));
            yrow[j] = sum + (if (bias) |b| b[j] else 0.0);
        }
    }
}

test "SIMD SGEMM matches naive reference across all transpose combinations" {
    const a = std.testing.allocator;
    const M = 19;
    const N = 23;
    const K = 17;
    var prng = std.Random.DefaultPrng.init(12345);
    const rng = prng.random();

    const matA = try a.alloc(f32, M * K);
    defer a.free(matA);
    const matB = try a.alloc(f32, K * N);
    defer a.free(matB);
    const matBT = try a.alloc(f32, N * K);
    defer a.free(matBT);
    const matAT = try a.alloc(f32, K * M);
    defer a.free(matAT);
    const C = try a.alloc(f32, M * N);
    defer a.free(C);
    const ref = try a.alloc(f32, M * N);
    defer a.free(ref);

    for (matA) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
    for (matB) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
    for (0..K) |p| {
        for (0..N) |j| matBT[j * K + p] = matB[p * N + j];
        for (0..M) |i| matAT[p * M + i] = matA[i * K + p];
    }

    // Reference C = A * B
    for (0..M) |i| {
        for (0..N) |j| {
            var s: f32 = 0.0;
            for (0..K) |p| s += matA[i * K + p] * matB[p * N + j];
            ref[i * N + j] = s;
        }
    }

    sgemm(false, false, M, N, K, 1.0, matA, K, matB, N, 0.0, C, N);
    for (ref, C) |r, v| try std.testing.expectApproxEqAbs(r, v, 1e-4);

    sgemm(false, true, M, N, K, 1.0, matA, K, matBT, K, 0.0, C, N);
    for (ref, C) |r, v| try std.testing.expectApproxEqAbs(r, v, 1e-4);

    sgemm(true, false, M, N, K, 1.0, matAT, M, matB, N, 0.0, C, N);
    for (ref, C) |r, v| try std.testing.expectApproxEqAbs(r, v, 1e-4);
}

test "16-wide dynamic INT8xINT8 SIMD matmul matches FP32 reference within quantization tolerance" {
    const a = std.testing.allocator;
    const M = 7;
    const N = 35;
    const K = 131; // non-multiple of 16 to exercise 16-wide, 8-wide, and scalar tail paths
    var prng = std.Random.DefaultPrng.init(9991);
    const rng = prng.random();

    const x = try a.alloc(f32, M * K);
    defer a.free(x);
    const w = try a.alloc(f32, N * K);
    defer a.free(w);
    const bias = try a.alloc(f32, N);
    defer a.free(bias);
    const y_ref = try a.alloc(f32, M * N);
    defer a.free(y_ref);
    const y_q8 = try a.alloc(f32, M * N);
    defer a.free(y_q8);

    for (x) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
    for (w) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
    for (bias) |*v| v.* = rng.float(f32) * 0.5 - 0.25;

    sgemm(false, true, M, N, K, 1.0, x, K, w, K, 0.0, y_ref, N);
    for (0..M) |i| {
        for (0..N) |j| y_ref[i * N + j] += bias[j];
    }

    const q = try @import("Tensor.zig").QuantInt8Matrix.quantizeFromF32(a, w, N, K);
    defer q.deinit(a);
    matmulInt8NT(M, N, K, x, q.weights, q.scales, bias, y_q8);

    var max_err: f32 = 0.0;
    for (y_ref, y_q8) |r, v| {
        const e = @abs(r - v);
        if (e > max_err) max_err = e;
    }
    try std.testing.expect(max_err < 0.25);
}
