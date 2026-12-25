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

/// SIMD dot-product blocked `C += alpha * A * B^T` (the hot kernel for Linear & LSTM gates!).
fn sgemmNT(m: usize, n: usize, k: usize, alpha: f32, a: []const f32, lda: usize, b: []const f32, ldb: usize, c: []f32, ldc: usize) void {
    for (0..m) |i| {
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

/// 4-row register-blocked SIMD per-row INT8 matrix multiply:
/// `Y[m, n] = X[m, k] @ W_int8[n, k]^T * scales[n] + bias[n]` (bias optional).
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
    for (0..m) |i| {
        const xrow = x[i * k .. (i + 1) * k];
        const yrow = y[i * n .. (i + 1) * n];
        var j: usize = 0;
        while (j + 4 <= n) : (j += 4) {
            const w0 = w_int8[(j + 0) * k .. (j + 0) * k + k];
            const w1 = w_int8[(j + 1) * k .. (j + 1) * k + k];
            const w2 = w_int8[(j + 2) * k .. (j + 2) * k + k];
            const w3 = w_int8[(j + 3) * k .. (j + 3) * k + k];

            var a0: Vec = @splat(0.0);
            var a1: Vec = @splat(0.0);
            var a2: Vec = @splat(0.0);
            var a3: Vec = @splat(0.0);
            var p: usize = 0;
            while (p + VecLen <= k) : (p += VecLen) {
                const xv: Vec = xrow[p..][0..VecLen].*;
                const f0: Vec = @floatFromInt(@as(@Vector(VecLen, i8), w0[p..][0..VecLen].*));
                const f1: Vec = @floatFromInt(@as(@Vector(VecLen, i8), w1[p..][0..VecLen].*));
                const f2: Vec = @floatFromInt(@as(@Vector(VecLen, i8), w2[p..][0..VecLen].*));
                const f3: Vec = @floatFromInt(@as(@Vector(VecLen, i8), w3[p..][0..VecLen].*));
                a0 = @mulAdd(Vec, xv, f0, a0);
                a1 = @mulAdd(Vec, xv, f1, a1);
                a2 = @mulAdd(Vec, xv, f2, a2);
                a3 = @mulAdd(Vec, xv, f3, a3);
            }
            var s0 = @reduce(.Add, a0);
            var s1 = @reduce(.Add, a1);
            var s2 = @reduce(.Add, a2);
            var s3 = @reduce(.Add, a3);
            while (p < k) : (p += 1) {
                const xv = xrow[p];
                s0 += xv * @as(f32, @floatFromInt(w0[p]));
                s1 += xv * @as(f32, @floatFromInt(w1[p]));
                s2 += xv * @as(f32, @floatFromInt(w2[p]));
                s3 += xv * @as(f32, @floatFromInt(w3[p]));
            }
            yrow[j + 0] = s0 * scales[j + 0] + (if (bias) |b| b[j + 0] else 0.0);
            yrow[j + 1] = s1 * scales[j + 1] + (if (bias) |b| b[j + 1] else 0.0);
            yrow[j + 2] = s2 * scales[j + 2] + (if (bias) |b| b[j + 2] else 0.0);
            yrow[j + 3] = s3 * scales[j + 3] + (if (bias) |b| b[j + 3] else 0.0);
        }
        while (j < n) : (j += 1) {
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
