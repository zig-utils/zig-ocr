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

/// Hardware FMA availability: on x86_64 `-mcpu baseline` (no FMA), `@mulAdd` lowers
/// to scalar `libm fmaf()` calls (10-20x slower!). Use `fma()` so non-FMA CPUs emit
/// inline SIMD `mul + add` while AVX2+FMA and AArch64 NEON emit hardware FMA.
pub const has_hw_fma: bool = builtin.cpu.arch == .aarch64 or
    (builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .fma));

pub inline fn fma(comptime T: type, a: T, b: T, c: T) T {
    return if (has_hw_fma) @mulAdd(T, a, b, c) else a * b + c;
}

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

/// Shared BLIS `6 x 2*VecLen` (`6x16` AVX2 = 12 YMM accumulators, `6x8` NEON) micro-kernel
/// executing `C += A[:, p0..p0+p_len] * b_pack[0..p_len, 0..j_len]` with L1-resident `b_pack`.
inline fn sgemmRunPackedB(
    comptime BN: usize,
    m: usize,
    j0: usize,
    j_len: usize,
    p0: usize,
    p_len: usize,
    a: []const f32,
    lda: usize,
    b_pack: []const f32,
    c: []f32,
    ldc: usize,
) void {
    const BM: usize = 60; // multiple of 6 for 6-row micro-kernel
    const V2: usize = VecLen * 2;
    var row0: usize = 0;
    while (row0 < m) : (row0 += BM) {
        const i_end = @min(m, row0 + BM);
        var i = row0;

        // 6-row x 2*VecLen-col register-blocked AVX2/NEON micro-kernel (12 accumulators, zero spills!)
        while (i + 6 <= i_end) : (i += 6) {
            const a0_row = a[(i + 0) * lda + p0 ..];
            const a1_row = a[(i + 1) * lda + p0 ..];
            const a2_row = a[(i + 2) * lda + p0 ..];
            const a3_row = a[(i + 3) * lda + p0 ..];
            const a4_row = a[(i + 4) * lda + p0 ..];
            const a5_row = a[(i + 5) * lda + p0 ..];

            var j: usize = 0;
            while (j + V2 <= j_len) : (j += V2) {
                const cj = j0 + j;
                var c00: Vec = c[(i + 0) * ldc + cj ..][0..VecLen].*;
                var c01: Vec = c[(i + 0) * ldc + cj + VecLen ..][0..VecLen].*;
                var c10: Vec = c[(i + 1) * ldc + cj ..][0..VecLen].*;
                var c11: Vec = c[(i + 1) * ldc + cj + VecLen ..][0..VecLen].*;
                var c20: Vec = c[(i + 2) * ldc + cj ..][0..VecLen].*;
                var c21: Vec = c[(i + 2) * ldc + cj + VecLen ..][0..VecLen].*;
                var c30: Vec = c[(i + 3) * ldc + cj ..][0..VecLen].*;
                var c31: Vec = c[(i + 3) * ldc + cj + VecLen ..][0..VecLen].*;
                var c40: Vec = c[(i + 4) * ldc + cj ..][0..VecLen].*;
                var c41: Vec = c[(i + 4) * ldc + cj + VecLen ..][0..VecLen].*;
                var c50: Vec = c[(i + 5) * ldc + cj ..][0..VecLen].*;
                var c51: Vec = c[(i + 5) * ldc + cj + VecLen ..][0..VecLen].*;

                for (0..p_len) |pr| {
                    const bp = pr * BN + j;
                    const bv0: Vec = b_pack[bp..][0..VecLen].*;
                    const bv1: Vec = b_pack[bp + VecLen ..][0..VecLen].*;

                    const a0v: Vec = @splat(a0_row[pr]);
                    const a1v: Vec = @splat(a1_row[pr]);
                    const a2v: Vec = @splat(a2_row[pr]);
                    c00 = fma(Vec, a0v, bv0, c00);
                    c01 = fma(Vec, a0v, bv1, c01);
                    c10 = fma(Vec, a1v, bv0, c10);
                    c11 = fma(Vec, a1v, bv1, c11);
                    c20 = fma(Vec, a2v, bv0, c20);
                    c21 = fma(Vec, a2v, bv1, c21);

                    const a3v: Vec = @splat(a3_row[pr]);
                    const a4v: Vec = @splat(a4_row[pr]);
                    const a5v: Vec = @splat(a5_row[pr]);
                    c30 = fma(Vec, a3v, bv0, c30);
                    c31 = fma(Vec, a3v, bv1, c31);
                    c40 = fma(Vec, a4v, bv0, c40);
                    c41 = fma(Vec, a4v, bv1, c41);
                    c50 = fma(Vec, a5v, bv0, c50);
                    c51 = fma(Vec, a5v, bv1, c51);
                }

                c[(i + 0) * ldc + cj ..][0..VecLen].* = c00;
                c[(i + 0) * ldc + cj + VecLen ..][0..VecLen].* = c01;
                c[(i + 1) * ldc + cj ..][0..VecLen].* = c10;
                c[(i + 1) * ldc + cj + VecLen ..][0..VecLen].* = c11;
                c[(i + 2) * ldc + cj ..][0..VecLen].* = c20;
                c[(i + 2) * ldc + cj + VecLen ..][0..VecLen].* = c21;
                c[(i + 3) * ldc + cj ..][0..VecLen].* = c30;
                c[(i + 3) * ldc + cj + VecLen ..][0..VecLen].* = c31;
                c[(i + 4) * ldc + cj ..][0..VecLen].* = c40;
                c[(i + 4) * ldc + cj + VecLen ..][0..VecLen].* = c41;
                c[(i + 5) * ldc + cj ..][0..VecLen].* = c50;
                c[(i + 5) * ldc + cj + VecLen ..][0..VecLen].* = c51;
            }
            while (j + VecLen <= j_len) : (j += VecLen) {
                const cj = j0 + j;
                var c0: Vec = c[(i + 0) * ldc + cj ..][0..VecLen].*;
                var c1: Vec = c[(i + 1) * ldc + cj ..][0..VecLen].*;
                var c2: Vec = c[(i + 2) * ldc + cj ..][0..VecLen].*;
                var c3: Vec = c[(i + 3) * ldc + cj ..][0..VecLen].*;
                var c4: Vec = c[(i + 4) * ldc + cj ..][0..VecLen].*;
                var c5: Vec = c[(i + 5) * ldc + cj ..][0..VecLen].*;
                for (0..p_len) |pr| {
                    const bv: Vec = b_pack[pr * BN + j ..][0..VecLen].*;
                    c0 = fma(Vec, @as(Vec, @splat(a0_row[pr])), bv, c0);
                    c1 = fma(Vec, @as(Vec, @splat(a1_row[pr])), bv, c1);
                    c2 = fma(Vec, @as(Vec, @splat(a2_row[pr])), bv, c2);
                    c3 = fma(Vec, @as(Vec, @splat(a3_row[pr])), bv, c3);
                    c4 = fma(Vec, @as(Vec, @splat(a4_row[pr])), bv, c4);
                    c5 = fma(Vec, @as(Vec, @splat(a5_row[pr])), bv, c5);
                }
                c[(i + 0) * ldc + cj ..][0..VecLen].* = c0;
                c[(i + 1) * ldc + cj ..][0..VecLen].* = c1;
                c[(i + 2) * ldc + cj ..][0..VecLen].* = c2;
                c[(i + 3) * ldc + cj ..][0..VecLen].* = c3;
                c[(i + 4) * ldc + cj ..][0..VecLen].* = c4;
                c[(i + 5) * ldc + cj ..][0..VecLen].* = c5;
            }
            while (j < j_len) : (j += 1) {
                const cj = j0 + j;
                var s0 = c[(i + 0) * ldc + cj];
                var s1 = c[(i + 1) * ldc + cj];
                var s2 = c[(i + 2) * ldc + cj];
                var s3 = c[(i + 3) * ldc + cj];
                var s4 = c[(i + 4) * ldc + cj];
                var s5 = c[(i + 5) * ldc + cj];
                for (0..p_len) |pr| {
                    const bv = b_pack[pr * BN + j];
                    s0 += a0_row[pr] * bv;
                    s1 += a1_row[pr] * bv;
                    s2 += a2_row[pr] * bv;
                    s3 += a3_row[pr] * bv;
                    s4 += a4_row[pr] * bv;
                    s5 += a5_row[pr] * bv;
                }
                c[(i + 0) * ldc + cj] = s0;
                c[(i + 1) * ldc + cj] = s1;
                c[(i + 2) * ldc + cj] = s2;
                c[(i + 3) * ldc + cj] = s3;
                c[(i + 4) * ldc + cj] = s4;
                c[(i + 5) * ldc + cj] = s5;
            }
        }
        // Tail rows (1..5 remaining rows)
        while (i < i_end) : (i += 1) {
            const a_row = a[i * lda + p0 ..];
            var j: usize = 0;
            while (j + V2 <= j_len) : (j += V2) {
                const cj = j0 + j;
                var cv0: Vec = c[i * ldc + cj ..][0..VecLen].*;
                var cv1: Vec = c[i * ldc + cj + VecLen ..][0..VecLen].*;
                for (0..p_len) |pr| {
                    const av: Vec = @splat(a_row[pr]);
                    const bp = pr * BN + j;
                    cv0 = fma(Vec, av, @as(Vec, b_pack[bp..][0..VecLen].*), cv0);
                    cv1 = fma(Vec, av, @as(Vec, b_pack[bp + VecLen ..][0..VecLen].*), cv1);
                }
                c[i * ldc + cj ..][0..VecLen].* = cv0;
                c[i * ldc + cj + VecLen ..][0..VecLen].* = cv1;
            }
            while (j + VecLen <= j_len) : (j += VecLen) {
                const cj = j0 + j;
                var cv: Vec = c[i * ldc + cj ..][0..VecLen].*;
                for (0..p_len) |pr| {
                    cv = fma(Vec, @as(Vec, @splat(a_row[pr])), @as(Vec, b_pack[pr * BN + j ..][0..VecLen].*), cv);
                }
                c[i * ldc + cj ..][0..VecLen].* = cv;
            }
            while (j < j_len) : (j += 1) {
                const cj = j0 + j;
                var acc = c[i * ldc + cj];
                for (0..p_len) |pr| acc += a_row[pr] * b_pack[pr * BN + j];
                c[i * ldc + cj] = acc;
            }
        }
    }
}

/// Packs each `BK x BN` B-panel (`32 KB`, L1d-resident) contiguously to eliminate
/// strided TLB/cache thrashing on large `im2col` Conv2D matrices, then executes a
/// `6 x 2*VecLen` (`6x16` AVX2 = 12 YMM accumulators, `6x8` NEON) register-blocked micro-kernel!
fn sgemmNN(m: usize, n: usize, k: usize, alpha: f32, a: []const f32, lda: usize, b: []const f32, ldb: usize, c: []f32, ldc: usize) void {
    const BK: usize = 64;
    const BN: usize = 128; // multiple of 2*VecLen (16) -> BK*BN*4 = 32 KB fits cleanly in L1d!

    var b_pack: [BK * BN]f32 = undefined;

    var p0: usize = 0;
    while (p0 < k) : (p0 += BK) {
        const p_len = @min(BK, k - p0);
        var j0: usize = 0;
        while (j0 < n) : (j0 += BN) {
            const j_len = @min(BN, n - j0);

            // Pack contiguous L1-resident B panel `[p_len, j_len]` with stride `BN` (pre-scaled by `alpha` if != 1).
            if (alpha == 1.0) {
                for (0..p_len) |pr| {
                    const src = b[(p0 + pr) * ldb + j0 .. (p0 + pr) * ldb + j0 + j_len];
                    @memcpy(b_pack[pr * BN .. pr * BN + j_len], src);
                }
            } else {
                const av: Vec = @splat(alpha);
                for (0..p_len) |pr| {
                    const src = b[(p0 + pr) * ldb + j0 .. (p0 + pr) * ldb + j0 + j_len];
                    const dst = b_pack[pr * BN .. pr * BN + j_len];
                    var jj: usize = 0;
                    while (jj + VecLen <= j_len) : (jj += VecLen) {
                        dst[jj..][0..VecLen].* = @as(Vec, src[jj..][0..VecLen].*) * av;
                    }
                    while (jj < j_len) : (jj += 1) dst[jj] = src[jj] * alpha;
                }
            }

            sgemmRunPackedB(BN, m, j0, j_len, p0, p_len, a, lda, &b_pack, c, ldc);
        }
    }
}

/// BLIS L1-packed `6 x 2*VecLen` `C += alpha * A * B^T` for batched LSTM input projections
/// & vertical recurrences (`m >= 6`), falling back to zero-pack `2x4` dot products for GEMV (`m < 6`).
fn sgemmNT(m: usize, n: usize, k: usize, alpha: f32, a: []const f32, lda: usize, b: []const f32, ldb: usize, c: []f32, ldc: usize) void {
    if (m >= 6 and n >= VecLen) {
        const BK: usize = 64;
        const BN: usize = 64; // BK * BN * 4 = 16 KB L1d-hot transposed B-panel
        var b_pack: [BK * BN]f32 = undefined;

        var p0: usize = 0;
        while (p0 < k) : (p0 += BK) {
            const p_len = @min(BK, k - p0);
            var j0: usize = 0;
            while (j0 < n) : (j0 += BN) {
                const j_len = @min(BN, n - j0);

                // Transpose-pack `B[j0..j0+j_len, p0..p0+p_len]` -> `b_pack[pr * BN + jj]`
                // (4 source rows at a time for sequential L1 cache streaming).
                var jj: usize = 0;
                if (alpha == 1.0) {
                    while (jj + 4 <= j_len) : (jj += 4) {
                        const r0 = b[(j0 + jj + 0) * ldb + p0 ..];
                        const r1 = b[(j0 + jj + 1) * ldb + p0 ..];
                        const r2 = b[(j0 + jj + 2) * ldb + p0 ..];
                        const r3 = b[(j0 + jj + 3) * ldb + p0 ..];
                        for (0..p_len) |pr| {
                            const bp = pr * BN + jj;
                            b_pack[bp + 0] = r0[pr];
                            b_pack[bp + 1] = r1[pr];
                            b_pack[bp + 2] = r2[pr];
                            b_pack[bp + 3] = r3[pr];
                        }
                    }
                    while (jj < j_len) : (jj += 1) {
                        const r = b[(j0 + jj) * ldb + p0 ..];
                        for (0..p_len) |pr| b_pack[pr * BN + jj] = r[pr];
                    }
                } else {
                    while (jj < j_len) : (jj += 1) {
                        const r = b[(j0 + jj) * ldb + p0 ..];
                        for (0..p_len) |pr| b_pack[pr * BN + jj] = r[pr] * alpha;
                    }
                }

                sgemmRunPackedB(BN, m, j0, j_len, p0, p_len, a, lda, &b_pack, c, ldc);
            }
        }
        return;
    }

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
                v00 = fma(Vec, av0, bv0, v00);
                v01 = fma(Vec, av0, bv1, v01);
                v02 = fma(Vec, av0, bv2, v02);
                v03 = fma(Vec, av0, bv3, v03);
                v10 = fma(Vec, av1, bv0, v10);
                v11 = fma(Vec, av1, bv1, v11);
                v12 = fma(Vec, av1, bv2, v12);
                v13 = fma(Vec, av1, bv3, v13);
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
                v0 = fma(Vec, a0[p..][0..VecLen].*, bv, v0);
                v1 = fma(Vec, a1[p..][0..VecLen].*, bv, v1);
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
                v0 = fma(Vec, av, b0[p..][0..VecLen].*, v0);
                v1 = fma(Vec, av, b1[p..][0..VecLen].*, v1);
                v2 = fma(Vec, av, b2[p..][0..VecLen].*, v2);
                v3 = fma(Vec, av, b3[p..][0..VecLen].*, v3);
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
                v = fma(Vec, arow[p..][0..VecLen].*, brow[p..][0..VecLen].*, v);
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
                crow[j..][0..VecLen].* = fma(Vec, av, brow[j..][0..VecLen].*, crow[j..][0..VecLen].*);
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

/// Specialized zero-overhead 4-row unrolled SIMD matrix-vector `c[0..n] = a[0..k] @ b[0..n, 0..k]^T`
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
            v0 = fma(Vec, av, b0[p..][0..VecLen].*, v0);
            v1 = fma(Vec, av, b1[p..][0..VecLen].*, v1);
            v2 = fma(Vec, av, b2[p..][0..VecLen].*, v2);
            v3 = fma(Vec, av, b3[p..][0..VecLen].*, v3);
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
            v = fma(Vec, a[p..][0..VecLen].*, brow[p..][0..VecLen].*, v);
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

const has_arm_dotprod = builtin.cpu.arch == .aarch64 and std.Target.aarch64.featureSetHas(builtin.cpu.features, .dotprod);
const has_x86_avx2 = builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .avx2);

/// Hardware AVX2 `vpmaddwd` 16-wide signed `i8*i8 -> 8x i32` accumulate:
/// sign-extends `16xi8 -> 16xi16` (`vpmovsxbw`), multiplies and horizontally pairs
/// into `8xi32` in ONE instruction (`vpmaddwd`), and accumulates into `acc` (`vpaddd`)!
inline fn avx2Dot16I8(acc: @Vector(8, i32), a: @Vector(16, i8), b: @Vector(16, i8)) @Vector(8, i32) {
    const a16: @Vector(16, i16) = a;
    const b16: @Vector(16, i16) = b;
    const prod = asm ("vpmaddwd %[b], %[a], %[out]"
        : [out] "=x" (-> @Vector(8, i32)),
        : [a] "x" (a16),
          [b] "x" (b16),
    );
    return acc + prod;
}

inline fn sdot4(acc: @Vector(4, i32), a: @Vector(16, i8), b: @Vector(16, i8)) @Vector(4, i32) {
    var res = acc;
    asm ("sdot %[res].4s, %[a].16b, %[b].16b"
        : [res] "+w" (res),
        : [a] "w" (a),
          [b] "w" (b),
    );
    return res;
}

/// True integer-SIMD dynamic INT8 matmul:
/// - ARMv8.2+ (`aarch64_dotprod`): hardware `SDOT` 16-wide i8*i8->i32 (4x4 GEMM + 8-row GEMV)
/// - Portable fallback (x86_64 / ARMv8.0): 16-wide i8*i8->i16->i32 (2x4 GEMM + 8-row GEMV)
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

    if (comptime has_arm_dotprod) {
        if (comptime has_x86_avx2) {
            if (k <= 2048 and k >= 16) {
                const V16i8 = @Vector(16, i8);
                var xq0_buf: [2048]i8 = undefined;
                var xq1_buf: [2048]i8 = undefined;
                const xq0 = xq0_buf[0..k];
                const xq1 = xq1_buf[0..k];

                // 2-row x 4-col AVX2 `vpmaddwd` 16-wide GEMM (8 YMM acc + 2 X + 4 W = 14 of 16 YMMs!).
                var i: usize = 0;
                while (i + 2 <= m) : (i += 2) {
                    const xrow0 = x[(i + 0) * k .. (i + 1) * k];
                    const xrow1 = x[(i + 1) * k .. (i + 2) * k];
                    const yrow0 = y[(i + 0) * n .. (i + 1) * n];
                    const yrow1 = y[(i + 1) * n .. (i + 2) * n];

                    const s0_opt = quantizeRowToI8(xrow0, xq0);
                    const s1_opt = quantizeRowToI8(xrow1, xq1);
                    if (s0_opt == null or s1_opt == null) {
                        inline for (0..2) |ri| {
                            const yr = if (ri == 0) yrow0 else yrow1;
                            const sc_opt = if (ri == 0) s0_opt else s1_opt;
                            const xq = if (ri == 0) xq0 else xq1;
                            if (sc_opt) |xs| {
                                for (0..n) |j| {
                                    const wr = w_int8[j * k .. (j + 1) * k];
                                    var acc: V8i32 = @splat(0);
                                    var p: usize = 0;
                                    while (p + 16 <= k) : (p += 16) {
                                        acc = avx2Dot16I8(acc, xq[p..][0..16].*, wr[p..][0..16].*);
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
                        while (p + 16 <= k) : (p += 16) {
                            const x0v: V16i8 = xq0[p..][0..16].*;
                            const x1v: V16i8 = xq1[p..][0..16].*;
                            const w0v: V16i8 = w0[p..][0..16].*;
                            const w1v: V16i8 = w1[p..][0..16].*;
                            const w2v: V16i8 = w2[p..][0..16].*;
                            const w3v: V16i8 = w3[p..][0..16].*;
                            a00 = avx2Dot16I8(a00, x0v, w0v);
                            a01 = avx2Dot16I8(a01, x0v, w1v);
                            a02 = avx2Dot16I8(a02, x0v, w2v);
                            a03 = avx2Dot16I8(a03, x0v, w3v);
                            a10 = avx2Dot16I8(a10, x1v, w0v);
                            a11 = avx2Dot16I8(a11, x1v, w1v);
                            a12 = avx2Dot16I8(a12, x1v, w2v);
                            a13 = avx2Dot16I8(a13, x1v, w3v);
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
                        const sc: @Vector(4, f32) = scales[j..][0..4].*;
                        const bv: @Vector(4, f32) = if (bias) |b| b[j..][0..4].* else @splat(0.0);
                        yrow0[j..][0..4].* = @as(@Vector(4, f32), @floatFromInt(@Vector(4, i32){ s00, s01, s02, s03 })) * (sc * @as(@Vector(4, f32), @splat(xs0))) + bv;
                        yrow1[j..][0..4].* = @as(@Vector(4, f32), @floatFromInt(@Vector(4, i32){ s10, s11, s12, s13 })) * (sc * @as(@Vector(4, f32), @splat(xs1))) + bv;
                    }
                    while (j < n) : (j += 1) {
                        const wr = w_int8[j * k .. (j + 1) * k];
                        var a0: V8i32 = @splat(0);
                        var a1: V8i32 = @splat(0);
                        var p: usize = 0;
                        while (p + 16 <= k) : (p += 16) {
                            const wv: V16i8 = wr[p..][0..16].*;
                            a0 = avx2Dot16I8(a0, xq0[p..][0..16].*, wv);
                            a1 = avx2Dot16I8(a1, xq1[p..][0..16].*, wv);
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

                // Remaining rows (incl. `m == 1` INT8 LSTM recurrence hot path!): 8-row AVX2 `vpmaddwd` 16-wide GEMV!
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
                            const xv: V16i8 = xq0[p..][0..16].*;
                            acc0 = avx2Dot16I8(acc0, xv, w0[p..][0..16].*);
                            acc1 = avx2Dot16I8(acc1, xv, w1[p..][0..16].*);
                            acc2 = avx2Dot16I8(acc2, xv, w2[p..][0..16].*);
                            acc3 = avx2Dot16I8(acc3, xv, w3[p..][0..16].*);
                            acc4 = avx2Dot16I8(acc4, xv, w4[p..][0..16].*);
                            acc5 = avx2Dot16I8(acc5, xv, w5[p..][0..16].*);
                            acc6 = avx2Dot16I8(acc6, xv, w6[p..][0..16].*);
                            acc7 = avx2Dot16I8(acc7, xv, w7[p..][0..16].*);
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
                        const xsv: @Vector(8, f32) = @splat(x_scale);
                        const sc: @Vector(8, f32) = scales[j..][0..8].*;
                        const bv: @Vector(8, f32) = if (bias) |b| b[j..][0..8].* else @splat(0.0);
                        yrow[j..][0..8].* = @as(@Vector(8, f32), @floatFromInt(@Vector(8, i32){ s0, s1, s2, s3, s4, s5, s6, s7 })) * (sc * xsv) + bv;
                    }
                    while (j < n) : (j += 1) {
                        const wrow = w_int8[j * k .. (j + 1) * k];
                        var acc: V8i32 = @splat(0);
                        var p: usize = 0;
                        while (p + 16 <= k) : (p += 16) {
                            acc = avx2Dot16I8(acc, xq0[p..][0..16].*, wrow[p..][0..16].*);
                        }
                        var sum: i32 = @reduce(.Add, acc);
                        while (p < k) : (p += 1) sum += @as(i32, xq0[p]) * @as(i32, wrow[p]);
                        yrow[j] = @as(f32, @floatFromInt(sum)) * (x_scale * scales[j]) + (if (bias) |b| b[j] else 0.0);
                    }
                }
                return;
            }
        }

        if (k <= 2048 and k >= 16) {
            const V16i8 = @Vector(16, i8);
            const V4i32 = @Vector(4, i32);
            var xq0_buf: [2048]i8 = undefined;
            var xq1_buf: [2048]i8 = undefined;
            var xq2_buf: [2048]i8 = undefined;
            var xq3_buf: [2048]i8 = undefined;
            const xq0 = xq0_buf[0..k];
            const xq1 = xq1_buf[0..k];
            const xq2 = xq2_buf[0..k];
            const xq3 = xq3_buf[0..k];

            // 4-row x 4-col hardware SDOT GEMM (fits cleanly in 24 of 32 NEON registers!).
            var i: usize = 0;
            while (i + 4 <= m) : (i += 4) {
                const s0_opt = quantizeRowToI8(x[(i + 0) * k .. (i + 1) * k], xq0);
                const s1_opt = quantizeRowToI8(x[(i + 1) * k .. (i + 2) * k], xq1);
                const s2_opt = quantizeRowToI8(x[(i + 2) * k .. (i + 3) * k], xq2);
                const s3_opt = quantizeRowToI8(x[(i + 3) * k .. (i + 4) * k], xq3);
                if (s0_opt == null or s1_opt == null or s2_opt == null or s3_opt == null) {
                    const opts = [4]?f32{ s0_opt, s1_opt, s2_opt, s3_opt };
                    const xqs = [4][]const i8{ xq0, xq1, xq2, xq3 };
                    for (0..4) |ri| {
                        const yr = y[(i + ri) * n .. (i + ri + 1) * n];
                        if (opts[ri]) |xs| {
                            const xq = xqs[ri];
                            for (0..n) |j| {
                                const wr = w_int8[j * k .. (j + 1) * k];
                                var acc: V4i32 = @splat(0);
                                var p: usize = 0;
                                while (p + 16 <= k) : (p += 16) {
                                    acc = sdot4(acc, xq[p..][0..16].*, wr[p..][0..16].*);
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
                const xs2 = s2_opt.?;
                const xs3 = s3_opt.?;
                const y0 = y[(i + 0) * n .. (i + 1) * n];
                const y1 = y[(i + 1) * n .. (i + 2) * n];
                const y2 = y[(i + 2) * n .. (i + 3) * n];
                const y3 = y[(i + 3) * n .. (i + 4) * n];

                var j: usize = 0;
                while (j + 4 <= n) : (j += 4) {
                    const w0 = w_int8[(j + 0) * k .. (j + 0) * k + k];
                    const w1 = w_int8[(j + 1) * k .. (j + 1) * k + k];
                    const w2 = w_int8[(j + 2) * k .. (j + 2) * k + k];
                    const w3 = w_int8[(j + 3) * k .. (j + 3) * k + k];

                    var a00: V4i32 = @splat(0);
                    var a01: V4i32 = @splat(0);
                    var a02: V4i32 = @splat(0);
                    var a03: V4i32 = @splat(0);
                    var a10: V4i32 = @splat(0);
                    var a11: V4i32 = @splat(0);
                    var a12: V4i32 = @splat(0);
                    var a13: V4i32 = @splat(0);
                    var a20: V4i32 = @splat(0);
                    var a21: V4i32 = @splat(0);
                    var a22: V4i32 = @splat(0);
                    var a23: V4i32 = @splat(0);
                    var a30: V4i32 = @splat(0);
                    var a31: V4i32 = @splat(0);
                    var a32: V4i32 = @splat(0);
                    var a33: V4i32 = @splat(0);

                    var p: usize = 0;
                    while (p + 16 <= k) : (p += 16) {
                        const x0v: V16i8 = xq0[p..][0..16].*;
                        const x1v: V16i8 = xq1[p..][0..16].*;
                        const x2v: V16i8 = xq2[p..][0..16].*;
                        const x3v: V16i8 = xq3[p..][0..16].*;
                        const w0v: V16i8 = w0[p..][0..16].*;
                        const w1v: V16i8 = w1[p..][0..16].*;
                        const w2v: V16i8 = w2[p..][0..16].*;
                        const w3v: V16i8 = w3[p..][0..16].*;
                        a00 = sdot4(a00, x0v, w0v);
                        a01 = sdot4(a01, x0v, w1v);
                        a02 = sdot4(a02, x0v, w2v);
                        a03 = sdot4(a03, x0v, w3v);
                        a10 = sdot4(a10, x1v, w0v);
                        a11 = sdot4(a11, x1v, w1v);
                        a12 = sdot4(a12, x1v, w2v);
                        a13 = sdot4(a13, x1v, w3v);
                        a20 = sdot4(a20, x2v, w0v);
                        a21 = sdot4(a21, x2v, w1v);
                        a22 = sdot4(a22, x2v, w2v);
                        a23 = sdot4(a23, x2v, w3v);
                        a30 = sdot4(a30, x3v, w0v);
                        a31 = sdot4(a31, x3v, w1v);
                        a32 = sdot4(a32, x3v, w2v);
                        a33 = sdot4(a33, x3v, w3v);
                    }
                    var s00: i32 = @reduce(.Add, a00);
                    var s01: i32 = @reduce(.Add, a01);
                    var s02: i32 = @reduce(.Add, a02);
                    var s03: i32 = @reduce(.Add, a03);
                    var s10: i32 = @reduce(.Add, a10);
                    var s11: i32 = @reduce(.Add, a11);
                    var s12: i32 = @reduce(.Add, a12);
                    var s13: i32 = @reduce(.Add, a13);
                    var s20: i32 = @reduce(.Add, a20);
                    var s21: i32 = @reduce(.Add, a21);
                    var s22: i32 = @reduce(.Add, a22);
                    var s23: i32 = @reduce(.Add, a23);
                    var s30: i32 = @reduce(.Add, a30);
                    var s31: i32 = @reduce(.Add, a31);
                    var s32: i32 = @reduce(.Add, a32);
                    var s33: i32 = @reduce(.Add, a33);
                    while (p < k) : (p += 1) {
                        const vx0: i32 = xq0[p];
                        const vx1: i32 = xq1[p];
                        const vx2: i32 = xq2[p];
                        const vx3: i32 = xq3[p];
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
                        s20 += vx2 * vw0;
                        s21 += vx2 * vw1;
                        s22 += vx2 * vw2;
                        s23 += vx2 * vw3;
                        s30 += vx3 * vw0;
                        s31 += vx3 * vw1;
                        s32 += vx3 * vw2;
                        s33 += vx3 * vw3;
                    }
                    const sc: @Vector(4, f32) = scales[j..][0..4].*;
                    const bv: @Vector(4, f32) = if (bias) |b| b[j..][0..4].* else @splat(0.0);
                    y0[j..][0..4].* = @as(@Vector(4, f32), @floatFromInt(@Vector(4, i32){ s00, s01, s02, s03 })) * (sc * @as(@Vector(4, f32), @splat(xs0))) + bv;
                    y1[j..][0..4].* = @as(@Vector(4, f32), @floatFromInt(@Vector(4, i32){ s10, s11, s12, s13 })) * (sc * @as(@Vector(4, f32), @splat(xs1))) + bv;
                    y2[j..][0..4].* = @as(@Vector(4, f32), @floatFromInt(@Vector(4, i32){ s20, s21, s22, s23 })) * (sc * @as(@Vector(4, f32), @splat(xs2))) + bv;
                    y3[j..][0..4].* = @as(@Vector(4, f32), @floatFromInt(@Vector(4, i32){ s30, s31, s32, s33 })) * (sc * @as(@Vector(4, f32), @splat(xs3))) + bv;
                }
                while (j < n) : (j += 1) {
                    const wr = w_int8[j * k .. (j + 1) * k];
                    var a0: V4i32 = @splat(0);
                    var a1: V4i32 = @splat(0);
                    var a2: V4i32 = @splat(0);
                    var a3: V4i32 = @splat(0);
                    var p: usize = 0;
                    while (p + 16 <= k) : (p += 16) {
                        const wv: V16i8 = wr[p..][0..16].*;
                        a0 = sdot4(a0, xq0[p..][0..16].*, wv);
                        a1 = sdot4(a1, xq1[p..][0..16].*, wv);
                        a2 = sdot4(a2, xq2[p..][0..16].*, wv);
                        a3 = sdot4(a3, xq3[p..][0..16].*, wv);
                    }
                    var sum0: i32 = @reduce(.Add, a0);
                    var sum1: i32 = @reduce(.Add, a1);
                    var sum2: i32 = @reduce(.Add, a2);
                    var sum3: i32 = @reduce(.Add, a3);
                    while (p < k) : (p += 1) {
                        const vw: i32 = wr[p];
                        sum0 += @as(i32, xq0[p]) * vw;
                        sum1 += @as(i32, xq1[p]) * vw;
                        sum2 += @as(i32, xq2[p]) * vw;
                        sum3 += @as(i32, xq3[p]) * vw;
                    }
                    const bv = if (bias) |b| b[j] else 0.0;
                    y0[j] = @as(f32, @floatFromInt(sum0)) * (xs0 * scales[j]) + bv;
                    y1[j] = @as(f32, @floatFromInt(sum1)) * (xs1 * scales[j]) + bv;
                    y2[j] = @as(f32, @floatFromInt(sum2)) * (xs2 * scales[j]) + bv;
                    y3[j] = @as(f32, @floatFromInt(sum3)) * (xs3 * scales[j]) + bv;
                }
            }

            // Remaining rows (incl. `m == 1` LSTM recurrence hot path!): 8-row hardware SDOT GEMV!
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

                    var acc0: V4i32 = @splat(0);
                    var acc1: V4i32 = @splat(0);
                    var acc2: V4i32 = @splat(0);
                    var acc3: V4i32 = @splat(0);
                    var acc4: V4i32 = @splat(0);
                    var acc5: V4i32 = @splat(0);
                    var acc6: V4i32 = @splat(0);
                    var acc7: V4i32 = @splat(0);

                    var p: usize = 0;
                    while (p + 16 <= k) : (p += 16) {
                        const xv: V16i8 = xq0[p..][0..16].*;
                        acc0 = sdot4(acc0, xv, w0[p..][0..16].*);
                        acc1 = sdot4(acc1, xv, w1[p..][0..16].*);
                        acc2 = sdot4(acc2, xv, w2[p..][0..16].*);
                        acc3 = sdot4(acc3, xv, w3[p..][0..16].*);
                        acc4 = sdot4(acc4, xv, w4[p..][0..16].*);
                        acc5 = sdot4(acc5, xv, w5[p..][0..16].*);
                        acc6 = sdot4(acc6, xv, w6[p..][0..16].*);
                        acc7 = sdot4(acc7, xv, w7[p..][0..16].*);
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
                    const xsv: @Vector(4, f32) = @splat(x_scale);
                    const sc0: @Vector(4, f32) = scales[j..][0..4].*;
                    const sc1: @Vector(4, f32) = scales[j + 4 ..][0..4].*;
                    const b0v: @Vector(4, f32) = if (bias) |b| b[j..][0..4].* else @splat(0.0);
                    const b1v: @Vector(4, f32) = if (bias) |b| b[j + 4 ..][0..4].* else @splat(0.0);
                    yrow[j..][0..4].* = @as(@Vector(4, f32), @floatFromInt(@Vector(4, i32){ s0, s1, s2, s3 })) * (sc0 * xsv) + b0v;
                    yrow[j + 4 ..][0..4].* = @as(@Vector(4, f32), @floatFromInt(@Vector(4, i32){ s4, s5, s6, s7 })) * (sc1 * xsv) + b1v;
                }
                while (j < n) : (j += 1) {
                    const wrow = w_int8[j * k .. (j + 1) * k];
                    var acc: V4i32 = @splat(0);
                    var p: usize = 0;
                    while (p + 16 <= k) : (p += 16) {
                        acc = sdot4(acc, xq0[p..][0..16].*, wrow[p..][0..16].*);
                    }
                    var sum: i32 = @reduce(.Add, acc);
                    while (p < k) : (p += 1) sum += @as(i32, xq0[p]) * @as(i32, wrow[p]);
                    yrow[j] = @as(f32, @floatFromInt(sum)) * (x_scale * scales[j]) + (if (bias) |b| b[j] else 0.0);
                }
            }
            return;
        }
    }

    if (comptime has_x86_avx2) {
        if (k <= 2048 and k >= 16) {
            const V16i8 = @Vector(16, i8);
            var xq0_buf: [2048]i8 = undefined;
            var xq1_buf: [2048]i8 = undefined;
            const xq0 = xq0_buf[0..k];
            const xq1 = xq1_buf[0..k];

            // 2-row x 4-col AVX2 `vpmaddwd` 16-wide GEMM (8 YMM acc + 2 X + 4 W = 14 of 16 YMMs!).
            var i: usize = 0;
            while (i + 2 <= m) : (i += 2) {
                const xrow0 = x[(i + 0) * k .. (i + 1) * k];
                const xrow1 = x[(i + 1) * k .. (i + 2) * k];
                const yrow0 = y[(i + 0) * n .. (i + 1) * n];
                const yrow1 = y[(i + 1) * n .. (i + 2) * n];

                const s0_opt = quantizeRowToI8(xrow0, xq0);
                const s1_opt = quantizeRowToI8(xrow1, xq1);
                if (s0_opt == null or s1_opt == null) {
                    inline for (0..2) |ri| {
                        const yr = if (ri == 0) yrow0 else yrow1;
                        const sc_opt = if (ri == 0) s0_opt else s1_opt;
                        const xq = if (ri == 0) xq0 else xq1;
                        if (sc_opt) |xs| {
                            for (0..n) |j| {
                                const wr = w_int8[j * k .. (j + 1) * k];
                                var acc: V8i32 = @splat(0);
                                var p: usize = 0;
                                while (p + 16 <= k) : (p += 16) {
                                    acc = avx2Dot16I8(acc, xq[p..][0..16].*, wr[p..][0..16].*);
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
                    while (p + 16 <= k) : (p += 16) {
                        const x0v: V16i8 = xq0[p..][0..16].*;
                        const x1v: V16i8 = xq1[p..][0..16].*;
                        const w0v: V16i8 = w0[p..][0..16].*;
                        const w1v: V16i8 = w1[p..][0..16].*;
                        const w2v: V16i8 = w2[p..][0..16].*;
                        const w3v: V16i8 = w3[p..][0..16].*;
                        a00 = avx2Dot16I8(a00, x0v, w0v);
                        a01 = avx2Dot16I8(a01, x0v, w1v);
                        a02 = avx2Dot16I8(a02, x0v, w2v);
                        a03 = avx2Dot16I8(a03, x0v, w3v);
                        a10 = avx2Dot16I8(a10, x1v, w0v);
                        a11 = avx2Dot16I8(a11, x1v, w1v);
                        a12 = avx2Dot16I8(a12, x1v, w2v);
                        a13 = avx2Dot16I8(a13, x1v, w3v);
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
                    const sc: @Vector(4, f32) = scales[j..][0..4].*;
                    const bv: @Vector(4, f32) = if (bias) |b| b[j..][0..4].* else @splat(0.0);
                    yrow0[j..][0..4].* = @as(@Vector(4, f32), @floatFromInt(@Vector(4, i32){ s00, s01, s02, s03 })) * (sc * @as(@Vector(4, f32), @splat(xs0))) + bv;
                    yrow1[j..][0..4].* = @as(@Vector(4, f32), @floatFromInt(@Vector(4, i32){ s10, s11, s12, s13 })) * (sc * @as(@Vector(4, f32), @splat(xs1))) + bv;
                }
                while (j < n) : (j += 1) {
                    const wr = w_int8[j * k .. (j + 1) * k];
                    var a0: V8i32 = @splat(0);
                    var a1: V8i32 = @splat(0);
                    var p: usize = 0;
                    while (p + 16 <= k) : (p += 16) {
                        const wv: V16i8 = wr[p..][0..16].*;
                        a0 = avx2Dot16I8(a0, xq0[p..][0..16].*, wv);
                        a1 = avx2Dot16I8(a1, xq1[p..][0..16].*, wv);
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

            // Remaining rows (incl. `m == 1` INT8 LSTM recurrence hot path!): 8-row AVX2 `vpmaddwd` 16-wide GEMV!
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
                        const xv: V16i8 = xq0[p..][0..16].*;
                        acc0 = avx2Dot16I8(acc0, xv, w0[p..][0..16].*);
                        acc1 = avx2Dot16I8(acc1, xv, w1[p..][0..16].*);
                        acc2 = avx2Dot16I8(acc2, xv, w2[p..][0..16].*);
                        acc3 = avx2Dot16I8(acc3, xv, w3[p..][0..16].*);
                        acc4 = avx2Dot16I8(acc4, xv, w4[p..][0..16].*);
                        acc5 = avx2Dot16I8(acc5, xv, w5[p..][0..16].*);
                        acc6 = avx2Dot16I8(acc6, xv, w6[p..][0..16].*);
                        acc7 = avx2Dot16I8(acc7, xv, w7[p..][0..16].*);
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
                    const xsv: @Vector(8, f32) = @splat(x_scale);
                    const sc: @Vector(8, f32) = scales[j..][0..8].*;
                    const bv: @Vector(8, f32) = if (bias) |b| b[j..][0..8].* else @splat(0.0);
                    yrow[j..][0..8].* = @as(@Vector(8, f32), @floatFromInt(@Vector(8, i32){ s0, s1, s2, s3, s4, s5, s6, s7 })) * (sc * xsv) + bv;
                }
                while (j < n) : (j += 1) {
                    const wrow = w_int8[j * k .. (j + 1) * k];
                    var acc: V8i32 = @splat(0);
                    var p: usize = 0;
                    while (p + 16 <= k) : (p += 16) {
                        acc = avx2Dot16I8(acc, xq0[p..][0..16].*, wrow[p..][0..16].*);
                    }
                    var sum: i32 = @reduce(.Add, acc);
                    while (p < k) : (p += 1) sum += @as(i32, xq0[p]) * @as(i32, wrow[p]);
                    yrow[j] = @as(f32, @floatFromInt(sum)) * (x_scale * scales[j]) + (if (bias) |b| b[j] else 0.0);
                }
            }
            return;
        }
    }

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
                acc = fma(Vec, xv, wv, acc);
            }
            var sum = @reduce(.Add, acc);
            while (p < k) : (p += 1) sum += xrow[p] * @as(f32, @floatFromInt(wrow[p]));
            yrow[j] = sum * scales[j] + (if (bias) |b| b[j] else 0.0);
        }
    }
}

/// SIMD exponential for gate activations and max-shifted softmax.
/// The smallest constructed power is 2^-126. Underflow rounds to zero.
pub inline fn fastExpVec(x: Vec) Vec {
    return reducedExp(x, false);
}

// Cody-Waite reduction x = n log(2) + r. Keep expm1(r) separate so
// tanh need not subtract two almost equal numbers around the origin.
inline fn reducedExp(x: Vec, comptime minus_one: bool) Vec {
    const IVec = @Vector(VecLen, i32);
    // -88 reduces to exponent -127, whose biased exponent is zero.
    // A higher floor would inject probability into every distant class.
    const lo: Vec = @splat(-88.0);
    const hi: Vec = @splat(20.0);
    const xc = @min(hi, @max(lo, x));

    const log2e: Vec = @splat(1.4426950408889634);
    const ln2_hi: Vec = @splat(0.693359375);
    const ln2_lo: Vec = @splat(-2.12194440e-4);

    const nf = @round(xc * log2e);
    const r = fma(Vec, nf, -ln2_lo, fma(Vec, nf, -ln2_hi, xc));

    // Interpolate exp on [-ln(2)/2, ln(2)/2] at the seven roots of T7.
    // The constant and linear coefficients round to one in float32.
    const c6: Vec = @splat(0.00139411085);
    const c5: Vec = @splat(0.008375126);
    const c4: Vec = @splat(0.04166635);
    const c3: Vec = @splat(0.16666415);
    const c2: Vec = @splat(0.5);
    const one: Vec = @splat(1.0);

    var p = fma(Vec, c6, r, c5);
    p = fma(Vec, p, r, c4);
    p = fma(Vec, p, r, c3);
    p = fma(Vec, p, r, c2);
    p = fma(Vec, p, r, one);

    const ni: IVec = @intFromFloat(nf);
    const pow2n_bits = (ni + @as(IVec, @splat(127))) << @splat(23);
    const pow2n: Vec = @bitCast(pow2n_bits);
    if (minus_one) return fma(Vec, p * r, pow2n, pow2n - one);
    return fma(Vec, p, r, one) * pow2n;
}

/// SIMD sigmoid vector `1 / (1 + exp(-x))` (zero libm calls, accurate to < 5e-7).
pub inline fn sigmoidVec(x: Vec) Vec {
    const lo: Vec = @splat(-18.0);
    const hi: Vec = @splat(18.0);
    const clamped = @min(hi, @max(lo, x));
    const one: Vec = @splat(1.0);
    return one / (one + fastExpVec(-clamped));
}

/// tanh(x) = expm1(2x) / (expm1(2x) + 2).
pub inline fn tanhVec(x: Vec) Vec {
    const two: Vec = @splat(2.0);
    const m = reducedExp(two * x, true);
    return m / (m + two);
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
                acc = fma(Vec, xv, wv, acc);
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

test "fastExpVec, sigmoidVec, and tanhVec match libm within 1e-6" {
    var x: f32 = -16.0;
    while (x <= 16.0) : (x += 0.37) {
        const xv: Vec = @splat(x);
        const sv = sigmoidVec(xv)[0];
        const s_ref = 1.0 / (1.0 + @exp(-x));
        try std.testing.expectApproxEqAbs(s_ref, sv, 1e-6);

        const tv = tanhVec(xv)[0];
        const t_ref = std.math.tanh(x);
        try std.testing.expectApproxEqAbs(t_ref, tv, 1e-6);
    }
}

test "SIMD activations stay accurate across every range reduction boundary" {
    // Each half-integer multiple of log(2) is a change of exponent.
    // Check both sides, including different exponents in adjacent lanes.
    for (0..52) |i| {
        var input: Vec = undefined;
        inline for (0..VecLen) |lane| {
            const exponent = @as(f32, @floatFromInt(i)) - 25.5;
            const offset = @as(f32, @floatFromInt(lane)) - @as(f32, VecLen / 2);
            input[lane] = exponent * std.math.ln2 + offset * 0.000001;
        }
        const exp = fastExpVec(input);
        const sigmoid = sigmoidVec(input);
        const tanh = tanhVec(input);
        inline for (0..VecLen) |lane| {
            const x: f64 = input[lane];
            try std.testing.expectApproxEqRel(@as(f32, @floatCast(@exp(x))), exp[lane], 2e-7);
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(1.0 / (1.0 + @exp(-x)))), sigmoid[lane], 1.2e-7);
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(std.math.tanh(x))), tanh[lane], 1.5e-7);
        }
    }
}

test "SIMD tanh preserves small signed cell updates" {
    for ([_]f32{ -1e-8, 1e-8, 1e-6, -1e-6, 0.0 }) |x| {
        try std.testing.expectApproxEqAbs(x, tanhVec(@splat(x))[0], @abs(x) * 2e-7);
    }
}
