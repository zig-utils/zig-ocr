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

/// Accumulate a packed panel into C with a register block and scalar tails.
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
    // AArch64 has 32 vector registers. Accumulate four rows of four
    // vectors to reuse each scalar across 16 columns. Keep the existing
    // six rows of two vectors on targets with fewer registers.
    const neon = builtin.cpu.arch == .aarch64;
    const rows = if (neon) 4 else 6;
    const widths = if (neon) .{ 4, 2, 1 } else .{ 2, 1 };
    var i: usize = 0;
    inline for (.{ rows, 1 }) |mr| {
        while (i + mr <= m) : (i += mr) {
            var j: usize = 0;
            inline for (widths) |nr| {
                while (j + nr * VecLen <= j_len) : (j += nr * VecLen) {
                    var acc: [mr][nr]Vec = undefined;
                    inline for (0..mr) |r| {
                        inline for (0..nr) |v| {
                            const idx = (i + r) * ldc + j0 + j + v * VecLen;
                            acc[r][v] = c[idx..][0..VecLen].*;
                        }
                    }
                    for (0..p_len) |pr| {
                        var bv: [nr]Vec = undefined;
                        inline for (0..nr) |v| bv[v] = b_pack[pr * BN + j + v * VecLen ..][0..VecLen].*;
                        inline for (0..mr) |r| {
                            const av: Vec = @splat(a[(i + r) * lda + p0 + pr]);
                            inline for (0..nr) |v| acc[r][v] = fma(Vec, av, bv[v], acc[r][v]);
                        }
                    }
                    inline for (0..mr) |r| {
                        inline for (0..nr) |v| {
                            const idx = (i + r) * ldc + j0 + j + v * VecLen;
                            c[idx..][0..VecLen].* = acc[r][v];
                        }
                    }
                }
            }
            while (j < j_len) : (j += 1) {
                var acc: [mr]f32 = undefined;
                inline for (0..mr) |r| acc[r] = c[(i + r) * ldc + j0 + j];
                for (0..p_len) |pr| {
                    const bv = b_pack[pr * BN + j];
                    inline for (0..mr) |r| acc[r] += a[(i + r) * lda + p0 + pr] * bv;
                }
                inline for (0..mr) |r| c[(i + r) * ldc + j0 + j] = acc[r];
            }
        }
    }
}

/// Packs each `BK x BN` B-panel (`32 KB`, L1d-resident) contiguously to eliminate
/// strided TLB/cache thrashing on large `im2col` Conv2D matrices, then uses
/// the same register block for both full panels and their tails.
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

/// L1-packed `C += alpha * A * B^T` for batched LSTM input projections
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

// Fold four independent SDOT accumulators into four adjacent outputs
// without extracting scalar lanes between reductions.
const DotLanes = @Vector(4, i32);

inline fn pairAdd(a: DotLanes, b: DotLanes) DotLanes {
    return @shuffle(i32, a, b, [4]i32{ 0, 2, -1, -3 }) + @shuffle(i32, a, b, [4]i32{ 1, 3, -2, -4 });
}

inline fn sumDots(a: DotLanes, b: DotLanes, c: DotLanes, d: DotLanes) DotLanes {
    return pairAdd(pairAdd(a, b), pairAdd(c, d));
}

// Multiply consecutive weight rows by one signed byte vector. Keep the
// accumulators in registers and reuse each input load across all rows.
inline fn dotRows(comptime n: usize, x: []const i8, w: []const i8) [n]i32 {
    const Acc = @Vector(if (has_arm_dotprod) 4 else 8, i32);
    var acc: [n]Acc = @splat(@splat(0));
    var p: usize = 0;
    while (p + 16 <= x.len) : (p += 16) {
        const xv: @Vector(16, i8) = x[p..][0..16].*;
        inline for (0..n) |i| {
            const y: @Vector(16, i8) = w[i * x.len + p ..][0..16].*;
            if (has_arm_dotprod) {
                acc[i] = sdot4(acc[i], xv, y);
            } else if (has_x86_avx2) {
                acc[i] = avx2Dot16I8(acc[i], xv, y);
            } else {
                const prod = @as(@Vector(16, i16), xv) * @as(@Vector(16, i16), y);
                inline for (0..8) |k| acc[i][k] += @as(i32, prod[k]) + prod[k + 8];
            }
        }
    }
    var sums: [n]i32 = undefined;
    if (has_arm_dotprod and n == 8) {
        sums[0..4].* = sumDots(acc[0], acc[1], acc[2], acc[3]);
        sums[4..8].* = sumDots(acc[4], acc[5], acc[6], acc[7]);
    } else {
        inline for (0..n) |i| sums[i] = @reduce(.Add, acc[i]);
    }
    while (p < x.len) : (p += 1) {
        inline for (0..n) |i| sums[i] += @as(i32, x[p]) * w[i * x.len + p];
    }
    return sums;
}

fn quantizedMatVec(x: []const i8, x_scale: f32, weights: []const i8, scales: []const f32, bias: ?[]const f32, y: []f32) void {
    var j: usize = 0;
    while (j + 8 <= y.len) : (j += 8) {
        const sums = dotRows(8, x, weights[j * x.len ..]);
        inline for (0..8 / VecLen) |v| {
            const offset = v * VecLen;
            const col = j + offset;
            const total: @Vector(VecLen, i32) = sums[offset..][0..VecLen].*;
            const sc: Vec = scales[col..][0..VecLen].*;
            const bv: Vec = if (bias) |b| b[col..][0..VecLen].* else @splat(0);
            y[col..][0..VecLen].* = @as(Vec, @floatFromInt(total)) * (sc * @as(Vec, @splat(x_scale))) + bv;
        }
    }
    while (j < y.len) : (j += 1) {
        const sum = dotRows(1, x, weights[j * x.len ..])[0];
        y[j] = @as(f32, @floatFromInt(sum)) * (x_scale * scales[j]) + (if (bias) |b| b[j] else 0.0);
    }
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
                    var sums0 = sumDots(a00, a01, a02, a03);
                    var sums1 = sumDots(a10, a11, a12, a13);
                    var sums2 = sumDots(a20, a21, a22, a23);
                    var sums3 = sumDots(a30, a31, a32, a33);
                    while (p < k) : (p += 1) {
                        const col = V4i32{ w0[p], w1[p], w2[p], w3[p] };
                        sums0 += @as(V4i32, @splat(xq0[p])) * col;
                        sums1 += @as(V4i32, @splat(xq1[p])) * col;
                        sums2 += @as(V4i32, @splat(xq2[p])) * col;
                        sums3 += @as(V4i32, @splat(xq3[p])) * col;
                    }
                    const sc: @Vector(4, f32) = scales[j..][0..4].*;
                    const bv: @Vector(4, f32) = if (bias) |b| b[j..][0..4].* else @splat(0.0);
                    y0[j..][0..4].* = @as(@Vector(4, f32), @floatFromInt(sums0)) * (sc * @as(@Vector(4, f32), @splat(xs0))) + bv;
                    y1[j..][0..4].* = @as(@Vector(4, f32), @floatFromInt(sums1)) * (sc * @as(@Vector(4, f32), @splat(xs1))) + bv;
                    y2[j..][0..4].* = @as(@Vector(4, f32), @floatFromInt(sums2)) * (sc * @as(@Vector(4, f32), @splat(xs2))) + bv;
                    y3[j..][0..4].* = @as(@Vector(4, f32), @floatFromInt(sums3)) * (sc * @as(@Vector(4, f32), @splat(xs3))) + bv;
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

                quantizedMatVec(xq0, x_scale, w_int8, scales, bias, yrow);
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

                quantizedMatVec(xq0, x_scale, w_int8, scales, bias, yrow);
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

            quantizedMatVec(xq0, x_scale, w_int8, scales, bias, yrow);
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

test "packed matrix panels preserve strides, partial sums and odd tails" {
    const m = 13;
    const n = 159;
    const k = 75;
    const lda = k + 3;
    const ldc = n + 2;
    var a: [m * lda]f32 = undefined;
    var b: [(n + 4) * (k + 4)]f32 = undefined;
    var c: [m * ldc]f32 = undefined;
    for (&a, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 11)) - 5;
    for (&b, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) - 6;

    for ([_]bool{ false, true }) |transpose| {
        const ldb = if (transpose) @as(usize, k + 4) else n + 4;
        @memset(&c, 3);
        sgemm(false, transpose, m, n, k, 0.5, &a, lda, &b, ldb, -2, &c, ldc);
        for (0..m) |i| {
            for (0..n) |j| {
                var expected: f32 = -6;
                for (0..k) |p| {
                    const idx = if (transpose) j * ldb + p else p * ldb + j;
                    expected += 0.5 * a[i * lda + p] * b[idx];
                }
                try std.testing.expectEqual(expected, c[i * ldc + j]);
            }
            try std.testing.expectEqualSlices(f32, &.{ 3, 3 }, c[i * ldc + n ..][0..2]);
        }
    }
}

test "signed byte matrix-vector products match integer sums through row and column tails" {
    const n = 13;
    var x: [2048]i8 = undefined;
    var w: [n * x.len]i8 = undefined;
    var rng = std.Random.DefaultPrng.init(92);
    rng.random().bytes(std.mem.sliceAsBytes(&x));
    rng.random().bytes(std.mem.sliceAsBytes(&w));
    // Two (-128) * (-128) products already exceed a signed 16-bit sum.
    @memset(x[0..16], -128);
    @memset(w[0..16], -128);
    var scales: [n]f32 = undefined;
    for (&scales, 0..) |*s, i| s.* = @as(f32, @floatFromInt(i + 1)) / 64;
    const b: [n]f32 = @splat(-2.5);
    for ([_]usize{ 16, 17, 31, 48, 63, 97, 2048 }) |k| {
        for ([_]?[]const f32{ null, &b }) |bias| {
            var y: [n]f32 = undefined;
            quantizedMatVec(x[0..k], 0.25, w[0 .. n * k], &scales, bias, &y);
            for (y, 0..) |v, j| {
                var sum: i32 = 0;
                for (x[0..k], w[j * k ..][0..k]) |a1, a2| sum += @as(i32, a1) * a2;
                const expected = @as(f32, @floatFromInt(sum)) * (0.25 * scales[j]) + (if (bias) |bb| bb[j] else 0);
                try std.testing.expectEqual(expected, v);
            }
        }
    }
}

test "INT8 gate tiles and trailing rows match scalar signed dot products exactly" {
    const m = 9;
    const n = 11;
    var x: [m * 2048]f32 = undefined;
    var w: [n * 2048]i8 = undefined;
    var scales: [n]f32 = undefined;
    var bias: [n]f32 = undefined;
    var y: [m * n]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(322);
    rng.random().bytes(std.mem.sliceAsBytes(&w));
    for (&scales, &bias, 0..) |*s, *b, col| {
        s.* = @as(f32, @floatFromInt(col + 1)) / 64;
        b.* = @as(f32, @floatFromInt(col)) - 4;
    }
    for ([_]usize{ 16, 17, 31, 64, 96, 99, 384, 2048 }) |k| {
        // Exact integer inputs with a known, different quantization scale
        // for each row. Include an entirely blank row in the second tile.
        for (0..m) |i| {
            const scale: f32 = @floatFromInt(i + 1);
            const row = x[i * k ..][0..k];
            for (row) |*v| v.* = @as(f32, @floatFromInt(rng.random().intRangeAtMost(i8, -127, 127))) * scale;
            row[0] = -127 * scale;
            if (i == 6) @memset(row, 0);
        }
        for ([_]?[]const f32{ null, &bias }) |b| {
            matmulInt8NT(m, n, k, x[0 .. m * k], w[0 .. n * k], &scales, b, &y);
            for (0..m) |i| {
                const scale: f32 = @floatFromInt(i + 1);
                for (0..n) |j| {
                    var total: i32 = 0;
                    for (x[i * k ..][0..k], w[j * k ..][0..k]) |a, v| total += @as(i32, @intFromFloat(a / scale)) * v;
                    const expected = @as(f32, @floatFromInt(total)) * (scale * scales[j]) + (if (b) |bv| bv[j] else 0);
                    try std.testing.expectEqual(expected, y[i * n + j]);
                }
            }
        }
    }
}

test "packed recurrent gates preserve signed matrix products and decline unsupported plans" {
    const a = std.testing.allocator;
    var x: [512]f32 = undefined;
    var scales: [2048]f32 = undefined;
    var expected: [2048]f32 = undefined;
    var actual: [2048]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(182);
    const random = rng.random();
    for (&scales) |*s| s.* = random.float(f32) * 0.25;
    try std.testing.expect(prepareRecurrent(a, 31, 64, &.{}) == null);
    try std.testing.expect(prepareRecurrent(a, 32, 63, &.{}) == null);
    try std.testing.expect(prepareRecurrent(a, 32, 528, &.{}) == null);
    try std.testing.expect(prepareRecurrent(a, 32, 64, &.{}) == null);
    for ([_]usize{ 16, 48, 64, 96, 128, 384, 512 }) |k| {
        const n = 4 * k;
        const w = try a.alloc(i8, n * k);
        defer a.free(w);
        random.bytes(std.mem.sliceAsBytes(w));
        @memset(w[0..k], -128);
        const gates = prepareRecurrent(a, 32, k, w);
        if (!has_arm_dotprod) {
            try std.testing.expect(gates == null);
            continue;
        }
        defer a.free(gates.?);
        var no_memory = std.heap.FixedBufferAllocator.init(&.{});
        try std.testing.expect(prepareRecurrent(no_memory.allocator(), 32, k, w) == null);
        for (0..4) |trial| {
            for (x[0..k]) |*v| v.* = switch (trial) {
                0 => 0,
                1 => -1,
                2 => 1e-15,
                else => random.float(f32) * 2 - 1,
            };
            matmulInt8NT(1, n, k, x[0..k], w, scales[0..n], null, expected[0..n]);
            recurrentProduct(x[0..k], w, gates, scales[0..n], actual[0..n]);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected[0..n]), std.mem.sliceAsBytes(actual[0..n]));
        }
    }
}

/// For a long single sequence, transpose the hidden-state weights once.
/// Each SDOT lane then accumulates a distinct output, with no horizontal
/// reduction. Scratch is bounded at 1 MiB and optional on allocation failure.
pub fn prepareRecurrent(a: std.mem.Allocator, steps: usize, h: usize, w: []const i8) ?[]i8 {
    if (!has_arm_dotprod or steps < 32 or h < 16 or h > 512 or h % 16 != 0 or w.len != 4 * h * h) return null;
    const scratch = a.alloc(i8, w.len) catch return null;
    packGate(32, h, w, scratch);
    return scratch;
}

pub fn recurrentProduct(x: []const f32, w: []const i8, prepared: ?[]const i8, scales: []const f32, y: []f32) void {
    if (comptime has_arm_dotprod) {
        if (prepared) |buf| {
            gate(32, x, buf, scales, y);
            return;
        }
    }
    matmulInt8NT(1, y.len, x.len, x, w, scales, null, y);
}

const ByteGroup = @Vector(16, i8);
inline fn laneProduct(comptime lane: usize, value: DotLanes, weights: ByteGroup, input: ByteGroup) DotLanes {
    var output = value;
    asm ("sdot %[output].4s, %[weights].16b, %[input].4b[" ++ "0123"[lane .. lane + 1] ++ "]"
        : [output] "+w" (output),
        : [input] "w" (input),
          [weights] "w" (weights),
    );
    return output;
}
fn packGate(comptime tile: usize, k: usize, w: []const i8, dst: []i8) void {
    std.debug.assert(k > 0 and k % 16 == 0 and w.len % (k * tile) == 0 and w.len == dst.len);
    var base: usize = 0;
    while (base < w.len) : (base += tile * k) {
        var p: usize = 0;
        while (p < k) : (p += 4) {
            inline for (0..tile) |col| {
                dst[base + p * tile + 4 * col ..][0..4].* = w[base + col * k + p ..][0..4].*;
            }
        }
    }
}
noinline fn gate(comptime tile: usize, x: []const f32, weights: []const i8, scales: []const f32, y: []f32) void {
    const k = x.len;
    std.debug.assert(has_arm_dotprod and k <= 2048 and k >= 16 and k % 16 == 0 and y.len % tile == 0 and weights.len == k * y.len);
    var buf: [2048]i8 = undefined;
    const xscale = quantizeRowToI8(x, buf[0..k]) orelse {
        @memset(y, 0);
        return;
    };
    const FV = @Vector(4, f32);
    var j: usize = 0;
    while (j < y.len) : (j += tile) {
        var sum: [tile / 4]DotLanes = @splat(@splat(0));
        var p: usize = 0;
        while (p < k) : (p += 16) {
            const v: ByteGroup = buf[p..][0..16].*;
            const base = j * k + p * tile;
            inline for (0..4) |lane| {
                inline for (0..tile / 4) |b| {
                    const w: ByteGroup = weights[base + lane * 4 * tile + b * 16 ..][0..16].*;
                    sum[b] = laneProduct(lane, sum[b], w, v);
                }
            }
        }
        inline for (0..tile / 4) |b| {
            const sc: FV = scales[j + 4 * b ..][0..4].*;
            y[j + 4 * b ..][0..4].* = @as(FV, @floatFromInt(sum[b])) * (sc * @as(FV, @splat(xscale))) + @as(FV, @splat(0));
        }
    }
}
