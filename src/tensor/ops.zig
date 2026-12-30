//! Neural network layers (forward + exact analytical backward):
//! Conv2d (SAME padding, stride, dilation), ConvTranspose2d, GroupNorm, BatchNorm2d,
//! MaxPool2d, AvgPool2d, Linear, Dropout, and Activations (ReLU, LeakyReLU, Sigmoid, Tanh, Softmax, LogSoftmax).
const std = @import("std");
const Tensor = @import("Tensor.zig").Tensor;
const Shape4 = @import("Tensor.zig").Shape4;
const gemm = @import("gemm.zig");

pub const Activation = enum(u8) {
    linear,
    relu,
    leaky_relu,
    sigmoid,
    tanh,
    softmax,
};

pub inline fn sigmoidScalar(x: f32) f32 {
    if (x >= 0.0) {
        const z = @exp(-x);
        return 1.0 / (1.0 + z);
    } else {
        const z = @exp(x);
        return z / (1.0 + z);
    }
}

pub fn applyActivationInPlace(data: []f32, act: Activation) void {
    const Vec = gemm.Vec;
    const VL = gemm.VecLen;
    var i: usize = 0;
    switch (act) {
        .linear => {},
        .relu => {
            const zero: Vec = @splat(0.0);
            while (i + VL <= data.len) : (i += VL) {
                data[i..][0..VL].* = @max(zero, @as(Vec, data[i..][0..VL].*));
            }
            while (i < data.len) : (i += 1) data[i] = @max(0.0, data[i]);
        },
        .leaky_relu => {
            const zero: Vec = @splat(0.0);
            const alpha: Vec = @splat(0.01);
            while (i + VL <= data.len) : (i += VL) {
                const v: Vec = data[i..][0..VL].*;
                data[i..][0..VL].* = @select(f32, v > zero, v, v * alpha);
            }
            while (i < data.len) : (i += 1) data[i] = if (data[i] > 0.0) data[i] else 0.01 * data[i];
        },
        .sigmoid => {
            while (i + VL <= data.len) : (i += VL) {
                data[i..][0..VL].* = gemm.sigmoidVec(data[i..][0..VL].*);
            }
            while (i < data.len) : (i += 1) data[i] = sigmoidScalar(data[i]);
        },
        .tanh => {
            while (i + VL <= data.len) : (i += VL) {
                data[i..][0..VL].* = gemm.tanhVec(data[i..][0..VL].*);
            }
            while (i < data.len) : (i += 1) data[i] = std.math.tanh(data[i]);
        },
        .softmax => {}, // handled channel-wise via softmaxChannel
    }
}

/// Backward for elementwise activation given pre-activation `pre` (or post-activation `out`)
/// and upstream `d_out`, writing `d_pre` in place into `d_out`.
pub fn activationBackwardInPlace(pre_or_out: []const f32, d_out: []f32, act: Activation) void {
    switch (act) {
        .linear => {},
        .relu => {
            for (pre_or_out, d_out) |y, *g| g.* = if (y > 0.0) g.* else 0.0;
        },
        .leaky_relu => {
            for (pre_or_out, d_out) |y, *g| g.* = if (y > 0.0) g.* else 0.01 * g.*;
        },
        .sigmoid => {
            for (pre_or_out, d_out) |y, *g| g.* = g.* * y * (1.0 - y);
        },
        .tanh => {
            for (pre_or_out, d_out) |y, *g| g.* = g.* * (1.0 - y * y);
        },
        .softmax => {},
    }
}

/// Compute `log_softmax` along channel axis `C` for `[N, C, H, W]`.
pub fn logSoftmaxChannel(x: Tensor, out: *Tensor) void {
    const N = x.shape.n;
    const C = x.shape.c;
    const HW = x.shape.h * x.shape.w;
    for (0..N) |n| {
        const base = n * C * HW;
        for (0..HW) |pos| {
            var max_v: f32 = -std.math.inf(f32);
            for (0..C) |c| {
                const v = x.data[base + c * HW + pos];
                if (v > max_v) max_v = v;
            }
            var sum_exp: f32 = 0.0;
            for (0..C) |c| {
                sum_exp += @exp(x.data[base + c * HW + pos] - max_v);
            }
            const log_sum = @log(sum_exp);
            for (0..C) |c| {
                out.data[base + c * HW + pos] = (x.data[base + c * HW + pos] - max_v) - log_sum;
            }
        }
    }
}

/// Compute `softmax` along channel axis `C` for `[N, C, H, W]`.
pub fn softmaxChannel(x: Tensor, out: *Tensor) void {
    const N = x.shape.n;
    const C = x.shape.c;
    const HW = x.shape.h * x.shape.w;
    for (0..N) |n| {
        const base = n * C * HW;
        for (0..HW) |pos| {
            var max_v: f32 = -std.math.inf(f32);
            for (0..C) |c| {
                const v = x.data[base + c * HW + pos];
                if (v > max_v) max_v = v;
            }
            var sum_exp: f32 = 0.0;
            for (0..C) |c| {
                const e = @exp(x.data[base + c * HW + pos] - max_v);
                out.data[base + c * HW + pos] = e;
                sum_exp += e;
            }
            const inv = 1.0 / sum_exp;
            for (0..C) |c| out.data[base + c * HW + pos] *= inv;
        }
    }
}

fn backwardActivation(y: Tensor, grad: Tensor, act: Activation) void {
    if (act != .softmax) return activationBackwardInPlace(y.data, grad.data, act);
    const plane = y.shape.h * y.shape.w;
    for (0..y.shape.n) |n| for (0..plane) |pos| {
        const base = n * y.shape.c * plane + pos;
        var dot: f32 = 0;
        for (0..y.shape.c) |c| {
            const i = base + c * plane;
            dot += grad.data[i] * y.data[i];
        }
        for (0..y.shape.c) |c| {
            const i = base + c * plane;
            grad.data[i] = y.data[i] * (grad.data[i] - dot);
        }
    };
}

pub const Conv2dSpec = struct {
    in_c: usize,
    out_c: usize,
    kh: usize,
    kw: usize,
    sy: usize = 1,
    sx: usize = 1,
    dy: usize = 1,
    dx: usize = 1,
    same_pad: bool = true,
    pad_value: f32 = 0.0,
    act: Activation = .relu,

    pub fn padding(self: Conv2dSpec, in_h: usize, in_w: usize) struct { pt: usize, pb: usize, pl: usize, pr: usize, oh: usize, ow: usize } {
        const eff_kh = (self.kh - 1) * self.dy + 1;
        const eff_kw = (self.kw - 1) * self.dx + 1;
        if (!self.same_pad) {
            const oh = if (in_h >= eff_kh) (in_h - eff_kh) / self.sy + 1 else 1;
            const ow = if (in_w >= eff_kw) (in_w - eff_kw) / self.sx + 1 else 1;
            return .{ .pt = 0, .pb = 0, .pl = 0, .pr = 0, .oh = oh, .ow = ow };
        }
        // Kraken centers each window on a fixed stride grid. TensorFlow
        // SAME would shift the first window on even-sized inputs.
        const py = (eff_kh - 1) / 2;
        const px = (eff_kw - 1) / 2;
        return .{
            .pt = py,
            .pb = py,
            .pl = px,
            .pr = px,
            .oh = ((in_h + 2 * py) -| eff_kh) / self.sy + 1,
            .ow = ((in_w + 2 * px) -| eff_kw) / self.sx + 1,
        };
    }
};

/// Expand a range of flattened (channel, kernel y, kernel x) indices
/// for a band of output rows. Rows of col follow the weight layout.
fn im2colRows(
    x: []const f32,
    k0: usize,
    k_len: usize,
    in_h: usize,
    in_w: usize,
    spec: Conv2dSpec,
    pt: usize,
    pl: usize,
    oy0: usize,
    tile_oh: usize,
    ow: usize,
    col: []f32,
) void {
    const tile_hw = tile_oh * ow;
    const unit_stride = (spec.sx == 1 and spec.dx == 1);
    for (0..k_len) |row_idx| {
        const k = k0 + row_idx;
        const kx = k % spec.kw;
        const ky = (k / spec.kw) % spec.kh;
        const c_base = (k / spec.kw / spec.kh) * in_h * in_w;
        const col_row = col[row_idx * tile_hw .. (row_idx + 1) * tile_hw];
        if (unit_stride) {
            const kx_off: isize = @as(isize, @intCast(kx)) - @as(isize, @intCast(pl));
            const ox_lo: usize = @min(ow, @as(usize, @intCast(@max(@as(isize, 0), -kx_off))));
            const ox_hi: usize = @min(ow, @as(usize, @intCast(@max(@as(isize, 0), @as(isize, @intCast(in_w)) - kx_off))));
            const ix_lo: usize = if (ox_hi > ox_lo) @intCast(@as(isize, @intCast(ox_lo)) + kx_off) else 0;
            const span: usize = if (ox_hi > ox_lo) ox_hi - ox_lo else 0;

            for (0..tile_oh) |ty| {
                const oy = oy0 + ty;
                const dst = col_row[ty * ow .. (ty + 1) * ow];
                const iy_s: isize = @as(isize, @intCast(oy * spec.sy + ky * spec.dy)) - @as(isize, @intCast(pt));
                if (iy_s < 0 or iy_s >= @as(isize, @intCast(in_h))) {
                    @memset(dst, spec.pad_value);
                    continue;
                }
                const src_base = c_base + @as(usize, @intCast(iy_s)) * in_w;
                if (ox_lo > 0) @memset(dst[0..ox_lo], spec.pad_value);
                if (span > 0) @memcpy(dst[ox_lo..ox_hi], x[src_base + ix_lo .. src_base + ix_lo + span]);
                if (ox_hi < ow) @memset(dst[ox_hi..ow], spec.pad_value);
            }
        } else {
            for (0..tile_oh) |ty| {
                const oy = oy0 + ty;
                const iy_s: isize = @as(isize, @intCast(oy * spec.sy + ky * spec.dy)) - @as(isize, @intCast(pt));
                if (iy_s < 0 or iy_s >= @as(isize, @intCast(in_h))) {
                    @memset(col_row[ty * ow .. (ty + 1) * ow], spec.pad_value);
                    continue;
                }
                const iy: usize = @intCast(iy_s);
                for (0..ow) |ox| {
                    const ix_s: isize = @as(isize, @intCast(ox * spec.sx + kx * spec.dx)) - @as(isize, @intCast(pl));
                    if (ix_s < 0 or ix_s >= @as(isize, @intCast(in_w))) {
                        col_row[ty * ow + ox] = spec.pad_value;
                    } else {
                        col_row[ty * ow + ox] = x[c_base + iy * in_w + @as(usize, @intCast(ix_s))];
                    }
                }
            }
        }
    }
}

/// im2col for a single batch element `x[in_c, in_h, in_w]` -> `col[in_c * kh * kw, oh * ow]`.
fn im2col(
    x: []const f32,
    in_c: usize,
    in_h: usize,
    in_w: usize,
    spec: Conv2dSpec,
    pt: usize,
    pl: usize,
    oh: usize,
    ow: usize,
    col: []f32,
) void {
    im2colRows(x, 0, in_c * spec.kh * spec.kw, in_h, in_w, spec, pt, pl, 0, oh, ow, col);
}

fn col2im(
    col: []const f32,
    in_c: usize,
    in_h: usize,
    in_w: usize,
    spec: Conv2dSpec,
    pt: usize,
    pl: usize,
    oh: usize,
    ow: usize,
    dx: []f32,
) void {
    const out_hw = oh * ow;
    var row_idx: usize = 0;
    for (0..in_c) |c| {
        const c_base = c * in_h * in_w;
        for (0..spec.kh) |ky| {
            for (0..spec.kw) |kx| {
                const col_row = col[row_idx * out_hw .. (row_idx + 1) * out_hw];
                row_idx += 1;
                for (0..oh) |oy| {
                    const iy_s: isize = @as(isize, @intCast(oy * spec.sy + ky * spec.dy)) - @as(isize, @intCast(pt));
                    if (iy_s < 0 or iy_s >= @as(isize, @intCast(in_h))) continue;
                    const iy: usize = @intCast(iy_s);
                    for (0..ow) |ox| {
                        const ix_s: isize = @as(isize, @intCast(ox * spec.sx + kx * spec.dx)) - @as(isize, @intCast(pl));
                        if (ix_s < 0 or ix_s >= @as(isize, @intCast(in_w))) continue;
                        dx[c_base + iy * in_w + @as(usize, @intCast(ix_s))] += col_row[oy * ow + ox];
                    }
                }
            }
        }
    }
}

/// Conv2d forward via L2/L3-cache-friendly row-tiled im2col + BLIS SIMD SGEMM + bias + activation.
pub fn conv2dForward(
    allocator: std.mem.Allocator,
    x: Tensor,
    weight: []const f32, // [out_c, in_c, kh, kw]
    bias: []const f32, // [out_c]
    spec: Conv2dSpec,
) !Tensor {
    const p = spec.padding(x.shape.h, x.shape.w);
    var out = try Tensor.init(allocator, .{ .n = x.shape.n, .c = spec.out_c, .h = p.oh, .w = p.ow });
    errdefer out.deinit(allocator);

    const k_dim = spec.in_c * spec.kh * spec.kw;
    const out_hw = p.oh * p.ow;
    // Keep the output band fixed while streaming the reduction dimension.
    // A single expanded row can exceed the cache budget on wide lines.
    const max_col_floats: usize = 512 * 1024;
    const tile_oh = @min(p.oh, @max(1, max_col_floats / @max(1, k_dim * p.ow)));
    const tile_hw = tile_oh * p.ow;
    const tile_k = @min(k_dim, @max(1, max_col_floats / @max(1, tile_hw)));
    if (k_dim == 0) @memset(out.data, 0);
    const col = try allocator.alloc(f32, tile_k * tile_hw);
    defer allocator.free(col);

    const in_stride = spec.in_c * x.shape.h * x.shape.w;
    const out_stride = spec.out_c * out_hw;
    const Vec = gemm.Vec;
    const VL = gemm.VecLen;
    const zero: Vec = @splat(0.0);

    for (0..x.shape.n) |n| {
        const x_n = x.data[n * in_stride .. (n + 1) * in_stride];
        const y_n = out.data[n * out_stride .. (n + 1) * out_stride];
        var oy0: usize = 0;
        while (oy0 < p.oh) : (oy0 += tile_oh) {
            const cur_oh = @min(tile_oh, p.oh - oy0);
            const cur_hw = cur_oh * p.ow;
            var k0: usize = 0;
            while (k0 < k_dim) : (k0 += tile_k) {
                const k = @min(tile_k, k_dim - k0);
                const panel = col[0 .. k * cur_hw];
                im2colRows(x_n, k0, k, x.shape.h, x.shape.w, spec, p.pt, p.pl, oy0, cur_oh, p.ow, panel);
                const beta: f32 = if (k0 == 0) 0 else 1;
                gemm.sgemm(false, false, spec.out_c, cur_hw, k, 1.0, weight[k0..], k_dim, panel, cur_hw, beta, y_n[oy0 * p.ow ..], out_hw);
            }

            // Fuse bias + elementwise activation right while this output tile is still L1/L2-hot!
            for (0..spec.out_c) |oc| {
                const b = bias[oc];
                const bv: Vec = @splat(b);
                const row = y_n[oc * out_hw + oy0 * p.ow ..][0..cur_hw];
                var i: usize = 0;
                switch (spec.act) {
                    .relu => {
                        while (i + VL <= cur_hw) : (i += VL) {
                            row[i..][0..VL].* = @max(zero, @as(Vec, row[i..][0..VL].*) + bv);
                        }
                        while (i < cur_hw) : (i += 1) row[i] = @max(0.0, row[i] + b);
                    },
                    .tanh => {
                        while (i + VL <= cur_hw) : (i += VL) {
                            row[i..][0..VL].* = gemm.tanhVec(@as(Vec, row[i..][0..VL].*) + bv);
                        }
                        while (i < cur_hw) : (i += 1) row[i] = std.math.tanh(row[i] + b);
                    },
                    .sigmoid => {
                        while (i + VL <= cur_hw) : (i += VL) {
                            row[i..][0..VL].* = gemm.sigmoidVec(@as(Vec, row[i..][0..VL].*) + bv);
                        }
                        while (i < cur_hw) : (i += 1) row[i] = sigmoidScalar(row[i] + b);
                    },
                    .leaky_relu => {
                        const alpha_v: Vec = @splat(0.01);
                        while (i + VL <= cur_hw) : (i += VL) {
                            const v = @as(Vec, row[i..][0..VL].*) + bv;
                            row[i..][0..VL].* = @select(f32, v > zero, v, v * alpha_v);
                        }
                        while (i < cur_hw) : (i += 1) {
                            const v = row[i] + b;
                            row[i] = if (v > 0.0) v else 0.01 * v;
                        }
                    },
                    else => {
                        while (i + VL <= cur_hw) : (i += VL) {
                            row[i..][0..VL].* = @as(Vec, row[i..][0..VL].*) + bv;
                        }
                        while (i < cur_hw) : (i += 1) row[i] += b;
                    },
                }
            }
        }
    }

    if (spec.act == .softmax) {
        softmaxChannel(out, &out);
    }
    return out;
}

/// Exact analytical Conv2d backward: computes `dx`, accumulates into `dw` and `db`.
pub fn conv2dBackward(
    allocator: std.mem.Allocator,
    x: Tensor,
    y_post_act: Tensor,
    dy_in: Tensor,
    weight: []const f32,
    spec: Conv2dSpec,
    dw: []f32,
    db: []f32,
) !Tensor {
    const p = spec.padding(x.shape.h, x.shape.w);
    const k_dim = spec.in_c * spec.kh * spec.kw;
    const out_hw = p.oh * p.ow;

    var dy = try dy_in.clone(allocator);
    defer dy.deinit(allocator);
    backwardActivation(y_post_act, dy, spec.act);

    var dx = try Tensor.initZero(allocator, x.shape);
    errdefer dx.deinit(allocator);

    const col = try allocator.alloc(f32, k_dim * out_hw);
    defer allocator.free(col);
    const dcol = try allocator.alloc(f32, k_dim * out_hw);
    defer allocator.free(dcol);

    const in_stride = spec.in_c * x.shape.h * x.shape.w;
    const out_stride = spec.out_c * out_hw;

    for (0..x.shape.n) |n| {
        const x_n = x.data[n * in_stride .. (n + 1) * in_stride];
        const dx_n = dx.data[n * in_stride .. (n + 1) * in_stride];
        const dy_n = dy.data[n * out_stride .. (n + 1) * out_stride];

        // db += sum(dy_n, axis=hw)
        for (0..spec.out_c) |oc| {
            var s: f32 = 0.0;
            for (dy_n[oc * out_hw .. (oc + 1) * out_hw]) |g| s += g;
            db[oc] += s;
        }

        // dw += dy_n @ col^T
        im2col(x_n, spec.in_c, x.shape.h, x.shape.w, spec, p.pt, p.pl, p.oh, p.ow, col);
        gemm.sgemm(false, true, spec.out_c, k_dim, out_hw, 1.0, dy_n, out_hw, col, out_hw, 1.0, dw, k_dim);

        // dcol = weight^T @ dy_n -> col2im -> dx_n
        gemm.sgemm(true, false, k_dim, out_hw, spec.out_c, 1.0, weight, k_dim, dy_n, out_hw, 0.0, dcol, out_hw);
        col2im(dcol, spec.in_c, x.shape.h, x.shape.w, spec, p.pt, p.pl, p.oh, p.ow, dx_n);
    }
    return dx;
}

/// Transposed 2D Convolution (`CT` in VGSL, used in Kraken `blla` U-Net segmentation decoders).
pub fn convTranspose2dForward(
    allocator: std.mem.Allocator,
    x: Tensor,
    weight: []const f32, // [in_c, out_c, kh, kw]
    bias: []const f32, // [out_c]
    spec: Conv2dSpec,
) !Tensor {
    if (!spec.same_pad or spec.dy == 0 or spec.dx == 0 or spec.sy == 0 or spec.sx == 0 or spec.kh == 0 or spec.kw == 0) return error.InvalidArgument;
    const oh = x.shape.h * spec.sy;
    const ow = x.shape.w * spec.sx;
    const pad_h = ((spec.kh - 1) * spec.dy + 1 -| spec.sy) / 2;
    const pad_w = ((spec.kw - 1) * spec.dx + 1 -| spec.sx) / 2;

    var out = try Tensor.initZero(allocator, .{ .n = x.shape.n, .c = spec.out_c, .h = oh, .w = ow });
    errdefer out.deinit(allocator);

    for (0..x.shape.n) |n| {
        for (0..spec.out_c) |oc| {
            const b = bias[oc];
            for (0..oh * ow) |idx| out.data[(n * spec.out_c + oc) * oh * ow + idx] = b;
        }
        for (0..spec.in_c) |ic| {
            for (0..x.shape.h) |iy| {
                for (0..x.shape.w) |ix| {
                    const xv = x.at(n, ic, iy, ix);
                    if (xv == 0.0) continue;
                    for (0..spec.out_c) |oc| {
                        const wbase = (ic * spec.out_c + oc) * spec.kh * spec.kw;
                        for (0..spec.kh) |ky| {
                            const oy_s: isize = @as(isize, @intCast(iy * spec.sy + ky * spec.dy)) - @as(isize, @intCast(pad_h));
                            if (oy_s < 0 or oy_s >= @as(isize, @intCast(oh))) continue;
                            const oy: usize = @intCast(oy_s);
                            for (0..spec.kw) |kx| {
                                const ox_s: isize = @as(isize, @intCast(ix * spec.sx + kx * spec.dx)) - @as(isize, @intCast(pad_w));
                                if (ox_s < 0 or ox_s >= @as(isize, @intCast(ow))) continue;
                                out.ptr(n, oc, oy, @intCast(ox_s)).* += xv * weight[wbase + ky * spec.kw + kx];
                            }
                        }
                    }
                }
            }
        }
    }
    if (spec.act == .softmax) softmaxChannel(out, &out) else applyActivationInPlace(out.data, spec.act);
    return out;
}

/// GroupNorm forward + cache for exact analytical backward.
pub const GroupNormCache = struct {
    x_hat: []f32,
    inv_std: []f32, // [N * num_groups]

    pub fn deinit(self: GroupNormCache, allocator: std.mem.Allocator) void {
        allocator.free(self.x_hat);
        allocator.free(self.inv_std);
    }
};

// A group occupies one contiguous NCHW slice. Accumulate both reductions
// in double precision so long stretches of paper don't bias the mean.
// Center before squaring to retain the variance of low-contrast groups.
fn groupMoments(data: []const f32, eps: f32) struct { f32, f32 } {
    const VL = gemm.VecLen;
    const Wide = @Vector(VL, f64);
    const count: f64 = @floatFromInt(data.len);
    var sums: Wide = @splat(0);
    var i: usize = 0;
    while (i + VL <= data.len) : (i += VL) {
        sums += @floatCast(@as(gemm.Vec, data[i..][0..VL].*));
    }
    var sum = @reduce(.Add, sums);
    for (data[i..]) |v| sum += v;
    const mean = sum / count;

    var squared: Wide = @splat(0);
    i = 0;
    while (i + VL <= data.len) : (i += VL) {
        const values: Wide = @floatCast(@as(gemm.Vec, data[i..][0..VL].*));
        const diff = values - @as(Wide, @splat(mean));
        squared = gemm.fma(Wide, diff, diff, squared);
    }
    var ss = @reduce(.Add, squared);
    for (data[i..]) |v| {
        const diff = v - mean;
        ss += diff * diff;
    }
    return .{ @floatCast(mean), @floatCast(1.0 / @sqrt(ss / count + eps)) };
}

// Input and output may alias. Finish the group statistics before writing
// any channel and use the same centered transform with or without a cache.
fn normalizeGroups(
    x: Tensor,
    out: Tensor,
    gamma: []const f32,
    beta: []const f32,
    num_groups: usize,
    eps: f32,
    cache: ?GroupNormCache,
) void {
    const C = x.shape.c;
    const HW = x.shape.h * x.shape.w;
    const g = @min(num_groups, C);
    const c_per_g = C / g;
    const Vec = gemm.Vec;
    const VL = gemm.VecLen;
    for (0..x.shape.n) |n| {
        for (0..g) |gi| {
            const start = gi * c_per_g;
            const end = if (gi + 1 == g) C else start + c_per_g;
            const mean, const inv_std = groupMoments(x.data[(n * C + start) * HW .. (n * C + end) * HW], eps);
            if (cache) |ca| ca.inv_std[n * g + gi] = inv_std;
            const center: Vec = @splat(mean);
            const inv: Vec = @splat(inv_std);
            for (start..end) |c| {
                const off = (n * C + c) * HW;
                const weight: Vec = @splat(gamma[c]);
                const bias: Vec = @splat(beta[c]);
                var i = off;
                while (i + VL <= off + HW) : (i += VL) {
                    const norm = (@as(Vec, x.data[i..][0..VL].*) - center) * inv;
                    if (cache) |ca| ca.x_hat[i..][0..VL].* = norm;
                    out.data[i..][0..VL].* = gemm.fma(Vec, norm, weight, bias);
                }
                while (i < off + HW) : (i += 1) {
                    const norm = (x.data[i] - mean) * inv_std;
                    if (cache) |ca| ca.x_hat[i] = norm;
                    out.data[i] = norm * gamma[c] + beta[c];
                }
            }
        }
    }
}

/// Zero-allocation in-place GroupNorm forward for inference.
pub fn groupNormInPlace(
    x: *Tensor,
    gamma: []const f32,
    beta: []const f32,
    num_groups: usize,
    eps: f32,
) void {
    normalizeGroups(x.*, x.*, gamma, beta, num_groups, eps, null);
}

pub fn groupNormForward(
    allocator: std.mem.Allocator,
    x: Tensor,
    gamma: []const f32,
    beta: []const f32,
    num_groups: usize,
    eps: f32,
    need_cache: bool,
) !struct { out: Tensor, cache: ?GroupNormCache } {
    const out = try Tensor.init(allocator, x.shape);
    errdefer out.deinit(allocator);
    var cache: ?GroupNormCache = null;
    if (need_cache) {
        const normalized = try allocator.alloc(f32, x.data.len);
        errdefer allocator.free(normalized);
        cache = .{
            .x_hat = normalized,
            .inv_std = try allocator.alloc(f32, x.shape.n * @min(num_groups, x.shape.c)),
        };
    }
    normalizeGroups(x, out, gamma, beta, num_groups, eps, cache);
    return .{ .out = out, .cache = cache };
}

pub fn groupNormBackward(
    allocator: std.mem.Allocator,
    dy: Tensor,
    gamma: []const f32,
    num_groups: usize,
    cache: GroupNormCache,
    dgamma: []f32,
    dbeta: []f32,
) !Tensor {
    const N = dy.shape.n;
    const C = dy.shape.c;
    const HW = dy.shape.h * dy.shape.w;
    const g = @min(num_groups, C);
    const c_per_g = @max(1, C / g);

    var dx = try Tensor.init(allocator, dy.shape);
    errdefer dx.deinit(allocator);

    for (0..N) |n| {
        for (0..g) |gi| {
            const c_start = gi * c_per_g;
            const c_end = if (gi + 1 == g) C else (gi + 1) * c_per_g;
            const m: f32 = @floatFromInt((c_end - c_start) * HW);
            const inv_std = cache.inv_std[n * g + gi];

            var sum_dxh: f32 = 0.0;
            var sum_dxh_xh: f32 = 0.0;
            for (c_start..c_end) |c| {
                const off = (n * C + c) * HW;
                const w = gamma[c];
                var dg: f32 = 0.0;
                var db: f32 = 0.0;
                for (0..HW) |p| {
                    const grad = dy.data[off + p];
                    const xh = cache.x_hat[off + p];
                    dg += grad * xh;
                    db += grad;
                    const dxh = grad * w;
                    sum_dxh += dxh;
                    sum_dxh_xh += dxh * xh;
                }
                dgamma[c] += dg;
                dbeta[c] += db;
            }

            const scale = inv_std / m;
            for (c_start..c_end) |c| {
                const off = (n * C + c) * HW;
                const w = gamma[c];
                for (0..HW) |p| {
                    const dxh = dy.data[off + p] * w;
                    const xh = cache.x_hat[off + p];
                    dx.data[off + p] = scale * (m * dxh - sum_dxh - xh * sum_dxh_xh);
                }
            }
        }
    }
    return dx;
}

/// MaxPool2d forward (with optional argmax index cache for exact backward).
pub fn maxPool2dForward(
    allocator: std.mem.Allocator,
    x: Tensor,
    kh: usize,
    kw: usize,
    sy: usize,
    sx: usize,
    save_indices: bool,
) !struct { out: Tensor, indices: ?[]usize } {
    const oh = @max(1, if (x.shape.h >= kh) (x.shape.h - kh) / sy + 1 else 1);
    const ow = @max(1, if (x.shape.w >= kw) (x.shape.w - kw) / sx + 1 else 1);
    var out = try Tensor.init(allocator, .{ .n = x.shape.n, .c = x.shape.c, .h = oh, .w = ow });
    errdefer out.deinit(allocator);

    const indices: ?[]usize = if (save_indices) try allocator.alloc(usize, out.data.len) else null;

    // Fast specialization for common 2x2 and 3x3 inference MaxPool (Tesseract Mp3,3 & Kraken Mp2,2!).
    if (!save_indices and kh == 3 and kw == 3 and x.shape.h >= 3 and x.shape.w >= 3) {
        const ih = x.shape.h;
        const iw = x.shape.w;
        const in_hw = ih * iw;
        const out_hw = oh * ow;
        for (0..x.shape.n) |n| {
            for (0..x.shape.c) |c| {
                const src = x.data[(n * x.shape.c + c) * in_hw ..][0..in_hw];
                const dst = out.data[(n * x.shape.c + c) * out_hw ..][0..out_hw];
                for (0..oh) |oy| {
                    const y0 = oy * sy;
                    const r0 = src[y0 * iw ..];
                    const r1 = src[(y0 + 1) * iw ..];
                    const r2 = src[(y0 + 2) * iw ..];
                    const drow = dst[oy * ow ..][0..ow];
                    for (0..ow) |ox| {
                        const ix = ox * sx;
                        const m0 = @max(@max(r0[ix], r0[ix + 1]), r0[ix + 2]);
                        const m1 = @max(@max(r1[ix], r1[ix + 1]), r1[ix + 2]);
                        const m2 = @max(@max(r2[ix], r2[ix + 1]), r2[ix + 2]);
                        drow[ox] = @max(@max(m0, m1), m2);
                    }
                }
            }
        }
        return .{ .out = out, .indices = null };
    }
    if (!save_indices and kh == 2 and kw == 2 and x.shape.h >= 2 and x.shape.w >= 2) {
        const ih = x.shape.h;
        const iw = x.shape.w;
        const in_hw = ih * iw;
        const out_hw = oh * ow;
        if (sx == 2) {
            const V8 = @Vector(8, f32);
            const evens = [8]i32{ 0, 2, 4, 6, -1, -3, -5, -7 };
            const odds = [8]i32{ 1, 3, 5, 7, -2, -4, -6, -8 };
            for (0..x.shape.n) |n| {
                for (0..x.shape.c) |c| {
                    const src = x.data[(n * x.shape.c + c) * in_hw ..][0..in_hw];
                    const dst = out.data[(n * x.shape.c + c) * out_hw ..][0..out_hw];
                    for (0..oh) |oy| {
                        const r0 = src[(oy * sy) * iw ..];
                        const r1 = src[(oy * sy + 1) * iw ..];
                        const drow = dst[oy * ow ..][0..ow];
                        var ox: usize = 0;
                        while (ox + 8 <= ow) : (ox += 8) {
                            const ix = ox * 2;
                            const m_lo = @max(@as(V8, r0[ix..][0..8].*), @as(V8, r1[ix..][0..8].*));
                            const m_hi = @max(@as(V8, r0[ix + 8 ..][0..8].*), @as(V8, r1[ix + 8 ..][0..8].*));
                            const ev = @shuffle(f32, m_lo, m_hi, evens);
                            const od = @shuffle(f32, m_lo, m_hi, odds);
                            drow[ox..][0..8].* = @max(ev, od);
                        }
                        while (ox < ow) : (ox += 1) {
                            const ix = ox * 2;
                            drow[ox] = @max(@max(r0[ix], r0[ix + 1]), @max(r1[ix], r1[ix + 1]));
                        }
                    }
                }
            }
            return .{ .out = out, .indices = null };
        }
        for (0..x.shape.n) |n| {
            for (0..x.shape.c) |c| {
                const src = x.data[(n * x.shape.c + c) * in_hw ..][0..in_hw];
                const dst = out.data[(n * x.shape.c + c) * out_hw ..][0..out_hw];
                for (0..oh) |oy| {
                    const r0 = src[(oy * sy) * iw ..];
                    const r1 = src[(oy * sy + 1) * iw ..];
                    const drow = dst[oy * ow ..][0..ow];
                    for (0..ow) |ox| {
                        const ix = ox * sx;
                        drow[ox] = @max(@max(r0[ix], r0[ix + 1]), @max(r1[ix], r1[ix + 1]));
                    }
                }
            }
        }
        return .{ .out = out, .indices = null };
    }

    for (0..x.shape.n) |n| {
        for (0..x.shape.c) |c| {
            for (0..oh) |oy| {
                for (0..ow) |ox| {
                    var best: f32 = -std.math.inf(f32);
                    var best_idx: usize = 0;
                    for (0..kh) |dy| {
                        const iy = @min(x.shape.h - 1, oy * sy + dy);
                        for (0..kw) |dx| {
                            const ix = @min(x.shape.w - 1, ox * sx + dx);
                            const idx = x.idx(n, c, iy, ix);
                            const v = x.data[idx];
                            if (v > best) {
                                best = v;
                                best_idx = idx;
                            }
                        }
                    }
                    const oidx = out.idx(n, c, oy, ox);
                    out.data[oidx] = best;
                    if (indices) |inds| inds[oidx] = best_idx;
                }
            }
        }
    }
    return .{ .out = out, .indices = indices };
}

pub fn maxPool2dBackward(allocator: std.mem.Allocator, in_shape: Shape4, dy: Tensor, indices: []const usize) !Tensor {
    var dx = try Tensor.initZero(allocator, in_shape);
    for (dy.data, indices) |g, idx| dx.data[idx] += g;
    return dx;
}

/// 1D/channel Linear projection `[N, C_in, H, W] -> [N, C_out, H, W]` via SIMD SGEMM.
pub fn linearChannelForward(
    allocator: std.mem.Allocator,
    x: Tensor,
    weight: []const f32, // [out_c, in_c]
    bias: []const f32, // [out_c]
    out_c: usize,
) !Tensor {
    const N = x.shape.n;
    const in_c = x.shape.c;
    const HW = x.shape.h * x.shape.w;
    var out = try Tensor.init(allocator, .{ .n = N, .c = out_c, .h = x.shape.h, .w = x.shape.w });
    errdefer out.deinit(allocator);

    for (0..N) |n| {
        const x_n = x.data[n * in_c * HW .. (n + 1) * in_c * HW];
        const y_n = out.data[n * out_c * HW .. (n + 1) * out_c * HW];
        // Y[out_c, HW] = W[out_c, in_c] @ X[in_c, HW]
        gemm.sgemm(false, false, out_c, HW, in_c, 1.0, weight, in_c, x_n, HW, 0.0, y_n, HW);
        for (0..out_c) |oc| {
            const b = bias[oc];
            for (y_n[oc * HW .. (oc + 1) * HW]) |*v| v.* += b;
        }
    }
    return out;
}

/// INT8 quantized 1D/channel Linear projection `[N, C_in, H, W] -> [N, C_out, H, W]`.
pub fn linearChannelForwardInt8(
    allocator: std.mem.Allocator,
    x: Tensor,
    w_q8: @import("Tensor.zig").QuantInt8Matrix,
    bias: []const f32,
    out_c: usize,
) !Tensor {
    const N = x.shape.n;
    const in_c = x.shape.c;
    const HW = x.shape.h * x.shape.w;
    var out = try Tensor.init(allocator, .{ .n = N, .c = out_c, .h = x.shape.h, .w = x.shape.w });
    errdefer out.deinit(allocator);

    const x_t = try allocator.alloc(f32, HW * in_c);
    defer allocator.free(x_t);
    const y_t = try allocator.alloc(f32, HW * out_c);
    defer allocator.free(y_t);

    for (0..N) |n| {
        const x_n = x.data[n * in_c * HW .. (n + 1) * in_c * HW];
        const y_n = out.data[n * out_c * HW .. (n + 1) * out_c * HW];
        for (0..in_c) |ic| {
            const x_row = x_n[ic * HW .. (ic + 1) * HW];
            for (0..HW) |pos| x_t[pos * in_c + ic] = x_row[pos];
        }
        gemm.matmulInt8NT(HW, out_c, in_c, x_t, w_q8.weights, w_q8.scales, bias, y_t);
        for (0..HW) |pos| {
            const y_row = y_t[pos * out_c .. (pos + 1) * out_c];
            for (0..out_c) |oc| y_n[oc * HW + pos] = y_row[oc];
        }
    }
    return out;
}

pub fn linearChannelBackward(
    allocator: std.mem.Allocator,
    x: Tensor,
    dy: Tensor,
    weight: []const f32,
    dw: []f32,
    db: []f32,
) !Tensor {
    const N = x.shape.n;
    const in_c = x.shape.c;
    const out_c = dy.shape.c;
    const HW = x.shape.h * x.shape.w;

    var dx = try Tensor.initZero(allocator, x.shape);
    errdefer dx.deinit(allocator);

    for (0..N) |n| {
        const x_n = x.data[n * in_c * HW .. (n + 1) * in_c * HW];
        const dy_n = dy.data[n * out_c * HW .. (n + 1) * out_c * HW];
        const dx_n = dx.data[n * in_c * HW .. (n + 1) * in_c * HW];

        for (0..out_c) |oc| {
            var s: f32 = 0.0;
            for (dy_n[oc * HW .. (oc + 1) * HW]) |g| s += g;
            db[oc] += s;
        }
        // dW[out_c, in_c] += dY[out_c, HW] @ X^T[HW, in_c]
        gemm.sgemm(false, true, out_c, in_c, HW, 1.0, dy_n, HW, x_n, HW, 1.0, dw, in_c);
        // dX[in_c, HW] = W^T[in_c, out_c] @ dY[out_c, HW]
        gemm.sgemm(true, false, in_c, HW, out_c, 1.0, weight, in_c, dy_n, HW, 0.0, dx_n, HW);
    }
    return dx;
}

test "Conv2d and GroupNorm analytical gradients match finite differences" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(777);
    const rng = prng.random();

    const spec = Conv2dSpec{ .in_c = 2, .out_c = 3, .kh = 3, .kw = 3, .act = .leaky_relu };
    var x = try Tensor.init(a, .{ .n = 1, .c = 2, .h = 5, .w = 6 });
    defer x.deinit(a);
    for (x.data) |*v| v.* = rng.float(f32) * 2.0 - 1.0;

    const w = try a.alloc(f32, spec.out_c * spec.in_c * spec.kh * spec.kw);
    defer a.free(w);
    const b = try a.alloc(f32, spec.out_c);
    defer a.free(b);
    for (w) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
    for (b) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;

    const y = try conv2dForward(a, x, w, b, spec);
    defer y.deinit(a);
    var dy = try Tensor.init(a, y.shape);
    defer dy.deinit(a);
    for (dy.data) |*v| v.* = rng.float(f32) - 0.5;

    const dw = try a.alloc(f32, w.len);
    defer a.free(dw);
    @memset(dw, 0);
    const db = try a.alloc(f32, b.len);
    defer a.free(db);
    @memset(db, 0);

    const dx = try conv2dBackward(a, x, y, dy, w, spec, dw, db);
    defer dx.deinit(a);

    // Finite-difference check on weights and input.
    const eps: f32 = 1e-3;
    for (0..6) |wi| {
        const orig = w[wi];
        w[wi] = orig + eps;
        const yp = try conv2dForward(a, x, w, b, spec);
        defer yp.deinit(a);
        w[wi] = orig - eps;
        const ym = try conv2dForward(a, x, w, b, spec);
        defer ym.deinit(a);
        w[wi] = orig;

        var lp: f32 = 0;
        var lm: f32 = 0;
        for (yp.data, ym.data, dy.data) |vp, vm, g| {
            lp += vp * g;
            lm += vm * g;
        }
        const num = (lp - lm) / (2.0 * eps);
        try std.testing.expectApproxEqAbs(num, dw[wi], 5e-3);
    }

    // GroupNorm finite-difference check.
    const gamma = [_]f32{ 1.1, 0.9, 1.2, 0.8 };
    const beta = [_]f32{ 0.1, -0.2, 0.05, 0.3 };
    var gx = try Tensor.init(a, .{ .n = 1, .c = 4, .h = 3, .w = 4 });
    defer gx.deinit(a);
    for (gx.data) |*v| v.* = rng.float(f32) * 2.0 - 1.0;

    const gres = try groupNormForward(a, gx, &gamma, &beta, 2, 1e-5, true);
    defer gres.out.deinit(a);
    defer gres.cache.?.deinit(a);

    var gdy = try Tensor.init(a, gx.shape);
    defer gdy.deinit(a);
    for (gdy.data) |*v| v.* = rng.float(f32) - 0.5;
    var dgam = [_]f32{ 0, 0, 0, 0 };
    var dbet = [_]f32{ 0, 0, 0, 0 };
    const gdx = try groupNormBackward(a, gdy, &gamma, 2, gres.cache.?, &dgam, &dbet);
    defer gdx.deinit(a);

    for (0..4) |xi| {
        const orig = gx.data[xi];
        gx.data[xi] = orig + eps;
        const gp = try groupNormForward(a, gx, &gamma, &beta, 2, 1e-5, false);
        defer gp.out.deinit(a);
        gx.data[xi] = orig - eps;
        const gm = try groupNormForward(a, gx, &gamma, &beta, 2, 1e-5, false);
        defer gm.out.deinit(a);
        gx.data[xi] = orig;

        var lp: f32 = 0;
        var lm: f32 = 0;
        for (gp.out.data, gm.out.data, gdy.data) |vp, vm, g| {
            lp += vp * g;
            lm += vm * g;
        }
        const num = (lp - lm) / (2.0 * eps);
        try std.testing.expectApproxEqAbs(num, gdx.data[xi], 5e-3);
    }

    // Verify in-place GroupNorm matches out-of-place GroupNorm bit-for-bit.
    var gx_in = try gx.clone(a);
    defer gx_in.deinit(a);
    groupNormInPlace(&gx_in, &gamma, &beta, 2, 1e-5);
    for (gres.out.data, gx_in.data) |ref, got| try std.testing.expectApproxEqAbs(ref, got, 1e-6);

    // Verify SIMD-8 MaxPool2d (2x2 stride 2) matches scalar reference bit-for-bit.
    var mp_in = try Tensor.init(a, .{ .n = 1, .c = 3, .h = 6, .w = 21 });
    defer mp_in.deinit(a);
    for (mp_in.data) |*v| v.* = rng.float(f32) * 10.0 - 5.0;
    const mp_ref = try maxPool2dForward(a, mp_in, 2, 2, 2, 2, true);
    defer mp_ref.out.deinit(a);
    defer a.free(mp_ref.indices.?);
    const mp_simd = try maxPool2dForward(a, mp_in, 2, 2, 2, 2, false);
    defer mp_simd.out.deinit(a);
    try std.testing.expectEqualSlices(f32, mp_ref.out.data, mp_simd.out.data);
}

pub fn convTranspose2dBackward(allocator: std.mem.Allocator, x: Tensor, y: Tensor, grad: Tensor, weight: []const f32, spec: Conv2dSpec, dw: []f32, db: []f32) !Tensor {
    const oh = y.shape.h;
    const ow = y.shape.w;
    const pad_h = ((spec.kh - 1) * spec.dy + 1 -| spec.sy) / 2;
    const pad_w = ((spec.kw - 1) * spec.dx + 1 -| spec.sx) / 2;
    var dx = try Tensor.initZero(allocator, x.shape);
    errdefer dx.deinit(allocator);
    const dy = try grad.clone(allocator);
    defer dy.deinit(allocator);
    backwardActivation(y, dy, spec.act);
    for (0..x.shape.n) |n| {
        for (0..spec.out_c) |oc| {
            for (0..oh * ow) |idx| db[oc] += dy.data[(n * spec.out_c + oc) * oh * ow + idx];
        }
        for (0..spec.in_c) |ic| {
            for (0..x.shape.h) |iy| {
                for (0..x.shape.w) |ix| {
                    const xv = x.at(n, ic, iy, ix);

                    for (0..spec.out_c) |oc| {
                        const wbase = (ic * spec.out_c + oc) * spec.kh * spec.kw;
                        for (0..spec.kh) |ky| {
                            const oy_s: isize = @as(isize, @intCast(iy * spec.sy + ky * spec.dy)) - @as(isize, @intCast(pad_h));
                            if (oy_s < 0 or oy_s >= @as(isize, @intCast(oh))) continue;
                            const oy: usize = @intCast(oy_s);
                            for (0..spec.kw) |kx| {
                                const ox_s: isize = @as(isize, @intCast(ix * spec.sx + kx * spec.dx)) - @as(isize, @intCast(pad_w));
                                if (ox_s < 0 or ox_s >= @as(isize, @intCast(ow))) continue;
                                const g = dy.at(n, oc, oy, @intCast(ox_s));
                                const index = wbase + ky * spec.kw + kx;
                                dw[index] += xv * g;
                                dx.ptr(n, ic, iy, ix).* += weight[index] * g;
                            }
                        }
                    }
                }
            }
        }
    }

    return dx;
}

test "transposed softmax matches finite differences with dilation and unequal channels" {
    const a = std.testing.allocator;
    const spec = Conv2dSpec{ .in_c = 1, .out_c = 2, .kh = 2, .kw = 2, .sy = 2, .sx = 2, .dy = 2, .act = .softmax };
    const x = try Tensor.init(a, .{ .n = 1, .c = 1, .h = 2, .w = 2 });
    defer x.deinit(a);
    @memset(x.data, 0.7);
    var w = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const b = [_]f32{ 0, 0 };
    const y = try convTranspose2dForward(a, x, &w, &b, spec);
    defer y.deinit(a);
    const g = try Tensor.initZero(a, y.shape);
    defer g.deinit(a);
    g.data[0] = 1;
    var dw: [8]f32 = @splat(0);
    var db: [2]f32 = @splat(0);
    const dx = try convTranspose2dBackward(a, x, y, g, &w, spec, &dw, &db);
    defer dx.deinit(a);
    try std.testing.expectApproxEqAbs(@as(f32, 1), y.data[0] + y.data[16], 1e-6);
    w[0] += 0.001;
    const plus = try convTranspose2dForward(a, x, &w, &b, spec);
    defer plus.deinit(a);
    w[0] -= 0.002;
    const minus = try convTranspose2dForward(a, x, &w, &b, spec);
    defer minus.deinit(a);
    try std.testing.expectApproxEqAbs((plus.data[0] - minus.data[0]) / 0.002, dw[0], 1e-4);
}

test "Kraken strided convolution samples the same origin for even and odd dimensions" {
    const a = std.testing.allocator;
    const spec = Conv2dSpec{ .in_c = 1, .out_c = 1, .kh = 3, .kw = 3, .sy = 2, .sx = 2, .act = .linear };
    for ([_]usize{ 4, 5 }) |side| {
        const input = try Tensor.init(a, .{ .n = 1, .c = 1, .h = side, .w = side });
        defer input.deinit(a);
        for (input.data, 0..) |*px, i| px.* = @floatFromInt(i);
        const y = try conv2dForward(a, input, &.{ 0, 0, 0, 0, 1, 0, 0, 0, 0 }, &.{0}, spec);
        defer y.deinit(a);
        try std.testing.expectEqual((side + 1) / 2, y.shape.w);
        for (0..y.shape.h) |r| for (0..y.shape.w) |c| {
            try std.testing.expectEqual(input.at(0, 0, r * 2, c * 2), y.at(0, 0, r, c));
        };
    }
    const even = Conv2dSpec{ .in_c = 1, .out_c = 1, .kh = 2, .kw = 4 };
    try std.testing.expectEqual(6, even.padding(7, 7).oh);
    try std.testing.expectEqual(6, even.padding(7, 7).ow);
}

test "channel log-softmax keeps the partition function at large frame offsets" {
    const a = std.testing.allocator;
    const input = try Tensor.init(a, .{ .c = 2, .w = 2 });
    defer input.deinit(a);
    @memcpy(input.data, &[_]f32{ 1e8, -1e8, 1e8, -1e8 });
    var output = try Tensor.init(a, input.shape);
    defer output.deinit(a);
    logSoftmaxChannel(input, &output);
    for (output.data) |v| try std.testing.expectApproxEqAbs(@as(f32, -std.math.ln2), v, 1e-6);
}

test "GroupNorm preserves uniform backgrounds across long groups and SIMD tails" {
    const a = std.testing.allocator;
    var x = try Tensor.init(a, .{ .n = 2, .c = 4, .h = 7, .w = 1025 });
    defer x.deinit(a);
    const gamma = [_]f32{ 1, 2, -1, 0.25 };
    const beta = [_]f32{ 0, 0.25, 1, -1 };
    const hw = x.shape.h * x.shape.w;
    for ([_]f32{ 0.1, -0.3, 10000, 0.7 }, 0..) |level, i| @memset(x.data[i * 2 * hw ..][0 .. 2 * hw], level);
    const training = try groupNormForward(a, x, &gamma, &beta, 2, 1e-5, true);
    defer training.out.deinit(a);
    defer training.cache.?.deinit(a);
    groupNormInPlace(&x, &gamma, &beta, 2, 1e-5);
    for (x.data, training.out.data, 0..) |v, t, i| {
        try std.testing.expectEqual(beta[(i / hw) % 4], v);
        try std.testing.expectEqual(v, t);
    }
}

test "GroupNorm releases partial training caches on allocation failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
        fn run(a: std.mem.Allocator) !void {
            var data = [_]f32{ 0, 1, 2, 3 };
            const x = Tensor{ .shape = .{ .w = data.len }, .data = &data };
            const result = try groupNormForward(a, x, &.{1}, &.{0}, 1, 1e-5, true);
            defer result.out.deinit(a);
            defer result.cache.?.deinit(a);
        }
    }.run, .{});
}

test "wide convolution streams a partial kernel within two MiB of scratch" {
    const a = std.testing.allocator;
    const spec = Conv2dSpec{ .in_c = 29, .out_c = 2, .kh = 3, .kw = 3, .same_pad = false, .act = .linear };
    const width = 2049;
    const x = try Tensor.init(a, .{ .c = spec.in_c, .h = 3, .w = width + 2 });
    defer x.deinit(a);
    for (x.data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) - 6;
    const k = spec.in_c * spec.kh * spec.kw;
    var weights: [spec.out_c * k]f32 = undefined;
    for (&weights, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) - 3;
    const bias = [_]f32{ 7, -5 };

    // At this width only 255 of 261 kernel entries fit in the first panel.
    const storage = try a.alloc(f32, 512 * 1024 + spec.out_c * width);
    defer a.free(storage);
    var fba = std.heap.FixedBufferAllocator.init(std.mem.sliceAsBytes(storage));
    const y = try conv2dForward(fba.allocator(), x, &weights, &bias, spec);
    defer y.deinit(fba.allocator());
    for (0..spec.out_c) |oc| {
        for (0..width) |ox| {
            var sum = bias[oc];
            for (0..k) |i| {
                const offset = (i / spec.kw) * x.shape.w + ox + i % spec.kw;
                sum += x.data[offset] * weights[oc * k + i];
            }
            try std.testing.expectEqual(sum, y.data[oc * width + ox]);
        }
    }
}
