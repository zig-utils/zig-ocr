//! Core image buffers, bounds enforcement, cropping, padding, and high-quality
//! separable Lanczos-3 / bilinear resampling for OCR & HTR pipelines.
const std = @import("std");
const luma = @import("luma.zig");

pub const max_image_dim: u32 = 32_768;
pub const max_image_pixels: u64 = 64_000_000;

pub const Error = error{
    InvalidDimensions,
    ImageTooLarge,
    InvalidImage,
    UnsupportedFormat,
    OutOfMemory,
};

pub fn validateDimensions(w: u32, h: u32) Error!usize {
    if (w == 0 or h == 0 or w > max_image_dim or h > max_image_dim) return error.InvalidDimensions;
    const pixels = @as(u64, w) * @as(u64, h);
    if (pixels > max_image_pixels) return error.ImageTooLarge;
    return @intCast(pixels);
}

pub const GrayImage = struct {
    width: u32,
    height: u32,
    pixels: []u8,

    pub fn init(allocator: std.mem.Allocator, width: u32, height: u32) !GrayImage {
        const n = try validateDimensions(width, height);
        const pixels = try allocator.alloc(u8, n);
        return .{ .width = width, .height = height, .pixels = pixels };
    }

    pub fn initFill(allocator: std.mem.Allocator, width: u32, height: u32, fill: u8) !GrayImage {
        const img = try init(allocator, width, height);
        @memset(img.pixels, fill);
        return img;
    }

    pub fn deinit(self: GrayImage, allocator: std.mem.Allocator) void {
        allocator.free(self.pixels);
    }

    pub fn clone(self: GrayImage, allocator: std.mem.Allocator) !GrayImage {
        return .{
            .width = self.width,
            .height = self.height,
            .pixels = try allocator.dupe(u8, self.pixels),
        };
    }

    pub inline fn at(self: GrayImage, x: u32, y: u32) u8 {
        return self.pixels[@as(usize, y) * @as(usize, self.width) + @as(usize, x)];
    }

    pub inline fn set(self: *GrayImage, x: u32, y: u32, val: u8) void {
        self.pixels[@as(usize, y) * @as(usize, self.width) + @as(usize, x)] = val;
    }

    pub inline fn row(self: GrayImage, y: u32) []const u8 {
        const start = @as(usize, y) * @as(usize, self.width);
        return self.pixels[start .. start + self.width];
    }

    pub inline fn rowMut(self: *GrayImage, y: u32) []u8 {
        const start = @as(usize, y) * @as(usize, self.width);
        return self.pixels[start .. start + self.width];
    }

    /// Sum the darkness below a white level in each column of a rectangle.
    /// The destination length sets the width. At the image dimension limit
    /// even a full column of black pixels fits in a u32.
    pub fn projectInk(self: GrayImage, x: u32, y: u32, h: u32, white: u8, columns: []u32) !void {
        if (x >= self.width or y >= self.height or h == 0 or h > self.height - y or
            columns.len == 0 or columns.len > self.width - x) return error.InvalidArgument;
        @memset(columns, 0);
        for (y..y + h) |line| {
            for (columns, self.row(@intCast(line))[x..][0..columns.len]) |*sum, value| sum.* += white -| value;
        }
    }

    /// Measure row ink in adjacent vertical bands, in row-major order.
    /// Band i starts at floor(i * width / bands). A single band sums
    /// each full row. Validate the entire rectangle before writing.
    pub fn projectInkRows(self: GrayImage, x: u32, y: u32, w: u32, white: u8, bands: u32, sums: []u32) !void {
        if (x >= self.width or y >= self.height or w == 0 or w > self.width - x or
            bands == 0 or bands > w or sums.len == 0 or sums.len % bands != 0 or
            sums.len / bands > self.height - y) return error.InvalidArgument;
        for (0..sums.len / bands) |dy| {
            const pixels = self.row(y + @as(u32, @intCast(dy)))[x..][0..w];
            var left: usize = 0;
            for (0..bands) |i| {
                const right = (i + 1) * w / bands;
                var sum: u32 = 0;
                for (pixels[left..right]) |value| sum += white -| value;
                sums[dy * bands + i] = sum;
                left = right;
            }
        }
    }

    pub fn crop(self: GrayImage, allocator: std.mem.Allocator, x0: u32, y0: u32, w: u32, h: u32) !GrayImage {
        if (x0 >= self.width or y0 >= self.height or w == 0 or h == 0) return error.InvalidDimensions;
        const cw = @min(w, self.width - x0);
        const ch = @min(h, self.height - y0);
        var out = try GrayImage.init(allocator, cw, ch);
        for (0..ch) |dy| {
            const src_start = (@as(usize, y0) + dy) * @as(usize, self.width) + x0;
            const dst_start = dy * @as(usize, cw);
            @memcpy(out.pixels[dst_start .. dst_start + cw], self.pixels[src_start .. src_start + cw]);
        }
        return out;
    }

    pub fn pad(self: GrayImage, allocator: std.mem.Allocator, left: u32, top: u32, right: u32, bottom: u32, fill: u8) !GrayImage {
        const nw = self.width + left + right;
        const nh = self.height + top + bottom;
        var out = try GrayImage.initFill(allocator, nw, nh, fill);
        for (0..self.height) |y| {
            const dst_start = (@as(usize, top) + y) * @as(usize, nw) + left;
            const src_start = y * @as(usize, self.width);
            @memcpy(out.pixels[dst_start .. dst_start + self.width], self.pixels[src_start .. src_start + self.width]);
        }
        return out;
    }

    /// Exact percentile (0..100) computed in O(N + 256) via 4-way unrolled histogram
    /// (avoids store-to-load stalls on uniform white paper runs — ~3x faster, bit-exact).
    pub fn percentile(self: GrayImage, p: f64) f64 {
        return self.percentiles(1, .{p})[0];
    }

    /// Query several ranks in caller order with a single pass over pixels.
    pub fn percentiles(self: GrayImage, comptime count: usize, ranks: [count]f64) [count]f64 {
        var h0: [256]u64 = @splat(0);
        var h1: [256]u64 = @splat(0);
        var h2: [256]u64 = @splat(0);
        var h3: [256]u64 = @splat(0);
        const px = self.pixels;
        var i: usize = 0;
        while (i + 4 <= px.len) : (i += 4) {
            h0[px[i]] += 1;
            h1[px[i + 1]] += 1;
            h2[px[i + 2]] += 1;
            h3[px[i + 3]] += 1;
        }
        while (i < px.len) : (i += 1) h0[px[i]] += 1;
        var hist: [256]u64 = undefined;
        for (0..256) |v| hist[v] = h0[v] + h1[v] + h2[v] + h3[v];
        var result: [count]f64 = undefined;
        for (ranks, &result) |p, *value| value.* = histogramPercentile(&hist, self.pixels.len, p);
        return result;
    }

    fn histogramPercentile(hist: *const [256]u64, n: usize, p: f64) f64 {
        if (n == 0) return 0.0;
        const clamped = std.math.clamp(p, 0.0, 100.0);
        const rank = (clamped / 100.0) * @as(f64, @floatFromInt(n - 1));
        const lo_idx: u64 = @intFromFloat(@floor(rank));
        const hi_idx: u64 = @intFromFloat(@ceil(rank));
        const frac = rank - @as(f64, @floatFromInt(lo_idx));

        var acc: u64 = 0;
        var lo_val: f64 = 0;
        var hi_val: f64 = 255;
        var found_lo = false;
        for (0..256) |v| {
            acc += hist[v];
            if (!found_lo and acc > lo_idx) {
                lo_val = @floatFromInt(v);
                found_lo = true;
            }
            if (acc > hi_idx) {
                hi_val = @floatFromInt(v);
                break;
            }
        }
        return lo_val + frac * (hi_val - lo_val);
    }

    /// Separable Lanczos-3 resampling (matches Pillow Resampling.LANCZOS closely).
    pub fn resizeLanczos3(self: GrayImage, allocator: std.mem.Allocator, dst_w: u32, dst_h: u32) !GrayImage {
        _ = try validateDimensions(dst_w, dst_h);
        if (dst_w == self.width and dst_h == self.height) return self.clone(allocator);

        var out = try GrayImage.init(allocator, dst_w, dst_h);
        errdefer out.deinit(allocator);
        const horizontal = if (self.width != dst_w) try TapTable.build(allocator, self.width, dst_w) else null;
        defer if (horizontal) |table| table.deinit(allocator);
        const frow = try allocator.alloc(f32, if (horizontal != null) self.width else 0);
        defer allocator.free(frow);
        if (self.height == dst_h) {
            const filtered = try allocator.alloc(f32, dst_w);
            defer allocator.free(filtered);
            for (0..dst_h) |y| {
                resampleRow(horizontal.?, self.row(@intCast(y)), frow, 0, filtered);
                storeRow(out.rowMut(@intCast(y)), filtered);
            }
            return out;
        }
        const vertical = try TapTable.build(allocator, self.height, dst_h);
        defer vertical.deinit(allocator);

        // Successive vertical filters move monotonically down the source.
        // Retain only their live rows and split wide reductions into strips
        // so even a tall-to-wide resize uses at most 2 MiB for these rows.
        const rows = @min(self.height, vertical.stride);
        const strip = @min(dst_w, (2 * 1024 * 1024 / @sizeOf(f32)) / rows);
        const ring = try allocator.alloc(f32, rows * strip);
        defer allocator.free(ring);
        const sums = try allocator.alloc(f32, strip);
        defer allocator.free(sums);

        var left: usize = 0;
        while (left < dst_w) : (left += strip) {
            const width = @min(strip, dst_w - left);
            var next: usize = 0;
            for (0..dst_h) |y| {
                const start = vertical.starts[y];
                const count = vertical.counts[y];
                @memset(sums[0..width], 0);
                for (0..count) |t| {
                    const sy = start + t;
                    const filtered = ring[(sy % rows) * strip ..][0..width];
                    if (sy >= next) {
                        const input = self.row(@intCast(sy));
                        if (horizontal) |table| {
                            resampleRow(table, input, frow, left, filtered);
                        } else {
                            for (input[left..][0..width], filtered) |pixel, *v| v.* = @floatFromInt(pixel);
                        }
                        next = sy + 1;
                    }
                    accumulateRow(sums[0..width], filtered, vertical.weights[y * vertical.stride + t]);
                }
                const dest = out.rowMut(@intCast(y))[left..][0..width];
                storeRow(dest, sums[0..width]);
            }
        }
        return out;
    }

    /// Average the source area covered by each output pixel. Use integer
    /// overlap lengths in units of 1/dst_w and 1/dst_h of a source pixel.
    /// The total weight per output is exactly width * height.
    pub fn reduceArea(self: GrayImage, allocator: std.mem.Allocator, dst_w: u32, dst_h: u32) !GrayImage {
        return reduceAreaFrom(self, allocator, dst_w, dst_h);
    }

    /// Reduce a grayscale source with width, height and at(x, y). A warped
    /// source can expose its pixels without allocating a rectified image.
    pub fn reduceAreaFrom(source: anytype, allocator: std.mem.Allocator, dst_w: u32, dst_h: u32) !GrayImage {
        if (dst_w > source.width or dst_h > source.height) return error.InvalidDimensions;
        var out = try GrayImage.init(allocator, dst_w, dst_h);
        errdefer out.deinit(allocator);
        const area: u64 = @as(u64, source.width) * source.height;
        // A source pixel can straddle at most two output bins on each axis.
        // Carry its unused coverage forward, so even a warped source is
        // sampled once per pixel. Round only after both axes are integrated.
        const vertical = try allocator.alloc(u64, dst_w);
        defer allocator.free(vertical);
        @memset(vertical, 0);
        var dy: u32 = 0;
        var remaining_y: usize = source.height;
        for (0..source.height) |sy| {
            const overlap_y = @min(remaining_y, dst_h);
            const carry_y = dst_h - overlap_y;
            const dest = out.rowMut(dy);
            var remaining_x: usize = source.width;
            var dx: usize = 0;
            var horizontal: u64 = 0;
            for (0..source.width) |sx| {
                const pixel: u64 = source.at(@intCast(sx), @intCast(sy));
                if (remaining_x > dst_w) {
                    horizontal += pixel * dst_w;
                    remaining_x -= dst_w;
                    continue;
                }
                horizontal += pixel * remaining_x;
                vertical[dx] += horizontal * overlap_y;
                if (remaining_y <= dst_h) {
                    dest[dx] = @intCast((vertical[dx] + area / 2) / area);
                    vertical[dx] = horizontal * carry_y;
                }
                const carry_x = dst_w - remaining_x;
                horizontal = pixel * carry_x;
                remaining_x = source.width - carry_x;
                dx += 1;
            }
            if (remaining_y <= dst_h) {
                dy += 1;
                remaining_y = source.height - carry_y;
            } else remaining_y -= dst_h;
        }
        return out;
    }

    /// Fast bilinear resize (useful for augmentations & rapid previews).
    pub fn resizeBilinear(self: GrayImage, allocator: std.mem.Allocator, dst_w: u32, dst_h: u32) !GrayImage {
        _ = try validateDimensions(dst_w, dst_h);
        if (dst_w == self.width and dst_h == self.height) return self.clone(allocator);
        var out = try GrayImage.init(allocator, dst_w, dst_h);
        const sx = @as(f32, @floatFromInt(self.width)) / @as(f32, @floatFromInt(dst_w));
        const sy = @as(f32, @floatFromInt(self.height)) / @as(f32, @floatFromInt(dst_h));

        for (0..dst_h) |dy| {
            const fy = (@as(f32, @floatFromInt(dy)) + 0.5) * sy - 0.5;
            const y0_i: i64 = @intFromFloat(@floor(fy));
            const y0: u32 = @intCast(std.math.clamp(y0_i, 0, @as(i64, self.height) - 1));
            const y1: u32 = if (y0_i < 0) 0 else @min(y0 + 1, self.height - 1);
            const wy = std.math.clamp(fy - @as(f32, @floatFromInt(y0_i)), 0.0, 1.0);
            const r0 = self.row(y0);
            const r1 = self.row(y1);
            const dst_row = out.rowMut(@intCast(dy));

            for (0..dst_w) |dx| {
                const fx = (@as(f32, @floatFromInt(dx)) + 0.5) * sx - 0.5;
                const x0_i: i64 = @intFromFloat(@floor(fx));
                const x0: u32 = @intCast(std.math.clamp(x0_i, 0, @as(i64, self.width) - 1));
                const x1: u32 = if (x0_i < 0) 0 else @min(x0 + 1, self.width - 1);
                const wx = std.math.clamp(fx - @as(f32, @floatFromInt(x0_i)), 0.0, 1.0);

                const p00: f32 = @floatFromInt(r0[x0]);
                const p01: f32 = @floatFromInt(r0[x1]);
                const p10: f32 = @floatFromInt(r1[x0]);
                const p11: f32 = @floatFromInt(r1[x1]);
                const top = p00 + wx * (p01 - p00);
                const bot = p10 + wx * (p11 - p10);
                const val = top + wy * (bot - top);
                dst_row[dx] = @intFromFloat(std.math.clamp(@round(val), 0.0, 255.0));
            }
        }
        return out;
    }

    /// Convert to normalized f32 slice [H * W] in [0, 1] with optional Kraken inversion (`max - x`).
    pub fn toFloatNormalized(self: GrayImage, allocator: std.mem.Allocator, invert_ink: bool) ![]f32 {
        const out = try allocator.alloc(f32, self.pixels.len);
        var max_v: f32 = 0.0;
        for (self.pixels, 0..) |px, i| {
            const v = @as(f32, @floatFromInt(px)) * (1.0 / 255.0);
            out[i] = v;
            if (v > max_v) max_v = v;
        }
        if (invert_ink) {
            for (out) |*v| v.* = max_v - v.*;
        }
        return out;
    }
};

pub const RgbImage = struct {
    width: u32,
    height: u32,
    /// Interleaved RGB bytes (3 * width * height).
    pixels: []u8,

    pub fn init(allocator: std.mem.Allocator, width: u32, height: u32) !RgbImage {
        const n = try validateDimensions(width, height);
        const pixels = try allocator.alloc(u8, n * 3);
        return .{ .width = width, .height = height, .pixels = pixels };
    }

    pub fn deinit(self: RgbImage, allocator: std.mem.Allocator) void {
        allocator.free(self.pixels);
    }

    /// ITU-R BT.601 luma conversion matching Pillow `Image.convert("L")`.
    pub fn toGray(self: RgbImage, allocator: std.mem.Allocator) !GrayImage {
        const out = try GrayImage.init(allocator, self.width, self.height);
        luma.rgbRow(self.pixels, out.pixels);
        return out;
    }
};

fn sinc(x: f64) f64 {
    if (x == 0.0) return 1.0;
    const px = std.math.pi * x;
    return @sin(px) / px;
}

fn lanczos3(x: f64) f64 {
    const ax = @abs(x);
    if (ax >= 3.0) return 0.0;
    return sinc(ax) * sinc(ax / 3.0);
}

const TapTable = struct {
    starts: []u32,
    counts: []u32,
    weights: []f32,
    stride: usize,

    fn build(allocator: std.mem.Allocator, src_len: u32, dst_len: u32) !TapTable {
        const ratio = @as(f64, @floatFromInt(src_len)) / @as(f64, @floatFromInt(dst_len));
        const filter_scale = @max(1.0, ratio);
        const support = 3.0 * filter_scale;
        const max_taps: usize = @intFromFloat(@ceil(support * 2.0) + 2.0);

        const starts = try allocator.alloc(u32, dst_len);
        errdefer allocator.free(starts);
        const counts = try allocator.alloc(u32, dst_len);
        errdefer allocator.free(counts);
        const weights = try allocator.alloc(f32, @as(usize, dst_len) * max_taps);
        errdefer allocator.free(weights);

        for (0..dst_len) |i| {
            const center = (@as(f64, @floatFromInt(i)) + 0.5) * ratio;
            const left_i: i64 = @max(0, @as(i64, @intFromFloat(@floor(center - support))));
            const right_i: i64 = @min(@as(i64, src_len), @as(i64, @intFromFloat(@ceil(center + support))));
            const start: u32 = @intCast(left_i);
            const count: u32 = if (right_i > left_i) @intCast(right_i - left_i) else 1;
            starts[i] = start;
            counts[i] = @min(count, @as(u32, @intCast(max_taps)));

            var sum: f64 = 0.0;
            const base = i * max_taps;
            for (0..counts[i]) |t| {
                const pos = @as(f64, @floatFromInt(start + @as(u32, @intCast(t)))) + 0.5;
                const w = lanczos3((pos - center) / filter_scale);
                weights[base + t] = @floatCast(w);
                sum += w;
            }
            if (sum != 0.0) {
                const inv: f32 = @floatCast(1.0 / sum);
                for (0..counts[i]) |t| weights[base + t] *= inv;
            } else {
                weights[base] = 1.0;
            }
        }
        return .{ .starts = starts, .counts = counts, .weights = weights, .stride = max_taps };
    }

    fn deinit(self: TapTable, allocator: std.mem.Allocator) void {
        allocator.free(self.starts);
        allocator.free(self.counts);
        allocator.free(self.weights);
    }
};

fn resampleRow(table: TapTable, src: []const u8, frow: []f32, left: usize, dst: []f32) void {
    for (src, frow) |px, *fv| fv.* = @floatFromInt(px);
    for (dst, left..) |*pixel, x| {
        const start = table.starts[x];
        const count = table.counts[x];
        const wbase = x * table.stride;
        const s_slice = frow[start .. start + count];
        const w_slice = table.weights[wbase .. wbase + count];

        var t: usize = 0;
        var acc: f32 = 0.0;
        if (count >= 8) {
            var vacc: @Vector(8, f32) = @splat(0.0);
            while (t + 8 <= count) : (t += 8) {
                const sv: @Vector(8, f32) = s_slice[t..][0..8].*;
                const wv: @Vector(8, f32) = w_slice[t..][0..8].*;
                vacc += sv * wv;
            }
            acc = @reduce(.Add, vacc);
        }
        while (t < count) : (t += 1) {
            acc += s_slice[t] * w_slice[t];
        }
        pixel.* = acc;
    }
}

fn storeRow(dst: []u8, values: []const f32) void {
    for (dst, values) |*px, value| px.* = @intFromFloat(std.math.clamp(@round(value), 0.0, 255.0));
}

fn accumulateRow(acc_row: []f32, srow: []const f32, weight: f32) void {
    const w = acc_row.len;
    var x: usize = 0;
    const wv: @Vector(8, f32) = @splat(weight);
    while (x + 8 <= w) : (x += 8) {
        const sv: @Vector(8, f32) = srow[x..][0..8].*;
        const av: @Vector(8, f32) = acc_row[x..][0..8].*;
        acc_row[x..][0..8].* = sv * wv + av;
    }
    while (x < w) : (x += 1) {
        acc_row[x] += srow[x] * weight;
    }
}

test "GrayImage percentile, crop, pad, and Lanczos-3 resize" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 64, 32, 200);
    defer img.deinit(a);
    for (0..16) |y| {
        for (0..32) |x| img.set(@intCast(x), @intCast(y), 20);
    }
    try std.testing.expectApproxEqAbs(@as(f64, 20.0), img.percentile(10.0), 0.1);
    try std.testing.expectApproxEqAbs(@as(f64, 200.0), img.percentile(90.0), 0.1);

    const cropped = try img.crop(a, 0, 0, 32, 16);
    defer cropped.deinit(a);
    try std.testing.expectEqual(@as(u8, 20), cropped.at(5, 5));

    const padded = try cropped.pad(a, 4, 2, 4, 2, 255);
    defer padded.deinit(a);
    try std.testing.expectEqual(@as(u32, 40), padded.width);
    try std.testing.expectEqual(@as(u32, 20), padded.height);
    try std.testing.expectEqual(@as(u8, 255), padded.at(0, 0));
    try std.testing.expectEqual(@as(u8, 20), padded.at(4, 2));

    const resized = try img.resizeLanczos3(a, 32, 16);
    defer resized.deinit(a);
    try std.testing.expectEqual(@as(u32, 32), resized.width);
    try std.testing.expectEqual(@as(u32, 16), resized.height);
    try std.testing.expect(resized.at(4, 2) < 40);
    try std.testing.expect(resized.at(28, 12) > 180);
}

test "bilinear clamped borders stay monotone" {
    const a = std.testing.allocator;
    for ([_]u32{ 1, 2 }) |w| {
        const img = try GrayImage.init(a, w, 2 / w);
        defer img.deinit(a);
        @memcpy(img.pixels, &[_]u8{ 0, 255 });
        const out = try img.resizeBilinear(a, w * w, 4 / (w * w));
        defer out.deinit(a);
        try std.testing.expectEqualSlices(u8, &.{ 0, 64, 191, 255 }, out.pixels);
    }
}

test "area reduction accounts for fractional horizontal and vertical coverage" {
    const a = std.testing.allocator;
    const img = try GrayImage.init(a, 3, 3);
    defer img.deinit(a);
    @memcpy(img.pixels, &[_]u8{ 0, 90, 180, 30, 120, 210, 60, 150, 240 });
    const small = try img.reduceArea(a, 2, 2);
    defer small.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 40, 160, 80, 200 }, small.pixels);
}

test "column projection checks bounds before writing and includes the final row" {
    const a = std.testing.allocator;
    const img = try GrayImage.init(a, 3, 3);
    defer img.deinit(a);
    @memcpy(img.pixels, &[_]u8{ 0, 0, 0, 0, 10, 230, 0, 0, 90 });
    var result = [_]u32{ 100, 100 };
    try img.projectInk(1, 1, 2, 200, &result);
    try std.testing.expectEqualSlices(u32, &.{ 390, 110 }, &result);
    try std.testing.expectError(error.InvalidArgument, img.projectInk(2, 1, 1, 200, &result));
    try std.testing.expectError(error.InvalidArgument, img.projectInk(1, 1, 0xffffffff, 200, &result));
    try std.testing.expectEqualSlices(u32, &.{ 390, 110 }, &result);
}

test "row profiles cover an offset rectangle and split uneven widths without dropping ink" {
    const a = std.testing.allocator;
    const img = try GrayImage.init(a, 4, 3);
    defer img.deinit(a);
    @memcpy(img.pixels, &[_]u8{ 0, 0, 0, 0, 0, 10, 230, 100, 0, 0, 90, 20 });
    var result = [_]u32{ 100, 100, 100, 100 };
    try img.projectInkRows(1, 1, 3, 200, 2, &result);
    try std.testing.expectEqualSlices(u32, &.{ 190, 100, 200, 290 }, &result);
    try std.testing.expectError(error.InvalidArgument, img.projectInkRows(1, 1, 3, 200, 0, &result));
    try std.testing.expectError(error.InvalidArgument, img.projectInkRows(1, 1, 3, 200, 4, &result));
    try std.testing.expectError(error.InvalidArgument, img.projectInkRows(1, 1, 3, 200, 2, result[0..3]));
    try std.testing.expectError(error.InvalidArgument, img.projectInkRows(1, 2, 3, 200, 2, &result));
    try std.testing.expectError(error.InvalidArgument, img.projectInkRows(1, 1, 0xffffffff, 200, 2, &result));
    try std.testing.expectEqualSlices(u32, &.{ 190, 100, 200, 290 }, &result);
    try img.projectInkRows(1, 1, 3, 200, 1, result[0..2]);
    try std.testing.expectEqualSlices(u32, &.{ 290, 490 }, result[0..2]);
}

test "area reduction samples each source pixel once and matches exact subpixel coverage" {
    const Source = struct {
        width: u32,
        height: u32,
        reads: *usize,

        pub fn at(self: @This(), x: u32, y: u32) u8 {
            self.reads.* += 1;
            return pixel(x, y);
        }

        fn pixel(x: u32, y: u32) u8 {
            return @truncate(37 * x + 91 * y + 5 * x * y);
        }
    };
    const a = std.testing.allocator;
    var reads: usize = 0;
    const source = Source{ .width = 13, .height = 9, .reads = &reads };
    for (1..source.height + 1) |h| {
        for (1..source.width + 1) |w| {
            reads = 0;
            const out = try GrayImage.reduceAreaFrom(source, a, @intCast(w), @intCast(h));
            defer out.deinit(a);
            try std.testing.expectEqual(source.width * source.height, reads);
            // Reference grid: each source pixel occupies w by h subpixels.
            for (out.pixels, 0..) |v, i| {
                const x0 = i % w * source.width;
                const y0 = i / w * source.height;
                var total: u32 = 0;
                for (y0..y0 + source.height) |sy| {
                    for (x0..x0 + source.width) |sx| total += Source.pixel(@intCast(sx / w), @intCast(sy / h));
                }
                const area = source.width * source.height;
                try std.testing.expectEqual((total + area / 2) / area, v);
            }
        }
    }
}

test "area reduction releases the destination when row allocation fails" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
        fn run(a: std.mem.Allocator) !void {
            var pixels = [_]u8{ 0, 255 };
            const src: GrayImage = .{ .width = 2, .height = 1, .pixels = &pixels };
            const out = try src.reduceArea(a, 1, 1);
            defer out.deinit(a);
            try std.testing.expectEqual(@as(u8, 128), out.pixels[0]);
        }
    }.run, .{});
}

test "Lanczos uses bounded intermediate strips and preserves vertical filter order" {
    const a = std.testing.allocator;
    const src = try GrayImage.init(a, 11, 1025);
    defer src.deinit(a);
    var rng = std.Random.DefaultPrng.init(8104);
    rng.random().bytes(src.pixels);
    const w = 1027;
    const h = 7;

    // A full 1025 x 1027 float intermediate would exceed 4 MiB.
    const storage = try a.alloc(u8, 3 * 1024 * 1024);
    defer a.free(storage);
    var fixed = std.heap.FixedBufferAllocator.init(storage);
    const image = try src.resizeLanczos3(fixed.allocator(), w, h);
    defer image.deinit(fixed.allocator());

    // Compute the same separable convolution without row reuse or strips.
    const horizontal = try TapTable.build(a, src.width, w);
    defer horizontal.deinit(a);
    const vertical = try TapTable.build(a, src.height, h);
    defer vertical.deinit(a);
    const full = try a.alloc([w]f32, src.height);
    defer a.free(full);
    var scratch: [11]f32 = undefined;
    for (full, 0..) |*dest, y| resampleRow(horizontal, src.row(@intCast(y)), &scratch, 0, dest);
    for (0..h) |y| {
        var sums: [w]f32 = @splat(0);
        for (0..vertical.counts[y]) |t| {
            accumulateRow(&sums, &full[vertical.starts[y] + t], vertical.weights[y * vertical.stride + t]);
        }
        for (image.row(@intCast(y)), sums) |pixel, sum| {
            try std.testing.expectEqual(@as(u8, @intFromFloat(std.math.clamp(@round(sum), 0, 255))), pixel);
        }
    }
}

test "Lanczos one-axis resize leaves adjacent stripes independent" {
    const a = std.testing.allocator;
    const src = try GrayImage.init(a, 3, 3);
    defer src.deinit(a);
    @memcpy(src.pixels, &[_]u8{ 15, 15, 15, 237, 237, 237, 42, 42, 42 });
    const wider = try src.resizeLanczos3(a, 31, 3);
    defer wider.deinit(a);
    @memcpy(src.pixels, &[_]u8{ 15, 237, 42, 15, 237, 42, 15, 237, 42 });
    const taller = try src.resizeLanczos3(a, 3, 31);
    defer taller.deinit(a);
    for ([_]u8{ 15, 237, 42 }, 0..) |value, index| {
        for (0..31) |i| {
            try std.testing.expectEqual(value, wider.at(@intCast(i), @intCast(index)));
            try std.testing.expectEqual(value, taller.at(@intCast(index), @intCast(i)));
        }
    }
}

test "batched percentiles preserve rank order, interpolation and clamping" {
    var pixels = [_]u8{ 255, 10, 30, 0, 150, 50 };
    const img: GrayImage = .{ .pixels = &pixels, .width = 3, .height = 2 };
    const values = img.percentiles(6, .{ 110, 50, 10, -1, 50, 70 });
    try std.testing.expectEqualSlices(f64, &.{ 255, 40, 5, 0, 40, 100 }, &values);
}
