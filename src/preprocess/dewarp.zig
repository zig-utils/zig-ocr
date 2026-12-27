//! Kraken-compatible `CenterNormalizer` line dewarping AND baseline-polygon
//! strip rectification for curved handwritten text lines.
const std = @import("std");
const Image = @import("../image/Image.zig");

pub const Point = struct {
    x: f32,
    y: f32,
};

fn gaussian(a: std.mem.Allocator, sigma: f64) ![]f64 {
    const radius: usize = @intFromFloat(@round(4 * sigma));
    const weights = try a.alloc(f64, 2 * radius + 1);
    var total: f64 = 0;
    for (weights, 0..) |*v, i| {
        const d = (@as(f64, @floatFromInt(i)) - @as(f64, @floatFromInt(radius))) / sigma;
        v.* = @exp(-0.5 * d * d);
        total += v.*;
    }
    for (weights) |*v| v.* /= total;
    return weights;
}

fn accumulate(dst: []f64, src: []const f64, weight: f64) void {
    const scale: @Vector(4, f64) = @splat(weight);
    var i: usize = 0;
    while (i + 4 <= dst.len) : (i += 4) {
        const old: @Vector(4, f64) = dst[i..][0..4].*;
        dst[i..][0..4].* = old + scale * @as(@Vector(4, f64), src[i..][0..4].*);
    }
    while (i < dst.len) : (i += 1) dst[i] += src[i] * weight;
}

// Locate the mode of the ink density, with a weak page-wide box average
// providing a center across wide spaces. Both filters use zero extension.
fn measureCenters(a: std.mem.Allocator, img: Image.GrayImage, bg: u8, ink_limit: u8, centers: []usize) !void {
    const w: usize = img.width;
    const h: usize = img.height;
    const height: f64 = @floatFromInt(h);
    const gx = try gaussian(a, height);
    defer a.free(gx);
    const gy = try gaussian(a, height * 0.5);
    defer a.free(gy);
    const density = try a.alloc(f64, w * h);
    defer a.free(density);
    @memset(density, 0);
    const row = try a.alloc(f64, w);
    defer a.free(row);
    for (0..h) |y| {
        @memset(row, 0);
        var ink = false;
        for (img.row(@intCast(y)), 0..) |px, x| {
            if (px > ink_limit) continue;
            ink = true;
            const r = gx.len / 2;
            const left = x -| r;
            const right = @min(w, x + r + 1);
            accumulate(row[left..right], gx[left + r - x ..], @floatFromInt(bg - px));
        }
        if (!ink) continue;
        for (0..h) |dy| accumulate(density[dy * w ..][0..w], row, gy[gy.len / 2 + dy - y]);
    }

    const peak = try a.alloc(f64, w);
    defer a.free(peak);
    @memset(peak, -1);
    @memset(row, 0);
    const box_h = @max(1, h / 2);
    const scale = 0.001 / @as(f64, @floatFromInt(box_h * w));
    for (0..box_h - box_h / 2) |i| accumulate(row, density[i * w ..], 1);
    for (0..h) |y| {
        var sum: f64 = 0;
        for (row[0 .. w - w / 2]) |v| sum += v;
        for (0..w) |x| {
            const value = density[y * w + x] + sum * scale;
            if (value > peak[x]) {
                peak[x] = value;
                centers[x] = y;
            }
            if (x >= w / 2) sum -= row[x - w / 2];
            if (x < w / 2) sum += row[x + w - w / 2];
        }
        if (y >= box_h / 2) accumulate(row, density[(y - box_h / 2) * w ..], -1);
        const next = y + box_h - box_h / 2;
        if (next < h) accumulate(row, density[next * w ..], 1);
    }

    // The final smoothing uses half-sample reflection at both ends.
    const curve = try gaussian(a, 0.3 * height);
    defer a.free(curve);
    for (centers, 0..) |cy, x| row[x] = @floatFromInt(cy);
    const offset = (2 * w - (curve.len / 2) % (2 * w)) % (2 * w);
    for (centers, 0..) |*cy, x| {
        var sum: f64 = 0;
        for (curve, 0..) |weight, k| {
            const i = (x + k + offset) % (2 * w);
            sum += weight * row[if (i < w) i else 2 * w - 1 - i];
        }
        cy.* = @intFromFloat(sum);
    }
}

const RectifiedLine = struct {
    img: Image.GrayImage,
    centers: []const usize,
    width: u32,
    height: u32,
    bg: u8,

    pub inline fn at(self: RectifiedLine, x: u32, y: u32) u8 {
        const sy = self.centers[x] + y;
        const r = self.height / 2;
        if (sy < r or sy - r >= self.img.height) return self.bg;
        return self.img.at(x, @intCast(sy - r));
    }

    fn sample(self: RectifiedLine, x: usize, y: usize) f64 {
        return @floatFromInt(self.at(@intCast(x), @intCast(y)));
    }
};

/// Kraken CenterNormalizer. Rectify around the smoothed stroke centers
/// before scaling so the two source columns can have different offsets.
pub fn centerNormalize(allocator: std.mem.Allocator, img: Image.GrayImage, target_height: u32) !Image.GrayImage {
    if (target_height == 0 or target_height > Image.max_image_dim or img.height == 0 or img.width == 0) return error.InvalidDimensions;
    const bg = std.mem.max(u8, img.pixels);
    if (std.mem.allEqual(u8, img.pixels, bg)) {
        return Image.GrayImage.initFill(allocator, @max(1, img.width * target_height / img.height), target_height, bg);
    }
    const centers = try allocator.alloc(usize, img.width);
    defer allocator.free(centers);
    // Every foreground pixel contributes one distance sample. Using the
    // brightest pixel as the cutoff counts even one level of paper noise as
    // ink. Use the same Otsu partition for the mode and the spread. Sampling
    // below still uses the original grayscale pixels.
    const ink_limit = @import("binarize.zig").otsuThreshold(img);
    try measureCenters(allocator, img, bg, ink_limit, centers);
    var deviation: u64 = 0;
    var count: u64 = 0;
    for (0..img.height) |y| {
        for (img.row(@intCast(y)), centers) |px, cy| {
            if (px > ink_limit) continue;
            deviation += @max(cy, y) - @min(cy, y);
            count += 1;
        }
    }
    const r: usize = @intCast(1 + 4 * deviation / count);
    const width: u32 = @intCast(@max(1, img.width * target_height / (2 * r)));
    const line: RectifiedLine = .{
        .img = img,
        .centers = centers,
        .width = img.width,
        .height = @intCast(2 * r),
        .bg = bg,
    };
    // When shrinking, point samples can fall on either side of a small
    // mark. Integrate the coverage of every rectified source column.
    if (line.height > target_height)
        return Image.GrayImage.reduceAreaFrom(line, allocator, width, target_height);

    var out = try Image.GrayImage.initFill(allocator, width, target_height, bg);
    const step = @as(f64, @floatFromInt(2 * r)) / @as(f64, @floatFromInt(target_height));
    for (0..target_height) |dy| {
        const sy = @as(f64, @floatFromInt(dy)) * step;
        if (sy > @as(f64, @floatFromInt(2 * r - 1))) continue;
        const y: usize = @intFromFloat(sy);
        const fy = sy - @floor(sy);
        for (out.rowMut(@intCast(dy)), 0..) |*px, dx| {
            const sx = @as(f64, @floatFromInt(dx)) * step;
            if (sx > @as(f64, @floatFromInt(img.width - 1))) break;
            const x0: usize = @intFromFloat(sx);
            const x1 = @min(x0 + 1, img.width - 1);
            const fx = sx - @floor(sx);
            const left = std.math.lerp(line.sample(x0, y), line.sample(x0, y + 1), fy);
            const right = std.math.lerp(line.sample(x1, y), line.sample(x1, y + 1), fy);
            px.* = @intFromFloat(std.math.lerp(left, right, fx));
        }
    }
    return out;
}

/// Rectify a curved text line along a baseline polyline into a flat horizontal strip
/// of height `target_height` using normal-ray sampling along arc length.
pub fn dewarpBaseline(
    allocator: std.mem.Allocator,
    img: Image.GrayImage,
    baseline: []const Point,
    ascender_px: f32,
    descender_px: f32,
    target_height: u32,
) !Image.GrayImage {
    if (baseline.len < 2 or target_height == 0) return error.InvalidDimensions;

    // Compute cumulative arc length along baseline polyline.
    var cum_len = try allocator.alloc(f32, baseline.len);
    defer allocator.free(cum_len);
    cum_len[0] = 0.0;
    for (1..baseline.len) |i| {
        const dx = baseline[i].x - baseline[i - 1].x;
        const dy = baseline[i].y - baseline[i - 1].y;
        cum_len[i] = cum_len[i - 1] + @sqrt(dx * dx + dy * dy);
    }
    const total_len = cum_len[baseline.len - 1];
    if (total_len < 2.0) return error.InvalidDimensions;

    const strip_h = @max(4.0, ascender_px + descender_px);
    const scale = @as(f32, @floatFromInt(target_height)) / strip_h;
    const dst_w: u32 = @max(8, @as(u32, @intFromFloat(@round(total_len * scale))));
    const bg_u8: u8 = @intFromFloat(std.math.clamp(@round(img.percentile(90.0)), 0.0, 255.0));

    var out = try Image.GrayImage.initFill(allocator, dst_w, target_height, bg_u8);
    const max_x: f32 = @floatFromInt(img.width - 1);
    const max_y: f32 = @floatFromInt(img.height - 1);

    var seg: usize = 0;
    for (0..dst_w) |dx| {
        const s = (@as(f32, @floatFromInt(dx)) + 0.5) / @as(f32, @floatFromInt(dst_w)) * total_len;
        while (seg + 1 < baseline.len - 1 and cum_len[seg + 1] < s) seg += 1;

        const seg_len = @max(1e-5, cum_len[seg + 1] - cum_len[seg]);
        const t = std.math.clamp((s - cum_len[seg]) / seg_len, 0.0, 1.0);
        const bx = baseline[seg].x + t * (baseline[seg + 1].x - baseline[seg].x);
        const by = baseline[seg].y + t * (baseline[seg + 1].y - baseline[seg].y);
        // Unit tangent & downward normal
        const tx = (baseline[seg + 1].x - baseline[seg].x) / seg_len;
        const ty = (baseline[seg + 1].y - baseline[seg].y) / seg_len;
        const nx = -ty;
        const ny = tx;

        for (0..target_height) |dy| {
            const frac = (@as(f32, @floatFromInt(dy)) + 0.5) / @as(f32, @floatFromInt(target_height));
            const offset = -ascender_px + frac * strip_h;
            const sx = bx + nx * offset;
            const sy = by + ny * offset;
            if (sx < 0.0 or sy < 0.0 or sx >= max_x or sy >= max_y) continue;
            const x0: u32 = @intFromFloat(@floor(sx));
            const y0: u32 = @intFromFloat(@floor(sy));
            const wx = sx - @as(f32, @floatFromInt(x0));
            const wy = sy - @as(f32, @floatFromInt(y0));
            const p00: f32 = @floatFromInt(img.at(x0, y0));
            const p01: f32 = @floatFromInt(img.at(x0 + 1, y0));
            const p10: f32 = @floatFromInt(img.at(x0, y0 + 1));
            const p11: f32 = @floatFromInt(img.at(x0 + 1, y0 + 1));
            const val = (p00 + wx * (p01 - p00)) * (1.0 - wy) + (p10 + wx * (p11 - p10)) * wy;
            out.set(@intCast(dx), @intCast(dy), @intFromFloat(std.math.clamp(@round(val), 0.0, 255.0)));
        }
    }
    return out;
}

test "centerNormalize and dewarpBaseline produce valid rectified strips" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 120, 48, 250);
    defer img.deinit(a);
    for (10..110) |x| {
        const y: u32 = 20 + @as(u32, @intCast(x / 20));
        img.set(@intCast(x), y, 20);
        img.set(@intCast(x), y + 1, 20);
    }

    const cn = try centerNormalize(a, img, 32);
    defer cn.deinit(a);
    try std.testing.expectEqual(@as(u32, 32), cn.height);
    try std.testing.expect(cn.width >= 16);

    const bl = [_]Point{ .{ .x = 10, .y = 20 }, .{ .x = 110, .y = 25 } };
    const dw = try dewarpBaseline(a, img, &bl, 12.0, 8.0, 32);
    defer dw.deinit(a);
    try std.testing.expectEqual(@as(u32, 32), dw.height);
    try std.testing.expect(dw.width >= 100);
}

test "Kraken box normalization measures ink modes and rectifies before resampling" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 27, 12, 255);
    defer img.deinit(a);
    for (2..5) |y| @memset(img.rowMut(@intCast(y))[2..10], 0);
    for (6..10) |y| @memset(img.rowMut(@intCast(y))[14..25], 0);
    img.set(9, 1, 0);
    var centers: [27]usize = undefined;
    try measureCenters(a, img, 255, 0, &centers);
    for (centers, 0..) |cy, x| try std.testing.expectEqual(@as(usize, if (x < 14) 5 else 6), cy);
    const out = try centerNormalize(a, img, 14);
    defer out.deinit(a);
    try std.testing.expectEqual(27, out.width);
    try std.testing.expectEqual(0, out.at(9, 3));
    try std.testing.expectEqual(0, out.at(14, 7));
    try std.testing.expectEqual(255, out.at(14, 6));
}

test "box geometry ignores paper dithering while preserving grayscale samples" {
    const a = std.testing.allocator;
    var plain = try Image.GrayImage.initFill(a, 64, 24, 255);
    defer plain.deinit(a);
    for (8..13) |y| @memset(plain.rowMut(@intCast(y))[6..58], 50);
    var dithered = try plain.clone(a);
    defer dithered.deinit(a);
    for (dithered.pixels, 0..) |*px, i| {
        if (px.* == 255 and i % 3 == 0) px.* = 254;
    }
    const clean = try centerNormalize(a, plain, 24);
    defer clean.deinit(a);
    const noisy = try centerNormalize(a, dithered, 24);
    defer noisy.deinit(a);
    try std.testing.expectEqual(clean.width, noisy.width);
    try std.testing.expectEqual(50, std.mem.min(u8, noisy.pixels));
    for (clean.pixels, noisy.pixels) |p, q| try std.testing.expect(@max(p, q) - @min(p, q) <= 1);
}

test "Kraken box reduction retains isolated punctuation between sample positions" {
    const a = std.testing.allocator;
    var page = try Image.GrayImage.initFill(a, 100, 40, 255);
    defer page.deinit(a);
    for (11..29) |y| @memset(page.rowMut(@intCast(y))[22..78], 0);

    // Both marks are narrower than the downsampling step. Moving a mark
    // inside the same output footprint must not make it disappear.
    for (0..4) |phase| {
        page.set(@intCast(phase), 20, 0);
        page.set(@intCast(99 - phase), 20, 0);
        const small = try centerNormalize(a, page, 8);
        defer small.deinit(a);
        try std.testing.expect(small.width < 25);
        var left: u32 = 0;
        var right: u32 = 0;
        for (0..small.height) |y| {
            left += 255 - small.at(0, @intCast(y));
            right += 255 - small.at(small.width - 1, @intCast(y));
        }
        try std.testing.expect(left > 0);
        try std.testing.expectEqual(left, right);
        page.set(@intCast(phase), 20, 255);
        page.set(@intCast(99 - phase), 20, 255);
    }
}
