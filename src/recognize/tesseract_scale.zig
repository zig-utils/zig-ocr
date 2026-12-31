//! Tesseract LSTM input resampling, before scanline contrast normalization.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;

// Leptonica's grayscale linear interpolator anchors the grid at the first
// sample and truncates coordinates to sixteenths of a source pixel.
const Sample = struct { u32, u32, u32 };

const Axis = struct {
    last: u32,
    step: f32,

    fn init(src: u32, dst: u32) Axis {
        return .{ .last = src - 1, .step = @as(f32, @floatFromInt(16 * src)) / @as(f32, @floatFromInt(dst)) };
    }

    fn at(self: Axis, index: usize) Sample {
        const pos: u32 = @intFromFloat(self.step * @as(f32, @floatFromInt(index)));
        const lo = @min(pos >> 4, self.last);
        return .{ lo, @min(lo + 1, self.last), pos & 15 };
    }
};

pub fn linear(a: std.mem.Allocator, image: GrayImage, w: u32, h: u32) !GrayImage {
    var out = try GrayImage.init(a, w, h);
    const xs = Axis.init(image.width, w);
    const ys = Axis.init(image.height, h);
    // The dedicated 2x and 4x paths use shifts with no rounding bias.
    const double = h == 2 * image.height and w == 2 * image.width;
    const quadruple = h == 4 * image.height and w == 4 * image.width;
    const bias: u32 = if (double or quadruple) 0 else 128;
    // The same horizontal coordinates apply to every output row.
    // Cache one strip at a time to keep scratch independent of line width.
    var samples: [128]Sample = undefined;
    var start: usize = 0;
    while (start < w) : (start += samples.len) {
        const strip = samples[0..@min(w - start, samples.len)];
        for (strip, start..) |*sample, x| sample.* = xs.at(x);
        for (0..h) |y| {
            const y0, const y1, const fy = ys.at(y);
            const top = image.row(y0);
            const bottom = image.row(y1);
            for (out.rowMut(@intCast(y))[start..][0..strip.len], strip) |*dest, sample| {
                const x0, const x1, const fx = sample;
                const u = top[x0] * (16 - fx) + top[x1] * fx;
                const v = bottom[x0] * (16 - fx) + bottom[x1] * fx;
                dest.* = @intCast((u * (16 - fy) + v * fy + bias) >> 8);
            }
        }
    }
    return out;
}

test "linear scaling preserves the origin and repeats the final sample" {
    const a = std.testing.allocator;
    var pixels = [_]u8{ 0, 255, 128, 64 };
    const src: GrayImage = .{ .width = 2, .height = 2, .pixels = &pixels };
    const dst = try linear(a, src, 4, 4);
    defer dst.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{
        0,   127, 255, 255,
        64,  111, 159, 159,
        128, 96,  64,  64,
        128, 96,  64,  64,
    }, dst.pixels);
}

test "fractional scaling truncates sample coordinates and rounds intensities" {
    const a = std.testing.allocator;
    var pixels = [_]u8{ 0, 255 };
    const src: GrayImage = .{ .width = 1, .height = 2, .pixels = &pixels };
    const dst = try linear(a, src, 1, 3);
    defer dst.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 0, 159, 255 }, dst.pixels);
}

// Condensed printing packs multiple stems into the horizontal space of
// one letter height. After pooling, adjacent stems can enter the same
// recurrent step. Check both short horizontal runs and sustained vertical
// strokes so that dots, crossbars and handwriting do not set the pitch.
fn closelySpaced(src: GrayImage, comptime retry: bool) bool {
    if (src.height < 16 or src.width < src.height) return false;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    if (hi - lo < 32) return false;
    const midpoint = (@as(u16, lo) + hi) / 2;
    var dark: usize = 0;
    for (src.pixels) |px| dark += @intFromBool(px <= midpoint);
    const ink_dark = 2 * dark <= src.pixels.len;
    var top = src.height;
    var end: u32 = 0;
    for (0..src.height) |y| {
        var ink: u32 = 0;
        for (src.row(@intCast(y))) |px| ink += @intFromBool((px <= midpoint) == ink_dark);
        if (ink <= @max(1, src.width / 32)) continue;
        top = @min(top, @as(u32, @intCast(y)));
        end = @intCast(y + 1);
    }
    const height = end -| top;
    if (height < (if (retry) 10 else 16)) return false;
    var dense_rows: u32 = 0;
    for (top..end) |y| {
        var prev = false;
        var runs: u32 = 0;
        var coverage: u32 = 0;
        for (src.row(@intCast(y))) |px| {
            const ink = (px <= midpoint) == ink_dark;
            coverage += @intFromBool(ink);
            runs += @intFromBool(ink and !prev);
            prev = ink;
        }
        // For a second reading we need evidence of repeated strokes,
        // but not the full density that forces a wider initial grid.
        const packed_row = if (retry)
            runs >= 3 and coverage * 8 >= src.width and 2 * runs * height >= 3 * src.width
        else
            runs * height >= 3 * src.width;
        dense_rows += @intFromBool(packed_row);
    }
    if (2 * dense_rows < height) return false;
    if (retry) return true;

    // At least half of that density must persist through four fifths
    // of the text band. Require several stems to establish a pitch.
    var stems: u32 = 0;
    var prev = false;
    for (0..src.width) |x| {
        var ink: u32 = 0;
        for (top..end) |y| ink += @intFromBool((src.row(@intCast(y))[x] <= midpoint) == ink_dark);
        const stem = 5 * ink >= 4 * height;
        stems += @intFromBool(stem and !prev);
        prev = stem;
    }
    return stems >= 3 and 2 * stems * height >= 3 * src.width;
}

pub fn scaledWidth(src: GrayImage, h: u32) u32 {
    const width = @max(1, (src.width * h + src.height / 2) / src.height);
    if (width >= @import("../image/Image.zig").max_image_dim or !closelySpaced(src, false)) return width;
    // Increase the sample pitch by half, moving three stems per letter
    // height toward two. Resample once on the final network grid.
    const wider = (3 * width + 1) / 2;
    _ = @import("../image/Image.zig").validateDimensions(wider, h) catch return width;
    return wider;
}

pub fn canExpand(src: GrayImage) bool {
    return closelySpaced(src, true);
}

pub fn expandedWidth(src: GrayImage, h: u32) !u32 {
    const width = @max(1, (src.width * h + src.height / 2) / src.height);
    // A half step toward the 3:2 condensed grid. Resample directly
    // from the source so that punctuation survives the scale change.
    const wider = (5 * width + 2) / 4;
    _ = try @import("../image/Image.zig").validateDimensions(wider, h);
    return wider;
}

test "only persistent tightly spaced stems need more horizontal samples" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 80, 32, 255);
    defer src.deinit(a);
    for (4..28) |y| {
        for (0..10) |i| @memset(src.rowMut(@intCast(y))[i * 8 ..][0..2], 0);
    }
    try std.testing.expectEqual(120, scaledWidth(src, 32));
    for (src.pixels) |*px| px.* = 255 - px.*;
    try std.testing.expectEqual(120, scaledWidth(src, 32));
    for (4..28) |y| {
        if (y % 3 == 0) @memset(src.rowMut(@intCast(y)), 0);
    }
    try std.testing.expectEqual(80, scaledWidth(src, 32));
    @memset(src.pixels, 255);
    for (4..28) |y| {
        for (0..5) |i| @memset(src.rowMut(@intCast(y))[i * 16 ..][0..3], 0);
    }
    try std.testing.expectEqual(80, scaledWidth(src, 32));
}

test "intermediate stem spacing admits a finer grid without forcing it" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 80, 32, 255);
    defer src.deinit(a);
    for (4..28) |y| {
        for (0..6) |i| @memset(src.rowMut(@intCast(y))[i * 13 ..][0..3], 0);
    }
    try std.testing.expect(canExpand(src));
    try std.testing.expectEqual(80, scaledWidth(src, 32));
    try std.testing.expectEqual(100, try expandedWidth(src, 32));
    for (src.pixels) |*px| px.* = 255 - px.*;
    try std.testing.expect(canExpand(src));
    for (4..28) |y| @memset(src.rowMut(@intCast(y))[30..], 0);
    try std.testing.expect(!canExpand(src));
}

/// Return the ink polarity for heavy bilevel print. Mean horizontal run
/// width is total ink divided by the number of runs. Measure it relative
/// to the printed height, ignoring paper margins and isolated specks.
pub fn heavyInk(src: GrayImage) ?bool {
    if (src.height < 20 or src.width < src.height) return null;
    const dark = 2 * std.mem.countScalar(u8, src.pixels, 0) <= src.pixels.len;
    const ink: u8 = if (dark) 0 else 255;
    var first = src.height;
    var end: u32 = 0;
    for (0..src.height) |y| {
        if (std.mem.countScalar(u8, src.row(@intCast(y)), ink) <= @max(1, src.width / 32)) continue;
        first = @min(first, @as(u32, @intCast(y)));
        end = @intCast(y + 1);
    }
    const height = end -| first;
    if (height < 20) return null;
    var coverage: u64 = 0;
    var runs: u64 = 0;
    for (first..end) |y| {
        var prev = false;
        for (src.row(@intCast(y))) |value| {
            const mark = value == ink;
            coverage += @intFromBool(mark);
            runs += @intFromBool(mark and !prev);
            prev = mark;
        }
    }
    // Require repeated strokes averaging at least a fifth of the ink
    // height. A single rule or an isolated glyph cannot establish weight.
    if (runs < 3 * height or 5 * coverage < runs * height) return null;
    return dark;
}

test "stroke weight distinguishes heavy stems from a rule and fine type" {
    const a = std.testing.allocator;
    var src = try GrayImage.init(a, 100, 36);
    defer src.deinit(a);
    for ([_]u8{ 0, 255 }) |ink| {
        @memset(src.pixels, 255 - ink);
        for (5..30) |y| @memset(src.rowMut(@intCast(y))[10..40], ink);
        try std.testing.expect(heavyInk(src) == null);
        for (5..30) |y| {
            const row = src.rowMut(@intCast(y));
            @memset(row, 255 - ink);
            for (0..5) |i| @memset(row[i * 20 ..][0..4], ink);
        }
        try std.testing.expect(heavyInk(src) == null);
        for (5..30) |y| {
            for (0..5) |i| src.rowMut(@intCast(y))[i * 20 + 4] = ink;
        }
        try std.testing.expectEqual(ink == 0, heavyInk(src).?);
    }
}

test "anisotropic scaling rounds even at double or quadruple height" {
    const a = std.testing.allocator;
    var pixels = [_]u8{ 0, 1, 2, 3, 3, 2, 1, 0 };
    const src: GrayImage = .{ .width = 4, .height = 2, .pixels = &pixels };
    // Leptonica pixScaleGrayLI uses a truncated mean only when both
    // axes select the same specialized integer enlargement.
    const wide = try linear(a, src, 12, 4);
    defer wide.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3 }, wide.row(0));
    try std.testing.expectEqualSlices(u8, &@as([12]u8, @splat(2)), wide.row(1));
    const tall = try linear(a, src, 8, 8);
    defer tall.deinit(a);
    try std.testing.expectEqual(1, tall.row(1)[0]);
    const uniform = try linear(a, src, 16, 8);
    defer uniform.deinit(a);
    try std.testing.expectEqual(0, uniform.row(1)[0]);
}

test "fractional linear interpolation preserves horizontal phase across strips" {
    const a = std.testing.allocator;
    const src = try GrayImage.init(a, 161, 1);
    defer src.deinit(a);
    for (src.pixels, 0..) |*v, x| v.* = @intCast(x);
    const scaled = try linear(a, src, 321, 3);
    defer scaled.deinit(a);

    // A unit ramp returns the rounded position after truncation to
    // sixteenths. The final interval repeats the last source sample.
    for (0..3) |y| {
        for (scaled.row(@intCast(y)), 0..) |v, x| {
            const position = 16 * x * src.width / scaled.width;
            try std.testing.expectEqual(@min(src.width - 1, (position + 8) / 16), v);
        }
    }
}
