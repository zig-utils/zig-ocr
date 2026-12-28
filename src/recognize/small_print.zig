//! Resolve one-pixel uncertainty in the margins and strokes of small
//! grayscale type before measuring line height on the Tesseract grid.
const std = @import("std");
const Image = @import("../image/Image.zig");
const GrayImage = Image.GrayImage;

/// Fractional erosion makes room between touching strokes without
/// deleting a one-pixel stem. Keep three quarters of the original ink.
fn lighten(a: std.mem.Allocator, src: GrayImage, dark: bool) !GrayImage {
    var out = try GrayImage.init(a, src.width, src.height);
    for (0..src.height) |y| {
        const row: u32 = @intCast(y);
        for (out.rowMut(row), 0..) |*dest, x| {
            const px = src.row(row)[x];
            var paper = px;
            for (y -| 1..@min(src.height, y + 2)) |yy| {
                for (src.row(@intCast(yy))[x -| 1..@min(src.width, x + 2)]) |v| {
                    paper = if (dark) @max(paper, v) else @min(paper, v);
                }
            }
            const delta: u8 = @intCast((@abs(@as(i16, paper) - px) + 3) / 4);
            dest.* = if (dark) px + delta else px - delta;
        }
    }
    return out;
}

// Subdivide the cells before measuring ink and margins. Linear
// interpolation on the finer grid holds the interior of each sample
// constant and limits the transition to half a source pixel.
fn subdivide(a: std.mem.Allocator, src: GrayImage) !?GrayImage {
    _ = Image.validateDimensions(2 * src.width, 2 * src.height) catch return null;
    var out = try GrayImage.init(a, 2 * src.width, 2 * src.height);
    for (0..src.height) |y| {
        const row: u32 = @intCast(y);
        const top = out.rowMut(2 * row);
        for (src.row(row), 0..) |px, x| @memset(top[2 * x ..][0..2], px);
        @memcpy(out.rowMut(2 * row + 1), top);
    }
    return out;
}

pub fn resolve(a: std.mem.Allocator, src: GrayImage, target: usize) !?GrayImage {
    if (src.height < 4 or src.width < 3 or 2 * src.height > target) return null;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    if (hi - lo < 32) return null;
    const mid = (@as(u16, lo) + hi) / 2;
    var edges: u64 = 0;
    for (src.row(0), src.row(src.height - 1)) |t, b| edges += @as(u16, t) + b;
    const center = (@as(u64, lo) + hi) * src.width;
    if (edges == center) return null;
    const dark = edges > center;
    var ink: usize = 0;
    var gray = false;
    for (src.pixels) |px| {
        ink += @intFromBool((px <= mid) == dark);
        gray = gray or (px != lo and px != hi);
    }
    if (!gray) return null;
    if (8 * ink >= 3 * src.pixels.len) return try lighten(a, src, dark);

    // On a clipped side, enlargement can carry a partial stem across
    // the last column. Resolve its extent before changing the scale.
    var left: u32 = 0;
    var right: u32 = 0;
    for (0..src.height) |y| {
        const row = src.row(@intCast(y));
        left += @intFromBool((row[0] <= mid) == dark);
        right += @intFromBool((row[src.width - 1] <= mid) == dark);
    }
    if (3 * @max(left, right) >= src.height) return subdivide(a, src);

    // A single row of uncertainty at each edge is at least two rows
    // on the input grid. Retain every pixel and the original page box.
    _ = Image.validateDimensions(src.width, src.height + 2) catch return null;
    return try src.pad(a, 0, 1, 0, 1, if (dark) hi else lo);
}

test "one row of scale uncertainty applies only to enlarged grayscale type" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 16, 8, 250);
    defer src.deinit(a);
    for (1..7) |y| @memset(src.rowMut(@intCast(y))[4..8], 10);
    try std.testing.expect(try resolve(a, src, 16) == null);
    src.rowMut(4)[8] = 180;
    for (0..2) |_| {
        try std.testing.expect(try resolve(a, src, 15) == null);
        const alt = (try resolve(a, src, 16)).?;
        defer alt.deinit(a);
        try std.testing.expectEqual(10, alt.height);
        try std.testing.expectEqual(16, alt.width);
        try std.testing.expectEqualSlices(u8, src.pixels, alt.pixels[16..][0..src.pixels.len]);
        try std.testing.expect(std.mem.allEqual(u8, alt.row(0), src.pixels[0]));
        try std.testing.expect(std.mem.allEqual(u8, alt.row(9), src.pixels[0]));
        for (src.pixels) |*px| px.* = 255 - px.*;
    }
}

test "a cropped stem keeps all sample values on the finer grid" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 12, 8, 255);
    defer src.deinit(a);
    for (1..7) |y| @memset(src.rowMut(@intCast(y))[10..], 0);
    src.rowMut(3)[9] = 70;
    const alt = (try resolve(a, src, 32)).?;
    defer alt.deinit(a);
    try std.testing.expectEqual(24, alt.width);
    try std.testing.expectEqual(16, alt.height);
    for (0..alt.height) |y| {
        for (alt.row(@intCast(y)), 0..) |px, x| try std.testing.expectEqual(src.row(@intCast(y / 2))[x / 2], px);
    }
}

test "dense antialiased print retains isolated stems and solid interiors on both polarities" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 12, 8, 255);
    defer src.deinit(a);
    for (1..7) |y| @memset(src.rowMut(@intCast(y))[1..9], 0);
    src.rowMut(5)[10] = 35;
    for (0..2) |_| {
        const alt = (try resolve(a, src, 16)).?;
        defer alt.deinit(a);
        try std.testing.expectEqual(src.width, alt.width);
        try std.testing.expectEqual(src.height, alt.height);
        try std.testing.expectEqual(src.row(3)[4], alt.row(3)[4]);
        try std.testing.expectEqual(55, @abs(@as(i16, alt.row(5)[10]) - src.row(5)[10]));
        try std.testing.expectEqual(64, @abs(@as(i16, alt.row(1)[1]) - src.row(1)[1]));
        for (src.pixels) |*px| px.* = 255 - px.*;
    }
}

pub const EdgeView = struct {
    image: GrayImage,
    isolated_edges: usize,
};

/// The last source sample is repeated when Tesseract enlarges a line.
/// A weak fringe there can turn into a stroke after interpolation and
/// scanline contrast normalization. Require a local minimum toward the
/// body of the text and a peak below a third of the full ink range.
/// Compare a softer rendering without cropping any source columns.
pub fn attenuateFringe(a: std.mem.Allocator, src: GrayImage, target: usize) !?EdgeView {
    if (src.height < 5 or src.height > target or src.width < src.height) return null;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    const range: u16 = hi - lo;
    if (range < 32) return null;
    var total: u64 = 0;
    for (src.pixels) |v| total += v;
    const midpoint = (@as(u64, lo) + hi) * src.pixels.len;
    if (2 * total == midpoint) return null;
    const paper: i16 = if (2 * total > midpoint) hi else lo;
    var result: ?GrayImage = null;
    var count: usize = 0;
    for ([_]bool{ false, true }) |right| {
        const start = if (right) src.width - 2 else 0;
        const inside = if (right) src.width - 3 else 2;
        var peak: u16 = 0;
        var valley: u16 = 0;
        for (0..src.height) |y| {
            const row = src.row(@intCast(y));
            peak = @max(peak, @abs(paper - row[start]), @abs(paper - row[start + 1]));
            valley = @max(valley, @abs(paper - row[inside]));
        }
        if (8 * peak < range or 3 * peak > range or 2 * valley > peak) continue;
        if (result == null) result = try src.clone(a);
        count += 1;
        // Weight each sample by its fractional ink coverage. Preserve
        // the original contrast of every pixel outside the fringe.
        for (0..src.height) |y| {
            for (result.?.rowMut(@intCast(y))[start..][0..2]) |*px| {
                const ink: u16 = @abs(paper - px.*);
                const coverage: u8 = @intCast((ink * ink + range / 2) / range);
                px.* = if (paper == hi) hi - coverage else lo + coverage;
            }
        }
    }
    return .{ .image = result orelse return null, .isolated_edges = count };
}

test "fringe weighting preserves full strokes, nearby ink and both polarities" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 16, 8, 255);
    defer src.deinit(a);
    for (1..7) |y| @memset(src.rowMut(@intCast(y))[5..8], 0);
    src.rowMut(4)[1] = 191;
    src.rowMut(4)[14] = 0;
    for ([_]u8{ 239, 16 }) |expected| {
        const view = (try attenuateFringe(a, src, 8)).?;
        defer view.image.deinit(a);
        try std.testing.expectEqual(1, view.isolated_edges);
        try std.testing.expectEqual(expected, view.image.row(4)[1]);
        try std.testing.expectEqualSlices(u8, src.row(4)[2..], view.image.row(4)[2..]);
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    src.rowMut(4)[2] = 191;
    try std.testing.expect(try attenuateFringe(a, src, 8) == null);
    src.rowMut(4)[2] = 255;
    try std.testing.expect(try attenuateFringe(a, src, 7) == null);
}
