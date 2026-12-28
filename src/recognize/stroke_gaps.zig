//! Reconstruct isolated missing samples before the line is resampled.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;

// At a break the ink continues on opposite sides of a paper sample.
// Use the weaker endpoint. Read the original grid in every direction
// so fills cannot propagate across a larger gap or thicken a free edge.
fn restore(comptime dark: bool, src: GrayImage, out: *GrayImage, threshold: u8) bool {
    var broken = false;
    for (0..src.height) |y| {
        const row: u32 = @intCast(y);
        const above = src.row(row -| 1);
        const center = src.row(row);
        const below = src.row(@min(row + 1, src.height - 1));
        for (out.rowMut(row), 0..) |*pixel, x| {
            const l = x -| 1;
            const r = @min(x + 1, src.width - 1);
            pixel.* = if (dark)
                @min(center[x], @max(center[l], center[r]), @max(above[x], below[x]), @max(above[l], below[r]), @max(above[r], below[l]))
            else
                @max(center[x], @min(center[l], center[r]), @min(above[x], below[x]), @min(above[l], below[r]), @min(above[r], below[l]));
            broken = broken or @abs(@as(i16, pixel.*) - center[x]) >= threshold;
        }
    }
    return broken;
}

/// Returns an owned alternative only when there is a substantial break.
/// In tiny type a single pixel can be the entire space between letters.
/// Leave bilevel outlines and narrow-range paper texture alone.
pub fn repair(a: std.mem.Allocator, src: GrayImage) !?GrayImage {
    if (src.height < 20 or src.width < 6) return null;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    if (hi - lo < 64) return null;
    var gray = false;
    var total: u64 = 0;
    for (src.pixels) |px| {
        total += px;
        gray = gray or (px != lo and px != hi);
    }
    if (!gray) return null;
    const dark = 2 * total >= (@as(u64, lo) + hi) * src.pixels.len;
    // Joining a form rule to the writing above it defeats rule separation.
    // As in rules.zig, check both outer fifths for near-solid rows.
    const mid = (@as(u16, lo) + hi) / 2;
    for (0..src.height / 5) |i| {
        const offset: u32 = @intCast(i);
        for ([_]u32{ offset, src.height - 1 - offset }) |y| {
            var ink: u32 = 0;
            for (src.row(y)) |px| ink += @intFromBool((px <= mid) == dark);
            if (4 * ink >= 3 * src.width) return null;
        }
    }
    // Avoid closing the only counter or serif on a single narrow stem.
    // Require separated strokes through half of the center band.
    const inset = src.height / 4;
    var repeated: u32 = 0;
    for (inset..src.height - inset) |y| {
        var runs: u32 = 0;
        var previous = false;
        for (src.row(@intCast(y))) |px| {
            const ink = (px <= mid) == dark;
            runs += @intFromBool(ink and !previous);
            previous = ink;
            if (runs == 2) {
                repeated += 1;
                break;
            }
        }
    }
    if (2 * repeated < src.height - 2 * inset) return null;

    var out = try GrayImage.init(a, src.width, src.height);
    const threshold = (hi - lo) / 4;
    const changed = if (dark) restore(true, src, &out, threshold) else restore(false, src, &out, threshold);
    if (changed) return out;
    out.deinit(a);
    return null;
}

test "opposing samples bridge one break without spreading or changing polarity" {
    const a = std.testing.allocator;
    var image = try GrayImage.init(a, 20, 20);
    defer image.deinit(a);
    for ([_]u8{ 0, 255 }) |ink| {
        const paper = 255 - ink;
        @memset(image.pixels, paper);
        const weak: u8 = if (ink == 0) 40 else 215;
        for (5..15) |y| {
            image.rowMut(@intCast(y))[14] = ink;
            image.rowMut(@intCast(y))[18] = ink;
        }
        image.rowMut(2)[2] = ink;
        image.rowMut(2)[4] = weak;
        image.rowMut(8)[2] = ink;
        image.rowMut(10)[2] = weak;
        image.rowMut(2)[8] = ink;
        image.rowMut(4)[10] = weak;
        image.rowMut(10)[8] = ink;
        image.rowMut(8)[10] = weak;
        image.rowMut(15)[4] = ink;
        image.rowMut(15)[7] = ink;
        const result = (try repair(a, image)).?;
        defer result.deinit(a);
        try std.testing.expectEqual(weak, result.row(2)[3]);
        try std.testing.expectEqual(weak, result.row(9)[2]);
        try std.testing.expectEqual(weak, result.row(3)[9]);
        try std.testing.expectEqual(weak, result.row(9)[9]);
        try std.testing.expectEqual(paper, result.row(15)[5]);
        try std.testing.expectEqual(paper, result.row(15)[6]);
        try std.testing.expectEqual(paper, image.row(2)[3]);
    }
}

test "preserve binary lines, small type and intact grayscale strokes" {
    const a = std.testing.allocator;
    var image = try GrayImage.initFill(a, 40, 20, 255);
    defer image.deinit(a);
    for (4..16) |y| image.rowMut(@intCast(y))[20] = 0;
    image.rowMut(8)[4] = 0;
    image.rowMut(8)[6] = 0;
    try std.testing.expect(try repair(a, image) == null);
    image.rowMut(8)[6] = 10;
    try std.testing.expect(try repair(a, image) == null);
    for (4..16) |y| image.rowMut(@intCast(y))[30] = 0;
    const small: GrayImage = .{ .width = 40, .height = 12, .pixels = image.pixels[0..480] };
    try std.testing.expect(try repair(a, small) == null);
    @memset(image.rowMut(19)[0..35], 0);
    try std.testing.expect(try repair(a, image) == null);
    @memset(image.rowMut(19), 255);
    image.rowMut(8)[5] = 0;
    try std.testing.expect(try repair(a, image) == null);
}
