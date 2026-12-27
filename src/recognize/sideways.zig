//! Quarter turns for isolated lines scanned along the page margin.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const BBox = @import("../segment/types.zig").BBox;

pub fn isSideways(src: GrayImage) bool {
    if (src.width < 3 or src.height < 2 * src.width) return false;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    if (hi - lo < 2) return false;
    const mid = (@as(u16, lo) + hi) / 2;
    var dark: usize = 0;
    for (src.pixels) |px| dark += @intFromBool(px <= mid);
    const dark_ink = 2 * dark <= src.pixels.len;

    // A tall digit or delimiter is still a single glyph. Look for
    // repeated stroke groups over a substantial part of the long axis.
    var first = src.height;
    var end: u32 = 0;
    var groups: u32 = 0;
    var previous = false;
    var components: u32 = 0;
    var wide: u32 = 0;
    var left = src.width;
    var right: u32 = 0;
    var depth: u32 = 0;
    for (0..src.height) |y| {
        var coverage: u32 = 0;
        for (src.row(@intCast(y)), 0..) |px, x| {
            if ((px <= mid) != dark_ink) continue;
            left = @min(left, @as(u32, @intCast(x)));
            right = @max(right, @as(u32, @intCast(x + 1)));
            coverage += 1;
        }
        const strong = coverage >= @max(1, src.width / 4);
        if (strong) {
            first = @min(first, @as(u32, @intCast(y)));
            end = @intCast(y + 1);
            groups += @intFromBool(!previous);
        }
        previous = strong;
        if (coverage != 0) depth += 1;
        if (depth != 0 and (coverage == 0 or y + 1 == src.height)) {
            // Sideways letters are usually wider than tall in this frame.
            // Upright letters stacked one above another should stay upright.
            components += 1;
            wide += @intFromBool(right - left > depth and 3 * (right - left) >= src.width);
            depth = 0;
            left = src.width;
            right = 0;
        }
    }
    if (groups < 4 or 2 * (end -| first) < 3 * src.width) return false;
    if (components >= 4 and wide >= 2) return true;

    // Joined letters may have no completely blank rows. Require repeated
    // ink crossings across half the strip, beyond one narrow scratch.
    var dense: u32 = 0;
    for (0..src.width) |x| {
        var runs: u32 = 0;
        var prev = false;
        for (0..src.height) |y| {
            const ink = (src.row(@intCast(y))[x] <= mid) == dark_ink;
            runs += @intFromBool(ink and !prev);
            prev = ink;
        }
        dense += @intFromBool(runs >= 5);
    }
    return 2 * dense >= src.width;
}

/// A 180 degree reversal of the result gives the other quarter turn.
pub fn counterclockwise(a: std.mem.Allocator, src: GrayImage) !GrayImage {
    const dst = try GrayImage.init(a, src.height, src.width);
    for (src.pixels, 0..) |px, i| {
        dst.pixels[(src.width - 1 - i % src.width) * src.height + i / src.width] = px;
    }
    return dst;
}

/// The decoder uses a local box with the original page extents swapped.
/// Undo the transform on half-open intervals before adding the page origin.
pub fn pageBox(word: BBox, line: BBox, clockwise: bool) BBox {
    return .{
        .x = line.x +| (if (clockwise) word.y else line.w -| word.y -| word.h),
        .y = line.y +| (if (clockwise) line.h -| word.x -| word.w else word.x),
        .w = word.h,
        .h = word.w,
    };
}

test "quarter turns preserve pixels and invert word bounds at nonzero origins" {
    const a = std.testing.allocator;
    var pixels = [_]u8{ 1, 2, 3, 4, 5, 6 };
    const image: GrayImage = .{ .width = 2, .height = 3, .pixels = &pixels };
    const turned = try counterclockwise(a, image);
    defer turned.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 2, 4, 6, 1, 3, 5 }, turned.pixels);
    std.mem.reverse(u8, turned.pixels);
    try std.testing.expectEqualSlices(u8, &.{ 5, 3, 1, 6, 4, 2 }, turned.pixels);
    const line: BBox = .{ .x = 7, .y = 12, .w = 20, .h = 60 };
    const word: BBox = .{ .x = 9, .y = 2, .w = 21, .h = 15 };
    try std.testing.expectEqual(BBox{ .x = 10, .y = 21, .w = 15, .h = 21 }, pageBox(word, line, false));
    try std.testing.expectEqual(BBox{ .x = 9, .y = 42, .w = 15, .h = 21 }, pageBox(word, line, true));
}

test "distinguish sideways type on either polarity from a narrow mark and stacked letters" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 12, 48, 255);
    defer src.deinit(a);
    for (0..48) |y| src.rowMut(@intCast(y))[5] = 0;
    try std.testing.expect(!isSideways(src));
    for ([_]bool{ false, true }) |side| {
        @memset(src.pixels, 255);
        for (0..4) |i| {
            const start = i * 12 + 1;
            for (start..start + @as(usize, if (side) 6 else 9)) |y| {
                const row = src.rowMut(@intCast(y));
                if (side) @memset(row[1..11], 0) else @memset(row[3..9], 0);
            }
        }
        try std.testing.expectEqual(side, isSideways(src));
        for (src.pixels) |*px| px.* = 255 - px.*;
        try std.testing.expectEqual(side, isSideways(src));
    }
}
