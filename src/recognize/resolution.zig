//! Spatial sampling of grayscale lines whose ink edges occupy very few
//! source pixels. All bounds are in source rows, including detached marks.
const std = @import("std");
const Image = @import("../image/Image.zig");
const GrayImage = Image.GrayImage;
const line_band = @import("line_band.zig");
const BBox = @import("../segment/types.zig").BBox;

pub const Views = [2]line_band.Band;

// At fivefold enlargement one source row spans several network samples.
// Measure the outer antialiased edges, not just the solid cores of stems.
// Compare a one-row paper border with one additional row of uncertainty.
pub fn baseline(a: std.mem.Allocator, src: GrayImage, box: BBox, target: usize) !?Views {
    if (src.height < 4 or src.width < 3 or 5 * src.height > target) return null;
    const band = line_band.center(src, box);
    const img = band.image;
    const lo, const hi = std.mem.minMax(u8, img.pixels);
    if (hi - lo < 32) return null;
    var sum: u64 = 0;
    for (img.pixels) |v| sum += v;
    const mid = (@as(u64, lo) + hi) * img.pixels.len;
    if (2 * sum == mid) return null;
    const paper = if (2 * sum > mid) hi else lo;
    const tolerance = (hi - lo) / 16;
    var top = img.height;
    var end: u32 = 0;
    for (0..img.height) |y| {
        const row: u32 = @intCast(y);
        for (img.row(row)) |v| {
            if (@abs(@as(i16, paper) - v) <= tolerance) continue;
            top = @min(top, row);
            end = row + 1;
            break;
        }
    }
    if (end -| top < 3) return null;
    const ink: line_band.Ink = .{ .top = top, .end = end, .paper = paper };
    return .{
        try ink.withMargin(a, img, band.box, 1) orelse band,
        try ink.withMargin(a, img, band.box, 2) orelse band,
    };
}

test "enlarged baseline keeps detached gray marks and maps only physical rows" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var src = try GrayImage.initFill(a, 15, 10, 255);
    src.rowMut(0)[5] = 231;
    for (2..6) |y| @memset(src.rowMut(@intCast(y))[3..8], 0);
    const box: BBox = .{ .x = 7, .y = 11, .w = 30, .h = 20 };
    try std.testing.expect(try baseline(a, src, box, 49) == null);
    for ([_]u8{ 231, 24 }) |mark| {
        const views = (try baseline(a, src, box, 50)).?;
        for (views, 1..) |view, m| {
            try std.testing.expectEqual(6 + 2 * m, view.image.height);
            try std.testing.expectEqual(mark, view.image.row(@intCast(m))[5]);
            try std.testing.expectEqual(2 * (6 + m), view.box.h);
            try std.testing.expectEqual(box.y, view.box.y);
            try std.testing.expectEqual(box.w, view.box.w);
        }
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
}
