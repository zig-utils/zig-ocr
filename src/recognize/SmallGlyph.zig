//! Stroke evidence on the original sampling grid of small print.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const projection = @import("projection.zig");
const SmallGlyph = @This();

src: GrayImage,
paper: u8,
range: i32,

pub fn init(src: GrayImage) ?SmallGlyph {
    if (src.width < 5 or src.height < 7 or src.height > 20) return null;
    const runs = projection.Runs.init(src) orelse return null;
    return .{ .src = src, .paper = runs.paper, .range = @intCast(@abs(2 * @as(i32, runs.paper) - runs.mid)) };
}

fn ink(self: SmallGlyph, x: u32, y: u32) i32 {
    return @abs(@as(i16, self.paper) - self.src.at(x, y));
}

// A descender reaching the image boundary lacks a paper sample below
// its hook. Reject horizontal rules and isolated speckles at the edge.
pub fn touchesBottom(self: SmallGlyph, cols: projection.Columns) bool {
    const y = self.src.height - 1;
    var x = cols.start;
    while (x < cols.end) : (x += 1) {
        if (3 * self.ink(x, y) < self.range or
            2 * @max(self.ink(x -| 1, y - 1), self.ink(x, y - 1), self.ink(@min(x + 1, self.src.width - 1), y - 1)) < self.range) continue;
        var left = x;
        while (left > 0 and 3 * self.ink(left - 1, y) >= self.range) left -= 1;
        var right = x + 1;
        while (right < self.src.width and 3 * self.ink(right, y) >= self.range) right += 1;
        return 2 * (right - left) <= self.src.height;
    }
    return false;
}

test "a supported descender touches only its own span in either polarity" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 12, 8, 240);
    defer img.deinit(a);
    img.set(2, 6, 20);
    img.set(3, 7, 125);
    img.set(9, 7, 20);
    const cols = projection.Columns{ .start = 1, .end = 5 };
    for (0..2) |_| {
        const glyph = init(img).?;
        try std.testing.expect(glyph.touchesBottom(cols));
        try std.testing.expect(!glyph.touchesBottom(.{ .start = 6, .end = 10 }));
        for (img.pixels) |*px| px.* = 255 - px.*;
    }
    @memset(img.pixels[84..], 20);
    try std.testing.expect(!init(img).?.touchesBottom(cols));
}
