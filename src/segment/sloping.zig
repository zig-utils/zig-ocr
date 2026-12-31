//! Parallel line edges measured by the local projection splitter.
//! Coordinates refer to pixel edges, clockwise from the top left.
const std = @import("std");
const Point = @import("../preprocess/dewarp.zig").Point;
const BBox = @import("types.zig").BBox;
const GrayImage = @import("../image/Image.zig").GrayImage;

fn edge(p: []const Point, x: f32) f32 {
    return p[0].y + (x - p[0].x) * ((p[1].y - p[0].y) / (p[1].x - p[0].x));
}

pub fn stripHeight(p: []const Point) u32 {
    return @intFromFloat(@round(p[3].y - p[0].y));
}

// First pixel center on or below the top edge. Keep the signed
// coordinate until both ends of the strip have been calculated.
pub fn firstRow(p: []const Point, x: u32) i64 {
    return @intFromFloat(@ceil(edge(p, @as(f32, @floatFromInt(x)) + 0.5) - 0.5));
}

pub fn bounds(p: []const Point, box: *BBox, height: u32) void {
    const left = edge(p, @floatFromInt(box.x));
    const right = edge(p, @floatFromInt(box.x + box.w));
    const top = @floor(@min(left, right));
    const stop = @ceil(@max(left, right) + (p[3].y - p[0].y));
    box.y = @intFromFloat(std.math.clamp(top, 0, @as(f32, @floatFromInt(height - 1))));
    box.h = @max(1, @as(u32, @intFromFloat(std.math.clamp(stop, 0, @as(f32, @floatFromInt(height))))) -| box.y);
}

// Tightening, padding and splitting marginalia can all change x.
pub fn fit(p: []Point, box: *BBox, height: u32) void {
    const h = p[3].y - p[0].y;
    const x0: f32 = @floatFromInt(box.x);
    const x1: f32 = @floatFromInt(box.x + box.w);
    const limit = @max(0, @as(f32, @floatFromInt(height)) - h);
    const y0 = std.math.clamp(edge(p, x0), 0, limit);
    const y1 = std.math.clamp(edge(p, x1), 0, limit);
    p[0] = .{ .x = x0, .y = y0 };
    p[1] = .{ .x = x1, .y = y1 };
    p[2] = .{ .x = x1, .y = y1 + h };
    p[3] = .{ .x = x0, .y = y0 + h };
    bounds(p, box, height);
}

// Shear vertically so the decoder's x coordinates stay in source
// pixels. A single interpolation per sample avoids a second resize.
pub fn crop(a: std.mem.Allocator, img: GrayImage, p: []const Point, b: BBox) !GrayImage {
    const h = stripHeight(p);
    var out = try GrayImage.init(a, b.w, h);
    for (0..b.w) |dx| {
        const x = b.x + @as(u32, @intCast(dx));
        const y = edge(p, @as(f32, @floatFromInt(x)) + 0.5);
        const top: u32 = @intFromFloat(@floor(@max(0, y)));
        const t = y - @floor(y);
        for (0..h) |dy| {
            const sy = @min(img.height - 1, top + @as(u32, @intCast(dy)));
            const v: f32 = @floatFromInt(img.at(x, sy));
            const w: f32 = @floatFromInt(img.at(x, @min(sy + 1, img.height - 1)));
            out.set(@intCast(dx), @intCast(dy), @intFromFloat(@round(v + t * (w - v))));
        }
    }
    return out;
}

test "pixel centers sample the sloping strip and word boxes enclose their own span" {
    const a = std.testing.allocator;
    var img = try GrayImage.init(a, 10, 10);
    defer img.deinit(a);
    for (0..10) |y| for (0..10) |x| {
        img.set(@intCast(x), @intCast(y), @intCast(20 * y + x));
    };
    // A half-pixel displacement per column. The first sample at x=2.5
    // should interpolate rows 2 and 3 with a weight of one quarter.
    var p = [_]Point{ .{ .x = 0, .y = 1 }, .{ .x = 8, .y = 5 }, .{ .x = 8, .y = 8 }, .{ .x = 0, .y = 4 } };
    var box = BBox{ .x = 2, .y = 0, .w = 6, .h = 10 };
    fit(&p, &box, img.height);
    try std.testing.expectEqual(2, box.y);
    try std.testing.expectEqual(6, box.h);
    const strip = try crop(a, img, &p, box);
    defer strip.deinit(a);
    try std.testing.expectEqual(3, strip.height);
    for (0..3) |y| for (0..6) |x| {
        try std.testing.expectEqual(47 + 11 * x + 20 * y, strip.at(@intCast(x), @intCast(y)));
    };
    var word = BBox{ .x = 4, .w = 2, .y = 0, .h = 10 };
    bounds(&p, &word, img.height);
    try std.testing.expectEqual(3, word.y);
    try std.testing.expectEqual(4, word.h);
}
