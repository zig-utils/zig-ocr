//! Resample only the columns of a detached glyph. Its neighbors keep
//! their full source resolution and their original paper margins.
const std = @import("std");
const Image = @import("../image/Image.zig");
const GrayImage = Image.GrayImage;
const Strip = @This();

glyph: @import("projection.zig").Bounds,
widths: [2]u32,

pub fn sample(self: Strip, a: std.mem.Allocator, src: GrayImage, full: bool) !GrayImage {
    const g = self.glyph;
    const width = self.widths[@intFromBool(full)];
    const size = src.width - (g.end - g.start) + width;
    _ = try Image.validateDimensions(size, src.height);
    const strip = try src.crop(a, g.start, 0, g.end - g.start, src.height);
    defer strip.deinit(a);
    const expanded = try strip.resizeLanczos3(a, width, src.height);
    defer expanded.deinit(a);
    var out = try GrayImage.init(a, size, src.height);
    for (0..src.height) |row| {
        const y: u32 = @intCast(row);
        const dst = out.rowMut(y);
        @memcpy(dst[0..g.start], src.row(y)[0..g.start]);
        @memcpy(dst[g.start..][0..width], expanded.row(y));
        @memcpy(dst[g.start + width ..], src.row(y)[g.end..]);
    }
    return out;
}

pub fn boundaries(self: Strip, a: std.mem.Allocator, size: u32) ![]const u32 {
    const g = self.glyph;
    const width = self.widths[1];
    const map = try a.alloc(u32, size + 1);
    for (map, 0..) |*v, i| {
        const x: u32 = @intCast(i);
        v.* = if (x <= g.start) x else if (x >= g.start + width)
            g.end + (x - g.start - width)
        else
            g.start + ((x - g.start) * (g.end - g.start) + width / 2) / width;
    }
    return map;
}
