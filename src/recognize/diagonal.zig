//! Optical normalization for an isolated oval crossed by a diagonal.
//! A slash can merge with the rim in small print, closing just one of
//! the two counters. Check both counters before using half-turn symmetry.
const std = @import("std");
const Image = @import("../image/Image.zig");
const GrayImage = Image.GrayImage;
const BBox = @import("../segment/types.zig").BBox;

const Core = struct {
    src: GrayImage,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    paper: u8,
    range: u32,

    fn ink(self: Core, x: u32, y: u32) u32 {
        return @abs(@as(i16, self.paper) - self.src.row(self.y + y)[self.x + x]);
    }

    fn balanced(self: Core) bool {
        const w = self.w;
        const h = self.h;
        const r = self.range;
        var difference: u64 = 0;
        for (0..h) |i| {
            const y: u32 = @intCast(i);
            for (0..w) |j| {
                const x: u32 = @intCast(j);
                difference += @abs(@as(i64, self.ink(x, y)) - self.ink(w - 1 - x, h - 1 - y));
            }
        }
        if (4 * difference > @as(u64, w) * h * r) return false;

        // Opposing sides must persist through the middle half of the
        // symbol. An open diagonal can otherwise look just as symmetric.
        for ([_]bool{ false, true }) |flip| {
            var side: u64 = 0;
            for (h / 4..h - h / 4) |i| {
                var peak: u32 = 0;
                for (0..w / 4) |j| {
                    const x: u32 = @intCast(j);
                    peak = @max(peak, self.ink(if (flip) w - 1 - x else x, @intCast(i)));
                }
                side += peak;
            }
            if (side * 2 < r * (h - 2 * (h / 4))) return false;
            var rim: u64 = 0;
            for (w / 3..w - w / 3) |i| {
                var peak: u32 = 0;
                for (0..h / 4) |j| {
                    const y: u32 = @intCast(j);
                    peak = @max(peak, self.ink(@intCast(i), if (flip) h - 1 - y else y));
                }
                rim += peak;
            }
            if (rim * 4 < r * (w - 2 * (w / 3))) return false;

            // In the upper half, the open counter is to the left of
            // the slash. A half turn must reproduce that distribution.
            var counter: u64 = 0;
            var stroke: u64 = 0;
            for (h / 4..h / 2) |i| {
                const y: u32 = @intCast(i);
                for (w / 4..w / 2) |j| {
                    const x: u32 = @intCast(j);
                    counter += if (flip) self.ink(w - 1 - x, h - 1 - y) else self.ink(x, y);
                    stroke += if (flip) self.ink(x, h - 1 - y) else self.ink(w - 1 - x, y);
                }
            }
            const area = @as(u64, r) * (h / 2 - h / 4) * (w / 2 - w / 4);
            if (3 * counter > area or 10 * stroke <= 10 * counter + area) return false;
        }
        return true;
    }
};

pub const View = struct { image: GrayImage, box: BBox };

pub fn normalize(a: std.mem.Allocator, src: GrayImage, box: BBox) !?View {
    if (src.width < 6 or src.height < 8 or src.height > 48 or src.width > 2 * src.height) return null;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    const range = hi - lo;
    if (range < 64) return null;
    var sum: u64 = 0;
    for (src.pixels) |v| sum += v;
    const paper = if (2 * sum > (@as(u64, lo) + hi) * src.pixels.len) hi else lo;
    var left = src.width;
    var right: u32 = 0;
    var top = src.height;
    var end: u32 = 0;
    for (0..src.height) |y| {
        for (src.row(@intCast(y)), 0..) |v, x| {
            if (3 * @abs(@as(i16, paper) - v) < range) continue;
            top = @min(top, @as(u32, @intCast(y)));
            end = @intCast(y + 1);
            left = @min(left, @as(u32, @intCast(x)));
            right = @max(right, @as(u32, @intCast(x + 1)));
        }
    }
    const w = right -| left;
    const h = end -| top;
    if (h < 8 or w < 6 or w > h or 2 * w < h) return null;
    const core = Core{ .src = src, .x = left, .y = top, .w = w, .h = h, .paper = paper, .range = range };
    if (!core.balanced()) return null;
    const balanced = try GrayImage.init(a, w, h);
    defer balanced.deinit(a);
    for (balanced.pixels, 0..) |*pixel, i| {
        const x: u32 = @intCast(i % w);
        const y: u32 = @intCast(i / w);
        pixel.* = @intCast(255 - (core.ink(x, y) + core.ink(w - 1 - x, h - 1 - y)) / 2);
    }
    // Sample a narrow pitch while retaining the original vertical
    // resolution. Carry the measured ink bounds through to projection.
    const x0 = @as(u64, left) * box.w / src.width;
    const x1 = (@as(u64, right) * box.w + src.width - 1) / src.width;
    var mapped = box;
    mapped.x +|= @intCast(x0);
    mapped.w = @intCast(x1 - x0);
    return .{ .image = try balanced.resizeLanczos3(a, (2 * h + 2) / 5, h), .box = mapped };
}

test "a diagonal needs two counters and a rim, in either polarity" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 18, 18, 242);
    defer src.deinit(a);
    const box = BBox{ .x = 51, .y = 17, .w = 36, .h = 36 };
    for (0..14) |y| {
        const row = src.rowMut(@intCast(y + 2))[3..15];
        row[11 - (y * 12 / 14)] = 12;
        row[11 - ((y * 11 + 6) / 13)] = 12;
    }
    try std.testing.expect(try normalize(a, src, box) == null);
    for (0..14) |y| {
        const row = src.rowMut(@intCast(y + 2))[3..15];
        if (y == 0 or y == 13) @memset(row, 12);
        row[0] = 12;
        row[11] = 12;
    }
    for (0..2) |_| {
        const view = (try normalize(a, src, box)).?;
        defer view.image.deinit(a);
        try std.testing.expectEqual(@as(u32, 57), view.box.x);
        try std.testing.expectEqual(@as(u32, 24), view.box.w);
        try std.testing.expectEqual(@as(u32, 14), view.image.height);
        for (src.pixels) |*p| p.* = 255 - p.*;
    }
    for (3..15) |y| @memset(src.rowMut(@intCast(y))[4..14], 242);
    try std.testing.expect(try normalize(a, src, box) == null);
}
