//! A blurred dot and stem can share a single scan row. Measure the
//! valley on the source grid before the line is enlarged for inference.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;

pub const Views = struct {
    light: GrayImage,
    medium: GrayImage,

    pub fn deinit(self: Views, a: std.mem.Allocator) void {
        self.light.deinit(a);
        self.medium.deinit(a);
    }
};

pub const Stem = enum { flared, straight };

const Patch = struct {
    image: GrayImage,
    paper: u8,
    range: u32,

    fn ink(self: Patch, x: u32, y: u32) u32 {
        return @abs(@as(i16, self.paper) - self.image.row(y)[x]);
    }

    fn mass(self: Patch, x: u32, y: u32) u32 {
        return self.ink(x - 1, y) + self.ink(x, y) + self.ink(x + 1, y);
    }

    fn left(self: Patch, x: u32, y: u32) u32 {
        return self.ink(x - 2, y) + self.ink(x - 1, y);
    }

    fn valley(self: Patch, x: u32, y: u32, kind: Stem) bool {
        const r = self.range;
        const peak = self.ink(x, y - 1);
        if (2 * peak < r or 2 * self.ink(x, y + 1) < r) return false;
        // The top peak is compact, with paper on both sides. Count a
        // plateau only once, at its rightmost column.
        const l = self.ink(x - 1, y - 1);
        const right = self.ink(x + 1, y - 1);
        if (l > peak or right >= peak or 4 * @max(l, right) < r) return false;
        for (y - 2..y) |row| {
            if (3 * @max(self.ink(x - 2, @intCast(row)), self.ink(x + 2, @intCast(row))) > r) return false;
        }
        if (y >= 3 and 2 * self.strongest(x, y - 3) >= r) return false;
        if (3 * @min(self.strongest(x, y + 2), self.strongest(x, y + 3)) < r) return false;

        const trough = self.mass(x, y);
        const dot = self.mass(x, y - 1);
        const stem = self.mass(x, y + 1);
        const shoulder = @min(dot, stem);
        if (trough == 0 or 5 * trough > 4 * shoulder or 4 * (shoulder - trough) < r) return false;
        // A continuous ascender often has a serif at its very top. A
        // dotted serif stem flares below the valley, then narrows again.
        const flare = self.left(x, y + 1);
        if (3 * flare >= 3 * @max(self.left(x, y - 1), self.left(x, y)) + r and
            4 * flare >= 4 * self.left(x, y + 2) + r) return kind == .flared;
        if (kind != .straight) return false;

        // A dark crossbar on both sides of the stroke is part of
        // the letter, even if the ascender above it has a weak row.
        if (3 * @min(self.ink(x - 1, y + 1), self.ink(x + 1, y + 1)) >= 2 * r) return false;

        // An unflared stem must recover on its own axis. A drop only
        // at the edges is consistent with the end of a top serif, as
        // is a cap substantially broader than the stroke underneath.
        const center = self.ink(x, y);
        return 4 * stem >= 3 * dot and 3 * center <= 2 * r and
            4 * center <= 3 * @min(peak, self.ink(x, y + 1));
    }

    fn strongest(self: Patch, x: u32, y: u32) u32 {
        return @max(self.ink(x - 1, y), self.ink(x, y), self.ink(x + 1, y));
    }
};

pub fn measure(a: std.mem.Allocator, src: GrayImage, kind: Stem) !?Views {
    if (src.height < 7 or src.width < src.height or src.width > 12 * src.height) return null;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    if (hi - lo < 64) return null;
    var sum: u64 = 0;
    for (src.pixels) |v| sum += v;
    const paper = if (2 * sum > (@as(u64, lo) + hi) * src.pixels.len) hi else lo;
    const patch = Patch{ .image = src, .paper = paper, .range = hi - lo };
    var views: ?Views = null;
    for (2..src.height / 2 + 1) |row| {
        const y: u32 = @intCast(row);
        for (2..src.width - 2) |col| {
            const x: u32 = @intCast(col);
            if (!patch.valley(x, y, kind)) continue;
            if (views == null) {
                const light = try src.clone(a);
                errdefer light.deinit(a);
                views = .{ .light = light, .medium = try src.clone(a) };
            }
            for (x - 1..x + 2) |i| {
                const ink = patch.ink(@intCast(i), y);
                const light: u8 = @intCast((3 * ink + 2) / 4);
                const medium: u8 = @intCast((ink + 1) / 2);
                views.?.light.rowMut(y)[i] = if (paper == hi) hi - light else lo + light;
                views.?.medium.rowMut(y)[i] = if (paper == hi) hi - medium else lo + medium;
            }
        }
    }
    return views;
}

test "partial separation attenuates only a measured valley above a flared stem" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 14, 10, 240);
    defer img.deinit(a);
    for (2..8) |y| img.rowMut(@intCast(y))[6] = 40;
    img.rowMut(2)[7] = 90;
    img.rowMut(3)[6] = 120;
    try std.testing.expect(try measure(a, img, .flared) == null);
    img.rowMut(4)[5] = 50;
    for (0..2) |i| {
        const views = (try measure(a, img, .flared)).?;
        defer views.deinit(a);
        for (img.pixels, views.light.pixels, views.medium.pixels, 0..) |v, p, q, idx| {
            if (idx == 3 * img.width + 6) {
                try std.testing.expectEqual(@as(u8, if (i == 0) 150 else 105), p);
                try std.testing.expectEqual(@as(u8, if (i == 0) 180 else 75), q);
            } else {
                try std.testing.expectEqual(v, p);
                try std.testing.expectEqual(v, q);
            }
        }
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
    img.rowMut(3)[6] = 240;
    try std.testing.expect(try measure(a, img, .flared) == null);
    img.rowMut(3)[6] = 120;
    img.rowMut(2)[8] = 40;
    try std.testing.expect(try measure(a, img, .flared) == null);
}

test "unflared stems require a central trough and a compact top" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 12, 10, 240);
    defer img.deinit(a);
    for (2..9) |y| img.rowMut(@intCast(y))[5] = 40;
    img.rowMut(2)[6] = 180;
    img.rowMut(3)[5] = 135;
    for (0..2) |_| {
        const views = (try measure(a, img, .straight)).?;
        defer views.deinit(a);
        try std.testing.expect(views.light.row(3)[5] != img.row(3)[5]);
        try std.testing.expectEqual(img.row(4)[5], views.medium.row(4)[5]);
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
    img.rowMut(4)[4] = 60;
    img.rowMut(4)[6] = 60;
    try std.testing.expect(try measure(a, img, .straight) == null);
    img.rowMut(4)[4] = 240;
    img.rowMut(4)[6] = 240;
    // A wide cap can produce the same trough above an ascender.
    img.rowMut(2)[4] = 130;
    try std.testing.expect(try measure(a, img, .straight) == null);
    // The stem is continuous even though the stroke edges thin out.
    img.rowMut(2)[4] = 240;
    img.rowMut(4)[6] = 180;
    img.rowMut(3)[5] = 40;
    try std.testing.expect(try measure(a, img, .straight) == null);
}
