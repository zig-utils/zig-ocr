//! Half-coverage horizontal projection in original image coordinates.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;

pub const Bounds = struct {
    start: u32 = std.math.maxInt(u32),
    end: u32 = 0,
    top: u32 = std.math.maxInt(u32),
    bottom: u32 = 0,

    pub fn add(self: *Bounds, other: Bounds) void {
        self.start = @min(self.start, other.start);
        self.end = @max(self.end, other.end);
        self.top = @min(self.top, other.top);
        self.bottom = @max(self.bottom, other.bottom);
    }

    pub fn height(self: Bounds) u32 {
        return self.bottom -| self.top;
    }
};

/// Each run spans occupied columns up to the first paper column.
/// The sign of the contrast is independent of the model input polarity.
pub const Runs = struct {
    src: GrayImage,
    mid: u16,
    dark: bool,
    paper: u8,
    x: u32 = 0,

    pub fn init(src: GrayImage) ?Runs {
        const lo, const hi = std.mem.minMax(u8, src.pixels);
        if (hi - lo < 48) return null;
        var sum: u64 = 0;
        for (src.pixels) |v| sum += v;
        const mid = @as(u16, hi) + lo;
        const dark = sum * 2 > @as(u64, mid) * src.pixels.len;
        return .{ .src = src, .mid = mid, .dark = dark, .paper = if (dark) hi else lo };
    }

    pub fn ink(self: Runs, pixel: u8) bool {
        const v = 2 * @as(u16, pixel);
        return if (self.dark) v < self.mid else v > self.mid;
    }

    pub fn next(self: *Runs) ?Bounds {
        var run: Bounds = .{};
        while (self.x < self.src.width) {
            const x = self.x;
            self.x += 1;
            var occupied = false;
            for (0..self.src.height) |y| {
                if (!self.ink(self.src.row(@intCast(y))[x])) continue;
                occupied = true;
                run.start = @min(run.start, x);
                run.end = x + 1;
                run.top = @min(run.top, @as(u32, @intCast(y)));
                run.bottom = @max(run.bottom, @as(u32, @intCast(y + 1)));
            }
            if (!occupied and run.end != 0) break;
        }
        return if (run.end == 0) null else run;
    }
};

test "a half-coverage gap separates runs including a final edge pixel" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 5, 3, 240);
    defer img.deinit(a);
    img.rowMut(0)[1] = 20;
    img.rowMut(2)[2] = 75;
    img.rowMut(0)[3] = 130;
    img.rowMut(1)[4] = 20;
    for (0..2) |_| {
        var runs = Runs.init(img).?;
        try std.testing.expectEqual(Bounds{ .start = 1, .end = 3, .top = 0, .bottom = 3 }, runs.next().?);
        try std.testing.expectEqual(Bounds{ .start = 4, .end = 5, .top = 1, .bottom = 2 }, runs.next().?);
        try std.testing.expect(runs.next() == null);
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
}
