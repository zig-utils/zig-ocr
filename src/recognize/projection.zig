//! Half-coverage horizontal projection in original image coordinates.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;

/// Convert coverage back to the source polarity within the measured range.
pub fn shade(paper: u8, dark: bool, depth: u32) u8 {
    const amount: u8 = @intCast(depth);
    return if (dark) paper - amount else paper + amount;
}

fn ruleRow(src: GrayImage, y: u32, paper: u8, contrast: u32) bool {
    var count: u32 = 0;
    for (src.row(y)) |v| count += @intFromBool(3 * @abs(@as(i16, paper) - v) >= contrast);
    return 4 * count >= 3 * src.width;
}

// A thin horizontal rule at the crop edge joins otherwise separate
// runs. Leave thick bands alone since they may be part of the body.
pub fn bottomRule(src: GrayImage, paper: u8, contrast: u32) u32 {
    const limit = @min(src.height, @max(2, src.height / 6));
    var rows: u32 = 0;
    while (rows < src.height) : (rows += 1) {
        if (!ruleRow(src, src.height - 1 - rows, paper, contrast)) break;
        if (rows == limit) return 0;
    }
    return rows;
}

/// A form rule can have paper below it. Search the lower margin for
/// a continuous band and keep the original pixels above its top edge.
/// A second separated line or thick band is ambiguous.
pub fn aboveRule(src: GrayImage) ?Runs {
    const runs = Runs.init(src) orelse return null;
    const limit = @min(src.height, @max(2, src.height / 5));
    var bottom = src.height;
    var rows: u32 = 0;
    for (0..limit) |i| {
        const y = src.height - 1 - @as(u32, @intCast(i));
        if (!ruleRow(src, y, runs.paper, runs.contrast())) continue;
        if (rows != 0 and bottom != y + 1) return runs;
        bottom = y;
        rows += 1;
    }
    if (rows == 0 or rows > @max(2, src.height / 6) or bottom == 0) return runs;
    if (bottom == src.height - limit and ruleRow(src, bottom - 1, runs.paper, runs.contrast())) return runs;
    // Only discard the rows below a rule when they are clear paper.
    for (bottom + rows..src.height) |y| {
        for (src.row(@intCast(y))) |v| if (runs.ink(v)) return runs;
    }
    var strip = src;
    strip.height = bottom;
    strip.pixels = strip.pixels[0 .. @as(usize, bottom) * src.width];
    return Runs.init(strip);
}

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

    pub fn contrast(self: Runs) u32 {
        return @abs(2 * @as(i32, self.paper) - self.mid);
    }

    pub fn next(self: *Runs) ?Bounds {
        return self.scan(2);
    }

    /// Include partially covered outline pixels at the same threshold
    /// used to find the tight bounding box of an isolated character.
    pub fn nextOutline(self: *Runs) ?Bounds {
        return self.scan(3);
    }

    /// A blurred rim can spread its coverage across several columns.
    /// Its continuity still needs to be verified on the original pixels.
    pub fn nextFringe(self: *Runs) ?Bounds {
        return self.scan(4);
    }

    fn scan(self: *Runs, comptime denominator: u32) ?Bounds {
        var run: Bounds = .{};
        while (self.x < self.src.width) {
            const x = self.x;
            self.x += 1;
            var occupied = false;
            for (0..self.src.height) |y| {
                const pixel = self.src.at(x, @intCast(y));
                if (denominator != 2) {
                    if (denominator * @abs(@as(i16, self.paper) - pixel) < self.contrast()) continue;
                } else if (!self.ink(pixel)) continue;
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

/// Map an inclusive CTC frame interval back through the model padding.
/// The result is a half-open interval on the original column grid.
pub const Columns = struct {
    start: u32,
    end: u32,

    // Frames are relative to the model's selected crop. Translate them
    // before applying the support margin so it can cross the crop edge.
    pub fn project(self: Columns, width: u32, margin: u32, first: u32, last: u32, steps: usize, scaled: u32, pad: u32) ?Columns {
        if (self.start >= self.end or self.end > width) return null;
        const local = columns(self.end - self.start, 0, first, last, steps, scaled, pad) orelse return null;
        return .{ .start = self.start + local.start -| margin, .end = @min(width, self.start + local.end +| margin) };
    }
};

test "a trimmed scan maps model frames to the original stroke columns" {
    const crop = Columns{ .start = 2, .end = 17 };
    try std.testing.expectEqual(Columns{ .start = 7, .end = 12 }, crop.project(19, 1, 10, 11, 23, 60, 16).?);
    try std.testing.expectEqual(Columns{ .start = 1, .end = 18 }, crop.project(19, 1, 4, 18, 23, 60, 16).?);
    try std.testing.expect(crop.project(16, 1, 4, 18, 23, 60, 16) == null);
}

/// Map occupied columns to all intersecting frames in the padded
/// input. The following token owns the frame at stop and any after it.
pub fn frames(width: u32, ink: Bounds, steps: usize, scaled: u32, pad: u32, stop: usize) ?@import("FrameRange.zig") {
    if (ink.start >= ink.end or ink.end > width or scaled == 0 or stop == 0 or stop > steps) return null;
    const stride = @as(u64, width) * (scaled + 2 * @as(u64, pad));
    const offset = @as(u64, width) * pad;
    const start = ((offset + @as(u64, ink.start) * scaled) * steps) / stride;
    if (start >= stop) return null;
    const last = ((offset + @as(u64, ink.end) * scaled) * steps - 1) / stride;
    return .{ .start = @intCast(start), .end = @intCast(@min(last + 1, stop)) };
}

test "leading ink never takes frames from the next token" {
    const sign = Bounds{ .start = 2, .end = 6 };
    const range = frames(20, sign, 15, 40, 10, 5).?;
    try std.testing.expectEqual(@as(usize, 3), range.start);
    try std.testing.expectEqual(@as(usize, 5), range.end);
    try std.testing.expect(frames(20, sign, 15, 40, 10, 3) == null);
    try std.testing.expect(frames(20, .{}, 15, 40, 10, 9) == null);
}

pub fn columns(width: u32, margin: u32, first: u32, last: u32, steps: usize, scaled: u32, pad: u32) ?Columns {
    if (steps == 0 or scaled == 0 or last < first or last >= steps) return null;
    const stride = (@as(u64, scaled) + 2 * @as(u64, pad)) * width;
    const low = first * stride / steps;
    const high = (@as(u64, last) + 1) * stride / steps;
    const offset = @as(u64, pad) * width;
    const start = (low -| offset) / scaled -| margin;
    const end = @min(width, (high -| offset) / scaled + margin + 1);
    if (start >= end) return null;
    return .{ .start = @intCast(start), .end = @intCast(end) };
}

test "frame columns remove padding and clip the stroke margin" {
    try std.testing.expectEqual(Columns{ .start = 5, .end = 10 }, columns(15, 1, 10, 11, 23, 60, 16).?);
    try std.testing.expectEqual(Columns{ .start = 0, .end = 15 }, columns(15, 1, 4, 18, 23, 60, 16).?);
    try std.testing.expect(columns(15, 1, 21, 22, 23, 60, 16) == null);
    try std.testing.expect(columns(15, 1, 7, 6, 23, 60, 16) == null);
}

test "form rules can end above paper but a thick base must survive" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 24, 20, 242);
    defer img.deinit(a);
    for (3..16) |y| @memset(img.rowMut(@intCast(y))[10..14], 20);
    @memset(img.rowMut(17), 40);
    @memset(img.rowMut(18), 40);
    for (0..2) |_| {
        var grid = aboveRule(img).?;
        try std.testing.expectEqual(@as(u32, 17), grid.src.height);
        try std.testing.expectEqual(@as(u32, 16), grid.next().?.bottom);
        try std.testing.expect(grid.next() == null);
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
    @memset(img.rowMut(16), 40);
    @memset(img.rowMut(15), 40);
    try std.testing.expectEqual(img.height, aboveRule(img).?.src.height);
}
