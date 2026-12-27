//! Separate horizontal form rules from the strokes used to scale a text line.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;

const Ink = struct {
    mid: u16,
    paper: u8,

    fn contains(self: Ink, px: u8) bool {
        return if (2 * @as(u16, self.paper) > self.mid)
            2 * @as(u16, px) < self.mid
        else
            2 * @as(u16, px) > self.mid;
    }
};

const Row = struct {
    count: u32 = 0,
    longest: u32 = 0,
    runs: u32 = 0,

    fn measure(pixels: []const u8, ink: Ink) Row {
        var result: Row = .{};
        var run: u32 = 0;
        for (pixels) |px| {
            if (!ink.contains(px)) {
                run = 0;
                continue;
            }
            result.runs += @intFromBool(run == 0);
            run += 1;
            result.count += 1;
            result.longest = @max(result.longest, run);
        }
        return result;
    }
};

const Edge = enum {
    top,
    bottom,

    fn y(self: Edge, height: u32, offset: u32) u32 {
        return if (self == .top) offset else height - 1 - offset;
    }
};

const Rule = struct {
    depth: u32 = 0,
    touches: bool = false,

    fn detect(src: GrayImage, ink: Ink, edge: Edge) Rule {
        // Look for a thin, nearly continuous line close to the edge.
        // Text can interrupt the rule where the strokes meet.
        var first = src.height;
        var end: u32 = 0;
        var longest: u32 = 0;
        for (0..src.height / 5) |i| {
            const offset: u32 = @intCast(i);
            const row = Row.measure(src.row(edge.y(src.height, offset)), ink);
            if (4 * row.count < 3 * src.width) continue;
            first = @min(first, offset);
            end = offset + 1;
            longest = @max(longest, row.longest);
        }
        if (end == 0 or first > src.height / 8 or end - first > @max(2, src.height / 8) or
            2 * longest < src.width) return .{};
        // cropLine already discounts a solid border on the outermost row.
        if (end == 1 and longest == src.width) return .{};

        var span: u32 = 0;
        for (0..src.width) |x| {
            for (0..end) |i| {
                if (ink.contains(src.row(edge.y(src.height, @intCast(i)))[x])) {
                    span += 1;
                    break;
                }
            }
        }
        if (5 * span < 4 * src.width) return .{};

        // A dense serif can look like a border. Require the projection
        // to fall off sharply on its inward side.
        var least = src.width;
        for (end..end + 3) |i| {
            const row = src.row(edge.y(src.height, @intCast(i)));
            least = @min(least, Row.measure(row, ink).count);
        }
        if (4 * least > src.width) return .{};
        return .{ .depth = end, .touches = 8 * least > src.width };
    }

    fn clear(self: Rule, dst: *GrayImage, ink: Ink, edge: Edge) void {
        if (self.depth == 0) return;
        for (0..self.depth) |i| @memset(dst.rowMut(edge.y(dst.height, @intCast(i))), ink.paper);
        if (!self.touches) return;
        // Retain the end of a vertical stem only where it continues
        // through both neighboring rows, in either paper polarity.
        const last = dst.rowMut(edge.y(dst.height, self.depth - 1));
        const near = dst.row(edge.y(dst.height, self.depth));
        const next = dst.row(edge.y(dst.height, self.depth + 1));
        for (last, near, next) |*out, a, b| {
            out.* = if (2 * @as(u16, ink.paper) > ink.mid) @max(a, b) else @min(a, b);
        }
    }
};

pub fn separate(a: std.mem.Allocator, src: GrayImage) !?GrayImage {
    if (src.height < 12 or 2 * src.width < 3 * src.height) return null;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    if (hi - lo < 8) return null;
    var ink: Ink = .{ .mid = @as(u16, lo) + hi, .paper = hi };
    var dark: usize = 0;
    for (src.pixels) |px| dark += @intFromBool(ink.contains(px));
    if (2 * dark > src.pixels.len) ink.paper = lo;
    if (5 * @min(dark, src.pixels.len - dark) > 2 * src.pixels.len) return null;
    const top = Rule.detect(src, ink, .top);
    const bottom = Rule.detect(src, ink, .bottom);
    if (top.depth + bottom.depth == 0) return null;

    // Require a separate text body. Preserve lone dashes and rules.
    var peak: u32 = 0;
    var body: u32 = 0;
    for (top.depth..src.height - bottom.depth) |y| {
        const row = Row.measure(src.row(@intCast(y)), ink);
        peak = @max(peak, row.runs);
        body += @intFromBool(row.runs >= 2);
    }
    if (peak < 3 or body < src.height / 4) return null;
    var out = try src.clone(a);
    top.clear(&out, ink, .top);
    bottom.clear(&out, ink, .bottom);
    return out;
}

test "interior rules leave aligned stem ends and preserve the input on either polarity" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 48, 20, 255);
    defer src.deinit(a);
    for (3..18) |y| {
        for (0..5) |i| @memset(src.rowMut(@intCast(y))[4 + 8 * i ..][0..2], 0);
    }
    @memset(src.rowMut(18), 0);
    @memset(src.rowMut(1), 0);
    for ([_]u8{ 255, 0 }) |paper| {
        const clean = (try separate(a, src)).?;
        defer clean.deinit(a);
        try std.testing.expect(std.mem.allEqual(u8, clean.row(1), paper));
        try std.testing.expectEqualSlices(u8, src.row(17), clean.row(18));
        try std.testing.expectEqualSlices(u8, src.row(9), clean.row(9));
        try std.testing.expect(std.mem.allEqual(u8, src.row(18), 255 - paper));
        for (src.pixels) |*px| px.* = 255 - px.*;
    }
}

test "a lone rule and dense disconnected serifs are not form borders" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 48, 20, 255);
    defer src.deinit(a);
    @memset(src.rowMut(18), 0);
    try std.testing.expect(try separate(a, src) == null);
    @memset(src.rowMut(18), 255);
    for (0..6) |i| {
        @memset(src.rowMut(18)[8 * i ..][0..7], 0);
        for (4..18) |y| src.rowMut(@intCast(y))[8 * i] = 0;
    }
    try std.testing.expect(try separate(a, src) == null);
}
