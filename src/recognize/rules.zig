//! Separate horizontal form rules from the strokes used to scale a text line.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;

// The larger intensity cluster can be ink in a tight crop of bold type.
// Trust the margin when each side independently lies on the same side of
// the intensity midpoint. A table rule can make the sides disagree.
pub fn edgePaper(src: GrayImage, lo: u8, hi: u8) ?u8 {
    var sides: [4]i64 = @splat(0);
    const mid = @as(i64, lo) + hi;
    for (src.row(0), src.row(src.height - 1)) |top, bottom| {
        sides[0] += 2 * @as(i64, top) - mid;
        sides[1] += 2 * @as(i64, bottom) - mid;
    }
    for (0..src.height) |y| {
        const row = src.row(@intCast(y));
        sides[2] += 2 * @as(i64, row[0]) - mid;
        sides[3] += 2 * @as(i64, row[src.width - 1]) - mid;
    }
    if (std.mem.min(i64, &sides) > 0) return hi;
    if (std.mem.max(i64, &sides) < 0) return lo;
    return null;
}

const Ink = struct {
    mid: u16,
    paper: u8,

    fn quarter(self: Ink) Ink {
        return .{ .paper = self.paper, .mid = (self.mid + 2 * @as(u16, self.paper)) / 2 };
    }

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

const Mode = enum { isolated, full_width, clipped };

const Rule = struct {
    depth: u32 = 0,
    touches: bool = false,

    fn detect(src: GrayImage, ink: Ink, edge: Edge, mode: Mode) Rule {
        if (mode == .clipped) {
            // When a crop cuts through a rule, the last scanline may
            // have only fractional ink coverage. Require one continuous
            // run at quarter contrast, almost spanning the strip, with
            // evidence of paper immediately inside it. A fully saturated
            // border is already handled by the full-width pass.
            const pixels = src.row(edge.y(src.height, 0));
            const row = Row.measure(pixels, ink.quarter());
            if (row.runs != 1 or 8 * row.count < 7 * src.width) return .{};
            if (Row.measure(pixels, ink).count == src.width) return .{};
            const inside = Row.measure(src.row(edge.y(src.height, 1)), ink);
            if (4 * inside.count >= 3 * src.width) return .{};
            return .{ .depth = 1, .touches = true };
        }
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
        if (mode == .full_width) {
            // A border that spans every column can touch bold type without
            // leaving the clear separator required by the isolated pass.
            if (longest != src.width) return .{};
            var sparse = false;
            for (end..end + 3) |i| {
                const row = Row.measure(src.row(edge.y(src.height, @intCast(i))), ink);
                if (4 * row.count < 3 * src.width) sparse = true;
            }
            if (!sparse) return .{};
            return .{ .depth = end, .touches = true };
        }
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

pub const Margin = struct {
    image: GrayImage,
    separated: bool,
};

// A scan cut through a table border can leave a single row of
// incomplete, disconnected samples. At small print sizes that row
// shifts the baseline even when none of it reaches half contrast.
pub fn separateMargin(a: std.mem.Allocator, src: GrayImage, mode: enum { baseline, signed }) !?Margin {
    const w = src.width;
    const h = src.height;
    if (h < 8 or w < h) return null;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    const range: u16 = hi - lo;
    if (range < 64) return null;
    var sum: u64 = 0;
    for (src.pixels) |px| sum += px;
    const paper: i16 = if (2 * sum > (@as(u64, hi) + lo) * src.pixels.len) hi else lo;

    if (mode == .baseline) {
        const top = projectedDepth(src, .top, paper, range);
        const bottom = projectedDepth(src, .bottom, paper, range);
        if (top + bottom != 0) {
            var clean = try src.clone(a);
            @memset(clean.pixels[0 .. top * w], @intCast(paper));
            @memset(clean.pixels[(h - bottom) * w ..], @intCast(paper));
            return .{ .image = clean, .separated = false };
        }
        // A single row needs more horizontal evidence than a rule
        // supported by multiple rows.
        if (w < 4 * h) return null;
    }

    // A single clipped edge is distinct from text boxed on both sides.
    var boundary: ?Edge = null;
    for ([_]Edge{ .top, .bottom }) |edge| {
        const outer = src.row(edge.y(h, 0));
        var covered: usize = 0;
        for (outer) |px| covered += @intFromBool(8 * @abs(paper - px) >= range);
        if (4 * covered < 3 * w) continue;
        if (boundary != null) return null;
        boundary = edge;
    }
    const edge = boundary orelse return null;
    const y = edge.y(h, 0);
    var outer_mass: usize = 0;
    var inner_mass: usize = 0;
    var near: usize = 0;
    var next: usize = 0;
    for (src.row(y), src.row(edge.y(h, 1)), src.row(edge.y(h, 2))) |x, u, v| {
        outer_mass += @abs(paper - x);
        inner_mass += @abs(paper - u);
        near += @intFromBool(2 * @abs(paper - u) >= range);
        next += @intFromBool(2 * @abs(paper - v) >= range);
    }
    if (8 * near >= w or 2 * inner_mass >= outer_mass) return null;

    if (!hasBody(src, edge, 1, paper, range)) return null;
    var clean = try src.clone(a);
    @memset(clean.rowMut(y), @intCast(paper));
    return .{ .image = clean, .separated = 8 * next < w };
}

fn hasBody(src: GrayImage, edge: Edge, start: u32, paper: i16, range: u16) bool {
    const h = src.height;
    // Require repeated stroke edges inside the strip. An isolated rule
    // or a single flat mark does not establish a separate writing body.
    var body: usize = 0;
    for (start..h) |offset| {
        const row = src.row(edge.y(h, @intCast(offset)));
        var last = 2 * @abs(paper - row[0]) >= range;
        var transitions: usize = 0;
        for (row[1..]) |px| {
            const ink = 2 * @abs(paper - px) >= range;
            transitions += @intFromBool(ink != last);
            last = ink;
            if (transitions >= 3) break;
        }
        body += @intFromBool(transitions >= 3);
    }
    return 4 * body >= h;
}

// A slightly slanted line distributes its ink between adjacent rows.
// Measure their combined horizontal coverage before deciding whether
// the rows are part of a glyph. Require a gap on the text side.
fn projectedDepth(src: GrayImage, edge: Edge, paper: i16, range: u16) u32 {
    const w = src.width;
    const h = src.height;
    if (w < 2 * h) return 0;
    var dense: u32 = 0;
    var partial = false;
    var peak: u32 = 0;
    for (0..h / 4) |offset| {
        const end: u32 = @intCast(offset + 1);
        var count: u32 = 0;
        for (src.row(edge.y(h, end - 1))) |v| count += @intFromBool(2 * @abs(paper - v) >= range);
        if (4 * count < w) continue;
        dense += 1;
        partial = partial or count < w;
        peak = @max(peak, count);
        if (dense < 2 or !partial or 2 * peak < w) continue;
        var gap: u32 = 0;
        for (src.row(edge.y(h, end))) |v| gap += @intFromBool(4 * @abs(paper - v) >= range);
        if (8 * gap > w) continue;
        var covered: u32 = 0;
        for (0..w) |x| {
            for (0..end) |y| {
                if (2 * @abs(paper - src.row(edge.y(h, @intCast(y)))[x]) >= range) {
                    covered += 1;
                    break;
                }
            }
        }
        if (8 * covered >= 7 * w and hasBody(src, edge, end + 1, paper, range)) return end;
    }
    return 0;
}

test "a sloped underline is measured across rows and keeps page coordinates" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 40, 12, 255);
    defer src.deinit(a);
    for (2..7) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[3..7], 0);
        @memset(row[14..18], 0);
    }
    @memset(src.rowMut(10)[0..22], 0);
    @memset(src.rowMut(9)[20..], 0);
    for (0..2) |_| {
        const result = (try separateMargin(a, src, .baseline)).?;
        defer result.image.deinit(a);
        try std.testing.expectEqual(src.height, result.image.height);
        try std.testing.expectEqualSlices(u8, src.pixels[0..360], result.image.pixels[0..360]);
        try std.testing.expect(std.mem.allEqual(u8, result.image.pixels[360..], src.row(0)[0]));
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    @memset(src.rowMut(8)[0..10], 0);
    try std.testing.expect(try separateMargin(a, src, .baseline) == null);
    @memset(src.rowMut(8), 255);
    @memset(src.rowMut(9)[30..], 255);
    try std.testing.expect(try separateMargin(a, src, .baseline) == null);
}

test "fractional border needs inward paper and a separate text body" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 40, 10, 240);
    defer src.deinit(a);
    for (src.rowMut(0), 0..) |*px, x| {
        if (x % 4 != 0) px.* = 200;
    }
    src.rowMut(6)[6] = 0;
    try std.testing.expect(try separateMargin(a, src, .signed) == null);
    for (3..8) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[4..7], 0);
        @memset(row[14..16], 0);
    }
    for (0..2) |_| {
        const result = (try separateMargin(a, src, .signed)).?;
        defer result.image.deinit(a);
        try std.testing.expect(result.separated);
        try std.testing.expect(std.mem.allEqual(u8, result.image.row(0), src.row(1)[0]));
        try std.testing.expectEqualSlices(u8, src.pixels[40..], result.image.pixels[40..]);
        try std.testing.expect(src.row(0)[1] != result.image.row(0)[1]);
        for (src.pixels) |*px| px.* = 255 - px.*;
    }
    @memset(src.rowMut(9), 120);
    try std.testing.expect(try separateMargin(a, src, .signed) == null);
    @memset(src.rowMut(9), 240);
    @memset(src.rowMut(1)[0..6], 0);
    try std.testing.expect(try separateMargin(a, src, .signed) == null);
}

pub fn separate(a: std.mem.Allocator, src: GrayImage) !?GrayImage {
    return split(a, src, .isolated);
}

/// Alternative for a solid border fused to the letter strokes. Keep
/// the untouched image available because a heavy bar can also be text.
pub fn separateFullWidth(a: std.mem.Allocator, src: GrayImage) !?GrayImage {
    return split(a, src, .full_width);
}

/// A partially sampled border in the outermost row of grayscale text.
pub fn separateClipped(a: std.mem.Allocator, src: GrayImage) !?GrayImage {
    return split(a, src, .clipped);
}

// A horizontal rule can meet the side of a table cell. Leaving that
// column in the image makes it a full-height stem. Only remove a rule
// that crosses every row and is separated from the text by paper.
fn clearCorner(src: GrayImage, out: *GrayImage, ink: Ink, top: u32, end: u32, x: u32, inside: u32) void {
    const soft = ink.quarter();
    for (0..src.height) |y| {
        const row = src.row(@intCast(y));
        if (!soft.contains(row[x])) return;
        if (y >= top and y < end and soft.contains(row[inside])) return;
    }
    for (0..src.height) |y| out.rowMut(@intCast(y))[x] = ink.paper;
}

fn split(a: std.mem.Allocator, src: GrayImage, mode: Mode) !?GrayImage {
    switch (mode) {
        .isolated => if (src.height < 12 or 2 * src.width < 3 * src.height) return null,
        .clipped => if (src.height < 8 or src.width < src.height) return null,
        .full_width => if (src.height < 10 or src.width < src.height) return null,
    }
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    if (hi - lo < (if (mode == .isolated) @as(u8, 8) else 64)) return null;
    var ink: Ink = .{ .mid = @as(u16, lo) + hi, .paper = hi };
    var dark: usize = 0;
    for (src.pixels) |px| dark += @intFromBool(ink.contains(px));
    if (2 * dark > src.pixels.len) ink.paper = lo;
    if (mode == .isolated and 5 * @min(dark, src.pixels.len - dark) > 2 * src.pixels.len) return null;
    // In a tightly boxed bold word the minority color can be paper.
    // A solid paper row is a margin, never a rule to reconstruct.
    if (mode != .isolated) {
        if (edgePaper(src, lo, hi)) |paper| {
            if (paper != ink.paper) return null;
        }
    }
    const top = Rule.detect(src, ink, .top, mode);
    const bottom = Rule.detect(src, ink, .bottom, mode);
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
    if (mode == .clipped) {
        const end = src.height - bottom.depth;
        clearCorner(src, &out, ink, top.depth, end, 0, 1);
        clearCorner(src, &out, ink, top.depth, end, src.width - 1, src.width - 2);
    }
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
    try std.testing.expect(try separateFullWidth(a, src) == null);
    @memset(src.rowMut(18), 255);
    for (0..6) |i| {
        @memset(src.rowMut(18)[8 * i ..][0..7], 0);
        for (4..18) |y| src.rowMut(@intCast(y))[8 * i] = 0;
    }
    try std.testing.expect(try separate(a, src) == null);
    try std.testing.expect(try separateFullWidth(a, src) == null);
}

test "a full width edge rule leaves only stems supported by two interior rows" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 40, 14, 255);
    defer src.deinit(a);
    for (4..13) |y| {
        for (0..4) |i| @memset(src.rowMut(@intCast(y))[i * 10 + 2 ..][0..5], 0);
    }
    src.rowMut(12)[8] = 0;
    @memset(src.rowMut(13), 0);
    for (0..2) |_| {
        const paper = src.pixels[0];
        try std.testing.expect(try separate(a, src) == null);
        const clear = (try separateFullWidth(a, src)).?;
        defer clear.deinit(a);
        try std.testing.expectEqualSlices(u8, src.row(11), clear.row(13));
        try std.testing.expectEqualSlices(u8, src.row(12), clear.row(12));
        try std.testing.expect(std.mem.allEqual(u8, src.row(13), 255 - paper));
        for (src.pixels) |*px| px.* = 255 - px.*;
    }
    src.rowMut(13)[21] = 255;
    try std.testing.expect(try separateFullWidth(a, src) == null);
}

test "a white margin beside heavy print is not a reversed border" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 40, 20, 255);
    defer src.deinit(a);
    for (1..19) |y| {
        for (0..4) |i| @memset(src.rowMut(@intCast(y))[i * 10 + 1 ..][0..8], 0);
    }
    for (0..2) |_| {
        try std.testing.expect(try separateFullWidth(a, src) == null);
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
}

test "partially sampled edge rules preserve stems but reject interrupted serifs" {
    const a = std.testing.allocator;
    var src = try GrayImage.init(a, 32, 10);
    defer src.deinit(a);
    for ([_]u8{ 0, 255 }) |ink| {
        const paper = 255 - ink;
        for ([_]Edge{ .top, .bottom }) |edge| {
            @memset(src.pixels, paper);
            const outer = src.rowMut(edge.y(src.height, 0));
            @memset(outer[2..], 128);
            try std.testing.expect(try separateClipped(a, src) == null);
            for (1..8) |i| {
                const row = src.rowMut(edge.y(src.height, @intCast(i)));
                for (0..4) |x| @memset(row[3 + x * 7 ..][0..2], ink);
            }
            const out = (try separateClipped(a, src)).?;
            defer out.deinit(a);
            try std.testing.expectEqual(ink, out.row(edge.y(src.height, 0))[3]);
            try std.testing.expectEqual(paper, out.row(edge.y(src.height, 0))[7]);
            try std.testing.expectEqual(128, outer[7]);
            outer[7] = paper;
            try std.testing.expect(try separateClipped(a, src) == null);
        }
    }
}

test "clipped table corners require a continuous side and a clear gutter" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 32, 10, 255);
    defer src.deinit(a);
    @memset(src.rowMut(0), 130);
    for (0..10) |y| {
        const row = src.rowMut(@intCast(y));
        row[0] = 120;
        row[31] = 120;
        if (y >= 3 and y < 8) {
            for (0..4) |i| @memset(row[4 + i * 6 ..][0..2], 0);
        }
    }
    src.rowMut(5)[30] = 0;
    const out = (try separateClipped(a, src)).?;
    defer out.deinit(a);
    try std.testing.expectEqual(255, out.row(5)[0]);
    try std.testing.expectEqual(120, out.row(5)[31]);
    src.rowMut(2)[0] = 255;
    const broken = (try separateClipped(a, src)).?;
    defer broken.deinit(a);
    try std.testing.expectEqual(120, broken.row(5)[0]);
}
