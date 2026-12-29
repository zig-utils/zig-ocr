//! Narrow percentage signs can share a digit's advance. Their two
//! lobes are offset horizontally and joined by a rising diagonal.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const projection = @import("projection.zig");
const GlyphStrip = @import("GlyphStrip.zig");
const Codec = @import("../model/codec.zig").Codec;
const ctc = @import("ctc.zig");
const Percent = @This();

strip: GlyphStrip,
digits: usize,

// Centroid of a horizontal band in hundredths of the glyph width.
fn center(grid: projection.Runs, g: projection.Bounds, top: u32, bottom: u32) ?u32 {
    var sum: u64 = 0;
    var count: u64 = 0;
    for (top..bottom) |y| {
        for (grid.src.row(@intCast(y))[g.start..g.end], 0..) |v, x| {
            if (!grid.ink(v)) continue;
            sum += 2 * x + 1;
            count += 1;
        }
    }
    if (count == 0) return null;
    const area = count * (g.end - g.start);
    return @intCast((50 * sum + area / 2) / area);
}

fn diagonal(grid: projection.Runs, g: projection.Bounds) bool {
    const w = g.end - g.start;
    const h = g.height();
    const margin = @max(1, w / 6);
    var misses: u32 = 0;
    var upper: u32 = 0;
    var lower: u32 = 0;
    for (0..h) |i| {
        const y: u32 = @intCast(i);
        const row = grid.src.row(g.top + y)[g.start..g.end];
        // The slash crosses both halves away from the main lobes.
        // A three may lean right but has no lower left stroke.
        for (row, 0..) |v, x| {
            if (!grid.ink(v)) continue;
            if (y < h / 2 and x >= w - w / 2) upper += 1;
            if (y >= h - h / 2 and x < w / 2) lower += 1;
        }
        if (y < h / 4 or y >= h - h / 4) continue;
        const mid = w * (2 * (h - y) - 1) / (2 * h);
        // A thin slash may occupy only a fraction of a pixel.
        for (row[mid -| margin..@min(w, mid + margin + 1)]) |v| {
            if (3 * @abs(@as(i16, grid.paper) - v) >= grid.contrast()) break;
        } else misses += 1;
    }
    return upper >= 2 and lower >= 2 and misses <= 1;
}

pub fn measure(src: GrayImage, text: []const u8) ?Percent {
    if (text.len == 0 or text.len > src.width or src.height < 7 or !std.ascii.isDigit(text[0])) return null;
    for (text, 0..) |v, i| {
        if (std.ascii.isDigit(v)) continue;
        if (i + 1 != text.len or std.mem.indexOfScalar(u8, "xXzZ", v) == null) return null;
    }
    var runs = projection.aboveRule(src) orelse return null;
    const grid = runs;
    var last = runs.next() orelse return null;
    var n: usize = 0;
    while (runs.next()) |next| {
        n += 1;
        last = next;
    }
    if (n == 0 or n > text.len or text.len - n > 1 or !std.ascii.isDigit(text[n - 1])) return null;
    const h = last.height();
    const w = last.end - last.start;
    if (h < 7 or h > 3 * w or 4 * w > 3 * h) return null;
    runs = grid;
    for (0..n) |_| {
        const digit = runs.next().?;
        if (4 * digit.height() < 3 * h or 4 * digit.height() > 5 * h or
            4 * @abs(@as(i64, digit.bottom) - last.bottom) > h) return null;
    }
    const band = (h + 1) / 3;
    const top = center(grid, last, last.top, last.top + band) orelse return null;
    const bottom = center(grid, last, last.bottom - band, last.bottom) orelse return null;
    if (top >= 50 or bottom <= 50 or top + 20 > bottom or !diagonal(grid, last)) return null;
    const widths = [2]u32{ (11 * h + 5) / 10, (12 * h + 5) / 10 };
    if (widths[0] == widths[1]) return null;
    return .{ .strip = .{ .glyph = last, .widths = widths }, .digits = n };
}

pub fn confirms(self: Percent, codec: Codec, before: ctc.DecodedSequence, after: ctc.DecodedSequence) bool {
    const n = self.digits;
    if (before.spans.len != before.text.len or before.spans.len < n or
        after.spans.len != n + 1 or after.text.len != n + 1 or after.confidence < 75 or
        after.spans[n].prob < 0.65 or after.text[n] != '%' or !std.mem.eql(u8, after.spans[n].text(codec), "%") or
        !std.mem.eql(u8, before.text[0..n], after.text[0..n])) return false;
    for (before.spans[0..n], after.spans[0..n], 0..) |old, new, i| {
        if (old.label != new.label or old.mapping != new.mapping or
            !std.mem.eql(u8, old.text(codec), before.text[i..][0..1])) return false;
    }
    return true;
}

test "an offset pair of lobes needs a diagonal across the middle" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 22, 16, 240);
    defer img.deinit(a);
    for (0..12) |i| {
        const row = img.rowMut(@intCast(i + 2));
        @memset(row[2..6], 20);
        const x: usize = if (i < 6) 12 else 15;
        if (i % 6 < 5) {
            row[x] = 20;
            row[x + 3] = 20;
            if (i % 6 == 0 or i % 6 == 4) @memset(row[x..][0..4], 20);
        }
        if (i >= 2 and i < 10) row[12 + (7 * (23 - 2 * i)) / 24] = 20;
    }
    for (0..2) |_| {
        const sign = measure(img, "48").?;
        try std.testing.expectEqual(@as(usize, 1), sign.digits);
        try std.testing.expect(measure(img, "4") != null);
        try std.testing.expect(measure(img, "4%") == null);
        try std.testing.expect(measure(img, "488") == null);
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
    for (5..9) |y| @memset(img.rowMut(@intCast(y))[12..19], 240);
    try std.testing.expect(measure(img, "48") == null);
}

test "a leaning three has no rising stroke in its lower left quadrant" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 30, 11, 240);
    defer img.deinit(a);
    for ([_][]const u8{ "####.", "#..#.", "..##.", ".###.", "...#.", "...##", "...#." }, 4..) |bits, y| {
        const row = img.rowMut(@intCast(y));
        for ([_]usize{ 2, 9, 16 }) |x| @memset(row[x..][0..3], 20);
        for (bits, 23..) |v, x| if (v == '#') {
            row[x] = 20;
        };
    }
    try std.testing.expect(measure(img, "1993") == null);
}

test "resampling a percent sign must preserve the full digit mappings" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "3", .ids = &.{ 1, 2 } }, .{ .text = "5", .ids = &.{ 1, 3 } },
        .{ .text = "8", .ids = &.{4} },      .{ .text = "%", .ids = &.{ 5, 6 } },
    }, 7, .nfc, .kraken);
    defer codec.deinit(a);
    const sign = Percent{ .digits = 1, .strip = .{ .glyph = .{}, .widths = .{ 10, 11 } } };
    var old = [_]ctc.CharSpan{
        .{ .label = 1, .mapping = 0, .start_t = 1, .end_t = 3, .prob = 1 },
        .{ .label = 4, .mapping = 2, .start_t = 5, .end_t = 6, .prob = 1 },
    };
    var new = old;
    new[1].label = 5;
    new[1].mapping = 3;
    var left = "38".*;
    var right = "3%".*;
    var before = ctc.DecodedSequence{ .text = &left, .spans = &old, .confidence = 90, .entropy = 0 };
    const after = ctc.DecodedSequence{ .text = &right, .spans = &new, .confidence = 95, .entropy = 0 };
    try std.testing.expect(sign.confirms(codec, before, after));
    before.spans = old[0..1];
    before.text = left[0..1];
    try std.testing.expect(sign.confirms(codec, before, after));
    new[0].mapping = 1;
    try std.testing.expect(!sign.confirms(codec, before, after));
}
