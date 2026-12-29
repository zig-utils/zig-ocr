//! A narrow, detached character after a decimal field can take on
//! the digit pitch of its neighbors. Measure its own advance separately.
const std = @import("std");
const Image = @import("../image/Image.zig");
const GrayImage = Image.GrayImage;
const projection = @import("projection.zig");
const ctc = @import("ctc.zig");
const Codec = @import("../model/codec.zig").Codec;
const Detached = @This();

glyph: projection.Bounds,
prefix: usize,

pub fn measure(src: GrayImage, text: []const u8) ?Detached {
    if (text.len < 5 or src.height < 8 or !std.ascii.isDigit(text[0])) return null;
    const gap = std.mem.indexOfScalar(u8, text, ' ') orelse return null;
    const suffix = text[gap + 1 ..];
    if (suffix.len == 0 or std.ascii.isAlphabetic(suffix[0]) or
        (std.unicode.utf8ByteSequenceLength(suffix[0]) catch return null) != suffix.len) return null;
    var decimal = false;
    for (text[0..gap], 0..) |c, i| {
        if (std.ascii.isDigit(c)) continue;
        if (decimal or i + 1 == gap or (c != '.' and c != ',')) return null;
        decimal = true;
    }
    if (!decimal) return null;

    var runs = projection.Runs.init(src) orelse return null;
    var body: projection.Bounds = .{};
    var last = runs.next() orelse return null;
    while (runs.next()) |run| {
        body.add(last);
        last = run;
    }
    const h = last.height();
    const w = last.end - last.start;
    if (body.end == 0 or h < 8 or 3 * w < h or 4 * w > 3 * h) return null;
    const space = last.start - body.end;
    if (5 * space < 2 * h or 2 * space > 3 * h or
        4 * @abs(@as(i64, body.top) - last.top) > h or
        4 * @abs(@as(i64, body.bottom) - last.bottom) > h) return null;
    return .{ .glyph = last, .prefix = gap + 1 };
}

// Compare a slightly condensed advance with a full em. Keep the
// neighboring paper and the complete numeric field on their own grid.
pub fn sample(self: Detached, a: std.mem.Allocator, src: GrayImage, full: bool) !GrayImage {
    const g = self.glyph;
    const width = if (full) g.height() else (9 * g.height() + 5) / 10;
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

pub fn boundaries(self: Detached, a: std.mem.Allocator, size: u32) ![]const u32 {
    const g = self.glyph;
    const h = g.height();
    const map = try a.alloc(u32, size + 1);
    for (map, 0..) |*v, i| {
        const x: u32 = @intCast(i);
        v.* = if (x <= g.start) x else if (x >= g.start + h)
            g.end + (x - g.start - h)
        else
            g.start + ((x - g.start) * (g.end - g.start) + h / 2) / h;
    }
    return map;
}

// A new reading must recover a single capital on the measured cap
// line. The complete codec entries up to and including the space stay fixed.
pub fn confirms(self: Detached, codec: Codec, before: ctc.DecodedSequence, after: ctc.DecodedSequence) bool {
    const n = self.prefix;
    if (before.spans.len != n + 1 or after.spans.len != n + 1 or after.confidence < 85 or
        after.text.len != n + 1 or !std.mem.eql(u8, before.text[0..n], after.text[0..n]) or
        !std.mem.eql(u8, before.spans[n].text(codec), before.text[n..]) or
        !std.mem.eql(u8, after.spans[n].text(codec), after.text[n..]) or
        !std.ascii.isUpper(after.text[n]) or after.spans[n].prob < 0.8) return false;
    for (before.spans[0..n], after.spans[0..n], 0..) |old, new, i| {
        if (old.label != new.label or old.mapping != new.mapping or
            !std.mem.eql(u8, old.text(codec), before.text[i..][0..1])) return false;
    }
    return true;
}

test "only a separated full-height glyph has an independent advance" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 53, 24, 230);
    defer src.deinit(a);
    for (2..22) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[2..12], 40);
        @memset(row[18..28], 40);
        @memset(row[40..50], 40);
    }
    src.rowMut(21)[15] = 40;
    for (0..2) |_| {
        const part = measure(src, "1.2 §").?;
        try std.testing.expect(measure(src, "1.2 S") == null);
        try std.testing.expect(measure(src, "1.2 55") == null);
        try std.testing.expect(measure(src, "1 2 5") == null);
        const view = try part.sample(a, src, true);
        defer view.deinit(a);
        try std.testing.expectEqual(@as(u32, 63), view.width);
        const map = try part.boundaries(a, view.width);
        defer a.free(map);
        for (map[0..41], 0..) |v, i| try std.testing.expectEqual(i, v);
        try std.testing.expectEqual(@as(u32, 45), map[50]);
        try std.testing.expectEqual(@as(u32, 50), map[60]);
        try std.testing.expectEqual(src.width, map[view.width]);
        for (0..src.height) |y| {
            try std.testing.expectEqualSlices(u8, src.row(@intCast(y))[0..40], view.row(@intCast(y))[0..40]);
        }
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    src.rowMut(8)[36] = 40;
    try std.testing.expect(measure(src, "1.2 5") == null);
}

test "a detached capital preserves every multi-ID entry before it" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "3", .ids = &.{ 1, 2 } },
        .{ .text = "8", .ids = &.{ 1, 3 } },
        .{ .text = ".", .ids = &.{4} },
        .{ .text = " ", .ids = &.{5} },
        .{ .text = "§", .ids = &.{ 6, 2 } },
        .{ .text = "S", .ids = &.{ 6, 3 } },
    }, 7, .nfc, .kraken);
    defer codec.deinit(a);
    const digit = ctc.CharSpan{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 1, .prob = 1 };
    var left: [5]ctc.CharSpan = @splat(digit);
    left[1].label = 4;
    left[1].mapping = 2;
    left[3].label = 5;
    left[3].mapping = 3;
    left[4].label = 6;
    left[4].mapping = 4;
    var right = left;
    right[4].mapping = 5;
    var original = "3.3 §".*;
    var recovered = "3.3 S".*;
    const before = ctc.DecodedSequence{ .text = &original, .spans = &left, .confidence = 92, .entropy = 0.01 };
    const after = ctc.DecodedSequence{ .text = &recovered, .spans = &right, .confidence = 96, .entropy = 0.02 };
    const field = Detached{ .prefix = 4, .glyph = .{} };
    try std.testing.expect(field.confirms(codec, before, after));
    right[2].mapping = 1;
    try std.testing.expect(!field.confirms(codec, before, after));
}
