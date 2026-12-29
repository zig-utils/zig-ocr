//! Resolve a compact separator in a two-place amount. The trailing
//! code can change recurrent context, so confirm the entire field.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const projection = @import("projection.zig");
const Bounds = projection.Bounds;
const ctc = @import("ctc.zig");
const Codec = @import("../model/codec.zig").Codec;
const Point = @This();

index: usize,
strip: @import("GlyphStrip.zig"),
paper: u8,
margin: u32,
include_margin: bool = false,

pub fn sample(self: Point, a: std.mem.Allocator, src: GrayImage, second: bool) !GrayImage {
    const expanded = try self.strip.sample(a, src, second);
    if (!self.include_margin) return expanded;
    defer expanded.deinit(a);
    return expanded.pad(a, 0, self.margin, 0, self.margin, self.paper);
}

fn separator(text: []const u8) ?usize {
    if (text.len < 4) return null;
    const start: usize = @intFromBool(text[0] == '-' or text[0] == '+');
    var i = start;
    while (i < text.len and std.ascii.isDigit(text[i])) i += 1;
    if (i == start or i + 3 > text.len or text[i] != ',' or
        !std.ascii.isDigit(text[i + 1]) or !std.ascii.isDigit(text[i + 2])) return null;
    if (i + 3 == text.len) return i;
    const suffix = text[i + 3 + @as(usize, @intFromBool(text[i + 3] == ' ')) ..];
    if (suffix.len == 0 or suffix.len > 2) return null;
    for (suffix) |c| if (!std.ascii.isUpper(c)) return null;
    return i;
}

// A comma can fit within the apparent baseline when its tail is
// clipped. Compare the horizontal ink centroids above and below
// the middle to reject a tail that turns away from the head.
fn compact(runs: projection.Runs, dot: Bounds) bool {
    var mass = [_]u64{ 0, 0 };
    var moment = mass;
    const width = dot.end - dot.start;
    for (dot.top..dot.bottom) |y| {
        const half = @intFromBool(2 * (y - dot.top) >= dot.height());
        for (dot.start..dot.end) |x| {
            const ink = @abs(@as(i16, runs.paper) - runs.src.row(@intCast(y))[x]);
            mass[half] += ink;
            moment[half] += (x - dot.start) * ink;
        }
    }
    if (@min(mass[0], mass[1]) == 0 or 3 * (mass[0] + mass[1]) < runs.contrast() * dot.height() * width) return false;
    const a = moment[0] * mass[1];
    const b = moment[1] * mass[0];
    return 4 * (@max(a, b) - @min(a, b)) <= width * mass[0] * mass[1];
}

pub fn measure(src: GrayImage, text: []const u8) ?Point {
    const index = separator(text) orelse return null;
    if (src.height < 8 or src.height > 128 or src.width > 16 * src.height) return null;
    var runs = projection.Runs.init(src) orelse return null;
    const signed = !std.ascii.isDigit(text[0]);
    if (signed) _ = runs.next() orelse return null;
    var left = runs.next() orelse return null;
    var dot: Bounds = .{};
    var right: Bounds = .{};
    while (runs.next()) |run| {
        if (2 * run.height() <= left.height() and 2 * run.top >= left.top + left.bottom) {
            if (dot.end != 0) return null;
            dot = run;
        } else if (dot.end == 0) {
            left.add(run);
        } else {
            right.add(run);
        }
    }
    if (dot.end == 0 or right.end == 0) return null;
    const h = @max(left.height(), right.height());
    const w = dot.end - dot.start;
    if (h < 8 or 3 * w > h or 5 * dot.height() > 2 * h or
        5 * @abs(@as(i64, left.top) - right.top) > h or
        5 * @abs(@as(i64, left.bottom) - right.bottom) > h) return null;
    const base = @max(left.bottom, right.bottom);
    if (dot.bottom > base + h / 24 or dot.bottom + h / 6 < base or
        (dot.bottom == src.height and dot.bottom > base)) return null;
    const count = index - @as(usize, @intFromBool(signed));
    if (4 * (dot.start - left.start) < h * count or dot.start - left.start > 2 * h * count or
        2 * (right.end - dot.end) < h or @max(dot.start - left.end, right.start - dot.end) > h or
        !compact(runs, dot)) return null;
    const first = @max(w + 1, (h + 2) / 4);
    const second = @max(first + 1, (3 * h + 5) / 10);
    return .{
        .index = index,
        .strip = .{ .glyph = dot, .widths = .{ first, second } },
        .paper = runs.paper,
        .margin = (3 * h + 5) / 10,
    };
}

pub fn confirms(self: Point, codec: Codec, before: ctc.DecodedSequence, after: ctc.DecodedSequence) bool {
    if (before.spans.len != after.spans.len or after.confidence < 85 or
        before.text.len != after.text.len or self.index >= before.text.len or
        before.text[self.index] != ',' or after.text[self.index] != '.' or
        !std.mem.eql(u8, before.text[0..self.index], after.text[0..self.index]) or
        !std.mem.eql(u8, before.text[self.index + 1 ..], after.text[self.index + 1 ..])) return false;
    var offset: usize = 0;
    var changed = false;
    for (before.spans, after.spans) |old, new| {
        const text = old.text(codec);
        if (offset == self.index) {
            if (!std.mem.eql(u8, text, ",") or !std.mem.eql(u8, new.text(codec), ".") or new.prob < 0.8) return false;
            changed = true;
        } else if (old.label != new.label or old.mapping != new.mapping) return false;
        offset += text.len;
    }
    return changed and offset == before.text.len;
}

test "a two-place amount requires baseline support and excludes thousands and comma tails" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 52, 24, 245);
    defer src.deinit(a);
    for (2..22) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[2..12], 15);
        @memset(row[22..31], 15);
        @memset(row[34..43], 15);
    }
    for (17..22) |y| @memset(src.rowMut(@intCast(y))[15..18], 15);
    for (0..2) |_| {
        const point = measure(src, "1,23").?;
        try std.testing.expectEqual(@as(usize, 1), point.index);
        try std.testing.expectEqual([2]u32{ 5, 6 }, point.strip.widths);
        try std.testing.expect(measure(src, "1,234") == null);
        try std.testing.expect(measure(src, "1,23 SR") != null);
        try std.testing.expect(measure(src, "1,2") == null);
        try std.testing.expect(measure(src, "1,23.4") == null);
        for (src.pixels) |*px| px.* = 255 - px.*;
    }
    for (20..22) |y| {
        @memset(src.rowMut(@intCast(y))[15..18], 245);
        @memset(src.rowMut(@intCast(y))[13..16], 15);
    }
    try std.testing.expect(measure(src, "1,23") == null);
    @memset(src.rowMut(22)[13..16], 15);
    try std.testing.expect(measure(src, "1,23") == null);
}

test "vertical context preserves the original digit columns and the suffix projection" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 30, 20, 14);
    defer src.deinit(a);
    for (0..20) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[2..6], 240);
        @memset(row[16..26], 240);
        if (y >= 16) @memset(row[10..13], 240);
    }
    var point = measure(src, "1,23").?;
    point.include_margin = true;
    const view = try point.sample(a, src, true);
    defer view.deinit(a);
    try std.testing.expectEqual(@as(u32, 32), view.height);
    try std.testing.expectEqual(@as(u32, 33), view.width);
    try std.testing.expectEqual(@as(u8, 14), view.row(0)[2]);
    try std.testing.expectEqualSlices(u8, src.row(0)[0..10], view.row(6)[0..10]);
    try std.testing.expectEqualSlices(u8, src.row(19)[13..], view.row(25)[16..]);
    const map = try point.strip.boundaries(a, view.width);
    defer a.free(map);
    try std.testing.expectEqual(@as(u32, 16), map[19]);
    try std.testing.expectEqual(src.width, map[view.width]);
}

test "a separator can change without splitting a digit or replacing the suffix codec entry" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "12", .ids = &.{1} },
        .{ .text = ",", .ids = &.{ 2, 3 } },
        .{ .text = ".", .ids = &.{ 2, 4 } },
        .{ .text = "34", .ids = &.{5} },
        .{ .text = "SR", .ids = &.{ 6, 3 } },
        .{ .text = "ZR", .ids = &.{ 6, 4 } },
        .{ .text = "12,", .ids = &.{7} },
    }, 8, .nfc, .kraken);
    defer codec.deinit(a);
    var prior = [_]ctc.CharSpan{
        .{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 2, .prob = 1 },
        .{ .label = 2, .mapping = 1, .start_t = 4, .end_t = 5, .prob = 1 },
        .{ .label = 5, .mapping = 3, .start_t = 6, .end_t = 7, .prob = 1 },
        .{ .label = 6, .mapping = 4, .start_t = 8, .end_t = 9, .prob = 1 },
    };
    var next = prior;
    next[1].mapping = 2;
    var x = "12,34SR".*;
    var y = "12.34SR".*;
    const before = ctc.DecodedSequence{ .text = &x, .spans = &prior, .confidence = 95, .entropy = 0.03 };
    const after = ctc.DecodedSequence{ .text = &y, .spans = &next, .confidence = 90, .entropy = 0.05 };
    const point = Point{ .index = 2, .strip = .{ .glyph = .{}, .widths = .{ 5, 6 } }, .paper = 255, .margin = 6 };
    try std.testing.expect(point.confirms(codec, before, after));
    next[3].mapping = 5;
    try std.testing.expect(!point.confirms(codec, before, after));
    next[3].mapping = 4;
    prior[0].mapping = 6;
    next[0].mapping = 6;
    try std.testing.expect(!point.confirms(codec, before, after));
}
