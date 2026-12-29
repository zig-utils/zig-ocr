//! Use the paper between adjacent glyphs to test a single CTC word
//! boundary. Keep the model's complete reading and its character spans.
const std = @import("std");
const Image = @import("../image/Image.zig");
const GrayImage = Image.GrayImage;
const projection = @import("projection.zig");
const ctc = @import("ctc.zig");
const Codec = @import("../model/codec.zig").Codec;
const WordGap = @This();

index: usize,
cut: u32,
extra: [2]u32,

// A quantity and a short unit can share a single recurrent context.
// Require the break to follow the measured digit runs. A fragmented
// digit or a subscript cannot establish a gap between full-size glyphs.
pub fn measure(src: GrayImage, text: []const u8) ?WordGap {
    if (text.len < 2 or text.len > src.width or !std.ascii.isDigit(text[0])) return null;
    var n: usize = 1;
    while (n < text.len and std.ascii.isDigit(text[n])) n += 1;
    if (n == text.len or !std.ascii.isAlphabetic(text[n])) return null;
    var end = n + 1;
    while (end < text.len and std.ascii.isAlphabetic(text[end])) end += 1;
    if (end < text.len) {
        if (text[end] != ' ' or end + 1 == text.len) return null;
        for (text[end + 1 ..]) |c| {
            if (!std.ascii.isDigit(c) and c != '.' and c != ',') return null;
        }
    }

    var runs = projection.Runs.init(src) orelse return null;
    var digits = runs.next() orelse return null;
    var smallest = digits.height();
    var spacing: u32 = 0;
    for (1..n) |_| {
        const next = runs.next() orelse return null;
        smallest = @min(smallest, next.height());
        spacing = @max(spacing, next.start - digits.end);
        digits.add(next);
    }
    const letter = runs.next() orelse return null;
    const gap = letter.start - digits.end;
    const h = @max(digits.height(), letter.height());
    if (h < 10 or 5 * gap < 2 * h or gap > 2 * h or gap < 2 * spacing or
        3 * smallest < 2 * h or 2 * letter.height() < h or
        4 * @abs(@as(i64, digits.bottom) - letter.bottom) > h) return null;
    return .{
        .index = n,
        .cut = digits.end + gap / 2,
        .extra = .{ (h + 1) / 2, (4 * h + 2) / 5 },
    };
}

pub fn sample(self: WordGap, a: std.mem.Allocator, src: GrayImage, second: bool) !GrayImage {
    const extra = self.extra[@intFromBool(second)];
    var out = try GrayImage.init(a, src.width + extra, src.height);
    for (0..src.height) |row| {
        const y: u32 = @intCast(row);
        const input = src.row(y);
        const dst = out.rowMut(y);
        @memcpy(dst[0..self.cut], input[0..self.cut]);
        @memset(dst[self.cut..][0..extra], input[self.cut]);
        @memcpy(dst[self.cut + extra ..], input[self.cut..]);
    }
    return out;
}

// Map each inserted column to its source boundary. Only the second
// sample survives the two independent readings.
pub fn boundaries(self: WordGap, a: std.mem.Allocator, size: u32) ![]const u32 {
    const map = try a.alloc(u32, size + 1);
    for (map, 0..) |*v, i| {
        const x: u32 = @intCast(i);
        v.* = x - @min(x -| self.cut, self.extra[1]);
    }
    return map;
}

pub fn confirms(self: WordGap, codec: Codec, before: ctc.DecodedSequence, after: ctc.DecodedSequence) bool {
    return after.confidence >= 85 and sameInk(codec, before, after, self.index);
}

fn sameInk(codec: Codec, joined: ctc.DecodedSequence, split: ctc.DecodedSequence, at: usize) bool {
    if (joined.spans.len != joined.text.len or split.spans.len != split.text.len or
        split.spans.len != joined.spans.len + 1 or at == 0 or at >= joined.spans.len or
        split.text[at] != ' ' or !std.mem.eql(u8, split.spans[at].text(codec), " ")) return false;
    for (joined.spans, 0..) |token, i| {
        const j = i + @as(usize, @intFromBool(i >= at));
        const other = split.spans[j];
        if (token.label != other.label or token.mapping != other.mapping or
            joined.text[i] != split.text[j] or !std.mem.eql(u8, token.text(codec), joined.text[i..][0..1])) return false;
    }
    return true;
}

test "a wide quantity gap preserves ink and all original boundaries" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 54, 24, 230);
    defer src.deinit(a);
    for (2..22) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[2..10], 20);
        @memset(row[13..21], 20);
        @memset(row[34..44], 20);
    }
    for (0..2) |_| {
        const field = measure(src, "23X").?;
        try std.testing.expectEqual(@as(usize, 2), field.index);
        try std.testing.expect(measure(src, "2X") == null);
        try std.testing.expect(measure(src, "23 X") == null);
        try std.testing.expect(measure(src, "23X9") == null);
        const image = try field.sample(a, src, true);
        defer image.deinit(a);
        const map = try field.boundaries(a, image.width);
        defer a.free(map);
        try std.testing.expectEqual(@as(u32, 70), image.width);
        try std.testing.expectEqual(src.width, map[image.width]);
        for (map[0..image.width], 0..) |x, i| {
            try std.testing.expect(map[i + 1] == x or map[i + 1] == x + 1);
            for (0..src.height) |y| try std.testing.expectEqual(src.row(@intCast(y))[x], image.row(@intCast(y))[i]);
        }
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    @memset(src.rowMut(13)[23..33], 20);
    try std.testing.expect(measure(src, "23X") == null);
}

test "a word break cannot change a multi-ID character" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "2", .ids = &.{ 1, 2 } },
        .{ .text = "X", .ids = &.{ 1, 3 } },
        .{ .text = " ", .ids = &.{4} },
    }, 5, .nfc, .kraken);
    defer codec.deinit(a);
    const digit = ctc.CharSpan{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 1, .prob = 1 };
    const space = ctc.CharSpan{ .label = 4, .mapping = 2, .start_t = 2, .end_t = 2, .prob = 1 };
    var letter = digit;
    letter.mapping = 1;
    var left = [_]ctc.CharSpan{ digit, letter };
    var right = [_]ctc.CharSpan{ digit, space, letter };
    var joined = "2X".*;
    var split = "2 X".*;
    const before = ctc.DecodedSequence{ .text = &joined, .spans = &left, .confidence = 93, .entropy = 0.01 };
    const after = ctc.DecodedSequence{ .text = &split, .spans = &right, .confidence = 92, .entropy = 0.01 };
    try std.testing.expect(sameInk(codec, before, after, 1));
    right[2].mapping = 0;
    try std.testing.expect(!sameInk(codec, before, after, 1));
}
