//! A single character separated from a number by a word-sized gap.
//! Whole-line recurrent context can bias the isolated word toward digits.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const Codec = @import("../model/codec.zig").Codec;
const ctc = @import("ctc.zig");
const projection = @import("projection.zig");
const InkBox = @import("InkBox.zig");
const Code = @This();

body: InkBox,

fn numericField(text: []const u8) bool {
    if (text.len < 5 or text[text.len - 2] != ' ') return false;
    switch (text[text.len - 1]) {
        '2', '5', '7', '8' => {},
        else => return false,
    }
    const start: usize = @intFromBool(text[0] == '-' or text[0] == '+');
    const field = text[start .. text.len - 2];
    var point = false;
    for (field, 0..) |v, i| {
        if (std.ascii.isDigit(v)) continue;
        if (point or i == 0 or i == field.len - 1 or (v != '.' and v != ',')) return false;
        point = true;
    }
    return point;
}

// Measure the fraction of the width covered by the strokes at each
// end. A seven lacks a base and a rounded two can have a narrow cap.
fn extent(b: InkBox, start: u32) u32 {
    var total: u32 = 0;
    for (0..b.w) |x| {
        var peak: u32 = 0;
        for (start..start + b.h / 4) |y| peak = @max(peak, b.ink(@intCast(x), @intCast(y)));
        total += peak;
    }
    return total;
}

pub fn measure(src: GrayImage, text: []const u8) ?Code {
    if (src.height < 10 or src.height > InkBox.max_height or !numericField(text)) return null;
    var runs = projection.Runs.init(src) orelse return null;
    var last = runs.next() orelse return null;
    var previous: projection.Bounds = .{};
    while (runs.next()) |r| {
        previous = last;
        last = r;
    }
    const b = InkBox.fromRun(runs, last);
    if (b.h < 10 or 2 * b.h < src.height or 3 * b.w < b.h or b.w > b.h or
        2 * previous.height() < b.h or 2 * (last.start - previous.end) < b.h) return null;
    const breadth = @min(extent(b, 0), extent(b, b.h - b.h / 4));
    if (2 * breadth < b.w * b.range) return null;
    return .{ .body = b };
}

pub fn sample(self: Code, a: std.mem.Allocator, wide: bool) !GrayImage {
    const b = self.body;
    const crop = try b.src.crop(a, b.x, b.y, b.w, b.h);
    defer crop.deinit(a);
    const width = (b.h * @as(u32, if (wide) 9 else 8) + 5) / 10;
    const scaled = try crop.resizeLanczos3(a, width, b.h);
    defer scaled.deinit(a);
    return scaled.pad(a, b.h / 4, b.h / 8, b.h / 4, b.h / 8, b.paper);
}

// The separator must be a complete codec entry before splitting its
// frame stream. In particular, a digit and space can share one mapping.
pub fn split(codec: Codec, dec: ctc.DecodedSequence) ?usize {
    if (dec.text.len == 0 or dec.spans.len < 3) return null;
    const end = dec.spans.len - 1;
    const space = dec.spans[end - 1];
    const last = dec.spans[end];
    if (space.end_t >= last.start_t or !std.mem.eql(u8, space.text(codec), " ") or
        !std.mem.eql(u8, last.text(codec), dec.text[dec.text.len - 1 ..])) return null;
    return @as(usize, space.end_t) + 1;
}

pub fn confirms(codec: Codec, before: ctc.DecodedSequence, after: ctc.DecodedSequence, cut: usize) bool {
    if (before.spans.len < 3 or before.text.len == 0 or before.spans.len != after.spans.len or after.text.len != before.text.len) return false;
    const end = after.spans.len - 1;
    const token = after.spans[end];
    if (token.start_t < cut or token.prob < 0.8) return false;
    const index = before.text.len - 1;
    if (!std.mem.eql(u8, after.text[0..index], before.text[0..index]) or
        !std.mem.eql(u8, token.text(codec), after.text[index..])) return false;
    for (before.spans[0..end], after.spans[0..end]) |left, right| {
        if (left.label != right.label or left.mapping != right.mapping or
            left.start_t != right.start_t or left.end_t != right.end_t) return false;
    }
    return switch (before.text[index]) {
        '2', '7' => after.text[index] == 'Z',
        '5', '8' => after.text[index] == 'S',
        else => false,
    };
}

test "separating a code needs a numeric field, a full gap and a broad base" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 40, 20, 235);
    defer img.deinit(a);
    for (2..18) |y| {
        const row = img.rowMut(@intCast(y));
        @memset(row[2..5], 25);
        @memset(row[10..14], 25);
        row[33 - y / 2] = 25;
    }
    img.set(7, 17, 25);
    @memset(img.rowMut(2)[25..34], 25);
    try std.testing.expect(measure(img, "1.2 7") == null);
    @memset(img.rowMut(17)[25..34], 25);
    for (0..2) |_| {
        const field = measure(img, "1.2 7").?;
        const narrow = try field.sample(a, false);
        defer narrow.deinit(a);
        const wide = try field.sample(a, true);
        defer wide.deinit(a);
        try std.testing.expect(wide.width > narrow.width);
        try std.testing.expectEqual(img.at(0, 0), wide.at(0, 0));
        try std.testing.expect(measure(img, "1.27") == null);
        try std.testing.expect(measure(img, "a.2 7") == null);
        for (img.pixels) |*px| px.* = 255 - px.*;
    }
    @memset(img.rowMut(10)[14..22], 25);
    try std.testing.expect(measure(img, "1.2 7") == null);
}

test "segmented CTC retains the entire prefix mapping and the space boundary" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "1.2", .ids = &.{ 1, 2 } },
        .{ .text = "1.3", .ids = &.{ 1, 3 } },
        .{ .text = " ", .ids = &.{4} },
        .{ .text = "5", .ids = &.{ 5, 2 } },
        .{ .text = "S", .ids = &.{ 5, 3 } },
    }, 6, .nfc, .kraken);
    defer codec.deinit(a);
    var old = [_]ctc.CharSpan{
        .{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 2, .prob = 1 },
        .{ .label = 4, .mapping = 2, .start_t = 3, .end_t = 4, .prob = 1 },
        .{ .label = 5, .mapping = 3, .start_t = 6, .end_t = 8, .prob = 1 },
    };
    var new = old;
    new[2].mapping = 4;
    var text = "1.2 5".*;
    var result = "1.2 S".*;
    const before = ctc.DecodedSequence{ .text = &text, .spans = &old, .confidence = 100, .entropy = 0 };
    const after = ctc.DecodedSequence{ .text = &result, .spans = &new, .confidence = 100, .entropy = 0 };
    const cut = split(codec, before).?;
    try std.testing.expectEqual(@as(usize, 5), cut);
    try std.testing.expect(confirms(codec, before, after, cut));
    new[0].mapping = 1;
    try std.testing.expect(!confirms(codec, before, after, cut));
    new[0].mapping = 0;
    new[2].start_t = 4;
    try std.testing.expect(!confirms(codec, before, after, cut));
    old[1].end_t = 6;
    try std.testing.expect(split(codec, before) == null);
}

// CTC logits are channel-major. Replace the final word along the
// time axis independently for every class, including the blank.
pub fn join(a: std.mem.Allocator, line: []const f32, cut: usize, tail: []const f32, classes: usize) ![]f32 {
    const steps = line.len / classes;
    const extra = tail.len / classes;
    const width = cut + extra;
    const out = try a.alloc(f32, classes * width);
    for (0..classes) |c| {
        const row = out[c * width ..][0..width];
        @memcpy(row[0..cut], line[c * steps ..][0..cut]);
        @memcpy(row[cut..], tail[c * extra ..][0..extra]);
    }
    return out;
}

test "the isolated frames follow the separator in every CTC channel" {
    const a = std.testing.allocator;
    const data = try join(a, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, 2, &.{ 10, 11, 12, 13, 14, 15 }, 3);
    defer a.free(data);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 10, 11, 4, 5, 12, 13, 7, 8, 14, 15 }, data);
}
