//! Letter codes following a decimal amount, separated or attached.
//! Whole-line recurrent context can bias the isolated word toward digits.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const Codec = @import("../model/codec.zig").Codec;
const ctc = @import("ctc.zig");
const projection = @import("projection.zig");
const InkBox = @import("InkBox.zig");
const Code = @This();

body: InkBox,
paired: bool = false,
headroom: bool = false,

// Decode the complete suffix. A symbol can occupy multiple UTF-8
// bytes or multiple CTC labels, independently of the prefix.
fn target(mark: []const u8) ?u8 {
    if (std.mem.eql(u8, mark, "§")) return 'S';
    if (mark.len != 1) return null;
    return switch (mark[0]) {
        '2', '7' => 'Z',
        '5', '8', '$' => 'S',
        else => null,
    };
}

// A neighboring capital can anchor a short suffix without a
// word space. Keep at least two fractional digits before that cut.
fn pairedField(text: []const u8) bool {
    return text.len >= 6 and std.ascii.isUpper(text[text.len - 1]) and
        target(text[text.len - 2 ..][0..1]) != null;
}

fn numericField(text: []const u8) bool {
    if (text.len < 5) return false;
    const pair = pairedField(text);
    const end = if (pair) text.len - 2 else blk: {
        const space = std.mem.lastIndexOfScalar(u8, text, ' ') orelse return false;
        if (target(text[space + 1 ..]) == null) return false;
        break :blk space;
    };
    if (end < 3) return false;
    const start: usize = @intFromBool(text[0] == '-' or text[0] == '+');
    const field = text[start..end];
    var point = false;
    for (field, 0..) |v, i| {
        if (std.ascii.isDigit(v)) continue;
        if (point or i == 0 or i == field.len - 1 or (v != '.' and v != ',')) return false;
        if (pair and field.len - i <= 2) return false;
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
    if (src.height < 10 or !numericField(text)) return null;
    const pair = pairedField(text);
    if (src.height > (if (pair) @as(u32, 2 * InkBox.max_height) else InkBox.max_height)) return null;
    var runs = projection.Runs.init(src) orelse return null;
    var last = runs.next() orelse return null;
    var previous: projection.Bounds = .{};
    var digit: projection.Bounds = .{};
    while (runs.next()) |r| {
        digit = previous;
        previous = last;
        last = r;
    }
    if (pair) {
        if (digit.height() == 0) return null;
        const curved = InkBox.fromRun(runs, previous);
        const h = curved.h;
        if (h < 10 or h > InkBox.max_height or 2 * h < src.height or
            3 * curved.w < h or curved.w > h or 2 * digit.height() < h or
            2 * (last.start - previous.end) > h or 2 * (previous.start - digit.end) > h or
            6 * @abs(@as(i64, previous.top) - last.top) > h or
            6 * @abs(@as(i64, previous.bottom) - last.bottom) > h or
            3 * (last.end - last.start) < h or last.end - last.start > h) return null;
        if (2 * @min(extent(curved, 0), extent(curved, h - h / 4)) < curved.w * curved.range) return null;
        if (target(text[text.len - 2 ..][0..1]) == 'S' and !curved.doubleCurve()) return null;
        previous.add(last);
        return .{ .body = InkBox.fromRun(runs, previous), .paired = true };
    }
    const b = InkBox.fromRun(runs, last);
    if (b.h < 10 or 2 * b.h < src.height or 3 * b.w < b.h or b.w > b.h or
        2 * previous.height() < b.h or 2 * (last.start - previous.end) < b.h) return null;
    // A real currency bar or a closed section sign interrupts
    // the paired openings of an S.
    if (!std.ascii.isDigit(text[text.len - 1]) and !b.doubleCurve()) return null;
    const breadth = @min(extent(b, 0), extent(b, b.h - b.h / 4));
    if (2 * breadth < b.w * b.range) return null;
    return .{ .body = b };
}

// A tall, narrow character can fill the input height after the
// amount is removed. Reduce its relative height without changing
// the two measured pitches or the amount's recurrent frames.
pub fn withHeadroom(self: Code) ?Code {
    const b = self.body;
    if (self.paired or 4 * b.w > 3 * b.h or !b.doubleCurve()) return null;
    var result = self;
    result.headroom = true;
    return result;
}

pub fn sample(self: Code, a: std.mem.Allocator, wide: bool) !GrayImage {
    const b = self.body;
    const crop = try b.src.crop(a, b.x, b.y, b.w, b.h);
    defer crop.deinit(a);
    const pitch: u32 = if (self.paired) (if (wide) 16 else 14) else (if (wide) 9 else 8);
    const width = (b.h * pitch + 5) / 10;
    const scaled = try crop.resizeLanczos3(a, width, b.h);
    defer scaled.deinit(a);
    const side = if (self.headroom) (b.h + 5) / 10 else b.h / 4;
    const vertical = if (self.headroom) (3 * b.h + 5) / 10 else b.h / 8;
    return scaled.pad(a, side, vertical, side, vertical, b.paper);
}

// The separator must be a complete codec entry before splitting its
// frame stream. In particular, a digit and space can share one mapping.
pub fn frames(_: Code, codec: Codec, dec: ctc.DecodedSequence, steps: usize) ?@import("FrameRange.zig") {
    const cut = split(codec, dec) orelse return null;
    return .{ .start = cut, .end = steps };
}

fn split(codec: Codec, dec: ctc.DecodedSequence) ?usize {
    if (dec.text.len == 0 or dec.spans.len < 3) return null;
    const pair = pairedField(dec.text);
    const end = dec.spans.len - @as(usize, if (pair) 2 else 1);
    const prior = dec.spans[end - 1];
    const first = dec.spans[end];
    if (prior.end_t >= first.start_t) return null;
    const mark = first.text(codec);
    if (target(mark) == null) return null;
    if (pair) {
        if (!std.mem.eql(u8, mark, dec.text[dec.text.len - 2 ..][0..1]) or
            !std.mem.eql(u8, dec.spans[end + 1].text(codec), dec.text[dec.text.len - 1 ..])) return null;
        // Leave half of the intervening blank frames on the digit side.
        return (@as(usize, prior.end_t) + first.start_t + 1) / 2;
    }
    if (!std.mem.eql(u8, prior.text(codec), " ") or !std.mem.endsWith(u8, dec.text, mark) or
        dec.text.len <= mark.len or dec.text[dec.text.len - mark.len - 1] != ' ') return null;
    return @as(usize, prior.end_t) + 1;
}

pub fn accepts(_: Code, codec: Codec, before: ctc.DecodedSequence, after: ctc.DecodedSequence, window: @import("FrameRange.zig"), _: usize) bool {
    return confirms(codec, before, after, window.start);
}

fn confirms(codec: Codec, before: ctc.DecodedSequence, after: ctc.DecodedSequence, cut: usize) bool {
    if (before.spans.len < 3 or before.text.len == 0 or before.spans.len != after.spans.len) return false;
    const pair = pairedField(before.text);
    const end = after.spans.len - @as(usize, if (pair) 2 else 1);
    const token = after.spans[end];
    if (token.start_t < cut or token.prob < 0.8) return false;
    const mark = before.spans[end].text(codec);
    const letter = target(mark) orelse return false;
    const tail: usize = @intFromBool(pair);
    const prefix = before.text[0 .. before.text.len - tail];
    if (!std.mem.endsWith(u8, prefix, mark)) return false;
    const index = prefix.len - mark.len;
    if (after.text.len != index + 1 + tail or after.text[index] != letter or
        !std.mem.eql(u8, after.text[0..index], before.text[0..index]) or
        !std.mem.eql(u8, token.text(codec), after.text[index..][0..1])) return false;
    if (pair) {
        const old = before.spans[end + 1];
        const new = after.spans[end + 1];
        if (old.label != new.label or old.mapping != new.mapping or token.end_t >= new.start_t or
            !std.mem.eql(u8, new.text(codec), after.text[index + 1 ..])) return false;
    }
    for (before.spans[0..end], after.spans[0..end]) |left, right| {
        if (left.label != right.label or left.mapping != right.mapping or
            left.start_t != right.start_t or left.end_t != right.end_t) return false;
    }
    return true;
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
        .{ .text = "§", .ids = &.{ 5, 4 } },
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
    var section = "1.2 §".*;
    var alternate = before;
    alternate.text = &section;
    try std.testing.expect(numericField(alternate.text));
    try std.testing.expect(split(codec, alternate) == null);
    old[2].mapping = 5;
    try std.testing.expectEqual(cut, split(codec, alternate).?);
    try std.testing.expect(confirms(codec, alternate, after, cut));
    try std.testing.expect(!confirms(codec, before, after, cut));
    old[2].mapping = 3;
    new[0].mapping = 1;
    try std.testing.expect(!confirms(codec, before, after, cut));
    new[0].mapping = 0;
    new[2].start_t = 4;
    try std.testing.expect(!confirms(codec, before, after, cut));
    old[1].end_t = 6;
    try std.testing.expect(split(codec, before) == null);
}

test "a paired code keeps the amount frames and the neighboring capital mapping" {
    const a = std.testing.allocator;
    try std.testing.expect(numericField("1.235R"));
    try std.testing.expect(!numericField("1.25R"));
    try std.testing.expect(!numericField("1.235r"));
    try std.testing.expect(!numericField("1.2350"));
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "1.23", .ids = &.{1} },
        .{ .text = "5", .ids = &.{ 2, 3 } },
        .{ .text = "S", .ids = &.{ 2, 4 } },
        .{ .text = "R", .ids = &.{ 5, 3 } },
        .{ .text = "P", .ids = &.{ 5, 4 } },
    }, 6, .nfc, .kraken);
    defer codec.deinit(a);
    var old = [_]ctc.CharSpan{
        .{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 5, .prob = 1 },
        .{ .label = 2, .mapping = 1, .start_t = 9, .end_t = 10, .prob = 1 },
        .{ .label = 5, .mapping = 3, .start_t = 13, .end_t = 14, .prob = 1 },
    };
    var new = old;
    new[1].mapping = 2;
    var text = "1.235R".*;
    var result = "1.23SR".*;
    const before = ctc.DecodedSequence{ .text = &text, .spans = &old, .confidence = 100, .entropy = 0 };
    const after = ctc.DecodedSequence{ .text = &result, .spans = &new, .confidence = 100, .entropy = 0 };
    const cut = split(codec, before).?;
    try std.testing.expectEqual(@as(usize, 7), cut);
    try std.testing.expect(confirms(codec, before, after, cut));
    new[2].mapping = 4;
    try std.testing.expect(!confirms(codec, before, after, cut));
    new[2].mapping = 3;
    new[0].end_t += 1;
    try std.testing.expect(!confirms(codec, before, after, cut));
}

test "narrow curved codes can change scale without opening a real currency bar" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 42, 22, 240);
    defer src.deinit(a);
    for (2..20) |row| {
        const line = src.rowMut(@intCast(row));
        @memset(line[1..4], 20);
        @memset(line[10..14], 20);
        if (row < 11) @memset(line[26..28], 20) else @memset(line[34..36], 20);
    }
    src.set(6, 19, 20);
    for ([_]u32{ 2, 10, 19 }) |y| @memset(src.rowMut(y)[26..36], 20);
    for (0..2) |_| {
        const field = measure(src, "1.2 §").?;
        const variant = field.withHeadroom().?;
        const view = try variant.sample(a, false);
        defer view.deinit(a);
        try std.testing.expectEqual(@as(u32, 28), view.height);
        try std.testing.expectEqual(@as(u32, 18), view.width);
        try std.testing.expectEqual(src.at(0, 0), view.at(0, 0));
        for (src.pixels) |*px| px.* = 255 - px.*;
    }
    for (2..20) |y| src.set(31, @intCast(y), 20);
    try std.testing.expect(measure(src, "1.2 $") == null);
    try std.testing.expect(measure(src, "1.2 §") == null);
    try std.testing.expect(measure(src, "1.2 8").?.withHeadroom() == null);
}

test "a paired code requires separate ink for a digit and two aligned letters" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 42, 22, 240);
    defer src.deinit(a);
    for (2..20) |row| {
        const line = src.rowMut(@intCast(row));
        @memset(line[2..6], 20);
        if (row < 11) @memset(line[10..12], 20) else @memset(line[18..20], 20);
    }
    for ([_]u32{ 2, 10, 19 }) |y| @memset(src.rowMut(y)[10..20], 20);
    try std.testing.expect(measure(src, "1.235R") == null);
    for (6..20) |row| @memset(src.rowMut(@intCast(row))[22..31], 20);
    try std.testing.expect(measure(src, "1.235R") == null);
    for (2..6) |row| @memset(src.rowMut(@intCast(row))[22..31], 20);
    const pair = measure(src, "1.235R").?;
    try std.testing.expect(pair.paired);
    try std.testing.expect(pair.withHeadroom() == null);
    try std.testing.expectEqual(@as(u32, 21), pair.body.w);
}
