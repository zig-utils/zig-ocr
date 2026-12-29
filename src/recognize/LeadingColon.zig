//! When a line begins with an isolated separator the network can emit
//! the space after it but pool both dots into the leading blank frames.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const projection = @import("projection.zig");
const ctc = @import("ctc.zig");
const Codec = @import("../model/codec.zig").Codec;
const FrameRange = @import("FrameRange.zig");
const Colon = @This();

src: GrayImage,
dots: projection.Bounds,
paper: u8,

pub fn measure(src: GrayImage, text: []const u8) ?Colon {
    if (text.len < 2 or text[0] != ' ' or text[1] == ' ' or src.height < 8) return null;
    var runs = projection.Runs.init(src) orelse return null;
    const dots = runs.next() orelse return null;
    const next = runs.next() orelse return null;
    const h = dots.height();
    const gap = next.start - dots.end;
    if (h < 5 or 5 * h < 2 * src.height or gap * 2 < h or gap > 3 * h or
        !@import("WordGap.zig").twoDots(runs, dots)) return null;
    // Compare both dots to the body of the adjacent word. A cropped
    // i, broken stem or speck high above the baseline is insufficient.
    var body = next;
    while (runs.next()) |run| {
        if (run.start - body.end >= gap) break;
        body.add(run);
    }
    if (2 * h < body.height() or 4 * h > 5 * body.height() or
        3 * @abs(@as(i64, body.bottom) - dots.bottom) > body.height()) return null;
    return .{ .src = src, .dots = dots, .paper = runs.paper };
}

pub fn frames(_: Colon, codec: Codec, dec: ctc.DecodedSequence, steps: usize) ?FrameRange {
    if (dec.spans.len < 2) return null;
    const gap = dec.spans[0];
    if (gap.start_t == 0 or gap.start_t >= steps or !std.mem.eql(u8, gap.text(codec), " ")) return null;
    return .{ .start = 0, .end = gap.start_t };
}

// Keep the vertical alignment in the original line. Tight cropping
// vertically makes the dots fill the input height like a full letter.
pub fn sample(self: Colon, a: std.mem.Allocator, wide: bool) !GrayImage {
    const h = self.src.height;
    const width = if (wide) (h + 2) / 4 else (h + 2) / 5;
    const margin = if (wide) (h + 2) / 5 else (h + 5) / 10;
    const crop = try self.src.crop(a, self.dots.start, 0, self.dots.end - self.dots.start, h);
    defer crop.deinit(a);
    const scaled = try crop.resizeLanczos3(a, width, h);
    defer scaled.deinit(a);
    return scaled.pad(a, margin, 0, margin, 0, self.paper);
}

pub fn accepts(_: Colon, codec: Codec, before: ctc.DecodedSequence, after: ctc.DecodedSequence, window: FrameRange, length: usize) bool {
    if (after.spans.len != before.spans.len + 1 or after.text.len != before.text.len + 1 or
        after.text[0] != ':' or !std.mem.eql(u8, after.text[1..], before.text)) return false;
    const mark = after.spans[0];
    if (mark.end_t >= length or mark.prob < 0.65 or !std.mem.eql(u8, mark.text(codec), ":")) return false;
    for (before.spans, after.spans[1..]) |old, new| {
        if (old.label != new.label or old.mapping != new.mapping or
            old.start_t < window.end or new.start_t < length or
            old.start_t - window.end != new.start_t - length or
            old.end_t - window.end != new.end_t - length) return false;
    }
    return true;
}

// The local tensor has independent padding. Anchor the recovered span
// to the measured dots on the original frame grid before the space.
pub fn project(self: Colon, mark: *ctc.CharSpan, window: FrameRange, steps: usize, scaled: u32, pad: u32) bool {
    const width: u64 = self.src.width;
    const stride = width * (scaled + 2 * @as(u64, pad));
    if (scaled == 0 or window.end == 0) return false;
    const start = ((width * pad + @as(u64, self.dots.start) * scaled) * steps) / stride;
    if (start >= window.end) return false;
    const end = ((width * pad + @as(u64, self.dots.end) * scaled) * steps - 1) / stride;
    mark.start_t = @intCast(start);
    mark.end_t = @intCast(@min(end, window.end - 1));
    return true;
}

test "separate leading dots retain the line height and project before the space" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 42, 20, 230);
    defer img.deinit(a);
    for (2..18) |y| @memset(img.rowMut(@intCast(y))[25..37], 20);
    for ([_]usize{ 6, 7, 8, 15, 16, 17 }) |y| @memset(img.rowMut(@intCast(y))[4..7], 20);
    for (0..2) |_| {
        try std.testing.expect(measure(img, ": AB") == null);
        const mark = measure(img, " AB").?;
        const thin = try mark.sample(a, false);
        defer thin.deinit(a);
        const wide = try mark.sample(a, true);
        defer wide.deinit(a);
        try std.testing.expect(thin.width < wide.width and thin.height == img.height);
        try std.testing.expectEqual(img.at(0, 0), wide.at(0, 0));
        var span = ctc.CharSpan{ .label = 1, .start_t = 0, .end_t = 1, .prob = 1 };
        try std.testing.expect(mark.project(&span, .{ .start = 0, .end = 15 }, 50, 84, 8));
        try std.testing.expectEqual(@as(u32, 8), span.start_t);
        try std.testing.expectEqual(@as(u32, 10), span.end_t);
        try std.testing.expect(!mark.project(&span, .{ .start = 0, .end = 8 }, 50, 84, 8));
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
    for (9..15) |y| img.set(5, @intCast(y), 20);
    try std.testing.expect(measure(img, " AB") == null);
}

test "a recovered colon must precede the exact original space and suffix frames" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = ":", .ids = &.{ 1, 2 } },  .{ .text = " ", .ids = &.{3} },
        .{ .text = "AB", .ids = &.{ 4, 5 } }, .{ .text = "AC", .ids = &.{ 4, 6 } },
    }, 7, .nfc, .kraken);
    defer codec.deinit(a);
    const img = try GrayImage.initFill(a, 16, 10, 240);
    defer img.deinit(a);
    const mark = Colon{ .src = img, .dots = .{}, .paper = 240 };
    var old = [_]ctc.CharSpan{
        .{ .label = 3, .mapping = 1, .start_t = 7, .end_t = 9, .prob = 1 },
        .{ .label = 4, .mapping = 2, .start_t = 10, .end_t = 13, .prob = 1 },
    };
    var new = [_]ctc.CharSpan{
        .{ .label = 1, .mapping = 0, .start_t = 4, .end_t = 8, .prob = 1 },
        .{ .label = 3, .mapping = 1, .start_t = 12, .end_t = 14, .prob = 1 },
        .{ .label = 4, .mapping = 2, .start_t = 15, .end_t = 18, .prob = 1 },
    };
    var left = " AB".*;
    var right = ": AB".*;
    const before = ctc.DecodedSequence{ .text = &left, .spans = &old, .confidence = 98, .entropy = 0 };
    const after = ctc.DecodedSequence{ .text = &right, .spans = &new, .confidence = 95, .entropy = 0 };
    const window = mark.frames(codec, before, 16).?;
    try std.testing.expect(mark.accepts(codec, before, after, window, 12));
    new[2].mapping = 3;
    try std.testing.expect(!mark.accepts(codec, before, after, window, 12));
    new[2].mapping = 2;
    new[1].start_t += 1;
    try std.testing.expect(!mark.accepts(codec, before, after, window, 12));
    old[0].start_t = 0;
    try std.testing.expect(mark.frames(codec, before, 16) == null);
}
