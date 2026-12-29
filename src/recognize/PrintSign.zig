//! A short leading bar can disappear into CTC blank frames even at
//! high line confidence. It can also receive a peak of its own.
//! Distinguish these cases by aligning every digit to a separate run.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const Codec = @import("../model/codec.zig").Codec;
const ctc = @import("ctc.zig");
const projection = @import("projection.zig");
const Field = @import("GlyphField.zig");
const Symbol = @import("PrintSymbol.zig");
const limit = 24;

fn numeric(text: []const u8) bool {
    if (text.len == 0 or text.len > limit or !std.ascii.isDigit(text[0])) return false;
    var separated = false;
    for (text, 0..) |byte, i| {
        if (std.ascii.isDigit(byte)) continue;
        if (byte == ')' and i + 1 == text.len) return std.ascii.isDigit(text[i - 1]);
        if (separated or (byte != '.' and byte != ',')) return false;
        separated = true;
    }
    return true;
}

pub fn recognize(a: std.mem.Allocator, tmp: std.mem.Allocator, src: GrayImage, codec: Codec, line: ctc.DecodedSequence, grid: Field.Grid) !?ctc.DecodedSequence {
    const text = line.text;
    if (line.spans.len != text.len or text.len == 0 or text.len > limit or
        src.height < 6 or src.height > 96 or src.width > 40 * src.height) return null;
    const missing = numeric(text);
    const aligned = (std.ascii.isDigit(text[0]) or text[0] == '~' or text[0] == '=') and numeric(text[1..]);
    if (!missing and !aligned) return null;
    var runs = projection.Runs.init(src) orelse return null;
    const sign = runs.next() orelse return null;
    const width = sign.end - sign.start;
    if (width < 4 or width < 2 * sign.height()) return null;
    var cells: [limit]projection.Bounds = undefined;
    var count: usize = 0;
    while (runs.next()) |glyph| {
        if (count == line.spans.len) return null;
        cells[count] = glyph;
        count += 1;
    }
    const skip = line.spans.len - count;
    if (skip > 1 or (if (skip == 0) !missing else !aligned)) return null;
    for (line.spans, text) |token, byte| {
        if (!std.mem.eql(u8, token.text(codec), &.{byte})) return null;
    }
    const glyphs = cells[0..count];
    var digits = projection.Bounds{};
    for (glyphs, text[skip..]) |glyph, byte| {
        if (std.ascii.isDigit(byte)) digits.add(glyph);
    }
    const h = digits.height();
    if (h < 6 or 4 * width < h or width > h or 3 * sign.height() > h or 2 * (digits.start - sign.end) > h) return null;
    if (sign.top <= digits.top or sign.bottom >= digits.bottom) return null;
    const center = sign.top + sign.bottom - 2 * digits.top;
    if (2 * center < h or 2 * center > 3 * h) return null;
    for (glyphs, text[skip..], line.spans[skip..]) |glyph, byte, token| {
        if (!grid.overlaps(token, src.width, h / 4, glyph)) return null;
        if (byte == '.' or byte == ',') {
            if (2 * glyph.height() > h or 2 * glyph.top < digits.top + digits.bottom) return null;
        } else if (3 * glyph.height() < 2 * h) return null;
    }
    if (skip == 1 and !grid.alignedToken(line.spans, 0, src.width, h / 4, sign)) return null;
    const crop = try src.crop(tmp, 0, 0, (sign.end + digits.start + 1) / 2, src.height);
    defer crop.deinit(tmp);
    const symbol = Symbol.embedded(crop, runs.dark) orelse return null;
    if (symbol.byte != '-') return null;
    var revised: [limit + 1]ctc.CharSpan = undefined;
    revised[0] = symbol.span(codec, line.spans[0]) orelse return null;
    if (skip == 0) {
        const frames = projection.frames(src.width, sign, grid.steps, grid.scaled, grid.pad, line.spans[0].start_t) orelse return null;
        revised[0].start_t = @intCast(frames.start);
        revised[0].end_t = @intCast(frames.end - 1);
    }
    @memcpy(revised[1..][0..count], line.spans[skip..]);
    return try Field.assemble(a, codec, revised[0 .. 1 + count], line.entropy);
}

test "an observed leading bar needs its own frames and an intact number" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "-", .ids = &.{ 1, 2 } },
        .{ .text = "1", .ids = &.{3} },
        .{ .text = "2", .ids = &.{4} },
    }, 5, .nfc, .kraken);
    defer codec.deinit(a);
    var src = try GrayImage.initFill(a, 32, 24, 240);
    defer src.deinit(a);
    for (3..21) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[14..17], 15);
        @memset(row[23..26], 15);
        if (y == 11 or y == 12) @memset(row[0..10], 15);
    }
    var text = "11".*;
    var spans = [_]ctc.CharSpan{
        .{ .label = 3, .mapping = 1, .start_t = 14, .end_t = 16, .prob = 1 },
        .{ .label = 3, .mapping = 1, .start_t = 23, .end_t = 25, .prob = 1 },
    };
    const before = ctc.DecodedSequence{ .text = &text, .spans = &spans, .confidence = 100, .entropy = 0 };
    const grid = Field.Grid{ .scaled = src.width, .steps = src.width, .pad = 0 };
    for (0..2) |_| {
        const after = (try recognize(a, a, src, codec, before, grid)).?;
        defer after.deinit(a);
        try std.testing.expectEqualStrings("-11", after.text);
        try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, after.spans[0].ids(codec));
        try std.testing.expectEqual(@as(u32, 9), after.spans[0].end_t);
        try std.testing.expectEqualDeep(before.spans, after.spans[1..]);
        for (src.pixels) |*px| px.* = 255 - px.*;
    }
    var misread = "211".*;
    var peaks = [_]ctc.CharSpan{
        .{ .label = 4, .mapping = 2, .start_t = 2, .end_t = 4, .prob = 0.7 },
        spans[0],
        spans[1],
    };
    var substitution = before;
    substitution.text = &misread;
    substitution.spans = &peaks;
    const corrected = (try recognize(a, a, src, codec, substitution, grid)).?;
    defer corrected.deinit(a);
    try std.testing.expectEqualStrings("-11", corrected.text);
    try std.testing.expectEqual(peaks[0].end_t, corrected.spans[0].end_t);
    try std.testing.expectEqualDeep(before.spans, corrected.spans[1..]);
    spans[0].start_t = 0;
    try std.testing.expect(try recognize(a, a, src, codec, before, grid) == null);
    spans[0].start_t = 14;
    for (11..13) |y| @memset(src.rowMut(@intCast(y))[0..10], 240);
    for (19..21) |y| @memset(src.rowMut(@intCast(y))[0..10], 15);
    try std.testing.expect(try recognize(a, a, src, codec, before, grid) == null);
    try std.testing.expect(!numeric("-11"));
    try std.testing.expect(!numeric("11/12"));
    try std.testing.expect(numeric("12.30"));
}
