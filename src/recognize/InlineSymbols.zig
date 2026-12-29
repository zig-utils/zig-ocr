//! Read symbols from their original ink between aligned CTC tokens.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const Codec = @import("../model/codec.zig").Codec;
const ctc = @import("ctc.zig");
const projection = @import("projection.zig");
const Field = @import("GlyphField.zig");
const Symbol = @import("PrintSymbol.zig");
const limit = 32;

const Glyph = struct {
    index: usize,
    ink: projection.Bounds,
};

fn numericGroup(text: []const u8, i: usize) bool {
    if (i == 0 or i + 1 >= text.len or !std.ascii.isDigit(text[i - 1]) or !std.ascii.isDigit(text[i + 1])) return false;
    // A decimal point alone does not establish a time. Require another
    // separator with a two-digit group between the two.
    return (i >= 3 and std.ascii.isDigit(text[i - 2]) and (text[i - 3] == ':' or text[i - 3] == '.')) or
        (i + 3 < text.len and std.ascii.isDigit(text[i + 2]) and (text[i + 3] == ':' or text[i + 3] == '.'));
}

// One byte per token. Non-ASCII tokens are opaque to ASCII context tests.
fn plausible(text: []const u8, i: usize, proposed: u8, height: u32, body: u32) bool {
    const old = text[i];
    const left = if (i == 0) ' ' else text[i - 1];
    const right = if (i + 1 == text.len) ' ' else text[i + 1];
    const edge = left == ' ' or right == ' ';
    const number = std.ascii.isDigit(left) or std.ascii.isDigit(right);
    if (old == proposed) return false;
    // A split or merged glyph can assign the same mark to an adjacent
    // peak. Keep repeated stars, which each carry independent ink.
    if (proposed != '*' and (left == proposed or right == proposed)) return false;
    if (proposed == ':') {
        if (old == '.') return numericGroup(text, i);
        return edge and !(number and std.ascii.isDigit(old));
    }
    if (old == '.' or old == ',' or old == ':') return false;
    if (proposed == '-') return !std.ascii.isAlphanumeric(old) and height * 2 < body;
    if (proposed == '*') return height * 3 >= body and !(std.ascii.isAlphabetic(left) and std.ascii.isLower(right));
    if (height * 2 < body) return false;
    return switch (proposed) {
        '/' => edge and number,
        // Currency attaches to the outside of an amount. A stroke
        // crossing a digit in a longer number is not a currency prefix.
        '$' => (std.ascii.isDigit(right) and std.mem.indexOfScalar(u8, " (:=+-", left) != null) or
            (std.ascii.isDigit(left) and std.mem.indexOfScalar(u8, " )", right) != null),
        '%' => std.ascii.isDigit(left) or (right == ' ' and std.ascii.isAlphabetic(left)),
        '+' => !(std.ascii.isAlphabetic(left) and std.ascii.isAlphabetic(right)),
        '?' => std.ascii.isAlphabetic(left) and right == ' ',
        '&' => std.ascii.isUpper(left) or std.ascii.isUpper(right) or (left == ' ' and right == ' ') or
            (left == '.' and right == '.' and i >= 2 and std.ascii.isUpper(text[i - 2])),
        '@' => edge or std.ascii.isDigit(right) or (std.ascii.isUpper(left) and std.ascii.isUpper(right)),
        '#' => true,
        else => false,
    };
}

// The small patches classified as a colon or dash can be fragments
// of a clipped bracket, an underline, or noise above the body.
fn positioned(mark: u8, ink: projection.Bounds, body: projection.Bounds, width: u32) bool {
    const h = body.height();
    return switch (mark) {
        ':' => ink.start > 0 and ink.end < width and ink.height() * 3 >= h,
        '-' => (ink.end - ink.start) * 4 >= h and
            4 * (ink.top - body.top) >= h and 2 * (ink.bottom + ink.top - 2 * body.top) <= 3 * h,
        else => true,
    };
}

// A form rule through a character can add what looks like a vertical
// stem. If the stroke continues to both edges there is no visible end
// from which to establish that it belongs to the glyph.
fn throughStroke(runs: projection.Runs, ink: projection.Bounds) bool {
    if (ink.top != 0 or ink.bottom != runs.src.height) return false;
    for (ink.start..ink.end) |x| {
        for (0..runs.src.height) |y| {
            if (!runs.ink(runs.src.row(@intCast(y))[x])) break;
        } else return true;
    }
    return false;
}

pub fn recognize(a: std.mem.Allocator, tmp: std.mem.Allocator, src: GrayImage, codec: Codec, line: ctc.DecodedSequence, grid: Field.Grid) !?ctc.DecodedSequence {
    if (line.spans.len < 2 or line.spans.len > limit or
        src.height < 6 or src.height > 96 or src.width > 40 * src.height) return null;
    if (!Field.hasUncertain(line.spans)) return null;
    var runs = projection.Runs.init(src) orelse return null;
    var glyphs: [limit]Glyph = undefined;
    var text: [limit]u8 = undefined;
    var count: usize = 0;
    var offset: usize = 0;
    var tallest: u32 = 0;
    var body: projection.Bounds = .{};
    for (line.spans, 0..) |token, index| {
        const bytes = Field.singleToken(token, codec, line.text[offset..]) orelse return null;
        offset += bytes.len;
        text[index] = bytes[0];
        if (bytes[0] == ' ') continue;
        const ink = runs.next() orelse return null;
        glyphs[count] = .{ .index = index, .ink = ink };
        count += 1;
        tallest = @max(tallest, ink.height());
        body.add(ink);
    }
    if (offset != line.text.len or count < 2 or runs.next() != null) return null;
    for (glyphs[0..count]) |g| {
        if (!grid.alignedToken(line.spans, g.index, src.width, tallest / 4, g.ink)) return null;
    }

    var revised: [limit]ctc.CharSpan = undefined;
    var changed = false;
    for (glyphs[0..count], 0..) |g, k| {
        const token = line.spans[g.index];
        if (token.prob >= 0.99 or @max(g.ink.height(), g.ink.end - g.ink.start) < 4 or throughStroke(runs, g.ink)) continue;
        const left = if (k == 0) 0 else (glyphs[k - 1].ink.end + g.ink.start) / 2;
        const right = if (k + 1 == count) src.width else (g.ink.end + glyphs[k + 1].ink.start + 1) / 2;
        const crop = try src.crop(tmp, left, 0, right - left, src.height);
        defer crop.deinit(tmp);
        const symbol = Symbol.embedded(crop, runs.dark) orelse continue;
        if (!positioned(symbol.byte, g.ink, body, src.width) or
            !plausible(text[0..line.spans.len], g.index, symbol.byte, g.ink.height(), tallest)) continue;
        const replacement = symbol.span(codec, token) orelse continue;
        if (!changed) @memcpy(revised[0..line.spans.len], line.spans);
        changed = true;
        revised[g.index] = replacement;
    }
    if (!changed) return null;
    return try Field.assemble(a, codec, revised[0..line.spans.len], line.entropy);
}

test "embedded symbols preserve spaces, multi-ID mappings and the original frame grid" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "☐", .ids = &.{1} },
        .{ .text = "#", .ids = &.{ 2, 3 } },
        .{ .text = " ", .ids = &.{4} },
        .{ .text = "1", .ids = &.{5} },
        .{ .text = "11", .ids = &.{ 2, 4 } },
    }, 6, .nfc, .kraken);
    defer codec.deinit(a);
    var src = try GrayImage.initFill(a, 44, 20, 230);
    defer src.deinit(a);
    for (4..16) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[40..42], 30);
        for ([_]usize{ 0, 18 }) |x| {
            @memset(row[x + 6 .. x + 8], 30);
            @memset(row[x + 10 .. x + 12], 30);
            if (y == 7 or y == 8 or y == 11 or y == 12) @memset(row[x + 3 .. x + 15], 30);
        }
    }
    var bytes = "☐☐ 1".*;
    var tokens = [_]ctc.CharSpan{
        .{ .label = 1, .mapping = 0, .start_t = 6, .end_t = 9, .prob = 0.45 },
        .{ .label = 1, .mapping = 0, .start_t = 25, .end_t = 29, .prob = 0.68 },
        .{ .label = 4, .mapping = 2, .start_t = 34, .end_t = 35, .prob = 0.92 },
        .{ .label = 5, .mapping = 3, .start_t = 40, .end_t = 41, .prob = 1 },
    };
    const before = ctc.DecodedSequence{ .text = &bytes, .spans = &tokens, .confidence = ctc.computeConfidence(&tokens), .entropy = 0.03 };
    const grid = Field.Grid{ .steps = src.width, .scaled = src.width, .pad = 0 };
    for (0..2) |_| {
        const after = (try recognize(a, a, src, codec, before, grid)).?;
        defer after.deinit(a);
        try std.testing.expectEqualStrings("## 1", after.text);
        try std.testing.expectEqualStrings("☐☐ 1", before.text);
        try std.testing.expectEqual(before.entropy, after.entropy);
        try std.testing.expect(after.confidence > before.confidence);
        for (tokens, after.spans, 0..) |old, new, i| {
            try std.testing.expectEqual(old.start_t, new.start_t);
            try std.testing.expectEqual(old.end_t, new.end_t);
            if (i < 2) try std.testing.expectEqualSlices(u32, &.{ 2, 3 }, new.ids(codec)) else try std.testing.expectEqualDeep(old, new);
        }
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    const saved = tokens;
    for (&tokens) |*token| token.prob = 1;
    try std.testing.expect(try recognize(a, a, src, codec, before, grid) == null);
    tokens[1].prob = 0.97;
    var rounded = before;
    rounded.confidence = ctc.computeConfidence(&tokens);
    try std.testing.expectEqual(@as(u8, 99), rounded.confidence);
    const verified = (try recognize(a, a, src, codec, rounded, grid)).?;
    defer verified.deinit(a);
    try std.testing.expectEqualStrings("☐# 1", verified.text);
    try std.testing.expectEqualDeep(tokens[0], verified.spans[0]);
    tokens = saved;
    tokens[3].mapping = 4;
    try std.testing.expect(try recognize(a, a, src, codec, before, grid) == null);
    tokens[3].mapping = 3;
    tokens[3].start_t = 30;
    tokens[3].end_t = 31;
    try std.testing.expect(try recognize(a, a, src, codec, before, grid) == null);
}

test "symbol context keeps decimal points, letter strokes and existing separators" {
    try std.testing.expect(plausible("10.35.42", 2, ':', 8, 13));
    try std.testing.expect(plausible("10:35.42", 5, ':', 9, 13));
    try std.testing.expect(!plausible("12.00", 2, ':', 8, 13));
    try std.testing.expect(!plausible("8.50", 1, '*', 5, 15));
    try std.testing.expect(!plausible("addition", 4, '+', 7, 8));
    try std.testing.expect(!plausible("sell", 0, '$', 8, 8));
    try std.testing.expect(!plausible("NAME:", 3, ':', 6, 9));
    try std.testing.expect(plausible("A.8.B.", 2, '&', 12, 13));
    try std.testing.expect(!plausible("4.8.2", 2, '&', 12, 13));
    try std.testing.expect(plausible("R8D", 1, '&', 12, 13));
    try std.testing.expect(plausible("481", 0, '$', 13, 13));
    try std.testing.expect(plausible("Fee:58.20", 4, '$', 12, 14));
    try std.testing.expect(!plausible("7856", 2, '$', 14, 14));
    try std.testing.expect(!plausible("785/6", 2, '$', 14, 14));
}

test "narrow marks need intact side margins and a dash near the body center" {
    const body = projection.Bounds{ .start = 0, .top = 3, .end = 41, .bottom = 23 };
    try std.testing.expect(positioned('-', .{ .start = 3, .end = 11, .top = 12, .bottom = 14 }, body, 43));
    try std.testing.expect(!positioned('-', .{ .start = 3, .end = 11, .top = 20, .bottom = 23 }, body, 43));
    try std.testing.expect(!positioned('-', .{ .start = 3, .end = 6, .top = 12, .bottom = 14 }, body, 43));
    try std.testing.expect(positioned(':', .{ .start = 1, .end = 4, .top = 7, .bottom = 22 }, body, 43));
    try std.testing.expect(!positioned(':', .{ .start = 0, .end = 2, .top = 7, .bottom = 22 }, body, 43));
    try std.testing.expect(!positioned(':', .{ .start = 41, .end = 43, .top = 7, .bottom = 22 }, body, 43));
}

test "an unbroken vertical rule across a glyph has no observed endpoints" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 14, 18, 230);
    defer src.deinit(a);
    for (0..18) |y| src.set(6, @intCast(y), 20);
    for ([_]u32{ 2, 8, 15 }) |y| @memset(src.rowMut(y)[3..11], 20);
    for (0..2) |_| {
        var runs = projection.Runs.init(src).?;
        const ink = runs.next().?;
        try std.testing.expect(throughStroke(runs, ink));
        src.set(6, 12, runs.paper);
        try std.testing.expect(!throughStroke(runs, ink));
        src.set(6, 12, src.row(11)[6]);
        for (src.pixels) |*px| px.* = 255 - px.*;
    }
}
