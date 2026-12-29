//! Compare uncertain CTC peaks with the ink of individual glyphs.
//! A split or joined glyph must not shift the rest of the alignment.
const std = @import("std");
const ctc = @import("ctc.zig");
const Codec = @import("../model/codec.zig").Codec;
const projection = @import("projection.zig");
const GrayImage = @import("../image/Image.zig").GrayImage;
const Symbol = @import("PrintSymbol.zig");
const Field = @This();
const limit = 24;

const Kind = enum { sign, separator, digit, unknown, letter };
const Cell = struct {
    kind: Kind,
    ink: projection.Bounds = .{},
    offset: usize,
};

cells: [limit]Cell = undefined,
len: usize,
mixed: bool = false,

/// Every source glyph must map to exactly one Unicode scalar. A
/// multi-ID codec entry can still resolve to a single scalar.
pub fn singleToken(token: ctc.CharSpan, codec: Codec, remaining: []const u8) ?[]const u8 {
    const text = token.text(codec);
    if (text.len == 0 or (std.unicode.utf8ByteSequenceLength(text[0]) catch return null) != text.len or
        !std.mem.startsWith(u8, remaining, text)) return null;
    return text;
}

// Rounding the average confidence of a line can hide an uncertain
// token, especially between strong peaks in a long word.
pub fn hasUncertain(spans: []const ctc.CharSpan) bool {
    for (spans) |token| if (token.prob < 0.99) return true;
    return false;
}

fn parse(codec: Codec, line: ctc.DecodedSequence) ?Field {
    if (line.spans.len < 2 or line.spans.len > limit) return null;
    var result = Field{ .len = line.spans.len };
    // Word and number hypotheses are disjoint. A word needs two
    // other Latin letters even if a symbol replaced one of its letters.
    var letters: usize = 0;
    for (line.text) |byte| letters += @intFromBool(std.ascii.isAlphabetic(byte));
    const word = result.len >= 3 and letters + 1 >= result.len;
    var offset: usize = 0;
    var digits: usize = 0;
    var separator = false;
    for (line.spans, 0..) |span, i| {
        const text = singleToken(span, codec, line.text[offset..]) orelse return null;
        const kind: Kind = if (word) blk: {
            if (std.ascii.isWhitespace(text[0])) return null;
            break :blk .letter;
        } else switch (text[0]) {
            '0'...'9' => blk: {
                digits += 1;
                break :blk .digit;
            },
            '-', '+' => if (i == 0) .sign else return null,
            '.', ',' => blk: {
                if (separator or i == 0 or i + 1 == result.len or result.cells[i - 1].kind == .sign) return null;
                separator = true;
                break :blk .separator;
            },
            ' ', '/', '\t', '\n' => return null,
            else => blk: {
                if (result.mixed) return null;
                result.mixed = true;
                break :blk .unknown;
            },
        };
        result.cells[i] = .{ .kind = kind, .offset = offset };
        offset += text.len;
    }
    if (offset != line.text.len or (!word and digits < 2)) return null;
    return result;
}

pub const Grid = struct {
    steps: usize,
    scaled: u32,
    pad: u32,

    pub fn overlaps(grid: Grid, token: ctc.CharSpan, width: u32, margin: u32, glyph: projection.Bounds) bool {
        const peak = projection.columns(width, margin, token.start_t, token.end_t, grid.steps, grid.scaled, grid.pad) orelse return false;
        return peak.end > glyph.start and peak.start < glyph.end;
    }

    // Some recurrent models emit the first label entirely in the
    // left padding. A CTC blank contributes no additional label.
    // Accept the first ink run in that gap only when it fits entirely
    // before the next peak. All other peaks must align independently.
    pub fn alignedToken(grid: Grid, tokens: []const ctc.CharSpan, i: usize, width: u32, margin: u32, glyph: projection.Bounds) bool {
        const token = tokens[i];
        if (grid.overlaps(token, width, margin, glyph)) return true;
        if (i != 0 or token.start_t != 0 or grid.pad == 0 or tokens.len < 2) return false;
        const next = tokens[1].start_t;
        if (next <= token.end_t or next >= grid.steps or grid.scaled == 0) return false;
        const stride = @as(u64, grid.scaled) + 2 * @as(u64, grid.pad);
        const offset = @as(u64, grid.pad) * grid.steps;
        if (stride * (token.end_t + 1) > offset) return false;
        const span = projection.frames(width, glyph, grid.steps, grid.scaled, grid.pad, grid.steps) orelse return false;
        return span.end <= next;
    }
};

test "a first peak in left padding can precede its ink but cannot cross the next peak" {
    const grid = Grid{ .steps = 33, .scaled = 100, .pad = 16 };
    const glyph = projection.Bounds{ .start = 8, .end = 16 };
    var tokens = [_]ctc.CharSpan{
        .{ .label = 1, .start_t = 0, .end_t = 0, .prob = 1 },
        .{ .label = 2, .start_t = 8, .end_t = 8, .prob = 1 },
    };
    try std.testing.expect(grid.alignedToken(&tokens, 0, 100, 0, glyph));
    try std.testing.expect(!grid.alignedToken(tokens[0..1], 0, 100, 0, glyph));
    tokens[1].start_t = 7;
    try std.testing.expect(!grid.alignedToken(&tokens, 0, 100, 0, glyph));
    tokens[1].start_t = 8;
    tokens[0].end_t = 4;
    try std.testing.expect(!grid.alignedToken(&tokens, 0, 100, 0, glyph));
    tokens[0].start_t = 1;
    tokens[0].end_t = 1;
    try std.testing.expect(!grid.alignedToken(&tokens, 0, 100, 0, glyph));
}

fn aligned(self: *Field, runs: projection.Runs, spans: []const ctc.CharSpan, grid: Grid) bool {
    var parts = runs;
    var body: projection.Bounds = .{};
    var shortest = runs.src.height;
    var widest: u32 = 0;
    const cells = self.cells[0..self.len];
    for (cells) |*cell| {
        const part = parts.next() orelse return false;
        cell.ink = part;
        if (cell.kind == .sign or cell.kind == .separator) continue;
        body.add(part);
        shortest = @min(shortest, part.height());
        widest = @max(widest, part.end - part.start);
    }
    if (parts.next() != null) return false;
    const h = body.height();
    if (h < 7) return false;
    if (cells[0].kind == .letter) {
        // Descenders and ascenders can make a line almost twice as
        // tall as the lowercase letters between them.
        if (shortest < 5 or 2 * shortest < h) return false;
    } else if (3 * shortest < 2 * h or widest > h) return false;
    for (cells, 0..) |cell, i| {
        const glyph = cell.ink;
        if (!grid.alignedToken(spans, i, runs.src.width, h / 4, glyph)) return false;
        switch (cell.kind) {
            .sign => if (2 * glyph.height() > h or glyph.top < body.top or glyph.bottom > body.bottom) return false,
            .separator => if (2 * glyph.height() > h or 2 * glyph.top < body.top + body.bottom) return false,
            .letter => if (glyph.end - glyph.start > 2 * glyph.height()) return false,
            .digit, .unknown => if (glyph.top - body.top > h / 4 or body.bottom - glyph.bottom > h / 4) return false,
        }
    }
    return true;
}

fn crop(self: *const Field, a: std.mem.Allocator, src: GrayImage, index: usize) !GrayImage {
    const glyph = self.cells[index].ink;
    const left = if (index == 0) 0 else (self.cells[index - 1].ink.end + glyph.start) / 2;
    const right = if (index + 1 == self.len) src.width else (glyph.end + self.cells[index + 1].ink.start + 1) / 2;
    return src.crop(a, left, 0, right - left, src.height);
}

const Change = struct { index: usize, symbol: Symbol };

fn number(self: *const Field, tmp: std.mem.Allocator, runs: projection.Runs, line: ctc.DecodedSequence) !?Change {
    var change: ?Change = null;
    var corroborated = false;
    for (self.cells[0..self.len], line.spans, 0..) |cell, token, index| {
        if (cell.kind == .sign or cell.kind == .separator) continue;
        const view = try self.crop(tmp, runs.src, index);
        defer view.deinit(tmp);
        const digit = Symbol.readGlyph(view, runs.dark, .numeric, 0.90) orelse continue;
        if (line.text[cell.offset] == digit.byte) {
            corroborated = true;
            continue;
        }
        if (digit.prob < 0.99 or token.prob >= 0.99 or (self.mixed and cell.kind != .unknown)) continue;
        // Multiple disagreements may indicate an alignment error.
        if (change != null) return null;
        change = .{ .index = index, .symbol = digit };
    }
    const result = change orelse return null;
    // A field classifier sees no letters during training. A prefix
    // such as B in B164 needs explicit letter-versus-digit evidence.
    if (!self.mixed and corroborated and result.symbol.prob >= 0.999) return result;
    const view = try self.crop(tmp, runs.src, result.index);
    defer view.deinit(tmp);
    const other = Symbol.readGlyph(view, runs.dark, .digit, 0.90) orelse return null;
    if (other.byte != result.symbol.byte) return null;
    return result;
}

fn tall(byte: u8) bool {
    return std.ascii.isUpper(byte) or std.mem.indexOfScalar(u8, "bdfhijklt", byte) != null;
}

fn descends(byte: u8) bool {
    return std.mem.indexOfScalar(u8, "gjpqy", byte) != null;
}

// Normalization removes the baseline and the height difference between
// capitals and lowercase. Check the proposed letter against its neighbors
// in source pixels. A short letter cannot establish the cap line.
fn fitsWord(self: *const Field, text: []const u8, change: Change) bool {
    const candidate = change.symbol.byte;
    const ink = self.cells[change.index].ink;
    const slack = @max(1, ink.height() / 6);
    var upper: usize = 0;
    for (self.cells[0..self.len], 0..) |cell, i| {
        const byte = if (change.index == i) candidate else text[cell.offset];
        if (!std.ascii.isAlphabetic(byte)) return false;
        if (std.ascii.isUpper(byte)) upper += 1;
        if (change.index == i) continue;
        const other = cell.ink;
        if (tall(candidate) == tall(byte)) {
            if (@abs(@as(i64, ink.top) - other.top) > slack) return false;
        } else if (tall(candidate)) {
            if (ink.top > other.top or (ink.top == other.top and std.ascii.isUpper(candidate))) return false;
        } else if (ink.top < other.top) return false;
        if (descends(candidate) == descends(byte)) {
            if (@abs(@as(i64, ink.bottom) - other.bottom) > slack) return false;
        } else if (descends(candidate)) {
            if (ink.bottom <= other.bottom) return false;
        } else if (ink.bottom >= other.bottom) return false;
    }
    const first = if (change.index == 0) candidate else text[0];
    return upper == 0 or upper == self.len or (upper == 1 and std.ascii.isUpper(first));
}

fn lettersInWord(self: *const Field, tmp: std.mem.Allocator, runs: projection.Runs, line: ctc.DecodedSequence) !?Change {
    var change: ?Change = null;
    var matches: usize = 0;
    for (self.cells[0..self.len], line.spans, 0..) |cell, token, i| {
        const view = try self.crop(tmp, runs.src, i);
        defer view.deinit(tmp);
        const letter = Symbol.readGlyph(view, runs.dark, .letter, 0.80) orelse continue;
        const prior = line.text[cell.offset];
        if (letter.byte == prior) {
            matches += 1;
            continue;
        }
        // A second disagreement weakens the evidence for one glyph
        // per peak. A tight glyph alone cannot decide a case change.
        if (change != null or letter.prob < 0.999 or token.prob >= 0.99 or
            std.ascii.toLower(letter.byte) == std.ascii.toLower(prior)) return null;
        // When the crop ends at the foot of the glyph, the missing
        // rows could contain a descender or a lower serif. In this
        // case a high score for the visible stem is insufficient.
        if (cell.ink.bottom == runs.src.height) return null;
        change = .{ .index = i, .symbol = letter };
    }
    const result = change orelse return null;
    if (matches < 2 or !self.fitsWord(line.text, result)) return null;
    return result;
}

pub fn recognize(a: std.mem.Allocator, tmp: std.mem.Allocator, src: GrayImage, codec: Codec, line: ctc.DecodedSequence, grid: Grid) !?ctc.DecodedSequence {
    if (src.height < 7 or src.height > 96 or src.width > limit * src.height) return null;
    var field = parse(codec, line) orelse return null;
    if (!hasUncertain(line.spans)) return null;
    const runs = projection.Runs.init(src) orelse return null;
    if (!field.aligned(runs, line.spans, grid)) return null;
    const change = (if (field.cells[0].kind == .letter)
        try field.lettersInWord(tmp, runs, line)
    else
        try field.number(tmp, runs, line)) orelse return null;
    const i = change.index;
    const old = line.spans[i];
    const token = change.symbol.span(codec, old) orelse return null;
    var tokens: [limit]ctc.CharSpan = undefined;
    const revised = tokens[0..field.len];
    @memcpy(revised, line.spans);
    revised[i] = token;
    return try assemble(a, codec, revised, line.entropy);
}

/// Rebuild text from the verified token sequence. UTF-8 byte lengths
/// can change independently of the number of frames or labels per token.
pub fn assemble(a: std.mem.Allocator, codec: Codec, tokens: []const ctc.CharSpan, entropy: f32) !ctc.DecodedSequence {
    const spans = try a.dupe(ctc.CharSpan, tokens);
    errdefer a.free(spans);
    var length: usize = 0;
    for (tokens) |token| length += token.text(codec).len;
    const text = try a.alloc(u8, length);
    var offset: usize = 0;
    for (tokens) |token| {
        const bytes = token.text(codec);
        @memcpy(text[offset..][0..bytes.len], bytes);
        offset += bytes.len;
    }
    return .{ .spans = spans, .text = text, .confidence = ctc.computeConfidence(spans), .entropy = entropy };
}

test "a signed decimal preserves neighboring frames, multibyte offsets and multi-ID digits" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "-", .ids = &.{1} },
        .{ .text = "5", .ids = &.{ 2, 3 } },
        .{ .text = ".", .ids = &.{4} },
        .{ .text = "§", .ids = &.{5} },
    }, 6, .nfc, .kraken);
    defer codec.deinit(a);
    var src = try GrayImage.initFill(a, 40, 15, 255);
    defer src.deinit(a);
    @memset(src.rowMut(7)[1..6], 0);
    @memset(src.rowMut(12)[17..19], 0);
    for ([_]u32{ 8, 21, 31 }) |x| {
        for ([_][]const u8{
            ".######", ".######", ".##....", "##.....", "#####..", "##..##.",
            ".....##", ".....##", "##...##", ".##.##.", "..###..",
        }, 2..) |row, y| {
            for (row, 0..) |v, i| if (v == '#') {
                src.set(x + @as(u32, @intCast(i)), @intCast(y), 0);
            };
        }
    }
    var bytes = "-5.§5".*;
    var tokens = [_]ctc.CharSpan{
        .{ .label = 1, .mapping = 0, .start_t = 3, .end_t = 4, .prob = 0.92 },
        .{ .label = 2, .mapping = 1, .start_t = 10, .end_t = 11, .prob = 0.95 },
        .{ .label = 4, .mapping = 2, .start_t = 17, .end_t = 17, .prob = 0.94 },
        .{ .label = 5, .mapping = 3, .start_t = 24, .end_t = 25, .prob = 0.21 },
        .{ .label = 2, .mapping = 1, .start_t = 34, .end_t = 35, .prob = 0.95 },
    };
    const before = ctc.DecodedSequence{ .text = &bytes, .spans = &tokens, .confidence = ctc.computeConfidence(&tokens), .entropy = 0.06 };
    const grid = Grid{ .steps = src.width, .scaled = src.width, .pad = 0 };
    const after = (try recognize(a, a, src, codec, before, grid)).?;
    defer after.deinit(a);
    try std.testing.expectEqualStrings("-5.55", after.text);
    try std.testing.expectEqualStrings("-5.§5", before.text);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3 }, after.spans[3].ids(codec));
    try std.testing.expectEqual(before.entropy, after.entropy);
    try std.testing.expect(after.confidence > before.confidence);
    for (tokens, after.spans, 0..) |old, new, i| {
        try std.testing.expectEqual(old.start_t, new.start_t);
        try std.testing.expectEqual(old.end_t, new.end_t);
        if (i != 3) try std.testing.expectEqualDeep(old, new);
    }

    // Four strong neighbors hide an uncertain digit in the rounded mean.
    const saved = tokens;
    for (&tokens) |*token| token.prob = 1;
    tokens[3].prob = 0.98;
    var rounded = before;
    rounded.confidence = ctc.computeConfidence(&tokens);
    try std.testing.expectEqual(@as(u8, 100), rounded.confidence);
    const verified = (try recognize(a, a, src, codec, rounded, grid)).?;
    defer verified.deinit(a);
    try std.testing.expectEqualStrings("-5.55", verified.text);
    tokens = saved;
    tokens[3].prob = 1;
    try std.testing.expect(try recognize(a, a, src, codec, before, grid) == null);
    tokens[3].prob = 0.21;
    tokens[0].start_t = 10;
    tokens[0].end_t = 11;
    try std.testing.expect(try recognize(a, a, src, codec, before, grid) == null);
    tokens[0].start_t = 3;
    tokens[0].end_t = 4;
    src.set(29, 8, 0);
    try std.testing.expect(try recognize(a, a, src, codec, before, grid) == null);
    @memset(src.rowMut(8)[27..37], 0);
    try std.testing.expect(try recognize(a, a, src, codec, before, grid) == null);
}

test "a letter substitution needs two corroborating neighbors and an uncertain aligned peak" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "T", .ids = &.{1} },
        .{ .text = "H", .ids = &.{ 2, 3 } },
        .{ .text = "E", .ids = &.{4} },
        .{ .text = "¢", .ids = &.{5} },
        .{ .text = "h", .ids = &.{6} },
    }, 7, .nfc, .kraken);
    defer codec.deinit(a);
    var src = try GrayImage.initFill(a, 36, 16, 245);
    defer src.deinit(a);
    for (2..14) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[5..7], 5);
        @memset(row[14..16], 5);
        @memset(row[20..22], 5);
        @memset(row[26..28], 5);
        if (y < 4) @memset(row[2..10], 5);
        if (y < 4 or y >= 12) @memset(row[26..34], 5);
        if (y == 7 or y == 8) {
            @memset(row[14..22], 5);
            @memset(row[26..33], 5);
        }
    }
    var bytes = "T¢E".*;
    var tokens = [_]ctc.CharSpan{
        .{ .label = 1, .mapping = 0, .start_t = 5, .end_t = 6, .prob = 0.96 },
        .{ .label = 5, .mapping = 3, .start_t = 15, .end_t = 20, .prob = 0.7 },
        .{ .label = 4, .mapping = 2, .start_t = 28, .end_t = 29, .prob = 0.97 },
    };
    var before = ctc.DecodedSequence{ .text = &bytes, .spans = &tokens, .confidence = ctc.computeConfidence(&tokens), .entropy = 0.01 };
    const grid = Grid{ .steps = src.width, .scaled = src.width, .pad = 0 };
    const after = (try recognize(a, a, src, codec, before, grid)).?;
    defer after.deinit(a);
    try std.testing.expectEqualStrings("THE", after.text);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3 }, after.spans[1].ids(codec));
    try std.testing.expectEqual(tokens[1].start_t, after.spans[1].start_t);
    try std.testing.expectEqual(tokens[1].end_t, after.spans[1].end_t);
    try std.testing.expectEqualStrings("T¢E", before.text);
    // Removing paper up to the baseline should not change the line.
    const clipped = try src.crop(a, 0, 0, src.width, 14);
    defer clipped.deinit(a);
    try std.testing.expect(try recognize(a, a, clipped, codec, before, grid) == null);
    // The T fires in left padding. Its ink ends before the H, whose
    // full multi-ID mapping still occupies the original interior peak.
    var early = tokens;
    early[0].start_t = 0;
    early[0].end_t = 0;
    for (early[1..]) |*token| {
        token.start_t += 8;
        token.end_t += 8;
    }
    var padded = before;
    padded.spans = &early;
    const padded_result = (try recognize(a, a, src, codec, padded, .{ .scaled = 36, .pad = 8, .steps = 52 })).?;
    defer padded_result.deinit(a);
    try std.testing.expectEqualStrings("THE", padded_result.text);
    try std.testing.expectEqualDeep(early[0], padded_result.spans[0]);
    try std.testing.expectEqual(early[1].start_t, padded_result.spans[1].start_t);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3 }, padded_result.spans[1].ids(codec));

    tokens[1].prob = 1;
    try std.testing.expect(try recognize(a, a, src, codec, before, grid) == null);
    tokens[1].prob = 0.7;
    var different_case = "ThE".*;
    before.text = &different_case;
    tokens[1].label = 6;
    tokens[1].mapping = 4;
    try std.testing.expect(try recognize(a, a, src, codec, before, grid) == null);
    var two_errors = "ETE".*;
    before.text = &two_errors;
    tokens[0].label = 4;
    tokens[0].mapping = 2;
    tokens[0].prob = 0.7;
    tokens[1].label = 1;
    tokens[1].mapping = 0;
    try std.testing.expect(try recognize(a, a, src, codec, before, grid) == null);
}

test "tight crops lose the difference between x-height, ascenders and descenders" {
    var word = Field{ .len = 3 };
    for (word.cells[0..3], 0..) |*cell, i| {
        cell.* = .{ .kind = .letter, .offset = i, .ink = .{ .top = 5, .bottom = 13 } };
    }
    const capital = Change{ .index = 0, .symbol = .{ .byte = 'D', .prob = 1, .entropy = 0 } };
    try std.testing.expect(!word.fitsWord("pue", capital));
    word.cells[0].ink.top = 2;
    try std.testing.expect(word.fitsWord("pue", capital));

    const descender = Change{ .index = 2, .symbol = .{ .byte = 'g', .prob = 1, .entropy = 0 } };
    try std.testing.expect(!word.fitsWord("Doo", descender));
    word.cells[2].ink.bottom = 16;
    try std.testing.expect(word.fitsWord("Doo", descender));
    try std.testing.expect(!word.fitsWord("dOo", descender));
}
