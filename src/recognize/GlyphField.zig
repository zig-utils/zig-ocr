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

const Kind = enum { sign, separator, digit, unknown };
const Cell = struct {
    kind: Kind,
    ink: projection.Bounds = .{},
    offset: usize,
};

cells: [limit]Cell = undefined,
len: usize,
mixed: bool = false,

fn parse(codec: Codec, line: ctc.DecodedSequence) ?Field {
    if (line.spans.len < 2 or line.spans.len > limit) return null;
    var result = Field{ .len = line.spans.len };
    var offset: usize = 0;
    var digits: usize = 0;
    var separator = false;
    for (line.spans, 0..) |span, i| {
        const text = span.text(codec);
        if (text.len == 0 or (std.unicode.utf8ByteSequenceLength(text[0]) catch return null) != text.len or
            !std.mem.startsWith(u8, line.text[offset..], text)) return null;
        const kind: Kind = switch (text[0]) {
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
    if (offset != line.text.len or digits < 2) return null;
    return result;
}

pub const Grid = struct {
    steps: usize,
    scaled: u32,
    pad: u32,
};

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
    if (h < 7 or 3 * shortest < 2 * h or widest > h) return false;
    for (cells, spans) |cell, token| {
        const glyph = cell.ink;
        const peak = projection.columns(runs.src.width, h / 4, token.start_t, token.end_t, grid.steps, grid.scaled, grid.pad) orelse return false;
        if (peak.end <= glyph.start or peak.start >= glyph.end) return false;
        switch (cell.kind) {
            .sign => if (2 * glyph.height() > h or glyph.top < body.top or glyph.bottom > body.bottom) return false,
            .separator => if (2 * glyph.height() > h or 2 * glyph.top < body.top + body.bottom) return false,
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

pub fn recognize(a: std.mem.Allocator, tmp: std.mem.Allocator, src: GrayImage, codec: Codec, line: ctc.DecodedSequence, grid: Grid) !?ctc.DecodedSequence {
    if (src.height < 7 or src.height > 96 or src.width > limit * src.height or line.confidence >= 99) return null;
    var field = parse(codec, line) orelse return null;
    const runs = projection.Runs.init(src) orelse return null;
    if (!field.aligned(runs, line.spans, grid)) return null;
    const change = try field.number(tmp, runs, line) orelse return null;
    const i = change.index;
    const old = line.spans[i];
    const token = change.symbol.span(codec, old) orelse return null;
    const start = field.cells[i].offset;
    const end = start + old.text(codec).len;
    const spans = try a.dupe(ctc.CharSpan, line.spans);
    errdefer a.free(spans);
    spans[i] = token;
    const text = try std.mem.concat(a, u8, &.{ line.text[0..start], token.text(codec), line.text[end..] });
    // Entropy describes the original CTC frames. Only the selected
    // token and its contribution to mean confidence have changed.
    return .{ .spans = spans, .text = text, .confidence = ctc.computeConfidence(spans), .entropy = line.entropy };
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
