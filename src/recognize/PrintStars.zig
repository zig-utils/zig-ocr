//! A row of printed asterisks can collapse into one CTC label, or
//! split into several labels per mark. Count independent strokes at
//! the line edges without requiring one ink run per letter in a word.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const Codec = @import("../model/codec.zig").Codec;
const ctc = @import("ctc.zig");
const projection = @import("projection.zig");
const Field = @import("GlyphField.zig");
const Symbol = @import("PrintSymbol.zig");
const Bounds = projection.Bounds;
const Span = ctc.CharSpan;
pub const limit = 64;

const Group = struct {
    count: usize = 0,
    consumed: usize = 0,
    marks: [limit]Span = undefined,
};

fn index(n: usize, i: usize, end: bool) usize {
    return if (end) n - 1 - i else i;
}

fn space(token: Span, codec: Codec) bool {
    return std.mem.eql(u8, token.text(codec), " ");
}

fn compatible(a: Bounds, b: Bounds) bool {
    const h = @max(a.height(), b.height());
    const gap = @max(a.start, b.start) - @min(a.end, b.end);
    return gap <= @max(a.end - a.start, b.end - b.start) and
        2 * @abs(@as(i64, a.top) - b.top) <= h and 2 * @abs(@as(i64, a.bottom) - b.bottom) <= h;
}

fn read(tmp: std.mem.Allocator, runs: projection.Runs, cells: []const Bounds, codec: Codec, spans: []const Span, grid: Field.Grid, end: bool) !Group {
    const src = runs.src;
    var group = Group{};
    var region = Bounds{};
    const first = cells[index(cells.len, 0, end)];
    for (0..cells.len) |k| {
        const j = index(cells.len, k, end);
        const ink = cells[j];
        const w = ink.end - ink.start;
        const h = ink.height();
        if (@min(w, h) < 4 or @max(w, h) > 2 * @min(w, h)) break;
        if (k != 0 and !compatible(ink, cells[index(cells.len, k - 1, end)])) break;
        const left = if (j == 0) 0 else (cells[j - 1].end + ink.start) / 2;
        const right = if (j + 1 == cells.len) src.width else (ink.end + cells[j + 1].start + 1) / 2;
        const patch = try src.crop(tmp, left, 0, right - left, src.height);
        defer patch.deinit(tmp);
        const same_size = k != 0 and @abs(@as(i64, w) - (first.end - first.start)) <= 1 and
            @abs(@as(i64, h) - first.height()) <= 1;
        const symbol = Symbol.star(patch, runs.dark, same_size) orelse break;
        group.marks[k] = symbol.span(codec, spans[0]) orelse return .{};
        group.count += 1;
        region.add(ink);
    }
    if (group.count == 0) return .{};
    const whole = group.count == cells.len;
    const frames = projection.frames(src.width, region, grid.steps, grid.scaled, grid.pad, grid.steps) orelse return .{};
    // Do not consume spaces or peaks belonging to the body of the line.
    for (0..spans.len) |k| {
        const token = spans[index(spans.len, k, end)];
        if (space(token, codec)) break;
        if (if (end) token.end_t < frames.start else token.start_t >= frames.end) break;
        if (if (end) token.start_t < frames.start else token.end_t >= frames.end) return .{};
        // A multi-ID symbol is eligible, a ligature is not.
        const text = token.text(codec);
        if ((std.unicode.utf8ByteSequenceLength(text[0]) catch return .{}) != text.len) return .{};
        group.consumed += 1;
    }
    if (whole != (group.consumed == spans.len)) return .{};
    if (!whole) {
        const neighbor = cells[index(cells.len, group.count, end)];
        const next = spans[index(spans.len, group.consumed, end)];
        const separated = space(next, codec);
        if (!separated and !grid.overlaps(next, src.width, neighbor.height() / 4, neighbor)) return .{};
        // A single mark has no repetition as corroboration. It must
        // occupy a separate field or have a gap of its own in the CTC
        // grid. Reject baseline specks and fragments of larger glyphs.
        if (group.count == 1) {
            if (3 * region.height() < neighbor.height()) return .{};
            if (group.consumed != 0 and (!separated or group.consumed != 1)) return .{};
        }
    }
    if (group.count == group.consumed) {
        var changed = false;
        for (group.marks[0..group.count], 0..) |*mark, k| {
            const i = index(spans.len, k, end);
            const old = spans[i];
            const ink = cells[index(cells.len, k, end)];
            if (!grid.alignedToken(spans, i, src.width, ink.height() / 4, ink)) return .{};
            if (!std.mem.eql(u8, old.text(codec), "*")) changed = true;
            mark.start_t = old.start_t;
            mark.end_t = old.end_t;
        }
        if (!changed) return .{};
    } else {
        // Re-segment only the measured group. Each mark must own
        // a distinct frame between the unchanged neighboring peaks.
        var lower: usize = if (end and !whole) @as(usize, spans[spans.len - group.consumed - 1].end_t) + 1 else 0;
        const upper = if (!end and !whole) spans[group.consumed].start_t else grid.steps;
        for (0..group.count) |k| {
            const j = index(group.count, k, end);
            const ink = cells[index(cells.len, j, end)];
            const range = projection.frames(src.width, ink, grid.steps, grid.scaled, grid.pad, upper) orelse return .{};
            const start = @max(lower, range.start);
            if (start >= range.end) return .{};
            const center = start + (range.end - start - 1) / 2;
            group.marks[j].start_t = @intCast(center);
            group.marks[j].end_t = @intCast(center);
            lower = center + 1;
        }
    }
    if (end) std.mem.reverse(Span, group.marks[0..group.count]);
    return group;
}

pub fn recognize(a: std.mem.Allocator, tmp: std.mem.Allocator, src: GrayImage, codec: Codec, line: ctc.DecodedSequence, grid: Field.Grid) !?ctc.DecodedSequence {
    const spans = line.spans;
    if (spans.len == 0 or spans.len > limit or src.height < 6 or src.height > 96 or src.width > 40 * src.height) return null;
    var runs = projection.Runs.init(src) orelse return null;
    var ink: [limit]Bounds = undefined;
    var n: usize = 0;
    while (runs.next()) |cell| {
        if (n == limit) return null;
        ink[n] = cell;
        n += 1;
    }
    if (n < 2) return null;
    var text_start: usize = 0;
    for (spans) |token| {
        const text = token.text(codec);
        if (text.len == 0 or !std.mem.startsWith(u8, line.text[text_start..], text)) return null;
        text_start += text.len;
    }
    if (text_start != line.text.len) return null;
    const cells = ink[0..n];
    const head = try read(tmp, runs, cells, codec, spans, grid, false);
    const tail = if (head.count == n) Group{} else try read(tmp, runs, cells, codec, spans, grid, true);
    if (head.count + tail.count == 0 or head.count + tail.count > n or head.consumed + tail.consumed > spans.len) return null;
    const middle = spans[head.consumed .. spans.len - tail.consumed];
    var revised: [2 * limit]Span = undefined;
    @memcpy(revised[0..head.count], head.marks[0..head.count]);
    @memcpy(revised[head.count..][0..middle.len], middle);
    const offset = head.count + middle.len;
    @memcpy(revised[offset..][0..tail.count], tail.marks[0..tail.count]);
    return try Field.assemble(a, codec, revised[0 .. offset + tail.count], line.entropy);
}

fn drawStar(src: *GrayImage, x: u32) void {
    for ([_][]const u8{
        "...##...", "...##...", "##.##.##", ".######.",
        "..####..", ".##..##.", "##....##",
    }, 2..) |row, y| {
        for (row, 0..) |ch, i| {
            if (ch == '#') src.set(x + @as(u32, @intCast(i)), @intCast(y), 20);
        }
    }
}

test "collapsed and split edge marks leave the intervening word and spaces intact" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "*", .ids = &.{ 1, 2 } },
        .{ .text = "x", .ids = &.{ 1, 3 } },
        .{ .text = " ", .ids = &.{4} },
        .{ .text = "1", .ids = &.{5} },
    }, 6, .nfc, .kraken);
    defer codec.deinit(a);
    var src = try GrayImage.initFill(a, 60, 13, 240);
    defer src.deinit(a);
    for ([_]u32{ 2, 13, 39, 50 }) |x| drawStar(&src, x);
    for (1..12) |y| @memset(src.rowMut(@intCast(y))[29..31], 20);
    var text = "x 1 xxx".*;
    const x = Span{ .label = 1, .mapping = 1, .start_t = 8, .end_t = 9, .prob = 0.8 };
    var tokens = [_]Span{
        x,
        .{ .label = 4, .mapping = 2, .start_t = 23, .end_t = 24, .prob = 0.9 },
        .{ .label = 5, .mapping = 3, .start_t = 29, .end_t = 30, .prob = 1 },
        .{ .label = 4, .mapping = 2, .start_t = 35, .end_t = 36, .prob = 1 },
        x,
        x,
        x,
    };
    for (tokens[4..], 0..) |*token, i| {
        token.start_t = @intCast(40 + 7 * i);
        token.end_t = token.start_t + 1;
    }
    const before = ctc.DecodedSequence{ .text = &text, .spans = &tokens, .confidence = ctc.computeConfidence(&tokens), .entropy = 0.02 };
    const grid = Field.Grid{ .steps = 60, .scaled = 60, .pad = 0 };
    for (0..2) |_| {
        const after = (try recognize(a, a, src, codec, before, grid)).?;
        defer after.deinit(a);
        try std.testing.expectEqualStrings("** 1 **", after.text);
        try std.testing.expectEqualStrings("x 1 xxx", before.text);
        try std.testing.expectEqualDeep(before.spans[1..4], after.spans[2..5]);
        try std.testing.expectEqual(before.entropy, after.entropy);
        for ([_]usize{ 0, 1, 5, 6 }, [_]u32{ 2, 13, 39, 50 }) |i, left| {
            const token = after.spans[i];
            try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, token.ids(codec));
            try std.testing.expect(token.start_t >= left and token.end_t < left + 8);
        }
        for (src.pixels) |*px| px.* = 255 - px.*;
    }
    const unsupported = try Codec.initFromMappings(a, &.{
        .{ .text = "+", .ids = &.{ 1, 2 } },
        .{ .text = "x", .ids = &.{ 1, 3 } },
        .{ .text = " ", .ids = &.{4} },
        .{ .text = "1", .ids = &.{5} },
    }, 6, .nfc, .kraken);
    defer unsupported.deinit(a);
    try std.testing.expect(try recognize(a, a, src, unsupported, before, grid) == null);
}

test "an extra mark needs a frame of its own and a complete body" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromAlphabet(a, &.{ "1", "*" }, .nfc);
    defer codec.deinit(a);
    var src = try GrayImage.initFill(a, 20, 14, 240);
    defer src.deinit(a);
    drawStar(&src, 10);
    for (1..13) |y| @memset(src.rowMut(@intCast(y))[3..5], 20);
    var text = "1".*;
    var tokens = [_]Span{.{ .label = 1, .start_t = 3, .end_t = 4, .prob = 1 }};
    const before = ctc.DecodedSequence{ .text = &text, .spans = &tokens, .confidence = 100, .entropy = 0 };
    const grid = Field.Grid{ .steps = 20, .scaled = 20, .pad = 0 };
    const after = (try recognize(a, a, src, codec, before, grid)).?;
    defer after.deinit(a);
    try std.testing.expectEqualStrings("1*", after.text);
    try std.testing.expectEqualDeep(tokens[0], after.spans[0]);
    tokens[0].end_t = 12;
    try std.testing.expect(try recognize(a, a, src, codec, before, grid) == null);
}

test "recounting the leading group retains a corrected trailing symbol" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "*", .ids = &.{ 1, 2 } },
        .{ .text = "?", .ids = &.{ 1, 3 } },
        .{ .text = "x", .ids = &.{4} },
        .{ .text = "ff", .ids = &.{5} },
    }, 6, .nfc, .kraken);
    defer codec.deinit(a);
    var src = try GrayImage.initFill(a, 32, 14, 240);
    defer src.deinit(a);
    drawStar(&src, 1);
    drawStar(&src, 12);
    @memset(src.rowMut(1)[24..30], 20);
    for (2..6) |y| @memset(src.rowMut(@intCast(y))[28..30], 20);
    @memset(src.rowMut(6)[26..30], 20);
    @memset(src.rowMut(7)[26..28], 20);
    @memset(src.rowMut(10)[26..28], 20);
    var text = "x?".*;
    var tokens = [_]Span{
        .{ .label = 4, .mapping = 2, .start_t = 5, .end_t = 7, .prob = 0.85 },
        .{ .label = 1, .mapping = 1, .start_t = 26, .end_t = 28, .prob = 0.999 },
    };
    var before = ctc.DecodedSequence{ .text = &text, .spans = &tokens, .confidence = 92, .entropy = 0.1 };
    const grid = Field.Grid{ .steps = 32, .scaled = 32, .pad = 0 };
    const after = (try recognize(a, a, src, codec, before, grid)).?;
    defer after.deinit(a);
    try std.testing.expectEqualStrings("**?", after.text);
    try std.testing.expectEqualDeep(tokens[1], after.spans[2]);
    try std.testing.expectEqualSlices(u32, &.{ 1, 3 }, after.spans[2].ids(codec));
    var ligature = "ff?".*;
    tokens[0].mapping = 3;
    tokens[0].label = 5;
    before.text = &ligature;
    try std.testing.expect(try recognize(a, a, src, codec, before, grid) == null);
}
