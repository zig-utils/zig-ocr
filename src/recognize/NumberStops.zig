//! Distinguish numeric punctuation using its original distance from
//! the baseline. A separately printed point can also fall entirely
//! between peaks, even if every digit is confident.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const Codec = @import("../model/codec.zig").Codec;
const ctc = @import("ctc.zig");
const projection = @import("projection.zig");
const Bounds = projection.Bounds;
const Field = @import("GlyphField.zig");
const Symbol = @import("PrintSymbol.zig");
const limit = 32;

// Consider an extra ink run only in a single number, optionally
// signed and followed by a short unit. Its position in the field
// determines whether it can be a two-place fractional separator.
fn fractional(text: []const u8) ?usize {
    const start: usize = @intFromBool(text.len > 0 and std.mem.indexOfScalar(u8, "+-~", text[0]) != null);
    var end = start;
    while (end < text.len and std.ascii.isDigit(text[end])) end += 1;
    if (end - start < 2) return null;
    if (end < text.len) {
        const suffix = text[end + @as(usize, @intFromBool(text[end] == ' ')) ..];
        if (suffix.len == 0 or suffix.len > 2) return null;
        for (suffix) |b| if (!std.ascii.isUpper(b)) return null;
    }
    return end - 2;
}

fn between(text: []const u8, i: usize) bool {
    if ((text[i] != '.' and text[i] != ',') or i == 0 or !std.ascii.isDigit(text[i - 1])) return false;
    var j = i + 1;
    while (j < text.len and std.ascii.isDigit(text[j])) j += 1;
    const digits = j - i - 1;
    return digits == 2 or digits == 3;
}

fn baseline(first: Bounds, second: Bounds) ?Bounds {
    var body = first;
    body.add(second);
    const h = body.height();
    if (h < 7 or 4 * @min(first.height(), second.height()) < 3 * h) return null;
    return body;
}

fn classify(tmp: std.mem.Allocator, runs: projection.Runs, ink: []const Bounds, i: usize, body: Bounds, missing: bool) !?Symbol {
    const mark = ink[i];
    const w = mark.end - mark.start;
    const h = body.height();
    const gap = ink[i + 1].start - mark.end;
    if (2 * w > h or 2 * mark.height() > h + 1 or mark.top < body.top + h / 2) return null;
    if (missing and (@min(w, mark.height()) < 2 or 2 * gap > h or mark.height() > 2 * w)) return null;
    const left = if (i == 0) 0 else (ink[i - 1].end + mark.start) / 2;
    const right = (mark.end + ink[i + 1].start + 1) / 2;
    const view = try runs.src.crop(tmp, left, 0, right - left, runs.src.height);
    defer view.deinit(tmp);
    var patch = runs;
    patch.src = view;
    const symbol = Symbol.stop(patch, body) orelse return null;
    if (symbol.byte == ',') {
        // A one-row baseline wobble must not invent a descender.
        if (missing or mark.height() < 3 or mark.height() <= w or 8 * (mark.bottom -| body.bottom) < h) return null;
    } else {
        // A projected tail could be outside the crop. Require paper
        // below the baseline to distinguish a point from a clipped comma.
        if (body.bottom == view.height or 16 * @abs(@as(i64, mark.bottom) - body.bottom) > h or
            2 * w > 3 * mark.height() or 3 * w < mark.height()) return null;
    }
    return symbol;
}

pub fn recognize(a: std.mem.Allocator, tmp: std.mem.Allocator, src: GrayImage, codec: Codec, line: ctc.DecodedSequence, grid: Field.Grid) !?ctc.DecodedSequence {
    // A missing point shifts the alignment of the digits after it.
    // Once the punctuation has its own span, the leading sign can
    // be checked against the complete number without moving digits.
    const stops = try readStops(a, tmp, src, codec, line, grid);
    errdefer if (stops) |dec| dec.deinit(a);
    if (try @import("PrintSign.zig").recognize(a, tmp, src, codec, stops orelse line, grid)) |signed| {
        if (stops) |dec| dec.deinit(a);
        return signed;
    }
    return stops;
}

fn readStops(a: std.mem.Allocator, tmp: std.mem.Allocator, src: GrayImage, codec: Codec, line: ctc.DecodedSequence, grid: Field.Grid) !?ctc.DecodedSequence {
    const n = line.spans.len;
    if (n < 2 or n > limit or src.height < 7 or src.height > 96 or src.width > 40 * src.height) return null;
    var bytes: [limit]u8 = undefined;
    const text = bytes[0..n];
    var offset: usize = 0;
    var count: usize = 0;
    var has_stop = false;
    for (line.spans, text) |token, *byte| {
        const unit = Field.singleToken(token, codec, line.text[offset..]) orelse return null;
        offset += unit.len;
        byte.* = unit[0];
        if (byte.* != ' ') count += 1;
        if (byte.* == '.' or byte.* == ',') has_stop = true;
    }
    if (offset != line.text.len) return null;
    const candidate = fractional(text);
    if (!has_stop and candidate == null) return null;
    var runs = projection.Runs.init(src) orelse return null;
    var cells: [limit + 1]Bounds = undefined;
    var length: usize = 0;
    while (runs.next()) |part| {
        if (length == cells.len) return null;
        cells[length] = part;
        length += 1;
    }
    const ink = cells[0..length];
    const missing = length == count + 1 and candidate != null;
    if (!missing and length != count) return null;

    // Validate the complete alignment, including digits on the far
    // side of a gap. Spaces own frames but have no ink of their own.
    var index: [limit]usize = undefined;
    var j: usize = 0;
    for (text, 0..) |byte, i| {
        if (byte == ' ') continue;
        if (missing and i == candidate.?) j += 1;
        index[i] = j;
        if (!grid.alignedToken(line.spans, i, src.width, ink[j].height() / 4, ink[j])) return null;
        j += 1;
    }
    var revised: [limit + 1]ctc.CharSpan = undefined;
    if (missing) {
        const i = candidate.?;
        const pos = index[i] - 1;
        const first = if (i > 0 and std.ascii.isDigit(text[i - 1])) ink[pos - 1] else ink[pos + 2];
        const body = baseline(first, ink[pos + 1]) orelse return null;
        const range = projection.frames(src.width, ink[pos], grid.steps, grid.scaled, grid.pad, line.spans[i].start_t) orelse return null;
        const start = if (i == 0) range.start else @max(range.start, @as(usize, line.spans[i - 1].end_t) + 1);
        if (start >= range.end) return null;
        const symbol = try classify(tmp, runs, ink, pos, body, true) orelse return null;
        revised[i] = symbol.span(codec, line.spans[i]) orelse return null;
        revised[i].start_t = @intCast(start);
        revised[i].end_t = @intCast(range.end - 1);
        @memcpy(revised[0..i], line.spans[0..i]);
        @memcpy(revised[i + 1 ..][0 .. n - i], line.spans[i..]);
        return try Field.assemble(a, codec, revised[0 .. n + 1], line.entropy);
    }

    var changed = false;
    for (text, 0..) |byte, i| {
        if (!between(text, i)) continue;
        const pos = index[i];
        const body = baseline(ink[pos - 1], ink[pos + 1]) orelse continue;
        const symbol = try classify(tmp, runs, ink, pos, body, false) orelse continue;
        if (symbol.byte == byte) continue;
        const token = symbol.span(codec, line.spans[i]) orelse continue;
        if (!changed) @memcpy(revised[0..n], line.spans);
        revised[i] = token;
        changed = true;
    }
    if (!changed) return null;
    return try Field.assemble(a, codec, revised[0..n], line.entropy);
}

test "a detached decimal point uses only unoccupied frames and a complete codec entry" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = ".", .ids = &.{ 1, 2 } },
        .{ .text = "1", .ids = &.{3} },
        .{ .text = ",", .ids = &.{ 1, 4 } },
    }, 5, .nfc, .kraken);
    defer codec.deinit(a);
    var src = try GrayImage.initFill(a, 42, 24, 240);
    defer src.deinit(a);
    for (3..19) |y| {
        const row = src.rowMut(@intCast(y));
        for ([_]usize{ 4, 23, 34 }) |x| @memset(row[x .. x + 3], 15);
        if (y >= 16) @memset(row[13..16], 15);
    }
    var text = "111".*;
    var spans = [_]ctc.CharSpan{
        .{ .label = 3, .mapping = 1, .start_t = 4, .end_t = 6, .prob = 1 },
        .{ .label = 3, .mapping = 1, .start_t = 23, .end_t = 25, .prob = 1 },
        .{ .label = 3, .mapping = 1, .start_t = 34, .end_t = 36, .prob = 1 },
    };
    const before = ctc.DecodedSequence{ .text = &text, .spans = &spans, .confidence = 100, .entropy = 0 };
    const grid = Field.Grid{ .steps = src.width, .scaled = src.width, .pad = 0 };
    for (0..2) |_| {
        const after = (try recognize(a, a, src, codec, before, grid)).?;
        defer after.deinit(a);
        try std.testing.expectEqualStrings("1.11", after.text);
        try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, after.spans[1].ids(codec));
        try std.testing.expectEqual(@as(u32, 13), after.spans[1].start_t);
        try std.testing.expectEqual(@as(u32, 15), after.spans[1].end_t);
        try std.testing.expectEqualDeep(before.spans[1..], after.spans[2..]);
        try std.testing.expect(try recognize(a, a, src, codec, after, grid) == null);

        // A comma at exactly the same place has a tail below the digits.
        for (19..21) |y| @memset(src.rowMut(@intCast(y))[14..16], src.row(18)[13]);
        @memset(src.rowMut(21)[13..15], src.row(18)[13]);
        const comma = (try recognize(a, a, src, codec, after, grid)).?;
        defer comma.deinit(a);
        try std.testing.expectEqualStrings("1,11", comma.text);
        try std.testing.expectEqualSlices(u32, &.{ 1, 4 }, comma.spans[1].ids(codec));
        try std.testing.expectEqual(after.spans[1].start_t, comma.spans[1].start_t);
        try std.testing.expect(try recognize(a, a, src, codec, before, grid) == null);
        for (19..22) |y| @memset(src.rowMut(@intCast(y))[13..16], src.row(0)[0]);
        const point = (try recognize(a, a, src, codec, comma, grid)).?;
        defer point.deinit(a);
        try std.testing.expectEqualStrings("1.11", point.text);
        for (src.pixels) |*px| px.* = 255 - px.*;
    }
    const clipped = try src.crop(a, 0, 0, src.width, 19);
    defer clipped.deinit(a);
    try std.testing.expect(try recognize(a, a, clipped, codec, before, grid) == null);
    spans[0].end_t = 15;
    try std.testing.expect(try recognize(a, a, src, codec, before, grid) == null);
}

test "fractional gaps are limited to a single numeric field" {
    try std.testing.expectEqual(@as(?usize, 0), fractional("08"));
    try std.testing.expectEqual(@as(?usize, 3), fractional("-1234 KG"));
    for ([_][]const u8{ "", "7", "-5", "1:30", "12.00", "12,34", "12 34", "12/08", "12 ", "AB12" }) |s|
        try std.testing.expect(fractional(s) == null);
    try std.testing.expect(!between("1,2345", 1));
    try std.testing.expect(!between("A,01", 1));
}

test "resolve a separate point and a misread sign without losing either correction" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "-", .ids = &.{ 1, 2 } },
        .{ .text = ".", .ids = &.{ 1, 3 } },
        .{ .text = "1", .ids = &.{4} },
        .{ .text = "~", .ids = &.{5} },
    }, 6, .nfc, .kraken);
    defer codec.deinit(a);
    var src = try GrayImage.initFill(a, 54, 24, 240);
    defer src.deinit(a);
    for (3..21) |y| {
        const row = src.rowMut(@intCast(y));
        for ([_]usize{ 16, 35, 46 }) |x| @memset(row[x .. x + 3], 15);
        if (y == 11 or y == 12) @memset(row[0..10], 15);
        if (y >= 18) @memset(row[25..28], 15);
    }
    var text = "~111".*;
    var spans = [_]ctc.CharSpan{
        .{ .label = 5, .mapping = 3, .start_t = 2, .end_t = 8, .prob = 0.82 },
        .{ .label = 4, .mapping = 2, .start_t = 16, .end_t = 18, .prob = 1 },
        .{ .label = 4, .mapping = 2, .start_t = 35, .end_t = 37, .prob = 1 },
        .{ .label = 4, .mapping = 2, .start_t = 46, .end_t = 48, .prob = 1 },
    };
    const before = ctc.DecodedSequence{ .text = &text, .spans = &spans, .confidence = 96, .entropy = 0.01 };
    const grid = Field.Grid{ .steps = src.width, .scaled = src.width, .pad = 0 };
    const after = (try recognize(a, a, src, codec, before, grid)).?;
    defer after.deinit(a);
    try std.testing.expectEqualStrings("-1.11", after.text);
    try std.testing.expectEqualStrings("~111", before.text);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, after.spans[0].ids(codec));
    try std.testing.expectEqualSlices(u32, &.{ 1, 3 }, after.spans[2].ids(codec));
    try std.testing.expectEqualDeep(spans[1], after.spans[1]);
    try std.testing.expectEqualDeep(spans[2..], after.spans[3..]);
    try std.testing.expectEqual(before.entropy, after.entropy);
}
