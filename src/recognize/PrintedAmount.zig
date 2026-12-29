//! A quantity and an operand, or a prefix and a decimal amount, can
//! share a line. The prefix and operator are not part of the digits.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const Codec = @import("../model/codec.zig").Codec;
const ctc = @import("ctc.zig");
const projection = @import("projection.zig");
const Field = @import("GlyphField.zig");
const Symbol = @import("PrintSymbol.zig");
const Bounds = projection.Bounds;
const Amount = @This();
const limit = 32;

quantity: usize,
first: usize,
point: usize,
end: usize,

fn figure(self: Amount, i: usize) bool {
    return i < self.quantity or (i >= self.first and i != self.point and i < self.end);
}

// Locate a full decimal part before considering any change. Ambiguous
// letters only identify possible cells. The classifiers read the digit.
fn parse(text: []const u8) ?Amount {
    const point = std.mem.indexOfAny(u8, text, ".,") orelse text.len;
    if (point < 2) return null;
    var first: usize = 0;
    var quantity: usize = 0;
    if (std.mem.indexOfAny(u8, text[0..point], "xX")) |op| {
        quantity = std.mem.trimEnd(u8, text[0..op], " ").len;
        if (quantity == 0) return null;
        first = op + 1;
        while (first < point and text[first] == ' ') first += 1;
    } else if (text[0] == '$') {
        first = 1;
    } else {
        // A prefix must leave at least one whole digit. A two-letter
        // abbreviation followed by a period has none.
        while (first + 1 < point and first < 3 and std.ascii.isUpper(text[first])) first += 1;
        if (first < 2) return null;
    }
    if (first >= point) return null;
    var end = text.len;
    if (point == text.len) {
        // With no separator, require a multiplication operator and
        // a complete integer on the right. Never edit an item code.
        if (quantity == 0) return null;
        for (text[first..]) |byte| if (!std.ascii.isDigit(byte)) return null;
    } else {
        end = std.mem.indexOfScalarPos(u8, text, point + 1, ' ') orelse text.len;
        if (end - point < 3 or end - point > 5) return null;
    }
    const amount = Amount{ .quantity = quantity, .first = first, .point = point, .end = end };
    var ambiguous = false;
    var digits: usize = 0;
    for (text[0..end], 0..) |byte, i| {
        if (!amount.figure(i)) continue;
        if (std.ascii.isDigit(byte)) {
            digits += 1;
        } else if (std.mem.indexOfScalar(u8, "OolIi", byte) != null) {
            ambiguous = true;
        } else return null;
    }
    if (!ambiguous or digits == 0) return null;
    if (digits == 1 and (point == end or std.mem.indexOfAny(u8, text[first..end], "OolIi") == null)) return null;
    return amount;
}

// A prefix can bias the recurrent state even at a strong peak. Read
// the entire decimal field in isolation at two vertical scales. Both
// readings must preserve every known digit and the decimal separator.
const Evidence = [limit]?Symbol;

fn accumulate(codec: Codec, reference: []const u8, sample: ctc.DecodedSequence, evidence: []?Symbol, second: bool) bool {
    if (sample.spans.len != reference.len or sample.text.len != reference.len) return false;
    for (reference, sample.text, sample.spans, evidence) |old, byte, span, *entry| {
        if (!std.mem.eql(u8, span.text(codec), &.{byte})) return false;
        if (!std.ascii.isAlphabetic(old)) {
            if (byte != old) return false;
            continue;
        }
        if (!std.ascii.isDigit(byte) or span.prob < 0.90) return false;
        if (second) {
            const first = entry.* orelse return false;
            if (first.byte != byte) return false;
            if (first.prob <= span.prob) continue;
        }
        entry.* = .{ .byte = byte, .prob = span.prob, .entropy = sample.entropy };
    }
    return true;
}

fn isolate(self: Amount, tmp: std.mem.Allocator, runs: projection.Runs, codec: Codec, text: []const u8, cells: []const Bounds, next: ?Bounds, reader: anytype) !?Evidence {
    const reference = text[self.first..self.end];
    if (std.mem.indexOfAny(u8, reference, "OolIi") == null) return null;
    var before = self.first - 1;
    while (before > 0 and text[before] == ' ') before -= 1;
    const left = (cells[before].end + cells[self.first].start) / 2;
    const right = if (next) |n| (cells[self.end - 1].end + n.start + 1) / 2 else runs.src.width;
    const region = try runs.src.crop(tmp, left, 0, right - left, runs.src.height);
    defer region.deinit(tmp);
    const margin = (region.height + 2) / 4;
    var evidence: Evidence = @splat(null);
    for ([_]bool{ false, true }) |padded| {
        const input = if (padded) try region.pad(tmp, 0, margin, 0, margin, runs.paper) else region;
        defer if (padded) input.deinit(tmp);
        const sample = try reader.read(tmp, input);
        defer sample.deinit(tmp);
        if (!accumulate(codec, reference, sample, evidence[self.first..self.end], padded)) return null;
    }
    return evidence;
}

// A capital before a period can be the end of an abbreviation.
// Compare it with a known instance of the proposed digit in the
// same typeface. A slashed or dotted zero has ink inside the bowl.
fn center(runs: projection.Runs, box: Bounds) f32 {
    const dx = (box.end - box.start) / 3;
    const dy = box.height() / 3;
    var mass: u32 = 0;
    for (box.top + dy..box.bottom - dy) |y| {
        for (runs.src.row(@intCast(y))[box.start + dx .. box.end - dx]) |v| {
            mass += @abs(@as(i16, v) - runs.paper);
        }
    }
    const area = (box.end - box.start - 2 * dx) * (box.height() - 2 * dy);
    return @as(f32, @floatFromInt(mass)) / @as(f32, @floatFromInt(area * runs.contrast()));
}

fn matches(runs: projection.Runs, candidate: Bounds, other: Bounds) bool {
    const width = candidate.end - candidate.start;
    const w = other.end - other.start;
    if (8 * @min(width, w) < 7 * @max(width, w)) return false;
    if (8 * @min(candidate.height(), other.height()) < 7 * @max(candidate.height(), other.height())) return false;
    return @abs(center(runs, candidate) - center(runs, other)) < 0.20;
}

fn supported(self: Amount, runs: projection.Runs, text: []const u8, cells: []const Bounds, index: usize, proposed: u8) bool {
    if (self.quantity != 0 or text[0] == '$' or index != self.first or index + 1 != self.point or
        !std.ascii.isUpper(text[index])) return true;
    // An equally plausible instance of the original letter in the
    // prefix leaves the boundary between letters and digits unresolved.
    for (0..index) |j| {
        if (text[j] == text[index] and matches(runs, cells[index], cells[j])) return false;
    }
    for (self.point + 1..self.end) |j| {
        if (text[j] == proposed and matches(runs, cells[index], cells[j])) return true;
    }
    return false;
}

pub fn recognize(a: std.mem.Allocator, tmp: std.mem.Allocator, src: GrayImage, codec: Codec, line: ctc.DecodedSequence, grid: Field.Grid, reader: anytype) !?ctc.DecodedSequence {
    if (line.spans.len < 4 or line.spans.len > limit or src.height < 7 or src.height > 96 or src.width > 40 * src.height) return null;
    if (std.mem.indexOfAny(u8, line.text, "OolIi") == null) return null;
    if (std.mem.indexOfAny(u8, line.text, ".,xX") == null and std.mem.indexOf(u8, line.text, "×") == null) return null;

    // One tag per decoded scalar keeps indices in token units. Never
    // write the tags back to the line or split a ligature into cells.
    var tags: [limit]u8 = undefined;
    const text = tags[0..line.spans.len];
    var offset: usize = 0;
    for (line.spans, text) |token, *tag| {
        const bytes = Field.singleToken(token, codec, line.text[offset..]) orelse return null;
        offset += bytes.len;
        tag.* = if (bytes.len == 1) bytes[0] else switch (std.unicode.utf8Decode(bytes) catch return null) {
            '×' => 'x',
            '€', '£', '¥', '₹' => '$',
            else => 0,
        };
    }
    if (offset != line.text.len) return null;
    const amount = parse(text) orelse return null;
    var runs = projection.Runs.init(src) orelse return null;
    var cells: [limit]Bounds = undefined;
    var body = Bounds{};
    for (0..amount.end) |i| {
        if (text[i] == ' ') continue;
        const ink = runs.next() orelse return null;
        if (!grid.alignedToken(line.spans, i, src.width, ink.height() / 4, ink)) return null;
        cells[i] = ink;
        if (amount.figure(i) and std.ascii.isDigit(text[i])) body.add(ink);
    }
    const next = runs.next();
    if ((amount.end == text.len) != (next == null)) return null;
    const height = body.height();
    if (height < 6) return null;
    if (amount.point < amount.end) {
        const mark = cells[amount.point];
        if (mark.height() * 2 > height or mark.top * 2 < body.top + body.bottom) return null;
    }
    const isolated = try amount.isolate(tmp, runs, codec, text, &cells, next, reader);
    var revised: [limit]ctc.CharSpan = undefined;
    var changed = false;
    var confirmed = false;
    var previous: u32 = 0;
    for (text[0..amount.end], 0..) |byte, i| {
        if (byte == ' ') continue;
        const ink = cells[i];
        defer previous = ink.end;
        if (!amount.figure(i)) continue;
        if (4 * @abs(@as(i64, ink.top) - body.top) > height or
            4 * @abs(@as(i64, ink.bottom) - body.bottom) > height) return null;
        const known = std.ascii.isDigit(byte);
        if (known and confirmed) continue;
        const token = line.spans[i];
        const local = if (isolated) |*v| v[i] else null;
        if (!known and local == null and token.prob >= 0.99) continue;
        var j = i + 1;
        while (j < amount.end and text[j] == ' ') j += 1;
        const left = if (i == 0) 0 else (previous + ink.start) / 2;
        const right = if (j != amount.end) (ink.end + cells[j].start + 1) / 2 else if (next) |n| (ink.end + n.start + 1) / 2 else src.width;
        const view = try src.crop(tmp, left, 0, right - left, src.height);
        defer view.deinit(tmp);
        const number = Symbol.readGlyph(view, runs.dark, .numeric, 0.99) orelse continue;
        if (known) {
            confirmed = number.byte == byte;
            continue;
        }
        const digit = local orelse Symbol.readGlyph(view, runs.dark, .digit, 0.90) orelse continue;
        if (number.byte != digit.byte or !amount.supported(runs, text, &cells, i, digit.byte)) continue;
        const weaker = if (digit.prob < number.prob) digit else number;
        const verified = weaker.span(codec, token) orelse continue;
        if (!changed) @memcpy(revised[0..line.spans.len], line.spans);
        revised[i] = verified;
        changed = true;
    }
    if (!confirmed or !changed) return null;
    return try Field.assemble(a, codec, revised[0..line.spans.len], line.entropy);
}

test "an integer product needs an operator and a numeric right operand" {
    const product = parse("Ix 003401").?;
    try std.testing.expectEqual(@as(usize, 1), product.quantity);
    try std.testing.expectEqual(product.end, product.point);
    for ([_][]const u8{ "Ix", "I x ", "IX - 200", "IX 4", "IIX 56A", "BI1234", "2x2O" }) |s| {
        try std.testing.expect(parse(s) == null);
    }
}

test "amounts require a quantity or prefix and a complete decimal field" {
    for ([_][]const u8{ "I x 12.50", "Ix10.90", "I X 2.3OOO", "USD1.5O", "ZZO,45", "$i.49", "2X 1.OOOO each" }) |s| {
        try std.testing.expect(parse(s) != null);
    }
    for ([_][]const u8{ "NO.19", "NO,10-G", "FOO.BAR", "I x L", "I x 3.1", "II.30", "O.12", "X 1.OO", "ABO.OO", "Q x 1.02", "1 x 1.00", "I x 1.00a", "I x 1.00.0", "I x 1.00000", "I x .50" }) |s| {
        try std.testing.expect(parse(s) == null);
    }
}

test "quantity uses its original frames and a whole multi-ID mapping" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "I", .ids = &.{ 1, 2 } },
        .{ .text = "1", .ids = &.{ 1, 3 } },
        .{ .text = " ", .ids = &.{4} },
        .{ .text = "×", .ids = &.{5} },
        .{ .text = ".", .ids = &.{6} },
    }, 7, .nfc, .kraken);
    defer codec.deinit(a);
    var src = try GrayImage.initFill(a, 62, 15, 255);
    defer src.deinit(a);
    for ([_]u32{ 2, 26, 42, 53 }) |x| {
        for ([_][]const u8{
            "..##..", ".###..", "####..", "..##..", "..##..", "..##..",
            "..##..", "..##..", "..##..", "######", "######",
        }, 2..) |row, y| {
            for (row, 0..) |v, i| if (v == '#') {
                src.set(x + @as(u32, @intCast(i)), @intCast(y), 0);
            };
        }
    }
    for (0..7) |i| {
        const delta: u32 = @intCast(i);
        src.set(14 + delta, 4 + delta, 0);
        src.set(20 - delta, 4 + delta, 0);
    }
    @memset(src.rowMut(12)[35..37], 0);
    var bytes = "I × 1.11".*;
    var tokens: [8]ctc.CharSpan = undefined;
    for (&tokens, [_]u32{ 0, 2, 3, 2, 1, 4, 1, 1 }, [_]u32{ 4, 10, 16, 23, 28, 35, 44, 55 }) |*token, mapping, x| {
        token.* = .{ .label = codec.book.?.entries[mapping].ids[0], .mapping = mapping, .start_t = x, .end_t = x + 1, .prob = 1 };
    }
    const unused = struct {
        pub fn read(_: @This(), _: std.mem.Allocator, _: GrayImage) !ctc.DecodedSequence {
            unreachable;
        }
    }{};
    tokens[0].prob = 0.5;
    const line = ctc.DecodedSequence{ .text = &bytes, .spans = &tokens, .confidence = ctc.computeConfidence(&tokens), .entropy = 0.12 };
    const grid = Field.Grid{ .steps = src.width, .scaled = src.width, .pad = 0 };
    for (0..2) |_| {
        const result = (try recognize(a, a, src, codec, line, grid, unused)).?;
        defer result.deinit(a);
        try std.testing.expectEqualStrings("1 × 1.11", result.text);
        try std.testing.expectEqualStrings("I × 1.11", line.text);
        try std.testing.expectEqualSlices(u32, &.{ 1, 3 }, result.spans[0].ids(codec));
        try std.testing.expectEqual(tokens[0].start_t, result.spans[0].start_t);
        try std.testing.expectEqual(tokens[0].end_t, result.spans[0].end_t);
        try std.testing.expectEqualDeep(tokens[1..], result.spans[1..]);
        try std.testing.expectEqual(line.entropy, result.entropy);
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    tokens[0].prob = 1;
    try std.testing.expect(try recognize(a, a, src, codec, line, grid, unused) == null);
    tokens[0].prob = 0.3;
    tokens[5].start_t = 38;
    tokens[5].end_t = 39;
    try std.testing.expect(try recognize(a, a, src, codec, line, grid, unused) == null);
    tokens[5].start_t = 35;
    tokens[5].end_t = 36;
    @memset(src.rowMut(3)[35..37], 0);
    try std.testing.expect(try recognize(a, a, src, codec, line, grid, unused) == null);
}

test "an abbreviation cannot borrow a slashed zero after a period" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 24, 16, 255);
    defer src.deinit(a);
    for ([_]u32{ 1, 13 }) |x| {
        for (2..14) |y| {
            const row = src.rowMut(@intCast(y))[x..][0..10];
            if (y < 4 or y >= 12) @memset(row[1..9], 0) else {
                @memset(row[0..2], 0);
                @memset(row[8..10], 0);
            }
        }
    }
    const first = Bounds{ .start = 1, .end = 11, .top = 2, .bottom = 14 };
    const second = Bounds{ .start = 13, .end = 23, .top = 2, .bottom = 14 };
    const cells = [_]Bounds{ .{}, second, first, .{}, second, second };
    const amount = parse("ABO.01").?;
    for (0..2) |_| {
        const runs = projection.Runs.init(src).?;
        try std.testing.expect(amount.supported(runs, "ABO.01", &cells, 2, '0'));
        try std.testing.expect(!amount.supported(runs, "ABO.23", &cells, 2, '0'));
        try std.testing.expect(!amount.supported(runs, "AOO.01", &cells, 2, '0'));
        for (0..8) |j| {
            const y: u32 = @intCast(j + 4);
            const x: u32 = @intCast(20 - j);
            @memset(src.rowMut(y)[x..][0..3], if (runs.dark) 0 else 255);
        }
        try std.testing.expect(!amount.supported(runs, "ABO.01", &cells, 2, '0'));
        for (2..14) |y| {
            const row = src.rowMut(@intCast(y));
            @memcpy(row[13..23], row[1..11]);
        }
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
}

test "isolated readings agree on the entire decimal and preserve known digits" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromAlphabet(a, &.{ "0", "1", ".", "2" }, .nfc);
    defer codec.deinit(a);
    var tokens: [4]ctc.CharSpan = undefined;
    for (&tokens, [_]u32{ 2, 3, 1, 1 }, 0..) |*token, label, i| {
        token.* = .{ .label = label, .start_t = @intCast(i), .end_t = @intCast(i), .prob = 0.97 };
    }
    var bytes = "1.00".*;
    const sample = ctc.DecodedSequence{ .text = &bytes, .spans = &tokens, .confidence = 97, .entropy = 0.05 };
    var evidence: [4]?Symbol = @splat(null);
    try std.testing.expect(accumulate(codec, "1.0O", sample, &evidence, false));
    try std.testing.expect(!accumulate(codec, "1.1O", sample, &evidence, true));
    try std.testing.expect(!accumulate(codec, "1,0O", sample, &evidence, true));
    tokens[3].prob = 0.95;
    try std.testing.expect(accumulate(codec, "1.0O", sample, &evidence, true));
    try std.testing.expectEqual(@as(f32, 0.95), evidence[3].?.prob);
    tokens[3].label = 4;
    try std.testing.expect(!accumulate(codec, "1.0O", sample, &evidence, true));
    bytes[3] = '2';
    try std.testing.expect(!accumulate(codec, "1.0O", sample, &evidence, true));
}
