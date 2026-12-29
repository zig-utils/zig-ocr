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
    for (self.point + 1..self.end) |j| {
        if (text[j] == proposed and matches(runs, cells[index], cells[j])) return true;
    }
    return false;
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
    const cells = [_]Bounds{ .{}, .{}, first, .{}, second, second };
    const amount = parse("ABO.01").?;
    for (0..2) |_| {
        const runs = projection.Runs.init(src).?;
        try std.testing.expect(amount.supported(runs, "ABO.01", &cells, 2, '0'));
        try std.testing.expect(!amount.supported(runs, "ABO.23", &cells, 2, '0'));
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
