//! Read isolated loops in a mixed line without assuming every other
//! character has one horizontal ink run. A joined pair elsewhere on
//! the line gives no evidence about this glyph's identity.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const Codec = @import("../model/codec.zig").Codec;
const ctc = @import("ctc.zig");
const projection = @import("projection.zig");
const Field = @import("GlyphField.zig");
const Symbol = @import("PrintSymbol.zig");
const InkBox = @import("InkBox.zig");
const limit = @import("PrintStars.zig").limit;

fn numberNeighbor(text: []const u8, index: usize) bool {
    for ([_]bool{ false, true }) |left| {
        var i = index;
        for (0..2) |step| {
            if (left) {
                if (i == 0) break;
                i -= 1;
            } else {
                if (i + 1 == text.len) break;
                i += 1;
            }
            if (std.ascii.isDigit(text[i])) return true;
            if (step != 0 or std.mem.indexOfScalar(u8, ".,:/-", text[i]) == null) break;
        }
    }
    return false;
}

fn inWord(text: []const u8, i: usize) bool {
    return (i > 0 and std.ascii.isAlphabetic(text[i - 1])) or (i + 1 < text.len and std.ascii.isAlphabetic(text[i + 1]));
}

// A capital D carries a straight stroke through the corners on the
// left. On an oval both shoulders taper toward the center.
fn stem(box: InkBox) bool {
    const w = box.w;
    const h = box.h;
    // A half-contrast crop can cut off just the convex part of an O.
    // Check the column outside the proposed stem on the original grid.
    // If it carries ink, only a wider, still isolated outline can qualify.
    if (box.x == 0) return false;
    for (0..h) |j| {
        const pixel = box.src.at(box.x - 1, box.y + @as(u32, @intCast(j)));
        if (3 * @abs(@as(i16, box.paper) - pixel) >= box.range) return false;
    }
    if (3 * @min(box.ink(0, 0), box.ink(0, h - 1)) < box.range) return false;
    var shaft = false;
    for (0..(w + 3) / 4) |col| {
        var solid: u32 = 0;
        for (0..h) |row| {
            if (2 * box.ink(@intCast(col), @intCast(row)) >= box.range) solid += 1;
        }
        if (solid + 1 >= h) shaft = true;
    }
    if (!shaft) return false;
    for ([_]bool{ false, true }) |bottom| {
        var left: u32 = 0;
        var right: u32 = 0;
        const rows = (h + 4) / 5;
        const cols = (w + 3) / 4;
        for (0..rows) |j| {
            const y: u32 = @intCast(if (bottom) h - 1 - j else j);
            for (0..cols) |k| {
                const x: u32 = @intCast(k);
                left += box.ink(x, y);
                right += box.ink(w - 1 - x, y);
            }
        }
        if (2 * left < cols * rows * box.range or 4 * left < 4 * right + cols * rows * box.range) return false;
    }
    return true;
}

fn depth(box: InkBox, x: u32, y: u32, reverse: bool) u32 {
    return if (reverse) box.ink(box.w - 1 - x, box.h - 1 - y) else box.ink(x, y);
}

// In a six the tail leaves the upper right open. Inside the bowl,
// light paper is bounded by ink in all four directions. Rotating
// the measurement by half a turn tests the same features on a nine.
fn bowl(box: InkBox, reverse: bool) bool {
    const w = box.w;
    const h = box.h;
    const x = w / 2;
    const y = 7 * h / 10;
    if (3 * depth(box, x, y, reverse) > box.range) return false;
    var sides: [4]u32 = @splat(0);
    for (0..w) |j| {
        const k = @intFromBool(j > x);
        sides[k] = @max(sides[k], depth(box, @intCast(j), y, reverse));
    }
    for (h / 3..h) |j| {
        const k: usize = 2 + @as(usize, @intFromBool(j > y));
        sides[k] = @max(sides[k], depth(box, x, @intCast(j), reverse));
    }
    if (2 * std.mem.min(u32, &sides) < box.range) return false;
    var opening: u32 = 0;
    for (h / 6..h / 2) |row| {
        var peak: u32 = 0;
        for ((w + 1) / 2..w) |col| peak = @max(peak, depth(box, @intCast(col), @intCast(row), reverse));
        if (3 * peak <= box.range) opening += 1;
    }
    return opening >= @max(1, h / 10);
}

// A horizontal projection can combine the figure and a fragment
// of a different line in the same columns. These glyphs have no
// detached marks. Allow one missing printer row, but require ink
// somewhere in each pair of rows at the faint outline threshold.
fn continuous(box: InkBox) bool {
    var gap = false;
    for (0..box.h) |row| {
        const empty = for (0..box.w) |col| {
            if (4 * box.ink(@intCast(col), @intCast(row)) >= box.range) break false;
        } else true;
        if (gap and empty) return false;
        gap = empty;
    }
    return true;
}

test "a detached fragment cannot supply the tail of a figure" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 14, 20, 240);
    defer src.deinit(a);
    for (6..19) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[2..4], 15);
        @memset(row[10..12], 15);
        if (y == 6 or y == 18) @memset(row[2..12], 15);
    }
    @memset(src.rowMut(1)[5..9], 15);
    for (0..2) |_| {
        var runs = projection.Runs.init(src).?;
        const box = InkBox.fromRun(runs, runs.next().?);
        try std.testing.expect(!continuous(box));
        try std.testing.expect((try classify(a, runs, .{ .start = 2, .end = 12, .top = 1, .bottom = 19 }, false, '0')) == null);
        for (2..5) |j| src.rowMut(@intCast(j))[5] = if (runs.dark) 160 else 95;
        try std.testing.expect(continuous(box));
        for (2..5) |j| src.rowMut(@intCast(j))[5] = runs.paper;
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
}

fn classify(tmp: std.mem.Allocator, runs: projection.Runs, ink: projection.Bounds, word: bool, prior: u8) !?Symbol {
    const box = InkBox.fromRun(runs, ink);
    if (!continuous(box) or (word and !stem(box))) return null;
    const patch = try runs.src.crop(tmp, box.x, box.y, box.w, box.h);
    defer patch.deinit(tmp);
    if (word) {
        const letter = Symbol.readGlyph(patch, runs.dark, .letter, 0.999) orelse return null;
        return if (letter.byte == 'D') letter else null;
    }
    const glyph = Symbol.readGlyph(patch, runs.dark, .counter, 0.999) orelse return null;
    if (glyph.byte == prior) return null;
    if (glyph.byte == '0') return if (box.closedSlash()) glyph else null;
    if (!std.ascii.isDigit(prior) or !bowl(box, glyph.byte == '9')) return null;
    const digit = Symbol.readGlyph(patch, runs.dark, .numeric, 0.8) orelse return null;
    return if (digit.byte == glyph.byte) glyph else null;
}

fn aligned(grid: Field.Grid, width: u32, glyph: projection.Bounds, spans: []const ctc.CharSpan, i: usize) bool {
    const frames = projection.frames(width, glyph, grid.steps, grid.scaled, grid.pad, grid.steps) orelse return false;
    if (i > 0 and spans[i - 1].end_t >= frames.start) return false;
    if (i + 1 < spans.len and spans[i + 1].start_t < frames.end) return false;
    return grid.alignedToken(spans, i, width, 0, glyph);
}

pub fn recognize(a: std.mem.Allocator, tmp: std.mem.Allocator, src: GrayImage, codec: Codec, line: ctc.DecodedSequence, grid: Field.Grid) !?ctc.DecodedSequence {
    const spans = line.spans;
    if (spans.len < 2 or spans.len > limit or src.height < 7 or src.height > 96 or src.width > limit * src.height) return null;
    var tags: [limit]u8 = undefined;
    const text = tags[0..spans.len];
    var offset: usize = 0;
    for (spans, text) |token, *byte| {
        const label = Field.singleToken(token, codec, line.text[offset..]) orelse return null;
        offset += label.len;
        byte.* = label[0];
    }
    if (offset != line.text.len) return null;
    var indices: [limit]usize = undefined;
    var count: usize = 0;
    for (text, spans, 0..) |prior, token, i| {
        if (token.prob >= 0.999) continue;
        const word = prior == 'O' and inWord(text, i);
        const figure = std.ascii.isDigit(prior) or std.mem.indexOfScalar(u8, "@OoQ", prior) != null;
        if (!word and !(figure and numberNeighbor(text, i))) continue;
        indices[count] = i;
        count += 1;
    }
    if (count == 0) return null;
    const initial = projection.Runs.init(src) orelse return null;
    var candidates: [limit]?Symbol = @splat(null);
    inline for (.{ projection.Runs.next, projection.Runs.nextOutline }) |next| {
        var runs = initial;
        while (next(&runs)) |glyph| {
            const w = glyph.end - glyph.start;
            const h = glyph.height();
            if (h < 7 or w < 5 or w > h or 3 * w < h or 2 * h < src.height) continue;
            for (indices[0..count]) |i| {
                if (!aligned(grid, src.width, glyph, spans, i)) continue;
                const word = text[i] == 'O' and inWord(text, i);
                const symbol = try classify(tmp, runs, glyph, word, text[i]) orelse break;
                if (candidates[i]) |prev| if (prev.byte != symbol.byte) return null;
                candidates[i] = symbol;
                break;
            }
        }
    }
    var tokens: [limit]ctc.CharSpan = undefined;
    @memcpy(tokens[0..spans.len], spans);
    var changed = false;
    for (indices[0..count]) |i| {
        const token = spans[i];
        const symbol = candidates[i] orelse continue;
        tokens[i] = symbol.span(codec, token) orelse return null;
        changed = true;
    }
    if (!changed) return null;
    return try Field.assemble(a, codec, tokens[0..spans.len], line.entropy);
}

fn paint(src: *GrayImage, glyph: []const []const u8, turn: bool) void {
    @memset(src.pixels, 240);
    for (glyph, 0..) |row, j| {
        for (row, 0..) |c, i| {
            const x = if (turn) row.len - 1 - i else i;
            const y = if (turn) glyph.len - 1 - j else j;
            if (c == '#') src.set(@intCast(2 + x), @intCast(1 + y), 15);
        }
    }
}

test "local digit evidence survives a joined suffix and preserves multi-ID timing" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "4", .ids = &.{ 1, 2 } },
        .{ .text = "6", .ids = &.{ 1, 3 } },
        .{ .text = "9", .ids = &.{ 1, 4 } },
        .{ .text = "1", .ids = &.{5} },
        .{ .text = "P", .ids = &.{6} },
        .{ .text = "0", .ids = &.{ 1, 7 } },
    }, 8, .nfc, .tesseract);
    defer codec.deinit(a);
    var src = try GrayImage.initFill(a, 30, 17, 240);
    defer src.deinit(a);
    const six = &[_][]const u8{
        "......##..",
        ".....##...",
        "....##....",
        "...##.....",
        "..##......",
        ".##.......",
        ".##.......",
        "##.#####..",
        "###....##.",
        "##......##",
        "##......##",
        "##......##",
        "##......##",
        ".##....##.",
        "..######..",
    };
    const slashed = &[_][]const u8{
        "..######..",
        ".##....##.",
        "##......##",
        "##.....###",
        "##....####",
        "##...##.##",
        "##...##.##",
        "##..##..##",
        "##.##...##",
        "##.##...##",
        "####....##",
        "###.....##",
        "##......##",
        ".##....##.",
        "..######..",
    };
    var tokens = [_]ctc.CharSpan{
        .{ .label = 1, .mapping = 0, .prob = 0.75, .start_t = 5, .end_t = 8 },
        .{ .label = 5, .mapping = 3, .prob = 1, .start_t = 16, .end_t = 17 },
        .{ .label = 6, .mapping = 4, .prob = 1, .start_t = 24, .end_t = 26 },
    };
    var bytes = "41P".*;
    const line = ctc.DecodedSequence{ .text = &bytes, .spans = &tokens, .confidence = 92, .entropy = 0.04 };
    const grid = Field.Grid{ .steps = src.width, .scaled = src.width, .pad = 0 };
    for ([_][]const u8{ "61P", "91P", "01P" }, [_]u32{ 3, 4, 7 }) |expected, id| {
        paint(&src, if (id == 7) slashed else six, id == 4);
        // Two stems share a horizontal stroke. Covering the entire
        // suffix with solid ink would reverse the line polarity.
        for (1..16) |y| {
            const row = src.rowMut(@intCast(y));
            @memset(row[16..18], 15);
            @memset(row[22..24], 15);
            if (y == 2) @memset(row[14..28], 15);
            if (y == 8) @memset(row[22..28], 15);
            if (y > 2 and y < 8) row[27] = 15;
        }
        for (0..2) |_| {
            const out = try recognize(a, a, src, codec, line, grid) orelse {
                std.debug.print("no local reading for {s}\n", .{expected});
                return error.TestUnexpectedResult;
            };
            defer out.deinit(a);
            try std.testing.expectEqualStrings(expected, out.text);
            try std.testing.expectEqualSlices(u32, &.{ 1, id }, out.spans[0].ids(codec));
            try std.testing.expectEqual(tokens[0].start_t, out.spans[0].start_t);
            try std.testing.expectEqual(tokens[0].end_t, out.spans[0].end_t);
            try std.testing.expectEqualDeep(tokens[1..], out.spans[1..]);
            tokens[1].start_t = 10;
            try std.testing.expect(try recognize(a, a, src, codec, line, grid) == null);
            tokens[1].start_t = 16;
            tokens[0].prob = 1;
            try std.testing.expect(try recognize(a, a, src, codec, line, grid) == null);
            tokens[0].prob = 0.75;
            for (src.pixels) |*v| v.* = 255 - v.*;
        }
    }
    try std.testing.expect(!numberNeighbor("A@B", 1));
    try std.testing.expect(numberNeighbor("0.6", 2));
    try std.testing.expect(!numberNeighbor("0 6", 2));
}

test "a capital stem must reach both corners beside a rounded shoulder" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 22, 15, 240);
    defer src.deinit(a);
    paint(&src, &.{
        "########...",
        "#########..",
        "##.....###.",
        "##......###",
        "##.......##",
        "##.......##",
        "##.......##",
        "##.......##",
        "##.......##",
        "##......###",
        "##.....###.",
        "#########..",
        "########...",
    }, false);
    const bounds = projection.Bounds{ .start = 2, .end = 13, .top = 1, .bottom = 14 };
    const runs = projection.Runs.init(src).?;
    const result = (try classify(a, runs, bounds, true, 'O')).?;
    try std.testing.expectEqual(@as(u8, 'D'), result.byte);
    for (4..11) |y| src.rowMut(@intCast(y))[1] = 150;
    try std.testing.expect(!stem(InkBox.fromRun(runs, bounds)));
    var outer = bounds;
    outer.start -= 1;
    try std.testing.expect(!stem(InkBox.fromRun(runs, outer)));
    for (4..11) |y| src.rowMut(@intCast(y))[1] = 240;
    for (1..4) |y| @memset(src.rowMut(@intCast(y))[2..4], 240);
    try std.testing.expect(!stem(InkBox.fromRun(runs, bounds)));
    try std.testing.expect((try classify(a, runs, bounds, true, 'O')) == null);
    try std.testing.expect(inWord("AO.", 1));
    try std.testing.expect(!inWord("O.", 0));
}
