//! Use the paper between adjacent glyphs to test a single CTC word
//! boundary. Keep the model's complete reading and its character spans.
const std = @import("std");
const Image = @import("../image/Image.zig");
const GrayImage = Image.GrayImage;
const projection = @import("projection.zig");
const ctc = @import("ctc.zig");
const Codec = @import("../model/codec.zig").Codec;
const WordGap = @This();

index: usize,
scale: u32 = 18,
fixed_pitch: bool = false,
expansion: ?struct { cut: u32, extra: [2]u32 } = null,

// In fixed-pitch text a narrow glyph leaves extra paper on either
// side. A real space shifts the following centers by a full advance.
// Measure in half pixels and allow for rounding of both ink edges.
fn uniformAdvance(grid: projection.Runs, height: u32) bool {
    var runs = grid;
    const first = runs.next() orelse return false;
    if (2 * first.height() < height) return false;
    var previous = first.start + first.end;
    var shortest: u32 = std.math.maxInt(u32);
    var longest: u32 = 0;
    var count: u32 = 0;
    while (runs.next()) |run| {
        if (2 * run.height() < height) return false;
        const center = run.start + run.end;
        shortest = @min(shortest, center - previous);
        longest = @max(longest, center - previous);
        previous = center;
        count += 1;
    }
    if (count < 3 or 2 * longest > 3 * shortest) return false;
    const span = previous - first.start - first.end;
    return longest - shortest <= 4 or 4 * (longest - shortest) * count <= span;
}

// In very small type the whitespace around narrow glyphs rounds to
// whole columns. Enlarging the line for inference can turn those
// columns into a word break.
fn smallPrint(src: GrayImage, text: []const u8) ?WordGap {
    if (src.height > @import("InkBox.zig").max_height or text.len < 4) return null;
    const at = std.mem.indexOfScalar(u8, text, ' ') orelse return null;
    if (at == 0 or at + 1 == text.len) return null;
    for (text, 0..) |c, i| {
        if (i != at and !std.ascii.isAlphabetic(c)) return null;
    }
    // A second capitalized word carries independent evidence of a break.
    if (std.ascii.isUpper(text[at + 1]) and at + 2 < text.len and std.ascii.isLower(text[at + 2])) return null;

    const grid = projection.Runs.init(src) orelse return null;
    var runs = grid;
    var body = runs.next() orelse return null;
    var largest: u32 = 0;
    var second: u32 = 0;
    var total: u32 = 0;
    var count: u32 = 0;
    while (runs.next()) |run| {
        const gap = run.start - body.end;
        second = @max(second, @min(largest, gap));
        largest = @max(largest, gap);
        total += gap;
        count += 1;
        body.add(run);
    }
    // Compare the widest interval with the runner-up, mean paper
    // width, line height and average letter advance. The one-column
    // tolerance accounts for the quantization on the source grid.
    const width = body.end - body.start;
    if (count < 2 or body.height() < 5) return null;
    const similar = largest <= second + 1 and largest * count < 2 * total and
        2 * largest <= body.height() and 3 * largest * (text.len - 1) <= 2 * width;
    const fixed = count + 2 == text.len and std.ascii.isLower(text[at + 1]) and
        body.height() >= 6 and uniformAdvance(grid, body.height());
    if (!similar and !fixed) return null;
    if ((18 * src.width + 10) / 20 == (17 * src.width + 10) / 20) return null;
    const gap = WordGap{ .index = at, .fixed_pitch = fixed };
    if (src.height <= 20) return gap;
    return gap.inWord(text);
}

// At the boundary of two lowercase runs, a thin upright beside a
// side bearing may still occupy a full space on the first two grids.
// In variable pitch require a continuation and keep distinct capitals
// and isolated suffixes out of this tighter pitch check.
pub fn inWord(self: WordGap, text: []const u8) ?WordGap {
    const at = self.index;
    if (self.expansion != null) return null;
    // Start with the least compression that can resolve a break.
    // A tighter grid can merge neighboring letters in small print.
    if (self.scale == 18 and at > 0 and at + 2 < text.len and
        std.ascii.isLower(text[at - 1]) and std.ascii.isLower(text[at + 1]))
    {
        return .{ .index = at, .scale = 16, .fixed_pitch = self.fixed_pitch };
    }
    // A narrow glyph in a fixed cell can retain wide side bearings
    // even on the intermediate grid.
    if (self.fixed_pitch and self.scale > 14) return .{ .index = at, .scale = 14 };
    return null;
}

pub fn contracted(at: usize) WordGap {
    return .{ .index = at, .scale = 16 };
}

// A colon has two short bands of ink. Its narrow projection can be
// pooled into the preceding word even after a full word space.
pub fn twoDots(grid: projection.Runs, run: projection.Bounds) bool {
    const w = run.end - run.start;
    if (2 * w > run.height()) return false;
    var heights = [_]u32{ 0, 0 };
    var count: usize = 0;
    var occupied = false;
    for (run.top..run.bottom) |y| {
        const ink = for (grid.src.row(@intCast(y))[run.start..run.end]) |v| {
            if (grid.ink(v)) break true;
        } else false;
        if (ink) {
            if (!occupied) count += 1;
            if (count > heights.len) return false;
            heights[count - 1] += 1;
        }
        occupied = ink;
    }
    if (count != 2) return false;
    const small, const large = std.mem.minMax(u32, &heights);
    return 3 * small >= large and w <= 2 * large;
}

fn beforeColon(src: GrayImage, text: []const u8, at: usize) ?WordGap {
    if (at < 2 or text[at - 1] == ' ' or std.mem.indexOfScalar(u8, text[at + 1 ..], ':') != null) return null;
    var letters = false;
    for (text[0..at]) |c| {
        if (std.ascii.isAlphabetic(c)) letters = true;
    }
    if (!letters) return null;
    var runs = projection.Runs.init(src) orelse return null;
    var body = runs.next() orelse return null;
    var largest: u32 = 0;
    var found: ?WordGap = null;
    while (runs.next()) |run| {
        const gap = run.start - body.end;
        const h = body.height();
        // Compare against the printed line, including prior spaces.
        // A normal side bearing on a narrow letter is insufficient.
        if (h >= 8 and largest != 0 and 3 * gap > 2 * h and gap <= 2 * h and
            gap >= 2 * largest and 2 * run.height() >= h and 4 * run.height() <= 5 * h and
            3 * @abs(@as(i64, run.bottom) - body.bottom) <= h and twoDots(runs, run))
        {
            var tail = runs;
            if ((tail.next() == null) == (at + 1 == text.len)) {
                if (found != null) return null;
                found = .{
                    .index = at,
                    .expansion = .{ .cut = body.end + gap / 2, .extra = .{ (4 * h + 2) / 5, h } },
                };
            }
        }
        largest = @max(largest, gap);
        body.add(run);
    }
    return found;
}

// A quantity and a short unit can share a single recurrent context.
// Require the break to follow the measured digit runs. A fragmented
// digit or a subscript cannot establish a gap between full-size glyphs.
pub fn measure(src: GrayImage, text: []const u8) ?WordGap {
    if (text.len < 2 or text.len > src.width) return null;
    if (std.mem.indexOfScalar(u8, text, ':')) |at| return beforeColon(src, text, at);
    if (!std.ascii.isDigit(text[0])) return smallPrint(src, text);
    var n: usize = 1;
    while (n < text.len and std.ascii.isDigit(text[n])) n += 1;
    if (n == text.len or !std.ascii.isAlphabetic(text[n])) return null;
    var end = n + 1;
    while (end < text.len and std.ascii.isAlphabetic(text[end])) end += 1;
    if (end < text.len) {
        if (text[end] != ' ' or end + 1 == text.len) return null;
        for (text[end + 1 ..]) |c| {
            if (!std.ascii.isDigit(c) and c != '.' and c != ',') return null;
        }
    }

    var runs = projection.Runs.init(src) orelse return null;
    var digits = runs.next() orelse return null;
    var smallest = digits.height();
    var spacing: u32 = 0;
    for (1..n) |_| {
        const next = runs.next() orelse return null;
        smallest = @min(smallest, next.height());
        spacing = @max(spacing, next.start - digits.end);
        digits.add(next);
    }
    const letter = runs.next() orelse return null;
    const gap = letter.start - digits.end;
    const h = @max(digits.height(), letter.height());
    if (h < 10 or 5 * gap < 2 * h or gap > 2 * h or gap < 2 * spacing or
        3 * smallest < 2 * h or 2 * letter.height() < h or
        4 * @abs(@as(i64, digits.bottom) - letter.bottom) > h) return null;
    return .{
        .index = n,
        .expansion = .{
            .cut = digits.end + gap / 2,
            .extra = .{ (h + 1) / 2, (4 * h + 2) / 5 },
        },
    };
}

pub fn sample(self: WordGap, a: std.mem.Allocator, src: GrayImage, second: bool) !GrayImage {
    const expansion = self.expansion orelse {
        const scale = self.scale - @as(u32, @intFromBool(second));
        return src.resizeLanczos3(a, (scale * src.width + 10) / 20, src.height);
    };
    const extra = expansion.extra[@intFromBool(second)];
    var out = try GrayImage.init(a, src.width + extra, src.height);
    for (0..src.height) |row| {
        const y: u32 = @intCast(row);
        const input = src.row(y);
        const dst = out.rowMut(y);
        @memcpy(dst[0..expansion.cut], input[0..expansion.cut]);
        @memset(dst[expansion.cut..][0..extra], input[expansion.cut]);
        @memcpy(dst[expansion.cut + extra ..], input[expansion.cut..]);
    }
    return out;
}

// Map each inserted column to its source boundary. Only the second
// sample survives the two independent readings.
pub fn boundaries(self: WordGap, a: std.mem.Allocator, size: u32) ![]const u32 {
    const expansion = self.expansion.?;
    const map = try a.alloc(u32, size + 1);
    for (map, 0..) |*v, i| {
        const x: u32 = @intCast(i);
        v.* = x - @min(x -| expansion.cut, expansion.extra[1]);
    }
    return map;
}

pub fn confirms(self: WordGap, codec: Codec, before: ctc.DecodedSequence, after: ctc.DecodedSequence) bool {
    if (after.confidence < 85) return false;
    return if (self.expansion == null)
        sameInk(codec, after, before, self.index)
    else
        sameInk(codec, before, after, self.index);
}

fn sameInk(codec: Codec, joined: ctc.DecodedSequence, split: ctc.DecodedSequence, at: usize) bool {
    if (joined.spans.len != joined.text.len or split.spans.len != split.text.len or
        split.spans.len != joined.spans.len + 1 or at == 0 or at >= joined.spans.len or
        split.text[at] != ' ' or !std.mem.eql(u8, split.spans[at].text(codec), " ")) return false;
    for (joined.spans, 0..) |token, i| {
        const j = i + @as(usize, @intFromBool(i >= at));
        const other = split.spans[j];
        if (token.label != other.label or token.mapping != other.mapping or
            joined.text[i] != split.text[j] or !std.mem.eql(u8, token.text(codec), joined.text[i..][0..1])) return false;
    }
    return true;
}

test "a wide quantity gap preserves ink and all original boundaries" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 54, 24, 230);
    defer src.deinit(a);
    for (2..22) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[2..10], 20);
        @memset(row[13..21], 20);
        @memset(row[34..44], 20);
    }
    for (0..2) |_| {
        const field = measure(src, "23X").?;
        try std.testing.expectEqual(@as(usize, 2), field.index);
        try std.testing.expect(measure(src, "2X") == null);
        try std.testing.expect(measure(src, "23 X") == null);
        try std.testing.expect(measure(src, "23X9") == null);
        const image = try field.sample(a, src, true);
        defer image.deinit(a);
        const map = try field.boundaries(a, image.width);
        defer a.free(map);
        try std.testing.expectEqual(@as(u32, 70), image.width);
        try std.testing.expectEqual(src.width, map[image.width]);
        for (map[0..image.width], 0..) |x, i| {
            try std.testing.expect(map[i + 1] == x or map[i + 1] == x + 1);
            for (0..src.height) |y| try std.testing.expectEqual(src.row(@intCast(y))[x], image.row(@intCast(y))[i]);
        }
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    @memset(src.rowMut(13)[23..33], 20);
    try std.testing.expect(measure(src, "23X") == null);
}

test "a word break cannot change a multi-ID character" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "2", .ids = &.{ 1, 2 } },
        .{ .text = "X", .ids = &.{ 1, 3 } },
        .{ .text = " ", .ids = &.{4} },
    }, 5, .nfc, .kraken);
    defer codec.deinit(a);
    const digit = ctc.CharSpan{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 1, .prob = 1 };
    const space = ctc.CharSpan{ .label = 4, .mapping = 2, .start_t = 2, .end_t = 2, .prob = 1 };
    var letter = digit;
    letter.mapping = 1;
    var left = [_]ctc.CharSpan{ digit, letter };
    var right = [_]ctc.CharSpan{ digit, space, letter };
    var joined = "2X".*;
    var split = "2 X".*;
    const before = ctc.DecodedSequence{ .text = &joined, .spans = &left, .confidence = 93, .entropy = 0.01 };
    const after = ctc.DecodedSequence{ .text = &split, .spans = &right, .confidence = 92, .entropy = 0.01 };
    try std.testing.expect(sameInk(codec, before, after, 1));
    right[2].mapping = 0;
    try std.testing.expect(!sameInk(codec, before, after, 1));
}

test "a repeated small gap permits a pitch check but an isolated wide gap does not" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 34, 14, 230);
    defer src.deinit(a);
    for (2..12) |y| {
        for ([_]usize{ 1, 7, 14, 20, 27 }) |x| @memset(src.rowMut(@intCast(y))[x..][0..4], 20);
    }
    for (0..2) |_| {
        const gap = measure(src, "ab cde").?;
        try std.testing.expectEqual(@as(usize, 2), gap.index);
        try std.testing.expect(gap.expansion == null);
        const tight = gap.inWord("ab cde").?;
        try std.testing.expectEqual(@as(u32, 16), tight.scale);
        const variable = WordGap{ .index = 2 };
        try std.testing.expect(variable.inWord("ab cde").?.inWord("ab cde") == null);
        try std.testing.expect(variable.inWord("AB CDE") == null);
        try std.testing.expect(variable.inWord("ab c") == null);
        const enlarged = try src.resizeLanczos3(a, 68, 28);
        defer enlarged.deinit(a);
        try std.testing.expectEqual(tight.scale, measure(enlarged, "ab cde").?.scale);
        try std.testing.expect(measure(enlarged, "AB CDE") == null);
        const first = try gap.sample(a, src, false);
        defer first.deinit(a);
        const second = try gap.sample(a, src, true);
        defer second.deinit(a);
        try std.testing.expect(first.width > second.width and first.width < src.width);
        try std.testing.expect(measure(src, "ab Cde") == null);
        try std.testing.expect(measure(src, "ab c d") == null);
        try std.testing.expect(measure(src, "ab cd.") == null);
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    for (2..12) |y| @memset(src.rowMut(@intCast(y))[14..18], 230);
    try std.testing.expect(measure(src, "ab cd") == null);
}

test "only a detached two-dot colon can establish a new break" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 40, 20, 235);
    defer src.deinit(a);
    for (2..18) |y| {
        @memset(src.rowMut(@intCast(y))[1..7], 15);
        @memset(src.rowMut(@intCast(y))[10..16], 15);
    }
    for ([_]u32{ 5, 6, 15, 16 }) |y| @memset(src.rowMut(y)[29..31], 15);
    for (0..2) |_| {
        const gap = measure(src, "AB:").?;
        try std.testing.expectEqual(@as(usize, 2), gap.index);
        try std.testing.expect(measure(src, "AB :") == null);
        try std.testing.expect(measure(src, "AB:2") == null);
        try std.testing.expect(measure(src, "12:") == null);
        const widened = try gap.sample(a, src, true);
        defer widened.deinit(a);
        const map = try gap.boundaries(a, widened.width);
        defer a.free(map);
        try std.testing.expectEqual(src.width, map[widened.width]);
        for (0..src.height) |y| {
            const row: u32 = @intCast(y);
            for (widened.row(row), map[0..widened.width]) |v, x| try std.testing.expectEqual(src.row(row)[x], v);
        }
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    for (2..18) |y| @memset(src.rowMut(@intCast(y))[36..39], 15);
    try std.testing.expect(measure(src, "AB: 2") != null);
    try std.testing.expect(measure(src, "AB:") == null);
    src.set(29, 10, 15);
    try std.testing.expect(measure(src, "AB: 2") == null);
    for (7..15) |y| src.set(29, @intCast(y), 15);
    try std.testing.expect(measure(src, "AB: 2") == null);
}

test "uniform letter centers distinguish paired narrow stems from a full space" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 62, 14, 245);
    defer img.deinit(a);
    for (0..2) |shift| {
        @memset(img.pixels, 245);
        for (2..12) |y| {
            const row = img.rowMut(@intCast(y));
            for (0..6) |i| {
                const width: usize = if (i == 2 or i == 3) 2 else 6;
                const center = 5 + 8 * i + (if (i >= 3) 8 * shift else 0);
                @memset(row[center - width / 2 ..][0..width], 15);
            }
        }
        for (0..2) |_| {
            if (shift == 0) {
                const gap = measure(img, "let ter").?;
                try std.testing.expect(gap.fixed_pitch);
                const medium = gap.inWord("let ter").?;
                try std.testing.expectEqual(@as(u32, 16), medium.scale);
                const narrow = medium.inWord("let ter").?;
                try std.testing.expectEqual(@as(u32, 14), narrow.scale);
                try std.testing.expect(narrow.inWord("let ter") == null);
                try std.testing.expectEqual(@as(usize, 3), gap.index);
                try std.testing.expect(measure(img, "let term") == null);
                try std.testing.expect(measure(img, "one Two") == null);
            } else try std.testing.expect(measure(img, "one two") == null);
            for (img.pixels) |*v| v.* = 255 - v.*;
        }
    }
}
