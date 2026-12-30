//! Recover a detached apostrophe only when the adjacent letters and
//! the elevated mark have disjoint evidence on the original frame grid.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const Codec = @import("../model/codec.zig").Codec;
const ctc = @import("ctc.zig");
const projection = @import("projection.zig");
const Field = @import("GlyphField.zig");
const Symbol = @import("PrintSymbol.zig");
const Bounds = projection.Bounds;
const limit = 48;

fn bodyFor(left: Bounds, mark: Bounds, right: Bounds) ?Bounds {
    var body = left;
    body.add(right);
    const h = body.height();
    if (h < 6 or 3 * @min(left.height(), right.height()) < 2 * h or
        @min(left.end - left.start, right.end - right.start) < @max(3, (h + 2) / 3)) return null;
    if (mark.height() < 3 or 5 * mark.height() < h or 2 * mark.height() > h or
        mark.end - mark.start >= mark.height() or mark.top > body.top + h / 12 or
        5 * mark.bottom > 5 * body.top + 3 * h) return null;
    return body;
}

// Check both gaps at lower contrast. A pale horizontal stroke can
// join the mark to a capital even beside a much shorter letter.
fn separateOutline(runs: projection.Runs, left: Bounds, mark: Bounds, right: Bounds, h: u32, min_gap: u32) bool {
    var outline = runs;
    outline.x = left.end - 1;
    const before = outline.nextOutline() orelse return false;
    const elevated = outline.nextOutline() orelse return false;
    const after = outline.nextOutline() orelse return false;
    return elevated.start <= mark.start and elevated.end >= mark.end and
        elevated.bottom <= mark.bottom + h / 8 and after.start <= right.start and
        elevated.start - before.end >= min_gap and after.start - elevated.end >= min_gap;
}

const Insertion = struct {
    index: usize,
    span: ctc.CharSpan,
};

fn locate(src: GrayImage, grid: Field.Grid, tokens: []const ctc.CharSpan, text: []const u8, cells: []const Bounds, j: usize, body: Bounds, center: u32) ?usize {
    const margin = body.height() / 6;
    for (1..tokens.len) |i| {
        if (tokens[i - 1].end_t >= center or tokens[i].start_t <= center) continue;
        if (!std.ascii.isAlphanumeric(text[i - 1]) or !std.ascii.isAlphabetic(text[i])) return null;
        if (!grid.alignedToken(tokens, i - 1, src.width, margin, cells[j - 1]) or
            !grid.alignedToken(tokens, i, src.width, margin, cells[j + 1])) return null;
        return i;
    }
    return null;
}

pub fn recognize(a: std.mem.Allocator, tmp: std.mem.Allocator, src: GrayImage, codec: Codec, line: ctc.DecodedSequence, grid: Field.Grid) !?ctc.DecodedSequence {
    const tokens = line.spans;
    if (tokens.len < 2 or tokens.len > limit or src.height < 7 or src.height > 96 or src.width > 40 * src.height) return null;
    var tags: [limit]u8 = undefined;
    const text = tags[0..tokens.len];
    var offset: usize = 0;
    var count: usize = 0;
    for (tokens, text) |token, *byte| {
        const label = Field.singleToken(token, codec, line.text[offset..]) orelse return null;
        offset += label.len;
        byte.* = label[0];
        count += @intFromBool(label[0] != ' ');
    }
    if (offset != line.text.len or count < 2) return null;
    var runs = projection.Runs.init(src) orelse return null;
    var storage: [2 * limit + 1]Bounds = undefined;
    var n: usize = 0;
    while (runs.next()) |ink| {
        if (n == 2 * count + 1) return null;
        storage[n] = ink;
        n += 1;
    }
    if (n <= count) return null;
    const cells = storage[0..n];
    var candidate: ?Insertion = null;
    for (1..n - 1) |j| {
        const left = cells[j - 1];
        const mark = cells[j];
        const right = cells[j + 1];
        const body = bodyFor(left, mark, right) orelse continue;
        const frames = projection.frames(src.width, mark, grid.steps, grid.scaled, grid.pad, grid.steps) orelse continue;
        const center: u32 = @intCast(frames.start + (frames.end - frames.start - 1) / 2);
        const i = locate(src, grid, tokens, text, cells, j, body, center) orelse continue;
        const gap = @min(mark.start - left.end, right.start - mark.end);
        const h = body.height();
        // A quote clears the x-height. At cap height a broken arm or
        // serif can look identical, so require two full-height letters
        // and gaps that persist when their antialiased rims are included.
        const rise = @max(left.top, right.top) -| mark.top;
        const clears_shorter = rise >= 2 and 6 * rise >= h;
        if (!clears_shorter) {
            if (std.ascii.isLower(text[i - 1]) or std.ascii.isLower(text[i]) or
                6 * gap < h) continue;
        } else if (10 * gap < h) continue;
        const clears_both = mark.top + 2 <= body.top and 6 * (body.top - mark.top) >= h;
        if (!clears_both and !separateOutline(runs, left, mark, right, h, if (clears_shorter) 1 else 2)) continue;
        // Sparse, disconnected specks are poor evidence even if their
        // tight crop has the proportions of a printed apostrophe.
        var mass: u32 = 0;
        for (mark.top..mark.bottom) |y| {
            for (src.row(@intCast(y))[mark.start..mark.end]) |v| mass += @abs(@as(i16, runs.paper) - v);
        }
        if (2 * mass < runs.contrast() * mark.height() * (mark.end - mark.start)) continue;
        const l = (left.end + mark.start) / 2;
        const r = (mark.end + right.start + 1) / 2;
        const patch = try src.crop(tmp, l, 0, r - l, src.height);
        defer patch.deinit(tmp);
        const symbol = Symbol.apostrophe(patch, runs.dark, body) orelse continue;
        if (candidate != null) return null;
        var span = symbol.span(codec, tokens[i]) orelse return null;
        span.start_t = center;
        span.end_t = center;
        candidate = .{ .index = i, .span = span };
    }
    const add = candidate orelse return null;
    var revised: [limit + 1]ctc.CharSpan = undefined;
    @memcpy(revised[0..add.index], tokens[0..add.index]);
    revised[add.index] = add.span;
    @memcpy(revised[add.index + 1 .. tokens.len + 1], tokens[add.index..]);
    return try Field.assemble(a, codec, revised[0 .. tokens.len + 1], line.entropy);
}

test "an upper stroke needs a vacant aligned frame and an encodable apostrophe" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "0", .ids = &.{ 1, 2 } },
        .{ .text = "s", .ids = &.{3} },
        .{ .text = "'", .ids = &.{ 1, 4 } },
    }, 5, .nfc, .kraken);
    defer codec.deinit(a);
    var src = try GrayImage.initFill(a, 25, 16, 240);
    defer src.deinit(a);
    for (2..14) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[2..8], 10);
        if (y >= 4) @memset(row[15..22], 10);
        if (y < 5) @memset(row[10..12], 10);
    }
    var tokens = [_]ctc.CharSpan{
        .{ .label = 1, .mapping = 0, .start_t = 4, .end_t = 6, .prob = 1 },
        .{ .label = 3, .mapping = 1, .start_t = 17, .end_t = 19, .prob = 1 },
    };
    var bytes = "0s".*;
    const line = ctc.DecodedSequence{ .text = &bytes, .spans = &tokens, .confidence = 100, .entropy = 0.02 };
    const grid = Field.Grid{ .steps = src.width, .scaled = src.width, .pad = 0 };
    for (0..2) |_| {
        const result = (try recognize(a, a, src, codec, line, grid)).?;
        defer result.deinit(a);
        try std.testing.expectEqualStrings("0's", result.text);
        try std.testing.expectEqualDeep(tokens[0], result.spans[0]);
        try std.testing.expectEqualDeep(tokens[1], result.spans[2]);
        try std.testing.expectEqualSlices(u32, &.{ 1, 4 }, result.spans[1].ids(codec));
        try std.testing.expectEqual(@as(u32, 10), result.spans[1].start_t);
        try std.testing.expectEqual(result.spans[1].start_t, result.spans[1].end_t);
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    const plain = try Codec.initFromMappings(a, &.{
        .{ .text = "0", .ids = &.{ 1, 2 } },
        .{ .text = "s", .ids = &.{3} },
    }, 4, .nfc, .kraken);
    defer plain.deinit(a);
    try std.testing.expect(try recognize(a, a, src, plain, line, grid) == null);
    tokens[0].end_t = 11;
    try std.testing.expect(try recognize(a, a, src, codec, line, grid) == null);
    tokens[0].end_t = 6;
    @memset(src.rowMut(11)[10..12], 10);
    try std.testing.expect(try recognize(a, a, src, codec, line, grid) == null);
}

test "a faint arm of a capital is not a separate raised stroke" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 23, 16, 240);
    defer src.deinit(a);
    for (2..14) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[2..7], 10);
        if (y < 6) @memset(row[10..12], 10);
        @memset(row[14..19], 10);
    }
    for (0..2) |_| {
        var runs = projection.Runs.init(src).?;
        const left = runs.next().?;
        const mark = runs.next().?;
        const right = runs.next().?;
        try std.testing.expect(separateOutline(runs, left, mark, right, 12, 2));
        src.rowMut(2)[13] = projection.shade(runs.paper, runs.dark, 90);
        runs = projection.Runs.init(src).?;
        try std.testing.expectEqual(left, runs.next().?);
        try std.testing.expectEqual(mark, runs.next().?);
        try std.testing.expectEqual(right, runs.next().?);
        try std.testing.expect(!separateOutline(runs, left, mark, right, 12, 2));
        src.rowMut(2)[13] = runs.paper;
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
}

test "a capital arm still joins the stem beside a shorter letter" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 20, 10, 240);
    defer src.deinit(a);
    for (1..9) |y| {
        const row = src.rowMut(@intCast(y));
        row[5] = 10;
        if (y == 1) @memset(row[2..7], 10);
        if (y < 5) row[9] = 10;
        if (y >= 3) @memset(row[12..17], 10);
    }
    var runs = projection.Runs.init(src).?;
    const left = runs.next().?;
    const mark = runs.next().?;
    const right = runs.next().?;
    const body = bodyFor(left, mark, right).?;
    try std.testing.expect(separateOutline(runs, left, mark, right, body.height(), 1));
    @memset(src.rowMut(1)[7..9], 140);
    runs = projection.Runs.init(src).?;
    try std.testing.expectEqual(left, runs.next().?);
    try std.testing.expectEqual(mark, runs.next().?);
    try std.testing.expectEqual(right, runs.next().?);
    try std.testing.expect(!separateOutline(runs, left, mark, right, body.height(), 1));
}
