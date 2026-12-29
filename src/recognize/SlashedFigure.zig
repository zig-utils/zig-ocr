//! Recover the outline of a slashed figure in place. Only measured
//! components change, preserving digit pitch and punctuation throughout.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const projection = @import("projection.zig");
const InkBox = @import("InkBox.zig");
const ctc = @import("ctc.zig");
const Codec = @import("../model/codec.zig").Codec;
const SlashedFigure = @This();

const Target = struct { index: usize, box: InkBox };
targets: []const Target,

fn ambiguous(c: u8) bool {
    return switch (c) {
        '6', '8', '9', '@', 'Q', 'o', 'O', 'a' => true,
        else => false,
    };
}

pub fn measure(a: std.mem.Allocator, src: GrayImage, text: []const u8) !?SlashedFigure {
    if (src.height < 8 or src.height > InkBox.max_height or text.len < 2 or text.len > src.width) return null;
    var count: usize = 0;
    var possible = false;
    for (text, 0..) |c, i| {
        if (std.ascii.isDigit(c)) count += 1;
        if (ambiguous(c)) possible = true else if (!std.ascii.isDigit(c) and c != '.' and c != ',' and
            !(i == 0 and (c == '-' or c == '+'))) return null;
    }
    if (!possible or count == 0) return null;

    const grid = projection.Runs.init(src) orelse return null;
    return try locate(a, grid, text, projection.Runs.nextOutline) orelse
        try locate(a, grid, text, projection.Runs.nextFringe);
}

// Keep the run count and peak alignment on a single coverage grid.
// Mixing contours could assign a faint split rim to a neighboring digit.
fn locate(a: std.mem.Allocator, grid: projection.Runs, text: []const u8, comptime next: anytype) !?SlashedFigure {
    var runs = grid;
    var n: usize = 0;
    var height: u32 = 0;
    while (next(&runs)) |run| {
        height = @max(height, run.height());
        n += 1;
    }
    if (n < 2) return null;
    runs.x = 0;
    var targets: std.ArrayList(Target) = .empty;
    errdefer targets.deinit(a);
    var pos: usize = 0;
    while (next(&runs)) |run| : (pos += 1) {
        // If other digits touch or fragment, only the two ends can
        // still be assigned to a peak without relying on run count.
        const index = if (n == text.len or pos == 0) pos else if (pos + 1 == n) text.len - 1 else continue;
        if (!ambiguous(text[index]) or 4 * run.height() < 3 * height) continue;
        const box = InkBox.fromRun(runs, run);
        if (box.closedSlash()) try targets.append(a, .{ .box = box, .index = index });
    }
    if (targets.items.len == 0) return null;
    return .{ .targets = try targets.toOwnedSlice(a) };
}

pub fn sample(self: SlashedFigure, a: std.mem.Allocator, src: GrayImage, strong: bool) !GrayImage {
    var out = try src.clone(a);
    for (self.targets) |target| {
        const b = target.box;
        for (0..b.h) |y| {
            const row = out.rowMut(b.y + @as(u32, @intCast(y)))[b.x..][0..b.w];
            for (row, 0..) |*v, x| {
                const coverage = b.axial(@intCast(x), @intCast(y), strong);
                v.* = projection.shade(b.paper, b.dark, coverage);
            }
        }
    }
    return out;
}

pub fn confirms(self: SlashedFigure, codec: Codec, before: ctc.DecodedSequence, after: ctc.DecodedSequence) bool {
    if (before.spans.len != before.text.len or after.spans.len != before.spans.len or
        after.text.len != before.text.len or after.confidence < 75) return false;
    var remaining = self.targets;
    var changed = false;
    for (before.spans, after.spans, 0..) |old, new, i| {
        if (!std.mem.eql(u8, old.text(codec), before.text[i..][0..1])) return false;
        const supported = remaining.len > 0 and remaining[0].index == i;
        if (supported) remaining = remaining[1..];
        if (old.label == new.label and old.mapping == new.mapping) continue;
        if (!supported or new.prob < 0.85 or !std.mem.eql(u8, new.text(codec), "0")) return false;
        changed = true;
    }
    return changed;
}

test "a slashed digit keeps its field width, point and adjacent ink" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 36, 20, 245);
    defer src.deinit(a);
    for (0..16) |y| {
        const row = src.rowMut(@intCast(y + 2));
        if (y == 0 or y == 15) @memset(row[3..15], 5);
        row[3] = 5;
        row[14] = 5;
        row[14 - y * 12 / 16] = 5;
        @memset(row[25..28], 5);
    }
    src.set(20, 17, 5);
    const expected = try a.alloc(u8, src.pixels.len);
    defer a.free(expected);
    for (0..2) |pass| {
        const field = (try measure(a, src, "@.1")).?;
        defer a.free(field.targets);
        try std.testing.expectEqual(@as(usize, 0), field.targets[0].index);
        try std.testing.expect(try measure(a, src, "0.8") == null);
        try std.testing.expect(try measure(a, src, "@.x") == null);
        const light = try field.sample(a, src, false);
        defer light.deinit(a);
        const strong = try field.sample(a, src, true);
        defer strong.deinit(a);
        try std.testing.expect(!std.mem.eql(u8, light.pixels, strong.pixels));
        for (0..src.height) |y| {
            const k: u32 = @intCast(y);
            try std.testing.expectEqualSlices(u8, src.row(k)[15..], strong.row(k)[15..]);
        }
        if (pass == 0) {
            for (expected, strong.pixels) |*out, v| out.* = 255 - v;
        } else try std.testing.expectEqualSlices(u8, expected, strong.pixels);
        for (src.pixels) |*px| px.* = 255 - px.*;
    }
}

test "a blurred column splits the outline without breaking the rim" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 32, 20, 245);
    defer img.deinit(a);
    for (0..16) |y| {
        const row = img.rowMut(@intCast(y + 2));
        if (y == 0 or y == 15) @memset(row[3..15], 5);
        row[3] = 5;
        row[14] = 5;
        row[14 - y * 12 / 16] = 5;
        if (row[5] == 5) row[5] = 175;
        @memset(row[24..27], 5);
    }
    for (0..2) |_| {
        const grid = projection.Runs.init(img).?;
        try std.testing.expect(try locate(a, grid, "@1", projection.Runs.nextOutline) == null);
        const field = (try measure(a, img, "@1")).?;
        defer a.free(field.targets);
        try std.testing.expectEqual(@as(usize, 1), field.targets.len);
        try std.testing.expectEqual(@as(u32, 12), field.targets[0].box.w);
        for (img.pixels) |*px| px.* = 255 - px.*;
    }
    img.set(14, 9, 245);
    try std.testing.expect(try measure(a, img, "@1") == null);
}

test "slashed figures protect neighbors that share a codec prefix" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "6", .ids = &.{ 1, 2 } },
        .{ .text = "0", .ids = &.{ 1, 3 } },
        .{ .text = "8", .ids = &.{ 1, 4 } },
    }, 5, .nfc, .kraken);
    defer codec.deinit(a);
    const digit = ctc.CharSpan{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 1, .prob = 1 };
    var left: [2]ctc.CharSpan = @splat(digit);
    var right = left;
    right[0].mapping = 1;
    var original = "66".*;
    var recovered = "06".*;
    const before = ctc.DecodedSequence{ .text = &original, .spans = &left, .confidence = 92, .entropy = 0.01 };
    const after = ctc.DecodedSequence{ .text = &recovered, .spans = &right, .confidence = 96, .entropy = 0.02 };
    const targets = [_]Target{ .{ .index = 0, .box = undefined }, .{ .index = 1, .box = undefined } };
    const field = SlashedFigure{ .targets = targets[0..1] };
    try std.testing.expect(field.confirms(codec, before, after));
    right[1].mapping = 2;
    try std.testing.expect(!field.confirms(codec, before, after));
    right[1].mapping = 1;
    recovered[1] = '0';
    try std.testing.expect(!field.confirms(codec, before, after));
    const pair = SlashedFigure{ .targets = &targets };
    try std.testing.expect(pair.confirms(codec, before, after));
    try std.testing.expect(!pair.confirms(codec, before, before));
}
