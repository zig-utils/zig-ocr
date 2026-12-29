//! Recover the outline of a slashed figure in place. Only the measured
//! component changes, preserving digit pitch and punctuation throughout.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const projection = @import("projection.zig");
const InkBox = @import("InkBox.zig");
const ctc = @import("ctc.zig");
const Codec = @import("../model/codec.zig").Codec;
const SlashedFigure = @This();

index: usize,
box: InkBox,

fn ambiguous(c: u8) bool {
    return switch (c) {
        '6', '8', '9', '@', 'Q', 'o', 'O' => true,
        else => false,
    };
}

pub fn measure(src: GrayImage, text: []const u8) ?SlashedFigure {
    if (src.height < 8 or src.height > InkBox.max_height or text.len < 2 or text.len > src.width) return null;
    var count: usize = 0;
    var possible = false;
    for (text, 0..) |c, i| {
        if (std.ascii.isDigit(c)) count += 1;
        if (ambiguous(c)) possible = true else if (!std.ascii.isDigit(c) and c != '.' and c != ',' and
            !(i == 0 and (c == '-' or c == '+'))) return null;
    }
    if (!possible or count == 0) return null;

    var runs = projection.Runs.init(src) orelse return null;
    var n: usize = 0;
    var height: u32 = 0;
    while (runs.nextOutline()) |run| {
        height = @max(height, run.height());
        n += 1;
    }
    if (n < 2) return null;
    runs.x = 0;
    var pos: usize = 0;
    while (runs.nextOutline()) |run| : (pos += 1) {
        // If other digits touch or fragment, only the two ends can
        // still be assigned to a peak without relying on run count.
        const index = if (n == text.len or pos == 0) pos else if (pos + 1 == n) text.len - 1 else continue;
        if (!ambiguous(text[index]) or 4 * run.height() < 3 * height) continue;
        const box = InkBox.fromRun(runs, run);
        if (box.closedSlash()) return .{ .box = box, .index = index };
    }
    return null;
}

pub fn sample(self: SlashedFigure, a: std.mem.Allocator, src: GrayImage, strong: bool) !GrayImage {
    var out = try src.clone(a);
    const b = self.box;
    for (0..b.h) |y| {
        const row = out.rowMut(b.y + @as(u32, @intCast(y)))[b.x..][0..b.w];
        for (row, 0..) |*v, x| {
            const coverage = b.axial(@intCast(x), @intCast(y), strong);
            v.* = @intCast(@abs(@as(i32, b.paper) - @as(i32, @intCast(coverage))));
        }
    }
    return out;
}

pub fn confirms(self: SlashedFigure, codec: Codec, before: ctc.DecodedSequence, after: ctc.DecodedSequence) bool {
    if (before.spans.len != before.text.len or after.spans.len != before.spans.len or
        after.text.len != before.text.len or after.confidence < 75) return false;
    for (before.spans, after.spans, 0..) |old, new, i| {
        if (!std.mem.eql(u8, old.text(codec), before.text[i..][0..1])) return false;
        if (i == self.index) {
            if (new.prob < 0.85 or !std.mem.eql(u8, new.text(codec), "0")) return false;
        } else if (old.label != new.label or old.mapping != new.mapping) return false;
    }
    return true;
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
    for (0..2) |_| {
        const field = measure(src, "@.1").?;
        try std.testing.expectEqual(@as(usize, 0), field.index);
        try std.testing.expect(measure(src, "0.8") == null);
        try std.testing.expect(measure(src, "@.x") == null);
        const light = try field.sample(a, src, false);
        defer light.deinit(a);
        const strong = try field.sample(a, src, true);
        defer strong.deinit(a);
        try std.testing.expect(!std.mem.eql(u8, light.pixels, strong.pixels));
        for (0..src.height) |y| {
            const k: u32 = @intCast(y);
            try std.testing.expectEqualSlices(u8, src.row(k)[15..], strong.row(k)[15..]);
        }
        for (src.pixels) |*px| px.* = 255 - px.*;
    }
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
    const field = SlashedFigure{ .index = 0, .box = undefined };
    try std.testing.expect(field.confirms(codec, before, after));
    right[1].mapping = 2;
    try std.testing.expect(!field.confirms(codec, before, after));
}
