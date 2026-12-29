//! At small type sizes the dot of an i can overlap its stem. Measure
//! the full stroke width on the source grid when the horizontal runs
//! give an unambiguous correspondence to decoded letters.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const Core = @import("InkBox.zig");
const Runs = @import("projection.zig").Runs;
const ctc = @import("ctc.zig");
const Codec = @import("../model/codec.zig").Codec;
const Stem = @This();

index: usize,
body: Core,
valley: ?u32,
flared: bool = false,

const Row = struct {
    mass: u32 = 0,
    peak: u32 = 0,
    axis: u32 = 0,
    left: u32 = 0,

    fn read(b: Core, y: u32, axis: u32) Row {
        var row: Row = .{};
        for (0..b.w) |col| {
            const x: u32 = @intCast(col);
            const depth = b.ink(x, y);
            row.mass += depth;
            if (depth > row.peak) {
                row.peak = depth;
                row.axis = x;
            }
            if (x < axis) row.left += depth;
        }
        return row;
    }
};

const Dip = struct { depth: u32 = 0, y: u32 = 0, flared: bool = false };

// Some fonts put a left serif just below the dot. Even when the ink
// at the central column is solid, that shoulder can be distinguished
// from a top serif on an undotted ascender by looking below it.
fn dip(b: Core) ?Dip {
    if (b.h < 6 or b.h > 18 or 5 * b.w > 4 * b.h or 5 * b.h < 2 * b.src.height) return null;
    const bottom = b.h - b.h / 6;
    var best: Dip = .{};
    for (@max(1, b.h / 6)..(2 * b.h + 4) / 5) |row| {
        const y: u32 = @intCast(row);
        const count = bottom - y - 2;
        var axis: u32 = 0;
        var peak: u32 = 0;
        var total: u32 = 0;
        var left: u32 = 0;
        for (0..b.w) |col| {
            const x: u32 = @intCast(col);
            var sum: u32 = 0;
            for (y + 2..bottom) |i| sum += b.ink(x, @intCast(i));
            if (sum > peak) {
                peak = sum;
                axis = x;
                left = total;
            }
            total += sum;
        }
        if (3 * peak < count * b.range) continue;
        const head = Row.read(b, y - 1, axis);
        const gap = Row.read(b, y, axis);
        const shoulder = Row.read(b, y + 1, axis);
        if (5 * @min(head.peak, shoulder.peak) < 2 * b.range or @abs(@as(i32, @intCast(head.axis)) - @as(i32, @intCast(axis))) > 1) continue;
        const mass = @min(head.mass, shoulder.mass) -| gap.mass;
        const central = @min(head.peak, b.ink(head.axis, y + 1)) -| b.ink(head.axis, y);
        const flare = shoulder.left -| @max(head.left, gap.left, (left + count / 2) / count);
        const strength = @max(mass, central, flare);
        // A clipped crossbar can project just like a left serif.
        // Require space for the shoulder beside the stem before
        // using the stronger separation on this evidence alone.
        if (best.y == 0 or strength > best.depth) best = .{
            .y = y,
            .depth = strength,
            .flared = b.w >= 4 and 3 * flare >= b.range,
        };
    }
    return if (best.y != 0) best else null;
}

// A continuous upright can lose contrast as the signed input is
// scaled. Its top serif may be wider than its shaft. Require ink
// through every row and reject a flare below the very top.
fn continuous(b: Core, depth: u32) bool {
    if (b.w < 2 or 4 * depth >= b.range) return false;
    var axis: u32 = 0;
    var best: u32 = 0;
    for (0..b.w) |col| {
        const x: u32 = @intCast(col);
        var sum: u32 = 0;
        for (1..b.h - 1) |y| sum += b.ink(x, @intCast(y));
        if (sum > best) {
            best = sum;
            axis = x;
        }
    }
    if (2 * best < b.range * (b.h - 2)) return false;
    for (0..b.h) |y| {
        const r = Row.read(b, @intCast(y), axis);
        if (5 * r.peak < 2 * b.range or 3 * b.ink(axis, @intCast(y)) < b.range) return false;
    }
    if (12 * depth < b.range) return true;
    const serif = Row.read(b, 0, axis).left;
    return 3 * serif >= 3 * Row.read(b, b.h / 2, axis).left + b.range;
}

pub fn measure(src: GrayImage, text: []const u8, signed: bool) ?Stem {
    if (src.height < 6 or src.height > 24 or text.len < 2 or text.len > src.width) return null;
    const expected: u8 = if (signed) 'i' else 'l';
    if (std.mem.indexOfScalar(u8, text, expected) == null) return null;
    for (text) |c| if (!std.ascii.isPrint(c) or c == ' ') return null;
    var runs = Runs.init(src) orelse return null;
    var selected: ?Stem = null;
    var strength: u32 = 0;
    for (text, 0..) |c, i| {
        const run = runs.next() orelse return null;
        if (c != expected) continue;
        const body = Core.fromRun(runs, run);
        const cue = dip(body) orelse continue;
        if (signed) {
            if (selected == null and continuous(body, cue.depth)) selected = .{ .body = body, .index = i, .valley = null };
            continue;
        }
        if (8 * cue.depth < body.range or cue.depth <= strength) continue;
        strength = cue.depth;
        selected = .{ .body = body, .index = i, .valley = cue.y, .flared = cue.flared };
    }
    if (runs.next() != null) return null;
    return selected;
}

pub fn sample(self: Stem, a: std.mem.Allocator, src: GrayImage, second: bool) !GrayImage {
    const b = self.body;
    const y = self.valley orelse {
        // Keep the baseline fixed. The signed input derives contrast
        // from the middle row, so symmetric paper can hide a change
        // of scale when line preparation trims both margins.
        const pad = if (second) (b.h + 1) / 3 else (b.h + 4) / 8;
        return src.pad(a, 0, pad, 0, 0, b.paper);
    };
    // The shoulder of a wide serif can spill into the entire gap.
    // Use a stronger separation only with this independent cue.
    // Retain part of the measured coverage in both samples.
    var out = try src.clone(a);
    const row = out.rowMut(b.y + y);
    for (0..b.w) |col| {
        const depth = b.ink(@intCast(col), y);
        const weight: u32 = if (self.flared) 1 else 3;
        const v = if (second) (weight * depth + 2) / 4 else (depth + 1) / 2;
        const lighter: u8 = @intCast(v);
        row[b.x + col] = if (row[b.x + col] > b.paper) b.paper + lighter else b.paper - lighter;
    }
    return out;
}

pub fn confirms(self: Stem, codec: Codec, before: ctc.DecodedSequence, after: ctc.DecodedSequence) bool {
    if (before.spans.len != before.text.len or after.spans.len != before.spans.len or after.text.len != before.text.len or
        self.index >= before.spans.len or after.confidence < 75) return false;
    for (before.spans, after.spans, 0..) |old, new, i| {
        if (!std.mem.eql(u8, old.text(codec), before.text[i..][0..1])) return false;
        if (i == self.index) {
            if (new.prob < 0.85 or !std.mem.eql(u8, new.text(codec), if (self.valley == null) "l" else "i")) return false;
        } else if (old.label != new.label or old.mapping != new.mapping) return false;
    }
    return true;
}

test "a measured valley stays inside the aligned stroke in either polarity" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 18, 14, 230);
    defer src.deinit(a);
    for (2..12) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[3..5], if (y == 4) @as(u8, 130) else 30);
        if (y >= 5) @memset(row[10..16], 30);
    }
    for (0..2) |flip| {
        const stem = measure(src, "ln", false).?;
        try std.testing.expectEqual(@as(?u32, 2), stem.valley);
        try std.testing.expect(measure(src, "in", true) == null);
        try std.testing.expect(measure(src, "lln", false) == null);
        const v = try stem.sample(a, src, false);
        defer v.deinit(a);
        const second = try stem.sample(a, src, true);
        defer second.deinit(a);
        for (src.pixels, v.pixels, second.pixels, 0..) |old, first, next, i| {
            if (i == 4 * 18 + 3 or i == 4 * 18 + 4) {
                try std.testing.expectEqual(@as(u8, if (flip == 0) 180 else 75), first);
                try std.testing.expectEqual(@as(u8, if (flip == 0) 155 else 100), next);
            } else {
                try std.testing.expectEqual(old, first);
                try std.testing.expectEqual(old, next);
            }
        }
        for (src.pixels) |*px| px.* = 255 - px.*;
    }
    @memset(src.rowMut(4)[3..5], 30);
    try std.testing.expect(measure(src, "ln", false) == null);
    const plain = measure(src, "in", true).?;
    try std.testing.expect(plain.valley == null);
    const paper = try plain.sample(a, src, true);
    defer paper.deinit(a);
    try std.testing.expectEqual(src.width, paper.width);
    try std.testing.expectEqual(src.height + 3, paper.height);
    try std.testing.expectEqualSlices(u8, src.pixels, paper.pixels[3 * 18 ..][0..src.pixels.len]);
}

test "a stem change is bound to the measured index and every neighboring codec mapping" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "l", .ids = &.{ 1, 2 } }, .{ .text = "i", .ids = &.{ 1, 3 } },
    }, 4, .nfc, .kraken);
    defer codec.deinit(a);
    const l = ctc.CharSpan{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 1, .prob = 1 };
    var old: [2]ctc.CharSpan = @splat(l);
    var new = old;
    new[0].mapping = 1;
    var x = "ll".*;
    var y = "il".*;
    const before = ctc.DecodedSequence{ .text = &x, .spans = &old, .confidence = 92, .entropy = 0.02 };
    const after = ctc.DecodedSequence{ .text = &y, .spans = &new, .confidence = 95, .entropy = 0.02 };
    var stem = Stem{ .index = 0, .body = undefined, .valley = 2 };
    try std.testing.expect(stem.confirms(codec, before, after));
    stem.index = 1;
    try std.testing.expect(!stem.confirms(codec, before, after));
    stem.index = 0;
    new[1].mapping = 1;
    try std.testing.expect(!stem.confirms(codec, before, after));
}

// A narrow stem at the edge can be pooled with the first full letter.
// Require a surplus run and a shorter neighbor sharing the baseline.
// Changing pitch must leave the remainder of the reading intact.
pub fn leading(src: GrayImage, text: []const u8) bool {
    if (src.height < 7 or src.height > 24 or text.len == 0 or text.len >= src.width or
        !std.ascii.isLower(text[0]) or text[0] == 'i') return false;
    for (text) |c| if (!std.ascii.isPrint(c) or c == ' ') return false;
    var runs = Runs.init(src) orelse return false;
    const head = runs.next() orelse return false;
    const next = runs.next() orelse return false;
    const b = Core.fromRun(runs, head);
    if (b.h < 6 or b.h > 18 or 2 * b.h < src.height or 3 * b.w > 2 * b.h or head.start >= b.h or
        2 * (next.start - head.end) > b.h or next.end - next.start < 2 or
        next.top <= head.top or 2 * (next.top - head.top) > b.h or
        4 * @abs(@as(i64, head.bottom) - next.bottom) > b.h) return false;
    var count: usize = 2;
    while (count <= text.len) : (count += 1) _ = runs.next() orelse return false;

    const top = @max(2, b.h / 4);
    const middle = 2 * b.h / 5;
    const foot = b.h - b.h / 6;
    var stem: u32 = 0;
    var axis: u32 = 0;
    var dot: u32 = 0;
    var center: u32 = 0;
    for (0..b.w) |col| {
        const x: u32 = @intCast(col);
        var upper: u32 = 0;
        var lower: u32 = 0;
        for (0..top) |y| upper += b.ink(x, @intCast(y));
        for (middle..foot) |y| lower += b.ink(x, @intCast(y));
        if (upper > dot) {
            dot = upper;
            center = x;
        }
        if (lower > stem) {
            stem = lower;
            axis = x;
        }
    }
    return 2 * stem >= b.range * (foot - middle) and 3 * dot >= b.range * top and
        @abs(@as(i64, axis) - center) <= 1;
}

pub fn confirmsLeading(codec: Codec, before: ctc.DecodedSequence, after: ctc.DecodedSequence) bool {
    if (after.confidence < 80 or before.spans.len != before.text.len or after.spans.len != before.spans.len + 1 or
        after.spans[0].prob < 0.85 or !std.mem.eql(u8, after.spans[0].text(codec), "i")) return false;
    for (before.spans, after.spans[1..], 0..) |old, new, i| {
        if (old.label != new.label or old.mapping != new.mapping or
            !std.mem.eql(u8, old.text(codec), before.text[i..][0..1])) return false;
    }
    return true;
}

test "a dropped initial needs surplus ink on a common baseline" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 16, 13, 245);
    defer src.deinit(a);
    for (2..11) |y| {
        const row = src.rowMut(@intCast(y));
        if (y != 4) @memset(row[1..3], 20);
        if (y >= 5) @memset(row[6..13], 20);
    }
    try std.testing.expect(leading(src, "n"));
    try std.testing.expect(!leading(src, "in"));
    try std.testing.expect(!leading(src, "ln"));
    @memset(src.rowMut(2)[6..13], 20);
    try std.testing.expect(!leading(src, "n"));
}

test "a narrow clipped crossbar cannot justify stronger separation" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 18, 12, 230);
    defer src.deinit(a);
    for (1..11) |y| {
        const row = src.rowMut(@intCast(y));
        if (y >= 4) @memset(row[2..7], 30);
        row[14] = 30;
    }
    src.set(13, 4, 30);
    const stem = measure(src, "ol", false).?;
    try std.testing.expect(!stem.flared);
    @memset(src.rowMut(4)[11..14], 30);
    try std.testing.expect(measure(src, "ol", false).?.flared);
}
