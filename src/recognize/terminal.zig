//! A short abbreviation can fit between two form rules. Sample the
//! body and its detached stop together, preserving their separation.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const projection = @import("projection.zig");
const ctc = @import("ctc.zig");
const Codec = @import("../model/codec.zig").Codec;

pub const Mark = struct {
    left: u32,
    right: u32,
    top: u32,
    bottom: u32,
    paper: u8,
};

fn bodyLength(text: []const u8) ?usize {
    if (text.len == 0 or !std.ascii.isUpper(text[0])) return null;
    const n = text.len - @as(usize, @intFromBool(text[text.len - 1] == ','));
    if (n == 1 or (n == 2 and std.ascii.isLower(text[1]))) return n;
    return null;
}

// A narrow crop can include the rule directly beneath a period. A
// horizontal projection at partial coverage separates the two before
// computing the vertical runs. Preserve the original contrast threshold.
fn trim(runs: projection.Runs, bottom: bool) u32 {
    const src = runs.src;
    const range = runs.contrast();
    var depth: u32 = 0;
    for (0..(src.height + 4) / 5) |i| {
        const offset: u32 = @intCast(i);
        const row = src.row(if (bottom) src.height - 1 - offset else offset);
        var covered: u32 = 0;
        for (row) |px| covered += @intFromBool(3 * @abs(@as(i16, runs.paper) - px) >= range);
        if (4 * covered >= 3 * src.width) depth = offset + 1;
    }
    return depth;
}

pub fn measure(src: GrayImage, text: []const u8) ?Mark {
    const n = bodyLength(text) orelse return null;
    if (src.height < 6 or src.height > 36 or src.width < 4 or src.width > 4 * src.height) return null;
    var runs = projection.Runs.init(src) orelse return null;
    const top = trim(runs, false);
    const bottom = src.height - trim(runs, true);
    runs.src.pixels = src.pixels[top * src.width .. bottom * src.width];
    runs.src.height = bottom - top;
    var body = runs.next() orelse return null;
    var dot = runs.next() orelse return null;
    while (runs.next()) |run| {
        body.add(dot);
        dot = run;
    }
    const h = body.height();
    const w = dot.end - dot.start;
    if (h < 6 or h > 24 or dot.start - body.end > h or 2 * @max(w, dot.height()) > h + 1 or
        dot.top < body.top + h / 2 or @abs(@as(i64, dot.bottom) - body.bottom) > 1) return null;
    if (dot.bottom > body.bottom and dot.height() > w + 1) return null;
    if (n == 1 and 4 * (body.end - body.start) > 5 * h) return null;
    // A clipped tail is ambiguous. A fragment at the intersection
    // of the crop edge and a rule cannot establish a missing stop.
    if (n < text.len) {
        if (top + dot.bottom == src.height and dot.height() > w) return null;
    } else if (dot.end == src.width and (n > 1 or top != 0 or bottom != src.height)) return null;
    return .{
        .left = body.start,
        .right = dot.end,
        .top = top + body.top,
        .bottom = top + @max(body.bottom, dot.bottom),
        .paper = runs.paper,
    };
}

pub fn confirms(codec: Codec, before: ctc.DecodedSequence, after: ctc.DecodedSequence) bool {
    const n = bodyLength(before.text) orelse return false;
    if (before.spans.len != before.text.len or after.spans.len != n + 1 or after.confidence < 70 or
        !std.mem.eql(u8, after.spans[n].text(codec), ".")) return false;
    if (n < before.spans.len and !std.mem.eql(u8, before.spans[n].text(codec), ",")) return false;
    for (before.spans[0..n], after.spans[0..n], 0..) |old, new, i| {
        if (old.label != new.label or old.mapping != new.mapping or
            !std.mem.eql(u8, old.text(codec), before.text[i..][0..1])) return false;
    }
    return true;
}

test "measure a terminal dot above a rule in both polarities" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 16, 14, 240);
    defer src.deinit(a);
    for (2..11) |i| @memset(src.rowMut(@intCast(i))[3..5], 20);
    @memset(src.rowMut(2)[3..9], 20);
    @memset(src.rowMut(6)[3..9], 20);
    for (9..11) |i| @memset(src.rowMut(@intCast(i))[12..14], 20);
    @memset(src.rowMut(11), 30);
    for (0..2) |_| {
        const mark = measure(src, "F").?;
        try std.testing.expectEqual(@as(u32, 3), mark.left);
        try std.testing.expectEqual(@as(u32, 14), mark.right);
        try std.testing.expectEqual(@as(u32, 11), mark.bottom);
        try std.testing.expect(measure(src, "F.") == null);
        try std.testing.expect(measure(src, "F,") != null);
        for (src.pixels) |*px| px.* = 255 - px.*;
    }
    @memset(src.rowMut(11), 240);
    for (11..14) |i| src.set(12, @intCast(i), 20);
    try std.testing.expect(measure(src, "F,") == null);
    try std.testing.expect(measure(src, "F") == null);
}

test "a stop may change only after an identical full codec prefix" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "E", .ids = &.{ 1, 2 } }, .{ .text = "F", .ids = &.{ 1, 3 } },
        .{ .text = ".", .ids = &.{4} },      .{ .text = ",", .ids = &.{5} },
    }, 6, .nfc, .kraken);
    defer codec.deinit(a);
    const letter = ctc.CharSpan{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 1, .prob = 1 };
    var old: [2]ctc.CharSpan = @splat(letter);
    old[1].label = 5;
    old[1].mapping = 3;
    var new = old;
    new[1].label = 4;
    new[1].mapping = 2;
    var x = "E,".*;
    var y = "E.".*;
    var before = ctc.DecodedSequence{ .text = &x, .spans = &old, .confidence = 90, .entropy = 0.05 };
    const after = ctc.DecodedSequence{ .text = &y, .spans = &new, .confidence = 95, .entropy = 0.04 };
    try std.testing.expect(confirms(codec, before, after));
    before.spans = old[0..1];
    before.text = x[0..1];
    try std.testing.expect(confirms(codec, before, after));
    new[0].mapping = 1;
    try std.testing.expect(!confirms(codec, before, after));
}
