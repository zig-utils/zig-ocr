//! A row of figures and a low, detached mark provide two measurements
//! independent of CTC confidence: the figure pitch and the baseline.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const ctc = @import("ctc.zig");
const Codec = @import("../model/codec.zig").Codec;

const Bounds = struct {
    start: u32 = std.math.maxInt(u32),
    end: u32 = 0,
    top: u32 = std.math.maxInt(u32),
    bottom: u32 = 0,

    fn add(self: *Bounds, other: Bounds) void {
        self.start = @min(self.start, other.start);
        self.end = @max(self.end, other.end);
        self.top = @min(self.top, other.top);
        self.bottom = @max(self.bottom, other.bottom);
    }

    fn height(self: Bounds) u32 {
        return self.bottom -| self.top;
    }
};

// Require one detached dot between two similarly tall groups. The
// groups can have touching digits, so measure their collective extents
// rather than assuming a blank column between each pair of digits.
fn aligned(src: GrayImage, nleft: u32, nright: u32) bool {
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    if (hi - lo < 48) return false;
    var sum: u64 = 0;
    for (src.pixels) |v| sum += v;
    const mid = @as(u16, hi) + lo;
    const dark = sum * 2 > @as(u64, mid) * src.pixels.len;
    var left: Bounds = .{};
    var dot: Bounds = .{};
    var right: Bounds = .{};
    var run: Bounds = .{};
    for (0..src.width + 1) |i| {
        const x: u32 = @intCast(i);
        var col: Bounds = .{};
        if (x < src.width) {
            for (0..src.height) |y| {
                const v = 2 * @as(u16, src.row(@intCast(y))[x]);
                if (if (dark) v >= mid else v <= mid) continue;
                col.start = x;
                col.end = x + 1;
                col.top = @min(col.top, @as(u32, @intCast(y)));
                col.bottom = @intCast(y + 1);
            }
        }
        if (col.end != 0) {
            run.add(col);
            continue;
        }
        if (run.end == 0) continue;
        if (left.end != 0 and 2 * run.height() <= left.height() and
            2 * run.top >= left.top + left.bottom)
        {
            if (dot.end != 0) return false;
            dot = run;
        } else if (dot.end == 0) {
            left.add(run);
        } else {
            right.add(run);
        }
        run = .{};
    }
    if (dot.end == 0 or right.end == 0) return false;
    const h = @max(left.height(), right.height());
    if (h < 6 or 2 * (dot.end - dot.start) > h) return false;
    if (4 * @abs(@as(i64, left.top) - right.top) > h or
        4 * @abs(@as(i64, left.bottom) - right.bottom) > h) return false;
    // Allow for rounding of the two neighboring baselines. A comma
    // whose tail drops below the baseline is evidence against a dot.
    const baseline = (left.bottom + right.bottom + 1) / 2;
    // When a descending mark runs into the crop edge we cannot see
    // where the tail ends, even if the visible overhang is one pixel.
    if (dot.bottom == src.height and dot.bottom > baseline) return false;
    if (dot.bottom > baseline + h / 16 or dot.bottom + h / 4 < baseline) return false;
    const l = dot.start - left.start;
    const r = right.end - dot.end;
    if (3 * l < h * nleft or 3 * r < h * nright or 2 * l > 3 * h * nleft or 2 * r > 3 * h * nright) return false;
    return @max(l * nright, r * nleft) <= 2 * @min(l * nright, r * nleft);
}

pub fn measure(src: GrayImage, text: []const u8) ?usize {
    if (text.len < 3 or text.len > src.width or src.height < 6) return null;
    var mark: ?usize = null;
    var ambiguous = false;
    for (text, 0..) |c, i| {
        if (c == '.' or c == ',') {
            if (mark != null or i == 0 or i + 1 == text.len) return null;
            mark = i;
        } else if (!std.ascii.isAlphanumeric(c)) return null;
        ambiguous = ambiguous or (c != '.' and !std.ascii.isDigit(c));
    }
    const i = mark orelse return null;
    if (!ambiguous or !aligned(src, @intCast(i), @intCast(text.len - i - 1))) return null;
    return i;
}

// Only accept a complete, independently decoded field. Preserve every
// existing digit and its full codec entry, including multi-ID tokens.
pub fn supports(codec: Codec, original: ctc.DecodedSequence, candidate: ctc.DecodedSequence, mark: usize) bool {
    if (candidate.confidence < 85 or original.spans.len != original.text.len or
        candidate.spans.len != original.spans.len or candidate.text.len != original.text.len) return false;
    for (original.spans, candidate.spans, 0..) |before, after, i| {
        const a = before.text(codec);
        const b = after.text(codec);
        if (a.len != 1 or a[0] != original.text[i] or b.len != 1 or b[0] != candidate.text[i]) return false;
        if (if (i == mark) b[0] != '.' else !std.ascii.isDigit(b[0])) return false;
        if ((std.ascii.isDigit(a[0]) or a[0] == '.') and
            (before.label != after.label or before.mapping != after.mapping)) return false;
    }
    return true;
}

test "figure pitch uses both sides of a low mark and rejects a descending comma" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 27, 16, 240);
    defer img.deinit(a);
    for (2..12) |y| {
        for ([_]usize{ 1, 12, 20 }) |x| @memset(img.rowMut(@intCast(y))[x..][0..5], 12);
    }
    for (10..12) |y| @memset(img.rowMut(@intCast(y))[8..10], 12);
    for (0..2) |_| {
        try std.testing.expectEqual(@as(?usize, 1), measure(img, "O.OO"));
        try std.testing.expectEqual(@as(?usize, 1), measure(img, "0,00"));
        for ([_][]const u8{ "0.00", "0.0.", "0.0", "0,000000", "0. 0", ".000", "000." }) |s|
            try std.testing.expect(measure(img, s) == null);
        const paper = img.pixels[0];
        img.rowMut(12)[8] = img.row(11)[8];
        try std.testing.expect(measure(img, "0,00") == null);
        img.rowMut(12)[8] = paper;
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
}

test "a clipped descender cannot establish a decimal point" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 38, 22, 255);
    defer img.deinit(a);
    for (1..21) |y| {
        @memset(img.rowMut(@intCast(y))[2..9], 0);
        @memset(img.rowMut(@intCast(y))[29..36], 0);
    }
    for (17..21) |y| @memset(img.rowMut(@intCast(y))[18..20], 0);
    try std.testing.expectEqual(@as(?usize, 1), measure(img, "1,2"));
    img.rowMut(21)[18] = 0;
    try std.testing.expect(measure(img, "1,2") == null);
}

test "pitch evidence cannot replace a recognized digit with a different multi-ID entry" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "0", .ids = &.{ 1, 2 } },
        .{ .text = "6", .ids = &.{ 1, 3 } },
        .{ .text = "O", .ids = &.{ 1, 4 } },
        .{ .text = ".", .ids = &.{5} },
    }, 6, .nfc, .kraken);
    defer codec.deinit(a);
    const zero = ctc.CharSpan{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 1, .prob = 1 };
    var dot = zero;
    dot.label = 5;
    dot.mapping = 3;
    var before = [_]ctc.CharSpan{ zero, dot, zero };
    before[0].mapping = 2;
    var after = [_]ctc.CharSpan{ zero, dot, zero };
    var text = "O.0".*;
    var other = "0.0".*;
    const initial = ctc.DecodedSequence{ .text = &text, .spans = &before, .confidence = 93, .entropy = 0.02 };
    const trial = ctc.DecodedSequence{ .text = &other, .spans = &after, .confidence = 99, .entropy = 0.01 };
    try std.testing.expect(supports(codec, initial, trial, 1));
    after[2].mapping = 1;
    other[2] = '6';
    try std.testing.expect(!supports(codec, initial, trial, 1));
}
