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

pub const Mark = struct {
    index: usize,
    faint: ?Bounds = null,
    dark: bool = true,

    // A one- or two-sample point can disappear at a pooling boundary.
    // Compare half and full edge coverage, extending only into the
    // measured blank columns and never below the original baseline.
    pub fn spread(self: Mark, a: std.mem.Allocator, src: GrayImage, full: bool) !GrayImage {
        const dot = self.faint.?;
        var dst = try src.clone(a);
        for (dot.top..dot.bottom) |y| {
            for (dot.start..dot.end) |x| {
                const ink = src.row(@intCast(y))[x];
                for (y - 1..y + 1) |row| {
                    for (x - 1..x + 2) |col| {
                        const old = src.row(@intCast(row))[col];
                        const v: u8 = if (full) ink else @intCast((@as(u16, ink) + old + 1) / 2);
                        const pixel = &dst.rowMut(@intCast(row))[col];
                        pixel.* = if (self.dark) @min(pixel.*, v) else @max(pixel.*, v);
                    }
                }
            }
        }
        return dst;
    }
};

// Require one detached dot between two similarly tall groups. The
// groups can have touching digits, so measure their collective extents
// rather than assuming a blank column between each pair of digits.
fn aligned(src: GrayImage, digits: u32, mark: ?usize, faint: bool) ?Mark {
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    if (hi - lo < 48) return null;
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
            if (dot.end != 0) return null;
            dot = run;
        } else if (dot.end == 0) {
            left.add(run);
        } else {
            right.add(run);
        }
        run = .{};
    }
    if (dot.end == 0 or right.end == 0) return null;
    const h = @max(left.height(), right.height());
    if (h < 6 or 2 * (dot.end - dot.start) > h) return null;
    if (4 * @abs(@as(i64, left.top) - right.top) > h or
        4 * @abs(@as(i64, left.bottom) - right.bottom) > h) return null;
    // Allow for rounding of the two neighboring baselines. A comma
    // whose tail drops below the baseline is evidence against a dot.
    const baseline = (left.bottom + right.bottom + 1) / 2;
    // When a descending mark runs into the crop edge we cannot see
    // where the tail ends, even if the visible overhang is one pixel.
    if (dot.bottom == src.height and dot.bottom > baseline) return null;
    if (dot.bottom > baseline + h / 16 or dot.bottom + h / 4 < baseline) return null;
    const l = dot.start - left.start;
    const r = right.end - dot.end;
    // For a missing peak, predict the division using the measured
    // advance on the two sides. The decoder still has to put a point
    // there, with all surrounding digit mappings intact.
    if (faint and @min(dot.end - dot.start, dot.height()) > 2) return null;
    const estimate = (digits * l + (l + r) / 2) / (l + r);
    const nleft: u32 = if (mark) |i| @intCast(i) else estimate;
    if (nleft == 0 or nleft >= digits or (faint and nleft != estimate)) return null;
    const nright = digits - nleft;
    if (3 * l < h * nleft or 3 * r < h * nright or 2 * l > 3 * h * nleft or 2 * r > 3 * h * nright) return null;
    if (@max(l * nright, r * nleft) > 2 * @min(l * nright, r * nleft)) return null;
    return .{ .index = nleft, .faint = if (faint) dot else null, .dark = dark };
}

pub fn measure(src: GrayImage, text: []const u8) ?Mark {
    if (text.len < 2 or text.len > src.width or src.height < 6) return null;
    var mark: ?usize = null;
    var letters = false;
    for (text, 0..) |c, i| {
        if (c == '.' or c == ',' or c == ' ') {
            if (mark != null or i == 0 or i + 1 == text.len) return null;
            mark = i;
        } else if (std.ascii.isAlphabetic(c)) {
            letters = true;
        } else if (!std.ascii.isDigit(c)) return null;
    }
    const faint = if (mark) |i| text[i] == ' ' else true;
    if (faint and letters) return null;
    if (!faint and !letters and text[mark.?] == '.') return null;
    return aligned(src, @intCast(text.len - @as(usize, @intFromBool(mark != null))), mark, faint);
}

// Only accept a complete, independently decoded field. Preserve every
// existing digit and its full codec entry, including multi-ID tokens.
pub fn supports(codec: Codec, original: ctc.DecodedSequence, candidate: ctc.DecodedSequence, mark: Mark) bool {
    const inserted = mark.faint != null and std.mem.indexOfScalar(u8, original.text, ' ') == null;
    if (candidate.confidence < 85 or original.spans.len != original.text.len or
        candidate.spans.len != candidate.text.len or candidate.text.len != original.text.len + @as(usize, @intFromBool(inserted))) return false;
    for (candidate.spans, 0..) |after, i| {
        const b = after.text(codec);
        if (b.len != 1 or b[0] != candidate.text[i]) return false;
        if (if (i == mark.index) b[0] != '.' else !std.ascii.isDigit(b[0])) return false;
        if (inserted and i == mark.index) continue;
        const j = i - @as(usize, @intFromBool(inserted and i > mark.index));
        const before = original.spans[j];
        const a = before.text(codec);
        if (a.len != 1 or a[0] != original.text[j]) return false;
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
        try std.testing.expectEqual(@as(usize, 1), measure(img, "O.OO").?.index);
        try std.testing.expectEqual(@as(usize, 1), measure(img, "0,00").?.index);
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
    try std.testing.expectEqual(@as(usize, 1), measure(img, "1,2").?.index);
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
    try std.testing.expect(supports(codec, initial, trial, .{ .index = 1 }));
    after[2].mapping = 1;
    other[2] = '6';
    try std.testing.expect(!supports(codec, initial, trial, .{ .index = 1 }));
}

test "a missed point needs ink near the baseline at a plausible digit boundary" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 28, 16, 230);
    defer src.deinit(a);
    for (2..12) |y| {
        for ([_]usize{ 1, 12, 20 }) |x| @memset(src.rowMut(@intCast(y))[x..][0..4], 30);
    }
    try std.testing.expect(measure(src, "123") == null);
    src.rowMut(11)[8] = 30;
    for (0..2) |_| {
        const mark = measure(src, "123").?;
        try std.testing.expectEqual(@as(usize, 1), mark.index);
        try std.testing.expectEqual(@as(usize, 1), measure(src, "1 23").?.index);
        try std.testing.expect(measure(src, "12 3") == null);
        try std.testing.expect(measure(src, "I23") == null);
        const spread = try mark.spread(a, src, false);
        defer spread.deinit(a);
        for (0..src.height) |y| {
            for (0..src.width) |x| {
                const expected = if (x >= 7 and x <= 9 and y >= 10 and y <= 11 and !(x == 8 and y == 11))
                    @as(u8, if (src.pixels[0] == 230) 130 else 125)
                else
                    src.row(@intCast(y))[x];
                try std.testing.expectEqual(expected, spread.row(@intCast(y))[x]);
            }
        }
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    for (9..12) |y| @memset(src.rowMut(@intCast(y))[7..10], 30);
    try std.testing.expect(measure(src, "123") == null);
}

test "recovering an omitted separator preserves multi-ID digits on both sides" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "3", .ids = &.{ 1, 2 } },
        .{ .text = "8", .ids = &.{ 1, 3 } },
        .{ .text = ".", .ids = &.{4} },
    }, 5, .nfc, .kraken);
    defer codec.deinit(a);
    const three = ctc.CharSpan{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 1, .prob = 1 };
    var eight = three;
    eight.mapping = 1;
    var point = three;
    point.mapping = 2;
    point.label = 4;
    var original = "38".*;
    var recovered = "3.8".*;
    var left = [_]ctc.CharSpan{ three, eight };
    var right = [_]ctc.CharSpan{ three, point, eight };
    const before = ctc.DecodedSequence{ .text = &original, .spans = &left, .confidence = 90, .entropy = 0.01 };
    const after = ctc.DecodedSequence{ .text = &recovered, .spans = &right, .confidence = 99, .entropy = 0.01 };
    const mark = Mark{ .index = 1, .faint = .{} };
    try std.testing.expect(supports(codec, before, after, mark));
    right[2] = three;
    recovered[2] = '3';
    try std.testing.expect(!supports(codec, before, after, mark));
}
