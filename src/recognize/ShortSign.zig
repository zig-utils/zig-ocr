//! Find a low-contrast horizontal stroke in front of a decimal field.
//! A threshold based on the digits may leave only a few pixels of
//! the stroke, especially when the printer has missed a column.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const projection = @import("projection.zig");
const Prefix = @import("figures.zig").Prefix;

fn field(text: []const u8) bool {
    const amount = if (text.len > 0 and text[0] == '~') text[1..] else text;
    if (amount.len < 4) return false;
    var point = false;
    for (amount, 0..) |c, i| {
        if (std.ascii.isDigit(c)) continue;
        if (point or (c != '.' and c != ',') or i == 0 or i + 3 != amount.len) return false;
        point = true;
    }
    return point;
}

fn depth(runs: projection.Runs, x: u32, y: u32) u32 {
    return @abs(@as(i16, runs.paper) - runs.src.row(y)[x]);
}

fn column(runs: projection.Runs, x: u32) u32 {
    var max: u32 = 0;
    for (0..runs.src.height) |y| max = @max(max, depth(runs, x, @intCast(y)));
    return max;
}

// Compare the second moments of the ink, including the variance
// of a square pixel. A blurred stroke can have an almost square
// bounding box, while most of its ink still lies on one row.
fn horizontal(runs: projection.Runs, end: u32, digits: projection.Bounds) ?projection.Bounds {
    const h = digits.height();
    var peak: u32 = 0;
    var floor: u32 = 255;
    for (0..end) |x| {
        const v = column(runs, @intCast(x));
        floor = @min(floor, v);
        peak = @max(peak, v);
    }
    if (5 * (peak - floor) < runs.contrast()) return null;
    var mark: projection.Bounds = .{};
    var n: u64 = 0;
    var sx: u64 = 0;
    var sy: u64 = 0;
    var xx: u64 = 0;
    var yy: u64 = 0;
    for (0..end) |i| {
        const x: u32 = @intCast(i);
        for (0..runs.src.height) |j| {
            const y: u32 = @intCast(j);
            if (2 * depth(runs, x, y) < peak + floor) continue;
            if (mark.end != 0 and mark.end < x) return null;
            mark.add(.{ .start = x, .end = x + 1, .top = y, .bottom = y + 1 });
            n += 1;
            sx += x;
            sy += y;
            xx += x * x;
            yy += y * y;
        }
    }
    if (mark.start == 0 or mark.end == 0 or mark.top <= digits.top or mark.bottom >= digits.bottom) return null;
    const w = mark.end - mark.start;
    const center = mark.top + mark.bottom - 2 * digits.top;
    if (w < 3 or 5 * w < h or w > h or 3 * mark.height() > h or 2 * n < w * mark.height() or
        2 * center < h or 4 * center > 7 * h) return null;
    const vx = 12 * (n * xx - sx * sx) + n * n;
    const vy = 12 * (n * yy - sy * sy) + n * n;
    if (4 * vx < 9 * vy) return null;
    return mark;
}

pub fn measure(src: GrayImage, text: []const u8) ?Prefix {
    if (src.height < 8 or src.height > 128 or src.width > 16 * src.height or text.len > src.width or !field(text)) return null;
    var runs = projection.Runs.init(src) orelse return null;
    var body: projection.Bounds = .{};
    while (runs.next()) |part| body.add(part);
    if (body.height() < 8) return null;
    runs.x = 0;
    var digits: projection.Bounds = .{};
    var leading_end: u32 = 0;
    while (runs.next()) |part| {
        if (digits.end == 0 and 2 * part.height() < body.height()) {
            leading_end = part.end;
            continue;
        }
        digits.add(part);
    }
    const h = digits.height();
    if (digits.end == 0 or digits.start < 5 or digits.start > 2 * h or h < 8) return null;
    // Find the paper valley before the first digit. When no part of
    // the sign clears the global threshold, search the left bearing.
    var end = if (leading_end > 0) leading_end else digits.start -| h / 2;
    var min = column(runs, end);
    for (end + 1..digits.start) |i| {
        const v = column(runs, @intCast(i));
        if (v < min) {
            min = v;
            end = @intCast(i);
        }
    }
    if (end < 4) return null;
    const mark = horizontal(runs, end, digits) orelse return null;
    return .{ .glyph = mark, .rest = digits, .paper = runs.paper, .bearing = ((3 * h + 5) / 10) -| mark.start };
}

test "local contrast recovers the extent of a faint stroke before the first digit" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 64, 26, 240);
    defer src.deinit(a);
    for (3..23) |j| {
        const row = src.rowMut(@intCast(j));
        @memset(row[15..23], 20);
        @memset(row[32..40], 20);
        @memset(row[45..53], 20);
    }
    for (20..23) |j| @memset(src.rowMut(@intCast(j))[26..29], 20);
    try std.testing.expect(measure(src, "0.00") == null);
    for (12..15) |j| @memset(src.rowMut(@intCast(j))[4..11], 165);
    for (0..2) |_| {
        var sign = measure(src, "0.00").?;
        try std.testing.expectEqual(@as(u32, 4), sign.glyph.start);
        try std.testing.expectEqual(@as(u32, 11), sign.glyph.end);
        try std.testing.expect(measure(src, "0.000") == null);
        try std.testing.expect(measure(src, "-0.00") == null);
        try std.testing.expect(measure(src, "0.0S") == null);
        sign.short = .{ .pitch = 8, .margin = 6 };
        const first = try sign.expand(a, src, false);
        defer first.deinit(a);
        const second = try sign.expand(a, src, true);
        defer second.deinit(a);
        try std.testing.expect(second.width > first.width);
        const offset = second.width - src.width;
        try std.testing.expectEqualSlices(u8, src.row(14)[15..], second.row(20)[15 + offset ..]);
        const map = try sign.boundaries(a, second.width);
        defer a.free(map);
        try std.testing.expectEqual(@as(u32, 15), map[15 + offset]);
        try std.testing.expectEqual(src.width, map[second.width]);
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
}

test "reject dots, split specks, baseline ink and marks clipped at the left edge" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 60, 24, 245);
    defer src.deinit(a);
    for (2..22) |j| {
        const row = src.rowMut(@intCast(j));
        @memset(row[15..24], 25);
        @memset(row[32..40], 25);
        @memset(row[44..52], 25);
    }
    for (10..14) |j| @memset(src.rowMut(@intCast(j))[4..8], 25);
    try std.testing.expect(measure(src, "1.00") == null);
    for (10..14) |j| @memset(src.rowMut(@intCast(j))[9..12], 25);
    try std.testing.expect(measure(src, "1.00") == null);
    for (10..14) |j| src.set(8, @intCast(j), 25);
    try std.testing.expect(measure(src, "~1.00") != null);
    for (10..14) |j| @memset(src.rowMut(@intCast(j))[0..8], 25);
    try std.testing.expect(measure(src, "1.00") == null);
    for (10..14) |j| @memset(src.rowMut(@intCast(j))[0..12], 245);
    for (20..22) |j| @memset(src.rowMut(@intCast(j))[4..11], 25);
    try std.testing.expect(measure(src, "1.00") == null);
}
