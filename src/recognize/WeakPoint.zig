//! Measure subthreshold ink in a numeric gap against the paper above it.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const projection = @import("projection.zig");
const Bounds = projection.Bounds;
const WeakPoint = @This();

index: usize,
area: Bounds,
paper: u8,
range: u32,
floor: u32,
peak: u32,

pub fn findIn(grid: projection.Runs, space: ?usize, length: usize) ?WeakPoint {
    const src = grid.src;
    var runs = grid;
    var field: Bounds = .{};
    while (runs.next()) |run| field.add(run);
    if (field.height() < 6) return null;

    // The digits can touch. Locate the widest gap within a digit
    // advance of the decoded space without counting components.
    // Without a space, search the whole field, then estimate the
    // position independently from the advances on either side.
    const center = field.start + @as(u64, field.end - field.start) * (2 * (space orelse 0) + 1) / (2 * length);
    runs = grid;
    var left = runs.next().?;
    var right: Bounds = .{};
    var prefix = left;
    var width: u32 = 0;
    while (runs.next()) |run| {
        const gap = run.start - prefix.end;
        const mid = prefix.end + gap / 2;
        const nearby = space == null or 3 * (@max(mid, center) - @min(mid, center)) <= 2 * field.height();
        if (gap >= 5 and gap > width and nearby) {
            left = prefix;
            right = run;
            width = gap;
        } else if (width != 0) right.add(run);
        prefix.add(run);
    }
    if (width == 0) return null;
    const h = @max(left.height(), right.height());
    if (h < 6 or width > h or 4 * @abs(@as(i64, left.top) - right.top) > h or
        4 * @abs(@as(i64, left.bottom) - right.bottom) > h) return null;

    const index = space orelse blk: {
        const l = left.end - left.start;
        const r = right.end - right.start;
        const n = (length * l + (l + r) / 2) / (l + r);
        if (n == 0 or n >= length) return null;
        // A single narrow digit can have a smaller ink extent. Reject
        // boundaries that would require incompatible pitches, though.
        if (@max(l * (length - n), r * n) > 2 * @min(l * (length - n), r * n)) return null;
        break :blk n;
    };
    const base = (left.bottom + right.bottom + 1) / 2;
    const gap = Bounds{
        .start = left.end,
        .end = right.start,
        .top = base - h / 3,
        .bottom = @min(src.height, base + @max(1, h / 12)),
    };
    if (measure(grid, gap, 1, base, h, index)) |point| return point;

    // In a wide gap, blurred edges of the adjacent figures can set
    // both the noise floor and the peak. Sample the central half
    // separately, retaining a guard column outside each edge.
    const inset = width / 4;
    if (inset <= 1) return null;
    return measure(grid, gap, inset, base, h, index);
}

fn measure(grid: projection.Runs, gap: Bounds, inset: u32, base: u32, h: u32, index: usize) ?WeakPoint {
    const src = grid.src;
    var area = gap;
    area.start += inset;
    area.end -= inset;
    var hist: [256]u32 = @splat(0);
    const top = base - 2 * h / 3;
    for (top..area.top) |y| {
        for (src.row(@intCast(y))[area.start..area.end]) |v| hist[ink(grid.paper, v)] += 1;
    }
    const count = (area.top - top) * (area.end - area.start);
    const floor = quantile(&hist, count / 2);
    const noise = quantile(&hist, count - 1 - count / 10);
    const range = @abs(@as(i32, grid.paper) * 2 - grid.mid);
    var peak: u32 = 0;
    for (area.top..area.bottom) |y| {
        for (src.row(@intCast(y))[area.start..area.end]) |v| peak = @max(peak, ink(grid.paper, v));
    }
    if (peak < floor + @max(16, range / 12) or peak + floor < 2 * noise) return null;

    // A compact mark must have thickness in both dimensions, clear
    // the adjacent strokes and end at the baseline. Check the rest of
    // the gap as well so a descending comma cannot be clipped to a dot.
    var dot: Bounds = .{};
    var samples: usize = 0;
    for (area.top..src.height) |y| {
        for (area.start..area.end) |x| {
            if (2 * ink(grid.paper, src.row(@intCast(y))[x]) < peak + floor) continue;
            if (y >= area.bottom or y == area.top) return null;
            dot.add(.{ .start = @intCast(x), .end = @intCast(x + 1), .top = @intCast(y), .bottom = @intCast(y + 1) });
            samples += 1;
        }
    }
    if (samples < 3 or dot.height() < 2 or dot.end - dot.start < 2 or
        2 * @max(dot.height(), dot.end - dot.start) > h or dot.bottom + h / 4 < base) return null;
    // The first column outside a digit can still be its antialiased
    // edge. Require a separate guard between that fringe and the dot,
    // even if the central window ends exactly at the dot.
    if (dot.start < gap.start + 2 or dot.end + 2 > gap.end) return null;
    for (area.top..src.height) |y| {
        const row = src.row(@intCast(y));
        if (dot.start == area.start and 2 * ink(grid.paper, row[area.start - 1]) >= peak + floor) return null;
        if (dot.end == area.end and 2 * ink(grid.paper, row[area.end]) >= peak + floor) return null;
    }
    return .{ .index = index, .area = area, .paper = grid.paper, .range = range, .floor = floor, .peak = peak };
}

fn ink(paper: u8, v: u8) u32 {
    return @abs(@as(i16, paper) - v);
}

fn quantile(hist: *const [256]u32, rank: u32) u32 {
    var n: u32 = 0;
    for (hist, 0..) |freq, i| {
        n += freq;
        if (n > rank) return @intCast(i);
    }
    unreachable;
}

// Rescale the measured contrast without filling in missing samples.
pub fn enhance(self: WeakPoint, a: std.mem.Allocator, src: GrayImage, more: bool) !GrayImage {
    var dst = try src.clone(a);
    const gain: u32 = if (more) 3 else 2;
    for (self.area.top..self.area.bottom) |y| {
        for (dst.rowMut(@intCast(y))[self.area.start..self.area.end]) |*v| {
            const old = ink(self.paper, v.*);
            const scaled = (old -| self.floor) * self.range * gain / (2 * (self.peak - self.floor));
            const value: u8 = @intCast(@max(old, @min(self.range, scaled)));
            v.* = if (self.paper >= v.*) self.paper - value else self.paper + value;
        }
    }
    return dst;
}

test "a digit fringe cannot hide a detached point or supply its guard column" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 36, 26, 240);
    defer src.deinit(a);
    for (2..22) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[2..12], 40);
        @memset(row[24..34], 40);
        @memset(row[12..14], 165);
    }
    try std.testing.expect(findIn(projection.Runs.init(src).?, 1, 3) == null);
    for (20..22) |y| @memset(src.rowMut(@intCast(y))[15..18], 200);
    for (0..2) |_| {
        const point = findIn(projection.Runs.init(src).?, 1, 3).?;
        try std.testing.expectEqual(@as(u32, 15), point.area.start);
        try std.testing.expectEqual(@as(u32, 40), point.peak);
        const enhanced = try point.enhance(a, src, false);
        defer enhanced.deinit(a);
        try std.testing.expectEqualSlices(u8, src.row(20)[0..15], enhanced.row(20)[0..15]);
        try std.testing.expectEqual(src.row(20)[2], enhanced.row(20)[16]);
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    src.set(14, 21, 200);
    try std.testing.expect(findIn(projection.Runs.init(src).?, 1, 3) == null);
    src.set(14, 21, 240);
    src.set(15, 23, 200);
    try std.testing.expect(findIn(projection.Runs.init(src).?, 1, 3) == null);
}

test "a faint patch one column from a digit is not a detached point" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 32, 26, 240);
    defer src.deinit(a);
    for (2..22) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[2..12], 40);
        @memset(row[20..30], 40);
    }
    for (20..22) |y| @memset(src.rowMut(@intCast(y))[13..15], 205);
    for (0..2) |_| {
        try std.testing.expect(findIn(projection.Runs.init(src).?, null, 2) == null);
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    for (20..22) |y| {
        src.set(13, @intCast(y), 240);
        src.set(15, @intCast(y), 205);
    }
    try std.testing.expect(findIn(projection.Runs.init(src).?, null, 2) != null);
}
