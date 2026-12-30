//! Contrast and shape measurements in a tight box on the source grid.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const projection = @import("projection.zig");
const Core = @This();

src: GrayImage,
x: u32,
y: u32,
w: u32,
h: u32,
paper: u8,
dark: bool,
range: u32,

pub fn fromRun(runs: projection.Runs, run: projection.Bounds) Core {
    return .{ .src = runs.src, .x = run.start, .y = run.top, .w = run.end - run.start, .h = run.height(), .paper = runs.paper, .dark = runs.dark, .range = runs.contrast() };
}

pub fn ink(self: Core, x: u32, y: u32) u32 {
    return @abs(@as(i16, self.paper) - self.src.row(self.y + y)[self.x + x]);
}

// Check the opposite openings of the two curves. A vertical
// currency stroke closes at least one of the central channels.
pub fn doubleCurve(core: Core) bool {
    const w = core.w;
    const h = core.h;
    for ([_]bool{ false, true }) |rotated| {
        var open = false;
        for (h / 5..h / 2) |row| {
            const y: u32 = @intCast(if (rotated) h - 1 - row else row);
            var edge: u32 = 0;
            var center: u32 = 0;
            for (0..w - (w + 1) / 3) |col| {
                const v = core.ink(@intCast(if (rotated) w - 1 - col else col), y);
                if (col < (w + 1) / 3) edge = @max(v, edge) else center = @max(v, center);
            }
            if (2 * edge > core.range and 2 * center < core.range) open = true;
        }
        if (!open) return false;
    }
    return true;
}

// A left-facing flag over a continuous shaft can resemble a
// bracket at full line height. The cap must extend left of the
// shaft. Check the relative overhang to reject a crossbar.
pub fn flagged(self: Core) bool {
    const h = self.h;
    if (h < 12 or self.w < 2 or 4 * self.w > 3 * h) return false;
    const middle = 5 * h / 12;
    const foot = h - h / 6;
    var head: Extent = .{};
    var shaft: Extent = .{};
    var base: Extent = .{};
    var support: [max_height]u32 = @splat(0);
    for (0..h) |row| {
        const y: u32 = @intCast(row);
        var stroke: Extent = .{};
        for (0..self.w) |col| {
            const x: u32 = @intCast(col);
            if (3 * self.ink(x, y) < self.range) continue;
            stroke.include(x);
            if (y >= middle and y < foot) support[col] += 1;
        }
        if (stroke.end == 0) return false;
        const zone = if (y < middle) &head else if (y < foot) &shaft else &base;
        zone.include(stroke.start);
        zone.include(stroke.end - 1);
    }
    const width = shaft.end - shaft.start;
    if (3 * width > h or head.start >= shaft.start or head.end > shaft.end + 1 or head.end + 1 < shaft.end) return false;
    if (base.start >= shaft.end or base.end + 1 < shaft.end) return false;
    // Allow one weak sample, but require a shared column through
    // the shaft. A curved side can otherwise look equally narrow.
    if (std.mem.max(u32, support[shaft.start..shaft.end]) + 1 < foot - middle) return false;
    var peak: u32 = 0;
    var flag: u32 = 0;
    for (0..middle) |y| {
        for (head.start..shaft.start) |x| {
            if (3 * self.ink(@intCast(x), @intCast(y)) < self.range) continue;
            if (y == 0) peak += 1;
            flag += 1;
        }
    }
    if (flag < 2) return false;
    if (head.end <= shaft.end and peak < width) return true;
    // Rounding can add one column on the right of a slanted
    // flag or put its widest row at the crop edge. In either
    // case require a straight foot, excluding curved brackets.
    if (base.start < shaft.start or base.end < shaft.end) return false;
    if (head.end > shaft.end) return width >= 3 and shaft.start - head.start >= 2 and peak < width;
    return peak == width and 4 * self.w <= h;
}

// Check the rim and both counters before using half-turn symmetry
// to resolve a slash merging with the outline of an oval.
pub fn balanced(self: Core) bool {
    return self.checkSlash(false);
}

/// Reflection needs a closed outline. On an open six or nine the
/// reflection would fill a gap and change the shape of the numeral.
pub fn closedSlash(self: Core) bool {
    return self.h >= 8 and self.w >= 6 and self.w <= self.h and 2 * self.w >= self.h and self.checkSlash(true);
}

fn checkSlash(self: Core, comptime closed: bool) bool {
    const w = self.w;
    const h = self.h;
    const r = self.range;
    var difference: u64 = 0;
    for (0..h) |i| {
        const y: u32 = @intCast(i);
        for (0..w) |j| {
            const x: u32 = @intCast(j);
            difference += @abs(@as(i64, self.ink(x, y)) - self.ink(w - 1 - x, h - 1 - y));
        }
    }
    const total = @as(u64, w) * h * r;
    const symmetry_limit: u32 = if (closed) 6 else 5;
    if (20 * difference > symmetry_limit * total) return false;

    var diagonal: u64 = 0;
    var darker_opening: u64 = 0;
    // The waist of an eight or the bowl of a nine can fill the middle
    // rows. Before reflecting the outline, require both ends of the
    // slash to extend beyond this band into opposite quarters.
    const stop = if (closed) h / 2 - h / 12 else h / 2;
    const area = @as(u64, r) * (stop - h / 4) * (w / 2 - w / 4);
    // Opposing sides must persist through the middle half of the
    // symbol. An open diagonal can otherwise look just as symmetric.
    for ([_]bool{ false, true }) |flip| {
        var side: u64 = 0;
        for (h / 4..h - h / 4) |i| {
            var peak: u32 = 0;
            for (0..w / 4) |j| {
                const x: u32 = @intCast(j);
                peak = @max(peak, self.ink(if (flip) w - 1 - x else x, @intCast(i)));
            }
            if (closed and 6 * peak < r) return false;
            side += peak;
        }
        const side_area = r * (h - 2 * (h / 4));
        const side_limit: u32 = if (closed) 4 else 5;
        if (10 * side < side_limit * side_area) return false;
        var rim: u64 = 0;
        for (w / 3..w - w / 3) |i| {
            var peak: u32 = 0;
            for (0..h / 4) |j| {
                const y: u32 = @intCast(j);
                peak = @max(peak, self.ink(@intCast(i), if (flip) h - 1 - y else y));
            }
            rim += peak;
        }
        if (rim * @as(u32, if (closed) 5 else 4) < r * (w - 2 * (w / 3))) return false;

        // In the upper half, the open counter is to the left of
        // the slash. A half turn must reproduce that distribution.
        var opening: u64 = 0;
        var counter: u64 = 0;
        var stroke: u64 = 0;
        for (h / 4..h / 2) |i| {
            const y: u32 = @intCast(i);
            for (w / 4..w / 2) |j| {
                const x: u32 = @intCast(j);
                const depth = if (flip) self.ink(w - 1 - x, h - 1 - y) else self.ink(x, y);
                opening += depth;
                if (y >= stop) continue;
                counter += depth;
                stroke += if (flip) self.ink(x, h - 1 - y) else self.ink(w - 1 - x, y);
            }
        }
        // Subpixel displacement can weaken one end of the slash.
        // Require positive contrast in each half and check the
        // combined energy across both ends of the same stroke.
        if (closed) {
            if (5 * counter > 2 * area or stroke <= counter) return false;
        } else if (3 * counter > area or 20 * stroke <= 20 * counter + area) return false;
        darker_opening = @max(darker_opening, opening);
        diagonal += stroke - counter;
    }
    if (!closed) return 5 * diagonal > area;
    if (20 * diagonal <= 3 * area) return false;

    // A six can have dark shoulders on opposite sides of the box but
    // no connecting stroke through the center. The crossing must be
    // darker than each opening separately. An almost empty upper
    // counter in a nine can hide a filled lower one in the average.
    const x0 = w / 2 - @max(1, w / 8);
    const y0 = h / 2 - @max(1, h / 12);
    var crossing: u64 = 0;
    for (y0..h - y0) |y| {
        for (x0..w - x0) |x| crossing += self.ink(@intCast(x), @intCast(y));
    }
    const center_area = (w - 2 * x0) * (h - 2 * y0);
    const opening_area = (w / 2 - w / 4) * (h / 2 - h / 4);
    return crossing * opening_area > darker_opening * center_area;
}

fn turn(self: Core, x: u32, y: u32) u32 {
    return (self.ink(x, y) + self.ink(self.w - 1 - x, self.h - 1 - y)) / 2;
}

/// A slanted stroke contributes more ink on one side than the other.
/// Weight the coverage shared by the two sides of the rim more heavily.
/// Use the source for all four samples, including in the second view.
pub fn axial(self: Core, x: u32, y: u32, strong: bool) u32 {
    const l = self.turn(x, y);
    const r = self.turn(self.w - 1 - x, y);
    const shared = @min(l, r);
    return if (strong) shared else (3 * shared + @max(l, r)) / 4;
}

pub const max_height = 96;
const Extent = struct {
    start: u32 = max_height,
    end: u32 = 0,
    fn include(self: *Extent, x: u32) void {
        self.start = @min(self.start, x);
        self.end = @max(self.end, x + 1);
    }
};

test "a central bridge alone cannot establish a full diagonal" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 12, 24, 245);
    defer src.deinit(a);
    for (0..24) |y| {
        const row = src.rowMut(@intCast(y));
        if (y == 0 or y == 23) @memset(row, 5);
        row[0] = 5;
        row[11] = 5;
    }
    const box = Core{ .src = src, .x = 0, .y = 0, .w = 12, .h = 24, .paper = 245, .dark = true, .range = 240 };
    for (10..12) |y| {
        @memset(src.rowMut(@intCast(y))[5..9], 5);
        @memset(src.rowMut(@intCast(23 - y))[3..7], 5);
    }
    try std.testing.expect(!box.closedSlash());
    for (6..10) |y| @memset(src.rowMut(@intCast(y))[7..9], 5);
    try std.testing.expect(!box.closedSlash());
    for (14..18) |y| @memset(src.rowMut(@intCast(y))[3..5], 5);
    try std.testing.expect(box.closedSlash());
    for (10..14) |y| @memset(src.rowMut(@intCast(y))[5..7], 185);
    try std.testing.expect(box.closedSlash());
    for (14..18) |y| @memset(src.rowMut(@intCast(y))[6..9], 155);
    try std.testing.expect(!box.closedSlash());
    for (10..14) |y| @memset(src.rowMut(@intCast(y))[5..7], 245);
    try std.testing.expect(!box.closedSlash());
}

// A base serif can occupy the bottom quarter of a short printed one.
// Estimate the shaft from columns present in most middle rows, then
// require a left flag above it and a foot extending to both sides.
pub fn serifOne(self: Core) bool {
    const h = self.h;
    const w = self.w;
    if (h < 12 or h > max_height or w < 4 or 4 * w > 3 * h) return false;
    const start = 5 * h / 12;
    const end = 3 * h / 4;
    var stem: Extent = .{};
    var support: u32 = 0;
    for (0..w) |i| {
        const x: u32 = @intCast(i);
        var count: u32 = 0;
        for (start..end) |y| {
            if (3 * self.ink(x, @intCast(y)) >= self.range) count += 1;
        }
        if (2 * count >= end - start) stem.include(x);
        support = @max(support, count);
    }
    if (support + 1 < end - start or stem.end == 0 or stem.start == 0 or stem.end == w) return false;
    const width = stem.end - stem.start;
    if (3 * width > h or 3 * @min(stem.start, w - stem.end) < @max(stem.start, w - stem.end)) return false;

    var left: u32 = 0;
    var right: u32 = 0;
    var foot: u32 = 0;
    for (0..h) |i| {
        const y: u32 = @intCast(i);
        if (y >= start and y < end) continue;
        var count: u32 = 0;
        var a: u32 = 0;
        var b: u32 = 0;
        for (0..w) |j| {
            const x: u32 = @intCast(j);
            if (3 * self.ink(x, y) < self.range) continue;
            count += 1;
            if (x < stem.start) a += 1;
            if (x >= stem.end) b += 1;
        }
        if (y < start) {
            left += a;
            right += b;
        } else if (a != 0 and b != 0) foot = @max(foot, count);
    }
    return left >= 2 and left > 2 * right and 4 * foot >= 3 * w and foot >= width + 2;
}

// Half coverage separates the sloping flag from a blurred shaft.
// Estimate the shaft from persistent columns instead of the outermost
// visible pixel in each row. Check the lighter ink separately so that
// dropping one arm of a capital T cannot turn it into a one.
pub fn straightOne(self: Core, limit: u32) bool {
    const h = self.h;
    if (h < 9 or h > max_height or self.w < 3 or 3 * self.w > 2 * h or
        limit < self.x + self.w or limit > self.src.width) return false;
    const middle = 2 * h / 5;
    const bottom = h - h / 6;
    var stem: Extent = .{};
    var peak: u32 = 0;
    for (0..self.w) |col| {
        const x: u32 = @intCast(col);
        var count: u32 = 0;
        for (middle..bottom) |row| {
            count += @intFromBool(2 * self.ink(x, @intCast(row)) > self.range);
        }
        if (3 * count >= bottom - middle) stem.include(x);
        peak = @max(peak, count);
    }
    if (stem.end == 0 or stem.start < 2 or 3 * (stem.end - stem.start) > h or
        peak + 1 < bottom - middle) return false;

    var flag: u32 = 0;
    var tip: u32 = 0;
    var outside: u32 = 0;
    var missing: u32 = 0;
    const right = @min(limit - self.x, stem.end + stem.start + 1);
    for (0..h) |row| {
        const y: u32 = @intCast(row);
        if (y < middle) {
            for (0..stem.start) |col| {
                if (2 * self.ink(@intCast(col), y) <= self.range) continue;
                flag += 1;
                if (2 * col < stem.start) tip = y;
            }
            for (stem.end..right) |col| {
                if (2 * (col - stem.end + 1) >= stem.start and
                    3 * self.ink(@intCast(col), y) >= self.range) return false;
            }
        } else {
            const previous = outside;
            var support: u32 = 0;
            for (0..self.w) |col| {
                const v = self.ink(@intCast(col), y);
                if (col >= stem.start and col < stem.end) {
                    support = @max(support, v);
                } else if (2 * v > self.range) outside += 1;
            }
            // Even a one-row bar can reach the tip of the flag in
            // low resolution print. Test its width before averaging.
            if (y < bottom and 2 * (outside - previous) >= stem.start) return false;
            if (3 * support < self.range) missing += 1;
        }
    }
    return flag >= 2 and tip > 0 and missing <= 1 and 4 * outside <= h;
}

// A narrow five has a flat cap over an open right side and a
// lower bowl. Require a clear path from the middle out to the
// right so a currency stroke cannot be absorbed into the cap.
pub fn flatFive(self: Core) bool {
    const h = self.h;
    const w = self.w;
    if (h < 8 or h > max_height or w < 4 or 3 * w < h or w > h) return false;
    var cap = false;
    var opening: u32 = 0;
    var bowl: u32 = 0;
    for (0..h) |i| {
        const y: u32 = @intCast(i);
        var run: u32 = 0;
        var left = false;
        var center = false;
        var right = false;
        for (0..w) |j| {
            const x: u32 = @intCast(j);
            const depth = self.ink(x, y);
            if (2 * depth > self.range) {
                run += 1;
                if (5 * y < h and 5 * run >= 3 * w and 4 * (x + 1) >= 3 * w) cap = true;
                if (3 * x < w) left = true;
                if (3 * x >= 2 * w) right = true;
            } else run = 0;
            if (2 * x + 2 >= w and 3 * depth >= self.range) center = true;
        }
        if (cap and 6 * y >= h and 5 * y < 2 * h and left and !center) opening += 1;
        if (5 * y >= 3 * h and 5 * y < 4 * h and right) bowl += 1;
    }
    return 10 * opening >= h and 10 * bowl >= h;
}

// Look for a real counter around the center of a small printed glyph.
// Follow connected paper to the rim so an open U or a diagonal gap
// cannot count as a hole. Require a clear 2 by 2 patch inside the rim.
pub fn enclosedCenter(self: Core) bool {
    if (self.w < 4 or self.h < 4 or self.w > 64 or self.h > 64) return false;
    var seen: [64 * 64]bool = @splat(false);
    var stack: [64 * 64]u16 = undefined;
    const center = self.h / 2 * self.w + self.w / 2;
    if (4 * self.ink(self.w / 2, self.h / 2) > self.range) return false;
    seen[center] = true;
    stack[0] = @intCast(center);
    var count: usize = 1;
    var clear = false;
    while (count > 0) {
        count -= 1;
        const at = stack[count];
        const x = at % self.w;
        const y = at / self.w;
        if (x == 0 or y == 0 or x + 1 == self.w or y + 1 == self.h) return false;
        if (!clear) {
            const depth = @max(self.ink(x, y), self.ink(x + 1, y), self.ink(x, y + 1), self.ink(x + 1, y + 1));
            clear = 4 * depth <= self.range;
        }
        for (y - 1..y + 2) |row| {
            for (x - 1..x + 2) |col| {
                const next = row * self.w + col;
                if (seen[next] or 2 * self.ink(@intCast(col), @intCast(row)) > self.range) continue;
                seen[next] = true;
                stack[count] = @intCast(next);
                count += 1;
            }
        }
    }
    return clear;
}
