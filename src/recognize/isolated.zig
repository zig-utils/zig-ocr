//! Source-grid geometry and paper margins for isolated glyphs.
//! Retain the horizontal ink extent for projection after normalization.
const std = @import("std");
const Image = @import("../image/Image.zig");
const GrayImage = Image.GrayImage;
const BBox = @import("../segment/types.zig").BBox;

const Runs = @import("projection.zig").Runs;

fn project(source_width: u32, x: u32, w: u32, box: BBox) BBox {
    const x0 = @as(u64, x) * box.w / source_width;
    const x1 = (@as(u64, x + w) * box.w + source_width - 1) / source_width;
    var mapped = box;
    mapped.x +|= @intCast(x0);
    mapped.w = @intCast(x1 - x0);
    return mapped;
}

const Core = struct {
    src: GrayImage,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    paper: u8,
    range: u32,

    fn ink(self: Core, x: u32, y: u32) u32 {
        return @abs(@as(i16, self.paper) - self.src.row(self.y + y)[self.x + x]);
    }

    // A left-facing flag over a continuous shaft can resemble a
    // bracket at full line height. The cap must extend left of the
    // shaft. Check the relative overhang to reject a crossbar.
    fn flagged(self: Core) bool {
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
    fn balanced(self: Core) bool {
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
        if (4 * difference > @as(u64, w) * h * r) return false;

        var diagonal: u64 = 0;
        const area = @as(u64, r) * (h / 2 - h / 4) * (w / 2 - w / 4);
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
                side += peak;
            }
            if (side * 2 < r * (h - 2 * (h / 4))) return false;
            var rim: u64 = 0;
            for (w / 3..w - w / 3) |i| {
                var peak: u32 = 0;
                for (0..h / 4) |j| {
                    const y: u32 = @intCast(j);
                    peak = @max(peak, self.ink(@intCast(i), if (flip) h - 1 - y else y));
                }
                rim += peak;
            }
            if (rim * 4 < r * (w - 2 * (w / 3))) return false;

            // In the upper half, the open counter is to the left of
            // the slash. A half turn must reproduce that distribution.
            var counter: u64 = 0;
            var stroke: u64 = 0;
            for (h / 4..h / 2) |i| {
                const y: u32 = @intCast(i);
                for (w / 4..w / 2) |j| {
                    const x: u32 = @intCast(j);
                    counter += if (flip) self.ink(w - 1 - x, h - 1 - y) else self.ink(x, y);
                    stroke += if (flip) self.ink(x, h - 1 - y) else self.ink(w - 1 - x, y);
                }
            }
            // Subpixel displacement can weaken one end of the slash.
            // Require positive contrast in each half and check the
            // combined energy across both ends of the same stroke.
            if (3 * counter > area or 20 * stroke <= 20 * counter + area) return false;
            diagonal += stroke - counter;
        }
        return 5 * diagonal > area;
    }
};

const max_height = 96;
const Extent = struct {
    start: u32 = max_height,
    end: u32 = 0,
    fn include(self: *Extent, x: u32) void {
        self.start = @min(self.start, x);
        self.end = @max(self.end, x + 1);
    }
};

pub const View = struct {
    image: GrayImage,
    box: BBox,
    margins: [2]u32 = .{ 2, 3 },
    paper: u8 = 255,
    kind: enum { oval, stem, initial, bar } = .oval,
    outline: ?Core = null,

    // Resample from the original pixels, never from the narrower grid.
    // Otherwise the two openings may have already merged with the rim.
    pub fn wider(self: View, a: std.mem.Allocator) !?View {
        if (self.kind == .stem) {
            // A narrow flag may share one pooled cell with the shaft.
            // Separate their samples while retaining the source box.
            const h = self.image.height;
            if (2 * self.image.width > h) return null;
            const width = (7 * self.image.width + 2) / 5;
            return .{
                .kind = .stem,
                .image = try self.image.resizeLanczos3(a, width, h),
                .box = self.box,
                .paper = self.paper,
                .margins = .{ (h + 2) / 4, (5 * h + 8) / 16 },
            };
        }
        const core = self.outline orelse return null;
        const width = (core.h + 1) / 2;
        if (width <= self.image.width) return null;
        return .{ .image = try ovalImage(a, core, width), .box = self.box };
    }
};

// A detached stop anchors the baseline of an isolated initial. A tall
// crop can shrink the body to x-height or merge its strokes. Measure the
// complete pair, keeping the original separation and antialiasing.
pub fn initial(a: std.mem.Allocator, src: GrayImage, box: BBox) !?View {
    if (src.height < 8 or src.height > max_height or src.width > 3 * src.height) return null;
    var runs = Runs.init(src) orelse return null;
    const body = runs.next() orelse return null;
    const dot = runs.next() orelse return null;
    const h = body.height();
    const w = body.end - body.start;
    if (runs.next() != null or h < 8 or w > h or w < 3 or dot.start - body.end > h or
        3 * dot.height() > h or 2 * (dot.end - dot.start) > h or
        4 * @abs(@as(i64, body.bottom) - dot.bottom) > h) return null;

    // A single upright through the middle has too little evidence to
    // distinguish a numeral from a capital with the same foot.
    var left = body.end;
    var right = body.start;
    for (body.top + h / 4..body.bottom - h / 4) |y| {
        for (body.start..body.end) |x| {
            if (!runs.ink(src.row(@intCast(y))[x])) continue;
            left = @min(left, @as(u32, @intCast(x)));
            right = @max(right, @as(u32, @intCast(x + 1)));
        }
    }
    if (left >= body.start + w / 3 and right <= body.end - w / 3) return null;
    const height = @max(dot.bottom, body.bottom) - body.top;
    const width = dot.end - body.start;
    return .{
        .image = try src.crop(a, body.start, body.top, width, height),
        .box = project(src.width, body.start, width, box),
        .paper = runs.paper,
        .margins = .{ 0, (h + 4) / 8 },
        .kind = .initial,
    };
}

// A dash has no ascender or descender. Scaling to its thickness
// alone can turn it into a block. Use its advance to estimate the
// missing line height, requiring a single continuous stroke.
pub fn bar(a: std.mem.Allocator, src: GrayImage, box: BBox, signed: bool) !?View {
    if (src.height > max_height or src.width > max_height or src.width < 3) return null;
    var runs = Runs.init(src) orelse return null;
    const strip = runs.next() orelse return null;
    const w = strip.end - strip.start;
    const h = strip.height();
    if (w < 3 or w < 2 * h or h > 3 or runs.next() != null) return null;
    var peak: u32 = 0;
    var area: u32 = 0;
    for (strip.top..strip.bottom) |y| {
        var count: u32 = 0;
        for (src.row(@intCast(y))[strip.start..strip.end]) |px| count += @intFromBool(runs.ink(px));
        if (count == 0) return null;
        peak = @max(peak, count);
        area += count;
    }
    if (peak != w or area * 2 <= w * h) return null;
    const outer = (3 * w + 2) / 4;
    const margins = if (signed) [2]u32{ outer, w } else [2]u32{ (w + 1) / 2, outer };
    if (margins[0] == margins[1]) return null;
    return .{
        .image = try src.crop(a, strip.start, strip.top, w, h),
        .box = project(src.width, strip.start, w, box),
        .paper = runs.paper,
        .margins = margins,
        .kind = .bar,
    };
}

pub fn normalize(a: std.mem.Allocator, src: GrayImage, box: BBox, signed: bool) !?View {
    if (src.width < 2 or src.height < 8 or src.height > max_height or src.width > 2 * src.height) return null;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    const range = hi - lo;
    if (range < 64) return null;
    var sum: u64 = 0;
    for (src.pixels) |v| sum += v;
    const paper = if (2 * sum > (@as(u64, lo) + hi) * src.pixels.len) hi else lo;
    var left = src.width;
    var right: u32 = 0;
    var top = src.height;
    var end: u32 = 0;
    for (0..src.height) |y| {
        for (src.row(@intCast(y)), 0..) |v, x| {
            if (3 * @abs(@as(i16, paper) - v) < range) continue;
            top = @min(top, @as(u32, @intCast(y)));
            end = @intCast(y + 1);
            left = @min(left, @as(u32, @intCast(x)));
            right = @max(right, @as(u32, @intCast(x + 1)));
        }
    }
    const w = right -| left;
    const h = end -| top;
    const core = Core{ .src = src, .x = left, .y = top, .w = w, .h = h, .paper = paper, .range = range };
    if (signed and src.height <= 48 and h >= 8 and w >= 6 and w <= h and 2 * w >= h and core.balanced())
        return .{
            .image = try ovalImage(a, core, (2 * h + 2) / 5),
            .box = project(src.width, left, w, box),
            .outline = core,
        };
    if (!core.flagged()) return null;
    // Restore the missing side bearings as well as the line height.
    // Both grids retain the original samples and vary only the paper.
    return .{
        .image = try src.crop(a, left, top, w, h),
        .box = project(core.src.width, core.x, core.w, box),
        .paper = paper,
        .margins = .{ (3 * h + 4) / 8, (h + 1) / 2 },
        .kind = .stem,
    };
}

fn ovalImage(a: std.mem.Allocator, core: Core, width: u32) !GrayImage {
    const w = core.w;
    const h = core.h;
    const balanced = try GrayImage.init(a, w, h);
    defer balanced.deinit(a);
    for (balanced.pixels, 0..) |*pixel, i| {
        const x: u32 = @intCast(i % w);
        const y: u32 = @intCast(i / w);
        pixel.* = @intCast(255 - (core.ink(x, y) + core.ink(w - 1 - x, h - 1 - y)) / 2);
    }
    return balanced.resizeLanczos3(a, width, h);
}

test "a diagonal needs two counters and a rim, in either polarity" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 18, 18, 242);
    defer src.deinit(a);
    const box = BBox{ .x = 51, .y = 17, .w = 36, .h = 36 };
    for (0..14) |y| {
        const row = src.rowMut(@intCast(y + 2))[3..15];
        row[11 - (y * 12 / 14)] = 12;
        row[11 - ((y * 11 + 6) / 13)] = 12;
    }
    try std.testing.expect(try normalize(a, src, box, true) == null);
    for (0..14) |y| {
        const row = src.rowMut(@intCast(y + 2))[3..15];
        if (y == 0 or y == 13) @memset(row, 12);
        row[0] = 12;
        row[11] = 12;
    }
    for (0..2) |_| {
        const view = (try normalize(a, src, box, true)).?;
        defer view.image.deinit(a);
        try std.testing.expectEqual(@as(u32, 57), view.box.x);
        try std.testing.expectEqual(@as(u32, 24), view.box.w);
        try std.testing.expectEqual(@as(u32, 14), view.image.height);
        const wide = (try view.wider(a)).?;
        defer wide.image.deinit(a);
        try std.testing.expectEqual(@as(u32, 7), wide.image.width);
        try std.testing.expectEqual(view.box, wide.box);
        try std.testing.expectEqual(view.image.height, wide.image.height);
        for (src.pixels) |*p| p.* = 255 - p.*;
    }
    for (3..15) |y| @memset(src.rowMut(@intCast(y))[4..14], 242);
    try std.testing.expect(try normalize(a, src, box, true) == null);
}

test "a left flag needs a continuous shaft and preserves its page interval" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 18, 20, 230);
    defer img.deinit(a);
    const box = BBox{ .x = 19, .y = 7, .w = 36, .h = 40 };
    for (2..18) |y| @memset(img.rowMut(@intCast(y))[9..11], 20);
    @memset(img.rowMut(3)[7..9], 20);
    @memset(img.rowMut(4)[6..9], 20);
    for (0..2) |_| {
        const view = (try normalize(a, img, box, false)).?;
        defer view.image.deinit(a);
        try std.testing.expect(view.kind == .stem);
        try std.testing.expectEqual(@as(u32, 31), view.box.x);
        try std.testing.expectEqual(@as(u32, 10), view.box.w);
        try std.testing.expectEqual([2]u32{ 6, 8 }, view.margins);
        try std.testing.expectEqual(img.pixels[0], view.paper);
        for (img.pixels) |*pixel| pixel.* = 255 - pixel.*;
    }
    @memset(img.rowMut(2)[6..14], 20);
    try std.testing.expect(try normalize(a, img, box, false) == null);
    @memset(img.rowMut(2)[6..14], 230);
    @memset(img.rowMut(8)[9..11], 230);
    try std.testing.expect(try normalize(a, img, box, false) == null);
}

test "a low stop anchors the initial but a central stem or raised mark does not" {
    const a = std.testing.allocator;
    const box = BBox{ .x = 4, .y = 2, .w = 32, .h = 16 };
    var img = try GrayImage.initFill(a, 16, 16, 235);
    defer img.deinit(a);
    for (3..12) |y| img.rowMut(@intCast(y))[5] = 10;
    @memset(img.rowMut(11)[2..9], 10);
    img.rowMut(11)[12] = 10;
    try std.testing.expect(try initial(a, img, box) == null);
    for (3..12) |y| img.rowMut(@intCast(y))[8] = 10;
    for (0..2) |_| {
        const view = (try initial(a, img, box)).?;
        defer view.image.deinit(a);
        try std.testing.expectEqual(@as(u32, 8), view.box.x);
        try std.testing.expectEqual(@as(u32, 22), view.box.w);
        try std.testing.expectEqual(img.row(11)[12], view.image.row(8)[10]);
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
    img.rowMut(11)[12] = 235;
    img.rowMut(5)[12] = 10;
    try std.testing.expect(try initial(a, img, box) == null);
}

test "a thin bar uses its advance but two parallel lines must stay separate" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 12, 9, 225);
    defer src.deinit(a);
    const box = BBox{ .x = 12, .y = 5, .w = 24, .h = 9 };
    @memset(src.rowMut(4)[2..10], 10);
    for ([_]bool{ false, true }) |signed| {
        const view = (try bar(a, src, box, signed)).?;
        defer view.image.deinit(a);
        try std.testing.expectEqual(@as(u32, 16), view.box.x);
        try std.testing.expectEqual(@as(u32, 16), view.box.w);
        try std.testing.expect(view.margins[1] > view.margins[0]);
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    @memset(src.rowMut(6)[2..10], 10);
    try std.testing.expect(try bar(a, src, box, true) == null);
    @memset(src.rowMut(6)[2..10], 225);
    src.rowMut(4)[6] = 225;
    try std.testing.expect(try bar(a, src, box, false) == null);
}

test "a displaced diagonal needs evidence in both halves of the outline" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 12, 16, 240);
    defer src.deinit(a);
    for (0..16) |y| {
        const row = src.rowMut(@intCast(y));
        if (y == 0 or y == 15) @memset(row, 40);
        row[0] = 40;
        row[11] = 40;
    }
    const core = Core{ .src = src, .x = 0, .y = 0, .w = 12, .h = 16, .paper = 240, .range = 200 };
    for (4..8) |y| src.rowMut(@intCast(y))[7] = 60;
    try std.testing.expect(!core.balanced());
    for (8..12) |y| src.rowMut(@intCast(y))[4] = 195;
    try std.testing.expect(core.balanced());
    for (4..8) |y| src.rowMut(@intCast(y))[7] = 195;
    try std.testing.expect(!core.balanced());
}

test "an edge flag needs a straight foot and keeps its bearings at wider pitch" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 16, 24, 235);
    defer img.deinit(a);
    const box = BBox{ .x = 5, .y = 7, .w = 32, .h = 48 };
    for (2..22) |y| @memset(img.rowMut(@intCast(y))[8..10], 20);
    @memset(img.rowMut(2)[6..8], 20);
    @memset(img.rowMut(3)[6..8], 20);
    for (0..2) |_| {
        const stem = (try normalize(a, img, box, true)).?;
        defer stem.image.deinit(a);
        const wide = (try stem.wider(a)).?;
        defer wide.image.deinit(a);
        try std.testing.expect(wide.kind == .stem);
        try std.testing.expectEqual(stem.box, wide.box);
        try std.testing.expectEqual(stem.paper, wide.paper);
        try std.testing.expectEqual(@as(u32, 6), wide.image.width);
        try std.testing.expectEqual([2]u32{ 5, 6 }, wide.margins);
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
    @memset(img.rowMut(21)[6..9], 20);
    try std.testing.expect(try normalize(a, img, box, true) == null);
}

// A missing side bearing can spread the flag at the beginning of a
// number across the same horizontal cells as a four's cross stroke.
// Measure just the first connected column run, before any rescaling.
pub fn leadingFlag(input: Runs) bool {
    const src = input.src;
    if (src.height > max_height) return false;
    var runs = input;
    const run = runs.next() orelse return false;
    if (2 * run.height() < src.height) return false;
    const core = Core{
        .src = src,
        .x = run.start,
        .y = run.top,
        .w = run.end - run.start,
        .h = run.height(),
        .paper = runs.paper,
        .range = @abs(2 * @as(i32, runs.paper) - runs.mid),
    };
    return core.flagged();
}

test "a leading flag ends above the shaft and stays separate from the next digit" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 26, 22, 245);
    defer img.deinit(a);
    for (1..21) |y| {
        @memset(img.rowMut(@intCast(y))[5..8], 15);
        const row = img.rowMut(@intCast(y));
        @memset(row[12..15], 15);
        @memset(row[21..24], 15);
        if (y == 1 or y == 20) @memset(row[15..21], 15);
    }
    @memset(img.rowMut(3)[1..6], 15);
    @memset(img.rowMut(4)[1..6], 15);
    for (0..2) |_| {
        try std.testing.expect(leadingFlag(Runs.init(img).?));
        for (img.pixels) |*px| px.* = 255 - px.*;
    }
    @memset(img.rowMut(13)[1..10], 15);
    try std.testing.expect(!leadingFlag(Runs.init(img).?));
}
