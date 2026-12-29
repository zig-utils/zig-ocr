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

const Core = @import("InkBox.zig");
const max_height = Core.max_height;

pub const View = struct {
    image: GrayImage,
    box: BBox,
    margins: [2]u32 = .{ 2, 3 },
    paper: u8 = 255,
    kind: enum { oval, closed, stem, initial, stop, bar } = .oval,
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

// A diagonal joining the two rims can survive half-turn averaging.
// Resolve the shared outline on a narrower grid, preserving its box.
pub fn closedOval(a: std.mem.Allocator, src: GrayImage, box: BBox) !?View {
    if (src.height < 8 or src.height > max_height or src.width > 2 * src.height) return null;
    var runs = Runs.init(src) orelse return null;
    const run = runs.nextOutline() orelse return null;
    if (runs.nextOutline() != null) return null;
    const core = Core.fromRun(runs, run);
    if (!core.closedSlash()) return null;
    const outline = try GrayImage.init(a, core.w, core.h);
    defer outline.deinit(a);
    for (outline.pixels, 0..) |*pixel, i| {
        pixel.* = @intCast(255 - core.axial(@intCast(i % core.w), @intCast(i / core.w), false));
    }
    return .{
        .kind = .closed,
        .image = try outline.resizeLanczos3(a, (core.h + 1) / 2, core.h),
        .box = project(src.width, core.x, core.w, box),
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
    return Core.fromRun(runs, run).flagged();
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

test "axial averaging requires two continuous sides and keeps the original ink box" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 18, 20, 245);
    defer img.deinit(a);
    const box = BBox{ .x = 11, .y = 19, .w = 36, .h = 40 };
    for (0..16) |y| {
        const row = img.rowMut(@intCast(y + 2))[3..15];
        if (y == 0 or y == 15) @memset(row, 5);
        row[0] = 5;
        row[11] = 5;
    }
    try std.testing.expect(try closedOval(a, img, box) == null);
    for (0..16) |y| img.rowMut(@intCast(y + 2))[14 - y * 12 / 16] = 5;
    for (0..2) |_| {
        const v = (try closedOval(a, img, box)).?;
        defer v.image.deinit(a);
        try std.testing.expectEqual(@as(u32, 17), v.box.x);
        try std.testing.expectEqual(@as(u32, 24), v.box.w);
        try std.testing.expectEqual(@as(u32, 8), v.image.width);
        for (img.pixels) |*px| px.* = 255 - px.*;
    }
    img.set(14, 9, 245);
    try std.testing.expect(try closedOval(a, img, box) == null);
    img.set(14, 9, 5);
    img.set(17, 11, 5);
    try std.testing.expect(try closedOval(a, img, box) == null);
}

// The tip of the flag and the bottom serif determine the cap height.
// Include a full side bearing when the foot fills the cropped width.
pub fn serif(a: std.mem.Allocator, src: GrayImage, box: BBox) !?View {
    if (src.height < 12 or src.height > max_height or src.width > 2 * src.height) return null;
    var runs = Runs.init(src) orelse return null;
    const run = runs.next() orelse return null;
    if (runs.next() != null) return null;
    const core = Core.fromRun(runs, run);
    if (!core.serifOne()) return null;
    return .{
        .kind = .stem,
        .image = try src.crop(a, core.x, core.y, core.w, core.h),
        .box = project(src.width, core.x, core.w, box),
        .paper = core.paper,
        .margins = .{ (core.h + 1) / 2, (9 * core.h + 8) / 16 },
    };
}

test "a centered shaft needs both a one-sided flag and a wide foot" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 16, 24, 235);
    defer src.deinit(a);
    const box = BBox{ .x = 0, .y = 0, .w = 16, .h = 24 };
    for (2..22) |y| @memset(src.rowMut(@intCast(y))[7..9], 25);
    @memset(src.rowMut(4)[3..9], 25);
    @memset(src.rowMut(5)[3..9], 25);
    try std.testing.expect(try serif(a, src, box) == null);
    for (17..22) |y| @memset(src.rowMut(@intCast(y))[3..13], 25);
    for (0..2) |_| {
        const v = (try serif(a, src, box)).?;
        defer v.image.deinit(a);
        try std.testing.expectEqual(@as(u32, 3), v.box.x);
        try std.testing.expectEqual(@as(u32, 10), v.box.w);
        try std.testing.expectEqual([2]u32{ 10, 11 }, v.margins);
        for (src.pixels) |*px| px.* = 255 - px.*;
    }
    @memset(src.rowMut(4)[9..13], 25);
    @memset(src.rowMut(5)[9..13], 25);
    try std.testing.expect(try serif(a, src, box) == null);
}

pub fn stop(a: std.mem.Allocator, src: GrayImage, box: BBox, text: []const u8) !?View {
    const mark = @import("terminal.zig").measure(src, text) orelse return null;
    const w = mark.right - mark.left;
    return .{
        .image = try src.crop(a, mark.left, mark.top, w, mark.bottom - mark.top),
        .box = project(src.width, mark.left, w, box),
        .paper = mark.paper,
        .kind = .stop,
    };
}

pub fn shaft(a: std.mem.Allocator, src: GrayImage, box: BBox) !?View {
    if (src.height < 9 or src.height > max_height or src.width > 2 * src.height) return null;
    var runs = Runs.init(src) orelse return null;
    var region = runs.next() orelse return null;
    // A faint diagonal may separate at half coverage. Include it in
    // the measurement, retaining the original grayscale bridge.
    while (runs.next()) |run| {
        // A separate sign must not be absorbed as a flag.
        for (region.end..run.start) |x| {
            var peak: u32 = 0;
            for (0..src.height) |y| peak = @max(peak, @abs(@as(i16, runs.paper) - src.at(@intCast(x), @intCast(y))));
            if (4 * peak < runs.contrast()) return null;
        }
        region.add(run);
    }
    const core = Core.fromRun(runs, region);
    if (!core.straightOne(src.width)) return null;
    return .{
        .kind = .stem,
        .image = try src.crop(a, core.x, core.y, core.w, core.h),
        .box = project(src.width, core.x, core.w, box),
        .paper = core.paper,
        .margins = .{ (3 * core.h + 4) / 8, (core.h + 1) / 2 },
    };
}

test "a blurred flag needs a persistent shaft without a faint right arm or crossbar" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 18, 24, 240);
    defer src.deinit(a);
    const box = BBox{ .x = 1, .y = 0, .w = 36, .h = 24 };
    for (2..22) |y| @memset(src.rowMut(@intCast(y))[8..11], 30);
    @memset(src.rowMut(5)[5..8], 75);
    @memset(src.rowMut(6)[4..8], 75);
    for (0..2) |_| {
        const view = (try shaft(a, src, box)).?;
        defer view.image.deinit(a);
        try std.testing.expectEqual(@as(u32, 9), view.box.x);
        try std.testing.expectEqual(@as(u32, 14), view.box.w);
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    @memset(src.rowMut(5)[11..15], 150);
    try std.testing.expect(try shaft(a, src, box) == null);
    @memset(src.rowMut(5)[11..15], 240);
    for (13..15) |y| @memset(src.rowMut(@intCast(y))[3..11], 20);
    try std.testing.expect(try shaft(a, src, box) == null);
}
