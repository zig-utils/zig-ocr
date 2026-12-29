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
    kind: union(enum) { oval, closed, stem, initial: ?u8, leading: u8, stop, bar, capital: Capital, point: struct { skip: usize, equal_margins: bool = false } } = .oval,
    outline: ?Core = null,

    // Keep the entire ink group on one horizontal grid. Both
    // margins scale with the measured line height, independent of the
    // source crop's paper. Keep the original box for span projection.
    pub fn letterContext(self: View) View {
        const h = self.image.height;
        var result = self;
        if (result.kind == .capital) result.kind.capital.equal_margins = true;
        result.margins = .{ (h + 5) / 10, (3 * h + 5) / 10 };
        return result;
    }

    pub fn letterPitch(self: View, a: std.mem.Allocator, tenths: u32) !View {
        var result = self.letterContext();
        result.image = try self.image.resizeLanczos3(a, (tenths * self.image.width + 5) / 10, self.image.height);
        return result;
    }

    // A leading point has no previous digit to anchor the horizontal
    // margin. Compare equal paper on all four sides while keeping the
    // mark and the digits on one shared grid.
    pub fn pointContext(self: View) View {
        const h = self.image.height;
        var result = self;
        result.kind.point.equal_margins = true;
        const margin = (h + 2) / 5;
        result.margins = .{ margin, @max(margin + 1, (3 * h + 5) / 10) };
        return result;
    }

    // A narrow point can collapse into a single horizontal sample
    // during baseline normalization. On the signed grid, an over-wide
    // point instead resembles a short dash.
    pub fn pointPitch(self: View, a: std.mem.Allocator, signed: bool) !?View {
        var result = self;
        const img = self.image;
        const width = if (signed) (4 * img.width + 2) / 5 else (6 * img.width + 2) / 5;
        if (width > Image.max_image_dim or width == img.width) return null;
        result.image = try img.resizeLanczos3(a, width, img.height);
        result.kind.point.equal_margins = true;
        return result;
    }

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

pub fn leadingPoint(a: std.mem.Allocator, src: GrayImage, box: BBox, text: []const u8) !?View {
    const point = @import("figures.zig").leadingPoint(src, text) orelse return null;
    const b = point.bounds;
    const width = b.end - b.start;
    const h = point.height;
    return .{
        .image = try src.crop(a, b.start, b.top, width, b.height()),
        .box = project(src.width, b.start, width, box),
        .margins = .{ (h + 5) / 10, @max((h + 5) / 10 + 1, (2 * h + 5) / 10) },
        .paper = point.paper,
        .kind = .{ .point = .{ .skip = point.skip } },
    };
}

// A detached stop anchors the baseline of an isolated initial. A tall
// crop can shrink the body to x-height or merge its strokes. Measure the
// complete pair, keeping the original separation and antialiasing.
const Pair = struct { body: Core, end: u32, height: u32 };

fn initialPair(src: GrayImage, measured: bool) ?Pair {
    if (src.height < 8 or src.height > max_height or src.width > 3 * src.height) return null;
    var runs = Runs.init(src) orelse return null;
    const body = runs.next() orelse return null;
    const dot = runs.next() orelse return null;
    const h = body.height();
    const w = body.end - body.start;
    // With an independent body measurement, allow wide capitals and
    // round the maximum stop height out to the next source pixel.
    const valid_size = if (measured) h >= 7 and 2 * w <= 3 * h and dot.height() <= (h + 2) / 3 else h >= 8 and w <= h and 3 * dot.height() <= h;
    if (runs.next() != null or !valid_size or w < 3 or dot.start - body.end > h or
        2 * (dot.end - dot.start) > h or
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
    return .{ .body = Core.fromRun(runs, body), .end = dot.end, .height = @max(dot.bottom, body.bottom) - body.top };
}

pub fn initial(a: std.mem.Allocator, src: GrayImage, box: BBox) !?View {
    const pair = initialPair(src, false) orelse return null;
    return try pairView(a, src, box, pair);
}

fn pairView(a: std.mem.Allocator, src: GrayImage, box: BBox, pair: Pair) !View {
    const body = pair.body;
    const width = pair.end - body.x;
    return .{
        .image = try src.crop(a, body.x, body.y, width, pair.height),
        .box = project(src.width, body.x, width, box),
        .paper = body.paper,
        .margins = .{ 0, (body.h + 4) / 8 },
        .kind = .{ .initial = null },
    };
}

// The upper stem of a hooked initial needs several rows on the
// same axis. An open left side alone also fits a three. Its two
// bowls shift the axis at the waist. At the foot, require a return
// stroke or a broad base extending through the bottom two rows.
fn hooked(core: Core) bool {
    const w = core.w;
    const h = core.h;
    const upper = (2 * h + 1) / 3;
    var aligned = false;
    for (w / 2..w) |x| {
        for (0..upper) |y| {
            if (2 * core.ink(@intCast(x), @intCast(y)) <= core.range) break;
        } else aligned = true;
    }
    if (!aligned) return false;
    var foot: u32 = 0;
    for (h / 4..h) |y| {
        var occupied = false;
        for (0..w / 2) |x| {
            if (2 * core.ink(@intCast(x), @intCast(y)) <= core.range) continue;
            if (2 * y <= h) return false;
            if (x < w / 3) occupied = true;
        }
        foot += @intFromBool(occupied);
    }
    return foot >= 2;
}

// Check the opposite openings of the two curves. A vertical
// currency stroke closes at least one of the central channels.
fn doubleCurve(core: Core) bool {
    const w = core.w;
    const h = core.h;
    for ([_]bool{ false, true }) |turn| {
        var open = false;
        for (h / 5..h / 2) |row| {
            const y: u32 = @intCast(if (turn) h - 1 - row else row);
            var edge: u32 = 0;
            var center: u32 = 0;
            for (0..w - (w + 1) / 3) |col| {
                const v = core.ink(@intCast(if (turn) w - 1 - col else col), y);
                if (col < (w + 1) / 3) edge = @max(v, edge) else center = @max(v, center);
            }
            if (2 * edge > core.range and 2 * center < core.range) open = true;
        }
        if (!open) return false;
    }
    return true;
}

fn openCenter(round: Core) bool {
    var center: u32 = 0;
    for (round.h / 3..round.h - round.h / 3) |y| {
        for (round.w / 3..round.w - round.w / 3) |x| center += round.ink(@intCast(x), @intCast(y));
    }
    return 3 * center < round.range * (round.w - 2 * (round.w / 3)) * (round.h - 2 * (round.h / 3));
}

// A light center alone fits c, u and n. Look for rim support
// across the center third of all four sides, including faded edges.
fn bowl(b: Core) bool {
    if (!openCenter(b)) return false;
    var left: u32 = 0;
    var right: u32 = 0;
    var top: u32 = 0;
    var bottom: u32 = 0;
    for (b.h / 3..b.h - b.h / 3) |row| {
        const y: u32 = @intCast(row);
        for (0..b.w / 3) |col| {
            const x: u32 = @intCast(col);
            left = @max(left, b.ink(x, y));
            right = @max(right, b.ink(b.w - 1 - x, y));
        }
    }
    for (b.w / 3..b.w - b.w / 3) |col| {
        const x: u32 = @intCast(col);
        for (0..b.h / 3) |row| {
            const y: u32 = @intCast(row);
            top = @max(top, b.ink(x, y));
            bottom = @max(bottom, b.ink(x, b.h - 1 - y));
        }
    }
    return 3 * @min(left, right, top, bottom) >= b.range;
}

// A G opens above a right-hand spur. A six joins its bowl back
// to the left stem instead. Look for paper between stem and spur.
fn rightSpur(b: Core) bool {
    if (3 * b.w < 2 * b.h) return false;
    var opening = false;
    for (b.h / 4..2 * b.h / 3) |row| {
        const y: u32 = @intCast(row);
        var left: u32 = 0;
        var right: u32 = 0;
        for (0..b.w / 3) |col| {
            const x: u32 = @intCast(col);
            left = @max(left, b.ink(x, y));
            right = @max(right, b.ink(b.w - 1 - x, y));
        }
        if (2 * left <= b.range) continue;
        if (2 * right <= b.range) {
            opening = true;
        } else if (opening and 2 * b.ink(b.w / 3, y) < b.range and 2 * b.ink((b.w + 1) / 2, y) > b.range) return true;
    }
    return false;
}

// Normalize pitch after removing paper, so a large side bearing
// cannot set the sample spacing for the hook or the open channels.
pub fn measuredInitial(a: std.mem.Allocator, src: GrayImage, box: BBox, symbol: u8) !?View {
    if (std.ascii.isUpper(symbol)) return null;
    const pair = initialPair(src, true) orelse return null;
    const b = pair.body;
    if (b.w < 4 or 2 * b.w < b.h) return null;
    const target: u8 = if (std.ascii.isLower(symbol))
        std.ascii.toUpper(symbol)
    else if (std.ascii.isDigit(symbol) and hooked(b))
        'J'
    else if (symbol == '$' and doubleCurve(b))
        'S'
    else if (symbol == '0' and 4 * b.w >= 3 * b.h and bowl(b))
        'O'
    else if (symbol == '6' and rightSpur(b))
        'G'
    else
        return null;
    var view = try pairView(a, src, box, pair);
    view.kind.initial = target;
    return view;
}

pub const Initial = enum {
    hook,
    curve,

    pub fn measure(src: GrayImage, text: []const u8) ?Initial {
        if (text.len != 2 or text[1] != '.' or std.ascii.isAlphabetic(text[0])) return null;
        const pair = initialPair(src, false) orelse return null;
        const body = pair.body;
        if (body.w < 4 or 2 * body.w < body.h) return null;
        if (hooked(body)) return .hook;
        if (doubleCurve(body)) return .curve;
        return null;
    }

    pub fn widths(self: Initial, w: u32) [2]u32 {
        return switch (self) {
            .hook => .{ (7 * w + 5) / 10, (4 * w + 2) / 5 },
            .curve => .{ (6 * w + 2) / 5, (7 * w + 2) / 5 },
        };
    }

    pub fn confirms(self: Initial, codec: @import("../model/codec.zig").Codec, before: @import("ctc.zig").DecodedSequence, after: @import("ctc.zig").DecodedSequence) bool {
        if (before.spans.len != 2 or after.spans.len != 2 or after.confidence < 70) return false;
        const period = before.spans[1];
        return std.mem.eql(u8, period.text(codec), ".") and period.mapping == after.spans[1].mapping and period.label == after.spans[1].label and
            std.mem.eql(u8, after.spans[0].text(codec), if (self == .hook) "J" else "S");
    }
};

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
    const core = Core{ .src = src, .x = left, .y = top, .w = w, .h = h, .paper = paper, .dark = paper == hi, .range = range };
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

fn slashedCore(grid: Runs, comptime next: anytype) ?Core {
    var runs = grid;
    const run = next(&runs) orelse return null;
    if (next(&runs) != null) return null;
    const core = Core.fromRun(grid, run);
    return if (core.closedSlash()) core else null;
}

// A diagonal joining the two rims can survive half-turn averaging.
// Resolve the shared outline on a narrower grid, preserving its box.
pub fn closedOval(a: std.mem.Allocator, src: GrayImage, box: BBox) !?View {
    if (src.height < 8 or src.height > max_height or src.width > 2 * src.height) return null;
    const grid = Runs.init(src) orelse return null;
    const core = slashedCore(grid, Runs.nextOutline) orelse slashedCore(grid, Runs.nextFringe) orelse return null;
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
    const core = Core{ .src = src, .x = 0, .y = 0, .w = 12, .h = 16, .paper = 240, .dark = true, .range = 200 };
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

test "initial pitch needs an uninterrupted hook or two open curves beside a stop" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 14, 12, 240);
    defer src.deinit(a);
    for (1..10) |y| @memset(src.rowMut(@intCast(y))[5..7], 10);
    for (7..10) |y| @memset(src.rowMut(@intCast(y))[1..3], 10);
    for (9..11) |y| @memset(src.rowMut(@intCast(y))[2..6], 10);
    for (9..11) |y| @memset(src.rowMut(@intCast(y))[10..12], 10);
    for (0..2) |_| {
        try std.testing.expect(Initial.measure(src, "3.") == .hook);
        try std.testing.expect(Initial.measure(src, "3,") == null);
        try std.testing.expect(Initial.measure(src, "I.") == null);
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    @memset(src.rowMut(1)[1..7], 10);
    @memset(src.rowMut(5)[2..7], 10);
    try std.testing.expect(Initial.measure(src, "3.") == null);
    for (2..5) |y| {
        @memset(src.rowMut(@intCast(y))[5..7], 240);
        @memset(src.rowMut(@intCast(y))[1..3], 10);
    }
    try std.testing.expect(Initial.measure(src, "$.") == .curve);
    const box = BBox{ .x = 0, .y = 0, .w = 14, .h = 12 };
    const curve = (try measuredInitial(a, src, box, '$')).?;
    defer curve.image.deinit(a);
    try std.testing.expectEqual(@as(?u8, 'S'), curve.kind.initial);
    const native = curve.letterContext();
    try std.testing.expectEqual(curve.image.pixels.ptr, native.image.pixels.ptr);
    try std.testing.expectEqual([2]u32{ 1, 3 }, native.margins);
    const pitched = try curve.letterPitch(a, 14);
    defer pitched.image.deinit(a);
    try std.testing.expectEqual(curve.box, pitched.box);
    try std.testing.expectEqual(@as(u32, 15), pitched.image.width);
    try std.testing.expect(try measuredInitial(a, src, box, '2') == null);
    for (0..12) |y| src.set(4, @intCast(y), 10);
    try std.testing.expect(Initial.measure(src, "$.") == null);
    try std.testing.expect(try measuredInitial(a, src, box, '$') == null);
}

test "initial resampling retains the entire detached period mapping" {
    const ctc = @import("ctc.zig");
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromMappings(a, &.{
        .{ .text = "3", .ids = &.{ 1, 2 } }, .{ .text = "J", .ids = &.{ 1, 3 } },
        .{ .text = ".", .ids = &.{ 4, 2 } }, .{ .text = ",", .ids = &.{ 4, 3 } },
    }, 5, .nfc, .kraken);
    defer codec.deinit(a);
    const first = ctc.CharSpan{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 1, .prob = 1 };
    var prior = [_]ctc.CharSpan{ first, .{ .label = 4, .mapping = 2, .start_t = 3, .end_t = 4, .prob = 1 } };
    var next = prior;
    next[0].mapping = 1;
    var x = "3.".*;
    var y = "J.".*;
    const before = ctc.DecodedSequence{ .text = &x, .spans = &prior, .confidence = 95, .entropy = 0.03 };
    const after = ctc.DecodedSequence{ .text = &y, .spans = &next, .confidence = 90, .entropy = 0.05 };
    try std.testing.expect(Initial.hook.confirms(codec, before, after));
    try std.testing.expect(!Initial.curve.confirms(codec, before, after));
    next[1].mapping = 3;
    try std.testing.expect(!Initial.hook.confirms(codec, before, after));
}

// A tittle can touch the shaft after downsampling. Require a dip
// in row weight between the dot and the neighboring x-height.
fn dottedStem(b: Core, height: u32) bool {
    if (b.h < height + 2 or b.h > 2 * height or 3 * b.w > 2 * b.h) return false;
    var peak: u32 = 0;
    var valley: u32 = std.math.maxInt(u32);
    for (0..b.h - height + 2) |y| {
        var weight: u32 = 0;
        for (0..b.w) |x| weight += b.ink(@intCast(x), @intCast(y));
        if (y < b.h - height) peak = @max(peak, weight);
        if (y > 0 and y <= b.h - height and weight < valley and weight < peak) valley = weight;
        if (y >= b.h - height and 4 * @as(u64, valley) < 3 * @as(u64, @min(peak, weight))) return true;
    }
    return false;
}

// A single decoded letter can cover two advances. Re-establish
// the common baseline before sampling the entire pair together.
pub fn leadingLetter(a: std.mem.Allocator, src: GrayImage, box: BBox) !?View {
    if (src.height < 6 or src.height > max_height or src.width > 4 * src.height) return null;
    var runs = Runs.init(src) orelse return null;
    var first = runs.next() orelse return null;
    const second = runs.next() orelse return null;
    if (runs.next() != null or second.height() < 6 or second.end - second.start < 3 or
        @abs(@as(i64, first.bottom) - second.bottom) > 1 or
        2 * (second.start - first.end) > second.height()) return null;
    const b = Core.fromRun(runs, first);
    if (b.w < 3 or b.h < 5 or 2 * b.h < second.height()) return null;
    const letter: u8 = if (dottedStem(b, second.height()))
        'i'
    else if (b.h <= second.height() + 1 and 3 * b.w >= 2 * b.h and 4 * b.w <= 5 * b.h and bowl(b))
        'o'
    else
        return null;
    first.add(second);
    const w = first.end - first.start;
    const h = first.height();
    return .{
        .kind = .{ .leading = letter },
        .image = try src.crop(a, first.start, first.top, w, h),
        .box = project(src.width, first.start, w, box),
        .margins = .{ (h + 5) / 10, (3 * h + 5) / 10 },
        .paper = runs.paper,
    };
}

const Capital = struct {
    index: usize,
    companion: ?u8 = null,
    equal_margins: bool = false,
};

// A broad head alone also fits a lowercase r. Check where its
// shaft continues below the middle arm, above any bottom serif.
fn companionShape(cap: Core) ?u8 {
    if (cap.h < 6 or 2 * cap.w < cap.h) return null;
    var left = cap.w;
    var right: u32 = 0;
    for (3 * cap.h / 5..cap.h - @max(1, cap.h / 5)) |y| {
        for (0..cap.w) |x| {
            if (2 * cap.ink(@intCast(x), @intCast(y)) <= cap.range) continue;
            left = @min(left, @as(u32, @intCast(x)));
            right = @max(right, @as(u32, @intCast(x + 1)));
        }
    }
    if (left >= right) return null;
    if (4 * left >= cap.w and 4 * right <= 3 * cap.w + 1) return 'T';
    if (3 * left >= cap.w) return null;
    var arm = false;
    for (cap.h / 3..3 * cap.h / 5) |y| {
        if (2 * cap.ink(cap.w / 2, @intCast(y)) > cap.range) arm = true;
    }
    if (4 * right > 3 * cap.w) return if (arm) 'R' else null;
    return if (arm) 'F' else 'C';
}

// A round letter has no stem of its own to establish cap height.
// In a short pair, use a neighboring capital with a broad upper
// stroke and check the shared baseline before normalizing margins.
pub fn capitals(a: std.mem.Allocator, src: GrayImage, box: BBox, text: []const u8) !?View {
    if (src.height < 6 or src.height > 24 or src.width > 5 * src.height or
        (text.len != 2 and !(text.len == 3 and (text[2] == '.' or text[2] == ':')))) return null;
    const index: usize = if (text[0] == 'o' or text[0] == '0') 0 else 1;
    if (text[index] != 'o' and text[index] != '0') return null;
    const known = std.ascii.isUpper(text[1 - index]);
    if (!known and (text[index] != 'o' or !std.ascii.isLower(text[1 - index]))) return null;
    var runs = Runs.init(src) orelse return null;
    const pair = [_]@import("projection.zig").Bounds{ runs.next() orelse return null, runs.next() orelse return null };
    const round = Core.fromRun(runs, pair[index]);
    const cap = Core.fromRun(runs, pair[1 - index]);
    if (round.h < 6 or cap.h < 5 or 5 * round.w < 3 * round.h or 4 * round.w > 5 * round.h or
        cap.w < 3 or 2 * cap.w > 3 * cap.h or @abs(@as(i64, cap.y) - round.y) > 1 or
        @abs(@as(i64, cap.y + cap.h) - (round.y + round.h)) > 1) return null;
    // A short numeral pair can look like an abbreviation. A thin
    // companion or a narrow zero cannot establish capital lettering.
    if (text[index] == '0' and (4 * round.w < 3 * round.h or 2 * cap.w < cap.h or round.y != cap.y)) return null;
    var left = cap.w;
    var right: u32 = 0;
    for (0..@max(2, cap.h / 4)) |y| {
        for (0..cap.w) |x| {
            if (2 * cap.ink(@intCast(x), @intCast(y)) <= cap.range) continue;
            left = @min(left, @as(u32, @intCast(x)));
            right = @max(right, @as(u32, @intCast(x + 1)));
        }
    }
    if (3 * (right -| left) < 2 * cap.w) return null;
    var capital = Capital{ .index = index };
    if (!known) {
        // Both readings would change. Require an independently
        // recognizable companion and a closed bowl. A one-pixel
        // overshoot at either edge is common in rounded capitals.
        if (round.h < 7 or cap.h > round.h + 1 or !bowl(round)) return null;
        capital.companion = companionShape(cap) orelse return null;
    } else if (!openCenter(round)) return null;
    var bounds = pair[0];
    bounds.add(pair[1]);
    if (text.len == 3) {
        const mark = runs.next() orelse return null;
        if (2 * (mark.end - mark.start) > bounds.height() or mark.top + 1 < bounds.top or mark.bottom > bounds.bottom + 1) return null;
        bounds.add(mark);
    }
    if (runs.next() != null) return null;
    const width = bounds.end - bounds.start;
    return .{
        .kind = .{ .capital = capital },
        .image = try src.crop(a, bounds.start, bounds.top, width, bounds.height()),
        .box = project(src.width, bounds.start, width, box),
        .margins = .{ 0, (bounds.height() + 5) / 10 },
        .paper = runs.paper,
    };
}

pub fn confirmsCapital(capital: Capital, codec: @import("../model/codec.zig").Codec, before: @import("ctc.zig").DecodedSequence, after: @import("ctc.zig").DecodedSequence) bool {
    const index = capital.index;
    if (before.spans.len != before.text.len or index >= before.spans.len or after.spans.len != before.spans.len or after.confidence < 80) return false;
    for (before.spans, after.spans, 0..) |old, new, i| {
        if (!std.mem.eql(u8, old.text(codec), before.text[i..][0..1])) return false;
        if (i == index) {
            if (new.prob < 0.85 or !std.mem.eql(u8, new.text(codec), "O")) return false;
        } else if (i == 1 - index and capital.companion != null) {
            const text = new.text(codec);
            if (new.prob < 0.85 or text.len != 1 or text[0] != capital.companion.?) return false;
        } else if (old.label != new.label or old.mapping != new.mapping) return false;
    }
    return true;
}

test "round capitals share a cap line with a broad companion" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 24, 14, 240);
    defer src.deinit(a);
    for (2..12) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[5..7], 20);
        row[13] = 20;
        row[20] = 20;
    }
    @memset(src.rowMut(2)[2..10], 20);
    @memset(src.rowMut(2)[13..21], 20);
    @memset(src.rowMut(11)[13..21], 20);
    const box = BBox{ .x = 10, .y = 5, .w = 48, .h = 28 };
    for (0..2) |_| {
        const view = (try capitals(a, src, box, "To")).?;
        defer view.image.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), view.kind.capital.index);
        try std.testing.expectEqual(@as(u32, 14), view.box.x);
        try std.testing.expectEqual(@as(u32, 38), view.box.w);
        const pair = (try capitals(a, src, box, "ro")).?;
        defer pair.image.deinit(a);
        try std.testing.expectEqual(@as(?u8, 'T'), pair.kind.capital.companion);
        try std.testing.expect(try capitals(a, src, box, "10") == null);
        try std.testing.expect(try capitals(a, src, box, "To.") == null);
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    @memset(src.rowMut(2)[13..21], 240);
    @memset(src.rowMut(3)[13..21], 20);
    @memset(src.rowMut(11)[13..21], 240);
    @memset(src.rowMut(10)[13..21], 20);
    try std.testing.expect(try capitals(a, src, box, "ro") == null);
    @memset(src.rowMut(11)[13..21], 20);
    @memset(src.rowMut(10)[14..20], 240);
    @memset(src.rowMut(3)[13..21], 240);
    @memset(src.rowMut(4)[13..21], 20);
    try std.testing.expect(try capitals(a, src, box, "To") == null);
    try std.testing.expect(try capitals(a, src, box, "ro") == null);
    @memset(src.rowMut(2)[13..21], 20);
    @memset(src.rowMut(2)[2..10], 240);
    @memset(src.rowMut(2)[5..7], 20);
    @memset(src.rowMut(11)[2..10], 20);
    try std.testing.expect(try capitals(a, src, box, "L0") == null);
}

test "point context and digit pitch preserve the original field extent" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 27, 17, 220);
    defer img.deinit(a);
    for (3..13) |y| {
        @memset(img.rowMut(@intCast(y))[8..12], 30);
        @memset(img.rowMut(@intCast(y))[15..20], 30);
    }
    for (11..13) |y| @memset(img.rowMut(@intCast(y))[2..5], 30);
    @memset(img.rowMut(15), 30);
    const box = BBox{ .x = 10, .y = 5, .w = 27, .h = 17 };
    const view = (try leadingPoint(a, img, box, "283")).?;
    defer view.image.deinit(a);
    const context = view.pointContext();
    try std.testing.expectEqual([2]u32{ 2, 3 }, context.margins);
    try std.testing.expectEqual(@as(usize, 1), context.kind.point.skip);
    try std.testing.expectEqual(@as(u32, 12), context.box.x);
    try std.testing.expectEqual(@as(u32, 18), context.box.w);
    for ([_]bool{ false, true }) |signed| {
        const sample = (try view.pointPitch(a, signed)).?;
        defer sample.image.deinit(a);
        try std.testing.expectEqual(signed, sample.image.width < view.image.width);
        try std.testing.expectEqual(context.box, sample.box);
        try std.testing.expectEqual(context.kind.point, sample.kind.point);
    }
}

test "an initial spur needs paper between the stem and the right crossbar" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 16, 12, 240);
    defer src.deinit(a);
    for (1..11) |y| @memset(src.rowMut(@intCast(y))[1..3], 20);
    for (6..11) |y| @memset(src.rowMut(@intCast(y))[8..10], 20);
    @memset(src.rowMut(1)[2..9], 20);
    @memset(src.rowMut(6)[6..10], 20);
    @memset(src.rowMut(10)[2..9], 20);
    @memset(src.rowMut(10)[12..14], 20);
    const box = BBox{ .x = 0, .y = 0, .w = 16, .h = 12 };
    const view = (try measuredInitial(a, src, box, '6')).?;
    defer view.image.deinit(a);
    try std.testing.expectEqual(@as(?u8, 'G'), view.kind.initial);
    @memset(src.rowMut(6)[3..6], 20);
    try std.testing.expect(try measuredInitial(a, src, box, '6') == null);
}

test "both letters in a remeasured pair must match their full codec entries" {
    const ctc = @import("ctc.zig");
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromMappings(a, &.{
        .{ .text = "r", .ids = &.{ 1, 2 } }, .{ .text = "T", .ids = &.{ 1, 3 } },
        .{ .text = "o", .ids = &.{ 4, 2 } }, .{ .text = "O", .ids = &.{ 4, 3 } },
        .{ .text = "F", .ids = &.{ 1, 4 } },
    }, 5, .nfc, .kraken);
    defer codec.deinit(a);
    var prior = [_]ctc.CharSpan{
        .{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 1, .prob = 1 },
        .{ .label = 4, .mapping = 2, .start_t = 3, .end_t = 4, .prob = 1 },
    };
    var next = prior;
    next[0].mapping = 1;
    next[1].mapping = 3;
    var x = "ro".*;
    var y = "TO".*;
    const before = ctc.DecodedSequence{ .text = &x, .spans = &prior, .confidence = 95, .entropy = 0.03 };
    const after = ctc.DecodedSequence{ .text = &y, .spans = &next, .confidence = 90, .entropy = 0.05 };
    const pair = Capital{ .index = 1, .companion = 'T' };
    try std.testing.expect(confirmsCapital(pair, codec, before, after));
    try std.testing.expect(!confirmsCapital(.{ .index = 1 }, codec, before, after));
    next[0].mapping = 4;
    try std.testing.expect(!confirmsCapital(pair, codec, before, after));
}

test "an omitted leading letter needs a separate bowl or tittle on the shared baseline" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 18, 14, 240);
    defer src.deinit(a);
    const box = BBox{ .x = 2, .y = 0, .w = 36, .h = 28 };
    for (4..12) |y| {
        const row = src.rowMut(@intCast(y));
        row[2] = 10;
        row[7] = 10;
        @memset(row[10..15], 10);
    }
    @memset(src.rowMut(4)[2..8], 10);
    @memset(src.rowMut(11)[2..8], 10);
    const oval = (try leadingLetter(a, src, box)).?;
    defer oval.image.deinit(a);
    try std.testing.expectEqual(@as(u8, 'o'), oval.kind.leading);
    try std.testing.expectEqual(@as(u32, 6), oval.box.x);
    try std.testing.expectEqual(@as(u32, 26), oval.box.w);
    for (5..11) |y| src.set(7, @intCast(y), 240);
    try std.testing.expect(try leadingLetter(a, src, box) == null);
    for (1..12) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[2..8], 240);
        @memset(row[3..6], 10);
    }
    try std.testing.expect(try leadingLetter(a, src, box) == null);
    @memset(src.rowMut(3)[3..6], 240);
    const dotted = (try leadingLetter(a, src, box)).?;
    defer dotted.image.deinit(a);
    try std.testing.expectEqual(@as(u8, 'i'), dotted.kind.leading);
}
