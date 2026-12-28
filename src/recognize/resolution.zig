//! Spatial sampling of grayscale lines whose ink edges occupy very few
//! source pixels. All bounds are in source rows, including detached marks.
const std = @import("std");
const Image = @import("../image/Image.zig");
const GrayImage = Image.GrayImage;
const line_band = @import("line_band.zig");
const BBox = @import("../segment/types.zig").BBox;

pub const Views = [2]line_band.Band;

fn paperLevel(src: GrayImage) ?u8 {
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    if (hi - lo < 32) return null;
    var sum: u64 = 0;
    for (src.pixels) |v| sum += v;
    const mid = (@as(u64, lo) + hi) * src.pixels.len;
    if (2 * sum == mid) return null;
    return if (2 * sum > mid) hi else lo;
}

// At high enlargement an antialiased edge can close a counter or join
// adjacent stems. Measure the core separately from the half-coverage
// contour in the original scan, before any enlargement or contrast lift.
pub const Coverage = enum(u8) { half = 4, midpoint = 5, core = 6 };

pub fn contour(a: std.mem.Allocator, src: GrayImage, level: Coverage) !?GrayImage {
    const paper = paperLevel(src) orelse return null;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    const threshold = @as(u16, hi - lo) * @backingInt(level);
    const dst = try GrayImage.init(a, src.width, src.height);
    for (src.pixels, dst.pixels) |v, *pixel| {
        pixel.* = if (8 * @abs(@as(i16, paper) - v) >= threshold) 0 else 255;
    }
    return dst;
}

test "core, midpoint and half-coverage measurements use the observed range in both polarities" {
    const a = std.testing.allocator;
    const src = try GrayImage.initFill(a, 5, 3, 224);
    defer src.deinit(a);
    @memcpy(src.pixels[0..5], &[_]u8{ 24, 74, 75, 124, 125 });
    @memcpy(src.pixels[5..10], &[_]u8{ 98, 99, 100, 101, 102 });
    for (0..2) |_| {
        const core = (try contour(a, src, .core)).?;
        defer core.deinit(a);
        const half = (try contour(a, src, .half)).?;
        defer half.deinit(a);
        const mid = (try contour(a, src, .midpoint)).?;
        defer mid.deinit(a);
        try std.testing.expectEqualSlices(u8, &.{ 0, 0, 255, 255, 255 }, mid.row(1));
        try std.testing.expectEqualSlices(u8, &.{ 0, 0, 255, 255, 255 }, core.row(0));
        try std.testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0, 255 }, half.row(0));
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    @memset(src.pixels, 128);
    try std.testing.expect(try contour(a, src, .core) == null);
}

// A flat stroke has no measurable text body. Enlarging its thickness
// to a letter height can turn its antialiasing into full-size stems.
// Use the horizontal extent of a single connected core to sample a
// stroke spanning a quarter to a third of the normalized line height.
fn strokeViews(a: std.mem.Allocator, band: line_band.Band, core: line_band.Ink, range: u8) !?Views {
    const img = band.image;
    var left = img.width;
    var right: u32 = 0;
    for (0..img.width) |x| {
        const col: u32 = @intCast(x);
        for (core.top..core.end) |y| {
            if (2 * @abs(@as(i16, core.paper) - img.row(@intCast(y))[col]) < range) continue;
            if (right != 0 and right != col) return null;
            left = @min(left, col);
            right = col + 1;
            break;
        }
    }
    const width = right -| left;
    if (width < 2 * (core.end - core.top) or width > 2 * img.height or 3 * width <= img.height) return null;
    _ = Image.validateDimensions(img.width, 4 * width) catch return null;
    var views: Views = undefined;
    var filled: usize = 0;
    errdefer for (views[0..filled]) |v| v.image.deinit(a);
    // Keep the original sampling phase when the stroke is already
    // centered to within one source row (the uncertainty of the
    // half-contrast edges). Otherwise center on the stroke, keeping
    // the entire original rectangle.
    const below = img.height - core.end;
    const imbalance = @max(core.top, below) - @min(core.top, below);
    for (&views, [_]u32{ 3, 4 }) |*view, ratio| {
        const extra = ratio * width - img.height;
        const above = if (imbalance <= 2)
            extra / 2
        else
            @min(extra, ((extra + below) -| core.top) / 2);
        view.* = .{
            .image = try img.pad(a, 0, above, 0, extra - above, core.paper),
            .box = band.box,
        };
        filled += 1;
    }
    return views;
}

// At fivefold enlargement one source row spans several network samples.
// Measure the outer antialiased edges, not just the solid cores of stems.
// Compare a one-row paper border with one additional row of uncertainty.
pub fn baseline(a: std.mem.Allocator, src: GrayImage, box: BBox, target: usize) !?Views {
    if (src.height < 4 or src.width < 3 or 5 * src.height > target) return null;
    const band = line_band.center(src, box);
    const img = band.image;
    const lo, const hi = std.mem.minMax(u8, img.pixels);
    const paper = paperLevel(img) orelse return null;
    const tolerance = (hi - lo) / 16;
    var core_top = img.height;
    var core_end: u32 = 0;
    var top = img.height;
    var end: u32 = 0;
    for (0..img.height) |y| {
        const row: u32 = @intCast(y);
        for (img.row(row)) |v| {
            const ink_level = @abs(@as(i16, paper) - v);
            if (ink_level <= tolerance) continue;
            top = @min(top, row);
            end = row + 1;
            if (2 * ink_level >= hi - lo) {
                core_top = @min(core_top, row);
                core_end = row + 1;
                break;
            }
        }
    }
    // For a real text body include detached faint ink in the crop.
    if (core_end -| core_top < 3) {
        if (core_end <= core_top) return null;
        return strokeViews(a, band, .{ .top = core_top, .end = core_end, .paper = paper }, hi - lo);
    }
    const ink: line_band.Ink = .{ .top = top, .end = end, .paper = paper };
    return .{
        try ink.withMargin(a, img, band.box, 1) orelse band,
        try ink.withMargin(a, img, band.box, 2) orelse band,
    };
}

test "antialiasing does not promote a two-row stroke to a text body" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var src = try GrayImage.initFill(a, 10, 11, 255);
    defer src.deinit(a);
    for (4..6) |y| @memset(src.rowMut(@intCast(y))[2..8], 0);
    @memset(src.rowMut(6)[2..8], 218);
    const box: BBox = .{ .x = 0, .y = 0, .w = 10, .h = 11 };
    for (0..2) |_| {
        const views = (try baseline(a, src, box, 120)).?;
        for (views, [_]u32{ 18, 24 }) |view, height| {
            try std.testing.expectEqual(height, view.image.height);
            try std.testing.expectEqual(box, view.box);
            try std.testing.expectEqualSlices(u8, src.row(4), view.image.row(4 + (height - 11) / 2));
            try std.testing.expectEqual(src.row(0)[0], view.image.row(0)[0]);
        }
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    for (4..6) |y| src.rowMut(@intCast(y))[5] = 255;
    try std.testing.expect(try baseline(a, src, box, 120) == null);
}

test "stroke padding balances asymmetric paper without clipping the source" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 12, 10, 255);
    defer src.deinit(a);
    const box: BBox = .{ .x = 1, .y = 3, .w = 12, .h = 10 };
    for ([_]u32{ 1, 7 }) |y| {
        @memset(src.pixels, 255);
        @memset(src.rowMut(y)[3..9], 0);
        @memset(src.rowMut(y + 1)[3..9], 0);
        const views = (try baseline(a, src, box, 100)).?;
        for (views) |view| {
            defer view.image.deinit(a);
            const mid = view.image.height / 2;
            const offset = (mid - 1 - y) * src.width;
            try std.testing.expectEqualSlices(u8, src.pixels, view.image.pixels[offset..][0..src.pixels.len]);
            try std.testing.expectEqual(box, view.box);
        }
    }
}

test "enlarged baseline keeps detached gray marks and maps only physical rows" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var src = try GrayImage.initFill(a, 15, 10, 255);
    src.rowMut(0)[5] = 231;
    for (2..6) |y| @memset(src.rowMut(@intCast(y))[3..8], 0);
    const box: BBox = .{ .x = 7, .y = 11, .w = 30, .h = 20 };
    try std.testing.expect(try baseline(a, src, box, 49) == null);
    for ([_]u8{ 231, 24 }) |mark| {
        const views = (try baseline(a, src, box, 50)).?;
        for (views, 1..) |view, m| {
            try std.testing.expectEqual(6 + 2 * m, view.image.height);
            try std.testing.expectEqual(mark, view.image.row(@intCast(m))[5]);
            try std.testing.expectEqual(2 * (6 + m), view.box.h);
            try std.testing.expectEqual(box.y, view.box.y);
            try std.testing.expectEqual(box.w, view.box.w);
        }
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
}

// A fractional edge can move by a full source row when measured on the
// original grid. Locate it at half-pixel resolution before Tesseract's
// integer crop and contrast scans. The second view keeps extra paper
// above and below the ink, reducing the projected pitch to about 3/4.
// No synthetic row ever participates in the page coordinate transform.
pub fn signed(a: std.mem.Allocator, src: GrayImage, box: BBox, target: usize) !?Views {
    if (src.height < 4 or src.width < 3 or 7 * src.height > 10 * target) return null;
    const margin = (src.height + 3) / 6;
    _ = Image.validateDimensions(2 * src.width, 2 * (src.height + 2 * margin)) catch return null;
    const paper = paperLevel(src) orelse return null;
    const padded = try src.pad(a, 0, margin, 0, margin, paper);
    errdefer padded.deinit(a);
    // For reductions, compare the native paper border with its finer
    // sampling. Below the linear interpolation range both views would
    // integrate the same areas, so the height check excludes them.
    const fine = if (src.height > target) padded else try src.resizeLanczos3(a, 2 * src.width, 2 * src.height);
    errdefer if (src.height <= target) fine.deinit(a);
    const extended = try padded.resizeLanczos3(a, 2 * padded.width, 2 * padded.height);
    if (src.height <= target) padded.deinit(a);
    return .{
        .{ .image = fine, .box = box },
        .{ .image = extended, .box = box },
    };
}

test "half-pixel measurements preserve polarity and source coordinates" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var src = try GrayImage.initFill(a, 20, 12, 255);
    const box: BBox = .{ .x = 14, .y = 10, .w = 31, .h = 20 };
    try std.testing.expect(try signed(a, src, box, 36) == null);
    for (1..11) |y| @memset(src.rowMut(@intCast(y))[4..8], 12);
    try std.testing.expect(try signed(a, src, box, 8) == null);
    const reduced = (try signed(a, src, box, 11)).?;
    try std.testing.expectEqual(16, reduced[0].image.height);
    try std.testing.expectEqual(32, reduced[1].image.height);
    for ([_]u8{ 255, 0 }) |paper| {
        const views = (try signed(a, src, box, 12)).?;
        try std.testing.expectEqual(24, views[0].image.height);
        try std.testing.expectEqual(32, views[1].image.height);
        for (views) |view| {
            try std.testing.expectEqual(box, view.box);
            try std.testing.expectEqual(40, view.image.width);
        }
        try std.testing.expectEqual(paper, views[1].image.row(0)[0]);
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
}

pub const Tone = enum { screen, root };

pub const Lift = struct {
    image: GrayImage,
    faint_dominant: bool,
};

// Stretch weak strokes before resampling. A linear black/white stretch
// cannot recover coverage when only a few pixels reach the ink endpoint.
// Keep both endpoints fixed, including on light-on-dark scans.
pub fn liftInk(a: std.mem.Allocator, src: GrayImage, tone: Tone) !?Lift {
    if (src.width < 3 or src.height < 5) return null;
    const paper = paperLevel(src) orelse return null;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    const range: u32 = hi - lo;
    var paper_count: usize = 0;
    var core: u64 = 0;
    var faint: u64 = 0;
    for (src.pixels) |v| {
        const ink: u32 = @abs(@as(i16, paper) - v);
        if (ink == 0) paper_count += 1;
        if (2 * ink >= range) core += ink else faint += ink;
    }
    // On flat backgrounds gray is often just antialiasing. Lanczos
    // enlargement also keeps weak edges, so only add a second layer
    // there if most of the ink mass is below half contrast.
    if (2 * paper_count >= src.pixels.len or faint == 0) return null;
    if (tone == .screen and faint <= core) return null;

    var lut: [256]u8 = undefined;
    for (0..range + 1) |i| {
        const d: u32 = @intCast(i);
        const lifted: u8 = @intCast(switch (tone) {
            .screen => (d * (2 * range - d) + range / 2) / range,
            .root => @as(u32, @intFromFloat(@sqrt(@as(f32, @floatFromInt(d * range))) + 0.5)),
        });
        const v = @as(u8, @intCast(d));
        lut[if (paper == hi) hi - v else lo + v] = if (paper == hi) hi - lifted else lo + lifted;
    }
    const dst = try GrayImage.init(a, src.width, src.height);
    for (src.pixels, dst.pixels) |v, *out| out.* = lut[v];
    return .{ .image = dst, .faint_dominant = faint > core };
}

// A few white specks can push the brightest sample past the actual
// paper level. Estimate paper from the same quartile as normalizeScan,
// then apply the root curve inside the measured ink range. The paper
// tail maps to one level instead of being amplified into stroke edges.
// Only used on textured scans already eligible for liftInk.
pub fn liftFromPaper(a: std.mem.Allocator, src: GrayImage) !?GrayImage {
    if (src.width < 3 or src.height < 5) return null;
    const paper = paperLevel(src) orelse return null;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    const dark_ink = paper == hi;
    const level = src.percentile(if (dark_ink) 75 else 25);
    const offset = @abs(level - @as(f64, @floatFromInt(paper)));
    if (offset == 0) return null;
    const range = @as(f64, @floatFromInt(hi - lo)) - offset;
    if (range <= 0) return null;
    var lut: [256]u8 = undefined;
    for (lo..@as(usize, hi) + 1) |i| {
        const distance = @as(f64, @floatFromInt(if (dark_ink) hi - i else i - lo));
        const ink: u8 = @intFromFloat(@round(offset + @sqrt(range * @max(0, distance - offset))));
        lut[i] = if (dark_ink) hi - ink else lo + ink;
    }
    const dst = try GrayImage.init(a, src.width, src.height);
    for (src.pixels, dst.pixels) |v, *out| out.* = lut[v];
    return dst;
}

test "paper anchored lift suppresses bright outliers without moving the ink endpoint" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 4, 5, 210);
    defer src.deinit(a);
    @memcpy(src.rowMut(0), &[_]u8{ 250, 230, 160, 10 });
    for (0..2) |flip| {
        const dst = (try liftFromPaper(a, src)).?;
        defer dst.deinit(a);
        const expected = if (flip == 0) [_]u8{ 210, 210, 110, 10 } else [_]u8{ 45, 45, 145, 245 };
        try std.testing.expectEqualSlices(u8, &expected, dst.row(0));
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    @memset(src.rowMut(0)[0..2], 210);
    try std.testing.expect(try liftFromPaper(a, src) == null);
}

test "weak ink lift respects scan polarity, coverage and endpoints" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 4, 5, 170);
    defer src.deinit(a);
    src.rowMut(0)[0] = 20;
    src.rowMut(0)[1] = 220;
    for ([_]Tone{ .screen, .root }, [_]u8{ 132, 120 }) |tone, expected| {
        for (0..2) |flip| {
            const lift = (try liftInk(a, src, tone)).?;
            const dst = lift.image;
            try std.testing.expect(lift.faint_dominant);
            defer dst.deinit(a);
            try std.testing.expectEqualSlices(u8, src.pixels[0..2], dst.pixels[0..2]);
            try std.testing.expectEqual(if (flip == 0) expected else 255 - expected, dst.pixels[2]);
            try std.testing.expectEqual(if (flip == 0) @as(u8, 170) else 85, src.pixels[2]);
            for (src.pixels) |*v| v.* = 255 - v.*;
        }
    }
    // With the same polarity and texture, solid cores now outweigh
    // the gray edges. Only the baseline screen must be suppressed.
    @memset(src.pixels[2..7], 20);
    try std.testing.expect(try liftInk(a, src, .screen) == null);
    const dense = (try liftInk(a, src, .root)).?;
    defer dense.image.deinit(a);
    try std.testing.expect(!dense.faint_dominant);
    @memset(src.pixels[8..], 220);
    try std.testing.expect(try liftInk(a, src, .root) == null);
}

// On worn ribbon and thermal print the darkest samples can be isolated
// dots. If the half-contrast core covers less than a tenth of the strip
// and the surrounding quarter-contrast ink is at least as abundant,
// measure the strokes using the weaker endpoint before resampling.
pub fn sparseInk(a: std.mem.Allocator, src: GrayImage, tone: Tone) !?GrayImage {
    if (src.height < 12 or src.width < 2 * src.height) return null;
    const paper = paperLevel(src) orelse return null;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    const range: u32 = hi - lo;
    var core: u64 = 0;
    var surround: u64 = 0;
    for (src.pixels) |v| {
        const ink: u32 = @abs(@as(i16, paper) - v);
        if (2 * ink >= range) {
            core += 1;
        } else if (4 * ink >= range) {
            surround += 1;
        }
    }
    if (core == 0 or 10 * core >= src.pixels.len or surround < core) return null;

    // The signed transform locates the writing via extrema in the
    // background. Keep its lowest sixteenth at the paper endpoint.
    const offset = if (tone == .root) range else 0;
    const span = 8 * range - offset;
    var lut: [256]u8 = undefined;
    for (lo..@as(usize, hi) + 1) |i| {
        const d: u32 = @intCast(if (paper == hi) hi - i else i - lo);
        const level: u8 = @intCast(@min(255, (255 * (16 * d -| offset) + span / 2) / span));
        lut[i] = if (paper == hi) 255 - level else level;
    }
    const dst = try GrayImage.init(a, src.width, src.height);
    for (src.pixels, dst.pixels) |px, *v| v.* = lut[px];
    return dst;
}

test "a weak stroke population sets the endpoint only for sparse cores" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 32, 12, 240);
    defer img.deinit(a);
    @memset(img.rowMut(1)[0..12], 16);
    try std.testing.expect(try sparseInk(a, img, .root) == null);
    @memset(img.rowMut(2)[0..12], 184);
    img.rowMut(3)[0] = 226;
    for (0..2) |inverted| {
        const signed_view = (try sparseInk(a, img, .root)).?;
        defer signed_view.deinit(a);
        const baseline_view = (try sparseInk(a, img, .screen)).?;
        defer baseline_view.deinit(a);
        const paper: u8 = if (inverted == 0) 255 else 0;
        try std.testing.expectEqual(paper, signed_view.row(3)[0]);
        try std.testing.expectEqual(255 - paper, signed_view.row(1)[0]);
        try std.testing.expectEqual(109, @abs(@as(i16, paper) - signed_view.row(2)[0]));
        try std.testing.expectEqual(128, @abs(@as(i16, paper) - baseline_view.row(2)[0]));
        for (img.pixels) |*px| px.* = 255 - px.*;
    }
    @memset(img.pixels[128..192], 16);
    @memset(img.pixels[192..320], 184);
    try std.testing.expect(try sparseInk(a, img, .screen) == null);
}

pub const Narrow = struct {
    top: u32,
    end: u32,
    paper: u8,

    // Recover line context without manufacturing horizontal samples or
    // projecting the synthetic paper back into the page.
    pub fn context(self: Narrow, a: std.mem.Allocator, src: GrayImage, eighths: u32) !?GrayImage {
        const margin = ((self.end - self.top) * eighths + 4) / 8;
        const above = margin -| self.top;
        const below = margin -| (src.height - self.end);
        if (above + below == 0) return null;
        _ = Image.validateDimensions(src.width, src.height + above + below) catch return null;
        return try src.pad(a, 0, above, 0, below, self.paper);
    }
};

const Core = struct {
    top: u32,
    end: u32,
    left: u32,
    right: u32,
    range: u8,
    paper: u8,
};

fn strokeBounds(src: GrayImage) ?Core {
    const paper = paperLevel(src) orelse return null;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    var top = src.height;
    var end: u32 = 0;
    var left = src.width;
    var right: u32 = 0;
    for (0..src.height) |y| {
        for (src.row(@intCast(y)), 0..) |px, x| {
            if (2 * @abs(@as(i16, paper) - px) < hi - lo) continue;
            top = @min(top, @as(u32, @intCast(y)));
            end = @intCast(y + 1);
            left = @min(left, @as(u32, @intCast(x)));
            right = @max(right, @as(u32, @intCast(x + 1)));
        }
    }
    if (end <= top) return null;
    return .{ .top = top, .end = end, .left = left, .right = right, .paper = paper, .range = hi - lo };
}

// A tight single-glyph box gives a narrow stem the height of a full
// line. Require measurable paper on all sides: a stroke clipped by the
// crop cannot establish either the aspect ratio or the baseline.
pub fn narrow(src: GrayImage) ?Narrow {
    if (src.width < 3 or src.height < 14 or src.width > 4 * src.height) return null;
    const b = strokeBounds(src) orelse return null;
    if (b.top == 0 or b.left == 0 or b.end == src.height or b.right == src.width) return null;
    if (b.end - b.top < 12 or 3 * (b.right - b.left) >= 2 * (b.end - b.top)) return null;
    return .{ .top = b.top, .end = b.end, .paper = b.paper };
}

test "narrow glyph context balances the core without clipping grayscale edges" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 12, 20, 239);
    defer img.deinit(a);
    for (2..18) |y| @memset(img.rowMut(@intCast(y))[4..8], 20);
    img.pixels[0] = 188;
    for (0..2) |_| {
        const extent = narrow(img).?;
        const padded = (try extent.context(a, img, 4)).?;
        defer padded.deinit(a);
        try std.testing.expectEqual(32, padded.height);
        try std.testing.expectEqualSlices(u8, img.pixels, padded.pixels[6 * 12 ..][0..img.pixels.len]);
        try std.testing.expectEqual(img.row(0)[2], padded.row(0)[2]);
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
    img.rowMut(4)[0] = 0;
    try std.testing.expect(narrow(img) == null);
    img.rowMut(4)[0] = 239;
    @memset(img.rowMut(3)[1..12], 0);
    try std.testing.expect(narrow(img) == null);
}

// Count column groups separated by paper at half coverage. A serif,
// tittle or fleck by itself does not account for an entire token.
pub fn hasExtraBody(src: GrayImage, tokens: usize) bool {
    if (src.width < 3 or src.height < 4 or src.width > 4 * src.height or tokens == 0 or
        tokens >= (src.width + 1) / 2) return false;
    const b = strokeBounds(src) orelse return false;
    const top = b.top;
    const end = b.end;
    const left = b.left;
    const right = b.right;
    const range = b.range;
    const paper = b.paper;
    const height = end -| top;
    if (height < 4 or 3 * (right - left) < 2 * height) return false;
    var groups: usize = 0;
    var first = end;
    var bottom: u32 = 0;
    var mass: usize = 0;
    for (left..right + 1) |x| {
        const previous = mass;
        if (x < right) {
            for (top..end) |y| {
                if (2 * @abs(@as(i16, paper) - src.row(@intCast(y))[x]) < range) continue;
                first = @min(first, @as(u32, @intCast(y)));
                bottom = @max(bottom, @as(u32, @intCast(y + 1)));
                mass += 1;
            }
        }
        if (mass > previous) continue;
        if (mass >= 3 and 2 * (bottom - first) >= height) {
            groups += 1;
            if (groups > tokens) return true;
        }
        first = end;
        bottom = 0;
        mass = 0;
    }
    return false;
}

test "extra body requires separated full stems rather than a dot or a connected crossbar" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 20, 12, 240);
    defer img.deinit(a);
    for (1..11) |y| @memset(img.rowMut(@intCast(y))[12..15], 40);
    for (6..11) |y| @memset(img.rowMut(@intCast(y))[1..8], 40);
    for (0..2) |_| {
        try std.testing.expect(hasExtraBody(img, 1));
        try std.testing.expect(!hasExtraBody(img, 2));
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
    @memset(img.rowMut(8)[8..12], 40);
    try std.testing.expect(!hasExtraBody(img, 1));
    @memset(img.rowMut(8)[8..12], 240);
    @memset(img.rowMut(6)[1..8], 240);
    try std.testing.expect(!hasExtraBody(img, 1));
}

const Mark = struct {
    area: u64 = 0,
    left: u32 = std.math.maxInt(u32),
    right: u32 = 0,
    top: u32 = std.math.maxInt(u32),
    end: u32 = 0,

    fn compact(self: Mark) bool {
        if (self.area == 0) return false;
        const w = self.right - self.left;
        const h = self.end - self.top;
        return @min(w, h) >= 2 and @max(w, h) <= 2 * @min(w, h) and 2 * self.area > @as(u64, w) * h;
    }
};

// A gap in a broken digit can be as tall as the gap between two
// punctuation marks. Require both pieces to have dense, aligned cores
// before measuring them independently of their grayscale fringes.
pub fn pairedMarks(src: GrayImage) ?Narrow {
    if (src.height < 8 or src.width < 3 or src.width > 2 * src.height) return null;
    const b = strokeBounds(src) orelse return null;
    const h = b.end - b.top;
    if (h < 8 or 3 * (b.right - b.left) >= 2 * h) return null;

    var marks = [_]Mark{ .{}, .{} };
    var index: usize = 0;
    for (b.top..b.end) |row| {
        const y: u32 = @intCast(row);
        for (src.row(y)[b.left..b.right], b.left..) |px, col| {
            if (2 * @abs(@as(i16, b.paper) - px) < b.range) continue;
            if (marks[index].area != 0 and 4 * (y -| marks[index].end) >= h) {
                if (index != 0) return null;
                index += 1;
            }
            const x: u32 = @intCast(col);
            const m = &marks[index];
            m.area += 1;
            m.left = @min(m.left, x);
            m.right = @max(m.right, x + 1);
            m.top = @min(m.top, y);
            m.end = y + 1;
        }
    }
    const upper, const lower = marks;
    if (!upper.compact() or !lower.compact()) return null;
    if (@max(upper.area, lower.area) > 2 * @min(upper.area, lower.area)) return null;
    const offset = @abs(@as(i64, upper.left + upper.right) - (lower.left + lower.right));
    if (offset > @min(upper.right - upper.left, lower.right - lower.left)) return null;
    return .{ .top = b.top, .end = b.end, .paper = 255 };
}

test "paired marks exclude open strokes, detached stems and misaligned fragments" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 12, 20, 220);
    defer img.deinit(a);
    for (2..6) |y| @memset(img.rowMut(@intCast(y))[3..7], 43);
    for (14..18) |y| @memset(img.rowMut(@intCast(y))[4..8], 43);
    for (0..2) |_| {
        const extent = pairedMarks(img).?;
        try std.testing.expectEqual(16, extent.end - extent.top);
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
    for (14..18) |y| @memset(img.rowMut(@intCast(y))[5..7], 220);
    try std.testing.expect(pairedMarks(img) == null);
    for (14..18) |y| {
        @memset(img.rowMut(@intCast(y))[4..7], 220);
        @memset(img.rowMut(@intCast(y))[7..11], 43);
    }
    try std.testing.expect(pairedMarks(img) == null);
    for (6..15) |y| img.rowMut(@intCast(y))[6] = 43;
    try std.testing.expect(pairedMarks(img) == null);
}
