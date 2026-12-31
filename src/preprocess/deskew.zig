//! Projection-profile skew angle estimation and bilinear rotation deskewing.
const std = @import("std");
const Image = @import("../image/Image.zig");

/// Estimate page skew angle in degrees within `[-max_angle, +max_angle]` using
/// coarse-to-fine horizontal projection variance maximization.
pub fn estimateSkewDegrees(allocator: std.mem.Allocator, img: Image.GrayImage, max_angle: f32) !f32 {
    if (!std.math.isFinite(max_angle) or max_angle < 0) return error.InvalidAngle;
    if (max_angle == 0) return 0;
    // Horizontal projection is periodic over a half turn.
    const limit = @min(max_angle, 90);
    // Downsample large pages for rapid angle estimation (~512px wide).
    var work = if (img.width > 512)
        try img.resizeBilinear(allocator, 512, @max(32, @as(u32, @intFromFloat(@round(@as(f64, @floatFromInt(img.height)) * (512.0 / @as(f64, @floatFromInt(img.width))))))))
    else
        try img.clone(allocator);
    defer work.deinit(allocator);

    const w: i32 = @intCast(work.width);
    const h: i32 = @intCast(work.height);
    const cx: f32 = @as(f32, @floatFromInt(w)) * 0.5;
    const cy: f32 = @as(f32, @floatFromInt(h)) * 0.5;

    // Measure horizontal distances in units of one working-image row.
    // The minimum preview height and rounding can make the two scales
    // unequal. Projecting preview pixels as squares magnifies the tilt.
    const x_scale = (@as(f32, @floatFromInt(img.width)) / @as(f32, @floatFromInt(work.width))) *
        (@as(f32, @floatFromInt(work.height)) / @as(f32, @floatFromInt(img.height)));

    const bg = work.percentile(85.0);
    const thresh: u8 = @intFromFloat(@max(20.0, bg - 35.0));

    // Subsample columns only. Skipping alternate rows leaves every second
    // projection bin empty at zero tilt, artificially doubling its energy
    // compared with any angle that spreads samples across adjacent bins.
    var xs: std.ArrayList(f32) = .empty;
    defer xs.deinit(allocator);
    var ys: std.ArrayList(f32) = .empty;
    defer ys.deinit(allocator);
    const step: u32 = if (work.pixels.len > 200_000) 4 else 1;
    // Evaluate zero directly while collecting samples. A fractional
    // search limit need not put zero on either grid, and tied projections
    // provide no evidence for resampling the original image.
    var upright: u64 = 0;
    var y: u32 = 0;
    while (y < work.height) : (y += 1) {
        const srow = work.row(y);
        const start = xs.items.len;
        var x: u32 = 0;
        while (x < work.width) : (x += step) {
            if (srow[x] < thresh) {
                try xs.append(allocator, (@as(f32, @floatFromInt(x)) - cx) * x_scale);
                try ys.append(allocator, @as(f32, @floatFromInt(y)) - cy);
            }
        }
        const count: u64 = xs.items.len - start;
        upright += count * count;
    }
    if (xs.items.len < 32) return 0.0;

    // A slanted line near a corner can project outside the image.
    // Keep its votes so every candidate scores the same samples.
    const reach = cx * x_scale * @sin(std.math.degreesToRadians(limit));
    const pad: i32 = 1 + @as(i32, @intFromFloat(@ceil(reach)));
    const proj = try allocator.alloc(u32, @intCast(h + 2 * pad));
    defer allocator.free(proj);

    // Coarse pass (1.0 degree steps)
    var best_angle: f32 = 0.0;
    var best_score: f64 = @floatFromInt(upright);
    var a: f32 = -limit;
    while (a <= limit + 0.001) : (a += 1.0) {
        const angle = @min(limit, a);
        if (angle == 0) continue;
        const sc = scoreAngle(xs.items, ys.items, cy, pad, angle, proj);
        if (sc > best_score) {
            best_score = sc;
            best_angle = angle;
        }
    }

    // Fine pass (0.1 degree steps around best_angle)
    const fine_lo = @max(-limit, best_angle - 1.0);
    const fine_hi = @min(limit, best_angle + 1.0);
    a = fine_lo;
    while (a <= fine_hi + 0.001) : (a += 0.1) {
        const angle = @min(limit, a);
        if (angle == 0) continue;
        const sc = scoreAngle(xs.items, ys.items, cy, pad, angle, proj);
        if (sc > best_score) {
            best_score = sc;
            best_angle = angle;
        }
    }
    return best_angle;
}

fn scoreAngle(xs: []const f32, ys: []const f32, cy: f32, pad: i32, angle_deg: f32, proj: []u32) f64 {
    @memset(proj, 0);
    const rad = angle_deg * (std.math.pi / 180.0);
    const s = @sin(rad);
    const c = @cos(rad);
    const ns_v: @Vector(8, f32) = @splat(-s);
    const c_v: @Vector(8, f32) = @splat(c);
    const cy_v: @Vector(8, f32) = @splat(cy + 0.5);

    var i: usize = 0;
    while (i + 8 <= xs.len) : (i += 8) {
        const xv: @Vector(8, f32) = xs[i..][0..8].*;
        const yv: @Vector(8, f32) = ys[i..][0..8].*;
        const rv = xv * ns_v + yv * c_v + cy_v;
        const rarr: [8]f32 = rv;
        inline for (0..8) |k| {
            const ry: i32 = @intFromFloat(@floor(rarr[k]));
            proj[@intCast(ry + pad)] += 1;
        }
    }
    while (i < xs.len) : (i += 1) {
        const ry: i32 = @intFromFloat(@floor(-xs[i] * s + ys[i] * c + (cy + 0.5)));
        proj[@intCast(ry + pad)] += 1;
    }
    var sum_sq: u64 = 0;
    for (proj) |cnt| {
        const v: u64 = cnt;
        sum_sq += v * v;
    }
    return @floatFromInt(sum_sq);
}

inline fn sample(img: Image.GrayImage, x: i32, y: i32, fill: u8) f32 {
    if (x < 0 or y < 0 or x >= img.width or y >= img.height) return @floatFromInt(fill);
    return @floatFromInt(img.at(@intCast(x), @intCast(y)));
}

/// Rotate grayscale image around its center by `angle_deg` (filling exposed corners with `bg_fill`).
pub fn rotateDegrees(allocator: std.mem.Allocator, img: Image.GrayImage, angle_deg: f32, bg_fill: u8) !Image.GrayImage {
    return rotate(allocator, img, angle_deg, bg_fill, false);
}

/// Extend the source boundary on scanned pages. A white triangle on
/// black film creates a high-contrast line where there was no ink.
pub fn rotatePage(allocator: std.mem.Allocator, img: Image.GrayImage, angle_deg: f32) !Image.GrayImage {
    return rotate(allocator, img, angle_deg, 255, true);
}

fn rotate(allocator: std.mem.Allocator, img: Image.GrayImage, angle_deg: f32, bg_fill: u8, comptime extend: bool) !Image.GrayImage {
    if (@abs(angle_deg) < 0.05) return img.clone(allocator);

    var out = try Image.GrayImage.initFill(allocator, img.width, img.height, bg_fill);
    // Pixel indices denote centers. The rectangle [0,w) has center w/2
    // in edge coordinates, or (w-1)/2 in this sampling grid.
    const rad = -@as(f64, angle_deg) * (std.math.pi / 180.0);
    const s = @sin(rad);
    const c = @cos(rad);
    const cx = @as(f64, @floatFromInt(img.width - 1)) * 0.5;
    const cy = @as(f64, @floatFromInt(img.height - 1)) * 0.5;
    const w: f64 = @floatFromInt(img.width);
    const h: f64 = @floatFromInt(img.height);

    for (0..img.height) |dy| {
        const fy = @as(f64, @floatFromInt(dy)) - cy;
        const drow = out.rowMut(@intCast(dy));
        var sx = -cx * c - fy * s + cx;
        var sy = -cx * s + fy * c + cy;
        for (0..img.width) |dx| {
            defer {
                sx += c;
                sy += s;
            }
            if (extend and (sx < 0 or sy < 0 or sx > w - 1 or sy > h - 1)) {
                drow[dx] = img.at(@intFromFloat(@round(std.math.clamp(sx, 0, w - 1))), @intFromFloat(@round(std.math.clamp(sy, 0, h - 1))));
                continue;
            }
            if (sx <= -1 or sy <= -1 or sx >= w or sy >= h) continue;
            const x0: i32 = @intFromFloat(@floor(sx));
            const y0: i32 = @intFromFloat(@floor(sy));
            const wx: f32 = @floatCast(sx - @floor(sx));
            const wy: f32 = @floatCast(sy - @floor(sy));
            const p00 = sample(img, x0, y0, bg_fill);
            const p01 = sample(img, x0 + 1, y0, bg_fill);
            const p10 = sample(img, x0, y0 + 1, bg_fill);
            const p11 = sample(img, x0 + 1, y0 + 1, bg_fill);
            const top = p00 + wx * (p01 - p00);
            const bot = p10 + wx * (p11 - p10);
            const val = top + wy * (bot - top);
            drow[dx] = @intFromFloat(std.math.clamp(val + 0.5, 0.0, 255.0));
        }
    }
    return out;
}

pub fn deskew(allocator: std.mem.Allocator, img: Image.GrayImage, max_angle: f32) !struct { image: Image.GrayImage, angle: f32 } {
    const angle = try estimateSkewDegrees(allocator, img, max_angle);
    const fill: u8 = @intFromFloat(std.math.clamp(@round(img.percentile(90.0)), 0.0, 255.0));
    const rotated = try rotateDegrees(allocator, img, -angle, fill);
    return .{ .image = rotated, .angle = angle };
}

test "deskew detects and corrects tilted horizontal lines" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 240, 120, 255);
    defer img.deinit(a);
    // Draw horizontal text bars, then tilt by +4 degrees and verify detection recovers ~+4 deg.
    for ([_]u32{ 30, 60, 90 }) |row_y| {
        for (20..220) |x| {
            img.set(@intCast(x), row_y, 20);
            img.set(@intCast(x), row_y + 1, 20);
        }
    }
    const tilted = try rotateDegrees(a, img, 4.0, 255);
    defer tilted.deinit(a);
    const est = try estimateSkewDegrees(a, tilted, 10.0);
    try std.testing.expect(@abs(est - 4.0) < 0.8);
}

// For a long, already-binarized strip even a small slope moves the
// baseline several pixels. Estimate the total rise directly in pixels.
// Project outside the image as well, so a clipped line cannot improve
// its score by piling pixels up on an edge.
const sample_target = 12_000;

// Pixel centers project to floor(((2*x + 1 - width)*rise + width)/(2*width)).
// Use wide intermediates even when the bitmap itself fits in 32 bits.
fn columnShift(x: u32, width: i64, rise: i32) i32 {
    return @intCast(@divFloor((2 * @as(i64, x) + 1 - width) * rise + width, 2 * width));
}

// Solve for the first column that rounds to the next offset. A negative
// slope mirrors the columns, including the rounding direction at ties.
fn fillShifts(shifts: []i16, rise: i32) void {
    if (rise == 0) return @memset(shifts, 0);
    const w: i64 = @intCast(shifts.len);
    const r: i64 = @abs(rise);
    const bias = (1 - w) * r + w;
    var shift = @divFloor(bias, 2 * w);
    var start: usize = 0;
    while (start < shifts.len) : (shift += 1) {
        const next = @divFloor((shift + 1) * 2 * w - bias + 2 * r - 1, 2 * r);
        const end: usize = @intCast(@min(next, w));
        const run = if (rise > 0) shifts[start..end] else shifts[shifts.len - end .. shifts.len - start];
        @memset(run, @intCast(shift));
        start = end;
    }
}

fn lineEnergy(points: anytype, bins: []u16, width: i32, height: i32, rise: i32, shifts: []i16) u64 {
    @memset(bins, 0);
    if (shifts.len != 0) fillShifts(shifts, rise);
    for (points) |point| {
        const shift = if (shifts.len != 0) shifts[point.x] else columnShift(point.x, width, rise);
        const y: usize = @intCast(height + @as(i32, @intCast(point.y)) - shift);
        bins[y] += 1;
    }
    var score: u64 = 0;
    for (bins) |count| score += @as(u64, count) * count;
    return score;
}

pub const StraightLine = struct {
    image: Image.GrayImage,
    rise: i32,
};

/// Shear each column by an integer offset about the center. This keeps
/// the original x grid, line dimensions and binary stroke intensities.
pub fn straightenLine(a: std.mem.Allocator, src: Image.GrayImage) !?StraightLine {
    if (src.height < 16 or src.width < 5 * src.height) return null;
    var black: usize = 0;
    for (src.pixels) |px| {
        if (px != 0 and px != 255) return null;
        black += @intFromBool(px == 0);
    }
    const ink: u8 = if (black * 2 > src.pixels.len) 255 else 0;
    const count = @min(black, src.pixels.len - black);
    if (count < src.width) return null;

    // Limit the projection cost on dense lines. Use the same subset of
    // foreground pixels for every slope, including the original baseline.
    const step = @max(1, count / sample_target);
    const sample_count = (count + step - 1) / step;
    // Fewer than twice sample_target points survive subsampling.
    // When the table is useful, width <= sample_count and height
    // <= width/5, so smaller coordinates more than pay for the table.
    comptime std.debug.assert(2 * sample_target <= std.math.maxInt(u16));
    if (src.width <= sample_count) return alignSamples(a, src, ink, count, step, sample_count, true);
    return alignSamples(a, src, ink, count, step, sample_count, false);
}

fn alignSamples(a: std.mem.Allocator, src: Image.GrayImage, ink: u8, count: usize, step: usize, sample_count: usize, comptime cached: bool) !?StraightLine {
    const Coord = if (cached) u16 else u32;
    const Sample = struct { x: Coord, y: Coord };
    const samples = try a.alloc(Sample, sample_count);
    defer a.free(samples);
    var index: usize = 0;
    var skip: usize = 0;
    for (0..src.height) |y| {
        for (src.row(@intCast(y)), 0..) |px, x| {
            if (px != ink) continue;
            if (skip != 0) {
                skip -= 1;
                continue;
            }
            samples[index] = .{ .x = @intCast(x), .y = @intCast(y) };
            index += 1;
            skip = step - 1;
        }
    }
    std.debug.assert(index == samples.len);
    const bins = try a.alloc(u16, 3 * src.height);
    defer a.free(bins);
    const w: i32 = @intCast(src.width);
    const h: i32 = @intCast(src.height);
    const limit: i32 = @intCast(@min(src.height / 3, src.width / 24));
    // A cached rise is bounded by width/24. Very wide strips use
    // direct evaluation instead of a mostly unused offset table.
    const shifts = try a.alloc(i16, if (cached) src.width else 0);
    defer a.free(shifts);
    const original = lineEnergy(samples, bins, w, h, 0, shifts);
    var best = original;
    var rise: i32 = 0;
    var candidate = -limit;
    while (candidate <= limit) : (candidate += 1) {
        if (candidate == 0) continue;
        const energy = lineEnergy(samples, bins, w, h, candidate, shifts);
        if (energy > best) {
            best = energy;
            rise = candidate;
        }
    }
    // Ignore sub-stroke displacements and broad, ambiguous maxima.
    if (@abs(rise) * 8 < src.height or 40 * (best - original) < original) return null;

    var dst = try Image.GrayImage.initFill(a, src.width, src.height, 255 - ink);
    if (shifts.len != 0) fillShifts(shifts, rise);
    var clipped: usize = 0;
    for (0..src.height) |y| {
        for (src.row(@intCast(y)), 0..) |px, x| {
            if (px != ink) continue;
            const shift = if (cached) shifts[x] else columnShift(@intCast(x), w, rise);
            const dest = @as(i32, @intCast(y)) - shift;
            if (dest < 0 or dest >= h) {
                clipped += 1;
            } else {
                dst.rowMut(@intCast(dest))[x] = ink;
            }
        }
    }
    // Do not cut into a tight crop merely to improve the projection.
    if (100 * clipped > count) {
        dst.deinit(a);
        return null;
    }
    return .{ .image = dst, .rise = rise };
}

test "a binary line is straightened on its own grid for either slope and polarity" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.init(a, 480, 36);
    defer img.deinit(a);
    for ([_]i32{ 8, -8, 7, -7 }) |rise| {
        const ink: u8 = if (rise > 0) 0 else 255;
        @memset(img.pixels, 255 - ink);
        for (0..480) |x| {
            const offset = @divFloor((2 * @as(i32, @intCast(x)) + 1 - 480) * rise + 480, 960);
            if (x % 12 >= 8) continue;
            for (12..23) |y| img.rowMut(@intCast(@as(i32, @intCast(y)) + offset))[x] = ink;
        }
        const result = (try straightenLine(a, img)).?;
        defer result.image.deinit(a);
        try std.testing.expectEqual(rise, result.rise);
        for (0..36) |y| {
            for (result.image.row(@intCast(y)), 0..) |px, x| {
                try std.testing.expectEqual(if (y >= 12 and y < 23 and x % 12 < 8) ink else 255 - ink, px);
            }
        }
        try std.testing.expect(try straightenLine(a, result.image) == null);
        @memset(img.rowMut(0), ink);
        try std.testing.expect(try straightenLine(a, img) == null);
    }
}

test "skew estimation retains row resolution on large pages" {
    const a = std.testing.allocator;
    var page = try Image.GrayImage.initFill(a, 500, 720, 255);
    defer page.deinit(a);
    // Simulate rows of closely spaced glyphs without using the rotation
    // routine to generate the expected angle. Alternate the tilt direction.
    for ([_]i32{ -1, 1 }) |sign| {
        @memset(page.pixels, 255);
        for (0..27) |line| {
            for (30..470) |x| {
                if (x % 12 >= 8) continue;
                const rise = @divTrunc((@as(i32, @intCast(x)) - 250) * sign, 25);
                const y: usize = @intCast(30 + @as(i32, @intCast(line)) * 25 + rise);
                for (y..y + 12) |row| page.set(@intCast(x), @intCast(row), 0);
            }
        }
        const expected = std.math.radiansToDegrees(std.math.atan(@as(f32, @floatFromInt(sign)) / 25));
        const estimated = try estimateSkewDegrees(a, page, 5);
        try std.testing.expectApproxEqAbs(expected, estimated, 0.3);
    }
}

test "rotation preserves pixel centers and blends against the background at edges" {
    const a = std.testing.allocator;
    var im = try Image.GrayImage.init(a, 3, 3);
    defer im.deinit(a);
    @memcpy(im.pixels, &[_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9 });
    const turn = try rotateDegrees(a, im, 90, 255);
    defer turn.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 7, 4, 1, 8, 5, 2, 9, 6, 3 }, turn.pixels);
    @memset(im.pixels, 0);
    const diagonal = try rotateDegrees(a, im, 45, 255);
    defer diagonal.deinit(a);
    // A corner maps sqrt(2)-1 pixels beyond the outermost center.
    try std.testing.expectEqualSlices(u8, &.{ 106, 0, 106, 0, 0, 0, 106, 0, 106 }, diagonal.pixels);
}

test "rotation does not accumulate subpixel drift across a wide row" {
    const a = std.testing.allocator;
    var im = try Image.GrayImage.init(a, 8192, 120);
    defer im.deinit(a);
    for (0..im.height) |y| {
        for (im.rowMut(@intCast(y)), 0..) |*pixel, x| pixel.* = if (x % 2 == 0) 0 else 255;
    }
    const turned = try rotateDegrees(a, im, 0.5, 255);
    defer turned.deinit(a);
    // A vertical stripe pattern depends only on inverse-mapped x. Compute
    // its phase directly, independently of the incremental scanline walk.
    const angle = std.math.pi / 360.0;
    for (turned.row(60)[1 .. im.width - 1], 1..) |pixel, x| {
        const sx = (@as(f64, @floatFromInt(x)) - 4095.5) * @cos(angle) + 0.5 * @sin(angle) + 4095.5;
        const expected = 255 * (1 - @abs(@mod(sx, 2) - 1));
        try std.testing.expectApproxEqAbs(expected, @as(f64, @floatFromInt(pixel)), 0.501);
    }
}

test "wide previews measure tilt in the source pixel grid" {
    const a = std.testing.allocator;
    for ([_]u32{ 4096, 8192 }) |width| {
        var img = try Image.GrayImage.initFill(a, width, 128, 255);
        defer img.deinit(a);
        // Both previews are 512 by 32. The same rise in source rows
        // represents two different physical angles.
        for ([_]bool{ false, true }) |reverse| {
            @memset(img.pixels, 255);
            for (0..width) |x| {
                const offset = if (reverse) width - 1 - x else x;
                const y = 30 + offset * 64 / width;
                for (y..y + 10) |row| img.set(@intCast(x), @intCast(row), 0);
            }
            const slope = @as(f32, if (reverse) -64 else 64) / @as(f32, @floatFromInt(width));
            const expected = std.math.radiansToDegrees(std.math.atan(slope));
            try std.testing.expectApproxEqAbs(expected, try estimateSkewDegrees(a, img, 5), 0.1);
        }
    }
}

test "a tied projection keeps an upright mark even off the angular grid" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 64, 40, 255);
    defer img.deinit(a);
    // All 32 samples stay on the original rows throughout the search.
    for (18..22) |y| @memset(img.rowMut(@intCast(y))[28..36], 0);
    for ([_]f32{ 5, 0.37 }) |limit| {
        try std.testing.expectEqual(@as(f32, 0), try estimateSkewDegrees(a, img, limit));
    }
}

test "deskewing a scanned page does not introduce ink edges in a film border" {
    const a = std.testing.allocator;
    var im = try Image.GrayImage.initFill(a, 320, 480, 25);
    defer im.deinit(a);
    for (30..450) |y| @memset(im.rowMut(@intCast(y))[30..290], 225);
    for ([_]f32{ -2.5, 2.5 }) |angle| {
        const turned = try rotatePage(a, im, angle);
        defer turned.deinit(a);
        try std.testing.expect(std.mem.allEqual(u8, turned.row(0), 25));
        try std.testing.expect(std.mem.allEqual(u8, turned.row(479), 25));
        try std.testing.expectEqual(225, turned.at(160, 240));
    }
}

test "cached shear offsets match pixel-center rounding including half-pixel ties" {
    var offsets: [513]i16 = undefined;
    for ([_]usize{ 49, 50, 51, 239, 240, 511, 512, 513 }) |width| {
        const limit: i32 = @intCast(width / 24);
        var rise = -limit;
        while (rise <= limit) : (rise += 1) {
            fillShifts(offsets[0..width], rise);
            for (offsets[0..width], 0..) |shift, x| {
                try std.testing.expectEqual(columnShift(@intCast(x), @intCast(width), rise), shift);
            }
        }
    }
    fillShifts(offsets[0..50], 2);
    try std.testing.expectEqual(0, offsets[12]); // -0.5
    try std.testing.expectEqual(1, offsets[37]); // +0.5
    // The rounded numerator can exceed signed 32-bit range.
    try std.testing.expectEqual(4096, columnShift(262143, 262144, 8192));
    try std.testing.expectEqual(4096, columnShift(0, 262144, -8192));
}

test "wide binary strips use the same sampled alignment without a column table" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 24001, 24, 255);
    defer img.deinit(a);
    for (0..img.width) |x| {
        const shift = columnShift(@intCast(x), img.width, -6);
        for (10..14) |y| img.rowMut(@intCast(@as(i32, @intCast(y)) + shift))[x] = 0;
    }
    const result = (try straightenLine(a, img)).?;
    defer result.image.deinit(a);
    try std.testing.expectEqual(-6, result.rise);
    for (0..img.height) |y| {
        try std.testing.expect(std.mem.allEqual(u8, result.image.row(@intCast(y)), if (y >= 10 and y < 14) 0 else 255));
    }
}

test "skew keeps the projection of a line near a corner" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 512, 128, 255);
    defer img.deinit(a);
    for ([_]bool{ false, true }) |reverse| {
        for ([_]u32{ 0, 48, 114 }) |top| {
            @memset(img.pixels, 255);
            for (0..160) |x| {
                const y = top + @as(u32, @intCast((159 - x) / 16));
                for (y..y + 4) |row| img.set(@intCast(if (reverse) 511 - x else x), @intCast(row), 0);
            }
            const expected = std.math.radiansToDegrees(std.math.atan(@as(f32, if (reverse) 1 else -1) / 16));
            try std.testing.expectApproxEqAbs(expected, try estimateSkewDegrees(a, img, 5), 0.3);
        }
    }
}

test "projection ties outside the canvas use the same bin in vector and tail lanes" {
    const xs: [9]f32 = @splat(4.5);
    const ys: [9]f32 = @splat(0);
    var bins: [20]u32 = undefined;
    // With a center of 4, a 90 degree rotation projects every point
    // to -0.5. All nine votes round towards the same row.
    try std.testing.expectEqual(81, scoreAngle(&xs, &ys, 4, 6, 90, &bins));
    try std.testing.expectEqual(9, bins[6]);
}

test "a skew search rejects invalid limits and bounds the angular grid" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 80, 40, 255);
    defer img.deinit(a);
    @memset(img.rowMut(20), 0);
    for ([_]f32{ -1, std.math.inf(f32), std.math.nan(f32) }) |invalid| {
        try std.testing.expectError(error.InvalidAngle, estimateSkewDegrees(a, img, invalid));
    }
    try std.testing.expectEqual(0, try estimateSkewDegrees(a, img, std.math.floatMax(f32)));
}
