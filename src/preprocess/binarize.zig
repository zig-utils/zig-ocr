//! High-speed pure-Zig document binarization:
//! - Sauvola via sliding column sums
//! - Kraken-compatible `nlbin` (percentile stretch + local background normalization)
//! - Global Otsu threshold
const std = @import("std");
const Image = @import("../image/Image.zig");

pub const SauvolaOptions = struct {
    window_radius: u32 = 15,
    k: f64 = 0.25,
    r: f64 = 128.0,
};

pub const NlbinOptions = struct {
    threshold: f32 = 0.5,
    lo_percentile: f64 = 5.0,
    hi_percentile: f64 = 90.0,
    bg_radius: u32 = 20,
};

/// O(N) global Otsu threshold.
pub fn otsuThreshold(img: Image.GrayImage) u8 {
    var hist: [256]u64 = @splat(0);
    for (img.pixels) |px| hist[px] += 1;
    return otsuHistogram(&hist);
}

/// Also usable for non-contiguous regions without a cropped pixel buffer.
pub fn otsuHistogram(hist: *const [256]u64) u8 {
    var count: u64 = 0;
    for (hist) |n| count += n;
    const total: f64 = @floatFromInt(count);
    if (total == 0) return 128;

    var sum_all: f64 = 0;
    for (0..256) |i| sum_all += @as(f64, @floatFromInt(i)) * @as(f64, @floatFromInt(hist[i]));

    var sum_bg: f64 = 0;
    var w_bg: f64 = 0;
    var best_var: f64 = -1.0;
    var best_t: u8 = 128;

    for (0..256) |t| {
        w_bg += @floatFromInt(hist[t]);
        if (w_bg == 0) continue;
        const w_fg = total - w_bg;
        if (w_fg == 0) break;
        sum_bg += @as(f64, @floatFromInt(t)) * @as(f64, @floatFromInt(hist[t]));
        const m_bg = sum_bg / w_bg;
        const m_fg = (sum_all - sum_bg) / w_fg;
        const diff = m_bg - m_fg;
        const between = w_bg * w_fg * diff * diff;
        if (between > best_var) {
            best_var = between;
            best_t = @intCast(t);
        }
    }
    return best_t;
}

pub fn otsu(allocator: std.mem.Allocator, img: Image.GrayImage) !Image.GrayImage {
    const t = otsuThreshold(img);
    var out = try Image.GrayImage.init(allocator, img.width, img.height);
    for (img.pixels, 0..) |px, i| out.pixels[i] = if (px <= t) 0 else 255;
    return out;
}

// Keep a running sum for each column in the clipped vertical window.
// The horizontal sweep adds and removes whole columns. Sauvola also
// needs the sum of squares, which can exceed u32 on a full page.
fn localFilter(allocator: std.mem.Allocator, img: Image.GrayImage, opts: anytype) !Image.GrayImage {
    const adaptive = @TypeOf(opts) == SauvolaOptions;
    const Sums = @Vector(if (adaptive) 2 else 1, u64);
    const w: usize = img.width;
    const h: usize = img.height;
    const radius: usize = if (adaptive) opts.window_radius else opts.bg_radius;
    const rx = @min(w, radius);
    const ry = @min(h, radius);
    const columns = try allocator.alloc(Sums, w);
    defer allocator.free(columns);
    @memset(columns, @splat(0));

    var out = try Image.GrayImage.init(allocator, img.width, img.height);
    var bottom: usize = 0;
    for (0..h) |y| {
        if (y > ry) {
            for (columns, img.row(@intCast(y - ry - 1))) |*col, pixel| {
                const v: u64 = pixel;
                col.* -= if (adaptive) Sums{ v, v * v } else Sums{v};
            }
        }
        const end = @min(h, y + ry + 1);
        while (bottom < end) : (bottom += 1) {
            for (columns, img.row(@intCast(bottom))) |*col, pixel| {
                const v: u64 = pixel;
                col.* += if (adaptive) Sums{ v, v * v } else Sums{v};
            }
        }

        const height = end - (y -| ry);
        var sums: Sums = @splat(0);
        for (columns[0..rx]) |col| sums += col;
        for (img.row(@intCast(y)), out.rowMut(@intCast(y)), 0..) |pixel, *dst, x| {
            if (x > rx) sums -= columns[x - rx - 1];
            if (x + rx < w) sums += columns[x + rx];
            const width = @min(w, x + rx + 1) - (x -| rx);
            const area: f32 = @floatFromInt(width * height);
            const sum: f32 = @floatFromInt(sums[0]);
            const value: f32 = @floatFromInt(pixel);
            if (adaptive) {
                const inv_area = 1.0 / area;
                const mean = sum * inv_area;
                const sq: f32 = @floatFromInt(sums[1]);
                const variance = @max(0.0, sq * inv_area - mean * mean);
                const k: f32 = @floatCast(opts.k);
                const inv_r: f32 = @floatCast(1.0 / opts.r);
                const thresh = mean * (1.0 + k * (@sqrt(variance) * inv_r - 1.0));
                dst.* = if (value <= thresh) 0 else 255;
            } else {
                const diff = value - sum / area + 220.0;
                dst.* = @intFromFloat(std.math.clamp(@round(diff), 0.0, 255.0));
            }
        }
    }
    return out;
}

/// Sauvola adaptive binarization with O(width) auxiliary storage.
pub fn sauvola(allocator: std.mem.Allocator, img: Image.GrayImage, opts: SauvolaOptions) !Image.GrayImage {
    return localFilter(allocator, img, opts);
}

/// Normalize illumination against a local background before applying
/// percentile contrast scaling and thresholding.
pub fn nlbin(allocator: std.mem.Allocator, img: Image.GrayImage, opts: NlbinOptions) !Image.GrayImage {
    // Once both ranks are known the flattened raster can be thresholded
    // in place. The source image remains owned by the caller.
    const out = try localFilter(allocator, img, opts);
    const lo, const hi = out.percentiles(2, .{ opts.lo_percentile, opts.hi_percentile });
    const span = hi - lo;
    if (span < 10.0) {
        // Nearly uniform / blank frame -> all white paper.
        @memset(out.pixels, 255);
        return out;
    }

    const cutoff = lo + span * @as(f64, opts.threshold);
    for (out.pixels) |*px| {
        px.* = if (@as(f64, @floatFromInt(px.*)) <= cutoff) 0 else 255;
    }
    return out;
}

test "Sauvola, Otsu, and nlbin separate dark ink from uneven paper background" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.init(a, 64, 32);
    defer img.deinit(a);
    // Uneven illumination gradient (left darker than right) + crisp dark text bar in center.
    for (0..32) |y| {
        for (0..64) |x| {
            const bg: u8 = @intCast(150 + x);
            const ink = (y >= 10 and y <= 20 and x >= 16 and x <= 48);
            img.set(@intCast(x), @intCast(y), if (ink) 30 else bg);
        }
    }

    const s_out = try sauvola(a, img, .{});
    defer s_out.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), s_out.at(24, 15));
    try std.testing.expectEqual(@as(u8, 255), s_out.at(5, 2));

    const n_out = try nlbin(a, img, .{});
    defer n_out.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), n_out.at(24, 15));
    try std.testing.expectEqual(@as(u8, 255), n_out.at(5, 2));

    const o_out = try otsu(a, img);
    defer o_out.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), o_out.at(24, 15));
    try std.testing.expectEqual(@as(u8, 255), o_out.at(60, 2));
}

test "adaptive filters preserve two columns and a bold stamp within row-sized scratch space" {
    const w = 97;
    const h = 213;
    var img = try Image.GrayImage.init(std.testing.allocator, w, h);
    defer img.deinit(std.testing.allocator);
    for (0..h) |y| {
        for (img.rowMut(@intCast(y)), 0..) |*pixel, x| {
            const stamp = y < 12 and (x < 7 or x >= 90);
            const text = y % 16 < 5 and ((x >= 8 and x < 38) or (x >= 53 and x < 91));
            pixel.* = if (stamp or text) 15 else @intCast(150 + x);
        }
    }

    // Room for one output raster and the larger of the two column buffers.
    var storage: [w * h + 16 * w + 16]u8 = undefined;
    inline for (.{ true, false }) |adaptive| {
        var fba = std.heap.FixedBufferAllocator.init(&storage);
        const a = fba.allocator();
        const bin = if (adaptive) try sauvola(a, img, .{}) else try nlbin(a, img, .{});
        defer bin.deinit(a);
        for (img.pixels, bin.pixels) |src, dst| {
            try std.testing.expectEqual(@as(u8, if (src == 15) 0 else 255), dst);
        }
    }
}

test "adaptive windows clip at the page edges even for extreme radii" {
    const a = std.testing.allocator;
    const img = try Image.GrayImage.init(a, 1, 3);
    defer img.deinit(a);
    @memcpy(img.pixels, &[_]u8{ 0, 95, 255 });

    const single = try sauvola(a, img, .{ .window_radius = 0 });
    defer single.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 0, 255, 255 }, single.pixels);

    const page = try sauvola(a, img, .{ .window_radius = std.math.maxInt(u32) });
    defer page.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 255 }, page.pixels);

    const uniform = try nlbin(a, img, .{ .bg_radius = 0 });
    defer uniform.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 255, 255, 255 }, uniform.pixels);
}
