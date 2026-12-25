//! High-speed pure-Zig document binarization:
//! - O(1)/pixel Sauvola & Wolf-Jolion via Summed-Area Tables (integral images)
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
    const total: f64 = @floatFromInt(img.pixels.len);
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

/// O(1)/pixel Sauvola adaptive binarization using 64-bit integer Summed-Area Tables.
pub fn sauvola(allocator: std.mem.Allocator, img: Image.GrayImage, opts: SauvolaOptions) !Image.GrayImage {
    const w: usize = img.width;
    const h: usize = img.height;
    const stride = w + 1;

    const integral = try allocator.alloc(u64, (h + 1) * stride);
    defer allocator.free(integral);
    const integral_sq = try allocator.alloc(u64, (h + 1) * stride);
    defer allocator.free(integral_sq);
    @memset(integral[0..stride], 0);
    @memset(integral_sq[0..stride], 0);

    for (0..h) |y| {
        var row_s: u64 = 0;
        var row_sq: u64 = 0;
        const cur = (y + 1) * stride;
        const prev = y * stride;
        integral[cur] = 0;
        integral_sq[cur] = 0;
        const srow = img.row(@intCast(y));
        for (0..w) |x| {
            const v: u64 = srow[x];
            row_s += v;
            row_sq += v * v;
            integral[cur + x + 1] = integral[prev + x + 1] + row_s;
            integral_sq[cur + x + 1] = integral_sq[prev + x + 1] + row_sq;
        }
    }

    var out = try Image.GrayImage.init(allocator, img.width, img.height);
    const rad: usize = opts.window_radius;
    const k_f: f32 = @floatCast(opts.k);
    const inv_r: f32 = @floatCast(1.0 / opts.r);
    for (0..h) |y| {
        const y0 = if (y > rad) y - rad else 0;
        const y1 = @min(h, y + rad + 1);
        const y0_off = y0 * stride;
        const y1_off = y1 * stride;
        const dy_len = y1 - y0;
        const srow = img.row(@intCast(y));
        const drow = out.rowMut(@intCast(y));
        for (0..w) |x| {
            const x0 = if (x > rad) x - rad else 0;
            const x1 = @min(w, x + rad + 1);
            const inv_area: f32 = 1.0 / @as(f32, @floatFromInt((x1 - x0) * dy_len));

            const s: f32 = @floatFromInt(integral[y1_off + x1] + integral[y0_off + x0] - integral[y0_off + x1] - integral[y1_off + x0]);
            const sq: f32 = @floatFromInt(integral_sq[y1_off + x1] + integral_sq[y0_off + x0] - integral_sq[y0_off + x1] - integral_sq[y1_off + x0]);
            const mean = s * inv_area;
            const variance = @max(0.0, sq * inv_area - mean * mean);
            const thresh = mean * (1.0 + k_f * (@sqrt(variance) * inv_r - 1.0));
            drow[x] = if (@as(f32, @floatFromInt(srow[x])) <= thresh) 0 else 255;
        }
    }
    return out;
}

/// Kraken-compatible nonlinear adaptive binarization (`nlbin`).
/// Normalizes illumination via fast integer integral-image background estimation,
/// applies percentile contrast scaling (lo..hi), and thresholds cleanly.
pub fn nlbin(allocator: std.mem.Allocator, img: Image.GrayImage, opts: NlbinOptions) !Image.GrayImage {
    const w: usize = img.width;
    const h: usize = img.height;
    const stride = w + 1;

    // 1. Fast local background estimate via integer integral-image box filter.
    const integral = try allocator.alloc(u64, (h + 1) * stride);
    defer allocator.free(integral);
    @memset(integral[0..stride], 0);
    for (0..h) |y| {
        var acc: u64 = 0;
        const cur = (y + 1) * stride;
        const prev = y * stride;
        integral[cur] = 0;
        const srow = img.row(@intCast(y));
        for (0..w) |x| {
            acc += srow[x];
            integral[cur + x + 1] = integral[prev + x + 1] + acc;
        }
    }

    var flat = try Image.GrayImage.init(allocator, img.width, img.height);
    defer flat.deinit(allocator);
    const rad: usize = opts.bg_radius;
    for (0..h) |y| {
        const y0 = if (y > rad) y - rad else 0;
        const y1 = @min(h, y + rad + 1);
        const y0_off = y0 * stride;
        const y1_off = y1 * stride;
        const dy_len = y1 - y0;
        const srow = img.row(@intCast(y));
        const drow = flat.rowMut(@intCast(y));
        for (0..w) |x| {
            const x0 = if (x > rad) x - rad else 0;
            const x1 = @min(w, x + rad + 1);
            const sum = integral[y1_off + x1] + integral[y0_off + x0] - integral[y0_off + x1] - integral[y1_off + x0];
            const bg: f32 = @as(f32, @floatFromInt(sum)) / @as(f32, @floatFromInt((x1 - x0) * dy_len));
            const diff = @as(f32, @floatFromInt(srow[x])) - bg + 220.0;
            drow[x] = @intFromFloat(std.math.clamp(@round(diff), 0.0, 255.0));
        }
    }

    // 2. Percentile stretch on illumination-flattened image.
    const lo = flat.percentile(opts.lo_percentile);
    const hi = flat.percentile(opts.hi_percentile);
    const span = hi - lo;

    var out = try Image.GrayImage.init(allocator, img.width, img.height);
    if (span < 10.0) {
        // Nearly uniform / blank frame -> all white paper.
        @memset(out.pixels, 255);
        return out;
    }

    const cutoff = lo + span * @as(f64, opts.threshold);
    for (flat.pixels, 0..) |px, i| {
        out.pixels[i] = if (@as(f64, @floatFromInt(px)) <= cutoff) 0 else 255;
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
