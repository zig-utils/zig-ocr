//! Kraken-compatible `CenterNormalizer` line dewarping AND baseline-polygon
//! strip rectification for curved handwritten text lines.
const std = @import("std");
const Image = @import("../image/Image.zig");

pub const Point = struct {
    x: f32,
    y: f32,
};

/// Kraken `CenterNormalizer` (matching `kraken/lib/lineest.py`):
/// Estimates smoothed ink center-of-mass curve along X and remaps the text line
/// to `target_height` with normalized x-height and aspect ratio.
pub fn centerNormalize(allocator: std.mem.Allocator, img: Image.GrayImage, target_height: u32) !Image.GrayImage {
    if (target_height == 0 or img.height == 0 or img.width == 0) return error.InvalidDimensions;

    const h: usize = img.height;
    const w: usize = img.width;

    // 1. Invert into foreground intensity [0, 1] and compute vertical center-of-mass per column.
    const center = try allocator.alloc(f32, w);
    defer allocator.free(center);
    const weight = try allocator.alloc(f32, w);
    defer allocator.free(weight);

    const bg = img.percentile(90.0);
    const scale_inv: f32 = if (bg > 20.0) @floatCast(1.0 / bg) else (1.0 / 255.0);

    var global_num: f64 = 0.0;
    var global_den: f64 = 0.0;
    for (0..w) |x| {
        var num: f64 = 0.0;
        var den: f64 = 0.0;
        for (0..h) |y| {
            const px: f32 = @floatFromInt(img.at(@intCast(x), @intCast(y)));
            const fg: f32 = @max(0.0, 1.0 - px * scale_inv);
            if (fg > 0.15) {
                num += @as(f64, fg) * @as(f64, @floatFromInt(y));
                den += @as(f64, fg);
            }
        }
        weight[x] = @floatCast(den);
        center[x] = if (den > 0.5) @floatCast(num / den) else @as(f32, @floatFromInt(h)) * 0.5;
        global_num += num;
        global_den += den;
    }

    const default_center: f32 = if (global_den > 1.0)
        @floatCast(global_num / global_den)
    else
        @as(f32, @floatFromInt(h)) * 0.5;

    // Smooth center curve using a wide moving Gaussian/box kernel (sigma ~ 2 * h, matching Kraken).
    const smooth_center = try allocator.alloc(f32, w);
    defer allocator.free(smooth_center);
    const radius: usize = @max(4, @min(w, h));
    for (0..w) |x| {
        const x0 = if (x > radius) x - radius else 0;
        const x1 = @min(w, x + radius + 1);
        var s_num: f64 = 0.0;
        var s_den: f64 = 0.0;
        for (x0..x1) |k| {
            s_num += @as(f64, center[k]) * @as(f64, weight[k]);
            s_den += @as(f64, weight[k]);
        }
        smooth_center[x] = if (s_den > 1e-3) @floatCast(s_num / s_den) else default_center;
    }

    // Estimate vertical spread `r` (mean absolute deviation from smoothed center).
    var mad_num: f64 = 0.0;
    var mad_den: f64 = 0.0;
    for (0..w) |x| {
        for (0..h) |y| {
            const px: f32 = @floatFromInt(img.at(@intCast(x), @intCast(y)));
            const fg: f32 = @max(0.0, 1.0 - px * scale_inv);
            if (fg > 0.15) {
                mad_num += @as(f64, fg) * @abs(@as(f64, @floatFromInt(y)) - @as(f64, smooth_center[x]));
                mad_den += @as(f64, fg);
            }
        }
    }
    const r: f32 = if (mad_den > 1.0)
        @max(@as(f32, @floatFromInt(h)) * 0.12, @as(f32, @floatCast(mad_num / mad_den)))
    else
        @as(f32, @floatFromInt(h)) * 0.25;

    // Remap vertically around `smooth_center[x]` covering [center - 2*range, center + 2*range].
    const half_span = @max(r * 2.5, @as(f32, @floatFromInt(h)) * 0.45);
    const scale_ratio = @as(f32, @floatFromInt(target_height)) / (2.0 * half_span);
    const dst_w: u32 = @max(16, @as(u32, @intFromFloat(@round(@as(f32, @floatFromInt(w)) * scale_ratio))));
    const bg_u8: u8 = @intFromFloat(std.math.clamp(@round(bg), 0.0, 255.0));

    var out = try Image.GrayImage.initFill(allocator, dst_w, target_height, bg_u8);
    const inv_scale_x = @as(f32, @floatFromInt(w)) / @as(f32, @floatFromInt(dst_w));
    const max_x: f32 = @floatFromInt(w - 1);
    const max_y: f32 = @floatFromInt(h - 1);

    for (0..dst_w) |dx| {
        const sx = std.math.clamp((@as(f32, @floatFromInt(dx)) + 0.5) * inv_scale_x - 0.5, 0.0, max_x);
        const sx_idx: usize = @intFromFloat(@round(sx));
        const c_y = smooth_center[sx_idx];

        for (0..target_height) |dy| {
            const frac = (@as(f32, @floatFromInt(dy)) + 0.5) / @as(f32, @floatFromInt(target_height)); // 0..1
            const sy = c_y + (frac - 0.5) * 2.0 * half_span;
            if (sy < 0.0 or sy >= max_y) continue;
            const x0: u32 = @intFromFloat(@floor(sx));
            const y0: u32 = @intFromFloat(@floor(sy));
            const x1: u32 = @min(x0 + 1, img.width - 1);
            const y1: u32 = @min(y0 + 1, img.height - 1);
            const wx = sx - @as(f32, @floatFromInt(x0));
            const wy = sy - @as(f32, @floatFromInt(y0));

            const p00: f32 = @floatFromInt(img.at(x0, y0));
            const p01: f32 = @floatFromInt(img.at(x1, y0));
            const p10: f32 = @floatFromInt(img.at(x0, y1));
            const p11: f32 = @floatFromInt(img.at(x1, y1));
            const val = (p00 + wx * (p01 - p00)) * (1.0 - wy) + (p10 + wx * (p11 - p10)) * wy;
            out.set(@intCast(dx), @intCast(dy), @intFromFloat(std.math.clamp(@round(val), 0.0, 255.0)));
        }
    }
    return out;
}

/// Rectify a curved text line along a baseline polyline into a flat horizontal strip
/// of height `target_height` using normal-ray sampling along arc length.
pub fn dewarpBaseline(
    allocator: std.mem.Allocator,
    img: Image.GrayImage,
    baseline: []const Point,
    ascender_px: f32,
    descender_px: f32,
    target_height: u32,
) !Image.GrayImage {
    if (baseline.len < 2 or target_height == 0) return error.InvalidDimensions;

    // Compute cumulative arc length along baseline polyline.
    var cum_len = try allocator.alloc(f32, baseline.len);
    defer allocator.free(cum_len);
    cum_len[0] = 0.0;
    for (1..baseline.len) |i| {
        const dx = baseline[i].x - baseline[i - 1].x;
        const dy = baseline[i].y - baseline[i - 1].y;
        cum_len[i] = cum_len[i - 1] + @sqrt(dx * dx + dy * dy);
    }
    const total_len = cum_len[baseline.len - 1];
    if (total_len < 2.0) return error.InvalidDimensions;

    const strip_h = @max(4.0, ascender_px + descender_px);
    const scale = @as(f32, @floatFromInt(target_height)) / strip_h;
    const dst_w: u32 = @max(8, @as(u32, @intFromFloat(@round(total_len * scale))));
    const bg_u8: u8 = @intFromFloat(std.math.clamp(@round(img.percentile(90.0)), 0.0, 255.0));

    var out = try Image.GrayImage.initFill(allocator, dst_w, target_height, bg_u8);
    const max_x: f32 = @floatFromInt(img.width - 1);
    const max_y: f32 = @floatFromInt(img.height - 1);

    var seg: usize = 0;
    for (0..dst_w) |dx| {
        const s = (@as(f32, @floatFromInt(dx)) + 0.5) / @as(f32, @floatFromInt(dst_w)) * total_len;
        while (seg + 1 < baseline.len - 1 and cum_len[seg + 1] < s) seg += 1;

        const seg_len = @max(1e-5, cum_len[seg + 1] - cum_len[seg]);
        const t = std.math.clamp((s - cum_len[seg]) / seg_len, 0.0, 1.0);
        const bx = baseline[seg].x + t * (baseline[seg + 1].x - baseline[seg].x);
        const by = baseline[seg].y + t * (baseline[seg + 1].y - baseline[seg].y);
        // Unit tangent & downward normal
        const tx = (baseline[seg + 1].x - baseline[seg].x) / seg_len;
        const ty = (baseline[seg + 1].y - baseline[seg].y) / seg_len;
        const nx = -ty;
        const ny = tx;

        for (0..target_height) |dy| {
            const frac = (@as(f32, @floatFromInt(dy)) + 0.5) / @as(f32, @floatFromInt(target_height));
            const offset = -ascender_px + frac * strip_h;
            const sx = bx + nx * offset;
            const sy = by + ny * offset;
            if (sx < 0.0 or sy < 0.0 or sx >= max_x or sy >= max_y) continue;
            const x0: u32 = @intFromFloat(@floor(sx));
            const y0: u32 = @intFromFloat(@floor(sy));
            const wx = sx - @as(f32, @floatFromInt(x0));
            const wy = sy - @as(f32, @floatFromInt(y0));
            const p00: f32 = @floatFromInt(img.at(x0, y0));
            const p01: f32 = @floatFromInt(img.at(x0 + 1, y0));
            const p10: f32 = @floatFromInt(img.at(x0, y0 + 1));
            const p11: f32 = @floatFromInt(img.at(x0 + 1, y0 + 1));
            const val = (p00 + wx * (p01 - p00)) * (1.0 - wy) + (p10 + wx * (p11 - p10)) * wy;
            out.set(@intCast(dx), @intCast(dy), @intFromFloat(std.math.clamp(@round(val), 0.0, 255.0)));
        }
    }
    return out;
}

test "centerNormalize and dewarpBaseline produce valid rectified strips" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 120, 48, 250);
    defer img.deinit(a);
    for (10..110) |x| {
        const y: u32 = 20 + @as(u32, @intCast(x / 20));
        img.set(@intCast(x), y, 20);
        img.set(@intCast(x), y + 1, 20);
    }

    const cn = try centerNormalize(a, img, 32);
    defer cn.deinit(a);
    try std.testing.expectEqual(@as(u32, 32), cn.height);
    try std.testing.expect(cn.width >= 16);

    const bl = [_]Point{ .{ .x = 10, .y = 20 }, .{ .x = 110, .y = 25 } };
    const dw = try dewarpBaseline(a, img, &bl, 12.0, 8.0, 32);
    defer dw.deinit(a);
    try std.testing.expectEqual(@as(u32, 32), dw.height);
    try std.testing.expect(dw.width >= 100);
}
