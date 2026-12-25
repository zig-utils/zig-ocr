//! Deterministic seeded on-the-fly HTR data augmentation:
//! random affine shear/slant & slight rotation, contrast/gamma jitter, Gaussian noise,
//! morphological stroke dilation/erosion (microfilm exposure simulation), optional
//! synthetic dotted-baseline injection, and SpecAugment stripe masking!
const std = @import("std");
const Image = @import("../image/Image.zig");

pub const AugmentOptions = struct {
    max_shear: f32 = 0.12,
    max_angle_deg: f32 = 2.0,
    max_shift_y: f32 = 2.5,
    contrast_jitter: f32 = 0.22,
    noise_std: f32 = 9.0,
    morph_prob: f32 = 0.25,
    dotted_baseline_prob: f32 = 0.15,
    spec_augment_stripes: u32 = 2,
};

pub fn augmentLine(allocator: std.mem.Allocator, src: Image.GrayImage, rng: std.Random, opts: AugmentOptions) !Image.GrayImage {
    const w = src.width;
    const h = src.height;
    var out = try Image.GrayImage.initFill(allocator, w, h, 255);
    errdefer out.deinit(allocator);

    const shear = (rng.float(f32) * 2.0 - 1.0) * opts.max_shear;
    const angle_rad = ((rng.float(f32) * 2.0 - 1.0) * opts.max_angle_deg) * (std.math.pi / 180.0);
    const cos_a = @cos(angle_rad);
    const sin_a = @sin(angle_rad);
    const shift_y = (rng.float(f32) * 2.0 - 1.0) * opts.max_shift_y;
    const contrast = 1.0 + (rng.float(f32) * 2.0 - 1.0) * opts.contrast_jitter;
    const brightness = (rng.float(f32) * 2.0 - 1.0) * 14.0;
    const cx: f32 = @as(f32, @floatFromInt(w)) * 0.5;
    const cy: f32 = @as(f32, @floatFromInt(h)) * 0.5;
    const max_x: f32 = @floatFromInt(w - 1);
    const max_y: f32 = @floatFromInt(h - 1);

    for (0..h) |dy| {
        const fy = @as(f32, @floatFromInt(dy)) - cy;
        const drow = out.rowMut(@intCast(dy));
        for (0..w) |dx| {
            const fx = @as(f32, @floatFromInt(dx)) - cx;
            // Combined slight rotation + cursive horizontal shear + vertical shift.
            const rx = fx * cos_a - fy * sin_a + shear * fy + cx;
            const ry = fx * sin_a + fy * cos_a + cy + shift_y;
            var val: f32 = 255.0;
            if (rx >= 0.0 and ry >= 0.0 and rx < max_x and ry < max_y) {
                const x0: u32 = @intFromFloat(@floor(rx));
                const y0: u32 = @intFromFloat(@floor(ry));
                const wx = rx - @as(f32, @floatFromInt(x0));
                const wy = ry - @as(f32, @floatFromInt(y0));
                const p00: f32 = @floatFromInt(src.at(x0, y0));
                const p01: f32 = @floatFromInt(src.at(x0 + 1, y0));
                const p10: f32 = @floatFromInt(src.at(x0, y0 + 1));
                const p11: f32 = @floatFromInt(src.at(x0 + 1, y0 + 1));
                val = (p00 + wx * (p01 - p00)) * (1.0 - wy) + (p10 + wx * (p11 - p10)) * wy;
            }
            const n = (rng.float(f32) + rng.float(f32) - 1.0) * opts.noise_std;
            val = (val - 128.0) * contrast + 128.0 + brightness + n;
            drow[dx] = @intFromFloat(std.math.clamp(@round(val), 0.0, 255.0));
        }
    }

    // Random 3x3 morphological ink dilation (thicker strokes) or erosion (fainter strokes).
    if (opts.morph_prob > 0.0 and w >= 8 and h >= 8 and rng.float(f32) < opts.morph_prob) {
        const dilate_ink = rng.boolean(); // true -> min filter (darker/thicker), false -> max filter (thinner)
        var tmp = try out.clone(allocator);
        defer tmp.deinit(allocator);
        for (1..h - 1) |y| {
            const drow = out.rowMut(@intCast(y));
            for (1..w - 1) |x| {
                const xu: u32 = @intCast(x);
                const yu: u32 = @intCast(y);
                var best = tmp.at(xu, yu);
                const nb = [4]u8{ tmp.at(xu - 1, yu), tmp.at(xu + 1, yu), tmp.at(xu, yu - 1), tmp.at(xu, yu + 1) };
                for (nb) |v| {
                    best = if (dilate_ink) @min(best, v) else @max(best, v);
                }
                // Blend 50% with original so strokes change subtly rather than harshly.
                drow[x] = @intCast((@as(u16, drow[x]) + @as(u16, best)) / 2);
            }
        }
    }

    // Optional synthetic faint archival dotted baseline (makes HTR robust to pre-printed card dots!).
    if (opts.dotted_baseline_prob > 0.0 and w > 40 and h > 16 and rng.float(f32) < opts.dotted_baseline_prob) {
        const by: u32 = @intCast((h * 72) / 100);
        const step: u32 = 6 + rng.uintLessThan(u32, 6);
        const dot_val: u8 = @intCast(100 + rng.uintLessThan(u32, 75));
        var x: u32 = 2;
        while (x + 2 < w) : (x += step) {
            out.set(x, by, @min(out.at(x, by), dot_val));
            out.set(x + 1, by, @min(out.at(x + 1, by), dot_val));
        }
    }

    // Mild SpecAugment-style vertical cutout masking (up to 4px wide) with 30% probability.
    if (opts.spec_augment_stripes > 0 and w > 32 and rng.float(f32) < 0.30) {
        const n_stripes = rng.uintLessThan(u32, opts.spec_augment_stripes) + 1;
        for (0..n_stripes) |_| {
            const sw = rng.uintLessThan(u32, 4) + 1;
            const sx = rng.uintLessThan(u32, w - sw);
            for (0..h) |y| {
                const drow = out.rowMut(@intCast(y));
                for (sx..sx + sw) |x| drow[x] = 255;
            }
        }
    }

    return out;
}
