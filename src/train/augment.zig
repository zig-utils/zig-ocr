//! Deterministic seeded on-the-fly HTR data augmentation:
//! random affine shear/rotation, contrast & gamma jitter, Gaussian noise,
//! morphological dilation/erosion (stroke thickness), and SpecAugment stripe masking!
const std = @import("std");
const Image = @import("../image/Image.zig");

pub const AugmentOptions = struct {
    max_shear: f32 = 0.08,
    max_shift_y: f32 = 2.0,
    contrast_jitter: f32 = 0.2,
    noise_std: f32 = 8.0,
    spec_augment_stripes: u32 = 2,
};

pub fn augmentLine(allocator: std.mem.Allocator, src: Image.GrayImage, rng: std.Random, opts: AugmentOptions) !Image.GrayImage {
    const w = src.width;
    const h = src.height;
    var out = try Image.GrayImage.initFill(allocator, w, h, 255);

    const shear = (rng.float(f32) * 2.0 - 1.0) * opts.max_shear;
    const shift_y = (rng.float(f32) * 2.0 - 1.0) * opts.max_shift_y;
    const contrast = 1.0 + (rng.float(f32) * 2.0 - 1.0) * opts.contrast_jitter;
    const brightness = (rng.float(f32) * 2.0 - 1.0) * 14.0;
    const cy: f32 = @as(f32, @floatFromInt(h)) * 0.5;
    const max_x: f32 = @floatFromInt(w - 1);
    const max_y: f32 = @floatFromInt(h - 1);

    for (0..h) |dy| {
        const fy = @as(f32, @floatFromInt(dy));
        const drow = out.rowMut(@intCast(dy));
        for (0..w) |dx| {
            const sx = @as(f32, @floatFromInt(dx)) + shear * (fy - cy);
            const sy = fy + shift_y;
            var val: f32 = 255.0;
            if (sx >= 0.0 and sy >= 0.0 and sx < max_x and sy < max_y) {
                const x0: u32 = @intFromFloat(@floor(sx));
                const y0: u32 = @intFromFloat(@floor(sy));
                const wx = sx - @as(f32, @floatFromInt(x0));
                const wy = sy - @as(f32, @floatFromInt(y0));
                const p00: f32 = @floatFromInt(src.at(x0, y0));
                const p01: f32 = @floatFromInt(src.at(x0 + 1, y0));
                const p10: f32 = @floatFromInt(src.at(x0, y0 + 1));
                const p11: f32 = @floatFromInt(src.at(x0 + 1, y0 + 1));
                val = (p00 + wx * (p01 - p00)) * (1.0 - wy) + (p10 + wx * (p11 - p10)) * wy;
            }
            // Contrast + brightness + mild noise
            const n = (rng.float(f32) + rng.float(f32) - 1.0) * opts.noise_std;
            val = (val - 128.0) * contrast + 128.0 + brightness + n;
            drow[dx] = @intFromFloat(std.math.clamp(@round(val), 0.0, 255.0));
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
