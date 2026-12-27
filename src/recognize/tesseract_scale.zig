//! Tesseract LSTM input resampling, before scanline contrast normalization.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;

// Leptonica's grayscale linear interpolator anchors the grid at the first
// sample and truncates coordinates to sixteenths of a source pixel.
const Axis = struct {
    last: u32,
    step: f32,

    fn init(src: u32, dst: u32) Axis {
        return .{ .last = src - 1, .step = @as(f32, @floatFromInt(16 * src)) / @as(f32, @floatFromInt(dst)) };
    }

    fn at(self: Axis, index: usize) struct { u32, u32, u32 } {
        const pos: u32 = @intFromFloat(self.step * @as(f32, @floatFromInt(index)));
        const lo = @min(pos >> 4, self.last);
        return .{ lo, @min(lo + 1, self.last), pos & 15 };
    }
};

pub fn linear(a: std.mem.Allocator, image: GrayImage, w: u32, h: u32) !GrayImage {
    var out = try GrayImage.init(a, w, h);
    const xs = Axis.init(image.width, w);
    const ys = Axis.init(image.height, h);
    // The dedicated 2x and 4x paths use shifts with no rounding bias.
    const bias: u32 = if (h == 2 * image.height or h == 4 * image.height) 0 else 128;
    for (0..h) |y| {
        const y0, const y1, const fy = ys.at(y);
        const top = image.row(y0);
        const bottom = image.row(y1);
        for (out.rowMut(@intCast(y)), 0..) |*dest, x| {
            const x0, const x1, const fx = xs.at(x);
            const u = top[x0] * (16 - fx) + top[x1] * fx;
            const v = bottom[x0] * (16 - fx) + bottom[x1] * fx;
            dest.* = @intCast((u * (16 - fy) + v * fy + bias) >> 8);
        }
    }
    return out;
}

test "linear scaling preserves the origin and repeats the final sample" {
    const a = std.testing.allocator;
    var pixels = [_]u8{ 0, 255, 128, 64 };
    const src: GrayImage = .{ .width = 2, .height = 2, .pixels = &pixels };
    const dst = try linear(a, src, 4, 4);
    defer dst.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{
        0,   127, 255, 255,
        64,  111, 159, 159,
        128, 96,  64,  64,
        128, 96,  64,  64,
    }, dst.pixels);
}

test "fractional scaling truncates sample coordinates and rounds intensities" {
    const a = std.testing.allocator;
    var pixels = [_]u8{ 0, 255 };
    const src: GrayImage = .{ .width = 1, .height = 2, .pixels = &pixels };
    const dst = try linear(a, src, 1, 3);
    defer dst.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 0, 159, 255 }, dst.pixels);
}
