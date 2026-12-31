//! Estimate uneven illumination on a horizontal line before contrast stretch.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;

// Match the upper paper percentile of the line cleaner. Dark glyphs
// and isolated bright specks should not determine the local white point.
fn paper(src: GrayImage, left: u32, right: u32) u8 {
    var hist: [256]u32 = @splat(0);
    for (0..src.height) |y| {
        for (src.row(@intCast(y))[left..right]) |v| hist[v] += 1;
    }
    var count: u32 = 0;
    const rank = (right - left) * src.height * 12 / 100;
    var i: u8 = 255;
    while (i > 0) : (i -= 1) {
        count += hist[i];
        if (count > rank) return i;
    }
    return 0;
}

/// Model shading as a multiplicative gain. Require both the dark and
/// light paper levels to persist for a line height. A single dark tile
/// may be a glyph or a divider. Leave uniformly lit lines untouched.
pub fn level(a: std.mem.Allocator, src: GrayImage) !?GrayImage {
    if (src.height < 8 or src.width < 3 * src.height) return null;
    const n = (2 * src.width + src.height / 2) / src.height;
    var scratch: [128]u8 = undefined;
    const white = if (n <= scratch.len) scratch[0..n] else try a.alloc(u8, n);
    defer if (n > scratch.len) a.free(white);
    var dark: u32 = 255;
    var light: u32 = 0;
    var left: u32 = 0;
    for (white, 0..) |*v, i| {
        const right = @as(u32, @intCast(i + 1)) * src.width / n;
        v.* = paper(src, left, right);
        if (i > 0) {
            dark = @min(dark, @max(v.*, white[i - 1]));
            light = @max(light, @min(v.*, white[i - 1]));
        }
        left = right;
    }
    // Limit the ratio of paper levels to two stops. Require a third of the
    // illuminated paper level in variation before correcting the line.
    if (dark * 4 < light or dark * 3 >= light * 2) return null;
    var out = try GrayImage.init(a, src.width, src.height);
    // Interpolate between tile centers, extending the endpoints. Fixed
    // point gain keeps division out of the per-pixel loop.
    const span = 2 * src.width;
    for (0..src.width) |x| {
        const pos = ((2 * @as(u32, @intCast(x)) + 1) * n) -| src.width;
        const i = pos / span;
        const frac = pos % span;
        const bg = white[i] * (span - frac) + white[@min(i + 1, n - 1)] * frac;
        const gain = (255 * 65536 * @as(u64, span)) / @max(bg, dark * span);
        for (0..src.height) |y| {
            const k = y * src.width + x;
            out.pixels[k] = @intCast(@min(255, (src.pixels[k] * gain + 32768) >> 16));
        }
    }
    return out;
}

test "shaded strokes retain their reflectance across tile boundaries" {
    const a = std.testing.allocator;
    var img = try GrayImage.init(a, 80, 16);
    defer img.deinit(a);
    for (0..img.height) |y| {
        for (img.rowMut(@intCast(y)), 0..) |*px, x| {
            const white: u8 = if (x < 40) 100 else 200;
            px.* = if (y == 0) 255 else if (y < 5) white / 4 else white;
        }
    }
    const flat = (try level(a, img)).?;
    defer flat.deinit(a);
    try std.testing.expectEqual(64, flat.row(2)[0]);
    try std.testing.expectEqual(64, flat.row(2)[79]);
    try std.testing.expectEqual(255, flat.row(8)[0]);
    try std.testing.expectEqual(255, flat.row(8)[79]);
    try std.testing.expect(flat.row(8)[38] > flat.row(8)[39]);
    try std.testing.expectEqual(25, img.row(2)[0]);
}

test "a divider or uniformly dark line does not establish a paper gradient" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 1025, 12, 210);
    defer img.deinit(a);
    for (0..img.height) |y| @memset(img.rowMut(@intCast(y))[0..5], 90);
    try std.testing.expect(try level(a, img) == null);
    for (0..img.height) |y| @memset(img.rowMut(@intCast(y))[0..30], 0);
    try std.testing.expect(try level(a, img) == null);
    @memset(img.pixels, 0);
    try std.testing.expect(try level(a, img) == null);
}
