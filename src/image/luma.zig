//! Fixed-point BT.601 luma compatible with Pillow RGB to L conversion.
const std = @import("std");

const red = 19595;
const green = 38470;
const blue = 7471;
const half = 1 << 15;

pub inline fn rgb(r: u8, g: u8, b: u8) u8 {
    return @intCast((@as(u32, r) * red + @as(u32, g) * green + @as(u32, b) * blue + half) >> 16);
}

pub fn rgbRow(src: []const u8, dst: []u8) void {
    const w = dst.len;
    var x: usize = 0;
    const V = @Vector(8, u32);
    const wr: V = @splat(red);
    const wg: V = @splat(green);
    const wb: V = @splat(blue);
    const bias: V = @splat(half);
    while (x + 8 <= w) : (x += 8) {
        const p = src[x * 3 ..][0..24];
        const rv: V = .{ p[0], p[3], p[6], p[9], p[12], p[15], p[18], p[21] };
        const gv: V = .{ p[1], p[4], p[7], p[10], p[13], p[16], p[19], p[22] };
        const bv: V = .{ p[2], p[5], p[8], p[11], p[14], p[17], p[20], p[23] };
        const sum = rv * wr + gv * wg + bv * wb + bias;
        dst[x..][0..8].* = @as(@Vector(8, u8), @truncate(sum >> @splat(16)));
    }
    while (x < w) : (x += 1) dst[x] = rgb(src[3 * x], src[3 * x + 1], src[3 * x + 2]);
}

test "RGB luma matches Pillow at half-intensity boundaries in vector and tail lanes" {
    const pixels = [_]u8{ 0, 0, 250, 0, 4, 168, 0, 8, 86, 0, 14, 213, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 250, 255, 255, 5 };
    var gray: [10]u8 = undefined;
    rgbRow(&pixels, &gray);
    try std.testing.expectEqualSlices(u8, &.{ 28, 21, 14, 32, 255, 0, 76, 150, 28, 227 }, &gray);
    for (gray, 0..) |value, x| try std.testing.expectEqual(value, rgb(pixels[3 * x], pixels[3 * x + 1], pixels[3 * x + 2]));
}
