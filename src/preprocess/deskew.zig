//! Projection-profile skew angle estimation and bilinear rotation deskewing.
const std = @import("std");
const Image = @import("../image/Image.zig");

/// Estimate page skew angle in degrees within `[-max_angle, +max_angle]` using
/// coarse-to-fine horizontal projection variance maximization.
pub fn estimateSkewDegrees(allocator: std.mem.Allocator, img: Image.GrayImage, max_angle: f32) !f32 {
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

    const bg = work.percentile(85.0);
    const thresh: u8 = @intFromFloat(@max(20.0, bg - 35.0));

    // Collect foreground coordinates (strided if very dense).
    var xs: std.ArrayList(f32) = .empty;
    defer xs.deinit(allocator);
    var ys: std.ArrayList(f32) = .empty;
    defer ys.deinit(allocator);
    const step: u32 = if (work.pixels.len > 200_000) 2 else 1;
    var y: u32 = 0;
    while (y < work.height) : (y += step) {
        const srow = work.row(y);
        var x: u32 = 0;
        while (x < work.width) : (x += step) {
            if (srow[x] < thresh) {
                try xs.append(allocator, @as(f32, @floatFromInt(x)) - cx);
                try ys.append(allocator, @as(f32, @floatFromInt(y)) - cy);
            }
        }
    }
    if (xs.items.len < 32) return 0.0;

    const proj = try allocator.alloc(u32, @intCast(h));
    defer allocator.free(proj);

    // Coarse pass (1.0 degree steps)
    var best_angle: f32 = 0.0;
    var best_score: f64 = -1.0;
    var a: f32 = -max_angle;
    while (a <= max_angle + 0.001) : (a += 1.0) {
        const sc = scoreAngle(xs.items, ys.items, cy, h, a, proj);
        if (sc > best_score) {
            best_score = sc;
            best_angle = a;
        }
    }

    // Fine pass (0.1 degree steps around best_angle)
    const fine_lo = @max(-max_angle, best_angle - 1.0);
    const fine_hi = @min(max_angle, best_angle + 1.0);
    a = fine_lo;
    while (a <= fine_hi + 0.001) : (a += 0.1) {
        const sc = scoreAngle(xs.items, ys.items, cy, h, a, proj);
        if (sc > best_score) {
            best_score = sc;
            best_angle = a;
        }
    }
    return best_angle;
}

fn scoreAngle(xs: []const f32, ys: []const f32, cy: f32, h: i32, angle_deg: f32, proj: []u32) f64 {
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
        const rv = @mulAdd(@Vector(8, f32), xv, ns_v, @mulAdd(@Vector(8, f32), yv, c_v, cy_v));
        const rarr: [8]f32 = rv;
        inline for (0..8) |k| {
            const ry: i32 = @intFromFloat(@floor(rarr[k]));
            if (ry >= 0 and ry < h) proj[@intCast(ry)] += 1;
        }
    }
    while (i < xs.len) : (i += 1) {
        const ry: i32 = @intFromFloat(@round(-xs[i] * s + ys[i] * c + cy));
        if (ry >= 0 and ry < h) proj[@intCast(ry)] += 1;
    }
    var sum_sq: u64 = 0;
    for (proj) |cnt| {
        const v: u64 = cnt;
        sum_sq += v * v;
    }
    return @floatFromInt(sum_sq);
}

/// Rotate grayscale image around its center by `angle_deg` (filling exposed corners with `bg_fill`).
pub fn rotateDegrees(allocator: std.mem.Allocator, img: Image.GrayImage, angle_deg: f32, bg_fill: u8) !Image.GrayImage {
    if (@abs(angle_deg) < 0.05) return img.clone(allocator);

    var out = try Image.GrayImage.initFill(allocator, img.width, img.height, bg_fill);
    const rad = -angle_deg * (std.math.pi / 180.0);
    const s = @sin(rad);
    const c = @cos(rad);
    const cx: f32 = @as(f32, @floatFromInt(img.width)) * 0.5;
    const cy: f32 = @as(f32, @floatFromInt(img.height)) * 0.5;
    const max_x: f32 = @floatFromInt(img.width - 1);
    const max_y: f32 = @floatFromInt(img.height - 1);

    for (0..img.height) |dy| {
        const fy = @as(f32, @floatFromInt(dy)) - cy;
        const drow = out.rowMut(@intCast(dy));
        var sx = -cx * c - fy * s + cx;
        var sy = -cx * s + fy * c + cy;
        for (0..img.width) |dx| {
            defer {
                sx += c;
                sy += s;
            }
            if (sx < 0 or sy < 0 or sx >= max_x or sy >= max_y) continue;
            const x0: u32 = @intFromFloat(sx);
            const y0: u32 = @intFromFloat(sy);
            const wx = sx - @as(f32, @floatFromInt(x0));
            const wy = sy - @as(f32, @floatFromInt(y0));

            const r0 = img.row(y0);
            const r1 = img.row(y0 + 1);
            const p00: f32 = @floatFromInt(r0[x0]);
            const p01: f32 = @floatFromInt(r0[x0 + 1]);
            const p10: f32 = @floatFromInt(r1[x0]);
            const p11: f32 = @floatFromInt(r1[x0 + 1]);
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
