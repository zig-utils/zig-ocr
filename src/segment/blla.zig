//! Neural baseline segmentation (`blla`) running Kraken VGSL U-Net heatmap models
//! and extracting baseline polylines + bounding boxes via peak tracing.
const std = @import("std");
const Image = @import("../image/Image.zig");
const Tensor = @import("../tensor/Tensor.zig").Tensor;
const ops = @import("../tensor/ops.zig");
const Network = @import("../model/Network.zig").Network;
const Point = @import("../preprocess/dewarp.zig").Point;
const types = @import("types.zig");
const pageseg = @import("pageseg.zig");

/// Run a neural baseline segmentation model (`blla`) on `img`, extracting baseline
/// polylines from channel 0 heatmap peaks (falling back cleanly to classical `pageseg`
/// if no peaks exceed threshold).
pub fn segmentWithModel(
    allocator: std.mem.Allocator,
    net: *const Network,
    img: Image.GrayImage,
    threshold: f32,
) !types.Segmentation {
    // Resize page proportionally to model's expected max dimension (typically <= 1800px).
    const target_h: u32 = if (net.input_height > 0) @intCast(net.input_height) else @min(img.height, 1200);
    const scale = @as(f32, @floatFromInt(target_h)) / @as(f32, @floatFromInt(img.height));
    const target_w: u32 = @max(16, @as(u32, @intFromFloat(@round(@as(f32, @floatFromInt(img.width)) * scale))));

    const resized = try img.resizeBilinear(allocator, target_w, target_h);
    defer resized.deinit(allocator);

    const floats = try resized.toFloatNormalized(allocator, true);
    defer allocator.free(floats);

    var input = try Tensor.init(allocator, .{ .n = 1, .c = 1, .h = target_h, .w = target_w });
    defer input.deinit(allocator);
    @memcpy(input.data, floats);

    const fwd = try net.forward(allocator, input, null);
    defer fwd.logits.deinit(allocator);

    const hm_h = fwd.logits.shape.h;
    const hm_w = fwd.logits.shape.w;
    if (hm_h == 0 or hm_w == 0) return pageseg.segment(allocator, img, .{ .mode = .auto });

    // Apply sigmoid to baseline heatmap channel 0 and trace contiguous horizontal ridges.
    const sy = @as(f32, @floatFromInt(img.height)) / @as(f32, @floatFromInt(hm_h));
    const sx = @as(f32, @floatFromInt(img.width)) / @as(f32, @floatFromInt(hm_w));

    var lines: std.ArrayList(types.TextLine) = .empty;
    errdefer {
        for (lines.items) |l| l.deinit(allocator);
        lines.deinit(allocator);
    }

    const row_active = try allocator.alloc(bool, hm_h);
    defer allocator.free(row_active);
    for (0..hm_h) |y| {
        var hits: usize = 0;
        for (0..hm_w) |x| {
            if (ops.sigmoidScalar(fwd.logits.at(0, 0, y, x)) >= threshold) hits += 1;
        }
        row_active[y] = hits >= 4;
    }

    var in_ridge = false;
    var ry0: usize = 0;
    for (0..hm_h) |y| {
        if (row_active[y] and !in_ridge) {
            in_ridge = true;
            ry0 = y;
        } else if (!row_active[y] and in_ridge) {
            in_ridge = false;
            try extractRidgeLine(allocator, fwd.logits, ry0, y, sx, sy, img.width, img.height, threshold, &lines);
        }
    }
    if (in_ridge) {
        try extractRidgeLine(allocator, fwd.logits, ry0, hm_h, sx, sy, img.width, img.height, threshold, &lines);
    }

    if (lines.items.len == 0) return pageseg.segment(allocator, img, .{ .mode = .auto });

    for (lines.items, 0..) |*l, i| l.id = @intCast(i);
    return .{ .width = img.width, .height = img.height, .lines = try lines.toOwnedSlice(allocator) };
}

fn extractRidgeLine(
    allocator: std.mem.Allocator,
    logits: Tensor,
    ry0: usize,
    ry1: usize,
    sx: f32,
    sy: f32,
    img_w: u32,
    img_h: u32,
    threshold: f32,
    out: *std.ArrayList(types.TextLine),
) !void {
    const hm_w = logits.shape.w;
    var pts: std.ArrayList(Point) = .empty;
    errdefer pts.deinit(allocator);

    var min_x: u32 = img_w;
    var max_x: u32 = 0;
    var min_y: u32 = img_h;
    var max_y: u32 = 0;

    for (0..hm_w) |x| {
        var best_v: f32 = threshold;
        var best_y: ?usize = null;
        for (ry0..ry1) |y| {
            const v = ops.sigmoidScalar(logits.at(0, 0, y, x));
            if (v >= best_v) {
                best_v = v;
                best_y = y;
            }
        }
        if (best_y) |by| {
            const px: f32 = (@as(f32, @floatFromInt(x)) + 0.5) * sx;
            const py: f32 = (@as(f32, @floatFromInt(by)) + 0.5) * sy;
            try pts.append(allocator, .{ .x = px, .y = py });
            const ix: u32 = @min(img_w - 1, @as(u32, @intFromFloat(px)));
            const iy: u32 = @min(img_h - 1, @as(u32, @intFromFloat(py)));
            if (ix < min_x) min_x = ix;
            if (ix > max_x) max_x = ix;
            if (iy < min_y) min_y = iy;
            if (iy > max_y) max_y = iy;
        }
    }
    if (pts.items.len < 2 or max_x <= min_x) {
        pts.deinit(allocator);
        return;
    }

    const pad_up: u32 = @max(18, (max_y - min_y + 1) * 3);
    const pad_dn: u32 = @max(8, (max_y - min_y + 1));
    const y0 = if (min_y > pad_up) min_y - pad_up else 0;
    const y1 = @min(img_h, max_y + pad_dn);

    try out.append(allocator, .{
        .id = 0,
        .bbox = .{ .x = min_x, .y = y0, .w = max_x - min_x + 1, .h = @max(1, y1 - y0) },
        .baseline = try pts.toOwnedSlice(allocator),
    });
}
