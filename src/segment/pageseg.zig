//! Multi-mode pure-Zig layout & text-line segmentation replacing BOTH Kraken's
//! classical `pageseg` AND Tesseract's `--psm 4 / 6 / 7 / 11` page segmentation modes!
const std = @import("std");
const Image = @import("../image/Image.zig");
const binarize = @import("../preprocess/binarize.zig");
const types = @import("types.zig");

pub const SegmentOptions = struct {
    mode: types.PageSegMode = .auto,
    direction: types.TextDirection = .horizontal_lr,
    min_line_height: u32 = 6,
    min_line_width: u32 = 8,
    pad_px: u32 = 4,
};

/// Segment a page or strip into ordered `TextLine` bounding boxes.
pub fn segment(allocator: std.mem.Allocator, img: Image.GrayImage, opts: SegmentOptions) !types.Segmentation {
    if (opts.mode == .line) {
        const lines = try allocator.alloc(types.TextLine, 1);
        lines[0] = .{
            .id = 0,
            .bbox = .{ .x = 0, .y = 0, .w = img.width, .h = img.height },
            .direction = opts.direction,
        };
        return .{ .width = img.width, .height = img.height, .direction = opts.direction, .lines = lines };
    }

    // Fast binarization for foreground projection & connected-component discovery.
    const bin = try binarize.sauvola(allocator, img, .{ .window_radius = 15, .k = 0.25 });
    defer bin.deinit(allocator);

    var lines: std.ArrayList(types.TextLine) = .empty;
    errdefer {
        for (lines.items) |l| l.deinit(allocator);
        lines.deinit(allocator);
    }

    switch (opts.mode) {
        .block, .column => {
            try extractHorizontalProjectionLines(allocator, bin, 0, bin.width, 0, bin.height, opts, &lines);
        },
        .sparse => {
            try extractSparseComponentLines(allocator, bin, opts, &lines);
        },
        .auto, .multi => {
            // Recursive X-Y cut: detect major vertical column gutters first, then extract lines per column.
            try xyCutRecursive(allocator, bin, 0, bin.width, 0, bin.height, 0, opts, &lines);
            if (opts.mode == .multi) {
                // Also run sparse component discovery to catch isolated numbers/stamps outside main blocks!
                try extractSparseComponentLines(allocator, bin, opts, &lines);
            }
        },
        .line => unreachable,
    }

    // Assign sequential reading-order IDs.
    for (lines.items, 0..) |*l, i| l.id = @intCast(i);

    return .{
        .width = img.width,
        .height = img.height,
        .direction = opts.direction,
        .lines = try lines.toOwnedSlice(allocator),
    };
}

fn xyCutRecursive(
    allocator: std.mem.Allocator,
    bin: Image.GrayImage,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
    depth: u32,
    opts: SegmentOptions,
    out: *std.ArrayList(types.TextLine),
) anyerror!void {
    if (x1 <= x0 + opts.min_line_width or y1 <= y0 + opts.min_line_height) return;

    // Look for wide vertical column gutter (white gap >= 3.5% of width, min 24px) at top levels.
    if (depth < 2 and (x1 - x0) >= 240) {
        const min_gutter: u32 = @max(24, (x1 - x0) / 28);
        const col_ink = try allocator.alloc(u32, x1 - x0);
        defer allocator.free(col_ink);
        @memset(col_ink, 0);
        for (y0..y1) |y| {
            const srow = bin.row(@intCast(y));
            for (x0..x1) |x| {
                if (srow[x] == 0) col_ink[x - x0] += 1;
            }
        }
        // Find widest near-empty vertical gutter inside middle 70% of region.
        const lo = (x1 - x0) * 15 / 100;
        const hi = (x1 - x0) * 85 / 100;
        var best_mid: ?u32 = null;
        var best_len: u32 = 0;
        var cur_start: u32 = lo;
        var in_gap = false;
        for (lo..hi) |rx| {
            const empty = col_ink[rx] <= 2;
            if (empty and !in_gap) {
                in_gap = true;
                cur_start = @intCast(rx);
            } else if (!empty and in_gap) {
                in_gap = false;
                const gl = @as(u32, @intCast(rx)) - cur_start;
                if (gl >= min_gutter and gl > best_len) {
                    best_len = gl;
                    best_mid = x0 + cur_start + gl / 2;
                }
            }
        }
        if (best_mid) |split_x| {
            if (opts.direction == .horizontal_rl) {
                try xyCutRecursive(allocator, bin, split_x, x1, y0, y1, depth + 1, opts, out);
                try xyCutRecursive(allocator, bin, x0, split_x, y0, y1, depth + 1, opts, out);
            } else {
                try xyCutRecursive(allocator, bin, x0, split_x, y0, y1, depth + 1, opts, out);
                try xyCutRecursive(allocator, bin, split_x, x1, y0, y1, depth + 1, opts, out);
            }
            return;
        }
    }

    try extractHorizontalProjectionLines(allocator, bin, x0, x1, y0, y1, opts, out);
}

fn extractHorizontalProjectionLines(
    allocator: std.mem.Allocator,
    bin: Image.GrayImage,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
    opts: SegmentOptions,
    out: *std.ArrayList(types.TextLine),
) !void {
    const h = y1 - y0;
    const row_ink = try allocator.alloc(u32, h);
    defer allocator.free(row_ink);
    for (0..h) |dy| {
        const srow = bin.row(y0 + @as(u32, @intCast(dy)));
        var cnt: u32 = 0;
        for (x0..x1) |x| {
            if (srow[x] == 0) cnt += 1;
        }
        row_ink[dy] = cnt;
    }

    const min_ink: u32 = @max(2, (x1 - x0) / 300);
    var in_line = false;
    var ly0: u32 = 0;
    for (0..h) |dy| {
        const active = row_ink[dy] >= min_ink;
        if (active and !in_line) {
            in_line = true;
            ly0 = y0 + @as(u32, @intCast(dy));
        } else if (!active and in_line) {
            in_line = false;
            const ly1 = y0 + @as(u32, @intCast(dy));
            try appendTightLine(allocator, bin, x0, x1, ly0, ly1, opts, out);
        }
    }
    if (in_line) {
        try appendTightLine(allocator, bin, x0, x1, ly0, y1, opts, out);
    }
}

fn appendTightLine(
    allocator: std.mem.Allocator,
    bin: Image.GrayImage,
    x0: u32,
    x1: u32,
    ly0: u32,
    ly1: u32,
    opts: SegmentOptions,
    out: *std.ArrayList(types.TextLine),
) !void {
    if (ly1 <= ly0 or (ly1 - ly0) < opts.min_line_height) return;
    // Skip solid horizontal divider rules (very wide dark bars > 80% solid across narrow height).
    var min_x: u32 = x1;
    var max_x: u32 = x0;
    var total_ink: u64 = 0;
    for (ly0..ly1) |y| {
        const srow = bin.row(@intCast(y));
        for (x0..x1) |x| {
            if (srow[x] == 0) {
                const xu: u32 = @intCast(x);
                if (xu < min_x) min_x = xu;
                if (xu > max_x) max_x = xu;
                total_ink += 1;
            }
        }
    }
    if (max_x <= min_x) return;
    const lw = max_x - min_x + 1;
    const lh = ly1 - ly0;
    if (lw < opts.min_line_width) return;
    // Reject solid black ruling lines (> 85% filled and aspect > 20).
    if (lw > lh * 20 and total_ink * 100 > @as(u64, lw) * @as(u64, lh) * 85) return;

    const px0 = if (min_x > opts.pad_px) min_x - opts.pad_px else 0;
    const py0 = if (ly0 > opts.pad_px) ly0 - opts.pad_px else 0;
    const px1 = @min(bin.width, max_x + 1 + opts.pad_px);
    const py1 = @min(bin.height, ly1 + opts.pad_px);

    try out.append(allocator, .{
        .id = 0,
        .bbox = .{ .x = px0, .y = py0, .w = px1 - px0, .h = py1 - py0 },
        .direction = opts.direction,
    });
}

/// Sparse text detector (Tesseract `--psm 11` equivalent): groups dilated ink clusters
/// into horizontal word/line spans so scattered card numbers & labels are never missed!
fn extractSparseComponentLines(
    allocator: std.mem.Allocator,
    bin: Image.GrayImage,
    opts: SegmentOptions,
    out: *std.ArrayList(types.TextLine),
) !void {
    // Coarse 4x4 grid occupancy to group glyphs into word/line blobs rapidly in O(W*H).
    const cell: u32 = 4;
    const gw = (bin.width + cell - 1) / cell;
    const gh = (bin.height + cell - 1) / cell;
    const grid = try allocator.alloc(u8, @as(usize, gw) * @as(usize, gh));
    defer allocator.free(grid);
    @memset(grid, 0);

    for (0..bin.height) |y| {
        const srow = bin.row(@intCast(y));
        const gy = y / cell;
        for (0..bin.width) |x| {
            if (srow[x] == 0) grid[gy * gw + (x / cell)] = 1;
        }
    }

    // Horizontal dilation by 3 cells (12px) to join letters within a word/field.
    const dil = try allocator.alloc(u8, grid.len);
    defer allocator.free(dil);
    @memset(dil, 0);
    for (0..gh) |gy| {
        for (0..gw) |gx| {
            if (grid[gy * gw + gx] == 0) continue;
            const lo = if (gx >= 3) gx - 3 else 0;
            const hi = @min(gw, gx + 4);
            for (lo..hi) |nx| dil[gy * gw + nx] = 1;
        }
    }

    // BFS connected components on dilated grid.
    const visited = try allocator.alloc(bool, grid.len);
    defer allocator.free(visited);
    @memset(visited, false);
    var queue: std.ArrayList(usize) = .empty;
    defer queue.deinit(allocator);

    for (0..gh) |sy| {
        for (0..gw) |sx| {
            const start = sy * gw + sx;
            if (dil[start] == 0 or visited[start]) continue;
            visited[start] = true;
            queue.clearRetainingCapacity();
            try queue.append(allocator, start);

            var min_gx = sx;
            var max_gx = sx;
            var min_gy = sy;
            var max_gy = sy;
            var head: usize = 0;
            while (head < queue.items.len) : (head += 1) {
                const cur = queue.items[head];
                const cy = cur / gw;
                const cx = cur % gw;
                if (cx < min_gx) min_gx = cx;
                if (cx > max_gx) max_gx = cx;
                if (cy < min_gy) min_gy = cy;
                if (cy > max_gy) max_gy = cy;

                const neighbors = [_][2]isize{ .{ -1, 0 }, .{ 1, 0 }, .{ 0, -1 }, .{ 0, 1 } };
                for (neighbors) |d| {
                    const nx_s = @as(isize, @intCast(cx)) + d[0];
                    const ny_s = @as(isize, @intCast(cy)) + d[1];
                    if (nx_s < 0 or ny_s < 0 or nx_s >= @as(isize, @intCast(gw)) or ny_s >= @as(isize, @intCast(gh))) continue;
                    const nidx = @as(usize, @intCast(ny_s)) * gw + @as(usize, @intCast(nx_s));
                    if (dil[nidx] != 0 and !visited[nidx]) {
                        visited[nidx] = true;
                        try queue.append(allocator, nidx);
                    }
                }
            }

            const bx = @as(u32, @intCast(min_gx)) * cell;
            const by = @as(u32, @intCast(min_gy)) * cell;
            const bw = @min(bin.width - bx, (@as(u32, @intCast(max_gx - min_gx + 1))) * cell);
            const bh = @min(bin.height - by, (@as(u32, @intCast(max_gy - min_gy + 1))) * cell);
            if (bw >= opts.min_line_width and bh >= opts.min_line_height and bh <= bin.height / 2) {
                const bbox = types.BBox{ .x = bx, .y = by, .w = bw, .h = bh };
                // Avoid adding duplicates that heavily overlap existing lines.
                var dup = false;
                for (out.items) |existing| {
                    if (iou(existing.bbox, bbox) > 0.6) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    try out.append(allocator, .{ .id = 0, .bbox = bbox, .direction = opts.direction });
                }
            }
        }
    }
}

fn iou(a: types.BBox, b: types.BBox) f32 {
    const x0 = @max(a.x, b.x);
    const y0 = @max(a.y, b.y);
    const x1 = @min(a.x + a.w, b.x + b.w);
    const y1 = @min(a.y + a.h, b.y + b.h);
    if (x1 <= x0 or y1 <= y0) return 0.0;
    const inter: f32 = @floatFromInt(@as(u64, x1 - x0) * @as(u64, y1 - y0));
    const area_a: f32 = @floatFromInt(@as(u64, a.w) * @as(u64, a.h));
    const area_b: f32 = @floatFromInt(@as(u64, b.w) * @as(u64, b.h));
    return inter / @max(1.0, area_a + area_b - inter);
}

test "pageseg segments multi-line synthetic document into ordered line boxes" {
    const a = std.testing.allocator;
    var page = try Image.GrayImage.initFill(a, 240, 120, 250);
    defer page.deinit(a);
    // Draw 3 distinct text lines.
    for ([_]u32{ 16, 52, 88 }) |ly| {
        for (ly..ly + 14) |y| {
            for (20..200) |x| {
                if ((x % 6) < 4) page.set(@intCast(x), @intCast(y), 25);
            }
        }
    }

    const seg = try segment(a, page, .{ .mode = .column });
    defer seg.deinit(a);
    try std.testing.expectEqual(@as(usize, 3), seg.lines.len);
    try std.testing.expect(seg.lines[0].bbox.y < seg.lines[1].bbox.y);
    try std.testing.expect(seg.lines[1].bbox.y < seg.lines[2].bbox.y);
}
