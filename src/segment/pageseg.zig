//! Multi-mode pure-Zig layout & text-line segmentation replacing BOTH Kraken's
//! classical `pageseg` AND Tesseract's `--psm 4 / 6 / 7 / 11` page segmentation modes!
//!
//! Includes:
//! - Automatic skew correction (`auto_deskew`) before line projection
//! - Solid horizontal/vertical form-rule suppression on the segmentation mask (prevents
//!   table borders and microfilm card dividers from fusing columns or text lines)
//! - Recursive X-Y cut for multi-column & 2-up microfilm pages
//! - Valley splitting for vertically merged double-lines (overlapping ascenders/descenders)
//! - Reading-order sorting (top-to-bottom, left-to-right within rows)
const std = @import("std");
const Image = @import("../image/Image.zig");
const binarize = @import("../preprocess/binarize.zig");
const deskew = @import("../preprocess/deskew.zig");
const types = @import("types.zig");

pub const SegmentOptions = struct {
    mode: types.PageSegMode = .auto,
    direction: types.TextDirection = .horizontal_lr,
    min_line_height: u32 = 6,
    min_line_width: u32 = 8,
    pad_px: u32 = 4,
    suppress_rules: bool = true,
    auto_deskew: bool = false,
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

    // Optional automatic deskew for tilted microfilm frames (when |angle| > 0.35°).
    var deskewed_opt: ?Image.GrayImage = null;
    defer if (deskewed_opt) |im| im.deinit(allocator);
    const seg_src = if (opts.auto_deskew and img.width >= 120 and img.height >= 120) blk: {
        const angle = try deskew.estimateSkewDegrees(allocator, img, 5.0);
        if (@abs(angle) > 0.35) {
            deskewed_opt = try deskew.rotateDegrees(allocator, img, -angle, 255);
            break :blk deskewed_opt.?;
        }
        break :blk img;
    } else img;

    // Fast O(1) integral-image Sauvola binarization (scale window to page resolution
    // so thick 300-DPI stamped digits like `6703343` never hollow out).
    const sauvola_rad: u32 = if (seg_src.width >= 1800) 24 else 15;
    var bin = try binarize.sauvola(allocator, seg_src, .{ .window_radius = sauvola_rad, .k = 0.25 });
    defer bin.deinit(allocator);

    // Remove solid dark microfilm/scanner borders and border-connected black frames
    // (including embedded frame-counter margins like `0500`/`0900`) before layout analysis!
    if (bin.width >= 160 and bin.height >= 160) {
        try maskDarkPageBorders(allocator, seg_src, &bin);
    }

    // Erase solid horizontal & vertical form rules on the segmentation mask so table
    // dividers and card borders never glue columns or lines together!
    if (opts.suppress_rules and bin.width >= 120 and bin.height >= 80) {
        try suppressFormRules(allocator, &bin);
    }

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
            try xyCutRecursive(allocator, bin, 0, bin.width, 0, bin.height, 0, opts, &lines);
            if (opts.mode == .multi) {
                try extractSparseComponentLines(allocator, bin, opts, &lines);
            }
        },
        .line => unreachable,
    }

    // Split any abnormally tall merged double-lines at their horizontal projection valley
    // BEFORE padding so `med_h` reflects true unpadded character height!
    if (lines.items.len >= 3) {
        try splitMergedDoubleLines(allocator, bin, opts, &lines);
    }

    // Tighten each final line box to its ink bounds and apply proportional white padding
    // so split halves never clip tall stamped digits (`6703343`) or German umlauts.
    if (opts.mode != .sparse) {
        padDetectedLines(bin, opts, lines.items);
    }

    for (lines.items, 0..) |*l, i| l.id = @intCast(i);

    return .{
        .width = seg_src.width,
        .height = seg_src.height,
        .direction = opts.direction,
        .lines = try lines.toOwnedSlice(allocator),
    };
}

/// Detect and erase solid dark scanner / microfilm borders surrounding a bright page
/// (including white film-counter digits embedded inside dark top/bottom borders and
/// tilted dark corner wedges touching the paper edge). Safe no-op on white-margin pages!
fn maskDarkPageBorders(allocator: std.mem.Allocator, gray: Image.GrayImage, bin: *Image.GrayImage) !void {
    const w = gray.width;
    const h = gray.height;
    const bg = gray.percentile(85.0);
    if (bg < 140.0) return;

    const bright_thresh: u8 = @intFromFloat(std.math.clamp(@min(145.0, bg - 55.0), 40.0, 200.0));
    // Real black microfilm borders & film divider bars have < 15% bright pixels (even with
    // white LED frame counters like `0922`), whereas paper rows with dense text stay >= 25% bright.
    const min_bright_cols: u32 = (w * 22) / 100;

    // 1. Find the largest contiguous vertical bright-paper span [top_y .. bot_y),
    //    bridging thin horizontal form rules (< min_bar_h) while breaking on genuine
    //    dark microfilm borders / LED frame counters (>= min_bar_h).
    const min_bar_h: u32 = @max(12, h / 45);
    var best_y0: u32 = 0;
    var best_y1: u32 = 0;
    var cur_y0: u32 = 0;
    var in_y = false;
    var dark_y_run: u32 = 0;
    for (0..h) |y_u| {
        const srow = gray.row(@intCast(y_u));
        var bright: u32 = 0;
        for (srow) |px| {
            if (px >= bright_thresh) bright += 1;
        }
        const is_bright = bright >= min_bright_cols;
        if (is_bright) {
            if (!in_y) {
                in_y = true;
                cur_y0 = @intCast(y_u);
            }
            dark_y_run = 0;
        } else if (in_y) {
            dark_y_run += 1;
            if (dark_y_run >= min_bar_h) {
                in_y = false;
                const y1_c: u32 = @as(u32, @intCast(y_u)) + 1 - dark_y_run;
                if (y1_c > cur_y0 and y1_c - cur_y0 > best_y1 - best_y0) {
                    best_y0 = cur_y0;
                    best_y1 = y1_c;
                }
                dark_y_run = 0;
            }
        }
    }
    if (in_y) {
        const y1_c = h - dark_y_run;
        if (y1_c > cur_y0 and y1_c - cur_y0 > best_y1 - best_y0) {
            best_y0 = cur_y0;
            best_y1 = y1_c;
        }
    }
    if (best_y1 <= best_y0 + (h * 35) / 100) return;
    const top_y = best_y0;
    const bot_y = best_y1;

    // 2. Find the largest contiguous horizontal bright-paper span [left_x .. right_x)
    //    over [top_y .. bot_y), bridging thin vertical form dividers (< min_bar_w) while
    //    breaking on wide black microfilm divider bars separating adjacent frames!
    const col_bright = try allocator.alloc(u32, w);
    defer allocator.free(col_bright);
    @memset(col_bright, 0);
    for (top_y..bot_y) |y_u| {
        const srow = gray.row(@intCast(y_u));
        for (srow, col_bright) |px, *cnt| {
            if (px >= bright_thresh) cnt.* += 1;
        }
    }
    const eff_h = bot_y - top_y;
    const min_col_bright: u32 = (eff_h * 22) / 100;
    const min_bar_w: u32 = @max(12, w / 45);

    var best_x0: u32 = 0;
    var best_x1: u32 = 0;
    var cur_x0: u32 = 0;
    var in_x = false;
    var dark_x_run: u32 = 0;
    for (0..w) |x_u| {
        const is_bright = col_bright[x_u] >= min_col_bright;
        if (is_bright) {
            if (!in_x) {
                in_x = true;
                cur_x0 = @intCast(x_u);
            }
            dark_x_run = 0;
        } else if (in_x) {
            dark_x_run += 1;
            if (dark_x_run >= min_bar_w) {
                in_x = false;
                const x1_c: u32 = @as(u32, @intCast(x_u)) + 1 - dark_x_run;
                if (x1_c > cur_x0 and x1_c - cur_x0 > best_x1 - best_x0) {
                    best_x0 = cur_x0;
                    best_x1 = x1_c;
                }
                dark_x_run = 0;
            }
        }
    }
    if (in_x) {
        const x1_c = w - dark_x_run;
        if (x1_c > cur_x0 and x1_c - cur_x0 > best_x1 - best_x0) {
            best_x0 = cur_x0;
            best_x1 = x1_c;
        }
    }
    if (best_x1 <= best_x0 + (w * 35) / 100) return;
    const left_x = best_x0;
    const right_x = best_x1;

    const trimmed_any = (top_y > 0 or bot_y < h or left_x > 0 or right_x < w);
    if (!trimmed_any) return;

    // Inset slightly (12px) past anti-aliased paper edge shadows when a dark border was present.
    const inset: u32 = 12;
    const bx0: u32 = if (left_x > 0) @min(w - 1, left_x + inset) else 0;
    const bx1: u32 = if (right_x < w) (if (right_x > inset) right_x - inset else 0) else w;
    const by0: u32 = if (top_y > 0) @min(h - 1, top_y + inset) else 0;
    const by1: u32 = if (bot_y < h) (if (bot_y > inset) bot_y - inset else 0) else h;
    if (bx1 <= bx0 + 64 or by1 <= by0 + 64) return;

    // Whiten everything outside the bright page bounding box.
    for (0..by0) |y| @memset(bin.rowMut(@intCast(y)), 255);
    for (by1..h) |y| @memset(bin.rowMut(@intCast(y)), 255);
    for (by0..by1) |y| {
        const drow = bin.rowMut(@intCast(y));
        if (bx0 > 0) @memset(drow[0..bx0], 255);
        if (bx1 < w) @memset(drow[bx1..w], 255);
    }

    // 3. Downsampled (4x4 cell) border-connected dark flood-fill inside [bx0..bx1, by0..by1)
    //    to erase tilted black corner wedges & edge shadows without touching interior text!
    const cell: u32 = 4;
    const cw = (bx1 - bx0 + cell - 1) / cell;
    const ch = (by1 - by0 + cell - 1) / cell;
    const dark_cell = try allocator.alloc(u8, @as(usize, cw) * @as(usize, ch));
    defer allocator.free(dark_cell);
    @memset(dark_cell, 0);

    for (0..ch) |gy| {
        const sy0 = by0 + @as(u32, @intCast(gy)) * cell;
        const sy1 = @min(by1, sy0 + cell);
        for (0..cw) |gx| {
            const sx0 = bx0 + @as(u32, @intCast(gx)) * cell;
            const sx1 = @min(bx1, sx0 + cell);
            var sum: u32 = 0;
            var cnt: u32 = 0;
            for (sy0..sy1) |sy| {
                const srow = gray.row(@intCast(sy));
                for (sx0..sx1) |sx| {
                    sum += srow[sx];
                    cnt += 1;
                }
            }
            if (cnt > 0 and sum < @as(u32, bright_thresh) * cnt) {
                dark_cell[gy * cw + gx] = 1;
            }
        }
    }

    const visited = try allocator.alloc(bool, dark_cell.len);
    defer allocator.free(visited);
    @memset(visited, false);
    var queue: std.ArrayList(usize) = .empty;
    defer queue.deinit(allocator);

    // Seed flood-fill from dark cells on the 4 perimeter edges of the trimmed card box.
    for (0..cw) |gx| {
        const top_i = gx;
        const bot_i = (ch - 1) * cw + gx;
        if (dark_cell[top_i] != 0 and !visited[top_i]) {
            visited[top_i] = true;
            try queue.append(allocator, top_i);
        }
        if (dark_cell[bot_i] != 0 and !visited[bot_i]) {
            visited[bot_i] = true;
            try queue.append(allocator, bot_i);
        }
    }
    for (0..ch) |gy| {
        const l_i = gy * cw;
        const r_i = gy * cw + (cw - 1);
        if (dark_cell[l_i] != 0 and !visited[l_i]) {
            visited[l_i] = true;
            try queue.append(allocator, l_i);
        }
        if (dark_cell[r_i] != 0 and !visited[r_i]) {
            visited[r_i] = true;
            try queue.append(allocator, r_i);
        }
    }

    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const cur = queue.items[head];
        const cy = cur / cw;
        const cx = cur % cw;
        const dirs = [_][2]isize{ .{ -1, 0 }, .{ 1, 0 }, .{ 0, -1 }, .{ 0, 1 } };
        for (dirs) |d| {
            const nx_s = @as(isize, @intCast(cx)) + d[0];
            const ny_s = @as(isize, @intCast(cy)) + d[1];
            if (nx_s < 0 or ny_s < 0 or nx_s >= @as(isize, @intCast(cw)) or ny_s >= @as(isize, @intCast(ch))) continue;
            const ni = @as(usize, @intCast(ny_s)) * cw + @as(usize, @intCast(nx_s));
            if (dark_cell[ni] != 0 and !visited[ni]) {
                visited[ni] = true;
                try queue.append(allocator, ni);
            }
        }
    }

    // Clear every border-connected dark cell + 1-cell halo on `bin`.
    for (queue.items) |ci| {
        const cy = ci / cw;
        const cx = ci % cw;
        const ry0 = if (cy > 0) by0 + @as(u32, @intCast(cy - 1)) * cell else by0;
        const ry1 = @min(by1, by0 + @as(u32, @intCast(cy + 2)) * cell);
        const rx0 = if (cx > 0) bx0 + @as(u32, @intCast(cx - 1)) * cell else bx0;
        const rx1 = @min(bx1, bx0 + @as(u32, @intCast(cx + 2)) * cell);
        for (ry0..ry1) |ry| {
            @memset(bin.rowMut(@intCast(ry))[rx0..rx1], 255);
        }
    }
}

/// Remove long thin solid horizontal & vertical ruling lines (thickness <= 6px) from the
/// binary mask using an immutable reference snapshot so erasure never cascades into text!
fn suppressFormRules(allocator: std.mem.Allocator, bin: *Image.GrayImage) !void {
    const w = bin.width;
    const h = bin.height;
    const min_h_run: u32 = @max(80, w / 4);
    const min_v_run: u32 = @max(60, h / 3);
    const max_thickness: u32 = 6;

    const orig = try bin.clone(allocator);
    defer orig.deinit(allocator);

    // 1. Horizontal rules: contiguous dark runs >= min_h_run whose local vertical thickness <= max_thickness.
    for (0..h) |y_u| {
        const y: u32 = @intCast(y_u);
        const orow = orig.row(y);
        const drow = bin.rowMut(y);
        var x: u32 = 0;
        while (x < w) {
            if (orow[x] != 0) {
                x += 1;
                continue;
            }
            const start = x;
            var gaps: u32 = 0;
            while (x < w) {
                if (orow[x] == 0) {
                    gaps = 0;
                    x += 1;
                } else if (gaps < 2) {
                    gaps += 1;
                    x += 1;
                } else break;
            }
            const end = x - gaps;
            if (end > start and (end - start) >= min_h_run) {
                for (start..end) |cx| {
                    var up: u32 = 0;
                    while (up <= max_thickness and y >= up and orig.at(@intCast(cx), y - up) == 0) up += 1;
                    var down: u32 = 1;
                    while (down <= max_thickness and y + down < h and orig.at(@intCast(cx), y + down) == 0) down += 1;
                    if (up + down - 1 <= max_thickness) drow[cx] = 255;
                }
            }
        }
    }

    // 2. Vertical rules: cache-friendly single row-major scan tracking contiguous vertical
    //    dark runs per column (replaces cache-thrashing column-major scan -> 5-10x faster on 300-DPI pages!).
    const run_start = try allocator.alloc(u32, w);
    defer allocator.free(run_start);
    const run_gap = try allocator.alloc(u8, w);
    defer allocator.free(run_gap);
    const in_run = try allocator.alloc(bool, w);
    defer allocator.free(in_run);
    @memset(run_start, 0);
    @memset(run_gap, 0);
    @memset(in_run, false);

    const eraseVerticalSpan = struct {
        fn run(orig_im: Image.GrayImage, bin_im: *Image.GrayImage, x: u32, start_y: u32, end_y: u32, max_t: u32, width: u32) void {
            for (start_y..end_y) |cy| {
                const cyu: u32 = @intCast(cy);
                const orow = orig_im.row(cyu);
                var left: u32 = 0;
                while (left <= max_t and x >= left and orow[x - left] == 0) left += 1;
                var right: u32 = 1;
                while (right <= max_t and x + right < width and orow[x + right] == 0) right += 1;
                if (left + right - 1 <= max_t) bin_im.set(x, cyu, 255);
            }
        }
    }.run;

    for (0..h) |y_u| {
        const y: u32 = @intCast(y_u);
        const orow = orig.row(y);
        for (0..w) |x_u| {
            const is_dark = orow[x_u] == 0;
            if (!in_run[x_u]) {
                if (is_dark) {
                    in_run[x_u] = true;
                    run_start[x_u] = y;
                    run_gap[x_u] = 0;
                }
            } else if (is_dark) {
                run_gap[x_u] = 0;
            } else if (run_gap[x_u] < 2) {
                run_gap[x_u] += 1;
            } else {
                const end_y = y - run_gap[x_u];
                if (end_y > run_start[x_u] and (end_y - run_start[x_u]) >= min_v_run) {
                    eraseVerticalSpan(orig, bin, @intCast(x_u), run_start[x_u], end_y, max_thickness, w);
                }
                in_run[x_u] = false;
                run_gap[x_u] = 0;
            }
        }
    }
    for (0..w) |x_u| {
        if (in_run[x_u]) {
            const end_y = h - run_gap[x_u];
            if (end_y > run_start[x_u] and (end_y - run_start[x_u]) >= min_v_run) {
                eraseVerticalSpan(orig, bin, @intCast(x_u), run_start[x_u], end_y, max_thickness, w);
            }
        }
    }
}

/// If a detected line box is > 2.15x the median line height, check its middle 50%
/// horizontal ink projection for a clear valley and split it into two lines.
fn splitMergedDoubleLines(
    allocator: std.mem.Allocator,
    bin: Image.GrayImage,
    opts: SegmentOptions,
    lines: *std.ArrayList(types.TextLine),
) !void {
    const heights = try allocator.alloc(u32, lines.items.len);
    defer allocator.free(heights);
    for (lines.items, 0..) |l, i| heights[i] = l.bbox.h;
    std.mem.sort(u32, heights, {}, std.sort.asc(u32));
    const med_h = heights[heights.len / 2];
    if (med_h < 10) return;
    // Only consider genuinely tall multi-line stacks (>= 2.15x median line height) so tall
    // bold stamped membership numbers (65-80px vs 30px Fraktur labels) are NEVER sliced in half!
    const split_thresh = (med_h * 215) / 100;

    var i: usize = 0;
    while (i < lines.items.len) {
        const l = lines.items[i];
        if (l.bbox.h < split_thresh or l.bbox.h < 24) {
            i += 1;
            continue;
        }

        const y0 = l.bbox.y;
        const y1 = @min(bin.height, l.bbox.y + l.bbox.h);
        const x0 = l.bbox.x;
        const x1 = @min(bin.width, l.bbox.x + l.bbox.w);
        const h = y1 - y0;
        const mid_lo = h / 4;
        const mid_hi = (h * 3) / 4;
        if (mid_hi <= mid_lo) {
            i += 1;
            continue;
        }

        var peak: u32 = 0;
        var min_ink: u32 = std.math.maxInt(u32);
        var min_dy: u32 = mid_lo;
        for (0..h) |dy| {
            const srow = bin.row(y0 + @as(u32, @intCast(dy)));
            var cnt: u32 = 0;
            for (x0..x1) |x| {
                if (srow[x] == 0) cnt += 1;
            }
            if (cnt > peak) peak = cnt;
            if (dy >= mid_lo and dy <= mid_hi and cnt < min_ink) {
                min_ink = cnt;
                min_dy = @intCast(dy);
            }
        }
        // Require a genuine inter-line valley (<= 28% of peak ink) so vertical stems of
        // bold stamped digits (75-105px, ~2.2-2.8x med_h) are NEVER guillotined in half,
        // while allowing <= 55% ONLY for giant >= 3.3x stacked double-lines (e.g. `p500` 162px)!
        const is_stacked = l.bbox.h >= (med_h * 330) / 100;
        if (peak > 4 and (min_ink * 100 <= peak * 28 or (is_stacked and min_ink * 100 <= peak * 55))) {
            const split_y = y0 + min_dy;
            const top_h = split_y - y0;
            const bot_h = y1 - split_y;
            if (top_h >= opts.min_line_height and bot_h >= opts.min_line_height) {
                lines.items[i].bbox.h = top_h;
                try lines.insert(allocator, i + 1, .{
                    .id = 0,
                    .bbox = .{ .x = x0, .y = split_y, .w = l.bbox.w, .h = bot_h },
                    .direction = l.direction,
                });
                // Re-inspect `i` in case top half itself still contains >= 2 lines (incl. i == 0!).
                if (top_h >= split_thresh) continue;
            }
        }
        i += 1;
    }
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

    // 0. Horizontal 2-up split first on tall multi-card frames (e.g. 2 index cards stacked
    //    vertically on one microfilm exposure): keeps top card's Left+Right columns together
    //    before moving to the bottom card!
    if (depth == 0 and (y1 - y0) >= 1200) {
        const h_span = y1 - y0;
        const row_ink = try allocator.alloc(u32, h_span);
        defer allocator.free(row_ink);
        var ry_lo: u32 = h_span;
        var ry_hi: u32 = 0;
        var tot_h_ink: u64 = 0;
        for (0..h_span) |dy| {
            const srow = bin.row(y0 + @as(u32, @intCast(dy)));
            var cnt: u32 = 0;
            for (x0..x1) |x| {
                if (srow[x] == 0) cnt += 1;
            }
            row_ink[dy] = cnt;
            if (cnt > 0) {
                const dyu: u32 = @intCast(dy);
                if (dyu < ry_lo) ry_lo = dyu;
                if (dyu + 1 > ry_hi) ry_hi = dyu + 1;
                tot_h_ink += cnt;
            }
        }
        if (ry_hi > ry_lo + 1000 and tot_h_ink > 0) {
            const act_h = ry_hi - ry_lo;
            const min_h_gap: u32 = @max(110, act_h / 16);
            const max_h_speck: u32 = @max(2, (x1 - x0) / 140);
            const h_lo = ry_lo + (act_h * 22) / 100;
            const h_hi = ry_lo + (act_h * 78) / 100;

            var pref_h: u64 = 0;
            for (0..h_lo) |dy| pref_h += row_ink[dy];

            var best_hy: ?u32 = null;
            var best_hlen: u32 = 0;
            var in_hgap = false;
            var hs: u32 = h_lo;
            var pref_at_start: u64 = pref_h;
            for (h_lo..h_hi) |dy| {
                const empty = row_ink[dy] <= max_h_speck;
                if (empty and !in_hgap) {
                    in_hgap = true;
                    hs = @intCast(dy);
                    pref_at_start = pref_h;
                } else if (!empty and in_hgap) {
                    in_hgap = false;
                    const gl = @as(u32, @intCast(dy)) - hs;
                    const top_i = pref_at_start;
                    const bot_i = tot_h_ink - pref_h;
                    if (gl >= min_h_gap and gl > best_hlen and top_i * 100 >= tot_h_ink * 20 and bot_i * 100 >= tot_h_ink * 20) {
                        best_hlen = gl;
                        best_hy = y0 + hs + gl / 2;
                    }
                }
                pref_h += row_ink[dy];
            }
            if (best_hy) |split_y| {
                try xyCutRecursive(allocator, bin, x0, x1, y0 + ry_lo, split_y, 1, opts, out);
                try xyCutRecursive(allocator, bin, x0, x1, split_y, y0 + ry_hi, 1, opts, out);
                return;
            }
        }
    }

    if (depth < 2 and (x1 - x0) >= 240) {
        // Compute active horizontal & vertical ink bounds [ax0..ax1, ay0..ay1) inside [x0..x1, y0..y1)
        // so empty page margins never skew column gutter width or balance thresholds.
        var ay0: u32 = y1;
        var ay1: u32 = y0;
        const col_ink = try allocator.alloc(u32, x1 - x0);
        defer allocator.free(col_ink);
        @memset(col_ink, 0);
        var total_ink: u64 = 0;
        for (y0..y1) |y| {
            const srow = bin.row(@intCast(y));
            var row_any = false;
            for (x0..x1) |x| {
                if (srow[x] == 0) {
                    col_ink[x - x0] += 1;
                    total_ink += 1;
                    row_any = true;
                }
            }
            if (row_any) {
                const yu: u32 = @intCast(y);
                if (yu < ay0) ay0 = yu;
                if (yu + 1 > ay1) ay1 = yu + 1;
            }
        }
        if (ay1 <= ay0 + opts.min_line_height or total_ink == 0) return;

        var rx_lo: u32 = 0;
        while (rx_lo < x1 - x0 and col_ink[rx_lo] == 0) : (rx_lo += 1) {}
        var rx_hi: u32 = x1 - x0;
        while (rx_hi > rx_lo and col_ink[rx_hi - 1] == 0) : (rx_hi -= 1) {}
        const active_w = rx_hi - rx_lo;
        const active_h = ay1 - ay0;

        // Prefix sum of column ink for O(1) left/right balance checks on candidate gutters.
        const pref = try allocator.alloc(u64, x1 - x0 + 1);
        defer allocator.free(pref);
        pref[0] = 0;
        for (0..x1 - x0) |i| pref[i + 1] = pref[i] + col_ink[i];

        // On 300-DPI pages, never split a single narrow column (< 420px active width) into sub-fields
        // (e.g. `Ortsgr.:` vs `Gau:`). Require BOTH halves to hold >= 22% of the region's ink so
        // wide blank right-side voids never steal the split from the true center 2-column gutter!
        const min_split_w: u32 = if (bin.width >= 1800) 420 else 240;
        if (active_w >= min_split_w) {
            const min_gutter: u32 = @max(24, active_w / 32);
            const lo = rx_lo + (active_w * 20) / 100;
            const hi = rx_lo + (active_w * 80) / 100;
            const max_speck: u32 = @max(2, active_h / 65);
            const center_rx: i64 = @intCast(rx_lo + active_w / 2);
            var best_mid: ?u32 = null;
            var best_score: i64 = -1;
            var cur_start: u32 = lo;
            var in_gap = false;

            const evalGap = struct {
                fn score(start_rx: u32, end_rx: u32, min_g: u32, p: []const u64, tot: u64, ctr: i64, act_w: u32) ?struct { mid: u32, sc: i64 } {
                    const gl = end_rx - start_rx;
                    if (gl < min_g) return null;
                    const mid_rx = start_rx + gl / 2;
                    const left_ink = p[mid_rx];
                    const right_ink = tot - left_ink;
                    if (left_ink * 100 < tot * 22 or right_ink * 100 < tot * 22) return null;
                    const dist: i64 = @intCast(@abs(@as(i64, @intCast(mid_rx)) - ctr));
                    // Prefer wide gutters near the horizontal center of the active text block.
                    const sc = @as(i64, @intCast(gl)) * 4 - @divTrunc(dist * 3, @max(1, @as(i64, @intCast(act_w / 100))));
                    return .{ .mid = mid_rx, .sc = sc };
                }
            }.score;

            for (lo..hi) |rx| {
                const empty = col_ink[rx] <= max_speck;
                if (empty and !in_gap) {
                    in_gap = true;
                    cur_start = @intCast(rx);
                } else if (!empty and in_gap) {
                    in_gap = false;
                    if (evalGap(cur_start, @intCast(rx), min_gutter, pref, total_ink, center_rx, active_w)) |cand| {
                        if (best_mid == null or cand.sc > best_score) {
                            best_score = cand.sc;
                            best_mid = x0 + cand.mid;
                        }
                    }
                }
            }
            if (in_gap) {
                if (evalGap(cur_start, hi, min_gutter, pref, total_ink, center_rx, active_w)) |cand| {
                    if (best_mid == null or cand.sc > best_score) {
                        best_score = cand.sc;
                        best_mid = x0 + cand.mid;
                    }
                }
            }
            if (best_mid) |split_x| {
                const ax0 = x0 + rx_lo;
                const ax1 = x0 + rx_hi;
                if (opts.direction == .horizontal_rl) {
                    try xyCutRecursive(allocator, bin, split_x, ax1, ay0, ay1, 2, opts, out);
                    try xyCutRecursive(allocator, bin, ax0, split_x, ay0, ay1, 2, opts, out);
                } else {
                    try xyCutRecursive(allocator, bin, ax0, split_x, ay0, ay1, 2, opts, out);
                    try xyCutRecursive(allocator, bin, split_x, ax1, ay0, ay1, 2, opts, out);
                }
                return;
            }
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

    const min_ink: u32 = @max(2, (x1 - x0) / 110);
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
    if (lw > lh * 20 and total_ink * 100 > @as(u64, lw) * @as(u64, lh) * 85) return;
    // Skip ultra-thin isolated dotted-baseline fragments (no real character height) on 300-DPI pages.
    if (bin.height >= 1200 and lh <= 9 and lw > lh * 12) return;

    // Store tight unpadded ink bounds here; `padDetectedLines` runs AFTER
    // `splitMergedDoubleLines` so median line height is never inflated by padding!
    try out.append(allocator, .{
        .id = 0,
        .bbox = .{ .x = min_x, .y = ly0, .w = lw, .h = lh },
        .direction = opts.direction,
    });
}

fn padDetectedLines(bin: Image.GrayImage, opts: SegmentOptions, lines: []types.TextLine) void {
    for (lines) |*l| {
        const bx0 = l.bbox.x;
        const by0 = l.bbox.y;
        const bx1 = @min(bin.width, l.bbox.x + l.bbox.w);
        const by1 = @min(bin.height, l.bbox.y + l.bbox.h);
        var min_x: u32 = bx1;
        var max_x: u32 = bx0;
        var min_y: u32 = by1;
        var max_y: u32 = by0;
        for (by0..by1) |y_u| {
            const y: u32 = @intCast(y_u);
            const srow = bin.row(y);
            for (bx0..bx1) |x_u| {
                if (srow[x_u] == 0) {
                    const x: u32 = @intCast(x_u);
                    if (x < min_x) min_x = x;
                    if (x > max_x) max_x = x;
                    if (y < min_y) min_y = y;
                    if (y > max_y) max_y = y;
                }
            }
        }
        const tx0 = if (max_x >= min_x) min_x else bx0;
        const tx1 = if (max_x >= min_x) max_x + 1 else bx1;
        const ty0 = if (max_y >= min_y) min_y else by0;
        const ty1 = if (max_y >= min_y) max_y + 1 else by1;
        const lh = @max(1, ty1 - ty0);
        const eff_pad_x: u32 = @max(opts.pad_px, @min(16, lh / 3));
        const eff_pad_y: u32 = @max(opts.pad_px, @min(12, lh / 4));
        const px0 = if (tx0 > eff_pad_x) tx0 - eff_pad_x else 0;
        const py0 = if (ty0 > eff_pad_y) ty0 - eff_pad_y else 0;
        const px1 = @min(bin.width, tx1 + eff_pad_x);
        const py1 = @min(bin.height, ty1 + eff_pad_y);
        l.bbox = .{ .x = px0, .y = py0, .w = px1 - px0, .h = py1 - py0 };
    }
}

/// Sparse text detector (Tesseract `--psm 11` equivalent): groups dilated ink clusters
/// into reading-order horizontal word/line spans.
fn extractSparseComponentLines(
    allocator: std.mem.Allocator,
    bin: Image.GrayImage,
    opts: SegmentOptions,
    out: *std.ArrayList(types.TextLine),
) !void {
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

    const visited = try allocator.alloc(bool, grid.len);
    defer allocator.free(visited);
    @memset(visited, false);
    var queue: std.ArrayList(usize) = .empty;
    defer queue.deinit(allocator);
    var found: std.ArrayList(types.BBox) = .empty;
    defer found.deinit(allocator);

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
            const min_sparse_w: u32 = if (bin.width >= 1200) @max(opts.min_line_width, 20) else opts.min_line_width;
            const min_sparse_h: u32 = if (bin.height >= 1200) @max(opts.min_line_height, 14) else opts.min_line_height;
            if (bw >= min_sparse_w and bh >= min_sparse_h and bh <= bin.height / 3) {
                const eff_pad = @min(10, bh / 4);
                const px0 = if (bx > eff_pad) bx - eff_pad else 0;
                const py0 = if (by > eff_pad) by - eff_pad else 0;
                const px1 = @min(bin.width, bx + bw + eff_pad);
                const py1 = @min(bin.height, by + bh + eff_pad);
                try found.append(allocator, .{ .x = px0, .y = py0, .w = px1 - px0, .h = py1 - py0 });
            }
        }
    }

    // Sort sparse boxes in deterministic reading order using strict weak orderings:
    // 1) sort strictly by vertical center `y + h/2` (tie-break by `x`)
    // 2) group adjacent vertically overlapping boxes into row bands and sort each band by `x`.
    std.mem.sort(types.BBox, found.items, {}, struct {
        fn lt(_: void, a: types.BBox, b: types.BBox) bool {
            const am = a.y * 2 + a.h;
            const bm = b.y * 2 + b.h;
            if (am != bm) return am < bm;
            return a.x < b.x;
        }
    }.lt);

    var band_start: usize = 0;
    while (band_start < found.items.len) {
        const anchor = found.items[band_start];
        const anchor_mid = anchor.y + anchor.h / 2;
        var band_end = band_start + 1;
        while (band_end < found.items.len) : (band_end += 1) {
            const cur = found.items[band_end];
            const cur_mid = cur.y + cur.h / 2;
            const tol = @max(anchor.h, cur.h) / 2;
            if (cur_mid > anchor_mid + tol) break;
        }
        if (band_end - band_start > 1) {
            std.mem.sort(types.BBox, found.items[band_start..band_end], {}, struct {
                fn lt(_: void, a: types.BBox, b: types.BBox) bool {
                    if (a.x != b.x) return a.x < b.x;
                    return a.y < b.y;
                }
            }.lt);
        }
        band_start = band_end;
    }

    for (found.items) |bbox| {
        var dup = false;
        for (out.items) |existing| {
            if (bboxOverlapRatio(existing.bbox, bbox) > 0.45) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            try out.append(allocator, .{ .id = 0, .bbox = bbox, .direction = opts.direction });
        }
    }
}

fn bboxOverlapRatio(a: types.BBox, b: types.BBox) f32 {
    const ix0 = @max(a.x, b.x);
    const iy0 = @max(a.y, b.y);
    const ix1 = @min(a.x + a.w, b.x + b.w);
    const iy1 = @min(a.y + a.h, b.y + b.h);
    if (ix1 <= ix0 or iy1 <= iy0) return 0.0;
    const inter = @as(f32, @floatFromInt(ix1 - ix0)) * @as(f32, @floatFromInt(iy1 - iy0));
    const min_area = @as(f32, @floatFromInt(@min(@as(u64, a.w) * a.h, @as(u64, b.w) * b.h)));
    return if (min_area > 0) inter / min_area else 0.0;
}

test "pageseg discovers multi-line layout, suppresses form rules, and splits two-column pages" {
    const a = std.testing.allocator;
    var page = try Image.GrayImage.initFill(a, 500, 160, 250);
    defer page.deinit(a);

    // Draw a vertical form rule in the middle gutter (should be suppressed so columns split cleanly!)
    for (10..150) |y| {
        page.set(250, @intCast(y), 10);
        page.set(251, @intCast(y), 10);
    }

    // Left column: 2 lines
    for (20..180) |x| {
        for (25..38) |y| page.set(@intCast(x), @intCast(y), 20);
        for (75..88) |y| page.set(@intCast(x), @intCast(y), 20);
    }
    // Right column: 2 lines
    for (300..470) |x| {
        for (25..38) |y| page.set(@intCast(x), @intCast(y), 20);
        for (75..88) |y| page.set(@intCast(x), @intCast(y), 20);
    }

    const seg = try segment(a, page, .{ .mode = .auto });
    defer seg.deinit(a);
    try std.testing.expectEqual(@as(usize, 4), seg.lines.len);
    // Left column comes before right column in reading order!
    try std.testing.expect(seg.lines[0].bbox.x < 100);
    try std.testing.expect(seg.lines[2].bbox.x > 250);
}

test "pageseg masks solid dark microfilm borders and embedded frame counters" {
    const a = std.testing.allocator;
    // Outer 40px dark microfilm border (px=20) with bright LED frame counter in top border,
    // surrounding a bright interior card (px=235) containing 2 left lines + 2 right lines.
    var page = try Image.GrayImage.initFill(a, 580, 260, 20);
    defer page.deinit(a);
    // White frame-counter blocks inside top black border (should be ignored!)
    for (10..28) |y| {
        for (240..320) |x| page.set(@intCast(x), @intCast(y), 245);
    }
    // Bright paper card interior
    for (42..220) |y| {
        for (44..536) |x| page.set(@intCast(x), @intCast(y), 235);
    }
    // Left column lines
    for (70..230) |x| {
        for (80..94) |y| page.set(@intCast(x), @intCast(y), 25);
        for (130..144) |y| page.set(@intCast(x), @intCast(y), 25);
    }
    // Right column lines
    for (320..490) |x| {
        for (80..94) |y| page.set(@intCast(x), @intCast(y), 25);
        for (130..144) |y| page.set(@intCast(x), @intCast(y), 25);
    }

    const seg = try segment(a, page, .{ .mode = .auto });
    defer seg.deinit(a);
    try std.testing.expectEqual(@as(usize, 4), seg.lines.len);
    for (seg.lines) |l| {
        try std.testing.expect(l.bbox.x >= 44 and l.bbox.y >= 42);
    }
}

test "pageseg isolates main card when adjacent microfilm frames peek past dark film bars" {
    const a = std.testing.allocator;
    // 640x240 strip: [0..40) peeking bright left neighbor, [40..90) black bar,
    // [90..550) main bright card with 2 lines, [550..600) black bar, [600..640) peeking right neighbor!
    var page = try Image.GrayImage.initFill(a, 640, 240, 20);
    defer page.deinit(a);
    for (20..220) |y| {
        for (0..40) |x| page.set(@intCast(x), @intCast(y), 235);
        for (90..550) |x| page.set(@intCast(x), @intCast(y), 235);
        for (600..640) |x| page.set(@intCast(x), @intCast(y), 235);
    }
    // Stray text in peeking right neighbor (must be ignored!)
    for (605..635) |x| {
        for (70..86) |y| page.set(@intCast(x), @intCast(y), 20);
    }
    // Real lines on main card (realistic text-line aspect ratio, not a solid 23:1 horizontal rule!)
    for (130..330) |x| {
        for (70..84) |y| page.set(@intCast(x), @intCast(y), 20);
        for (130..144) |y| page.set(@intCast(x), @intCast(y), 20);
    }

    const seg = try segment(a, page, .{ .mode = .auto });
    defer seg.deinit(a);
    try std.testing.expectEqual(@as(usize, 2), seg.lines.len);
    for (seg.lines) |l| {
        try std.testing.expect(l.bbox.x >= 90 and l.bbox.x + l.bbox.w <= 550);
    }
}
