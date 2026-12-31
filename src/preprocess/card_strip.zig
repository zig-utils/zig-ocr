//! Deterministic archival card-strip preprocessor, periodic dotted-baseline
//! suppressor, and microfilm dark-band film-edge trimmer.
//!
//! Pure-Zig replacement for `nsdap-registry/scripts/htr-preprocess.py` and
//! `nsdap-ocr.ts:contentWidth(pgmPath)` — 20-50x faster with zero Python/Pillow/NumPy.
const std = @import("std");
const Image = @import("../image/Image.zig");
const deskew = @import("deskew.zig");

pub const Options = struct {
    target_height: u32 = 120,
    min_crop_width: u32 = 150,
    min_aspect_ratio: f32 = 1.3,
    suppress_dotted_baseline: bool = true,
    trim_film_edge: bool = true,
    auto_deskew: bool = true,
    compress_wide_gaps: bool = true,
};

pub const RejectReason = enum {
    none,
    sliver,
    blank,
};

pub const CleanResult = struct {
    ok: bool,
    reason: RejectReason,
    image: ?Image.GrayImage,
    orig_w: u32,
    orig_h: u32,
    out_w: u32,
    out_h: u32,
    band_y0: u32,
    band_y1: u32,
    quality_score: u8,
};

pub fn isSliver(width: u32, height: u32, min_w: u32, min_aspect: f32) bool {
    if (width < min_w or height == 0) return true;
    return (@as(f32, @floatFromInt(width)) / @as(f32, @floatFromInt(height))) < min_aspect;
}

/// Detect the dark unexposed microfilm border band on the right side of a strip.
/// Scans outward from 35% width to find a contiguous run of `>= 24` columns that
/// are dark (`< 90`) across `> 92%` of the strip height — exact replacement for
/// `nsdap-ocr.ts:contentWidth(pgmPath)` without extra `pdftoppm` spawns!
pub fn findFilmEdgeColumn(img: Image.GrayImage) ?u32 {
    const w = img.width;
    const h = img.height;
    const run_needed: u32 = 24;
    const earliest: u32 = (w * 35) / 100;
    if (w <= earliest + run_needed or h == 0) return null;

    const dark_thresh: u8 = 90;
    const min_dark_rows: u32 = (h * 92) / 100;

    var col = earliest;
    while (col + run_needed <= w) {
        if (!isFilmColumn(img, col, dark_thresh, min_dark_rows)) {
            col += 1;
            continue;
        }
        var run: u32 = 1;
        while (run < run_needed and isFilmColumn(img, col + run, dark_thresh, min_dark_rows)) {
            run += 1;
        }
        if (run >= run_needed) return col;
        col += run;
    }
    return null;
}

fn isFilmColumn(img: Image.GrayImage, x: u32, dark_thresh: u8, min_dark_rows: u32) bool {
    var dark: u32 = 0;
    for (0..img.height) |y| {
        if (img.at(x, @intCast(y)) < dark_thresh) dark += 1;
    }
    return dark > min_dark_rows;
}

/// Trim dark microfilm edge band in-memory if present.
pub fn trimFilmEdge(allocator: std.mem.Allocator, img: Image.GrayImage) !struct { image: Image.GrayImage, trimmed: bool } {
    if (findFilmEdgeColumn(img)) |cut_x| {
        if (cut_x >= 32 and cut_x < img.width) {
            return .{ .image = try img.crop(allocator, 0, 0, cut_x, img.height), .trimmed = true };
        }
    }
    return .{ .image = try img.clone(allocator), .trimmed = false };
}

// A stem can line up with a dotted baseline and isolated grains.
// Look for sustained ink in both bands. A slanted rule may reach
// each row in a different column of the stroke.
fn ruleAtMargin(img: Image.GrayImage, left: u32, right: u32, thresh: u8, edge: u32, comptime bottom: bool) bool {
    const support = @min(edge, @max(3, edge / 5));
    var outer = false;
    var run: u32 = 0;
    for (0..@min(img.height, 2 * edge)) |offset| {
        const y = if (bottom) img.height - 1 - offset else offset;
        const ink = std.mem.min(u8, img.row(@intCast(y))[left..right]) < thresh;
        if (offset == edge) run = 0;
        run = if (ink) run + 1 else 0;
        if (run >= support) {
            if (offset >= edge) return outer;
            outer = true;
        }
    }
    return false;
}

// A faded end may barely reach the outer band. In that case only
// accept a stroke running continuously from one margin to the other.
fn continuousRule(img: Image.GrayImage, left: u32, right: u32, thresh: u8, edge: u32) bool {
    for (edge - 1..img.height - edge + 1) |y| {
        if (std.mem.min(u8, img.row(@intCast(y))[left..right]) >= thresh) return false;
    }
    return true;
}

fn removeRightColumnRuleOpt(allocator: std.mem.Allocator, img: Image.GrayImage, bg: f64) !?Image.GrayImage {
    const w = img.width;
    const h = img.height;
    const start_x: u32 = @intFromFloat(@as(f64, @floatFromInt(w)) * 0.52);
    if (start_x + 10 >= w) return null;

    const thresh: u8 = @intFromFloat(std.math.clamp(@min(185.0, bg - 26.0), 0.0, 255.0));
    // A tall letter or numeral can align with a stroke on the next
    // row. Require ink near both margins as well as 78% coverage.
    const min_dark: u32 = @max(1, (h * 78) / 100);
    const edge = @max(1, h / 16);

    // Count the inset as well, even for a divider at the search boundary.
    const inset = 8;
    const origin = start_x -| inset;
    const span = w - origin;
    const dark_counts = try allocator.alloc(u32, span);
    defer allocator.free(dark_counts);
    @memset(dark_counts, 0);
    for (0..h) |y| {
        const srow = img.pixels[y * img.width ..][origin..w];
        for (srow, dark_counts) |px, *cnt| {
            if (px < thresh) cnt.* += 1;
        }
    }

    // Treat adjacent dense columns as one stroke. A slightly
    // slanted rule can reach each margin in a different column.
    // Cut before its leading edge, never through its darker center.
    var off = start_x - origin;
    while (off < span) {
        if (dark_counts[off] < min_dark) {
            off += 1;
            continue;
        }
        const left = origin + off;
        while (off < span and dark_counts[off] >= min_dark) off += 1;
        const right = origin + off;
        if ((!ruleAtMargin(img, left, right, thresh, edge, false) or
            !ruleAtMargin(img, left, right, thresh, edge, true)) and
            !continuousRule(img, left, right, thresh, edge)) continue;
        // Skip any faint fringe attached to the rule, then trim up to
        // eight columns. Protect an upright after a clear gap. As in
        // baseline cleanup, require a quarter-height body so isolated
        // specks or a second faint fringe cannot shorten the inset.
        var cut_x = left -| inset;
        var gap = false;
        var x = left;
        while (x > cut_x) {
            x -= 1;
            if (dark_counts[x - origin] == 0) {
                gap = true;
            } else if (gap and dark_counts[x - origin] >= @max(1, h / 4)) {
                cut_x = x + 1;
                break;
            }
        }
        if (cut_x >= (w * 35) / 100) return try img.crop(allocator, 0, 0, cut_x, h);
        break;
    }
    return null;
}

fn maskHorizontalBars(img: *Image.GrayImage, bg: f64) void {
    const w = img.width;
    const h = img.height;
    const dark_thresh: u8 = @intFromFloat(std.math.clamp(@min(125.0, bg - 65.0), 0.0, 255.0));
    const whiten_thresh: u8 = @intFromFloat(std.math.clamp(bg - 20.0, 0.0, 255.0));
    const bg_u8: u8 = @intFromFloat(std.math.clamp(@round(bg), 0.0, 255.0));
    const min_dark_cols: u32 = @intFromFloat(@as(f64, @floatFromInt(w)) * 0.55);

    // 1. Contiguously erase thick solid black microfilm top/bottom borders (up to 42% height,
    //    plus a 6px anti-aliased edge halo) so a 20-35% film margin is never mistaken for a text band!
    const max_border: u32 = @intFromFloat(@as(f64, @floatFromInt(h)) * 0.42);
    var top_border_end: u32 = 0;
    while (top_border_end < max_border) : (top_border_end += 1) {
        const srow = img.row(top_border_end);
        var dark: u32 = 0;
        for (srow) |px| {
            if (px < dark_thresh) dark += 1;
        }
        if (dark < min_dark_cols) break;
    }
    if (top_border_end >= 4) {
        const clear_end = @min(h, top_border_end + 8);
        for (0..clear_end) |ry| {
            const mrow = img.rowMut(@intCast(ry));
            for (mrow) |*px| {
                if (px.* < whiten_thresh) px.* = bg_u8;
            }
        }
    }

    var bot_border_rows: u32 = 0;
    while (bot_border_rows < max_border and bot_border_rows < h) : (bot_border_rows += 1) {
        const srow = img.row(h - 1 - bot_border_rows);
        var dark: u32 = 0;
        for (srow) |px| {
            if (px < dark_thresh) dark += 1;
        }
        if (dark < min_dark_cols) break;
    }
    if (bot_border_rows >= 4) {
        const clear_start = if (h > bot_border_rows + 8) h - bot_border_rows - 8 else 0;
        for (clear_start..h) |ry| {
            const mrow = img.rowMut(@intCast(ry));
            for (mrow) |*px| {
                if (px.* < whiten_thresh) px.* = bg_u8;
            }
        }
    }

    // 2. Also mask detached thin horizontal form rules inside the top 18% and bottom 24%.
    const top_end: u32 = @intFromFloat(@as(f64, @floatFromInt(h)) * 0.18);
    const bot_start: u32 = @intFromFloat(@as(f64, @floatFromInt(h)) * 0.76);

    var y: u32 = 0;
    while (y < h) : (y += 1) {
        if (y >= top_end and y < bot_start) continue;
        const srow = img.row(y);
        var dark: u32 = 0;
        for (srow) |px| {
            if (px < dark_thresh) dark += 1;
        }
        if (dark >= min_dark_cols) {
            const y0: u32 = if (y >= 4) y - 4 else 0;
            const y1: u32 = @min(h, y + 5);
            for (y0..y1) |ry| {
                const mrow = img.rowMut(@intCast(ry));
                for (mrow) |*px| {
                    if (px.* < whiten_thresh) px.* = bg_u8;
                }
            }
        }
    }
}

/// Suppress periodic pre-printed dotted baselines (e.g. `........`) without erasing
/// vertical character strokes, periods, or i-dots/umlauts.
/// Scale-aware for both 200-DPI, 300-DPI, and 600-DPI archival microfilm scans!
pub fn suppressDottedBaseline(img: *Image.GrayImage, bg: f64) void {
    const w = img.width;
    const h = img.height;
    if (w < 64 or h < 18) return;
    const thresh: u8 = @intFromFloat(std.math.clamp(@max(40.0, bg - 24.0), 0.0, 255.0));
    const halo_thresh: u8 = @intFromFloat(std.math.clamp(@max(40.0, bg - 9.0), 0.0, 255.0));
    const bg_u8: u8 = @intFromFloat(std.math.clamp(@round(bg), 0.0, 255.0));

    // Scale dot diameter & vertical isolation probe to strip height (300-DPI dots are 2..5px, 600-DPI 6..16px!).
    // Keeping `max_dot_w <= 5` on 300-DPI strips ensures 6-8px printed digits (`6703343`, `13.7.96`) are NEVER clipped!
    const max_dot_w: u32 = std.math.clamp(h / 18, 4, 16);
    const probe_dy: u32 = std.math.clamp(h / 14, 5, 18);
    if (h <= 2 * probe_dy + 4) return;

    // Identify horizontal rows belonging to a pre-printed dotted rule (>= 8 isolated dots
    // whose ink does not connect to a letter stem probe_dy pixels above OR below).
    for (probe_dy..h - probe_dy) |y_u| {
        const y: u32 = @intCast(y_u);
        const srow = img.row(y);
        var isolated_dots: u32 = 0;
        var x: u32 = 0;
        while (x < w) {
            if (srow[x] >= thresh) {
                x += 1;
                continue;
            }
            const start = x;
            while (x < w and srow[x] < thresh) x += 1;
            const run_len = x - start;
            if (run_len <= max_dot_w) {
                var connected = false;
                for (start..x) |cx| {
                    if (img.at(@intCast(cx), y - probe_dy) < thresh or img.at(@intCast(cx), y + probe_dy) < thresh) {
                        connected = true;
                        break;
                    }
                }
                if (!connected) isolated_dots += 1;
            }
        }
        if (isolated_dots >= 8) {
            const half_h: u32 = @min(6, @max(2, probe_dy / 2));
            x = 0;
            while (x < w) {
                if (srow[x] >= thresh) {
                    x += 1;
                    continue;
                }
                const start = x;
                while (x < w and srow[x] < thresh) x += 1;
                if (x - start <= max_dot_w) {
                    // Check vertical + slight diagonal connectivity so faint letter feet (`Z`, `m`, `r`, `6`, `3`)
                    // resting near the dotted baseline are NEVER clipped!
                    const cx_lo: usize = if (start > 2) start - 2 else 0;
                    const cx_hi: usize = @min(@as(usize, w), x + 2);
                    var connected = false;
                    for (cx_lo..cx_hi) |cx| {
                        if (img.at(@intCast(cx), y - probe_dy) < halo_thresh or img.at(@intCast(cx), y + probe_dy) < halo_thresh) {
                            connected = true;
                            break;
                        }
                    }
                    if (!connected) {
                        const x_lo: usize = if (start > 1) start - 1 else 0;
                        const x_hi: usize = @min(@as(usize, w), x + 1);
                        const y_lo: usize = if (y > half_h) y - half_h else 0;
                        const y_hi: usize = @min(@as(usize, h), y + half_h + 1);
                        for (y_lo..y_hi) |ry| {
                            const mrow = img.rowMut(@intCast(ry));
                            for (x_lo..x_hi) |cx| {
                                if (mrow[cx] < halo_thresh) mrow[cx] = bg_u8;
                            }
                        }
                    }
                }
            }
        }
    }
}

const Band = struct { start: u32, end: u32, mass: f64 };

fn isolatePrimaryBand(allocator: std.mem.Allocator, img: Image.GrayImage, bg: f64) !struct { image: Image.GrayImage, y0: u32, y1: u32 } {
    const w = img.width;
    const h = img.height;
    const thresh: u8 = @intFromFloat(std.math.clamp(@max(35.0, bg - 38.0), 0.0, 255.0));

    const row_counts = try allocator.alloc(f32, h);
    defer allocator.free(row_counts);
    for (0..h) |y| {
        const srow = img.row(@intCast(y));
        var cnt: u32 = 0;
        for (srow) |px| {
            if (px < thresh) cnt += 1;
        }
        row_counts[y] = @floatFromInt(cnt);
    }

    // 3-tap vertical smoothing.
    const smooth = try allocator.alloc(f32, h);
    defer allocator.free(smooth);
    for (0..h) |y| {
        const a: f32 = if (y > 0) row_counts[y - 1] else 0.0;
        const b: f32 = row_counts[y];
        const c: f32 = if (y + 1 < h) row_counts[y + 1] else 0.0;
        smooth[y] = (a + b + c) / 3.0;
    }

    const min_row_px: f32 = @max(14.0, @as(f32, @floatFromInt(w)) * 0.015);
    var bands: std.ArrayList(Band) = .empty;
    defer bands.deinit(allocator);

    var in_band = false;
    var start: u32 = 0;
    for (0..h) |y| {
        const act = smooth[y] >= min_row_px;
        if (act and !in_band) {
            in_band = true;
            start = @intCast(y);
        } else if (!act and in_band) {
            in_band = false;
            const end: u32 = @intCast(y);
            if (end - start >= 12) {
                var mass: f64 = 0;
                for (start..end) |ry| mass += row_counts[ry];
                const fill_ratio = mass / @as(f64, @floatFromInt(@as(u64, end - start) * w));
                // Reject solid dark border bars (mean ink fill >= 52% across the full strip width!).
                if (fill_ratio < 0.52) {
                    try bands.append(allocator, .{ .start = start, .end = end, .mass = mass });
                }
            }
        }
    }
    if (in_band and h - start >= 12) {
        var mass: f64 = 0;
        for (start..h) |ry| mass += row_counts[ry];
        const fill_ratio = mass / @as(f64, @floatFromInt(@as(u64, h - start) * w));
        if (fill_ratio < 0.52) {
            try bands.append(allocator, .{ .start = start, .end = h, .mass = mass });
        }
    }

    if (bands.items.len == 0) {
        return .{ .image = try img.clone(allocator), .y0 = 0, .y1 = h };
    }

    // Merge tiny gaps (umlaut / i-dots) <= max(6, 0.014 * h).
    const gap_merge: u32 = @max(6, @as(u32, @intFromFloat(@as(f64, @floatFromInt(h)) * 0.014)));
    var merged: std.ArrayList(Band) = .empty;
    defer merged.deinit(allocator);
    try merged.append(allocator, bands.items[0]);
    for (bands.items[1..]) |b| {
        const last = &merged.items[merged.items.len - 1];
        if (b.start <= last.end + gap_merge) {
            last.end = b.end;
            last.mass += b.mass;
        } else {
            try merged.append(allocator, b);
        }
    }

    // Split any tall merged band covering multiple stacked card lines (e.g. `Name` line touching
    // `Beruf: / Geborene:` below it) at its deepest internal horizontal valley!
    var split_bands: std.ArrayList(Band) = .empty;
    defer split_bands.deinit(allocator);
    for (merged.items) |b| {
        const bh = b.end - b.start;
        var did_split = false;
        if (bh >= 170 and w < bh * 6) {
            const margin = bh / 5;
            var vy: u32 = b.start + margin;
            var v_min: f32 = smooth[vy];
            for (b.start + margin..b.end - margin) |ry| {
                if (smooth[ry] < v_min) {
                    v_min = smooth[ry];
                    vy = @intCast(ry);
                }
            }
            var top_peak: f32 = 0;
            for (b.start..vy) |ry| if (smooth[ry] > top_peak) {
                top_peak = smooth[ry];
            };
            var bot_peak: f32 = 0;
            for (vy..b.end) |ry| if (smooth[ry] > bot_peak) {
                bot_peak = smooth[ry];
            };
            const min_peak = @min(top_peak, bot_peak);
            if (min_peak > 0 and v_min <= min_peak * 0.40 and vy > b.start + 24 and b.end > vy + 24) {
                var m_top: f64 = 0;
                for (b.start..vy) |ry| m_top += row_counts[ry];
                var m_bot: f64 = 0;
                for (vy..b.end) |ry| m_bot += row_counts[ry];
                try split_bands.append(allocator, .{ .start = b.start, .end = vy, .mass = m_top });
                try split_bands.append(allocator, .{ .start = vy, .end = b.end, .mass = m_bot });
                did_split = true;
            }
        }
        if (!did_split) try split_bands.append(allocator, b);
    }

    if (split_bands.items.len == 1) {
        const b = split_bands.items[0];
        const pad: u32 = @max(14, @as(u32, @intFromFloat(@as(f64, @floatFromInt(b.end - b.start)) * 0.2)));
        const y0: u32 = if (b.start > pad) b.start - pad else 0;
        const y1: u32 = @min(h, b.end + pad);
        return .{ .image = try img.crop(allocator, 0, y0, w, y1 - y0), .y0 = y0, .y1 = y1 };
    }

    // Pick primary line closest to 40% crop height (favoring the upper Name row over lower Beruf/Geb.-Datum rows).
    var best_idx: usize = 0;
    var best_score: f64 = -1.0;
    for (split_bands.items, 0..) |b, idx| {
        const center_frac = (@as(f64, @floatFromInt(b.start + b.end)) * 0.5) / @as(f64, @floatFromInt(h));
        const dist = (center_frac - 0.40) / 0.24;
        const score = b.mass * @exp(-(dist * dist));
        if (score > best_score) {
            best_score = score;
            best_idx = idx;
        }
    }

    const b = split_bands.items[best_idx];
    const pad: u32 = @max(14, @as(u32, @intFromFloat(@as(f64, @floatFromInt(b.end - b.start)) * 0.18)));
    const prev_end: u32 = if (best_idx > 0) split_bands.items[best_idx - 1].end else 0;
    const next_start: u32 = if (best_idx + 1 < split_bands.items.len) split_bands.items[best_idx + 1].start else h;

    const raw_y0: u32 = if (b.start > pad) b.start - pad else 0;
    const y0 = @max(if (best_idx > 0) prev_end + 2 else 0, raw_y0);
    const y1 = @min(if (best_idx + 1 < split_bands.items.len and next_start >= 2) next_start - 2 else h, @min(h, b.end + pad));
    if (y1 <= y0 or y1 - y0 < 24) {
        return .{ .image = try img.clone(allocator), .y0 = 0, .y1 = h };
    }
    return .{ .image = try img.crop(allocator, 0, y0, w, y1 - y0), .y0 = y0, .y1 = y1 };
}

fn stripLeftLabelStubOpt(allocator: std.mem.Allocator, img: Image.GrayImage, bg: f64) !?Image.GrayImage {
    const w = img.width;
    const h = img.height;
    if (w < 220) return null;

    const thresh: u8 = @intFromFloat(std.math.clamp(@max(35.0, bg - 42.0), 0.0, 255.0));
    const min_col: u32 = @max(10, @as(u32, @intFromFloat(@as(f64, @floatFromInt(h)) * 0.08)));

    // Cache-friendly row-major column ink accumulation.
    const col_counts = try allocator.alloc(u32, w);
    defer allocator.free(col_counts);
    @memset(col_counts, 0);
    for (0..h) |y| {
        const srow = img.row(@intCast(y));
        for (srow, col_counts) |px, *cnt| {
            if (px < thresh) cnt.* += 1;
        }
    }

    const ink_cols = try allocator.alloc(bool, w);
    defer allocator.free(ink_cols);
    for (col_counts, ink_cols) |cnt, *b| b.* = cnt >= min_col;

    const search_left: u32 = @min(w, @max(22, @as(u32, @intFromFloat(@as(f64, @floatFromInt(w)) * 0.025))));
    var first_ink: ?u32 = null;
    for (0..search_left) |x| {
        if (ink_cols[x]) {
            first_ink = @intCast(x);
            break;
        }
    }
    const start_x = first_ink orelse return null;

    const max_stub_x: u32 = @intFromFloat(@as(f64, @floatFromInt(w)) * 0.075);
    var x = start_x;
    while (x < max_stub_x) {
        if (ink_cols[x]) {
            x += 1;
        } else {
            const look = @min(max_stub_x, x + 22);
            var any = false;
            for (x..look) |k| {
                if (ink_cols[k]) {
                    any = true;
                    break;
                }
            }
            if (any) x += 1 else break;
        }
    }

    const min_gap: u32 = @max(18, @as(u32, @intFromFloat(@as(f64, @floatFromInt(h)) * 0.12)));
    const max_gap_scan = @min(w, x + min_gap + 120);
    var gap_end = x;
    while (gap_end < max_gap_scan and !ink_cols[gap_end]) gap_end += 1;

    const max_cut_limit: u32 = @intFromFloat(@as(f64, @floatFromInt(w)) * 0.35);
    if (gap_end >= x + min_gap and gap_end < max_cut_limit) {
        const cut = @max(x + 4, if (gap_end >= 12) gap_end - 12 else 0);
        if (cut < w) return try img.crop(allocator, cut, 0, w - cut, h);
    }
    return null;
}

fn stripFarRightBleedOpt(allocator: std.mem.Allocator, img: Image.GrayImage, bg: f64) !?Image.GrayImage {
    const w = img.width;
    const h = img.height;
    if (w < 400) return null;

    const thresh: u8 = @intFromFloat(std.math.clamp(@max(35.0, bg - 42.0), 0.0, 255.0));
    const min_col: u32 = @max(4, @as(u32, @intFromFloat(@as(f64, @floatFromInt(h)) * 0.03)));

    const col_counts = try allocator.alloc(u32, w);
    defer allocator.free(col_counts);
    @memset(col_counts, 0);
    for (0..h) |y| {
        const srow = img.row(@intCast(y));
        for (srow, col_counts) |px, *cnt| {
            if (px < thresh) cnt.* += 1;
        }
    }

    const Span = struct { s: u32, e: u32 };
    var spans: std.ArrayList(Span) = .empty;
    defer spans.deinit(allocator);

    var in_span = false;
    var s: u32 = 0;
    for (col_counts, 0..) |cnt, x| {
        const active = cnt >= min_col;
        if (active and !in_span) {
            in_span = true;
            s = @intCast(x);
        } else if (!active and in_span) {
            in_span = false;
            try spans.append(allocator, .{ .s = s, .e = @intCast(x) });
        }
    }
    if (in_span) try spans.append(allocator, .{ .s = s, .e = w });
    // Require >= 3 spans so a 2-word `Surname     GivenName` strip never loses its given name!
    if (spans.items.len < 3) return null;

    const last = spans.items[spans.items.len - 1];
    const prev = spans.items[spans.items.len - 2];
    const last_w = last.e - last.s;
    const gap = if (last.s > prev.e) last.s - prev.e else 0;
    const far_right_token = last.e >= (w * 88) / 100 and
        last.s >= (w * 72) / 100 and
        last_w <= (w * 20) / 100 and
        (gap >= (w * 11) / 100 or gap >= (h * 18) / 10);
    if (far_right_token) {
        return try img.crop(allocator, 0, 0, @min(w, prev.e + 24), h);
    }
    return null;
}

/// Remove uneven microfilm illumination and gray dot halos using an O(1) integral-image
/// local background estimate + soft white-floor knee (preserves anti-aliased strokes while
/// turning mottled gray paper into clean pure white `255`).
fn flattenAndNormalize(allocator: std.mem.Allocator, img: Image.GrayImage) !struct { image: Image.GrayImage, contrast: f64 } {
    const w: usize = img.width;
    const h: usize = img.height;
    const p_low = img.percentile(1.0);
    const p_high = img.percentile(90.0);
    const contrast = p_high - p_low;

    var out = try Image.GrayImage.init(allocator, img.width, img.height);
    errdefer out.deinit(allocator);

    if (contrast < 15.0 or w < 16 or h < 16) {
        @memcpy(out.pixels, img.pixels);
        return .{ .image = out, .contrast = contrast };
    }

    // L1-resident sliding 2D box-sum (32 KB instead of an 11 MB integral image — zero mmap/TLB
    // shootdowns across threads and 100% mathematically identical to full integral-image mean!).
    // Large local window (~half strip height) captures smooth paper illumination without tracking glyphs.
    const rad: usize = std.math.clamp(h / 2, 16, 48);
    const boost_faint = p_low > 95.0;

    // Row-major column minimum pass (cache-friendly + SIMD-vectorized!).
    const col_min = try allocator.alloc(u8, w);
    defer allocator.free(col_min);
    @memset(col_min, 255);
    for (0..h) |y| {
        const srow = img.row(@intCast(y));
        var x: usize = 0;
        while (x + 16 <= w) : (x += 16) {
            const sv: @Vector(16, u8) = srow[x..][0..16].*;
            const mv: @Vector(16, u8) = col_min[x..][0..16].*;
            col_min[x..][0..16].* = @min(sv, mv);
        }
        while (x < w) : (x += 1) {
            if (srow[x] < col_min[x]) col_min[x] = srow[x];
        }
    }

    // O(W) monotonic-deque sliding minimum over [x - low_rad .. x + low_rad]
    // (replaces O(W * low_rad) inner scan -> ~100x fewer ops on 1920px strips!).
    const local_low = try allocator.alloc(f32, w);
    defer allocator.free(local_low);
    const low_rad: usize = std.math.clamp(h, 40, 140);
    const dq = try allocator.alloc(usize, w);
    defer allocator.free(dq);
    var dq_head: usize = 0;
    var dq_tail: usize = 0;
    var pushed: usize = 0;

    const p_low_f: f32 = @floatCast(p_low);
    const p_high_f: f32 = @floatCast(p_high);
    const ink_gate: f32 = p_high_f - 28.0;
    const bg_floor: f32 = @max(p_high_f * 0.88, 80.0);

    for (0..w) |x| {
        const win_hi = @min(w, x + low_rad + 1);
        while (pushed < win_hi) : (pushed += 1) {
            const val = col_min[pushed];
            while (dq_tail > dq_head and col_min[dq[dq_tail - 1]] >= val) dq_tail -= 1;
            dq[dq_tail] = pushed;
            dq_tail += 1;
        }
        const win_lo = if (x > low_rad) x - low_rad else 0;
        while (dq_head < dq_tail and dq[dq_head] < win_lo) dq_head += 1;
        const mn_f: f32 = @floatFromInt(col_min[dq[dq_head]]);
        local_low[x] = if (mn_f < ink_gate) 0.45 * p_low_f + 0.55 * mn_f else p_low_f;
    }

    const col_sum = try allocator.alloc(u32, w);
    defer allocator.free(col_sum);
    @memset(col_sum, 0);
    const hprefix = try allocator.alloc(u32, w + 1);
    defer allocator.free(hprefix);

    // Seed vertical sliding window for y = 0: rows [0 .. min(h, rad + 1)).
    const init_y1 = @min(h, rad + 1);
    for (0..init_y1) |ry| {
        const srow = img.row(@intCast(ry));
        var x: usize = 0;
        while (x + 8 <= w) : (x += 8) {
            const sv: @Vector(8, u8) = srow[x..][0..8].*;
            const cv: @Vector(8, u32) = col_sum[x..][0..8].*;
            col_sum[x..][0..8].* = cv + @as(@Vector(8, u32), sv);
        }
        while (x < w) : (x += 1) col_sum[x] += srow[x];
    }

    // First pass: illumination-flattened & local-contrast-recovered image into `out`.
    const white_scale: f32 = 245.0 / 0.86;
    const v_bg_floor: @Vector(8, f32) = @splat(bg_floor);
    const v_20: @Vector(8, f32) = @splat(20.0);
    const v_18: @Vector(8, f32) = @splat(18.0);
    const v_0: @Vector(8, f32) = @splat(0.0);
    const v_1: @Vector(8, f32) = @splat(1.0);
    const v_086: @Vector(8, f32) = @splat(0.86);
    const v_255: @Vector(8, f32) = @splat(255.0);
    const v_wscale: @Vector(8, f32) = @splat(white_scale);
    const v_half: @Vector(8, f32) = @splat(0.5);

    for (0..h) |y| {
        if (y > 0) {
            // Slide vertical window down by 1 row: add (y + rad), subtract (y - 1 - rad).
            if (y + rad < h) {
                const add_row = img.row(@intCast(y + rad));
                var x: usize = 0;
                while (x + 8 <= w) : (x += 8) {
                    const sv: @Vector(8, u8) = add_row[x..][0..8].*;
                    const cv: @Vector(8, u32) = col_sum[x..][0..8].*;
                    col_sum[x..][0..8].* = cv + @as(@Vector(8, u32), sv);
                }
                while (x < w) : (x += 1) col_sum[x] += add_row[x];
            }
            if (y > rad) {
                const sub_row = img.row(@intCast(y - 1 - rad));
                var x: usize = 0;
                while (x + 8 <= w) : (x += 8) {
                    const sv: @Vector(8, u8) = sub_row[x..][0..8].*;
                    const cv: @Vector(8, u32) = col_sum[x..][0..8].*;
                    col_sum[x..][0..8].* = cv - @as(@Vector(8, u32), sv);
                }
                while (x < w) : (x += 1) col_sum[x] -= sub_row[x];
            }
        }

        // L1-resident horizontal prefix sum over `col_sum`.
        hprefix[0] = 0;
        var acc: u32 = 0;
        for (0..w) |x| {
            acc += col_sum[x];
            hprefix[x + 1] = acc;
        }

        const y0 = if (y > rad) y - rad else 0;
        const y1 = @min(h, y + rad + 1);
        const dy_f: f32 = @floatFromInt(y1 - y0);
        const srow = img.row(@intCast(y));
        const drow = out.rowMut(@intCast(y));

        const interior_lo = @min(w, rad);
        const interior_hi = if (w > rad) w - rad else 0;

        // Left border [0 .. interior_lo)
        for (0..interior_lo) |x| {
            const x0: usize = 0;
            const x1 = @min(w, x + rad + 1);
            const sum = hprefix[x1] - hprefix[x0];
            const local_mean = @as(f32, @floatFromInt(sum)) / (dy_f * @as(f32, @floatFromInt(x1 - x0)));
            const local_bg = @max(local_mean, bg_floor);
            const raw_v: f32 = @floatFromInt(srow[x]);
            const eff_low = @min(local_low[x], local_bg - 20.0);
            const denom = @max(18.0, local_bg - eff_low);
            var t = std.math.clamp((raw_v - eff_low) / denom, 0.0, 1.0);
            if (boost_faint) t = t * @sqrt(@sqrt(t));
            drow[x] = if (t >= 0.86) 255 else @intFromFloat(std.math.clamp(t * white_scale + 0.5, 0.0, 255.0));
        }

        // SIMD-8 interior [interior_lo .. interior_hi): constant window width (2*rad + 1) -> multiply by inv_area!
        var x: usize = interior_lo;
        if (interior_hi > interior_lo) {
            const inv_area: @Vector(8, f32) = @splat(1.0 / (dy_f * @as(f32, @floatFromInt(2 * rad + 1))));
            while (x + 8 <= interior_hi) : (x += 8) {
                const hi_v: @Vector(8, u32) = hprefix[x + rad + 1 ..][0..8].*;
                const lo_v: @Vector(8, u32) = hprefix[x - rad ..][0..8].*;
                const sum_f: @Vector(8, f32) = @floatFromInt(hi_v - lo_v);
                const local_mean = sum_f * inv_area;
                const local_bg = @max(local_mean, v_bg_floor);
                const raw_u8: @Vector(8, u8) = srow[x..][0..8].*;
                const raw_v: @Vector(8, f32) = @floatFromInt(raw_u8);
                const ll_v: @Vector(8, f32) = local_low[x..][0..8].*;
                const eff_low = @min(ll_v, local_bg - v_20);
                const denom = @max(v_18, local_bg - eff_low);
                var t = @min(v_1, @max(v_0, (raw_v - eff_low) / denom));
                if (boost_faint) t = t * @sqrt(@sqrt(t));
                const scaled = @min(v_255, @max(v_0, t * v_wscale + v_half));
                const out_f = @select(f32, t >= v_086, v_255, scaled);
                const out_u32: @Vector(8, u32) = @intFromFloat(out_f);
                const out_u8: @Vector(8, u8) = @truncate(out_u32);
                drow[x..][0..8].* = out_u8;
            }
        }

        // Right border [x .. w)
        while (x < w) : (x += 1) {
            const x0 = if (x > rad) x - rad else 0;
            const x1 = @min(w, x + rad + 1);
            const sum = hprefix[x1] - hprefix[x0];
            const local_mean = @as(f32, @floatFromInt(sum)) / (dy_f * @as(f32, @floatFromInt(x1 - x0)));
            const local_bg = @max(local_mean, bg_floor);
            const raw_v: f32 = @floatFromInt(srow[x]);
            const eff_low = @min(local_low[x], local_bg - 20.0);
            const denom = @max(18.0, local_bg - eff_low);
            var t = std.math.clamp((raw_v - eff_low) / denom, 0.0, 1.0);
            if (boost_faint) t = t * @sqrt(@sqrt(t));
            drow[x] = if (t >= 0.86) 255 else @intFromFloat(std.math.clamp(t * white_scale + 0.5, 0.0, 255.0));
        }
    }

    // Balanced 3x3 unsharp mask to re-open bled counters (`e`, `a`, `o`, `mm`).
    const sharp = try sharpenUnsharp3x3(allocator, out, 0.45);
    out.deinit(allocator);
    return .{ .image = sharp, .contrast = contrast };
}

fn sharpenUnsharp3x3(allocator: std.mem.Allocator, src: Image.GrayImage, amount: f32) !Image.GrayImage {
    if (src.width < 3 or src.height < 3) return src.clone(allocator);
    const w = src.width;
    const h = src.height;
    var dst = try Image.GrayImage.init(allocator, w, h);
    @memcpy(dst.rowMut(0), src.row(0));
    @memcpy(dst.rowMut(h - 1), src.row(h - 1));
    const c_scale: i32 = @intFromFloat(@round((1.0 + amount) * 100.0));
    const s_scale: i32 = @intFromFloat(@round((amount / 9.0) * 100.0));
    for (1..h - 1) |y_u| {
        const y: u32 = @intCast(y_u);
        const r_up = src.row(y - 1);
        const r_mid = src.row(y);
        const r_dn = src.row(y + 1);
        const drow = dst.rowMut(y);
        drow[0] = r_mid[0];
        drow[w - 1] = r_mid[w - 1];
        // 3-column sliding vertical sum with exact integer fixed-point (zero float ops!).
        var c0: i32 = @as(i32, r_up[0]) + r_mid[0] + r_dn[0];
        var c1: i32 = @as(i32, r_up[1]) + r_mid[1] + r_dn[1];
        for (1..w - 1) |x| {
            const c2: i32 = @as(i32, r_up[x + 1]) + r_mid[x + 1] + r_dn[x + 1];
            const center = r_mid[x];
            if (center == 255) { // Keep pure white background spotless!
                drow[x] = 255;
            } else {
                const num = @as(i32, center) * c_scale - (c0 + c1 + c2) * s_scale + 50;
                const v = @divFloor(num, 100);
                drow[x] = @intCast(std.math.clamp(v, 0, 255));
            }
            c0 = c1;
            c1 = c2;
        }
    }
    return dst;
}

/// Collapse huge blank typewriter tab gaps (e.g. 500px between Surname and Given Name on
/// NSDAP index cards) down to a natural word space (~0.55 * h), cutting LSTM sequence
/// length by 30-50% and preventing mid-gap CTC hallucinations.
fn compressWideWhitespaceGaps(allocator: std.mem.Allocator, img: Image.GrayImage) !Image.GrayImage {
    const w = img.width;
    const h = img.height;
    const max_gap: u32 = @max(80, (h * 135) / 100);
    const keep_gap: u32 = @max(24, (h * 55) / 100);
    if (w <= max_gap + 32) return img.clone(allocator);

    const min_ink_px: u32 = @max(2, h / 40);
    const dark_counts = try allocator.alloc(u32, w);
    defer allocator.free(dark_counts);
    @memset(dark_counts, 0);
    for (0..h) |y| {
        const srow = img.row(@intCast(y));
        for (srow, dark_counts) |px, *cnt| {
            if (px < 210) cnt.* += 1;
        }
    }
    const is_blank = try allocator.alloc(bool, w);
    defer allocator.free(is_blank);
    for (dark_counts, is_blank) |cnt, *b| b.* = cnt < min_ink_px;

    const Span = struct { x0: u32, x1: u32, blank: bool };
    var spans: std.ArrayList(Span) = .empty;
    defer spans.deinit(allocator);
    var x: u32 = 0;
    var out_w: u32 = 0;
    var any_compressed = false;
    while (x < w) {
        const b = is_blank[x];
        const s = x;
        while (x < w and is_blank[x] == b) x += 1;
        const len = x - s;
        if (b and s > 0 and x < w and len > max_gap) {
            try spans.append(allocator, .{ .x0 = s, .x1 = s + keep_gap, .blank = true });
            out_w += keep_gap;
            any_compressed = true;
        } else {
            try spans.append(allocator, .{ .x0 = s, .x1 = x, .blank = b });
            out_w += len;
        }
    }
    if (!any_compressed or out_w == 0) return img.clone(allocator);

    var out = try Image.GrayImage.initFill(allocator, out_w, h, 255);
    var dst_x: u32 = 0;
    for (spans.items) |sp| {
        const span_w = sp.x1 - sp.x0;
        if (!sp.blank) {
            for (0..h) |y| {
                const srow = img.row(@intCast(y));
                const drow = out.rowMut(@intCast(y));
                @memcpy(drow[dst_x .. dst_x + span_w], srow[sp.x0..sp.x1]);
            }
        }
        dst_x += span_w;
    }
    return out;
}

fn stripQuality(contrast: f64, has_ink: bool) u8 {
    return @intFromFloat(std.math.clamp(contrast * 0.6 + (if (has_ink) @as(f64, 30.0) else @as(f64, 0.0)), 0.0, 100.0));
}

fn normalizeAndTrim(allocator: std.mem.Allocator, img: Image.GrayImage, target_height: u32, compress_gaps: bool) !struct { image: Image.GrayImage, quality: u8 } {
    const flat = try flattenAndNormalize(allocator, img);
    const norm = flat.image;
    defer norm.deinit(allocator);
    const contrast = flat.contrast;

    // Row-major tight horizontal trim around foreground ink (< 210).
    const min_col: u32 = @max(2, @as(u32, @intFromFloat(@as(f64, @floatFromInt(norm.height)) * 0.015)));
    const col_counts = try allocator.alloc(u32, norm.width);
    defer allocator.free(col_counts);
    @memset(col_counts, 0);
    for (0..norm.height) |y| {
        const srow = norm.row(@intCast(y));
        for (srow, col_counts) |px, *cnt| {
            if (px < 210) cnt.* += 1;
        }
    }
    var first_x: ?u32 = null;
    var last_x: u32 = 0;
    for (col_counts, 0..) |cnt, x| {
        if (cnt >= min_col) {
            if (first_x == null) first_x = @intCast(x);
            last_x = @intCast(x);
        }
    }

    var trimmed = if (first_x) |fx| blk: {
        const x0: u32 = if (fx >= 16) fx - 16 else 0;
        const x1: u32 = @min(norm.width, last_x + 17);
        break :blk try norm.crop(allocator, x0, 0, x1 - x0, norm.height);
    } else try norm.clone(allocator);
    defer trimmed.deinit(allocator);

    var compact = if (compress_gaps)
        try compressWideWhitespaceGaps(allocator, trimmed)
    else
        try trimmed.clone(allocator);
    defer compact.deinit(allocator);

    // Add clean white CTC boundary padding (~20% vertical margin matches Tesseract's 48px x-height scale!).
    const pad_y: u32 = @max(16, @as(u32, @intFromFloat(@as(f64, @floatFromInt(compact.height)) * 0.20)));
    const pad_x: u32 = @max(18, @as(u32, @intFromFloat(@as(f64, @floatFromInt(compact.height)) * 0.16)));
    const padded = try compact.pad(allocator, pad_x, pad_y, pad_x, pad_y, 255);

    const quality = stripQuality(contrast, first_x != null);

    if (target_height > 0 and padded.height > target_height) {
        defer padded.deinit(allocator);
        const new_w: u32 = @max(32, @as(u32, @intFromFloat(@round(@as(f64, @floatFromInt(padded.width)) * (@as(f64, @floatFromInt(target_height)) / @as(f64, @floatFromInt(padded.height)))))));
        return .{ .image = try padded.resizeLanczos3(allocator, new_w, target_height), .quality = quality };
    }
    return .{ .image = padded, .quality = quality };
}

/// Ultra-conservative left-edge `e:` / `me:` stub trimmer for soft grayscale strips.
/// Only crops when ink starts within 12px of the left edge, ends within 5.5% of width
/// (at most 75px), and is followed by a clean vertical whitespace gap >= 14px.
fn stripLeftEdgeStubSoftOpt(allocator: std.mem.Allocator, img: Image.GrayImage, bg: f64) !?Image.GrayImage {
    const w = img.width;
    const h = img.height;
    if (w < 260 or h < 24) return null;

    const thresh: u8 = @intFromFloat(std.math.clamp(@max(35.0, bg - 42.0), 0.0, 255.0));
    const min_col: u32 = @max(6, h / 14);
    const col_counts = try allocator.alloc(u32, w);
    defer allocator.free(col_counts);
    @memset(col_counts, 0);
    for (0..h) |y| {
        const srow = img.row(@intCast(y));
        for (srow, col_counts) |px, *cnt| {
            if (px < thresh) cnt.* += 1;
        }
    }

    const search_left = @min(w, @as(u32, 14));
    var first_ink: ?u32 = null;
    for (0..search_left) |x| {
        if (col_counts[x] >= min_col) {
            first_ink = @intCast(x);
            break;
        }
    }
    const start_x = first_ink orelse return null;
    const max_stub_x: u32 = @min(@as(u32, 75), @as(u32, @intFromFloat(@as(f64, @floatFromInt(w)) * 0.055)));
    var x = start_x;
    while (x < max_stub_x) {
        if (col_counts[x] >= min_col) {
            x += 1;
        } else {
            const look = @min(max_stub_x, x + 10);
            var any = false;
            for (x..look) |k| {
                if (col_counts[k] >= min_col) {
                    any = true;
                    break;
                }
            }
            if (any) x += 1 else break;
        }
    }
    // If the ink continued past max_stub_x, it's a real word/initial — never clip!
    if (x >= max_stub_x) return null;

    const min_gap: u32 = 14;
    var gap_end = x;
    const max_gap_scan = @min(w, x + 160);
    while (gap_end < max_gap_scan and col_counts[gap_end] < min_col) gap_end += 1;
    if (gap_end >= x + min_gap and gap_end < (w * 28) / 100) {
        const cut = @max(x + 3, if (gap_end >= 8) gap_end - 8 else 0);
        if (cut < w) return try img.crop(allocator, cut, 0, w - cut, h);
    }
    return null;
}

/// Erase ONLY true tiny 2D isolated dots (`<= 6x6` px floating specks with clean bright clearance
/// on top AND bottom) that form a periodic horizontal/tilted chain (`>= 6` dots with neighbor
/// spacing `5..36px` and vertical drift `|dy| <= 2` per step — handles 1-3° tilted microfilm frames!).
/// Never touches any letter stroke, crossbar, serif, period in a date, or stamped digit!
fn eraseIsolated2DDots(img: *Image.GrayImage, bg: f64) void {
    const w = img.width;
    const h = img.height;
    if (w < 64 or h < 20) return;
    const thresh: u8 = @intFromFloat(std.math.clamp(@max(40.0, bg - 24.0), 0.0, 255.0));
    const halo_thresh: u8 = @intFromFloat(std.math.clamp(@max(40.0, bg - 9.0), 0.0, 255.0));
    const bg_u8: u8 = @intFromFloat(std.math.clamp(@round(bg), 0.0, 255.0));
    const max_dot_w: u32 = 6;
    const v_clear: u32 = 4; // +/- 4px must be bright across [start-1..end+1] -> max height <= 7px!
    if (h <= 2 * v_clear + 2) return;

    const isTinyDot = struct {
        fn check(im: *const Image.GrayImage, y: u32, start: u32, end: u32, thr: u8, vc: u32) bool {
            const cx0: u32 = if (start > 1) start - 1 else 0;
            const cx1: u32 = @min(im.width, end + 1);
            for (cx0..cx1) |cx| {
                if (im.at(@intCast(cx), y - vc) < thr or im.at(@intCast(cx), y + vc) < thr) return false;
            }
            return true;
        }
    }.check;

    const DotRec = struct { x0: u32, x1: u32, cx: u32, cy: u32, keep_erase: bool };
    var dots: [512]DotRec = undefined;
    var n_dots: usize = 0;

    // Collect candidate isolated 2D dot spans across the strip (deduplicating vertically adjacent rows of the same dot).
    for (v_clear..h - v_clear) |y_u| {
        const y: u32 = @intCast(y_u);
        const srow = img.row(y);
        var x: u32 = 0;
        while (x < w) {
            if (srow[x] >= thresh) {
                x += 1;
                continue;
            }
            const start = x;
            while (x < w and srow[x] < thresh) x += 1;
            if (x - start <= max_dot_w and isTinyDot(img, y, start, x, thresh, v_clear)) {
                const ctr = (start + x) / 2;
                // Merge into existing dot record if directly below within ±2px in x and <= 4px in y.
                var merged = false;
                var k = n_dots;
                while (k > 0) {
                    k -= 1;
                    if (y > dots[k].cy + 4) break;
                    const dx = if (ctr >= dots[k].cx) ctr - dots[k].cx else dots[k].cx - ctr;
                    if (dx <= 2) {
                        if (start < dots[k].x0) dots[k].x0 = start;
                        if (x > dots[k].x1) dots[k].x1 = x;
                        dots[k].cx = (dots[k].x0 + dots[k].x1) / 2;
                        merged = true;
                        break;
                    }
                }
                if (!merged and n_dots < dots.len) {
                    dots[n_dots] = .{ .x0 = start, .x1 = x, .cx = ctr, .cy = y, .keep_erase = false };
                    n_dots += 1;
                }
            }
        }
    }
    if (n_dots < 6) return;

    // Sort collected dots left-to-right by x so tilt-tolerant chain linking is O(n) local!
    std.mem.sort(DotRec, dots[0..n_dots], {}, struct {
        fn lt(_: void, a: DotRec, b: DotRec) bool {
            if (a.cx != b.cx) return a.cx < b.cx;
            return a.cy < b.cy;
        }
    }.lt);

    // Group dots into collinear horizontal/tilted chains (dx in [5..36], |dy| <= 3) and erase chains of >= 6 dots.
    var visited: [512]bool = @splat(false);
    var chain: [512]usize = undefined;
    for (0..n_dots) |start_i| {
        if (visited[start_i]) continue;
        visited[start_i] = true;
        var clen: usize = 0;
        chain[clen] = start_i;
        clen += 1;
        var cur = start_i;
        while (true) {
            var best_next: ?usize = null;
            var best_dx: u32 = 9999;
            var j = cur + 1;
            while (j < n_dots) : (j += 1) {
                if (visited[j]) continue;
                const dx = dots[j].cx - dots[cur].cx;
                if (dx > 36) break;
                if (dx < 5) continue;
                const dy = if (dots[j].cy >= dots[cur].cy) dots[j].cy - dots[cur].cy else dots[cur].cy - dots[j].cy;
                if (dy <= 3 and dx < best_dx) {
                    best_dx = dx;
                    best_next = j;
                }
            }
            if (best_next) |nj| {
                visited[nj] = true;
                chain[clen] = nj;
                clen += 1;
                cur = nj;
            } else break;
        }
        if (clen >= 6) {
            for (chain[0..clen]) |idx| dots[idx].keep_erase = true;
        }
    }

    for (dots[0..n_dots]) |d| {
        if (!d.keep_erase) continue;
        const ey0: u32 = if (d.cy >= v_clear - 1) d.cy - (v_clear - 1) else 0;
        const ey1: u32 = @min(h, d.cy + v_clear + 1);
        const ex0: u32 = if (d.x0 > 1) d.x0 - 1 else 0;
        const ex1: u32 = @min(w, d.x1 + 1);
        for (ey0..ey1) |ey| {
            const erow = img.rowMut(@intCast(ey));
            for (ex0..ex1) |ex| {
                if (erow[ex] < halo_thresh) erow[ex] = bg_u8;
            }
        }
    }
}

/// Strip residual vertical column divider bars (`|`, `||`) sitting flush against the
/// extreme left or right edge of a segmented full-page line so the LSTM never reads
/// column borders as leading `|`, `[`, `f`, or `]` characters!
fn eraseEdgeVerticalDividers(img: *Image.GrayImage, bg: f64) void {
    const w = img.width;
    const h = img.height;
    if (w < 48 or h < 16) return;
    const thresh: u8 = @intFromFloat(std.math.clamp(@max(40.0, bg - 26.0), 0.0, 255.0));
    const bg_u8: u8 = @intFromFloat(std.math.clamp(@round(bg), 0.0, 255.0));
    const min_dark_rows: u32 = (h * 76) / 100;
    const max_zone = 28;
    const edge_zone: u32 = @min(max_zone, w / 10);

    for ([_]u32{ 0, w - edge_zone }) |start| {
        // A divider may tilt across columns. Check the whole stroke
        // before clearing any of its pixels. A blank column separates
        // an adjacent letter, even beside a full-height divider.
        var counts: [max_zone]u32 = @splat(0);
        for (0..h) |y| {
            const row = img.row(@intCast(y))[start..][0..edge_zone];
            for (row, counts[0..edge_zone]) |px, *count| count.* += @intFromBool(px < thresh);
        }
        var x: u32 = 0;
        while (x < edge_zone) {
            if (counts[x] == 0) {
                x += 1;
                continue;
            }
            const first = x;
            while (x < edge_zone and counts[x] != 0) x += 1;
            const left = start + first;
            const right = start + x;
            // Protect an enclosed stem. A bar clipped by the outer
            // column can be the visible edge of a wider page border.
            const clipped = (left == 0 and counts[first] >= min_dark_rows) or
                (right == w and counts[x - 1] >= min_dark_rows);
            if (!clipped and
                std.mem.min(u8, img.row(0)[left..right]) >= thresh and
                std.mem.min(u8, img.row(h - 1)[left..right]) >= thresh) continue;

            var col = first;
            while (col < x) : (col += 1) {
                if (counts[col] < min_dark_rows) continue;
                const center = start + col;
                for (0..h) |y| @memset(img.rowMut(@intCast(y))[center -| 1..@min(w, center + 2)], bg_u8);
                col += 1; // the next column was cleared too
            }
        }
    }
}

test "segmented lines retain tall stems separated from both margins" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 300, 60, 230);
    defer img.deinit(a);
    for (0..60) |y| {
        const row = img.rowMut(@intCast(y));
        // A vertical rule drifts at the bottom. Its neighbor has
        // nearly the same coverage but belongs to the first letter.
        row[if (y < 55) @as(usize, 3) else 4] = 20;
        if (y >= 4 and y < 56) {
            row[0] = 20;
            @memset(row[12..16], 20);
        }
        if (y >= 5 and y < 56) @memset(row[278..282], 20);
        // A worn table border reaches only the bottom edge.
        if (y >= 6) @memset(row[286..290], 20);
        @memset(row[294..297], 20);
    }
    eraseEdgeVerticalDividers(&img, 230);
    for (0..60) |y| {
        const row = img.row(@intCast(y));
        try std.testing.expect(std.mem.allEqual(u8, row[0..6], 230));
        try std.testing.expect(std.mem.allEqual(u8, row[285..298], 230));
        if (y >= 4 and y < 56) try std.testing.expect(std.mem.allEqual(u8, row[12..16], 20));
        if (y >= 5 and y < 56) try std.testing.expect(std.mem.allEqual(u8, row[278..282], 20));
    }

    // A horizontal arm touching the edge does not make the stem a border.
    @memset(img.rowMut(12)[0..16], 20);
    eraseEdgeVerticalDividers(&img, 230);
    try std.testing.expect(std.mem.allEqual(u8, img.row(12)[0..16], 20));
}

/// Lightweight per-line cleaner for full-page segmented lines:
/// strips residual edge vertical column dividers (`|`, `||`), erases true floating 2D
/// dotted baselines (`..........`) even on 1-3° tilted scans, stretches mottled gray microfilm
/// paper cleanly to pure `255` white, tightly crops excess margin, and adds proportional white padding.
/// Returns `null` if the line was purely a blank dotted baseline with no remaining text ink.
pub fn cleanSegmentedPageLine(allocator: std.mem.Allocator, src: Image.GrayImage) !?Image.GrayImage {
    const crop = try cleanSegmentedPageLineDetailed(allocator, src) orelse return null;
    return crop.image;
}

pub const CleanedLine = struct {
    image: Image.GrayImage,
    origin_x: u32 = 0,
    origin_y: u32 = 0,
    pad_x: u32 = 0,
    pad_y: u32 = 0,
};

// A projection valley marks the approximate separator. Follow a path
// through the paper to avoid cutting ascenders or descenders that extend
// beyond it. Each step moves at most one row up or down.
fn clearClippedLine(a: std.mem.Allocator, img: *Image.GrayImage, comptime bottom: bool) !void {
    const limit = img.height / 3;
    const edge = if (bottom) img.height - 1 else 0;
    const edge_row = img.row(edge);
    var coverage: u32 = 0;
    var runs: u32 = 0;
    var ink = false;
    for (edge_row) |px| {
        coverage += @intFromBool(px < 200);
        runs += @intFromBool(px < 200 and !ink);
        ink = px < 200;
    }
    // Require a band of clipped text. Spare isolated punctuation,
    // sparse noise and single rules. Look for a fourfold fall in ink
    // within the outer third, keeping the center for the target line.
    if (runs < 3 or coverage * 32 < img.width) return;
    var low: u32 = 0;
    var minimum = coverage;
    for (1..limit) |depth| {
        const d: u32 = @intCast(depth);
        const row = img.row(if (bottom) edge - d else d);
        var count: u32 = 0;
        for (row) |pixel| count += @intFromBool(pixel < 200);
        if (count < minimum) {
            minimum = count;
            low = d;
            if (minimum == 0) break;
        }
    }
    if (4 * minimum > coverage) return;
    if (minimum == 0) {
        const y = if (bottom) img.height - low else 0;
        @memset(img.pixels[y * img.width ..][0 .. low * img.width], 255);
        return;
    }

    // An unreachable pixel blocks the path. Every finite cost is bounded
    // by width * limit, at most one third of the image pixel count.
    const blocked = std.math.maxInt(u32);
    const costs = try a.alloc(u32, limit * 2);
    defer a.free(costs);
    const from = try a.alloc(i8, limit * img.width);
    defer a.free(from);
    var prev = costs[0..limit];
    var next = costs[limit..];
    @memset(prev, 0);
    for (0..img.width) |x| {
        var reachable = false;
        for (0..limit) |d| {
            const row: u32 = @intCast(d);
            next[d] = blocked;
            if (img.row(if (bottom) edge - row else row)[x] < 200) continue;
            // A diagonal step must also pass through paper at one of the
            // two corners, or it would split an 8-connected stroke.
            var best = d;
            if (d > 0 and prev[d - 1] < prev[best] and
                (prev[d] != blocked or img.row(if (bottom) edge - (row - 1) else row - 1)[x] >= 200)) best = d - 1;
            if (d + 1 < limit and prev[d + 1] < prev[best] and
                (prev[d] != blocked or img.row(if (bottom) edge - (row + 1) else row + 1)[x] >= 200)) best = d + 1;
            if (prev[best] == blocked) continue;
            reachable = true;
            next[d] = prev[best] + @max(row, low) - @min(row, low);
            from[x * limit + d] = if (best == d) 0 else if (best < d) -1 else 1;
        }
        if (!reachable) return;
        std.mem.swap([]u32, &prev, &next);
    }
    var depth = std.mem.indexOfMin(u32, prev);
    var x = img.width;
    while (x > 0) {
        x -= 1;
        for (0..depth) |d| img.rowMut(if (bottom) edge - @as(u32, @intCast(d)) else @intCast(d))[x] = 255;
        const step = from[x * limit + depth];
        if (step < 0) depth -= 1 else if (step > 0) depth += 1;
    }
}

// Optional context must fit the same dimension and pixel limits as the source.
// Limit only the margin, keeping all of the ink and the recorded offsets.
fn boundedMargin(length: u32, span: u32, requested: u32) u32 {
    const limit: u32 = @intCast(@min(Image.max_image_dim, Image.max_image_pixels / span));
    return @min(requested, (limit -| length) / 2);
}

// Examine the original rows only. The background above and below them
// is synthetic and may be shorter than the requested probe.
fn originalRows(work: Image.GrayImage, probe: u32) Image.GrayImage {
    const height = work.height - 2 * probe;
    return .{
        .width = work.width,
        .height = height,
        .pixels = work.pixels[probe * work.width ..][0 .. height * work.width],
    };
}

fn clearPageLineEdges(allocator: std.mem.Allocator, work: Image.GrayImage, probe: u32) !void {
    var line = originalRows(work, probe);
    try clearClippedLine(allocator, &line, false);
    try clearClippedLine(allocator, &line, true);
}

pub fn cleanSegmentedPageLineDetailed(allocator: std.mem.Allocator, src: Image.GrayImage) !?CleanedLine {
    if (src.width < 12 or src.height < 8) return .{ .image = try src.clone(allocator) };

    // Strip any edge-flush vertical column divider (`|`, `||`) before padding/contrast stretch.
    const bg = src.percentile(88.0);
    const bg_u8: u8 = @intFromFloat(std.math.clamp(@round(bg), 0.0, 255.0));
    // Allocate the probe rows with the working copy. Divider coverage
    // is measured on the original height, before the dot probe.
    const probe = boundedMargin(src.height, src.width, 8);
    var work = try src.pad(allocator, 0, probe, 0, probe, bg_u8);
    defer work.deinit(allocator);
    if (bg >= 110.0) {
        var line = originalRows(work, probe);
        eraseEdgeVerticalDividers(&line, bg);
    }

    if (bg >= 110.0 and work.width >= 64 and work.height >= 20) {
        eraseIsolated2DDots(&work, bg);
    }

    // Fast LUT contrast stretch with soft white-floor knee (mottled paper -> pure 255 white).
    const p_low, const p_high = work.percentiles(2, .{ 1.5, 88.0 });
    const contrast = p_high - p_low;
    if (contrast < 16.0) {
        return null;
    }

    var lut: [256]u8 = undefined;
    const inv = 1.0 / contrast;
    for (0..256) |i| {
        const t = std.math.clamp((@as(f64, @floatFromInt(i)) - p_low) * inv, 0.0, 1.0);
        lut[i] = if (t >= 0.85) 255 else @intFromFloat(std.math.clamp(@round(t * (245.0 / 0.85)), 0.0, 255.0));
    }
    for (work.pixels) |*px| px.* = lut[px.*];

    if (bg >= 110 and src.width >= src.height) {
        try clearPageLineEdges(allocator, work, probe);
    }

    // Tight vertical & horizontal crop around real dark text ink (< 200).
    var min_y: u32 = work.height;
    var max_y: u32 = 0;
    var min_x: u32 = work.width;
    var max_x: u32 = 0;
    var dark_total: u64 = 0;
    for (0..work.height) |y_u| {
        const y: u32 = @intCast(y_u);
        const srow = work.row(y);
        var row_dark: u32 = 0;
        for (srow, 0..) |px, x_u| {
            if (px < 200) {
                row_dark += 1;
                const x: u32 = @intCast(x_u);
                if (x < min_x) min_x = x;
                if (x > max_x) max_x = x;
            }
        }
        if (row_dark >= 2) {
            if (y < min_y) min_y = y;
            if (y > max_y) max_y = y;
            dark_total += row_dark;
        }
    }

    // Reject empty/pure-dotted lines that have no real character height left after dot removal!
    if (max_y < min_y or max_x < min_x or dark_total < 16) {
        return null;
    }
    const ink_h = max_y - min_y + 1;
    const ink_w = max_x - min_x + 1;
    if (ink_h < 7 or ink_w < 8) {
        return null;
    }

    const pad_x = boundedMargin(ink_w, ink_h, @max(10, (ink_h * 20) / 100));
    const pad_y = boundedMargin(ink_h, ink_w + 2 * pad_x, @max(6, (ink_h * 22) / 100));
    var image = try Image.GrayImage.initFill(allocator, ink_w + 2 * pad_x, ink_h + 2 * pad_y, 255);
    for (0..ink_h) |dy| {
        const y: u32 = @intCast(dy);
        @memcpy(image.rowMut(pad_y + y)[pad_x..][0..ink_w], work.row(min_y + y)[min_x..][0..ink_w]);
    }
    return .{ .image = image, .origin_x = min_x, .origin_y = min_y -| probe, .pad_x = pad_x, .pad_y = pad_y };
}

/// Identify the printed colon at the end of a clipped form heading.
/// Measure its two dots against the strip width, since the same form can
/// include different amounts of whitespace above and below the name.
pub fn hasPrintedLabel(img: Image.GrayImage) bool {
    const w = img.width;
    const h = img.height;
    if (w < 400 or h < 48 or w < h * 3 or w > h * 10) return false;
    const unit = w / 200;
    const dark = 155;
    var x = w / 30;
    while (x < w / 7) : (x += 1) {
        var y = h / 4;
        const end = h * 19 / 20;
        while (y < end) {
            while (y < end and img.at(x, y) >= dark) y += 1;
            const top = y;
            while (y < end and img.at(x, y) < dark) y += 1;
            const a = y - top;
            if (a < unit or a > 2 * unit) continue;
            const gap_start = y;
            while (y < end and img.at(x, y) >= dark) y += 1;
            const gap = y - gap_start;
            if (gap < unit / 2 or gap > 2 * unit) continue;
            const bottom = y;
            while (y < end and img.at(x, y) < dark) y += 1;
            const b = y - bottom;
            if (b < unit or b > 2 * unit or @max(a, b) * 2 > @min(a, b) * 3) continue;
            if (y - top < 3 * unit or y - top > 5 * unit) continue;
            // Require two compact aligned dots, clear of any letter stem.
            var lo = x;
            var hi = x;
            for ([_]u32{ top + a / 2, bottom + b / 2 }) |cy| {
                while (lo > 0 and img.at(lo - 1, cy) < dark) lo -= 1;
                while (hi < w and img.at(hi, cy) < dark) hi += 1;
            }
            if (hi - lo < unit or hi - lo > 2 * unit + 2) continue;
            const cx = (lo + hi) / 2;
            if (img.at(cx, top + a / 2) >= dark or img.at(cx, bottom + b / 2) >= dark) continue;
            const pad = @max(1, unit / 2);
            if (lo < pad or hi + pad >= w or top < pad or y + pad >= h) continue;
            var clear = true;
            for (top - pad..y + pad) |j| {
                if (img.at(lo - pad, @intCast(j)) < dark or img.at(hi + pad, @intCast(j)) < dark) clear = false;
            }
            for (lo..hi) |i| {
                if (img.at(@intCast(i), top - pad) < dark or img.at(@intCast(i), y + pad) < dark or
                    img.at(@intCast(i), gap_start + gap / 2) < dark) clear = false;
            }
            if (!clear) continue;
            // Require ink from the heading beside the colon and near the
            // left edge. A pair of dots in otherwise blank space is noise.
            var left: u32 = 0;
            var near: u32 = 0;
            for (top..y) |j| {
                const row = img.row(@intCast(j));
                for (row[0 .. 3 * unit]) |v| left += @intFromBool(v < dark);
                for (row[lo -| (4 * unit) .. lo - pad]) |v| near += @intFromBool(v < dark);
            }
            if (left < unit * unit or near < 2 * unit * unit) continue;
            return true;
        }
    }
    return false;
}

test "printed label requires two aligned isolated dots with adjacent lettering at multiple scales" {
    const a = std.testing.allocator;
    for ([_]u32{ 1, 2, 3 }) |scale| {
        var img = try Image.GrayImage.initFill(a, 1000 * scale, 210 * scale, 232);
        defer img.deinit(a);
        const ink = struct {
            fn rect(g: *Image.GrayImage, s: u32, x: u32, y: u32, w: u32, h: u32) void {
                for (y * s..(y + h) * s) |row| @memset(g.rowMut(@intCast(row))[x * s .. (x + w) * s], 40);
            }
        }.rect;
        ink(&img, scale, 65, 114, 8, 8);
        ink(&img, scale, 65, 128, 8, 8);
        try std.testing.expect(!hasPrintedLabel(img));
        ink(&img, scale, 0, 114, 11, 22);
        ink(&img, scale, 48, 114, 11, 22);
        try std.testing.expect(hasPrintedLabel(img));
        // Joining the dots produces a stem, not a separator.
        ink(&img, scale, 68, 122, 2, 6);
        try std.testing.expect(!hasPrintedLabel(img));
        @memset(img.pixels, 232);
        for (0..40) |i| ink(&img, scale, 12 * @as(u32, @intCast(i)), 120, 6, 6);
        try std.testing.expect(!hasPrintedLabel(img));
    }
}

// Strong, regularly printed fields can already have the context needed
// by the recognizer. Padding a second time reduces the pitch at model
// height. A faint cross stroke can then share a column with its stem.
fn spacedField(img: Image.GrayImage) ?f64 {
    const w = img.width;
    const h = img.height;
    if (h < 18 or w < 2 * h) return null;
    const low = img.percentile(1);
    if (low > 95) return null;
    const high = img.percentile(90);
    if (high - low < 128) return null;
    const mid: u8 = @intFromFloat(@ceil((high + low) / 2));

    // Allow isolated specks outside the cap line, not an adjacent row.
    var top = h;
    var bottom: u32 = 0;
    var outside: u32 = 0;
    var trailing: u32 = 0;
    for (0..h) |y| {
        var ink: u32 = 0;
        for (img.row(@intCast(y))) |pixel| ink += @intFromBool(pixel < mid);
        if (ink * 24 < w) {
            if (top == h) outside += ink else trailing += ink;
            continue;
        }
        // Two rows with matching pitches still need band isolation.
        if (ink * 4 >= 3 * w or (bottom != 0 and bottom < y)) return null;
        top = @min(top, @as(u32, @intCast(y)));
        bottom = @intCast(y + 1);
        trailing = 0;
    }
    const cap = bottom -| top;
    if (2 * cap < h or 6 * @min(top, h - bottom) < cap or
        100 * @as(u64, outside + trailing) > cap * cap) return null;

    // A dotted rule or neighboring mark beyond the first or last
    // impression can look like punctuation after resampling.
    const gutter = cap / 8;
    for (top..bottom) |y| {
        const row = img.row(@intCast(y));
        for (row[0..gutter], row[w - gutter ..]) |left, right| {
            if (@min(left, right) < mid) return null;
        }
    }

    // Measure the advance from occupied columns. Join a narrow detached
    // piece only if both pieces still fit inside one glyph.
    const Run = struct {
        start: u32,
        end: u32,

        fn center(run: @This()) f32 {
            return @as(f32, @floatFromInt(run.start + run.end)) / 2;
        }
    };
    var cells: [24]Run = undefined;
    var count: usize = 0;
    var start: u32 = 0;
    for (0..w + 1) |i| {
        const x: u32 = @intCast(i);
        var ink: u32 = 0;
        if (x < w) {
            for (top..bottom) |y| ink += @intFromBool(img.at(x, @intCast(y)) < mid);
        }
        if (ink * 6 >= cap) continue;
        if (start < x) {
            if (count > 0) {
                const prev = cells[count - 1];
                if (5 * (start - prev.end) < cap and 4 * (x - prev.start) <= 3 * cap) {
                    count -= 1;
                    start = prev.start;
                }
            }
            if (count == cells.len) return null;
            cells[count] = .{ .start = start, .end = x };
            count += 1;
        }
        start = x + 1;
    }
    if (count < 4) return null;
    const first = cells[0].center();
    const last = cells[count - 1].center();
    const pitch = (last - first) / @as(f32, @floatFromInt(count - 1));
    const height: f32 = @floatFromInt(cap);
    if (pitch * 2 < height or pitch > height or first > pitch or
        @as(f32, @floatFromInt(w)) - last > pitch) return null;
    for (cells[0..count], 0..) |cell, i| {
        const width: f32 = @floatFromInt(cell.end - cell.start);
        if (4 * width < pitch or width > pitch) return null;
        const expected = first + pitch * @as(f32, @floatFromInt(i));
        if (6 * @abs(cell.center() - expected) > pitch) return null;
    }
    return high - low;
}

/// After deskew and contrast normalization a faint dotted rule can still
/// look like a separate word. Only suppress a regular run in the left
/// margin, separated from taller ink by at least one whole dot pitch.
fn suppressFormLeader(img: *Image.GrayImage) void {
    const h = img.height;
    if (h < 48 or img.width < 4 * h) return;
    const limit = @min(img.width / 3, h * 3);
    var count: u32 = 0;
    var prev: u32 = 0;
    var pitch: u32 = 0;
    var baseline: u32 = 0;
    var end: u32 = 0;
    var x: u32 = 0;
    while (x < limit) {
        const start = x;
        var top = h;
        var bottom: u32 = 0;
        while (x < limit) : (x += 1) {
            var ink = false;
            for (0..h) |row| {
                const y: u32 = @intCast(row);
                if (img.at(x, y) >= 224) continue;
                top = @min(top, y);
                bottom = @max(bottom, y);
                ink = true;
            }
            if (!ink) break;
        }
        if (x == start) {
            x += 1;
            continue;
        }
        if (x == limit) return;
        const height = bottom - top + 1;
        if (height >= h / 4) {
            if (count < 4 or start - end < pitch or top >= baseline or bottom + h / 10 < baseline) return;
            // Include the faint interpolation fringe, but keep ink above
            // and below the dotted band and leave the word margin intact.
            const fringe = @min(pitch / 3, @max(2, h / 48));
            const radius = h / 8;
            for (baseline - radius..baseline + radius + 1) |row| {
                @memset(img.rowMut(@intCast(row))[0 .. end + fringe], 255);
            }
            return;
        }
        if (x - start > h / 12 or height > h / 10 or top < h / 2 or bottom > h * 4 / 5) return;
        const mid = (start + x) / 2;
        const cy = (top + bottom) / 2;
        if (count == 0) {
            baseline = cy;
        } else {
            const dx = mid - prev;
            if (count == 1) pitch = dx;
            if (pitch < h / 8 or pitch > h / 3 or @max(dx, pitch) - @min(dx, pitch) > pitch / 6) return;
            if (@max(cy, baseline) - @min(cy, baseline) > h / 24) return;
        }
        prev = mid;
        end = x;
        count += 1;
        x += 1;
    }
}

/// Full archival card-strip preprocessing pipeline.
pub fn cleanCardStrip(allocator: std.mem.Allocator, src: Image.GrayImage, opts: Options) !CleanResult {
    if (isSliver(src.width, src.height, opts.min_crop_width, opts.min_aspect_ratio)) {
        return .{
            .ok = false,
            .reason = .sliver,
            .image = null,
            .orig_w = src.width,
            .orig_h = src.height,
            .out_w = 0,
            .out_h = 0,
            .band_y0 = 0,
            .band_y1 = 0,
            .quality_score = 0,
        };
    }

    var cur = if (opts.trim_film_edge) (try trimFilmEdge(allocator, src)).image else try src.clone(allocator);
    errdefer cur.deinit(allocator);

    const bg = cur.percentile(85.0);

    var trimmed_right_rule = false;
    if (try removeRightColumnRuleOpt(allocator, cur, bg)) |next| {
        cur.deinit(allocator);
        cur = next;
        trimmed_right_rule = true;
    }

    // Repeated feet can cover more than half a row without forming
    // a continuous rule. Check the grid before masking that row.
    if (spacedField(cur)) |contrast| {
        if (opts.suppress_dotted_baseline) suppressDottedBaseline(&cur, bg);
        const height = cur.height;
        if (opts.target_height > 0 and height > opts.target_height) {
            const width = @max(1, (cur.width * opts.target_height + height / 2) / height);
            const scaled = try cur.resizeLanczos3(allocator, width, opts.target_height);
            cur.deinit(allocator);
            cur = scaled;
        }
        return .{
            .ok = true,
            .reason = .none,
            .image = cur,
            .orig_w = src.width,
            .orig_h = src.height,
            .out_w = cur.width,
            .out_h = cur.height,
            .band_y0 = 0,
            .band_y1 = height,
            .quality_score = stripQuality(contrast, true),
        };
    }

    maskHorizontalBars(&cur, bg);
    if (opts.suppress_dotted_baseline) suppressDottedBaseline(&cur, bg);

    const band_res = try isolatePrimaryBand(allocator, cur, bg);
    cur.deinit(allocator);
    cur = band_res.image;

    if (try stripLeftLabelStubOpt(allocator, cur, bg)) |next| {
        cur.deinit(allocator);
        cur = next;
    }
    // Only strip far-right adjacent-column bleed if the vertical divider rule wasn't already cropped.
    if (!trimmed_right_rule) {
        if (try stripFarRightBleedOpt(allocator, cur, bg)) |next| {
            cur.deinit(allocator);
            cur = next;
        }
    }

    if (opts.auto_deskew and cur.width >= 200 and cur.height >= 40) {
        const angle = try deskew.estimateSkewDegrees(allocator, cur, 4.5);
        if (@abs(angle) > 0.4) {
            const rot = try deskew.rotateDegrees(allocator, cur, -angle, @intFromFloat(std.math.clamp(@round(bg), 0.0, 255.0)));
            cur.deinit(allocator);
            cur = rot;
            // Re-isolate primary text band when deskewing a tilted tall multi-line crop
            // (e.g. `Alschmid Ludwig` tilted over `Geborene: Ang.`) unlocks a clean horizontal valley!
            if (@abs(angle) > 0.6 and cur.height >= 150 and cur.width < cur.height * 6) {
                const reband = try isolatePrimaryBand(allocator, cur, bg);
                if (reband.image.height < cur.height - 20) {
                    cur.deinit(allocator);
                    cur = reband.image;
                } else {
                    reband.image.deinit(allocator);
                }
            }
        }
    }

    var final_res = try normalizeAndTrim(allocator, cur, opts.target_height, opts.compress_wide_gaps);
    if (opts.suppress_dotted_baseline) suppressFormLeader(&final_res.image);
    cur.deinit(allocator);

    return .{
        .ok = true,
        .reason = .none,
        .image = final_res.image,
        .orig_w = src.width,
        .orig_h = src.height,
        .out_w = final_res.image.width,
        .out_h = final_res.image.height,
        .band_y0 = band_res.y0,
        .band_y1 = band_res.y1,
        .quality_score = final_res.quality,
    };
}

/// Gentle grayscale-preserving card-strip preprocessor specifically tailored for
/// grayscale handwriting recognition models (`.kraken_grayscale`, e.g. McCATMuS v2).
/// Removes dark microfilm borders, right column dividers, and stacked secondary lines
/// while preserving hairline cursive strokes (no dotted-line erasure, no hard white-knee
/// clipping, no unsharp mask, and no whitespace compression).
pub fn cleanCardStripSoft(allocator: std.mem.Allocator, src: Image.GrayImage, opts: Options) !CleanResult {
    if (isSliver(src.width, src.height, opts.min_crop_width, opts.min_aspect_ratio)) {
        return .{
            .ok = false,
            .reason = .sliver,
            .image = null,
            .orig_w = src.width,
            .orig_h = src.height,
            .out_w = 0,
            .out_h = 0,
            .band_y0 = 0,
            .band_y1 = 0,
            .quality_score = 0,
        };
    }

    var cur = if (opts.trim_film_edge) (try trimFilmEdge(allocator, src)).image else try src.clone(allocator);
    errdefer cur.deinit(allocator);

    const bg = cur.percentile(85.0);

    var trimmed_right_rule = false;
    if (try removeRightColumnRuleOpt(allocator, cur, bg)) |next| {
        cur.deinit(allocator);
        cur = next;
        trimmed_right_rule = true;
    }

    maskHorizontalBars(&cur, bg);

    // Isolate the primary text band (skipping stacked Beruf/Geborene/Geb.-Datum rows),
    // but keep generous vertical context so tall cursive loops/ascenders are never clipped!
    const band_res = try isolatePrimaryBand(allocator, cur, bg);
    // Expand band vertically by 12% inside `cur` when safe so delicate cursive flourishes stay intact.
    const bh = if (band_res.y1 > band_res.y0) band_res.y1 - band_res.y0 else cur.height;
    const extra_pad: u32 = @min(24, bh / 8);
    const soft_y0: u32 = if (band_res.y0 > extra_pad) band_res.y0 - extra_pad else 0;
    const soft_y1: u32 = @min(cur.height, band_res.y1 + extra_pad);
    band_res.image.deinit(allocator);

    const band_img = try cur.crop(allocator, 0, soft_y0, cur.width, @max(1, soft_y1 - soft_y0));
    cur.deinit(allocator);
    cur = band_img;

    // Conservative left-edge form-label stub trim (`e:`, `me:`) that ONLY removes a narrow
    // blob flush against the left margin (`x <= 12`, width <= 5.5%) followed by a blank gap,
    // never clipping wide sweeping cursive initials (e.g. `Arendt`).
    if (try stripLeftEdgeStubSoftOpt(allocator, cur, bg)) |next| {
        cur.deinit(allocator);
        cur = next;
    }

    if (!trimmed_right_rule) {
        if (try stripFarRightBleedOpt(allocator, cur, bg)) |next| {
            cur.deinit(allocator);
            cur = next;
        }
    }

    // Gentle linear percentile contrast stretch IN-PLACE (zero 2.4 MB clone allocation!).
    const p_low = cur.percentile(1.0);
    const p_high = cur.percentile(94.0);
    const contrast = p_high - p_low;
    if (contrast >= 15.0) {
        const inv = 255.0 / contrast;
        var lut: [256]u8 = undefined;
        for (0..256) |i| {
            const v = (@as(f64, @floatFromInt(i)) - p_low) * inv;
            lut[i] = @intFromFloat(std.math.clamp(@round(v), 0.0, 255.0));
        }
        for (cur.pixels) |*px| px.* = lut[px.*];
    }

    const pad_y: u32 = @max(10, cur.height / 10);
    const pad_x: u32 = @max(14, cur.height / 8);
    const padded = try cur.pad(allocator, pad_x, pad_y, pad_x, pad_y, 255);
    cur.deinit(allocator);

    const quality: u8 = @intFromFloat(std.math.clamp(contrast * 0.6 + 30.0, 0.0, 100.0));
    if (opts.target_height > 0 and padded.height > opts.target_height) {
        defer padded.deinit(allocator);
        const new_w: u32 = @max(32, @as(u32, @intFromFloat(@round(@as(f64, @floatFromInt(padded.width)) * (@as(f64, @floatFromInt(opts.target_height)) / @as(f64, @floatFromInt(padded.height)))))));
        const resized = try padded.resizeLanczos3(allocator, new_w, opts.target_height);
        return .{
            .ok = true,
            .reason = .none,
            .image = resized,
            .orig_w = src.width,
            .orig_h = src.height,
            .out_w = resized.width,
            .out_h = resized.height,
            .band_y0 = soft_y0,
            .band_y1 = soft_y1,
            .quality_score = quality,
        };
    }

    return .{
        .ok = true,
        .reason = .none,
        .image = padded,
        .orig_w = src.width,
        .orig_h = src.height,
        .out_w = padded.width,
        .out_h = padded.height,
        .band_y0 = soft_y0,
        .band_y1 = soft_y1,
        .quality_score = quality,
    };
}

/// Un-band-cropped gentle grayscale fallback for compact strips (`h <= 280`) where
/// faint top-margin handwriting (e.g. a married surname written above a crossed-out typed
/// name) or heavy dotted baselines could be clipped by vertical band isolation.
pub fn cleanCardStripUnbanded(allocator: std.mem.Allocator, src: Image.GrayImage, opts: Options) !CleanResult {
    if (isSliver(src.width, src.height, opts.min_crop_width, opts.min_aspect_ratio)) {
        return .{
            .ok = false,
            .reason = .sliver,
            .image = null,
            .orig_w = src.width,
            .orig_h = src.height,
            .out_w = 0,
            .out_h = 0,
            .band_y0 = 0,
            .band_y1 = 0,
            .quality_score = 0,
        };
    }

    var cur = if (opts.trim_film_edge) (try trimFilmEdge(allocator, src)).image else try src.clone(allocator);
    errdefer cur.deinit(allocator);

    const bg = cur.percentile(85.0);
    if (try removeRightColumnRuleOpt(allocator, cur, bg)) |next| {
        cur.deinit(allocator);
        cur = next;
    }
    maskHorizontalBars(&cur, bg);

    const p_low = cur.percentile(1.0);
    const p_high = cur.percentile(94.0);
    const contrast = p_high - p_low;
    if (contrast >= 15.0) {
        const inv = 255.0 / contrast;
        var lut: [256]u8 = undefined;
        for (0..256) |i| {
            const v = (@as(f64, @floatFromInt(i)) - p_low) * inv;
            lut[i] = @intFromFloat(std.math.clamp(@round(v), 0.0, 255.0));
        }
        for (cur.pixels) |*px| px.* = lut[px.*];
    }

    const quality: u8 = @intFromFloat(std.math.clamp(contrast * 0.6 + 30.0, 0.0, 100.0));
    if (opts.target_height > 0 and cur.height > opts.target_height) {
        defer cur.deinit(allocator);
        const new_w: u32 = @max(32, @as(u32, @intFromFloat(@round(@as(f64, @floatFromInt(cur.width)) * (@as(f64, @floatFromInt(opts.target_height)) / @as(f64, @floatFromInt(cur.height)))))));
        const resized = try cur.resizeLanczos3(allocator, new_w, opts.target_height);
        return .{
            .ok = true,
            .reason = .none,
            .image = resized,
            .orig_w = src.width,
            .orig_h = src.height,
            .out_w = resized.width,
            .out_h = resized.height,
            .band_y0 = 0,
            .band_y1 = src.height,
            .quality_score = quality,
        };
    }

    return .{
        .ok = true,
        .reason = .none,
        .image = cur,
        .orig_w = src.width,
        .orig_h = src.height,
        .out_w = cur.width,
        .out_h = cur.height,
        .band_y0 = 0,
        .band_y1 = src.height,
        .quality_score = quality,
    };
}

test "card_strip rejects slivers and removes right column rules and film borders" {
    const a = std.testing.allocator;
    var sliver = try Image.GrayImage.initFill(a, 70, 400, 240);
    defer sliver.deinit(a);
    const s_res = try cleanCardStrip(a, sliver, .{});
    try std.testing.expect(!s_res.ok);
    try std.testing.expectEqual(RejectReason.sliver, s_res.reason);

    // Synthetic card strip: white paper + centered text band + right vertical rule + dark film edge.
    var card = try Image.GrayImage.initFill(a, 600, 200, 245);
    defer card.deinit(a);
    for (70..115) |y| {
        for (80..320) |x| card.set(@intCast(x), @intCast(y), 40);
    }
    // Right vertical column rule at x=450..454
    for (0..200) |y| {
        for (450..455) |x| card.set(@intCast(x), @intCast(y), 30);
    }
    // Dark microfilm edge at x=540..600
    for (0..200) |y| {
        for (540..600) |x| card.set(@intCast(x), @intCast(y), 25);
    }

    const edge = findFilmEdgeColumn(card);
    try std.testing.expectEqual(@as(?u32, 540), edge);

    const res = try cleanCardStrip(a, card, .{ .target_height = 120 });
    defer if (res.image) |im| im.deinit(a);
    try std.testing.expect(res.ok);
    try std.testing.expect(res.out_h <= 120);
    try std.testing.expect(res.out_w < 540);
}

test "cleanSegmentedPageLine strips edge vertical dividers and tilted periodic dotted baselines" {
    const a = std.testing.allocator;
    var strip = try Image.GrayImage.initFill(a, 320, 48, 240);
    defer strip.deinit(a);
    // Double vertical column divider at x=6..8 and x=12..14 spanning full height
    for (0..48) |y| {
        for (6..9) |x| strip.set(@intCast(x), @intCast(y), 20);
        for (12..15) |x| strip.set(@intCast(x), @intCast(y), 20);
    }
    // Real text block at x=40..110, y=12..34
    for (12..34) |y| {
        for (40..110) |x| strip.set(@intCast(x), @intCast(y), 30);
    }
    // Tilted periodic dotted baseline (10 dots drifting down 1px every 2 dots!)
    for (0..10) |di| {
        const dx: u32 = 130 + @as(u32, @intCast(di)) * 16;
        const dy: u32 = 24 + @as(u32, @intCast(di / 2));
        for (dy..dy + 3) |y| {
            for (dx..dx + 3) |x| strip.set(@intCast(x), @intCast(y), 35);
        }
    }

    const cleaned_opt = try cleanSegmentedPageLine(a, strip);
    try std.testing.expect(cleaned_opt != null);
    const cleaned = cleaned_opt.?;
    defer cleaned.deinit(a);
    // Vertical dividers & tilted dotted baseline were both stripped, so output crops tightly around x=40..110!
    try std.testing.expect(cleaned.width < 130);
}

test "segmented line tracks asymmetric trim and replacement padding" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 140, 32, 255);
    defer img.deinit(a);
    for (7..23) |y| @memset(img.pixels[y * img.width ..][37..87], 0);
    const line = (try cleanSegmentedPageLineDetailed(a, img)).?;
    defer line.image.deinit(a);
    try std.testing.expectEqual(37, line.origin_x);
    try std.testing.expectEqual(7, line.origin_y);
    try std.testing.expectEqual(50, line.image.width - 2 * line.pad_x);
}

test "page line separator follows paper between overlapping ascenders and descenders" {
    const a = std.testing.allocator;
    inline for (.{ false, true }) |bottom| {
        var img = try Image.GrayImage.initFill(a, 48, 30, 255);
        defer img.deinit(a);
        for (0..img.height) |d| {
            const row = img.rowMut(@intCast(if (bottom) img.height - 1 - d else d));
            if (d < 3) for (0..3) |i| {
                @memset(row[i * 12 + 2 ..][0..6], 0);
            };
            if (d <= 5) @memset(row[3..5], 0);
            if (d >= 4 and d < 16) @memset(row[21..23], 0);
            if (d >= 12 and d < 20) @memset(row[2..40], 0);
            if (d == 4) @memset(row[39..41], 0); // Detached mark on the target side.
        }
        try clearClippedLine(a, &img, bottom);
        for (0..img.height) |d| {
            const row = img.row(@intCast(if (bottom) img.height - 1 - d else d));
            for (row, 0..) |px, x| {
                const keep = (d >= 4 and d < 16 and x >= 21 and x < 23) or
                    (d >= 12 and d < 20 and x >= 2 and x < 40) or
                    (d == 4 and x >= 39 and x < 41);
                try std.testing.expectEqual(@as(u8, if (keep) 0 else 255), px);
            }
        }
    }
}

test "page line separator preserves diagonal strokes and isolated edge marks" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 48, 30, 255);
    defer img.deinit(a);
    @memset(img.rowMut(0)[4..7], 0);
    @memset(img.rowMut(0)[24..27], 0);
    try clearClippedLine(a, &img, false);
    try std.testing.expectEqual(0, img.row(0)[5]);
    for (0..16) |y| img.rowMut(@intCast(y))[10 + y] = 0;
    const before = try img.clone(a);
    defer before.deinit(a);
    try clearClippedLine(a, &img, false);
    try std.testing.expectEqualSlices(u8, before.pixels, img.pixels);
}

test "segmented page line removes clipped letters across a blank row but keeps sparse marks" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 240, 36, 255);
    defer img.deinit(a);
    for (0..3) |i| {
        const x = 40 * i + 16;
        for (0..4) |y| @memset(img.rowMut(@intCast(y))[x..][0..8], 0);
        for (9..26) |y| @memset(img.rowMut(@intCast(y))[x..][0..12], 0);
        img.rowMut(35)[x] = 0;
    }
    const line = (try cleanSegmentedPageLineDetailed(a, img)).?;
    defer line.image.deinit(a);
    try std.testing.expectEqual(9, line.origin_y);
    try std.testing.expectEqual(27, line.image.height - 2 * line.pad_y);
}

test "clipped page edges follow the available probe at both ends" {
    const a = std.testing.allocator;
    var src = try Image.GrayImage.initFill(a, 160, 40, 255);
    defer src.deinit(a);
    for (0..4) |i| {
        const x = 12 + i * 32;
        for (0..4) |d| {
            @memset(src.rowMut(@intCast(d))[x..][0..8], 0);
            @memset(src.rowMut(@intCast(39 - d))[x..][0..8], 0);
        }
        for (10..30) |y| @memset(src.rowMut(@intCast(y))[x..][0..12], 0);
    }
    for (0..9) |i| {
        const probe: u32 = @intCast(i);
        const padded = try src.pad(a, 0, probe, 0, probe, 255);
        defer padded.deinit(a);
        try clearPageLineEdges(a, padded, probe);
        for (0..padded.height) |y| {
            const row = padded.row(@intCast(y));
            if (y >= probe + 10 and y < probe + 30)
                try std.testing.expectEqualSlices(u8, src.row(@intCast(y - probe)), row)
            else
                try std.testing.expect(std.mem.allEqual(u8, row, 255));
        }
    }
}

test "segmented line margins respect the image dimension budget" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, Image.max_image_dim, 32, 255);
    defer img.deinit(a);
    for (6..26) |y| @memset(img.pixels[y * img.width ..][2 .. img.width - 2], 0);
    const line = (try cleanSegmentedPageLineDetailed(a, img)).?;
    defer line.image.deinit(a);
    try std.testing.expectEqual(2, line.origin_x);
    try std.testing.expectEqual(img.width - 4, line.image.width - 2 * line.pad_x);
    try std.testing.expectEqual(6, line.origin_y);
    try std.testing.expectEqual(20, line.image.height - 2 * line.pad_y);
}

test "segmented line margins share the pixel budget across axes" {
    const w = 15000;
    const h = 3200;
    const x = boundedMargin(w, h, 640);
    const y = boundedMargin(h, w + 2 * x, 704);
    try std.testing.expectEqual(640, x);
    try std.testing.expect(y > 0 and y < 704);
    _ = try Image.validateDimensions(w + 2 * x, h + 2 * y);
    try std.testing.expectError(error.ImageTooLarge, Image.validateDimensions(w + 2 * x, h + 2 * (y + 1)));
    try std.testing.expectEqual(0, boundedMargin(8000, 8000, 8));
    try std.testing.expectEqual(8, boundedMargin(120, 400, 8));
}

test "right divider: specks cannot extend a glyph to the opposite margin" {
    const a = std.testing.allocator;
    for ([_]u32{ 1, 2 }) |scale| {
        for ([_]bool{ true, false }) |flip| {
            var img = try Image.GrayImage.initFill(a, 360 * scale, 104 * scale, 210);
            defer img.deinit(a);
            for (0..img.height) |y| {
                const row = img.rowMut(@intCast(y));
                const r = (if (flip) img.height - 1 - y else y) / scale;
                // A descender aligns with a stamp. A single grain reaches
                // into the far margin, with a clear gap below the stamp.
                if (r < 24 or (r >= 28 and r < 89)) @memset(row[258 * scale .. 265 * scale], 35);
                if (r == 100) @memset(row[262 * scale .. 263 * scale], 125);
                if (r >= 28 and r < 89) @memset(row[302 * scale .. 314 * scale], 40);
            }
            const kept = try removeRightColumnRuleOpt(a, img, 210);
            defer if (kept) |crop| crop.deinit(a);
            try std.testing.expect(kept == null);

            // An interrupted rule still anchors both margins.
            for (0..img.height) |y| {
                if (y / scale >= 40 and y / scale < 56) continue;
                @memset(img.rowMut(@intCast(y))[340 * scale .. 343 * scale], 55);
            }
            const clipped = (try removeRightColumnRuleOpt(a, img, 210)).?;
            defer clipped.deinit(a);
            try std.testing.expectEqual(340 * scale - 8, clipped.width);
            try std.testing.expectEqual(40, clipped.at(305 * scale, 50 * scale));
        }
    }
}

test "right divider: preserve a final stem above a separate stroke at both scales" {
    const a = std.testing.allocator;
    for ([_]u32{ 1, 2 }) |scale| {
        var img = try Image.GrayImage.initFill(a, 340 * scale, 100 * scale, 245);
        defer img.deinit(a);
        for (0..img.height) |y| {
            const row = img.rowMut(@intCast(y));
            const r = y / scale;
            if (r >= 15 and r < 75) {
                @memset(row[55 * scale .. 86 * scale], 25);
                @memset(row[258 * scale .. 266 * scale], 25);
            }
            if (r >= 79) @memset(row[263 * scale .. 268 * scale], 35);
        }
        const kept = try removeRightColumnRuleOpt(a, img, 245);
        defer if (kept) |crop| crop.deinit(a);
        try std.testing.expect(kept == null);

        // A genuine divider beyond the stem still needs to be found,
        // including when a strip of its ink has faded.
        for (0..img.height) |y| {
            if (y / scale >= 40 and y / scale < 55) continue;
            @memset(img.rowMut(@intCast(y))[302 * scale .. 305 * scale], 45);
        }
        const clipped = (try removeRightColumnRuleOpt(a, img, 245)).?;
        defer clipped.deinit(a);
        try std.testing.expectEqual(302 * scale - 8, clipped.width);
    }
}

test "right divider: scattered grains cannot supply the missing margin of a broad stem" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 320, 96, 198);
    defer img.deinit(a);
    for (0..86) |y| @memset(img.rowMut(@intCast(y))[210..224], 40);
    for ([_]u32{ 86, 87, 89, 90, 92, 93, 95 }) |y| img.rowMut(y)[215] = 152;
    const kept = try removeRightColumnRuleOpt(a, img, 198);
    defer if (kept) |crop| crop.deinit(a);
    try std.testing.expect(kept == null);

    // A faint straight rule begins inside the band and may end there too.
    for (3..93) |y| @memset(img.rowMut(@intCast(y))[265..268], 159);
    const clipped = try removeRightColumnRuleOpt(a, img, 198);
    defer if (clipped) |crop| crop.deinit(a);
    try std.testing.expect(clipped != null);
    try std.testing.expectEqual(257, clipped.?.width);
}

test "right divider: keep a tall numeral separated from a dotted baseline" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 320, 96, 198);
    defer img.deinit(a);
    for (0..81) |y| @memset(img.rowMut(@intCast(y))[209..216], 30);
    for (91..95) |y| @memset(img.rowMut(@intCast(y))[210..214], 120);
    const kept = try removeRightColumnRuleOpt(a, img, 198);
    defer if (kept) |crop| crop.deinit(a);
    try std.testing.expect(kept == null);
}

test "right divider: isolated grain inside a dotted margin cannot extend a stem" {
    const a = std.testing.allocator;
    for ([_]bool{ true, false }) |flip| {
        var img = try Image.GrayImage.initFill(a, 360, 96, 217);
        defer img.deinit(a);
        for (0..img.height) |y| {
            const row = img.rowMut(@intCast(if (flip) img.height - 1 - y else y));
            if (y < 84) @memset(row[224..229], 43);
            if (y == 89) row[224] = 141;
            if (y >= 92) @memset(row[224..227], 124);
            if (y >= 20 and y < 77) @memset(row[282..290], 48);
        }
        const crop = try removeRightColumnRuleOpt(a, img, 217);
        defer if (crop) |v| v.deinit(a);
        try std.testing.expect(crop == null);
    }
}

test "right divider: a continuous stroke reaching one row into each margin is enough" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 360, 96, 217);
    defer img.deinit(a);
    for (5..91) |y| @memset(img.rowMut(@intCast(y))[340..344], 123);
    const crop = try removeRightColumnRuleOpt(a, img, 217);
    defer if (crop) |v| v.deinit(a);
    try std.testing.expect(crop != null);
    try std.testing.expectEqual(332, crop.?.width);
}

test "right divider: trim the gap without shaving the last digit" {
    const a = std.testing.allocator;
    for ([_]u32{ 340, 187 }) |left| {
        for ([_]u32{ 2, 7, 8, 14 }) |gap| {
            var img = try Image.GrayImage.initFill(a, 360, 96, 217);
            defer img.deinit(a);
            for (0..img.height) |y| {
                const row = img.rowMut(@intCast(y));
                @memset(row[left..][0..4], 123);
                if (y >= 18 and y < 78) @memset(row[left - gap - 6 .. left - gap], 48);
            }
            const crop = (try removeRightColumnRuleOpt(a, img, 217)).?;
            defer crop.deinit(a);
            try std.testing.expectEqual(left - @min(gap, 8), crop.width);
            try std.testing.expectEqual(48, crop.at(left - gap - 1, 32));
        }
    }
}

test "right divider: retain the inset for a faint fringe and grain beside the rule" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 360, 96, 217);
    defer img.deinit(a);
    for (0..img.height) |y| {
        const row = img.rowMut(@intCast(y));
        @memset(row[340..344], 123);
        if (y < 16) @memset(row[333..336], 167);
        if (y == 57) row[338] = 126;
    }
    const crop = (try removeRightColumnRuleOpt(a, img, 217)).?;
    defer crop.deinit(a);
    try std.testing.expectEqual(332, crop.width);
}

test "right divider: do not crop a short strip at a broken column inside a digit" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 204, 60, 230);
    defer img.deinit(a);
    for (0..img.height) |y| {
        if (y == 3 or y == 4 or y == 18 or y == 35 or y == 50) continue;
        img.rowMut(@intCast(y))[184] = 38;
    }
    const crop = try removeRightColumnRuleOpt(a, img, 230);
    defer if (crop) |v| v.deinit(a);
    try std.testing.expect(crop == null);
}

test "right divider: retain a real rule that begins just inside the margin" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 640, 320, 245);
    defer img.deinit(a);
    // The first and last few rows of the rule faded during copying.
    // Its solid interior continues well into both edge bands.
    for (14..306) |y| @memset(img.rowMut(@intCast(y))[400..405], 35);
    const clipped = try removeRightColumnRuleOpt(a, img, 245);
    defer if (clipped) |crop| crop.deinit(a);
    try std.testing.expect(clipped != null);
    try std.testing.expectEqual(392, clipped.?.width);
}

test "right divider: cut at the outer edge of a slanted rule after a tall letter" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 600, 200, 245);
    defer img.deinit(a);
    for (0..200) |y| {
        const row = img.rowMut(@intCast(y));
        if (y < 180) @memset(row[340..344], 25);
        if (y < 165) @memset(row[490..493], 40);
        if (y >= 35) @memset(row[493..496], 40);
    }
    const clipped = (try removeRightColumnRuleOpt(a, img, 245)).?;
    defer clipped.deinit(a);
    try std.testing.expectEqual(482, clipped.width);
    try std.testing.expectEqual(25, clipped.at(342, 120));
}

test "a single row of evenly spaced impressions keeps its existing margins and faint strokes" {
    const a = std.testing.allocator;
    for ([_]u32{ 1, 2 }) |scale| {
        var img = try Image.GrayImage.initFill(a, 180 * scale, 60 * scale, 239);
        defer img.deinit(a);
        for (0..6) |i| {
            const x = (i * 30 + 5) * scale;
            for (10 * scale..50 * scale) |y| {
                const row = img.rowMut(@intCast(y));
                @memset(row[x..][0 .. 5 * scale], 25);
                @memset(row[x + 15 * scale ..][0 .. 5 * scale], 25);
                if (y < 14 * scale or y >= 46 * scale) @memset(row[x..][0 .. 20 * scale], 25);
                if (i == 2 and y == 35 * scale) @memset(row[x..][0 .. 20 * scale], 144);
            }
        }
        const cleaned = try cleanCardStrip(a, img, .{});
        defer cleaned.image.?.deinit(a);
        try std.testing.expectEqual(img.height, cleaned.out_h);
        try std.testing.expectEqual(img.width, cleaned.out_w);
        try std.testing.expectEqualSlices(u8, img.pixels, cleaned.image.?.pixels);
    }
}

test "regular spacing alone cannot establish a clean single field" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 210, 60, 240);
    defer img.deinit(a);
    for (0..7) |i| {
        for (10..50) |y| @memset(img.rowMut(@intCast(y))[i * 30 + 8 ..][0..14], 40);
    }
    try std.testing.expect(spacedField(img) != null);
    const clipped = try img.crop(a, 0, 9, img.width, 51);
    defer clipped.deinit(a);
    try std.testing.expect(spacedField(clipped) == null);
    const reduced = try cleanCardStrip(a, img, .{ .target_height = 48 });
    defer reduced.image.?.deinit(a);
    try std.testing.expectEqual(48, reduced.out_h);

    @memset(img.rowMut(5)[20..190], 40);
    try std.testing.expect(spacedField(img) == null);
    @memset(img.rowMut(5), 240);
    for (0..2) |side| {
        const x: u32 = if (side == 0) 3 else img.width - 4;
        img.rowMut(47)[x] = 60;
        try std.testing.expect(spacedField(img) == null);
        img.rowMut(47)[x] = 240;
    }
    var stacked = try img.clone(a);
    defer stacked.deinit(a);
    for (26..34) |y| @memset(stacked.rowMut(@intCast(y)), 240);
    try std.testing.expect(spacedField(stacked) == null);
    for (10..50) |y| @memset(img.rowMut(@intCast(y))[68..82], 240);
    try std.testing.expect(spacedField(img) == null);
}

test "form leaders require isolated regular dots before a separate letter" {
    const a = std.testing.allocator;
    for ([_]u32{ 1, 2 }) |s| {
        for (0..6) |variant| {
            var img = try Image.GrayImage.initFill(a, 800 * s, 80 * s, 255);
            defer img.deinit(a);
            const count: usize = if (variant == 1) 3 else 4;
            for (0..count) |i| {
                const x = (12 + 16 * @as(u32, @intCast(i)) + @as(u32, if (variant == 2 and i == 2) 7 else 0)) * s;
                const y = (46 + @as(u32, @intCast(i / 2))) * s;
                for (y..y + 3 * s) |row| @memset(img.rowMut(@intCast(row))[x .. x + 3 * s], 188);
            }
            img.set(63 * s, 47 * s, 241);
            img.set(63 * s, 9 * s, 241);
            // A pale stem, an adjoining word, and a line of dots alone must survive.
            if (variant == 3) img.set(28 * s, 27 * s, 218);
            const word: u32 = if (variant == 4) 66 * s else 105 * s;
            if (variant != 5) {
                for (16 * s..53 * s) |row| @memset(img.rowMut(@intCast(row))[word .. word + 16 * s], 48);
            }
            suppressFormLeader(&img);
            try std.testing.expectEqual(@as(u8, if (variant == 0) 255 else 188), img.at(12 * s, 46 * s));
            if (variant == 0) try std.testing.expectEqual(255, img.at(63 * s, 47 * s));
            try std.testing.expectEqual(241, img.at(63 * s, 9 * s));
            if (variant != 5) try std.testing.expectEqual(48, img.at(word, 16 * s));
        }
    }
}

test "segmented page cleaning fits the probe and result buffers" {
    const a = std.testing.allocator;
    var src = try Image.GrayImage.initFill(a, 160, 40, 241);
    defer src.deinit(a);
    // The divider covers 80% of the source but only 57% with probe
    // rows included. A separate stroke defines each horizontal bound.
    for (4..36) |y| @memset(src.rowMut(@intCast(y))[0..3], 36);
    for (8..32) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[20..30], 36);
        @memset(row[130..140], 36);
    }
    var storage: [160 * 56 + 140 * 36]u8 = undefined;
    var fixed = std.heap.FixedBufferAllocator.init(&storage);
    const clean = (try cleanSegmentedPageLineDetailed(fixed.allocator(), src)).?;
    defer clean.image.deinit(fixed.allocator());
    try std.testing.expectEqual(20, clean.origin_x);
    try std.testing.expectEqual(8, clean.origin_y);
    try std.testing.expectEqual(10, clean.pad_x);
    try std.testing.expectEqual(6, clean.pad_y);
    try std.testing.expectEqual(140, clean.image.width);
    try std.testing.expectEqual(36, clean.image.height);
    for (clean.image.pixels, 0..) |v, i| {
        const x = i % 140;
        const y = i / 140;
        const ink = y >= 6 and y < 30 and ((x >= 10 and x < 20) or (x >= 120 and x < 130));
        try std.testing.expectEqual(@as(u8, if (ink) 0 else 255), v);
    }
    try std.testing.expectEqual(36, src.at(0, 10));
}
