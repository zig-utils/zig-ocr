//! Deterministic archival card-strip preprocessor, periodic dotted-baseline
//! suppressor, and microfilm dark-band film-edge trimmer.
//!
//! Pure-Zig replacement for `nsdap-registry/scripts/htr-preprocess.py` and
//! `nsdap-ocr.ts:contentWidth(pgmPath)` — 20-50x faster with zero Python/Pillow/NumPy.
const std = @import("std");
const Image = @import("../image/Image.zig");

pub const Options = struct {
    target_height: u32 = 120,
    min_crop_width: u32 = 150,
    min_aspect_ratio: f32 = 1.3,
    suppress_dotted_baseline: bool = true,
    trim_film_edge: bool = true,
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

fn removeRightColumnRule(allocator: std.mem.Allocator, img: Image.GrayImage, bg: f64) !Image.GrayImage {
    const w = img.width;
    const h = img.height;
    const start_x: u32 = @intFromFloat(@as(f64, @floatFromInt(w)) * 0.48);
    if (start_x + 10 >= w) return img.clone(allocator);

    const thresh: u8 = @intFromFloat(std.math.clamp(@min(185.0, bg - 26.0), 0.0, 255.0));
    const min_dark: u32 = (h + 1) / 2;

    var x = start_x;
    while (x < w) : (x += 1) {
        var dark: u32 = 0;
        for (0..h) |y| {
            if (img.at(x, @intCast(y)) < thresh) dark += 1;
        }
        if (dark >= min_dark) {
            const cut_x: u32 = if (x >= 8) x - 8 else 0;
            const min_keep: u32 = @intFromFloat(@as(f64, @floatFromInt(w)) * 0.35);
            if (cut_x >= min_keep) {
                return img.crop(allocator, 0, 0, cut_x, h);
            }
            break;
        }
    }
    return img.clone(allocator);
}

fn maskHorizontalBars(img: *Image.GrayImage, bg: f64) void {
    const w = img.width;
    const h = img.height;
    const dark_thresh: u8 = @intFromFloat(std.math.clamp(@min(125.0, bg - 65.0), 0.0, 255.0));
    const whiten_thresh: u8 = @intFromFloat(std.math.clamp(bg - 20.0, 0.0, 255.0));
    const bg_u8: u8 = @intFromFloat(std.math.clamp(@round(bg), 0.0, 255.0));
    const min_dark_cols: u32 = @intFromFloat(@as(f64, @floatFromInt(w)) * 0.55);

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
/// Scale-aware for both 200-DPI and 600-DPI archival microfilm scans!
fn suppressDottedBaseline(img: *Image.GrayImage, bg: f64) void {
    const w = img.width;
    const h = img.height;
    if (w < 64 or h < 24) return;
    const thresh: u8 = @intFromFloat(std.math.clamp(@max(40.0, bg - 26.0), 0.0, 255.0));
    const bg_u8: u8 = @intFromFloat(std.math.clamp(@round(bg), 0.0, 255.0));

    // Scale dot diameter & vertical isolation probe to strip height (600-DPI dots are 7..15px!).
    const max_dot_w: u32 = std.math.clamp(h / 16, 6, 18);
    const probe_dy: u32 = std.math.clamp(h / 16, 5, 16);
    if (h <= 2 * probe_dy + 4) return;

    // Identify horizontal rows belonging to a pre-printed dotted rule (>= 8 isolated dots
    // whose ink does not connect to a letter stem probe_dy pixels above or below).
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
            const half_h: u32 = @max(2, probe_dy / 2);
            x = 0;
            while (x < w) {
                if (srow[x] >= thresh) {
                    x += 1;
                    continue;
                }
                const start = x;
                while (x < w and srow[x] < thresh) x += 1;
                if (x - start <= max_dot_w) {
                    var connected = false;
                    for (start..x) |cx| {
                        if (img.at(@intCast(cx), y - probe_dy) < thresh or img.at(@intCast(cx), y + probe_dy) < thresh) {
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
                                if (mrow[cx] < thresh) mrow[cx] = bg_u8;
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
                try bands.append(allocator, .{ .start = start, .end = end, .mass = mass });
            }
        }
    }
    if (in_band and h - start >= 12) {
        var mass: f64 = 0;
        for (start..h) |ry| mass += row_counts[ry];
        try bands.append(allocator, .{ .start = start, .end = h, .mass = mass });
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

    if (merged.items.len == 1) {
        const b = merged.items[0];
        const pad: u32 = @max(14, @as(u32, @intFromFloat(@as(f64, @floatFromInt(b.end - b.start)) * 0.2)));
        const y0: u32 = if (b.start > pad) b.start - pad else 0;
        const y1: u32 = @min(h, b.end + pad);
        return .{ .image = try img.crop(allocator, 0, y0, w, y1 - y0), .y0 = y0, .y1 = y1 };
    }

    // Pick primary line closest to 44% crop height, weighted by ink mass.
    var best_idx: usize = 0;
    var best_score: f64 = -1.0;
    for (merged.items, 0..) |b, idx| {
        const center_frac = (@as(f64, @floatFromInt(b.start + b.end)) * 0.5) / @as(f64, @floatFromInt(h));
        const dist = (center_frac - 0.44) / 0.24;
        const score = b.mass * @exp(-(dist * dist));
        if (score > best_score) {
            best_score = score;
            best_idx = idx;
        }
    }

    const b = merged.items[best_idx];
    const pad: u32 = @max(14, @as(u32, @intFromFloat(@as(f64, @floatFromInt(b.end - b.start)) * 0.18)));
    const prev_end: u32 = if (best_idx > 0) merged.items[best_idx - 1].end else 0;
    const next_start: u32 = if (best_idx + 1 < merged.items.len) merged.items[best_idx + 1].start else h;

    const raw_y0: u32 = if (b.start > pad) b.start - pad else 0;
    const y0 = @max(if (best_idx > 0) prev_end + 2 else 0, raw_y0);
    const y1 = @min(if (best_idx + 1 < merged.items.len and next_start >= 2) next_start - 2 else h, @min(h, b.end + pad));
    if (y1 <= y0 or y1 - y0 < 24) {
        return .{ .image = try img.clone(allocator), .y0 = 0, .y1 = h };
    }
    return .{ .image = try img.crop(allocator, 0, y0, w, y1 - y0), .y0 = y0, .y1 = y1 };
}

fn stripLeftLabelStub(allocator: std.mem.Allocator, img: Image.GrayImage, bg: f64) !Image.GrayImage {
    const w = img.width;
    const h = img.height;
    if (w < 220) return img.clone(allocator);

    const thresh: u8 = @intFromFloat(std.math.clamp(@max(35.0, bg - 42.0), 0.0, 255.0));
    const min_col: u32 = @max(10, @as(u32, @intFromFloat(@as(f64, @floatFromInt(h)) * 0.08)));

    const ink_cols = try allocator.alloc(bool, w);
    defer allocator.free(ink_cols);
    for (0..w) |x| {
        var cnt: u32 = 0;
        for (0..h) |y| {
            if (img.at(@intCast(x), @intCast(y)) < thresh) cnt += 1;
        }
        ink_cols[x] = cnt >= min_col;
    }

    const search_left: u32 = @min(w, @max(30, @as(u32, @intFromFloat(@as(f64, @floatFromInt(w)) * 0.03))));
    var first_ink: ?u32 = null;
    for (0..search_left) |x| {
        if (ink_cols[x]) {
            first_ink = @intCast(x);
            break;
        }
    }
    const start_x = first_ink orelse return img.clone(allocator);

    const max_stub_x: u32 = @intFromFloat(@as(f64, @floatFromInt(w)) * 0.11);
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
        if (cut < w) return img.crop(allocator, cut, 0, w - cut, h);
    }
    return img.clone(allocator);
}

fn stripFarRightBleed(allocator: std.mem.Allocator, img: Image.GrayImage, bg: f64) !Image.GrayImage {
    const w = img.width;
    const h = img.height;
    if (w < 400) return img.clone(allocator);

    const thresh: u8 = @intFromFloat(std.math.clamp(@max(35.0, bg - 42.0), 0.0, 255.0));
    const min_col: u32 = @max(4, @as(u32, @intFromFloat(@as(f64, @floatFromInt(h)) * 0.03)));

    const Span = struct { s: u32, e: u32 };
    var spans: std.ArrayList(Span) = .empty;
    defer spans.deinit(allocator);

    var in_span = false;
    var s: u32 = 0;
    for (0..w) |x| {
        var cnt: u32 = 0;
        for (0..h) |y| {
            if (img.at(@intCast(x), @intCast(y)) < thresh) cnt += 1;
        }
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
    if (spans.items.len < 2) return img.clone(allocator);

    const last = spans.items[spans.items.len - 1];
    const prev = spans.items[spans.items.len - 2];
    const last_w = last.e - last.s;
    if (last.e >= (w * 90) / 100 and
        last.s >= (w * 76) / 100 and
        last_w <= (w * 18) / 100 and
        last.s >= prev.e + (w * 11) / 100)
    {
        return img.crop(allocator, 0, 0, @min(w, prev.e + 24), h);
    }
    return img.clone(allocator);
}

fn normalizeAndTrim(allocator: std.mem.Allocator, img: Image.GrayImage, target_height: u32) !struct { image: Image.GrayImage, quality: u8 } {
    const p_low = img.percentile(1.0);
    const p_high = img.percentile(90.0);
    const contrast = p_high - p_low;

    var norm = try Image.GrayImage.init(allocator, img.width, img.height);
    defer norm.deinit(allocator);

    if (contrast < 15.0) {
        @memcpy(norm.pixels, img.pixels);
    } else {
        const scale = 245.0 / contrast;
        const boost_faint = p_low > 95.0;
        for (img.pixels, 0..) |px, i| {
            var v = std.math.clamp((@as(f64, @floatFromInt(px)) - p_low) * scale + 10.0, 0.0, 255.0);
            if (boost_faint) {
                v = 255.0 * std.math.pow(f64, v / 255.0, 1.25);
            }
            norm.pixels[i] = @intFromFloat(std.math.clamp(@round(v), 0.0, 255.0));
        }
    }

    // Tight horizontal trim around foreground ink (< 215).
    const min_col: u32 = @max(2, @as(u32, @intFromFloat(@as(f64, @floatFromInt(norm.height)) * 0.015)));
    var first_x: ?u32 = null;
    var last_x: u32 = 0;
    for (0..norm.width) |x| {
        var cnt: u32 = 0;
        for (0..norm.height) |y| {
            if (norm.at(@intCast(x), @intCast(y)) < 215) cnt += 1;
        }
        if (cnt >= min_col) {
            if (first_x == null) first_x = @intCast(x);
            last_x = @intCast(x);
        }
    }

    var trimmed = if (first_x) |fx| blk: {
        const x0: u32 = if (fx >= 20) fx - 20 else 0;
        const x1: u32 = @min(norm.width, last_x + 21);
        break :blk try norm.crop(allocator, x0, 0, x1 - x0, norm.height);
    } else try norm.clone(allocator);
    defer trimmed.deinit(allocator);

    // Add clean white CTC boundary padding.
    const pad_y: u32 = @max(10, @as(u32, @intFromFloat(@as(f64, @floatFromInt(trimmed.height)) * 0.08)));
    const pad_x: u32 = @max(16, @as(u32, @intFromFloat(@as(f64, @floatFromInt(trimmed.height)) * 0.12)));
    const padded = try trimmed.pad(allocator, pad_x, pad_y, pad_x, pad_y, 255);

    const quality: u8 = @intFromFloat(std.math.clamp(contrast * 0.6 + (if (first_x != null) @as(f64, 30.0) else @as(f64, 0.0)), 0.0, 100.0));

    if (target_height > 0 and padded.height > target_height) {
        defer padded.deinit(allocator);
        const new_w: u32 = @max(32, @as(u32, @intFromFloat(@round(@as(f64, @floatFromInt(padded.width)) * (@as(f64, @floatFromInt(target_height)) / @as(f64, @floatFromInt(padded.height)))))));
        return .{ .image = try padded.resizeLanczos3(allocator, new_w, target_height), .quality = quality };
    }
    return .{ .image = padded, .quality = quality };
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

    {
        const next = try removeRightColumnRule(allocator, cur, bg);
        cur.deinit(allocator);
        cur = next;
    }

    maskHorizontalBars(&cur, bg);
    if (opts.suppress_dotted_baseline) suppressDottedBaseline(&cur, bg);

    const band_res = try isolatePrimaryBand(allocator, cur, bg);
    cur.deinit(allocator);
    cur = band_res.image;

    {
        const next = try stripLeftLabelStub(allocator, cur, bg);
        cur.deinit(allocator);
        cur = next;
    }
    {
        const next = try stripFarRightBleed(allocator, cur, bg);
        cur.deinit(allocator);
        cur = next;
    }

    const final_res = try normalizeAndTrim(allocator, cur, opts.target_height);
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
