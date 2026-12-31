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
const Point = @import("../preprocess/dewarp.zig").Point;
const sloping = @import("sloping.zig");
const film_frame = @import("../preprocess/film_frame.zig");

pub const SegmentOptions = struct {
    mode: types.PageSegMode = .auto,
    direction: types.TextDirection = .horizontal_lr,
    min_line_height: u32 = 6,
    min_line_width: u32 = 8,
    pad_px: u32 = 4,
    suppress_rules: bool = true,
    auto_deskew: bool = false,
};

pub const AlignedPage = struct {
    image: Image.GrayImage,
    degrees: f32 = 0,

    pub fn deinit(self: AlignedPage, a: std.mem.Allocator) void {
        if (self.degrees != 0) self.image.deinit(a);
    }

    fn sourcePoint(self: AlignedPage, point: Point) Point {
        if (self.degrees == 0) return point;
        const r = self.degrees * (std.math.pi / 180.0);
        const w: f32 = @floatFromInt(self.image.width);
        const h: f32 = @floatFromInt(self.image.height);
        const dx = point.x - w / 2;
        const dy = point.y - h / 2;
        return .{ .x = std.math.clamp(@cos(r) * dx - @sin(r) * dy + w / 2, 0, w), .y = std.math.clamp(@sin(r) * dx + @cos(r) * dy + h / 2, 0, h) };
    }

    fn restore(self: AlignedPage, line: *types.TextLine, x: u32, y: u32) void {
        line.bbox.x += x;
        line.bbox.y += y;
        line.bbox = self.sourceBox(line.bbox);
        if (line.boundary) |points| for (points) |*pt| {
            pt.* = self.sourcePoint(.{ .x = pt.x + @as(f32, @floatFromInt(x)), .y = pt.y + @as(f32, @floatFromInt(y)) });
        };
    }

    /// Inverse of the center rotation. Enclose all four corners, rounding outward.
    pub fn sourceBox(self: AlignedPage, box: types.BBox) types.BBox {
        if (self.degrees == 0) return box;
        const w: f32 = @floatFromInt(self.image.width);
        const h: f32 = @floatFromInt(self.image.height);
        var x0 = w;
        var x1: f32 = 0;
        var y0 = h;
        var y1: f32 = 0;
        for ([_]u32{ box.x, box.x + box.w }) |x| {
            for ([_]u32{ box.y, box.y + box.h }) |y| {
                const point = self.sourcePoint(.{ .x = @floatFromInt(x), .y = @floatFromInt(y) });
                const px = point.x;
                const py = point.y;
                x0 = @min(x0, px);
                x1 = @max(x1, px);
                y0 = @min(y0, py);
                y1 = @max(y1, py);
            }
        }
        const left: u32 = @intFromFloat(@floor(std.math.clamp(x0, 0, w - 1)));
        const top: u32 = @intFromFloat(@floor(std.math.clamp(y0, 0, h - 1)));
        return .{ .x = left, .y = top, .w = @max(1, @as(u32, @intFromFloat(@ceil(@min(x1, w)))) -| left), .h = @max(1, @as(u32, @intFromFloat(@ceil(@min(y1, h)))) -| top) };
    }
};

pub fn prepareDeskew(a: std.mem.Allocator, img: Image.GrayImage, enabled: bool) !AlignedPage {
    if (enabled and img.width >= 120 and img.height >= 120) {
        const angle = try deskew.estimateSkewDegrees(a, img, 5);
        if (@abs(angle) > 0.35) return .{ .image = try deskew.rotatePage(a, img, -angle), .degrees = angle };
    }
    return .{ .image = img };
}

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

    const aligned = try prepareDeskew(allocator, img, opts.auto_deskew);
    defer aligned.deinit(allocator);
    if (film_frame.detect(aligned.image)) |film| {
        const frame = film.box;
        const exposure = try aligned.image.crop(allocator, frame.x, frame.y, frame.w, frame.h);
        defer exposure.deinit(allocator);
        return segmentAligned(allocator, exposure, opts, .{ .page = aligned, .x = frame.x, .y = frame.y }, if (film.tilted) .tilted else .straight);
    }
    return segmentAligned(allocator, aligned.image, opts, .{ .page = aligned }, .none);
}

const PageRegion = struct {
    page: AlignedPage,
    x: u32 = 0,
    y: u32 = 0,

    fn restoreLine(self: PageRegion, line: *types.TextLine, bin: Image.GrayImage, opts: SegmentOptions) void {
        const crop = line.bbox;
        self.page.restore(line, self.x, self.y);
        if (self.page.degrees == 0 or line.boundary != null or opts.mode == .sparse) return;

        // A long rotated crop can pick up adjacent lines at both ends.
        // Project only the ink rows assigned to this line, then restore
        // the requested margin in source pixels. Keep the horizontal
        // allowance for detached marks. At clipped edges the original
        // padding is ambiguous, so include every surviving row.
        const margin = if (crop.y == 0 or crop.y + crop.h == bin.height) 0 else paddedMarginY(crop.h, opts.pad_px);
        var ink: InkSpan = .{};
        for (crop.y + margin..crop.y + crop.h - margin) |y| {
            const row = bin.row(@intCast(y))[crop.x .. crop.x + crop.w];
            const left = std.mem.indexOfScalar(u8, row, 0) orelse continue;
            const right = std.mem.lastIndexOfScalar(u8, row, 0).?;
            // Affine extrema over a row occur at its two outer ink edges.
            const band = self.page.sourceBox(.{
                .x = self.x + crop.x + @as(u32, @intCast(left)),
                .y = self.y + @as(u32, @intCast(y)),
                .w = @intCast(right - left + 1),
                .h = 1,
            });
            ink.include(.{ .top = band.y, .bottom = band.y + band.h });
        }
        if (ink.bottom == 0) return;
        const box = &line.bbox;
        const start = @max(box.y, ink.top -| opts.pad_px);
        box.h = @min(box.y + box.h, ink.bottom +| opts.pad_px) - start;
        box.y = start;
    }
};

fn shearOffset(x: u32, center: f32, slope: f32) i32 {
    return @intFromFloat(@round(slope * (@as(f32, @floatFromInt(x)) + 0.5 - center)));
}

// Move strips of equal displacement in place, copying toward the
// vacated rows. No scratch raster and no interpolation of binary ink.
fn shearMask(bin: *Image.GrayImage, slope: f32) void {
    const center = @as(f32, @floatFromInt(bin.width)) * 0.5;
    var x: u32 = 0;
    while (x < bin.width) {
        const start = x;
        const d = shearOffset(x, center, slope);
        x += 1;
        while (x < bin.width and shearOffset(x, center, slope) == d) x += 1;
        if (d == 0) continue;
        const offset = @min(bin.height, @abs(d));
        for (0..bin.height) |j| {
            const i: u32 = @intCast(j);
            const y = if (d > 0) i else bin.height - 1 - i;
            const row = bin.rowMut(y)[start..x];
            if (i < bin.height - offset) {
                @memcpy(row, bin.row(if (d > 0) y + offset else y - offset)[start..x]);
            } else @memset(row, 255);
        }
    }
}

fn segmentAligned(allocator: std.mem.Allocator, img: Image.GrayImage, opts: SegmentOptions, region: PageRegion, film: enum { none, straight, tilted }) !types.Segmentation {
    const seg_src = img;
    // Fast O(1) integral-image Sauvola binarization (scale window to page resolution
    // so thick 300-DPI stamped digits like `6703343` never hollow out).
    const sauvola_rad = layoutRadius(seg_src.width);
    var bin = try binarize.sauvola(allocator, seg_src, .{ .window_radius = sauvola_rad, .k = 0.25 });
    defer bin.deinit(allocator);

    // Remove solid dark microfilm/scanner borders and border-connected black frames
    // (including embedded frame-counter margins like `0500`/`0900`) before layout analysis!
    const paper = if (bin.width >= 160 and bin.height >= 160)
        try maskDarkPageBorders(allocator, seg_src, &bin, film != .none)
    else
        PaperBounds{ .end = bin.height };

    var erased: std.ArrayList(RuleRun) = .empty;
    defer {
        for (erased.items) |*run| run.ink.deinit(allocator);
        erased.deinit(allocator);
    }

    // Erase solid horizontal & vertical form rules on the segmentation mask so table
    // dividers and card borders never glue columns or lines together!
    if (opts.suppress_rules and bin.width >= 120 and bin.height >= 80) {
        try suppressFormRules(allocator, &bin, 2 * sauvola_rad + 1, paper, if (film == .tilted) seg_src else null, if (opts.mode == .sparse) null else &erased);
    }

    // A rotated frame need not share the angle of the printed text.
    // Measure the surviving ink, then shift only the binary layout mask.
    var slope: f32 = 0;
    if (film == .tilted and opts.mode != .sparse) {
        const angle = try deskew.estimateSkewDegrees(allocator, bin, 5);
        if (@abs(angle) > 0.35) {
            slope = @tan(angle * (std.math.pi / 180.0));
            shearMask(&bin, slope);
        }
    }

    var lines: std.ArrayList(types.TextLine) = .empty;
    errdefer {
        for (lines.items) |l| l.deinit(allocator);
        lines.deinit(allocator);
    }

    var drawings: std.ArrayList(types.BBox) = .empty;
    defer drawings.deinit(allocator);
    var card_gap: ?u32 = null;
    switch (opts.mode) {
        .block, .column => {
            try extractHorizontalProjectionLines(allocator, bin, 0, bin.width, 0, bin.height, opts, .{ .lines = &lines });
        },
        .sparse => {
            try extractSparseComponentLines(allocator, bin, opts, &lines);
        },
        .auto, .multi => {
            card_gap = film_frame.compactCardGap(seg_src, bin);
            try xyCutRecursive(allocator, &bin, 0, bin.width, 0, bin.height, 0, opts, .{ .lines = &lines, .drawings = if (opts.mode == .auto) &drawings else null });
            if (opts.mode == .multi) {
                try extractSparseComponentLines(allocator, bin, opts, &lines);
            }
        },
        .line => unreachable,
    }

    if (opts.suppress_rules and opts.mode != .sparse) clearVerticalRules(&bin);

    // Split any abnormally tall merged double-lines at their horizontal projection valley
    // BEFORE padding so `med_h` reflects true unpadded character height!
    if (lines.items.len >= 3) {
        try splitMergedDoubleLines(allocator, bin, opts, &lines);
    }

    // Tighten each final line box to its ink bounds and apply proportional white padding
    // so split halves never clip tall stamped digits (`6703343`) or German umlauts.
    if (opts.mode != .sparse) {
        try separateSlopingLines(allocator, bin, opts, &lines);
        if (slope == 0 and opts.mode != .multi) try suppressInterlineNoise(allocator, seg_src, bin, &lines);
        // Keep the original projection, pitch and neighboring ink samples
        // until splitting and noise detection finish. Discard only lines
        // contained in a drawing, before padding enters adjacent rows.
        if (drawings.items.len != 0) {
            var count: usize = 0;
            for (lines.items) |line| {
                for (drawings.items) |box| {
                    if (containsBox(box, line.bbox)) {
                        line.deinit(allocator);
                        break;
                    }
                } else {
                    lines.items[count] = line;
                    count += 1;
                }
            }
            lines.shrinkRetainingCapacity(count);
        }
        // Recorded runs are in the original, unsheared coordinate system.
        var evidence: PaddingEvidence = if (slope == 0) .{ .gray = seg_src, .erased = erased.items } else .{};
        var gutters: std.ArrayList(InitialGutter) = .empty;
        defer gutters.deinit(allocator);
        if (opts.mode == .auto) try separateInitials(allocator, bin, opts, &lines, &gutters);
        evidence.gutters = gutters.items;
        const kept = try padDetectedLines(allocator, bin, opts, lines.items, evidence);
        lines.shrinkRetainingCapacity(kept);
    }

    if (card_gap == null and (opts.mode == .auto or opts.mode == .multi)) try separateMarginalia(allocator, bin, opts, &lines);

    // Preserve column order within each card, including right-to-left
    // layouts, even if a single vertical cut spanned both cards.
    if (card_gap) |cut| {
        std.mem.sort(types.TextLine, lines.items, cut, struct {
            fn before(y: u32, lhs: types.TextLine, rhs: types.TextLine) bool {
                return lhs.bbox.y < y and rhs.bbox.y >= y;
            }
        }.before);
    }
    for (lines.items, 0..) |*l, i| {
        l.id = @intCast(i);
        if (slope != 0) {
            const b = l.bbox;
            const x: f32 = @floatFromInt(b.x);
            const y: f32 = @floatFromInt(b.y);
            const r: f32 = @floatFromInt(b.x + b.w);
            const end: f32 = @floatFromInt(b.y + b.h);
            if (l.boundary == null) l.boundary = try allocator.dupe(Point, &.{ .{ .x = x, .y = y }, .{ .x = r, .y = y }, .{ .x = r, .y = end }, .{ .x = x, .y = end } });
            for (l.boundary.?) |*p| p.y += slope * (p.x - @as(f32, @floatFromInt(bin.width)) * 0.5);
        }
        if (l.boundary) |points| sloping.fit(points, &l.bbox, bin.height);
        region.restoreLine(l, bin, opts);
    }

    return .{
        .width = region.page.image.width,
        .height = region.page.image.height,
        .direction = opts.direction,
        .lines = try lines.toOwnedSlice(allocator),
    };
}

fn verticalRuleLength(height: u32) u32 {
    return @max(80, height / 3);
}

const EdgeInk = union(enum) {
    blank,
    crowded,
    broad,
    thin: usize,

    fn measure(pixels: []const u8, gap: []const u8) EdgeInk {
        if (std.mem.indexOfScalar(u8, gap, 0) != null) return .crowded;
        const first = std.mem.indexOfScalar(u8, pixels, 0) orelse return .blank;
        if (std.mem.lastIndexOfScalar(u8, pixels, 0).? - first >= max_h_thickness) return .broad;
        return .{ .thin = first };
    }
};

fn bindingInset(bin: Image.GrayImage, width: u32, left: bool, counts: []u32, gray: ?Image.GrayImage) u32 {
    // Scanner padding can place the binding well inside the bitmap.
    // Measure the clear margin from row endpoints, ignoring isolated
    // specks at the same support used by the column projection.
    const limit = bin.width / 4 - width;
    if (limit < width) return 0;
    @memset(counts[0..limit], 0);
    var near: u32 = 0;
    const support = @max(2, bin.height / 220);
    for (0..bin.height) |y| {
        const row = bin.row(@intCast(y));
        const distance = if (left)
            std.mem.indexOfScalar(u8, row[0..limit], 0) orelse continue
        else
            limit - 1 - (std.mem.lastIndexOfScalar(u8, row[bin.width - limit ..], 0) orelse continue);
        const local = distance -| canvasInset(gray, @intCast(y), left, limit);
        if (local < width) {
            near += 1;
            // An occupied edge already has a candidate. Moving its
            // gutter inward could mistake nearby text for shadow.
            if (near >= support) return 0;
        }
        counts[local] += 1;
    }
    var inset: u32 = 0;
    var rows: u32 = 0;
    while (inset < limit) : (inset += 1) {
        rows += counts[inset];
        if (rows >= support) break;
    }
    return inset;
}

// Measure from the outer edge. Leave the stroke intact whenever ink in
// its inward gutter could be part of the same glyph.
fn isolatedEndpoint(row: []const u8, window: u32, left: bool) ?usize {
    const limit = row.len / 4;
    const x = if (left)
        std.mem.indexOfScalar(u8, row[0..limit], 0) orelse return null
    else
        limit - 1 - (std.mem.lastIndexOfScalar(u8, row[row.len - limit ..], 0) orelse return null);
    const gap = if (left) x + max_h_thickness else row.len - x - max_h_thickness - window;
    if (std.mem.indexOfScalar(u8, row[gap..][0..window], 0) != null) return null;
    return x;
}

// A curved rule may move outside the edge band or have text inside
// its fixed gutter. Locate the most strongly supported corridor using
// one vote per row. Measure the span between votes, bridging at most
// one thresholding window per gap.
fn maskCurvedRule(bin: *Image.GrayImage, window: u32, left: bool, counts: []u32, cleared: u32, trim: u32) void {
    const limit = bin.width / 4;
    @memset(counts[0..limit], 0);
    for (0..bin.height) |y| {
        const x = isolatedEndpoint(bin.row(@intCast(y)), window, left) orelse continue;
        counts[x] += 1;
    }
    var best: u32 = 0;
    var start: usize = 0;
    var votes: u32 = 0;
    for (counts[0..limit], 0..) |n, i| {
        votes += n;
        if (i >= window) votes -= counts[i - window];
        if (votes > best) {
            best = votes;
            start = i + 1 -| window;
        }
    }
    // Don't infer more length from dropouts than from observations.
    // On small strips insist on the full minimum rule length.
    if (best < verticalRuleLength(bin.height / 2)) return;
    if (cleared != 0) {
        // A second crease must be separate from the erased band and
        // have its own page-length gutter. Taking isolated pieces out
        // of a printed border can break the later vertical rule trace.
        if (start < cleared + window) return;
        const x = if (left) start + window else bin.width - start - 2 * window;
        var clear: u32 = 0;
        for (0..bin.height) |y| {
            if (std.mem.indexOfScalar(u8, bin.row(@intCast(y))[x..][0..window], 0) == null) clear += 1;
        }
        if (clear * 4 < bin.height * 3) return;
    }
    if (best <= bin.height / 2) {
        // Sparse evidence must include a stroke longer than a dot is
        // wide. Equally spaced list markers can span an entire page.
        var covered: u64 = 0;
        var previous: ?struct { x: usize, y: usize } = null;
        var run: u32 = 0;
        var longest: u32 = 0;
        for (0..bin.height) |y| {
            const x = isolatedEndpoint(bin.row(@intCast(y)), window, left) orelse continue;
            if (x < start or x >= start + window) continue;
            if (previous) |prev| {
                covered += @min(y - prev.y, window);
                if (y != prev.y + 1 or @max(x, prev.x) - @min(x, prev.x) > 1) run = 0;
            } else covered = 1;
            run += 1;
            longest = @max(run, longest);
            previous = .{ .x = x, .y = y };
        }
        if (longest <= max_h_thickness) return;
        // An interrupted crease just inside a detected paper edge can
        // stop partway down the page. Use the same length requirement
        // as a straight edge rule, limiting inferred gaps to observed ink.
        const near_edge = trim != 0 and start <= trim + window;
        if (near_edge) {
            if (@min(covered, 2 * best) < verticalRuleLength(bin.height)) return;
        } else if (covered * 4 < @as(u64, bin.height) * 3) return;
    }
    for (0..bin.height) |y| {
        const row = bin.rowMut(@intCast(y));
        const x = isolatedEndpoint(row, window, left) orelse continue;
        if (x < start or x >= start + window) continue;
        const at = if (left) x else row.len - x - max_h_thickness;
        @memset(row[at..][0..max_h_thickness], 255);
    }
}

// The bounding box of tilted film includes a changing width of white
// canvas. Measure edge ink and its gutter from the exposure on each row.
fn canvasInset(gray: ?Image.GrayImage, y: u32, left: bool, limit: u32) u32 {
    const src = gray orelse return 0;
    const row = src.row(y);
    var i: u32 = 0;
    while (i < limit and row[if (left) i else row.len - 1 - i] >= film_frame.canvas_white) i += 1;
    return i;
}

fn bindingStart(gray: ?Image.GrayImage, y: u32, left: bool, width: u32, band: u32) u32 {
    const offset = canvasInset(gray, y, left, width / 4 - band);
    return if (left) offset else width - offset - band;
}

// A binding stroke can straddle the nominal band boundary. Allow
// at most one stroke width of drift. Pick one boundary for the entire
// page, requiring the same clear gutter and coverage as the fixed band.
fn bindingExtension(bin: Image.GrayImage, left: bool, window: u32, band: u32, gray: ?Image.GrayImage) u32 {
    const extra = @min(max_v_thickness, bin.width / 4 - band);
    if (extra == 0) return 0;
    var votes: [max_v_thickness]u32 = @splat(0);
    for (0..bin.height) |y| {
        const row = bin.row(@intCast(y));
        const offset = canvasInset(gray, @intCast(y), left, bin.width / 4 - band);
        for (votes[0..extra], 1..) |*hits, step| {
            const size = band + step;
            const start = @min(offset, bin.width / 4 - size);
            const edge = if (left) start else bin.width - start - size;
            const gap = if (left) edge + size else edge - window;
            if (std.mem.indexOfScalar(u8, row[gap..][0..window], 0) != null) continue;
            if (std.mem.indexOfScalar(u8, row[edge..][0..size], 0) != null) hits.* += 1;
        }
    }
    const best = std.mem.indexOfMax(u32, votes[0..extra]);
    return if (votes[best] * 4 >= bin.height * 3) @intCast(best + 1) else 0;
}

/// A wandering shadow may have no single dense column. A broad shadow
/// must be isolated across three quarters of the page. For a broken
/// hairline require the support of a vertical rule and consistent position
/// on three quarters of the ink-bearing rows in the edge and its gutter.
fn maskBindingShadow(bin: *Image.GrayImage, window: u32, left: bool, counts: []u32, gray: ?Image.GrayImage, trim: u32) void {
    const width = 2 * window;
    if (width > bin.width / 4) return;
    const inset = bindingInset(bin.*, width, left, counts, gray);
    var band = width + inset;

    var active: u32 = 0;
    var isolated: u32 = 0;
    var aligned: u32 = 0;
    var bridged: u32 = 0;
    var previous: ?struct { x: usize, y: usize } = null;
    for (0..bin.height) |y| {
        const row = bin.row(@intCast(y));
        const edge = bindingStart(gray, @intCast(y), left, bin.width, band);
        const gap = if (left) edge + band else edge - window;
        const ink = EdgeInk.measure(row[edge..][0..band], row[gap..][0..window]);
        if (ink == .blank) continue;
        active += 1;
        if (ink == .crowded) continue;
        isolated += 1;
        if (ink == .thin) {
            const x = ink.thin;
            if (previous) |prev| {
                if (@max(x, prev.x) - @min(x, prev.x) <= max_h_thickness) {
                    aligned += 1;
                    // Local thresholding can break a faint stroke over the
                    // window scale. Only bridge nearby, aligned samples.
                    if (y - prev.y <= window) bridged += @intCast(y - prev.y - 1);
                }
            } else aligned += 1;
            previous = .{ .x = x, .y = y };
        }
    }
    var dense = isolated * 4 >= bin.height * 3;
    if (!dense and active * 4 >= bin.height * 3) {
        const extension = bindingExtension(bin.*, left, window, band, gray);
        band += extension;
        dense = extension != 0;
    }
    // Never let interpolated gaps contribute more than the observed
    // ink. A few isolated specks can span the full height of a page.
    const support = aligned + @min(bridged, aligned);
    // Inside a padded scan a short, thin vertical stroke could also
    // be a marginal annotation. Only expand for page-height shadows.
    if (!dense and (inset != 0 or support < verticalRuleLength(bin.height) or aligned * 4 < active * 3)) return maskCurvedRule(bin, window, left, counts, 0, trim);
    for (0..bin.height) |y| {
        const row = bin.rowMut(@intCast(y));
        const edge = bindingStart(gray, @intCast(y), left, bin.width, band);
        const gap = if (left) edge + band else edge - window;
        if (!dense and EdgeInk.measure(row[edge..][0..band], row[gap..][0..window]) != .thin) continue;
        // Never cut through ink crossing the boundary.
        const boundary = if (left) edge + band else edge;
        if (row[boundary - 1] != 0 or row[boundary] != 0) @memset(row[edge..][0..band], 255);
    }
    // A neighboring page border can hide a separate binding crease
    // from the endpoint projection. Inspect the newly exposed margin.
    if (dense) maskCurvedRule(bin, window, left, counts, band, 0);
}

const PaperBounds = struct {
    start: u32 = 0,
    end: u32,
    left_trim: u32 = 0,
    right_trim: u32 = 0,
};

const PaperSpan = struct {
    start: u32 = 0,
    end: u32 = 0,

    fn consider(best: *PaperSpan, start: u32, end: u32) void {
        if (end - start > best.end - best.start) best.* = .{ .start = start, .end = end };
    }
};

fn layoutRadius(width: u32) u32 {
    return if (width >= 1800) 24 else 15;
}

const border_cell = 4;

// A shadow on paper can be as dark as a frame in projection. A true
// divider interrupts the paper across the other axis. A continuous
// strip of paper on both sides connects the two bright regions. A
// single crossing at a tilted page corner is insufficient.
fn crossesBand(gray: Image.GrayImage, comptime rows: bool, lo: u32, hi: u32, start: u32, end: u32, threshold: u8) bool {
    var run: u32 = 0;
    for (lo..hi) |j| {
        for (start..end) |i| {
            const px = if (rows) gray.row(@intCast(i))[j] else gray.row(@intCast(j))[i];
            if (px < threshold) {
                run = 0;
                break;
            }
        } else {
            run += 1;
            if (run >= border_cell) return true;
        }
    }
    return false;
}

const min_frame_bar = 3 * border_cell;

// A narrow gap can still be open film when it has a completely
// dark core like the margins on both sides of the exposure. Require
// the same minimum depth used for a frame bar on small scans.
fn framedGap(counts: []const u32, start: usize, end: usize, min_bright: u32) bool {
    const depth = min_frame_bar;
    if (start < depth or end + depth > counts.len or end - start < depth) return false;
    if (std.mem.max(u32, counts[0..depth]) != 0 or std.mem.max(u32, counts[counts.len - depth ..]) != 0) return false;
    // Keep two substantial leaves separated by a narrow gutter.
    const leaf = counts.len * 35 / 100;
    if (@min(start, counts.len - end) > leaf) return false;
    var dark: usize = 0;
    for (counts[start..end]) |n| {
        dark = if (n == 0) dark + 1 else 0;
        if (dark < depth) continue;
        // A full-width rule may cross a page on a black background.
        // Only a narrower island can be an insert. Require at least
        // one paper projection threshold of difference in breadth.
        const before = std.mem.max(u32, counts[0..start]);
        const after = std.mem.max(u32, counts[end..]);
        const difference = if (start < counts.len - end) after -| before else before -| after;
        return difference >= min_bright;
    }
    return false;
}

fn paperSpan(gray: Image.GrayImage, comptime rows: bool, lo: u32, hi: u32, counts: []const u32, threshold: u8, embedded: bool) PaperSpan {
    const min_bright = (hi - lo) * 22 / 100;
    const min_bar = @max(min_frame_bar, counts.len / 45);
    var best: PaperSpan = .{};
    var i: u32 = 0;
    while (i < counts.len and counts[i] < min_bright) i += 1;
    var start = i;
    while (i < counts.len) {
        while (i < counts.len and counts[i] >= min_bright) i += 1;
        const end = i;
        while (i < counts.len and counts[i] < min_bright) i += 1;
        if (i < counts.len) {
            if (i - end < min_bar and !framedGap(counts, end, i, min_bright)) continue;
            const mid = lo + (hi - lo) / 2;
            // Rotation leaves white wedges outside the exposure. A paper
            // bridge must be inside the film on every scanline of the gap.
            var left = lo;
            var right = hi;
            if (embedded) {
                for (end..i) |k| {
                    var a = lo;
                    var b = hi;
                    while (a < mid and (if (rows) gray.row(@intCast(k))[a] else gray.row(a)[k]) >= film_frame.canvas_white) a += 1;
                    while (b > mid and (if (rows) gray.row(@intCast(k))[b - 1] else gray.row(b - 1)[k]) >= film_frame.canvas_white) b -= 1;
                    left = @max(left, a);
                    right = @min(right, b);
                }
            }
            if (crossesBand(gray, rows, left, mid, end, i, threshold) and
                crossesBand(gray, rows, mid, right, end, i, threshold)) continue;
        }
        best.consider(start, end);
        start = i;
    }
    return best;
}

// A raised fold can be lighter than the scanner bed beyond the paper,
// yet cast a dark shadow on the paper itself. Locate its outside ends
// independently to avoid mistaking a printed divider for the fold.
fn framePeak(gray: Image.GrayImage, left: bool, y: u32, window: u32) ?u32 {
    const limit = gray.width / 4;
    var best: u32 = 0;
    var at: u32 = 0;
    var sum: u32 = 0;
    for (0..limit) |d| {
        for (y..y + border_cell) |cy| {
            const row = gray.row(@intCast(cy));
            sum += row[if (left) d else gray.width - 1 - d];
            if (d >= border_cell) sum -= row[if (left) d - border_cell else gray.width - 1 - d + border_cell];
        }
        if (sum > best) {
            best = sum;
            at = @intCast(d -| (border_cell / 2));
        }
    }
    if (at < 2 * window or at + 2 * window >= limit) return null;
    // Move the entire winning cell in depth coordinates. Reflecting
    // only its starting pixel shifts the opposite sample by cell - 1.
    const start = at - (border_cell - 1) / 2;
    for ([_]u32{ start - window, start + window }) |depth| {
        const flank = if (left) depth else gray.width - depth - border_cell;
        var background: u32 = 0;
        for (y..y + border_cell) |cy| {
            for (gray.row(@intCast(cy))[flank..][0..border_cell]) |v| background += v;
        }
        if (best * 3 <= background * 4) return null;
    }
    return at;
}

fn foldDepth(gray: Image.GrayImage, bin: Image.GrayImage, top: u32, bottom: u32, left: bool, window: u32) ?u32 {
    const a = framePeak(gray, left, 0, window) orelse return null;
    const b = framePeak(gray, left, gray.height - border_cell, window) orelse return null;
    if (@max(a, b) - @min(a, b) > window) return null;
    const start = (a + b) / 2 - window / 2;
    const x = if (left) start else gray.width - start - window;
    var isolated: u32 = 0;
    for (top..bottom) |y| {
        const row = bin.row(@intCast(y));
        if (std.mem.indexOfScalar(u8, row[x..][0..window], 0) != null and
            std.mem.indexOfScalar(u8, row[x - window .. x], 0) == null and
            std.mem.indexOfScalar(u8, row[x + window ..][0..window], 0) == null) isolated += 1;
    }
    return if (isolated * 4 >= (bottom - top) * 3) start + window else null;
}

// Locate the inner edge of the shadow if the fold is not already known.
// Its paper is brighter than the scanner bed but lies in the shadow
// of the fold. Look for a sustained step back to the main paper level,
// then require a clear gutter before separating the two leaves.
fn maskFacingLeaf(gray: Image.GrayImage, bin: *Image.GrayImage, top: u32, bottom: u32, left: bool, threshold: u8, window: u32, fold: ?u32) void {
    const limit = gray.width / 4;
    const height = bottom - top;
    if (limit < 3 * window or height < verticalRuleLength(gray.height)) return;
    var depth: u32 = fold orelse 0;
    if (fold == null) {
        while (depth < limit - 2 * window) : (depth += 1) {
            const x = if (left) depth else gray.width - 1 - depth;
            var bright: u32 = 0;
            for (top..bottom) |y| {
                bright += @intFromBool(gray.row(@intCast(y))[x] >= threshold);
                if (bright * 4 > height) break;
            }
            if (bright * 4 > height) break;
        }
    }
    if (depth < window or depth >= limit - 2 * window) return;
    // Cut along a continuous strip of background. Never splice the
    // two pages back together where a nearby glyph enters the gutter.
    var clear: u32 = 0;
    var cut: u32 = 0;
    for (depth..depth + window) |d| {
        const x = if (left) d else gray.width - 1 - d;
        for (top..bottom) |y| {
            if (bin.row(@intCast(y))[x] == 0) {
                clear = 0;
                break;
            }
        } else {
            clear += 1;
            if (clear == border_cell) {
                cut = @intCast(d + 1);
                break;
            }
        }
    }
    if (cut == 0) return;
    const edge = if (left) cut else gray.width - cut;
    const gap = if (left) edge else edge - window;
    clear = 0;
    for (top..bottom) |y| {
        const paper = gray.row(@intCast(y))[gap..][0..window];
        if (std.mem.indexOfScalar(u8, bin.row(@intCast(y))[gap..][0..window], 0) != null) continue;
        var bright: u32 = 0;
        for (paper) |v| bright += @intFromBool(v >= threshold);
        if (bright * 4 >= window * 3) clear += 1;
    }
    if (clear * 4 < height * 3) return;
    for (top..bottom) |y| {
        const row = bin.rowMut(@intCast(y));
        @memset(if (left) row[0..edge] else row[edge..], 255);
    }
}

/// Detect and erase solid dark scanner / microfilm borders surrounding a bright page
/// (including white film-counter digits embedded inside dark top/bottom borders and
/// tilted dark corner wedges touching the paper edge). Safe no-op on white-margin pages!
fn maskDarkPageBorders(allocator: std.mem.Allocator, gray: Image.GrayImage, bin: *Image.GrayImage, embedded: bool) !PaperBounds {
    const w = gray.width;
    const h = gray.height;
    const bg = gray.percentile(85.0);
    if (bg < 140.0) return .{ .end = h };

    const bright_thresh: u8 = @intFromFloat(std.math.clamp(@min(145.0, bg - 55.0), 40.0, 200.0));
    // Real black microfilm borders & film divider bars have < 15% bright pixels (even with
    // white LED frame counters like `0922`), whereas paper rows with dense text stay >= 25% bright.
    const counts = try allocator.alloc(u32, @max(w, h));
    defer allocator.free(counts);
    for (counts[0..h], 0..) |*n, y| {
        n.* = 0;
        for (gray.row(@intCast(y))) |px| n.* += @intFromBool(px >= bright_thresh);
    }
    const vertical = paperSpan(gray, true, 0, w, counts[0..h], bright_thresh, embedded);
    const top_y = vertical.start;
    const bot_y = vertical.end;
    if (bot_y - top_y <= h * 35 / 100) return .{ .end = h };

    @memset(counts[0..w], 0);
    for (top_y..bot_y) |y| {
        for (gray.row(@intCast(y)), counts[0..w]) |px, *n| n.* += @intFromBool(px >= bright_thresh);
    }
    const horizontal = paperSpan(gray, false, top_y, bot_y, counts[0..w], bright_thresh, embedded);
    const left_x = horizontal.start;
    const right_x = horizontal.end;
    if (right_x - left_x <= w * 35 / 100) return .{ .end = h };

    const trimmed_any = (top_y > 0 or bot_y < h or left_x > 0 or right_x < w);
    // A verified film edge can touch the bounding rectangle only
    // at its corners and escape both axis projections. Flood it too.
    if (!trimmed_any and !embedded) return .{ .end = h };

    // Inset slightly (12px) past anti-aliased paper edge shadows when a dark border was present.
    const inset: u32 = 12;
    const bx0: u32 = if (left_x > 0) @min(w - 1, left_x + inset) else 0;
    const bx1: u32 = if (right_x < w) (if (right_x > inset) right_x - inset else 0) else w;
    const by0: u32 = if (top_y > 0) @min(h - 1, top_y + inset) else 0;
    const by1: u32 = if (bot_y < h) (if (bot_y > inset) bot_y - inset else 0) else h;
    if (bx1 <= bx0 + 64 or by1 <= by0 + 64) return .{ .end = h };

    // Whiten everything outside the bright page bounding box.
    for (0..by0) |y| @memset(bin.rowMut(@intCast(y)), 255);
    for (by1..h) |y| @memset(bin.rowMut(@intCast(y)), 255);
    for (by0..by1) |y| {
        const drow = bin.rowMut(@intCast(y));
        if (bx0 > 0) @memset(drow[0..bx0], 255);
        if (bx1 < w) @memset(drow[bx1..w], 255);
    }

    // The dark-cell flood can erase the crease. Measure its support
    // now, then check gutters once the surrounding frame is clear.
    const window = 2 * layoutRadius(w) + 1;
    const open = !embedded and bx0 == 0 and bx1 == w and top_y >= border_cell and h - bot_y >= border_cell;
    const left_fold = if (open) foldDepth(gray, bin.*, by0, by1, true, window) else null;
    const right_fold = if (open) foldDepth(gray, bin.*, by0, by1, false, window) else null;

    // 3. Downsampled (4x4 cell) border-connected dark flood-fill inside [bx0..bx1, by0..by1)
    //    to erase tilted black corner wedges & edge shadows without touching interior text!
    const cell: u32 = border_cell;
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
    if (embedded and queue.items.len != 0) {
        try maskFilmInserts(allocator, bin, bx0, by0, cw, ch, visited, &queue);
    }
    if (!embedded and by0 > 0 and by1 < h) {
        const mid: u8 = @intFromFloat((bg + @as(f32, @floatFromInt(bright_thresh))) / 2);
        if (bx0 == 0 and (bx1 < w or left_fold != null)) maskFacingLeaf(gray, bin, by0, by1, true, mid, window, left_fold);
        if (bx1 == w and (bx0 > 0 or right_fold != null)) maskFacingLeaf(gray, bin, by0, by1, false, mid, window, right_fold);
    }
    return .{ .start = by0, .end = by1, .left_trim = bx0, .right_trim = w - bx1 };
}

// The exterior flood cannot enter a light calibration strip surrounded
// by dark film. Trace the complement by horizontal runs, with diagonal
// connectivity so even a corner opening keeps it attached to the paper.
// Reuse the flood storage for pairs of row offsets [start, end).
fn maskFilmInserts(a: std.mem.Allocator, bin: *Image.GrayImage, x0: u32, y0: u32, w: u32, h: u32, seen: []bool, runs: *std.ArrayList(usize)) !void {
    const cell = border_cell;
    for (seen, 0..) |done, seed| {
        if (done) continue;
        runs.clearRetainingCapacity();
        try enqueueSpan(a, seen, w, seed, runs);
        var left: usize = w;
        var right: usize = 0;
        var top: usize = h;
        var bottom: usize = 0;
        var head: usize = 0;
        while (head < runs.items.len) : (head += 2) {
            const y = runs.items[head] / w;
            const l = runs.items[head] - y * w;
            const r = runs.items[head + 1] - y * w;
            left = @min(left, l);
            right = @max(right, r);
            top = @min(top, y);
            bottom = @max(bottom, y + 1);
            for ([_]usize{ y -% 1, y + 1 }) |ny| {
                if (ny >= h) continue;
                for (ny * w + (l -| 1)..ny * w + @min(w, r + 1)) |i| {
                    if (!seen[i]) try enqueueSpan(a, seen, w, i, runs);
                }
            }
        }
        if (left == 0 or top == 0 or right == w or bottom == h) continue;
        // Compare to the full exposure like the original paper-span
        // projections. The flood grid has already lost some margins.
        if ((right - left) * cell > bin.width * 35 / 100 or (bottom - top) * cell > bin.height * 35 / 100) continue;
        var i: usize = 0;
        while (i < runs.items.len) : (i += 2) {
            const y = runs.items[i] / w;
            const start = x0 + cell * (runs.items[i] - y * w);
            const end = x0 + cell * (runs.items[i + 1] - y * w);
            for (0..cell) |j| @memset(bin.rowMut(y0 + @as(u32, @intCast(y * cell + j)))[start..end], 255);
        }
    }
}

fn enqueueSpan(a: std.mem.Allocator, seen: []bool, w: u32, i: usize, runs: *std.ArrayList(usize)) !void {
    const base = i - i % w;
    var l = i;
    var r = i + 1;
    while (l > base and !seen[l - 1]) l -= 1;
    while (r < base + w and !seen[r]) r += 1;
    @memset(seen[l..r], true);
    try runs.appendSlice(a, &.{ l, r });
}

const max_h_thickness: u32 = 6;
const max_v_thickness: u32 = 12;

// At most four qualifying runs per row. Store one bit per covered
// column so repeated dropouts cannot create a record per pixel.
const RuleRun = struct { y: u32, start: u32, end: u32, ink: std.bit_set.Dynamic };

/// Mark long, thin rules before erasing them to preserve crossing strokes.
fn suppressFormRules(allocator: std.mem.Allocator, bin: *Image.GrayImage, window: u32, paper: PaperBounds, tilted: ?Image.GrayImage, erased: ?*std.ArrayList(RuleRun)) !void {
    const w = bin.width;
    const h = bin.height;
    const min_h_run: u32 = @max(80, w / 4);
    // Erase only full-page vertical border rules (>= h/3) here; card-level center dividers
    // (`|`, `||`, `|||`, ~950-1150px tall on 3780px 1-up/2-up frames) stay 100% intact for
    // the tilted Hough detector & eraser in `xyCutRecursive()` so partial erasure
    // never drops them into a gap between straight-rule removal and tilted-divider detection.
    const min_v_run = verticalRuleLength(h);

    // The Sauvola mask has only 0 and 255. Mark rule ink in place so
    // both passes can measure thickness against the original foreground.
    // Never mark white dropouts bridged while finding a run.
    const marked = 1;

    // 1. Horizontal rules: contiguous dark runs >= min_h_run whose local vertical thickness <= max_h_thickness.
    for (0..h) |y_u| {
        const y: u32 = @intCast(y_u);
        const orow = bin.row(y);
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
                var removed: ?*std.bit_set.Dynamic = null;
                for (start..end) |cx| {
                    var up: u32 = 0;
                    while (up <= max_h_thickness and y >= up and bin.at(@intCast(cx), y - up) != 255) up += 1;
                    var down: u32 = 1;
                    while (down <= max_h_thickness and y + down < h and bin.at(@intCast(cx), y + down) != 255) down += 1;
                    if (up > 0 and up + down - 1 <= max_h_thickness) {
                        drow[cx] = marked;
                        if (erased) |runs| {
                            if (removed == null) {
                                try runs.ensureUnusedCapacity(allocator, 1);
                                runs.appendAssumeCapacity(.{
                                    .y = y,
                                    .start = start,
                                    .end = end,
                                    .ink = try std.bit_set.Dynamic.initEmpty(allocator, end - start),
                                });
                                removed = &runs.items[runs.items.len - 1].ink;
                            }
                            removed.?.set(cx - start);
                        }
                    }
                }
            }
        }
    }

    // 2. Vertical rules: cache-friendly single row-major scan tracking contiguous vertical
    //    dark runs per column (replaces cache-thrashing column-major scan -> 5-10x faster on 300-DPI pages!).
    //    Also bridges up to 3px microfilm scan dropouts so tall column dividers on 2-up cards erase cleanly!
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
        fn run(bin_im: *Image.GrayImage, x: u32, start_y: u32, end_y: u32, max_t: u32, width: u32) void {
            for (start_y..end_y) |cy| {
                const cyu: u32 = @intCast(cy);
                const orow = bin_im.row(cyu);
                var left: u32 = 0;
                while (left <= max_t and x >= left and orow[x - left] != 255) left += 1;
                var right: u32 = 1;
                while (right <= max_t and x + right < width and orow[x + right] != 255) right += 1;
                if (left > 0 and left + right - 1 <= max_t) bin_im.set(x, cyu, marked);
            }
        }
    }.run;

    for (0..h) |y_u| {
        const y: u32 = @intCast(y_u);
        const orow = bin.row(y);
        for (0..w) |x_u| {
            const is_dark = orow[x_u] != 255;
            if (!in_run[x_u]) {
                if (is_dark) {
                    in_run[x_u] = true;
                    run_start[x_u] = y;
                    run_gap[x_u] = 0;
                }
            } else if (is_dark) {
                run_gap[x_u] = 0;
            } else if (run_gap[x_u] < 4) {
                run_gap[x_u] += 1;
            } else {
                const end_y = y - run_gap[x_u];
                if (end_y > run_start[x_u] and (end_y - run_start[x_u]) >= min_v_run) {
                    eraseVerticalSpan(bin, @intCast(x_u), run_start[x_u], end_y, max_v_thickness, w);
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
                eraseVerticalSpan(bin, @intCast(x_u), run_start[x_u], end_y, max_v_thickness, w);
            }
        }
    }

    for (bin.pixels) |*pixel| {
        if (pixel.* == marked) pixel.* = 255;
    }

    // 3. Also erase periodic tiny isolated dotted form baselines (`..........`) directly on `bin`
    //    so dotted rules never bridge left/right columns during X-Y cut or merge stacked lines!
    if (w >= 160 and h >= 80) {
        const max_dot: u32 = 6;
        const v_clr: u32 = 4;
        var y: u32 = v_clr;
        while (y + v_clr < h) : (y += 1) {
            const srow = bin.row(y);
            var n_dots: u32 = 0;
            var x: u32 = 0;
            while (x < w) {
                if (srow[x] != 0) {
                    x += 1;
                    continue;
                }
                const sx = x;
                while (x < w and srow[x] == 0) x += 1;
                if (x - sx <= max_dot) {
                    const cx0 = if (sx > 1) sx - 1 else 0;
                    const cx1 = @min(w, x + 1);
                    var clear = true;
                    for (cx0..cx1) |cx| {
                        if (bin.at(@intCast(cx), y - v_clr) == 0 or bin.at(@intCast(cx), y + v_clr) == 0) {
                            clear = false;
                            break;
                        }
                    }
                    if (clear) n_dots += 1;
                }
            }
            if (n_dots >= 8) {
                x = 0;
                while (x < w) {
                    if (srow[x] != 0) {
                        x += 1;
                        continue;
                    }
                    const sx = x;
                    while (x < w and srow[x] == 0) x += 1;
                    if (x - sx <= max_dot) {
                        const cx0 = if (sx > 1) sx - 1 else 0;
                        const cx1 = @min(w, x + 1);
                        var clear = true;
                        for (cx0..cx1) |cx| {
                            if (bin.at(@intCast(cx), y - v_clr) == 0 or bin.at(@intCast(cx), y + v_clr) == 0) {
                                clear = false;
                                break;
                            }
                        }
                        if (clear) {
                            for (y - (v_clr - 1)..y + v_clr) |ey| {
                                @memset(bin.rowMut(@intCast(ey))[cx0..cx1], 255);
                            }
                        }
                    }
                }
            }
        }
    }
    // Estimate binding coverage over the paper only. Including cleared
    // film rows penalizes a shadow that spans the physical page. Keep
    // the full-height threshold for vertical dividers above.
    var view = Image.GrayImage{
        .width = w,
        .height = paper.end - paper.start,
        .pixels = bin.pixels[paper.start * w .. paper.end * w],
    };
    const gray: ?Image.GrayImage = if (tilted) |src| .{ .width = w, .height = view.height, .pixels = src.pixels[paper.start * w .. paper.end * w] } else null;
    maskBindingShadow(&view, window, true, run_start, gray, paper.left_trim);
    maskBindingShadow(&view, window, false, run_start, gray, paper.right_trim);
}

fn supportedColumn(bin: Image.GrayImage, x: usize, top: u32, bottom: u32, minimum: u32) bool {
    var ink: u32 = 0;
    for (top..bottom) |y| {
        ink += @intFromBool(bin.row(@intCast(y))[x] == 0);
        if (ink >= minimum) return true;
    }
    return false;
}

// Continue past the dense body only along touching foreground runs.
// A thin tip can be narrower than the projection support threshold.
fn rowsTouch(a: []const u8, b: []const u8) bool {
    for (b, 0..) |px, x| {
        if (px == 0 and std.mem.indexOfScalar(u8, a[x -| 1..@min(a.len, x + 2)], 0) != null) return true;
    }
    return false;
}

fn crossesColumn(bin: Image.GrayImage, x: u32, top: u32, bottom: u32) bool {
    for (top..bottom) |y| {
        const row = bin.row(@intCast(y));
        if (row[x - 1] == 0 and row[x] == 0) return true;
    }
    return false;
}

fn extendTips(bin: Image.GrayImage, box: *types.BBox, top: u32, stop: u32) void {
    const start = box.x;
    const end = box.x + box.w;
    var bottom = box.y + box.h;
    while (box.y > top and rowsTouch(bin.row(box.y)[start..end], bin.row(box.y - 1)[start..end])) box.y -= 1;
    while (bottom < stop and rowsTouch(bin.row(bottom - 1)[start..end], bin.row(bottom)[start..end])) bottom += 1;
    box.h = bottom - box.y;
}

// Two short lines separated horizontally can overlap vertically at
// their ascenders and descenders. Find the widest gutter between
// supported columns, ignoring scattered specks. Compare the two
// half-maximum row projections independently so a short line need
// not reach a fixed fraction of the wider line's peak.
fn staggeredPair(bin: Image.GrayImage, b: types.BBox, typical_height: u32) ?[2]types.BBox {
    var gap: u32 = 0;
    var first: u32 = 0;
    var end_left: u32 = 0;
    var start_right: u32 = 0;
    var last: u32 = 0;
    for (b.x..b.x + b.w) |x| {
        if (!supportedColumn(bin, x, b.y, b.y + b.h, typical_height / 4)) continue;
        const col: u32 = @intCast(x);
        if (last == 0) first = col else if (col - last > gap) {
            gap = col - last;
            end_left = last;
            start_right = col;
        }
        last = col + 1;
    }
    if (gap < typical_height) return null;
    var boxes: [2]types.BBox = undefined;
    var cores: [2]InkSpan = undefined;
    for ([_]u32{ first, start_right }, [_]u32{ end_left, last }, &cores) |left, right, *core| {
        var peak: u32 = 0;
        for (b.y..b.y + b.h) |y| peak = @max(peak, @as(u32, @intCast(std.mem.countScalar(u8, bin.row(@intCast(y))[left..right], 0))));
        if (peak < typical_height / 2) return null;
        core.* = .{};
        for (b.y..b.y + b.h) |y| {
            const count = std.mem.countScalar(u8, bin.row(@intCast(y))[left..right], 0);
            if (count * 2 >= peak) core.include(.{ .top = @intCast(y), .bottom = @intCast(y + 1) });
        }
        if (core.height() * 2 < typical_height) return null;
    }
    if (cores[0].top > cores[1].top) std.mem.swap(InkSpan, &cores[0], &cores[1]);
    if (cores[0].bottom > cores[1].top) return null;

    // The widest gap may separate two fields on the same lower row.
    // Recover the horizontal extent across the entire band for each body.
    for (cores, &boxes, 0..) |core, *box, index| {
        var left = last;
        var right = first;
        for (first..last) |x| {
            if (!supportedColumn(bin, x, core.top, core.bottom, typical_height / 4)) continue;
            left = @min(left, @as(u32, @intCast(x)));
            right = @intCast(x + 1);
        }
        if (right <= left) return null;
        // Shared columns would mix the two bodies when we recover tips.
        if (index == 1 and left < boxes[0].x + boxes[0].w and right > boxes[0].x) return null;
        var span = core;
        for (b.y..b.y + b.h) |y| {
            if (std.mem.countScalar(u8, bin.row(@intCast(y))[left..right], 0) >= typical_height / 4) span.include(.{ .top = @intCast(y), .bottom = @intCast(y + 1) });
        }
        box.* = .{ .x = left, .w = right - left, .y = span.top, .h = span.height() };
    }
    // Allow detached marks within half a line height. If that limit
    // cuts a foreground run, continue through it up to the gutter
    // midpoint. The other body owns the far side of the gutter.
    const leftmost: usize = @intFromBool(boxes[1].x < boxes[0].x);
    const left_box = boxes[leftmost];
    const cut = (left_box.x + left_box.w + boxes[1 - leftmost].x) / 2;
    for (&boxes, 0..) |*box, i| {
        const lo = if (i == leftmost) b.x else cut;
        const hi = if (i == leftmost) cut else b.x + b.w;
        extendTips(bin, box, b.y, b.y + b.h);
        const margin = typical_height / 2;
        var start = @max(lo, box.x -| margin);
        var end = @min(hi, box.x + box.w + margin);
        // A detached mark just beyond the margin needs independent
        // stroke support, as in padDetectedLines. Do not follow dust.
        const minimum = typical_height / 8 + 1;
        if (start > lo and supportedColumn(bin, start - 1, box.y, box.y + box.h, minimum)) start -= 1;
        if (end < hi and supportedColumn(bin, end, box.y, box.y + box.h, minimum)) end += 1;
        while (start > lo and crossesColumn(bin, start, box.y, box.y + box.h)) start -= 1;
        while (end < hi and crossesColumn(bin, end, box.y, box.y + box.h)) end += 1;
        box.x = start;
        box.w = end - start;
    }
    return boxes;
}

// A narrow line can be much lighter than the adjacent wide line.
// A valley relative only to the higher peak can be inside a digit.
// Locate the wide line from ink on both sides of the narrow one.
fn expansionCut(region: ProjectionRegion, h: u32, cut: u32, typical: u32, reverse: bool) u32 {
    const end = if (reverse) h - cut else cut;
    var left = region.x1;
    var right = region.x0;
    for (0..end) |i| {
        const dy: u32 = @intCast(i);
        const row = region.bin.row(region.y0 + if (reverse) h - 1 - dy else dy);
        if (std.mem.findScalar(u8, row[region.x0..left], 0)) |x| left = region.x0 + @as(u32, @intCast(x));
        if (std.mem.findScalarLast(u8, row[right..region.x1], 0)) |x| right += @intCast(x + 1);
    }
    if (left >= right or left - region.x0 < typical or region.x1 - right < typical) return cut;
    left -= typical / 2;
    right += typical / 2;
    const quarter = typical / 4;
    var start: u32 = end;
    var dy = end;
    while (dy < h) : (dy += 1) {
        const row = region.bin.row(region.y0 + if (reverse) h - 1 - dy else dy);
        const l = std.mem.countScalar(u8, row[region.x0..left], 0);
        const r = std.mem.countScalar(u8, row[right..region.x1], 0);
        if (l + r < quarter) {
            if (start != dy) return cut;
            start += 1;
            if (start - end > typical / 2) return cut;
            continue;
        }
        if (dy == start and (l == 0 or r == 0)) return cut;
        if (dy + 1 - start >= quarter) return if (reverse) h - start else start;
    }
    return cut;
}

// At a short row beside a descender, the lightest row can be
// inside a hollow letter. Count the ink pixels on both sides of
// each cut that touch across it, including diagonal contacts.
// Require fewer such pixels in total than in the lightest row.
fn sparseCut(region: ProjectionRegion, h: u32, typical: u32, valley: u32, ink: u32) ?u32 {
    const margin = typical / 2;
    const lo = @max(margin, valley -| typical / 4);
    const hi = @min(h - margin, valley + typical / 4);
    var fewest = ink;
    var cut: ?u32 = null;
    var dy = lo;
    while (dy <= hi and fewest != 0) : (dy += 1) {
        const y = region.y0 + dy;
        const above = region.bin.row(y - 1)[region.x0..region.x1];
        const below = region.bin.row(y)[region.x0..region.x1];
        var crossing: u32 = 0;
        for (above, below, 0..) |a, b, x| {
            if (a == 0 and b == 0) {
                crossing += 2;
            } else if (a == 0 or b == 0) {
                const other = if (a == 0) below else above;
                if ((x > 0 and other[x - 1] == 0) or (x + 1 < other.len and other[x + 1] == 0)) crossing += 1;
            }
            if (crossing >= fewest) break;
        } else {
            fewest = crossing;
            cut = dy;
        }
    }
    const boundary = cut orelse return null;
    if (!region.hasBody(0, boundary, typical / 4) or !region.hasBody(boundary, h, typical / 4)) return null;
    return boundary;
}

/// Split tall bands at projection valleys, then check unresolved
/// pairs for horizontal separation and disjoint text bodies.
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
    // A large stamped number can be nearly twice as tall as its
    // neighbors. Require independent evidence of two bodies below
    // the threshold for splitting a stack.
    const split_thresh = (med_h * 215) / 100;

    // Once a shallow valley has confirmed overlapping lines in a tall
    // stack, keep that evidence for both children. A deep gap alone can
    // separate unrelated blocks (e.g. a heading and a paragraph).
    var stack_end: usize = 0;
    var children_end: usize = 0;
    var i: usize = 0;
    while (i < lines.items.len) {
        const l = lines.items[i];
        const inherited = i < stack_end;
        const candidate = i >= children_end and l.bbox.h < split_thresh;
        const threshold = med_h + med_h / 2;
        if (l.bbox.h < threshold or l.bbox.h < 24) {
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
        var upper: u32 = 0;
        var lower: u32 = 0;
        var min_ink: u32 = std.math.maxInt(u32);
        var min_dy: u32 = mid_lo;
        for (0..h) |dy| {
            const srow = bin.row(y0 + @as(u32, @intCast(dy)));
            const cnt: u32 = @intCast(std.mem.countScalar(u8, srow[x0..x1], 0));
            if (dy >= mid_lo and dy <= mid_hi and cnt < min_ink) {
                min_ink = cnt;
                min_dy = @intCast(dy);
                upper = peak;
                lower = 0;
            }
            peak = @max(peak, cnt);
            lower = @max(lower, cnt);
        }
        const deep = min_ink * 100 <= peak * 28;
        const stacked = h >= (med_h * 330) / 100;
        // For smaller descendants require both sides to span at least
        // three quarters of a typical line, allowing a quarter pitch of
        // variation in the valley position.
        const fits = @min(min_dy, h - min_dy) * 4 >= med_h * 3;
        const overlap = min_ink * 100 <= peak * 55;
        // Treat only original bands as isolated pairs. A child of
        // a stack already has a measured boundary and may be a
        // fragment of a larger shape.
        const region = ProjectionRegion{ .bin = bin, .x0 = x0, .x1 = x1, .y0 = y0 };
        const quarter = med_h / 4;
        const weaker = @min(upper, lower);
        const pair = candidate and @min(min_dy, h - min_dy) >= med_h / 2 and
            weaker >= h and min_ink * 100 <= weaker * 28 and
            (min_ink == 0 or !region.bridged(min_dy - quarter, min_dy + quarter, min_ink)) and
            region.hasBody(0, min_dy, quarter) and region.hasBody(min_dy, h, quarter);
        // Recover short rows only within a confirmed overlapping
        // stack. An isolated heading can have the same projection.
        const standard = pair or (h >= split_thresh and deep) or (overlap and (stacked or (inherited and fits)));
        const short = if (!standard and inherited and weaker >= med_h and min_ink * 100 <= weaker * 28)
            sparseCut(region, h, med_h, min_dy, min_ink)
        else
            null;
        if (peak > 4 and (standard or short != null)) {
            const boundary = short orelse if (!stacked and i >= children_end and deep and min_ink * 100 > weaker * 28) expansionCut(region, h, min_dy, med_h, upper > lower) else min_dy;
            // The onset of wider type estimates the extent of the narrow
            // row. In touching lines this need not be a clean separator.
            // Keep the wider crop through the original valley when the
            // new boundary still crosses a majority of the valley ink.
            const shared = short == null and boundary != min_dy and region.bridged(boundary - 1, boundary + 1, min_ink / 2 + 1);
            const top_h = if (shared and upper > lower) min_dy else boundary;
            const split_y = y0 + if (shared and upper < lower) min_dy else boundary;
            const bot_h = y1 - split_y;
            if (top_h >= opts.min_line_height and bot_h >= opts.min_line_height) {
                lines.items[i].bbox.h = top_h;
                try lines.insert(allocator, i + 1, .{
                    .id = 0,
                    .bbox = .{ .x = x0, .y = split_y, .w = l.bbox.w, .h = bot_h },
                    .direction = l.direction,
                });
                // Insertions keep all descendants contiguous. Revisit the
                // top child under the same conditions as the bottom one.
                children_end = @max(i + 2, children_end + 1);
                if (inherited) {
                    stack_end += 1;
                } else if (!deep) {
                    stack_end = i + 2;
                }
                continue;
            }
        }
        if (h < split_thresh and x1 - x0 >= 2 * med_h) {
            if (staggeredPair(bin, .{ .x = x0, .y = y0, .w = x1 - x0, .h = h }, med_h)) |boxes| {
                if (@min(boxes[0].h, boxes[1].h) < opts.min_line_height or @min(boxes[0].w, boxes[1].w) < opts.min_line_width) {
                    i += 1;
                    continue;
                }
                try lines.insert(allocator, i + 1, .{ .id = 0, .bbox = boxes[1], .direction = l.direction });
                lines.items[i].bbox = boxes[0];
                children_end = @max(i + 2, children_end + 1);
                if (inherited) stack_end += 1;
                i += 2;
                continue;
            }
        }
        i += 1;
    }
}

// Accumulate the sampled, dilated mask along one candidate slope.
// At most 200 binary samples contribute to each byte.
fn dividerPeak(votes: []u8, thin_dil: []const u8, slope: i32) struct { x: usize, count: u8 } {
    const span = votes.len;
    const n_s = thin_dil.len / span;
    const denom: i32 = @intCast(n_s - 1);
    @memset(votes, 0);
    for (0..n_s) |s| {
        const shift: i32 = @intCast(@divTrunc(@as(i64, slope) * @as(i64, @intCast(s)), denom));
        const src = thin_dil[s * span .. (s + 1) * span];
        const dst = votes[@abs(@min(shift, 0))..];
        const row = src[@abs(@max(shift, 0))..];
        const len = @min(dst.len, row.len);
        var x: usize = 0;
        while (x + 16 <= len) : (x += 16) {
            const acc: @Vector(16, u8) = dst[x..][0..16].*;
            const add: @Vector(16, u8) = row[x..][0..16].*;
            dst[x..][0..16].* = acc + add;
        }
        while (x < len) : (x += 1) dst[x] += row[x];
    }

    // Find peak column for this slope.
    var pk_v: u8 = 0;
    var pk_x: usize = 0;
    for (0..span) |xt| {
        if (votes[xt] > pk_v) {
            pk_v = votes[xt];
            pk_x = xt;
        }
    }
    return .{ .x = pk_x, .count = pk_v };
}

// Expand through the shoulders of each peak, but require separate
// bars of a double/triple rule to have independent divider support.
// Otherwise the text on either side can be mistaken for extra bars.
fn dividerBounds(votes: []const u8, peak: usize, min_votes: u8) struct { start: usize, end: usize } {
    const shoulder = @as(u32, votes[peak]) * 40 / 100;
    const lo = peak -| 20;
    const hi = @min(votes.len, peak + 21);
    var start = peak;
    var end = peak;
    var i = lo;
    while (i < hi) {
        if (votes[i] < shoulder) {
            i += 1;
            continue;
        }
        const left = i;
        var high: u16 = 0;
        while (i < hi and votes[i] >= shoulder) : (i += 1) high = @max(high, votes[i]);
        if (high < min_votes) continue;
        // An adjacent bar needs a valley on both sides. A flank cut
        // off by the search window can be the start of a text column.
        if (peak < left or peak >= i) {
            if (left == lo or i == hi) continue;
        }
        start = @min(start, left);
        end = @max(end, i - 1);
    }
    return .{ .start = start, .end = end };
}

// Follow a mildly sloping horizontal rule across breaks no wider than
// the gutter. Preserve thick intersections with text and vertical rules.
fn followRule(bin: *Image.GrayImage, center: u32, seed: u32, limit: u32, gap: u32, erase: bool) u32 {
    return traceRule(bin, false, center, seed, limit, gap, erase).ink;
}

const RuleTrace = struct { ink: u32 = 0, span: u32 = 0, drift: u32 = 0, width: u32 = 0 };

fn rulePixel(bin: *Image.GrayImage, comptime vertical: bool, along: u32, across: u32) *u8 {
    return if (vertical) &bin.rowMut(along)[across] else &bin.rowMut(across)[along];
}

fn traceRule(bin: *Image.GrayImage, comptime vertical: bool, center: u32, seed: u32, limit: u32, gap: u32, erase: bool) RuleTrace {
    const thickness = if (vertical) max_v_thickness else max_h_thickness;
    const hi = if (vertical) bin.width else bin.height;
    const backwards = limit < center;
    var pos = center;
    var mid = seed;
    var missed: u32 = 0;
    var result: RuleTrace = .{};
    while (pos != limit and missed <= gap) {
        const at = if (backwards) pos - 1 else pos;
        pos = if (backwards) at else at + 1;
        missed += 1;
        const anchor = if (rulePixel(bin, vertical, at, mid).* == 0) mid else if (mid > 0 and rulePixel(bin, vertical, at, mid - 1).* == 0)
            mid - 1
        else if (mid + 1 < hi and rulePixel(bin, vertical, at, mid + 1).* == 0)
            mid + 1
        else
            continue;
        var start = anchor;
        var end = anchor + 1;
        while (start > 0 and end - start <= thickness and rulePixel(bin, vertical, at, start - 1).* == 0) start -= 1;
        while (end < hi and end - start <= thickness and rulePixel(bin, vertical, at, end).* == 0) end += 1;
        if (end - start > thickness) continue;
        mid = (start + end - 1) / 2;
        missed = 0;
        result.ink += 1;
        result.width = @max(result.width, end - start);
        result.span = if (backwards) center - pos else pos - center;
        result.drift = @max(result.drift, @max(seed, mid) - @min(seed, mid));
        if (erase) {
            for (start..end) |py| rulePixel(bin, vertical, at, @intCast(py)).* = 255;
        }
    }
    return result;
}

// Keep dividers until column selection is complete. A tilted border can
// survive the column-wise run filter and create spurious row projections.
// Seed twice per minimum rule length, then verify the whole path.
fn clearVerticalRules(bin: *Image.GrayImage) void {
    const minimum = verticalRuleLength(bin.height);
    if (minimum > bin.height) return;
    var y = minimum / 2;
    while (y < bin.height) : (y += minimum / 2) {
        const row = bin.row(y);
        var x: u32 = 0;
        while (x < bin.width) {
            if (row[x] != 0) {
                x += 1;
                continue;
            }
            const start = x;
            while (x < bin.width and row[x] == 0) x += 1;
            if (x - start > max_v_thickness) continue;
            const center = (start + x - 1) / 2;
            const up = traceRule(bin, true, y, center, 0, 4, false);
            const down = traceRule(bin, true, y, center, bin.height, 4, false);
            const span = up.span + down.span;
            const ink = up.ink + down.ink;
            // Apply the same coverage and aspect limits as horizontal
            // rule bands, allowing for the width of the stroke itself.
            if (ink < minimum or ink < 20 * @max(up.width, down.width)) continue;
            if (ink < span - span / 10 or @max(up.drift, down.drift) > max_v_thickness + span / 20) continue;
            _ = traceRule(bin, true, y, center, 0, 4, true);
            _ = traceRule(bin, true, y, center, bin.height, 4, true);
        }
    }
}

// A horizontal rule above two columns can separate a spanning heading.
// Require ink near both sides of the proposed cut above the rule. A
// vertical rule already present above the junction indicates a grid.
fn aboveDivider(bin: *Image.GrayImage, left: u32, right: u32, top: u32, bottom: u32, center: u32, min_h: u32, gutter: u32) u32 {
    var hits: u32 = 0;
    var left_ink = false;
    var right_ink = false;
    for (top..bottom) |row| {
        const y: u32 = @intCast(row);
        const pixels = bin.row(y);
        if (pixels[center] == 0) {
            if (left_ink and right_ink and y - top >= min_h and hits * 2 < y - top and bin.at(center, y - 1) != 0 and
                followRule(bin, center, y, left, gutter, false) * 2 > center - left and
                followRule(bin, center, y, right, gutter, false) * 2 > right - center)
            {
                _ = followRule(bin, center, y, left, gutter, true);
                _ = followRule(bin, center, y, right, gutter, true);
                return y;
            }
            hits += 1;
        }
        left_ink = left_ink or std.mem.indexOfScalar(u8, pixels[center -| gutter..center], 0) != null;
        right_ink = right_ink or std.mem.indexOfScalar(u8, pixels[center..@min(right, center + gutter)], 0) != null;
    }
    return top;
}

// A centered heading can interrupt a column rule. Look for a band
// between two clear breaks in the gutter. Require ink through the rule
// and into both columns, with whitespace farther out on both sides.
fn nextDividerTitle(bin: Image.GrayImage, left: u32, right: u32, top: u32, bottom: u32, lo: u32, hi: u32, gutter: u32, min_h: u32) ?struct { top: u32, bottom: u32, left: u32, right: u32 } {
    if (lo <= left or hi >= right or min_h == 0) return null;
    const margin = @min(lo - left, right - hi) / 4;
    if (margin <= gutter) return null;
    const start = lo - margin * 3;
    const end = hi + margin * 3;
    var y = top;
    var band: ?u32 = null;
    while (y < bottom) {
        const pixels = bin.row(y);
        if (std.mem.indexOfScalar(u8, pixels[lo - gutter .. hi + gutter], 0) != null) {
            y += 1;
            continue;
        }
        const gap = y;
        while (y < bottom and std.mem.indexOfScalar(u8, bin.row(y)[lo - gutter .. hi + gutter], 0) == null) y += 1;
        if (y - gap < min_h) continue;
        if (band) |first| {
            var across: u32 = 0;
            var clear: u32 = 0;
            for (first..gap) |row| {
                const ink = bin.row(@intCast(row));
                if (std.mem.indexOfScalar(u8, ink[start .. start + gutter], 0) != null or
                    std.mem.indexOfScalar(u8, ink[end - gutter .. end], 0) != null) continue;
                clear += 1;
                if (std.mem.indexOfScalar(u8, ink[lo - gutter .. lo], 0) != null and
                    std.mem.indexOfScalar(u8, ink[lo..hi], 0) != null and
                    std.mem.indexOfScalar(u8, ink[hi .. hi + gutter], 0) != null) across += 1;
            }
            if (across >= min_h and clear == gap - first) return .{ .top = first, .bottom = gap, .left = start, .right = end };
        }
        band = y;
    }
    return null;
}

// A space in a single line can be as wide as a column gutter, and
// a glyph stem can vote like a full-height divider. Check each side
// separately since staggered columns may have no shared blank row.
fn singleBand(bin: Image.GrayImage, x0: u32, x1: u32, y0: u32, y1: u32, min_height: u32) ?InkSpan {
    if (x1 <= x0) return null;
    const min_ink = @max(2, (x1 - x0) / 110);
    var band: ?InkSpan = null;
    var run: u32 = 0;
    for (y0..y1) |y| {
        const row = bin.row(@intCast(y))[x0..x1];
        var ink: u32 = 0;
        for (row) |pixel| {
            if (pixel == 0) ink += 1;
            if (ink >= min_ink) break;
        }
        run = if (ink >= min_ink) run + 1 else 0;
        if (run < @max(1, min_height)) continue;
        if (band != null and band.?.bottom != y) return null;
        const bottom: u32 = @intCast(y + 1);
        band = .{ .top = bottom - run, .bottom = bottom };
    }
    return band;
}

fn sameRow(bin: Image.GrayImage, left: u32, gap_left: u32, gap_right: u32, right: u32, top: u32, bottom: u32, min_height: u32) bool {
    const a = singleBand(bin, left, gap_left, top, bottom, min_height) orelse return false;
    const b = singleBand(bin, gap_right, right, top, bottom, min_height) orelse return false;
    return a.top < b.bottom and b.top < a.bottom;
}

// A word space can line up across wrapped text. Test the gutter
// against other spaces within each row that actually spans the cut.
// Ignore ragged margins and rows confined to a single column.
fn alignedWordSpace(region: ProjectionRegion, bottom: u32, split: u32, min_height: u32, max_speck: u32) bool {
    const min_ink = @max(2, (region.x1 - region.x0) / 110);
    var start = region.y0;
    var shared = false;
    for (region.y0..bottom + 1) |y| {
        if (y < bottom) {
            const row = region.bin.row(@intCast(y))[region.x0..region.x1];
            if (std.mem.countScalar(u8, row, 0) >= min_ink) continue;
        }
        defer start = @intCast(y + 1);
        if (y - start < min_height) continue;
        var prev: ?usize = null;
        var gap: usize = 0;
        var widest: usize = 0;
        for (region.x0..region.x1) |x| {
            var ink: u32 = 0;
            for (start..y) |dy| {
                if (region.bin.row(@intCast(dy))[x] == 0) ink += 1;
                if (ink > max_speck) break;
            } else continue;
            if (prev) |last| {
                const width = x - last - 1;
                if (last < split and split <= x) gap = width;
                widest = @max(widest, width);
            }
            prev = x;
        }
        if (gap == 0) continue;
        // A gap a full line high already separates ink groups under
        // the same scale convention as padDetectedLines.
        if (gap >= widest or gap >= y - start) return false;
        shared = true;
    }
    return shared;
}

// Each column receives at most one vote per row of a validated mask.
const ColumnCount = std.math.IntFittingRange(0, Image.max_image_dim);

fn projectRow(columns: []ColumnCount, row: []const u8) u32 {
    var count: u32 = 0;
    for (row, columns) |pixel, *column| {
        const ink = @intFromBool(pixel == 0);
        column.* += ink;
        count += ink;
    }
    return count;
}

test "row projection agrees with scalar counts across unaligned spans and tails" {
    var pixels: [68]u8 = undefined;
    for (&pixels, 0..) |*pixel, x| pixel.* = @intCast(x % 3);
    for (0..pixels.len) |n| {
        var columns: [68]ColumnCount = @splat(255);
        const row = pixels[1..][0..n];
        try std.testing.expectEqual(std.mem.countScalar(u8, row, 0), projectRow(columns[1..][0..n], row));
        for (columns, 0..) |count, x| {
            const active = x > 0 and x <= n and pixels[x] == 0;
            try std.testing.expectEqual(@as(u32, if (active) 256 else 255), count);
        }
    }
}

const ProjectionOutput = struct {
    lines: *std.ArrayList(types.TextLine),
    drawings: ?*std.ArrayList(types.BBox) = null,
};

fn xyCutRecursive(
    allocator: std.mem.Allocator,
    bin: *Image.GrayImage,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
    depth: u32,
    opts: SegmentOptions,
    out: ProjectionOutput,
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
        const min_row_active: u32 = @max(4, (x1 - x0) / 220);
        for (0..h_span) |dy| {
            const srow = bin.row(y0 + @as(u32, @intCast(dy)));
            const cnt: u32 = @intCast(std.mem.countScalar(u8, srow[x0..x1], 0));
            row_ink[dy] = cnt;
            if (cnt >= min_row_active) {
                const dyu: u32 = @intCast(dy);
                if (dyu < ry_lo) ry_lo = dyu;
                if (dyu + 1 > ry_hi) ry_hi = dyu + 1;
            }
            tot_h_ink += cnt;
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
        // ignoring isolated dust specks in blank margins so empty margins never inflate active_h/active_w.
        var ay0: u32 = y1;
        var ay1: u32 = y0;
        const col_ink = try allocator.alloc(ColumnCount, x1 - x0);
        defer allocator.free(col_ink);
        @memset(col_ink, 0);
        var total_ink: u64 = 0;
        const min_active_row: u32 = @max(3, (x1 - x0) / 220);
        for (y0..y1) |y| {
            const srow = bin.row(@intCast(y));
            const row_cnt = projectRow(col_ink, srow[x0..x1]);
            total_ink += row_cnt;
            if (row_cnt >= min_active_row) {
                const yu: u32 = @intCast(y);
                if (yu < ay0) ay0 = yu;
                if (yu + 1 > ay1) ay1 = yu + 1;
            }
        }
        if (ay1 <= ay0 + opts.min_line_height or total_ink == 0) return;

        const active_h = ay1 - ay0;
        const min_active_col: u32 = @max(2, active_h / 220);
        var rx_lo: u32 = 0;
        while (rx_lo < x1 - x0 and col_ink[rx_lo] < min_active_col) : (rx_lo += 1) {}
        var rx_hi: u32 = x1 - x0;
        while (rx_hi > rx_lo and col_ink[rx_hi - 1] < min_active_col) : (rx_hi -= 1) {}
        if (rx_hi <= rx_lo + opts.min_line_width) return;
        const active_w = rx_hi - rx_lo;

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
            // Strict dust-speck tolerance for pure-white gutters so a single line of text
            // (`Hann.-Linden`, `1. 5. 37`, ~15px tall) is NEVER mistaken for empty whitespace!
            const max_speck: u32 = @min(5, @max(1, active_h / 250));
            const center_rx: i64 = @intCast(rx_lo + active_w / 2);

            // 1. Exact tilted vertical-divider detection & erasure (Hough/Radon scan): detects single `|` and double `||` column dividers on
            //    tilted 2-up microfilm index cards even when a stray word crosses the rule,
            //    erases ONLY thin vertical rule strokes along the exact tilted path `x(y)`,
            //    and splits Left and Right columns cleanly around the divider!
            if (opts.suppress_rules and active_h >= 100 and hi > lo + 16) {
                const span: usize = hi - lo;
                const n_s: usize = @min(@as(usize, active_h), 200);
                const thin_dil = try allocator.alloc(u8, n_s * span);
                defer allocator.free(thin_dil);
                @memset(thin_dil, 0);

                // Precompute thin-vertical-stroke mask (horizontal run width <= 22px to tolerate
                // Sauvola-merged double/triple `||`/`|||` dividers, +/-1px dilation) across `n_s` rows.
                const max_rule_t: u32 = 22;
                for (0..n_s) |s| {
                    const dy: u32 = if (n_s > 1)
                        @intCast((@as(u64, s) * @as(u64, active_h - 1)) / @as(u64, n_s - 1))
                    else
                        0;
                    const srow = bin.row(ay0 + dy);
                    const dst = thin_dil[s * span .. (s + 1) * span];
                    var off: usize = 0;
                    while (off < span) {
                        const gx = x0 + lo + @as(u32, @intCast(off));
                        if (srow[gx] != 0) {
                            off += 1;
                            continue;
                        }
                        const run_s = off;
                        while (off < span and srow[x0 + lo + @as(u32, @intCast(off))] == 0) off += 1;
                        // Check full horizontal run width extending slightly past [lo..hi).
                        var full_w: u32 = @intCast(off - run_s);
                        var lx: u32 = x0 + lo + @as(u32, @intCast(run_s));
                        while (full_w <= max_rule_t and lx > x0 and srow[lx - 1] == 0) {
                            lx -= 1;
                            full_w += 1;
                        }
                        var rx_e: u32 = x0 + lo + @as(u32, @intCast(off));
                        while (full_w <= max_rule_t and rx_e < x1 and srow[rx_e] == 0) {
                            rx_e += 1;
                            full_w += 1;
                        }
                        if (full_w <= max_rule_t) {
                            const d0 = if (run_s > 0) run_s - 1 else 0;
                            const d1 = @min(span, off + 1);
                            @memset(dst[d0..d1], 1);
                        }
                    }
                }

                // Each sample contributes at most one vote, with at most 200 samples.
                const votes = try allocator.alloc(u8, span);
                defer allocator.free(votes);
                // Slope is the horizontal displacement over the active height.
                // Cover about 2.5 degrees even on high-resolution pages, keeping
                // the original range on short cards and the width safety bound.
                const initial: i32 = @intCast(@min(28, active_w / 24));
                const reach = @min(active_h / 23, active_w / 24);
                const max_tilt: i32 = @intCast(reach / 4 * 4);
                const denom: i32 = @intCast(n_s - 1);

                const min_votes: u8 = @intCast((n_s * 45 + 99) / 100);
                var best_peak: usize = 0;
                var best_x_off: usize = 0;
                var best_slope: i32 = 0;
                var best_bar_lo: usize = 0;
                var best_bar_hi: usize = 0;
                var best_div_sc: i64 = -1;
                var found_div = false;

                // Keep a validated near-vertical divider. Wider searches can
                // move a valid cut toward unrelated strokes in the text.
                for ([_]i32{ initial, max_tilt }, 0..) |limit, pass| {
                    if (pass != 0 and (found_div or limit <= initial)) break;
                    var slope: i32 = -limit;
                    while (slope <= limit) : (slope += 4) {
                        if (limit > initial and @abs(slope) <= initial) continue;
                        const candidate = dividerPeak(votes, thin_dil, slope);
                        const pk_v = candidate.count;
                        const pk_x = candidate.x;
                        if (pk_v < min_votes) continue;

                        const bars = dividerBounds(votes, pk_x, min_votes);
                        const bar_lo = bars.start;
                        const bar_hi = bars.end;
                        if (bar_hi - bar_lo > 32) continue;

                        // Ink balance check around midpoint of the tilted divider.
                        const mid_top = (bar_lo + bar_hi) / 2;
                        const mid_rx_i: i32 = @as(i32, @intCast(lo + mid_top)) + @divTrunc(slope, 2);
                        if (mid_rx_i <= @as(i32, @intCast(rx_lo)) or mid_rx_i >= @as(i32, @intCast(rx_hi))) continue;
                        const mid_rx: u32 = @intCast(mid_rx_i);
                        const left_ink = pref[mid_rx];
                        const right_ink = total_ink - left_ink;
                        if (left_ink * 100 < total_ink * 18 or right_ink * 100 < total_ink * 18) continue;

                        const dist: i64 = @intCast(@abs(@as(i64, @intCast(mid_rx)) - center_rx));
                        const sc = @as(i64, @intCast(pk_v)) * 8 - @divTrunc(dist * 2, @max(1, @as(i64, @intCast(active_w / 100))));
                        if (!found_div or sc > best_div_sc) {
                            found_div = true;
                            best_div_sc = sc;
                            best_peak = pk_x;
                            best_x_off = mid_top;
                            best_slope = slope;
                            best_bar_lo = bar_lo;
                            best_bar_hi = bar_hi;
                        }
                    }

                    // Validate the dominant stroke before erasing anything. A
                    // divider needs a clear margin one bar-width wide on both
                    // sides in the same rows that voted for it. Independent
                    // projection minima also occur between aligned letters.
                    if (found_div) {
                        const margin = best_bar_hi + 1 - best_bar_lo;
                        var clear: usize = 0;
                        for (0..n_s) |s| {
                            const shift: i32 = @intCast(@divTrunc(@as(i64, best_slope) * @as(i64, @intCast(s)), denom));
                            const peak = @as(i32, @intCast(best_peak)) + shift;
                            if (peak < 0 or peak >= span or thin_dil[s * span + @as(usize, @intCast(peak))] == 0) continue;
                            const base: usize = @intCast(@as(i32, @intCast(x0 + lo)) + shift);
                            const left = base + best_bar_lo;
                            const right = base + best_bar_hi + 1;
                            if (left < x0 + margin or right + margin > x1) continue;
                            const dy: u32 = @intCast(s * (active_h - 1) / (n_s - 1));
                            const row = bin.row(ay0 + dy);
                            if (std.mem.indexOfScalar(u8, row[left - margin .. left], 0) != null or
                                std.mem.indexOfScalar(u8, row[right .. right + margin], 0) != null) continue;
                            clear += 1;
                        }
                        found_div = clear >= min_votes;
                    }
                }

                if (found_div) {
                    const ax0 = x0 + rx_lo;
                    const ax1 = x0 + rx_hi;
                    const split_rx: u32 = @intCast(@as(i32, @intCast(lo + best_x_off)) + @divTrunc(best_slope, 2));
                    const split_x = x0 + split_rx;
                    // Exclude the full horizontal sweep of the tilted rule.
                    const gap_left = (x0 + lo + @as(u32, @intCast(best_bar_lo))) -| @as(u32, @intCast(-@min(0, best_slope)));
                    const gap_right = x0 + lo + @as(u32, @intCast(best_bar_hi)) + @as(u32, @intCast(@max(0, best_slope))) + 1;
                    if (sameRow(bin.*, ax0, gap_left, gap_right, ax1, ay0, ay1, opts.min_line_height))
                        return extractHorizontalProjectionLines(allocator, bin.*, x0, x1, y0, y1, opts, out);
                    const body_top = aboveDivider(bin, x0 + rx_lo, x0 + rx_hi, ay0, ay1, @intCast(x0 + lo + best_x_off), opts.min_line_height, min_gutter);
                    if (body_top > ay0) try extractHorizontalProjectionLines(allocator, bin.*, x0 + rx_lo, x0 + rx_hi, ay0, body_top, opts, out);
                    // Erase thin vertical rule strokes along the exact tilted corridor [bar_lo-4 .. bar_hi+4]
                    // on `bin` so NEITHER child column ever includes residual `|` / `||` bars!
                    const ah_denom: i32 = @intCast(@max(@as(u32, 1), active_h - 1));
                    var section_top = body_top;
                    while (section_top < ay1) {
                        const title = nextDividerTitle(bin.*, ax0, ax1, section_top, ay1, gap_left, gap_right, min_gutter, opts.min_line_height);
                        const section_end = if (title) |heading| heading.top else ay1;
                        for (section_top..section_end) |y_u| {
                            const y: u32 = @intCast(y_u);
                            const dy: i32 = @intCast(y - ay0);
                            const shift: i32 = @intCast(@divTrunc(@as(i64, best_slope) * dy, ah_denom));
                            const c_lo_i: i32 = @as(i32, @intCast(x0 + lo + best_bar_lo)) + shift - 4;
                            const c_hi_i: i32 = @as(i32, @intCast(x0 + lo + best_bar_hi)) + shift + 5;
                            const c_lo: u32 = @intCast(@max(@as(i32, @intCast(x0)), c_lo_i));
                            const c_hi: u32 = @intCast(@min(@as(i32, @intCast(x1)), c_hi_i));
                            const mrow = bin.rowMut(y);
                            var cx = c_lo;
                            while (cx < c_hi) {
                                if (mrow[cx] != 0) {
                                    cx += 1;
                                    continue;
                                }
                                var rs = cx;
                                while (rs > x0 and (cx - rs) <= max_rule_t and mrow[rs - 1] == 0) rs -= 1;
                                var re = cx + 1;
                                while (re < x1 and (re - rs) <= max_rule_t and mrow[re] == 0) re += 1;
                                if (re - rs <= max_rule_t) {
                                    @memset(mrow[rs..re], 255);
                                }
                                cx = re;
                            }
                        }

                        if (opts.direction == .horizontal_rl) {
                            try xyCutRecursive(allocator, bin, split_x, ax1, section_top, section_end, 2, opts, out);
                            try xyCutRecursive(allocator, bin, ax0, split_x, section_top, section_end, 2, opts, out);
                        } else {
                            try xyCutRecursive(allocator, bin, ax0, split_x, section_top, section_end, 2, opts, out);
                            try xyCutRecursive(allocator, bin, split_x, ax1, section_top, section_end, 2, opts, out);
                        }
                        const heading = title orelse break;
                        // Preserve marginal notes separated from the title by clear gutters.
                        const edges = if (opts.direction == .horizontal_rl)
                            [4]u32{ ax1, heading.right, heading.left, ax0 }
                        else
                            [4]u32{ ax0, heading.left, heading.right, ax1 };
                        for (edges[0..3], edges[1..]) |a, b| {
                            try extractHorizontalProjectionLines(allocator, bin.*, @min(a, b), @max(a, b), heading.top, heading.bottom, opts, out);
                        }
                        section_top = heading.bottom;
                    }
                    return;
                }
            }

            // 2. Pure-white vertical gutter split.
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
                const region = ProjectionRegion{ .bin = bin.*, .x0 = ax0, .x1 = ax1, .y0 = ay0 };
                if (sameRow(bin.*, ax0, split_x, split_x, ax1, ay0, ay1, opts.min_line_height) or
                    alignedWordSpace(region, ay1, split_x, opts.min_line_height, max_speck))
                    return extractHorizontalProjectionLines(allocator, bin.*, x0, x1, y0, y1, opts, out);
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

    try extractHorizontalProjectionLines(allocator, bin.*, x0, x1, y0, y1, opts, out);
}

// Bound each confirmed gap by the centers of its two neighboring
// line bodies. The same interval must contain the gap in both side strips.
const LocalGap = struct {
    top: u32 = 0,
    bottom: u32 = 0,

    fn between(a: LineBody, b: LineBody) LocalGap {
        return .{ .top = @intCast(a.center()), .bottom = @intCast(b.center()) };
    }

    fn first(gaps: []const LocalGap) ?usize {
        for (gaps, 0..) |g, i| if (g.bottom != 0) return i;
        return null;
    }
};

const ProjectionRegion = struct {
    gaps: ?[]LocalGap = null,
    clipped_ends: bool = false,
    bin: Image.GrayImage,
    x0: u32,
    x1: u32,
    y0: u32,

    // A tilted rule may have a strong horizontal peak but little
    // vertical extent in any one column. Require at least half of
    // occupied columns to span a quarter of the typical line height.
    fn hasBody(region: ProjectionRegion, start: u32, end: u32, quarter: u32) bool {
        var occupied: u32 = 0;
        var tall: u32 = 0;
        for (region.x0..region.x1) |x| {
            var top = region.y0 + start;
            const stop = region.y0 + end;
            while (top < stop and region.bin.row(top)[x] != 0) top += 1;
            if (top == stop) continue;
            occupied += 1;
            var bottom = stop;
            while (bottom > top and region.bin.row(bottom - 1)[x] != 0) bottom -= 1;
            tall += @intFromBool(bottom - top >= quarter);
        }
        return tall * 2 >= occupied;
    }

    // A short label can fall below the page-wide ink threshold
    // between the shoulders of the same letters. Only bridge shallow
    // gaps carried by continuous stems. Explicit cuts remain zero.
    fn continuation(region: ProjectionRegion, rows: []const u32, body: u32, stop: u32, min_ink: u32, min_height: u32) ?u32 {
        if (stop == rows.len or stop - body < min_height or rows[stop] == 0) return null;
        var next = stop;
        while (next < rows.len and rows[next] < min_ink and rows[next] != 0) next += 1;
        if (next == rows.len or rows[next] == 0 or next - stop > stop - body) return null;
        var end = next;
        while (end < rows.len and rows[end] >= min_ink) end += 1;
        if (end - next < @max(min_height, next - stop)) return null;
        const low = std.mem.min(u32, rows[stop..next]);
        if (low < 2 or low * 100 <= std.mem.max(u32, rows[body..end]) * 28) return null;
        // Every stroke at the narrowest row must traverse the gap,
        // and a majority must continue into both neighboring bodies.
        const majority = low / 2 + 1;
        if (!region.bridged(stop, next, low) or !region.bridged(stop - 1, next + 1, majority)) return null;
        // A stroke continuing above and below both bodies can be a
        // vertical divider. It is not evidence for joining the text.
        if (region.bridged(body -| 1, @min(end + 1, rows.len), majority)) return null;
        return next;
    }

    // Count columns containing a continuous stroke across the valley.
    // Stop when a row with the minimum ink is fully accounted for.
    fn bridged(region: ProjectionRegion, start: usize, end: usize, min: u32) bool {
        var count: u32 = 0;
        for (region.x0..region.x1) |x| {
            for (start..end) |dy| {
                if (region.bin.row(@intCast(region.y0 + dy))[x] != 0) break;
            } else {
                count += 1;
                if (count == min) return true;
            }
        }
        return false;
    }
};

// Overlapping ascenders and descenders can join an entire paragraph into
// one band. Find repeated line spacing from the dense bodies of the lines
// before measuring band heights. The mask itself retains all of the ink.
const LineBody = struct {
    start: usize,
    end: usize,
    peak: u32,

    fn center(self: LineBody) usize {
        return (self.start + self.end) / 2;
    }

    fn valley(a: LineBody, b: LineBody, rows: []const u32, region: ProjectionRegion) ?usize {
        if (a.end >= b.start) return null;
        const gap = rows[a.end..b.start];
        const min = std.mem.min(u32, gap);
        // Require the same contrast as a double-line split, on both sides.
        if (min * 100 > @min(a.peak, b.peak) * 28) return null;
        // Thickening along a stem changes row counts without interrupting
        // the stroke. Overlapping ascenders and descenders change columns.
        if (min != 0 and region.bridged(a.end, b.start, min)) return null;
        // Break ties towards the middle so neither box absorbs the gap.
        const mid = gap.len / 2;
        for (0..mid + 1) |d| {
            if (gap[mid - d] == min) return a.end + mid - d;
            if (mid + d < gap.len and gap[mid + d] == min) return a.end + mid + d;
        }
        unreachable;
    }

    fn separate(a: LineBody, b: LineBody, c: LineBody, rows: []u32, region: ProjectionRegion) bool {
        const left = a.valley(b, rows, region) orelse return false;
        const right = b.valley(c, rows, region) orelse return false;
        if (region.gaps) |gaps| {
            gaps[left] = LocalGap.between(a, b);
            gaps[right] = LocalGap.between(b, c);
        }
        rows[left] = 0;
        rows[right] = 0;
        return true;
    }
};

// Report a single unconfirmed pair only for strip projections. It
// needs independent confirmation in both other strips before use.
fn separateLineBodies(rows: []u32, min_ink: u32, min_height: u32, region: ProjectionRegion) LocalGap {
    if (rows.len == 0) return .{};
    var sum: u64 = 0;
    for (rows) |row| sum += row;
    const mean = sum / rows.len;
    if (mean < min_ink) return .{};
    var multiple = false;
    var first: ?LineBody = null;
    var prev: ?LineBody = null;
    var y: usize = 0;
    while (y < rows.len) {
        if (rows[y] <= mean) {
            y += 1;
            continue;
        }
        const start = y;
        while (y < rows.len and rows[y] > mean) y += 1;
        // A brief dip below the strip mean can divide one body
        // into two and destroy the pitch of the whole paragraph.
        // Follow continuous strokes across it before counting bodies.
        if (region.gaps != null) {
            const threshold: u32 = @intCast(mean + 1);
            while (region.continuation(rows, @intCast(start), @intCast(y), threshold, min_height)) |next| {
                y = next;
                while (y < rows.len and rows[y] > mean) y += 1;
            }
        }
        if (y - start < min_height) {
            // A horizontal cut can leave only part of the outermost
            // body in a side strip. Require ink up to the cut and at
            // least half the usual support. Interior runs still need
            // their full height.
            if (!region.clipped_ends or 2 * (y - start) < min_height) continue;
            const at_top = y <= min_height and std.mem.min(u32, rows[0..y]) >= min_ink;
            const at_end = rows.len - start <= min_height and std.mem.min(u32, rows[start..]) >= min_ink;
            if (!at_top and !at_end) continue;
        }
        const body = LineBody{ .start = start, .end = y, .peak = std.mem.max(u32, rows[start..y]) };
        if (first) |a| {
            multiple = true;
            const b = prev.?;
            // Interpolating the two outer centers must land inside the
            // middle body. An isolated tall heading supplies no pitch.
            const predicted = (a.center() + body.center()) / 2;
            if (predicted >= b.start and predicted < b.end) {
                _ = a.separate(b, body, rows, region);
            } else {
                // A short line can be entirely below the paragraph mean.
                // Test the intermediate position only when one measured
                // pitch fits twice, and require a full core and both valleys.
                const pitch = b.center() - a.center();
                const mid = (b.center() + body.center()) / 2;
                // Scale the core with the neighboring print. A fixed
                // pixel tolerance loses the same line at higher DPI.
                const core_height = @max(min_height, @min(b.end - b.start, body.end - body.start) / 2);
                const start_mid = mid -| core_height / 2;
                const end_mid = start_mid + core_height;
                const expected = b.center() + pitch;
                if (start_mid >= b.end and end_mid <= body.start and
                    expected >= start_mid and expected < end_mid)
                {
                    const core = rows[start_mid..end_mid];
                    if (core.len != 0 and std.mem.min(u32, core) >= min_ink) {
                        const short = LineBody{ .start = start_mid, .end = end_mid, .peak = std.mem.max(u32, core) };
                        // The confirmed short line is the previous neighbor
                        // for the next triplet. Skipping it doubles the pitch.
                        if (b.separate(short, body, rows, region)) prev = short;
                    }
                }
            }
        }
        first = prev;
        prev = body;
    }
    if (!multiple and first != null and region.gaps != null) {
        const a = first.?;
        const b = prev.?;
        if (a.valley(b, rows, region)) |cut| {
            const pair = LocalGap.between(a, b);
            // Tilted rules can share a pitch and a slope. Within
            // each strip, reject a continuous stroke spanning most
            // of either row, as in the rule core test.
            const width = region.x1 - region.x0;
            for ([_]LineBody{ a, b }) |body| {
                if (4 * body.peak < 3 * width) continue;
                for (body.start..body.end) |dy| {
                    if (4 * rows[dy] < 3 * width) continue;
                    const pixels = region.bin.row(@intCast(region.y0 + dy))[region.x0..region.x1];
                    var runs = std.mem.tokenizeScalar(u8, pixels, 255);
                    while (runs.next()) |stroke| {
                        if (4 * stroke.len >= 3 * width) return .{};
                    }
                }
            }
            region.gaps.?[cut] = pair;
            return pair;
        }
    }
    return .{};
}

// With only one valley, confirm that both body centers track it
// independently. The two rows should occupy one pitch each.
fn pairPitch(parts: [3]LocalGap, h: usize, descending: bool) ?u32 {
    const mid = parts[1];
    const low = parts[if (descending) 0 else 2];
    const high = parts[if (descending) 2 else 0];
    if (low.bottom == 0 or high.bottom == 0) return null;
    if (!(low.top < mid.top and mid.top < high.top and low.bottom < mid.bottom and mid.bottom < high.bottom)) return null;
    const pitch = mid.bottom - mid.top;
    if (h * 2 < 3 * pitch or h * 2 > 5 * pitch) return null;
    for (parts) |part| {
        const d = part.bottom - part.top;
        if (4 * d < 3 * pitch or 4 * d > 5 * pitch) return null;
    }
    return pitch;
}

// A short closing line may occur in only one strip. Follow the last
// confirmed slope one pitch below it and measure columns with a body
// of ink beyond that boundary, excluding descenders from the row above.
fn closingLine(bin: Image.GrayImage, box: types.BBox, left: usize, right: usize, pitch: u32, opts: SegmentOptions, scratch: []u32) ?types.BBox {
    const drift = @as(i64, @intCast(right)) - @as(i64, @intCast(left));
    const third: i64 = box.w / 3;
    // A second unaccounted row would be clipped to the width of
    // the first. Project through the last row at the lower edge.
    const bottom = @max(left, right) + 2 * @as(usize, pitch) + @abs(drift) / 4;
    if (box.h > bottom) return null;
    const quarter = pitch / 4;
    if (quarter == 0) return null;
    var lo = box.w;
    var hi: u32 = 0;
    var supported: u32 = 0;
    for (0..box.w) |x| {
        const offset = @as(i64, @intCast(x)) - @divTrunc(third, 2);
        const boundary = @as(i64, @intCast(left)) + pitch + @divTrunc(offset * drift, 2 * third);
        // The central half pitch excludes the valleys and any
        // descenders extending slightly beyond the previous gap.
        const start = @max(0, boundary + quarter);
        const stop = @min(box.h, boundary + pitch - quarter);
        if (stop < start + quarter) continue;
        var ink: u32 = 0;
        for (@as(usize, @intCast(start))..@as(usize, @intCast(stop))) |dy| {
            if (bin.row(box.y + @as(u32, @intCast(dy)))[box.x + x] == 0) ink += 1;
            if (ink >= quarter) break;
        }
        if (ink < quarter) continue;
        supported += 1;
        lo = @min(lo, @as(u32, @intCast(x)));
        hi = @as(u32, @intCast(x)) + 1;
    }
    if (supported < opts.min_line_width or hi <= lo or (lo < third and hi > 2 * third)) return null;
    // Require a real valley in the shorter span, using the same
    // contrast and stroke-continuity checks as the paragraph splitter.
    const center = @as(i64, @intCast(left)) + pitch + @divTrunc((@as(i64, lo) + hi - third) * drift, 4 * third);
    if (center <= quarter or center + quarter >= box.h) return null;
    const mid: u32 = @intCast(center);
    const start = mid -| pitch;
    const end = @min(mid +| pitch, box.h);
    if (end - start > scratch.len) return null;
    const rows = scratch[0 .. end - start];
    for (rows, 0..) |*v, i| {
        v.* = 0;
        for (bin.row(box.y + start + @as(u32, @intCast(i)))[box.x + lo .. box.x + hi]) |px| v.* += @intFromBool(px == 0);
    }
    const a = LineBody{ .start = 0, .end = mid - start - quarter, .peak = std.mem.max(u32, rows[0 .. mid - start - quarter]) };
    const b = LineBody{ .start = mid - start + quarter, .end = rows.len, .peak = std.mem.max(u32, rows[mid - start + quarter ..]) };
    if (@min(a.peak, b.peak) < 2) return null;
    const cut = a.valley(b, rows, .{ .bin = bin, .x0 = box.x + lo, .x1 = box.x + hi, .y0 = box.y + start }) orelse return null;
    const y = start + @as(u32, @intCast(cut));
    if (box.h - y < opts.min_line_height) return null;
    // Leave a word space for detached punctuation. The normal ink
    // bounds pass will tighten these edges before padding.
    lo -|= pitch / 2;
    hi = @min(box.w, hi +| (pitch / 2));
    return .{ .x = box.x + lo, .w = hi - lo, .y = box.y + y, .h = box.h - y };
}

fn projectStrip(bin: Image.GrayImage, x: u32, y: u32, width: u32, opts: SegmentOptions, local: []u32, part: []LocalGap, clipped_ends: bool) LocalGap {
    @memset(part, .{});
    for (local, 0..) |*v, dy| {
        const row = bin.row(y + @as(u32, @intCast(dy)));
        v.* = @intCast(std.mem.countScalar(u8, row[x..][0..width], 0));
    }
    var region = ProjectionRegion{ .bin = bin, .x0 = x, .x1 = x + width, .y0 = y, .gaps = part };
    const threshold = @max(2, width / 110);
    const pair = separateLineBodies(local, threshold, opts.min_line_height, region);
    // Preserve a confirmed paragraph, including short closing lines.
    // Only an isolated pair lacks a pitch. Its projection is still
    // intact because the single tentative gap did not cut any rows.
    if (!clipped_ends or pair.bottom == 0) return pair;
    @memset(part, .{});
    region.clipped_ends = true;
    return separateLineBodies(local, threshold, opts.min_line_height, region);
}

fn projectStrips(bin: Image.GrayImage, box: types.BBox, opts: SegmentOptions, local: []u32, storage: []LocalGap, pairs: *[3]LocalGap) bool {
    const h = local.len;
    const third = box.w / 3;
    // Start in the middle. Most boxes contain one line and need
    // neither side projection.
    for ([_]u32{ 1, 0, 2 }) |i| {
        const x = box.x + i * third;
        const part = storage[i * h ..][0..h];
        // Only the center strip can establish a paragraph pitch.
        const paragraph = i != 1 and pairs[1].bottom == 0;
        pairs[i] = projectStrip(bin, x, box.y, third, opts, local, part, paragraph);
        if (LocalGap.first(part) == null) return false;
    }
    return true;
}

// Estimate the fitting span from groups of strokes. A detached upright
// may belong to a line but cannot establish the extent of both rows.
fn fittingInset(bin: Image.GrayImage, box: types.BBox, pitch: u32, comptime reverse: bool) u32 {
    const minimum = @max(1, pitch / 4);
    var start: u32 = box.w / 3;
    var last: u32 = 0;
    var group: InkSpan = .{};
    var offset: u32 = 0;
    while (offset < box.w / 3) : (offset += 1) {
        const x = if (reverse) box.x + box.w - 1 - offset else box.x + offset;
        var column: InkSpan = .{};
        var ink: u32 = 0;
        for (box.y..box.y + box.h) |row| {
            const y: u32 = @intCast(row);
            if (bin.at(x, y) != 0) continue;
            ink += 1;
            column.include(.{ .top = y, .bottom = y + 1 });
        }
        if (ink < minimum) continue;
        if (offset - last > pitch) group = .{};
        if (group.bottom == 0) start = offset;
        last = offset;
        group.include(column);
        if (group.height() > pitch) return start;
    }
    // A group at the cut may continue into the middle strip.
    return if (offset - last <= pitch) start else offset;
}

fn stripBoundary(a: std.mem.Allocator, span: types.BBox, top: f32, bottom: f32, rise: f32) ![]Point {
    const left: f32 = @floatFromInt(span.x);
    const right: f32 = @floatFromInt(span.x + span.w);
    return a.dupe(Point, &.{
        .{ .x = left, .y = top - rise },
        .{ .x = right, .y = top + rise },
        .{ .x = right, .y = bottom + rise },
        .{ .x = left, .y = bottom - rise },
    });
}

// A short ending may share a horizontal band with the low end of
// the preceding line. Borrow one adjacent row to measure the slope
// and pitch, without moving its already established boundary.
fn trailingRow(bin: Image.GrayImage, prev: types.BBox, box: types.BBox, opts: SegmentOptions, rows: []u32, gaps: []LocalGap) ?struct {
    line: types.BBox,
    top: u32,
    pitch: u32,
    rise: f32,
} {
    if (prev.h < opts.min_line_height or box.h < prev.h + prev.h / 2 or box.h > prev.h * 2) return null;
    const offset = box.y -| prev.y;
    if (offset < prev.h or offset - prev.h > prev.h / 4) return null;
    if (@abs(@as(i64, box.x) - prev.x) > prev.h or @abs(@as(i64, box.x + box.w) - (prev.x + prev.w)) > prev.h) return null;
    var region = box;
    region.y = prev.y;
    region.h += offset;
    const third = box.w / 3;
    var pairs: [3]LocalGap = undefined;
    var cuts: [3]u32 = undefined;
    for ([_]u32{ 1, 0, 2 }) |i| {
        const part = gaps[0..region.h];
        _ = projectStrip(bin, box.x + i * third, prev.y, third, opts, rows[0..region.h], part, false);
        cuts[i] = @intCast(LocalGap.first(part) orelse return null);
        // A wide ending may itself register in this strip. The
        // first valley still measures the two full-width rows.
        pairs[i] = part[cuts[i]];
    }
    const mid = cuts[1];
    if (mid <= @min(cuts[0], cuts[2]) or mid >= @max(cuts[0], cuts[2])) return null;
    const end = mid + (pairs[1].bottom - pairs[1].top);
    const pitch = pairPitch(pairs, end, cuts[0] < cuts[2]) orelse return null;
    if (@abs(@as(i64, mid) - offset) > pitch / 4 or end >= region.h) return null;
    const tail = closingLine(bin, region, cuts[0], cuts[2], pitch, opts, rows) orelse return null;
    const slope = (@as(f32, @floatFromInt(cuts[2])) - @as(f32, @floatFromInt(cuts[0]))) / @as(f32, @floatFromInt(2 * third));
    return .{ .line = tail, .top = prev.y + mid, .pitch = pitch, .rise = slope * @as(f32, @floatFromInt(box.w)) * 0.5 };
}

// A sloping paragraph can have no horizontal valley at all. Search
// residual bands after conventional splits so local evidence cannot
// move an existing boundary or change the median used to split stacks.
fn separateSlopingLines(a: std.mem.Allocator, bin: Image.GrayImage, opts: SegmentOptions, lines: *std.ArrayList(types.TextLine)) !void {
    const minimum = 3 * @as(usize, opts.min_line_height) + 2;
    var max_h: usize = 0;
    for (lines.items) |line| max_h = @max(max_h, line.bbox.h);
    if (max_h < minimum) return;
    // A closing line may borrow up to one band of preceding context.
    const projection = try a.alloc(u32, 2 * max_h);
    defer a.free(projection);
    const gaps = try a.alloc(LocalGap, 3 * max_h);
    defer a.free(gaps);
    var index = lines.items.len;
    while (index > 0) {
        index -= 1;
        const box = lines.items[index].bbox;
        const h: usize = box.h;
        if (h < minimum or box.w / 3 < @max(1, opts.min_line_width)) continue;
        var pairs: [3]LocalGap = @splat(.{});
        const storage = gaps[0 .. 3 * h];
        const local = projection[0..h];
        var span = box;
        if (!projectStrips(bin, span, opts, local, storage, &pairs)) {
            const ending = if (index > 0) trailingRow(bin, lines.items[index - 1].bbox, box, opts, projection, gaps) else null;
            if (ending) |tail| {
                try lines.insert(a, index + 1, .{ .id = 0, .bbox = tail.line, .direction = opts.direction });
                lines.items[index].bbox.h = tail.top + tail.pitch - box.y;
                lines.items[index].boundary = try stripBoundary(a, box, @floatFromInt(tail.top), @floatFromInt(tail.top + tail.pitch), tail.rise);
                continue;
            }
            // The middle strip can show two lines while an outer
            // strip mostly covers the margin. Repartition the supported
            // span at the measured pitch. Keep the full ink search box.
            if (pairs[1].bottom == 0) continue;
            const pitch = pairs[1].bottom - pairs[1].top;
            span.x += fittingInset(bin, box, pitch, false);
            span.w -= span.x - box.x + fittingInset(bin, box, pitch, true);
            if (box.w - span.w < pitch or span.w / 3 < @max(1, opts.min_line_width)) continue;
            if (!projectStrips(bin, span, opts, local, storage, &pairs) or pairs[1].bottom == 0) continue;
        }
        const third = span.w / 3;
        {
            // Two gaps establish a pitch. Both must progress across
            // the page in the same direction, unlike a thickening stem.
            var count: usize = 0;
            var descending = false;
            var displacement: f32 = 0;
            var last_left: usize = 0;
            var last_right: usize = 0;
            for (storage[h .. 2 * h], 0..) |gap, dy| {
                if (gap.bottom == 0) continue;
                const left = LocalGap.first(storage[gap.top..gap.bottom]) orelse continue;
                const right = LocalGap.first(storage[2 * h + gap.top .. 2 * h + gap.bottom]) orelse continue;
                const mid = dy - gap.top;
                if (mid <= @min(left, right) or mid >= @max(left, right)) continue;
                if (count > 0 and descending != (left < right)) {
                    count = 0;
                    break;
                }
                descending = left < right;
                displacement += @as(f32, @floatFromInt(right)) - @as(f32, @floatFromInt(left));
                last_left = gap.top + left;
                last_right = gap.top + right;
                local[count] = @intCast(dy);
                count += 1;
            }
            if (count == 0) continue;
            const pair = count == 1;
            const pitch = if (pair)
                pairPitch(pairs, h, descending) orelse continue
            else
                local[count - 1] - local[count - 2];
            // The centers of the outer strips are two thirds of a
            // paragraph width apart. Fit one slope to all accepted gaps.
            const slope = displacement / @as(f32, @floatFromInt(2 * third * count));
            const next = local[count - 1] +| pitch;
            const closing = if (!pair and next < h) closingLine(bin, box, last_left, last_right, pitch, opts, local[count..]) else null;
            if (closing != null) {
                local[count] = next;
                count += 1;
            }
            const children = try lines.addManyAt(a, index + 1, count);
            lines.items[index].bbox.h = local[0];
            for (children, 0..) |*line, i| {
                const end = if (i + 1 < count) local[i + 1] else box.h;
                line.* = .{ .id = 0, .bbox = .{ .x = box.x, .y = box.y + local[i], .w = box.w, .h = end - local[i] }, .direction = opts.direction };
            }
            if (closing) |tail| children[children.len - 1].bbox = tail;
            const run = lines.items[index..][0 .. count + 1];
            const rise = slope * @as(f32, @floatFromInt(span.w)) * 0.5;
            for (run, 0..) |*line, i| {
                if (closing != null and i == count) break;
                const b = line.bbox;
                // Previous horizontal cuts can clip the outer corners.
                // Restore a pitch only if the fitted edge would enter
                // the central half of the measured line body.
                var top: f32 = @floatFromInt(b.y);
                var bottom: f32 = @floatFromInt(b.y + b.h);
                if (i == 0) {
                    top += @abs(rise);
                    const first_pitch = if (pair) pitch else local[1] - local[0];
                    const center = box.y + storage[h + local[0]].top;
                    if (pair or top + @as(f32, @floatFromInt(first_pitch / 4)) > @as(f32, @floatFromInt(center)))
                        top = bottom - @as(f32, @floatFromInt(first_pitch));
                }
                if (i == count) {
                    bottom -= @abs(rise);
                    const center = box.y + storage[h + local[count - 1]].bottom;
                    if (pair or bottom < @as(f32, @floatFromInt(center + pitch / 4)))
                        bottom = top + @as(f32, @floatFromInt(pitch));
                }
                if (bottom - top < @as(f32, @floatFromInt(opts.min_line_height))) continue;
                line.boundary = try stripBoundary(a, span, top, bottom, rise);
            }
        }
    }
}

// A woodcut can have many projection valleys, just like a paragraph.
// Test whether one connected drawing spans the valleys. Flood only
// components crossing the middle row, storing one bit per candidate
// pixel and keeping only pending horizontal spans on the stack.
const DrawingEvidence = enum { none, fragment, dominant };
const DrawingFlood = struct {
    const Run = struct { y: u32, left: u32, right: u32 };
    bin: Image.GrayImage,
    x0: u32,
    y0: u32,
    width: u32,
    height: u32,
    seen: std.bit_set.Dynamic,
    stack: std.ArrayList(Run) = .empty,

    fn rowAt(self: *const DrawingFlood, y: u32) []const u8 {
        return self.bin.row(self.y0 + y)[self.x0..][0..self.width];
    }

    fn scan(self: *DrawingFlood, a: std.mem.Allocator, y: u32, left: u32, right: u32) !void {
        const row = self.rowAt(y);
        const offset = @as(usize, y) * self.width;
        var x = left;
        while (x < right) {
            if (row[x] != 0 or self.seen.isSet(offset + x)) {
                x += 1;
                continue;
            }
            // A run is always marked in full when it is first reached.
            var l = x;
            while (l > 0 and row[l - 1] == 0) l -= 1;
            while (x < self.width and row[x] == 0) x += 1;
            self.seen.setRangeValue(.{ .start = offset + l, .end = offset + x }, true);
            try self.stack.append(a, .{ .y = y, .left = l, .right = x });
        }
    }

    fn component(self: *DrawingFlood, a: std.mem.Allocator, total: u64) !DrawingEvidence {
        var left = self.width;
        var right: u32 = 0;
        var top = self.height;
        var bottom: u32 = 0;
        var area: u64 = 0;
        var turns: usize = 0;
        while (self.stack.pop()) |run| {
            const y = run.y;
            const l = run.left;
            const r = run.right;
            area += r - l;
            top = @min(top, y);
            bottom = @max(bottom, y + 1);
            left = @min(left, l);
            right = @max(right, r);
            // A run endpoint continuing straight down from the previous
            // scanline adds no turn. Frames and grids have long straight edges.
            if (y > 0) {
                const row = self.rowAt(y - 1);
                if (l > 0 and row[l - 1] == row[l]) turns += 1;
                if (r < self.width and row[r - 1] == row[r]) turns += 1;
            }
            for ([_]u32{ y -% 1, y + 1 }) |ny| {
                if (ny < self.height) try self.scan(a, ny, l -| 1, @min(r + 1, self.width));
            }
        }
        const width = right - left;
        const height = bottom - top;
        if (turns <= 2 * (width + height)) return .none;
        if (height * 8 >= 7 * self.height and width * 3 >= @max(self.height, self.width) and area * 3 >= total * 2) return .dominant;
        if (height * 3 >= self.height and width * 3 >= self.height) return .fragment;
        return .none;
    }
};

fn drawingEvidence(a: std.mem.Allocator, bin: Image.GrayImage, x0: u32, y0: u32, w: u32, h: u32, total: u64) !DrawingEvidence {
    var result: DrawingEvidence = .none;
    var flood = DrawingFlood{ .bin = bin, .x0 = x0, .y0 = y0, .width = w, .height = h, .seen = try std.bit_set.Dynamic.initEmpty(a, @as(usize, w) * h) };
    defer flood.seen.deinit(a);
    defer flood.stack.deinit(a);
    for (0..w) |x| {
        try flood.scan(a, h / 2, @intCast(x), @intCast(x + 1));
        if (flood.stack.items.len == 0) continue;
        switch (try flood.component(a, total)) {
            .dominant => return .dominant,
            .fragment => result = .fragment,
            .none => {},
        }
    }
    return result;
}

// Broken hatching can leave many disconnected islands. Only try
// closing these gaps when a detailed stroke already spans a third
// of the band. Pool to one cell per mean horizontal ink run, then require
// the same dominant complex component as on the original mask.
fn isIllustration(a: std.mem.Allocator, bin: Image.GrayImage, x0: u32, y0: u32, w: u32, h: u32, total: u64) !bool {
    switch (try drawingEvidence(a, bin, x0, y0, w, h, total)) {
        .dominant => return true,
        .none => return false,
        .fragment => {},
    }
    // A drop capital or marginal figure may bridge every gap on
    // one side. Protect a projection valley on either side. Compare
    // with mean interior ink since a single horizontal stroke can
    // supply a full-width peak even inside a drawing.
    var runs: u64 = 0;
    for ([_]u32{ 0, w / 2 }, [_]u32{ w / 2, w }) |left, right| {
        var sum: u64 = 0;
        var valley: u32 = w;
        for (0..h) |dy| {
            var was_ink = false;
            var count: u32 = 0;
            for (bin.row(y0 + @as(u32, @intCast(dy)))[x0 + left .. x0 + right]) |px| {
                const ink = px == 0;
                count += @intFromBool(ink);
                runs += @intFromBool(ink and !was_ink);
                was_ink = ink;
            }
            if (dy >= h / 4 and dy < h - h / 4) {
                sum += count;
                valley = @min(valley, count);
            }
        }
        if (@as(u64, valley) * 3 * (h - 2 * (h / 4)) <= sum) return false;
    }
    const cell: u32 = @intCast((total + runs / 2) / runs);
    if (cell < 2) return false;
    var pooled = try Image.GrayImage.initFill(a, (w + cell - 1) / cell, (h + cell - 1) / cell, 255);
    defer pooled.deinit(a);
    var active: u64 = 0;
    for (0..pooled.height) |dy| {
        const y: u32 = @as(u32, @intCast(dy)) * cell;
        for (pooled.rowMut(@intCast(dy)), 0..) |*px, dx| {
            const x: u32 = @as(u32, @intCast(dx)) * cell;
            for (y..@min(y + cell, h)) |row| {
                if (std.mem.findScalar(u8, bin.row(y0 + @as(u32, @intCast(row)))[x0 + x .. x0 + @min(x + cell, w)], 0) != null) {
                    px.* = 0;
                    active += 1;
                    break;
                }
            }
        }
    }
    return try drawingEvidence(a, pooled, 0, 0, pooled.width, pooled.height, active) == .dominant;
}

fn findDrawings(a: std.mem.Allocator, region: ProjectionRegion, rows: []const u32, min_ink: u32, min_height: u32, drawings: *std.ArrayList(types.BBox)) !void {
    const width = region.x1 - region.x0;
    // Skip line-sized bands. Wide, shallow engravings and tall plates
    // share the same connectivity test.
    const minimum = @as(usize, min_height) * 16;
    if (rows.len < minimum) return;
    var i: usize = 0;
    while (i < rows.len) {
        if (rows[i] < min_ink) {
            i += 1;
            continue;
        }
        const start = i;
        var total: u64 = 0;
        while (i < rows.len and rows[i] >= min_ink) : (i += 1) {
            total += rows[i];
        }
        const h = i - start;
        if (h < minimum) continue;
        if (try isIllustration(a, region.bin, region.x0, @intCast(region.y0 + start), width, @intCast(h), total)) {
            try drawings.append(a, .{ .x = region.x0, .w = width, .y = @intCast(region.y0 + start), .h = @intCast(h) });
        }
    }
}

fn extractHorizontalProjectionLines(
    allocator: std.mem.Allocator,
    bin: Image.GrayImage,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
    opts: SegmentOptions,
    result: ProjectionOutput,
) !void {
    const out = result.lines;
    const h = y1 - y0;
    const row_ink = try allocator.alloc(u32, h);
    defer allocator.free(row_ink);
    for (0..h) |dy| {
        const srow = bin.row(y0 + @as(u32, @intCast(dy)));
        const cnt: u32 = @intCast(std.mem.countScalar(u8, srow[x0..x1], 0));
        row_ink[dy] = cnt;
    }

    const min_ink: u32 = @max(2, (x1 - x0) / 110);
    const region = ProjectionRegion{ .bin = bin, .x0 = x0, .x1 = x1, .y0 = y0 };
    if (result.drawings) |d| try findDrawings(allocator, region, row_ink, min_ink, opts.min_line_height, d);
    _ = separateLineBodies(row_ink, min_ink, opts.min_line_height, region);
    const initial = out.items.len;
    var dy: u32 = 0;
    while (dy < h) {
        if (row_ink[dy] < min_ink) {
            dy += 1;
            continue;
        }
        const start = dy;
        var total_ink: u64 = 0;
        while (true) {
            const body = dy;
            while (dy < h and row_ink[dy] >= min_ink) : (dy += 1) total_ink += row_ink[dy];
            const next = region.continuation(row_ink, body, dy, min_ink, opts.min_line_height) orelse break;
            for (row_ink[dy..next]) |count| total_ink += count;
            dy = next;
        }
        const before = out.items.len;
        try appendTightLine(allocator, bin, x0, x1, y0 + start, y0 + dy, total_ink, opts, out);
        // A sparse bridge may already have separated the projections,
        // leaving both tips in the gap. Test the joint band only if no
        // row is blank and the bodies could be staggered.
        if (out.items.len == before or before == initial) continue;
        const upper = &out.items[before - 1].bbox;
        const lower = &out.items[before].bbox;
        const gap = upper.y + upper.h;
        if (gap >= lower.y or std.mem.indexOfScalar(u32, row_ink[gap - y0 .. lower.y - y0], 0) != null) continue;
        // The projected heights omit the tips. Estimate line pitch
        // from the two centers before recovering their common gap.
        const height = (lower.y + lower.h / 2) - (upper.y + upper.h / 2);
        if (lower.y - gap >= @min(upper.h, lower.h) or height < 4) continue;
        if (staggeredPair(bin, .{ .x = x0, .w = x1 - x0, .y = upper.y, .h = lower.y + lower.h - upper.y }, height)) |pair| {
            if (@min(pair[0].h, pair[1].h) < opts.min_line_height or @min(pair[0].w, pair[1].w) < opts.min_line_width) continue;
            upper.* = pair[0];
            lower.* = pair[1];
        }
    }
}

const InitialGutter = struct { first: usize, end: usize, cut: u32 };

const Initial = struct {
    box: types.BBox,
    count: usize,
    cut: u32,
};

// Search past isolated dust without crossing a marginal label. A
// whole column of ink or a stroke supported over a quarter of the
// local line pitch is already too much to ignore.
fn initialSpan(columns: []const u32, height: u32, pitch: u32) ?struct { start: u32, stop: u32 } {
    var x: u32 = 0;
    var skipped: u64 = 0;
    while (x < columns.len) {
        while (x < columns.len and columns[x] == 0) x += 1;
        const start = x;
        var peak: u32 = 0;
        while (x < columns.len and columns[x] != 0) : (x += 1) {
            peak = @max(peak, columns[x]);
            skipped += columns[x];
        }
        if (x == columns.len) return null;
        if (x - start >= height / 2) return .{ .start = start, .stop = x };
        if (skipped >= height or 4 * @max(x - start, peak) >= pitch) return null;
    }
    return null;
}

// A drop capital fills the valleys between several lines. Look for
// uninterrupted ink in both projections on the leading side of a
// vertical gutter, then confirm independent rows on the other side.
fn findInitial(a: std.mem.Allocator, bin: Image.GrayImage, group: []const types.TextLine, columns: []u32, left: u32, right: u32) !?Initial {
    const first = group[0].bbox;
    const mid = left + (right - left) / 2;
    @memset(columns[left..mid], 0);
    var y = first.y;
    var result: ?Initial = null;
    for (group, 1..) |line, n| {
        // A fitted polygon ends the eligible prefix. Preserve any
        // initial already confirmed above it.
        if (line.boundary != null) break;
        const stop = line.bbox.y + line.bbox.h;
        const h = stop - first.y;
        if (h / 2 >= mid - left) break;
        while (y < stop) : (y += 1) {
            for (columns[left..mid], bin.row(y)[left..mid]) |*occupied, pixel| occupied.* += @intFromBool(pixel == 0);
        }
        if (n < 3) continue;
        const span = initialSpan(columns[left..mid], h, h / @as(u32, @intCast(n))) orelse continue;
        const begin = left + span.start;
        const x = left + span.stop;
        const w = x - begin;
        if (w > 2 * h) continue;
        var total: u64 = 0;
        var ended = false;
        for (first.y..stop) |row| {
            const ink = std.mem.countScalar(u8, bin.row(@intCast(row))[begin..x], 0);
            if (ink == 0) ended = true;
            if (ended and ink >= @max(2, w / 110)) break;
            total += ink;
        } else {
            if (try drawingEvidence(a, bin, begin, first.y, w, h, total) != .dominant) continue;
            var gap_end = x;
            while (gap_end < mid and columns[gap_end] == 0) gap_end += 1;
            result = .{ .box = .{ .x = begin, .w = w, .y = first.y, .h = h }, .count = n, .cut = x + (gap_end - x) / 2 };
        }
    }
    return result;
}

// A touching leading glyph in each line can move the first blank
// column past those glyphs. Reject a cut whose inner edge follows
// the text rows and leaves all their intervening gaps empty.
fn followsRows(bin: Image.GrayImage, x: u32, rows: []const types.TextLine) bool {
    var bottom = rows[0].bbox.y;
    var gaps: usize = 0;
    for (rows) |row| {
        const b = row.bbox;
        if (bottom < b.y) {
            for (bottom..b.y) |y| if (bin.row(@intCast(y))[x] == 0) return false;
            gaps += 1;
        }
        bottom = b.y + b.h;
        for (b.y..bottom) |y| {
            if (bin.row(@intCast(y))[x] == 0) break;
        } else return false;
    }
    return gaps >= 2;
}

fn separateInitials(a: std.mem.Allocator, bin: Image.GrayImage, opts: SegmentOptions, lines: *std.ArrayList(types.TextLine), gutters: *std.ArrayList(InitialGutter)) !void {
    if (opts.direction != .horizontal_lr or lines.items.len < 3) return;
    var columns: std.ArrayList(u32) = .empty;
    defer columns.deinit(a);
    var i: usize = 0;
    while (i + 2 < lines.items.len) {
        const first = lines.items[i].bbox;
        var end = i + 1;
        var bottom = first.y + first.h;
        var left = first.x;
        var right = first.x + first.w;
        while (end < lines.items.len) : (end += 1) {
            const b = lines.items[end].bbox;
            if (b.y < bottom or b.y > bottom + 1 or b.x >= right or b.x + b.w <= left) break;
            left = @min(left, b.x);
            right = @max(right, b.x + b.w);
            bottom = b.y + b.h;
        }
        const start = i;
        i = end;
        if (end - start < 3) continue;
        try columns.resize(a, bin.width);
        const initial = try findInitial(a, bin, lines.items[start..end], columns.items, left, right) orelse continue;
        const cap = initial.box;
        const count = initial.count;
        if (cap.w < opts.min_line_width) continue;
        const x = cap.x + cap.w;
        var body_end = x;
        for (lines.items[start..][0..count]) |line| body_end = @max(body_end, line.bbox.x + line.bbox.w);
        if (body_end == x) continue;
        var replacement: std.ArrayList(types.TextLine) = .empty;
        defer replacement.deinit(a);
        try replacement.append(a, .{ .bbox = cap, .direction = opts.direction, .id = 0 });
        // Project again without the initial. If fewer rows survive,
        // keep the existing vertical cuts and remove only the initial.
        try extractHorizontalProjectionLines(a, bin, x, body_end, cap.y, cap.y + cap.h, opts, .{ .lines = &replacement });
        if (replacement.items.len <= count) {
            replacement.shrinkRetainingCapacity(1);
            for (lines.items[start..][0..count]) |old| {
                const b = old.bbox;
                const stop = b.x + b.w;
                if (stop <= x) continue;
                var ink: usize = 0;
                for (b.y..b.y + b.h) |y| ink += std.mem.countScalar(u8, bin.row(@intCast(y))[x..stop], 0);
                if (ink != 0) try appendTightLine(a, bin, x, stop, b.y, b.y + b.h, ink, opts, &replacement);
            }
        }
        if (replacement.items.len < 4 or followsRows(bin, x - 1, replacement.items[1..])) continue;
        try gutters.append(a, .{ .first = start, .end = start + replacement.items.len, .cut = initial.cut });
        try lines.replaceRange(a, start, count, replacement.items);
        i = end - count + replacement.items.len;
    }
}

fn appendTightLine(
    allocator: std.mem.Allocator,
    bin: Image.GrayImage,
    x0: u32,
    x1: u32,
    ly0: u32,
    ly1: u32,
    total_ink: u64,
    opts: SegmentOptions,
    out: *std.ArrayList(types.TextLine),
) !void {
    if (ly1 <= ly0 or (ly1 - ly0) < opts.min_line_height) return;
    var min_x: u32 = x1;
    var max_x: u32 = x0;
    for (ly0..ly1) |y| {
        const row = bin.row(@intCast(y));
        // Only ink outside the current bounds can widen the line.
        if (std.mem.findScalar(u8, row[x0..min_x], 0)) |left| min_x = x0 + @as(u32, @intCast(left));
        if (std.mem.findScalarLast(u8, row[max_x..x1], 0)) |right| max_x += @intCast(right);
        if (min_x == x0 and max_x + 1 == x1) break;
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

const InkSpan = struct {
    top: u32 = std.math.maxInt(u32),
    bottom: u32 = 0, // exclusive

    fn include(self: *InkSpan, other: InkSpan) void {
        self.top = @min(self.top, other.top);
        self.bottom = @max(self.bottom, other.bottom);
    }

    fn height(self: InkSpan) u32 {
        return self.bottom -| self.top;
    }
};

// A dashed rule can survive continuous run removal. Look for repeated
// long strokes separated by narrow gaps. Edge dashes may be clipped, so
// measure the pitch and thickness on complete interior strokes only.
fn dashedRule(columns: []const InkSpan, height: usize) bool {
    return dashPattern(columns, height, false) or dashPattern(columns, height, true);
}

fn dashPattern(columns: []const InkSpan, height: usize, comptime bridge: bool) bool {
    var x: usize = 0;
    var previous: usize = 0;
    var count: usize = 0;
    var shortest: usize = columns.len;
    var longest: usize = 0;
    while (x < columns.len) {
        const start = x;
        var thickness: usize = 0;
        var ink: usize = 0;
        var solid: usize = 0;
        var elongated = false;
        while (x < columns.len) : (x += 1) {
            if (columns[x].bottom == 0) {
                // Thresholding can split a worn dash. Bridge one missing
                // column only where both ends still overlap vertically.
                // The gap itself contributes no evidence of elongation.
                if (!bridge or x == start or x + 1 == columns.len or columns[x + 1].bottom == 0 or
                    !touches(columns[x - 1], columns[x + 1])) break;
                solid = 0;
                continue;
            }
            thickness = @max(thickness, columns[x].height());
            ink += 1;
            solid += 1;
            elongated = elongated or solid > height;
        }
        if (x == columns.len) break;
        if (start != 0) {
            // Bridged groups of dots must still contain an elongated stroke.
            if (!elongated or ink < 2 * height or thickness * 2 < height) return false;
            if (count > 0) {
                const pitch = start - previous;
                shortest = @min(shortest, pitch);
                longest = @max(longest, pitch);
            }
            previous = start;
            count += 1;
        }
        const gap = x;
        while (x < columns.len and columns[x].bottom == 0) x += 1;
        if (x - gap > height) return false;
    }
    return count >= 3 and longest - shortest <= height;
}

// A tilted or worn rule can miss row-wise run removal. Across a break
// require the two ends to touch in projection, just as for adjacent
// columns. Only bridge gaps between long strokes, never a row of dots.
fn continuousRule(columns: []const InkSpan, height: usize) bool {
    const max_thickness = @max(6, columns.len / 80);
    var previous: InkSpan = .{};
    var end: usize = 0;
    var support: usize = 0;
    var x: usize = 0;
    while (x < columns.len) {
        if (columns[x].bottom == 0) {
            x += 1;
            continue;
        }
        const start = x;
        var run: InkSpan = .{};
        while (x < columns.len and columns[x].bottom != 0) : (x += 1) {
            const span = columns[x];
            if (span.height() > max_thickness) return false;
            if (x > start and !touches(columns[x - 1], span)) return false;
            run.include(span);
        }
        const width = x - start;
        // A marginal fleck may survive trimming when taller than the
        // padding. It contributes no evidence for the stroke.
        if ((start == 0 or x == columns.len) and width <= height / 4 and run.height() <= height / 2) continue;
        if (end != 0 and (start - end > height or !touches(previous, columns[start]))) return false;
        end = x;
        previous = columns[end - 1];
        // Dropouts may divide a small part of the rule into short
        // fragments. Check their alignment, but count only long strokes
        // toward coverage so a dotted leader cannot qualify.
        if (width >= 4 * height) support += width;
    }
    return support >= columns.len - columns.len / 10;
}

fn touches(a: InkSpan, b: InkSpan) bool {
    return a.top <= b.bottom and b.top <= a.bottom;
}

// Row-wise erasure can split a long, slightly curved stroke into
// many fragments. Require the whole band to fit within two stroke
// widths and at least one connected run with the aspect of a rule.
// This excludes short leaders and any tall adjoining glyph.
fn fragmentedRule(columns: []const InkSpan, height: usize) bool {
    const thickness = columns.len / 80;
    if (height > 2 * thickness) return false;
    var blank: usize = 0;
    var occupied: usize = 0;
    var longest: usize = 0;
    var run: usize = 0;
    var stroke: InkSpan = .{};
    var separated = false;
    var supported = false;
    for (columns, 0..) |span, x| {
        if (span.bottom == 0) {
            blank += 1;
            run = 0;
            continue;
        }
        if (span.height() > thickness) return false;
        if (blank > 2 * height) {
            // Across a wide gap either side could be a short label.
            // Require an independently elongated stroke in each field.
            if (!supported) return false;
            separated = true;
            supported = false;
        }
        blank = 0;
        occupied += 1;
        if (run == 0 or !touches(columns[x - 1], span)) {
            run = 0;
            stroke = .{};
        }
        run += 1;
        stroke.include(span);
        longest = @max(longest, run);
        const end_of_run = x + 1 == columns.len or !touches(span, columns[x + 1]);
        if (end_of_run and run >= 4 * height and run >= 20 * stroke.height()) supported = true;
    }
    if (occupied * 4 < columns.len * 3) return false;
    return if (separated) supported else longest >= 20 * height;
}

// Uneven pressure makes a printed rule thicker than its thin ends.
// Measure actual ink across the band, not just the vertical extent of
// each column. Require a shared horizontal core through the dropouts.
fn hasRuleCore(bin: Image.GrayImage, b: types.BBox) bool {
    if (b.w < @max(80, bin.width / 4) or b.h > b.w / 40) return false;
    for (b.y..b.y + b.h) |y| {
        const pixels = bin.row(@intCast(y))[b.x..][0..b.w];
        if (std.mem.countScalar(u8, pixels, 0) < b.w - b.w / 10) continue;
        var support: usize = 0;
        var runs = std.mem.tokenizeScalar(u8, pixels, 255);
        while (runs.next()) |stroke| {
            if (stroke.len >= 4 * b.h) support += stroke.len;
        }
        if (support * 4 >= 3 * b.w) return true;
    }
    return false;
}

fn isRuleBand(columns: []const InkSpan, page_width: u32, height: u32) bool {
    if (columns.len < @max(80, page_width / 4) or height > columns.len / 20) return false;
    return continuousRule(columns, height) or dashedRule(columns, height) or fragmentedRule(columns, height);
}

// A dash or upright has support on at least one axis. For narrow
// marks, scattered specks must not add up to a vertical stroke.
fn strokeSupport(bin: Image.GrayImage, start: u32, end: u32, group: InkSpan, cols: u32, h: u32) u32 {
    if (cols > h / 4 or group.height() <= cols) return cols;
    var longest = cols;
    var run: u32 = 0;
    for (group.top..group.bottom) |y| {
        if (std.mem.indexOfScalar(u8, bin.row(@intCast(y))[start..end], 0) == null) {
            run = 0;
            continue;
        }
        run += 1;
        longest = @max(longest, run);
        if (longest > h / 4) break;
    }
    return longest;
}

// A cropped line above or below the main line can leave just the
// tips of several letters. Require every separate ink run to meet
// the cut edge. Preserve a lone mark or any intact interior run.
fn cutThroughRuns(columns: []const InkSpan, edge: u32) bool {
    var runs: usize = 0;
    var x: usize = 0;
    while (x < columns.len) {
        if (columns[x].bottom == 0) {
            x += 1;
            continue;
        }
        var cut = false;
        while (x < columns.len and columns[x].bottom != 0) : (x += 1) {
            cut = cut or (columns[x].top <= edge and edge < columns[x].bottom);
        }
        if (!cut) return false;
        runs += 1;
    }
    return runs > 1;
}

fn containsBox(outer: types.BBox, inner: types.BBox) bool {
    return inner.x >= outer.x and inner.x + inner.w <= outer.x + outer.w and
        inner.y >= outer.y and inner.y + inner.h <= outer.y + outer.h;
}

const max_line_padding_y = 12;

fn linePaddingY(height: u32) u32 {
    return @min(max_line_padding_y, height / 4);
}

// Exact inverse for an unclipped crop. Ink height 4q+r (0 <= r < 4)
// becomes 6q+r after padding, with the same lower and upper limits.
fn paddedMarginY(height: u32, minimum: u32) u32 {
    return @max(minimum, @min(max_line_padding_y, height / 6));
}

// Check short, wide bands against the ink level of the surrounding
// type. Show-through may cross the local threshold at many isolated
// points without producing a line in the stronger foreground.
fn suppressInterlineNoise(a: std.mem.Allocator, src: Image.GrayImage, bin: Image.GrayImage, lines: *std.ArrayList(types.TextLine)) !void {
    if (lines.items.len < 3) return;
    const heights = try a.alloc(u32, lines.items.len);
    defer a.free(heights);
    for (lines.items, heights) |line, *height| height.* = line.bbox.h;
    std.mem.sort(u32, heights, {}, std.sort.asc(u32));
    const typical = heights[heights.len / 2];
    if (heights[0] * 2 > typical) return;
    var kept: usize = 0;
    // Leave a gap between candidate and body sizes. A small heading
    // between paragraphs should neither be discarded nor set the ink level.
    const body_height = typical * 2 / 3;
    var prev: ?types.BBox = null;
    var next: usize = 0;
    for (lines.items, 0..) |line, i| {
        const b = line.bbox;
        if (b.h >= body_height) {
            prev = b;
        } else if (b.h <= typical / 2 and prev != null and b.w >= 4 * typical) {
            if (next <= i) {
                next = i + 1;
                while (next < lines.items.len and lines.items[next].bbox.h < body_height) next += 1;
            }
            if (next < lines.items.len and weakInterline(src, bin, b, prev.?, lines.items[next].bbox)) {
                line.deinit(a);
                continue;
            }
        }
        lines.items[kept] = line;
        kept += 1;
    }
    lines.shrinkRetainingCapacity(kept);
}

fn weakInterline(src: Image.GrayImage, bin: Image.GrayImage, b: types.BBox, above: types.BBox, below: types.BBox) bool {
    if (above.y + above.h > b.y or b.y + b.h > below.y) return false;
    if (below.y - (above.y + above.h) > 2 * (above.h + below.h)) return false;
    // Compare against the lighter and sparser of the two samples.
    var threshold: u64 = 0;
    var density: f64 = 1;
    for ([_]types.BBox{ above, below }) |body| {
        const left = @max(body.x, b.x);
        const right = @min(body.x + body.w, b.x + b.w);
        if (right -| left < b.w / 2 or body.h < b.h * 2) return false;
        var sum: u64 = 0;
        var total: u64 = 0;
        var background: u64 = 0;
        for (body.y..body.y + body.h) |y| {
            const row = src.row(@intCast(y));
            for (bin.row(@intCast(y))[left..right], left..) |value, x| {
                if (value == 0) {
                    sum += row[x];
                    total += 1;
                } else background += row[x];
            }
        }
        const pixels = @as(u64, right - left) * body.h;
        if (total == 0 or total == pixels) return false;
        const foreground = sum / total;
        const paper = background / (pixels - total);
        if (paper <= foreground) return false;
        // Small changes in print strength relative to local paper
        // contrast are insufficient evidence of show-through.
        threshold = @max(threshold, foreground + @max(1, (paper - foreground) / 8));
        density = @min(density, @as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(pixels)));
    }
    var run: u32 = 0;
    var longest: u32 = 0;
    var ink: u64 = 0;
    var strong: u64 = 0;
    for (b.y..b.y + b.h) |y| {
        const row = src.row(@intCast(y));
        var count: u32 = 0;
        for (bin.row(@intCast(y))[b.x..][0..b.w], b.x..) |value, x| {
            if (value == 0) {
                ink += 1;
                count += @intFromBool(row[x] <= threshold);
            }
        }
        strong += count;
        run = if (count >= @max(2, b.w / 110)) run + 1 else 0;
        longest = @max(longest, run);
    }
    if (strong * 4 >= ink or longest * 2 >= b.h) return false;
    const area = @as(u64, b.w) * b.h;
    if (@as(f64, @floatFromInt(ink)) * 2 >= density * @as(f64, @floatFromInt(area))) return false;

    // Compare the column projections of the two halves. Even faded
    // round glyphs have matching ink at the same x without a full stem.
    // Count only pairs on opposite sides of the middle row.
    var pairs: u64 = 0;
    const half = b.h / 2;
    for (b.x..b.x + b.w) |x| {
        var upper: u32 = 0;
        var lower: u32 = 0;
        for (0..half) |dy| {
            upper += @intFromBool(bin.row(@intCast(b.y + dy))[x] == 0);
            lower += @intFromBool(bin.row(@intCast(b.y + b.h - 1 - dy))[x] == 0);
        }
        if (upper + lower == half * 2 and (b.h % 2 == 0 or bin.row(b.y + half)[x] == 0)) return false;
        pairs += @min(upper, lower);
    }
    return pairs * 4 < ink;
}

// A thick tilted rule can move by more than its own thickness.
// Fit the center of the projected stroke, giving each occupied column
// equal weight so heavy ends do not dominate the estimated slope.
fn fittedRuleCore(columns: []const InkSpan) bool {
    const width = columns.len;
    var count: usize = 0;
    var ink: usize = 0;
    var sx: f64 = 0;
    var sy: f64 = 0;
    var sxx: f64 = 0;
    var sxy: f64 = 0;
    for (columns, 0..) |span, i| {
        if (span.bottom == 0) continue;
        if (span.height() > width / 40) return false;
        const x: f64 = @floatFromInt(i);
        const y = @as(f64, @floatFromInt(span.top + span.bottom)) * 0.5;
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
        count += 1;
        ink += span.height();
    }
    if (count < 2 or count < width - width / 10) return false;
    const n: f64 = @floatFromInt(count);
    const slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    const offset = (sy - slope * sx) / n;
    // One connected stroke must account for three quarters of the
    // width. Apply the same core fraction to each substantial piece
    // across a break. Only interior flecks smaller than the mean
    // thickness can be ignored, and they contribute no support.
    var longest: usize = 0;
    var support: usize = 0;
    var x: usize = 0;
    while (x < width) {
        if (columns[x].bottom == 0) {
            x += 1;
            continue;
        }
        const start = x;
        var core: usize = 0;
        var height: u32 = 0;
        while (x < width and columns[x].bottom != 0) : (x += 1) {
            const span = columns[x];
            if (x > start and !touches(columns[x - 1], span)) return false;
            height = @max(height, span.height());
            const y = offset + slope * @as(f64, @floatFromInt(x));
            const top: f64 = @floatFromInt(span.top);
            const bottom: f64 = @floatFromInt(span.bottom);
            if (y >= top and y <= bottom) core += 1;
        }
        const len = x - start;
        if (len * count >= 4 * ink) {
            if (core * 4 < 3 * len) return false;
            support += len;
            longest = @max(longest, core);
        } else if (height * count > ink or start == 0 or x == width) return false;
    }
    if (support < width - width / 10 or longest * 4 < 3 * width) return false;

    // A crossing stem can share the fitted core. Compare thickness
    // with a local mean over one stroke on either side. This follows
    // gradual thickening at the ends without accepting sharp spurs.
    const radius = (ink + count - 1) / count;
    var local_ink: usize = 0;
    var local_count: usize = 0;
    var end: usize = 0;
    for (columns, 0..) |span, i| {
        while (end < @min(width, i + radius + 1)) : (end += 1) {
            local_ink += columns[end].height();
            local_count += @intFromBool(columns[end].bottom != 0);
        }
        if (i > radius) {
            const old = columns[i - radius - 1];
            local_ink -= old.height();
            local_count -= @intFromBool(old.bottom != 0);
        }
        if (span.height() * local_count > 2 * local_ink) return false;
    }
    return true;
}

const PaddingEvidence = struct {
    gutters: []const InitialGutter = &.{},
    gray: ?Image.GrayImage = null,
    erased: []const RuleRun = &.{},

    fn matches(self: PaddingEvidence, bin: Image.GrayImage, b: types.BBox, columns: []InkSpan) bool {
        if (b.w < @max(80, bin.width / 4) or b.h > b.w / 20) return false;
        const interior = b.y != 0 and b.y + b.h != bin.height;
        // A rule can be continuous before suppression and look like
        // separate labels afterwards. Restore the removed ink only in
        // the column projection for the rule check, never in the mask.
        if (interior) {
            for (self.erased) |run| {
                if (run.y >= b.y + b.h) break;
                if (run.y < b.y or run.start >= b.x + b.w or run.end <= b.x) continue;
                for (@max(run.start, b.x)..@min(run.end, b.x + b.w)) |cx| {
                    if (run.ink.isSet(cx - run.start)) columns[cx - b.x].include(.{ .top = run.y, .bottom = run.y + 1 });
                }
            }
        }
        if (isRuleBand(columns, bin.width, b.h) or hasRuleCore(bin, b)) return true;
        return interior and (fittedRuleCore(columns) or fadedRule(self.gray orelse return false, b, columns));
    }
};

// A thin, faded stroke may disappear intermittently under Sauvola.
// Re-estimate the two levels within this band only for rule detection.
// Keep the original ink spans so adjacent text cannot be erased by the
// second threshold. Call only on interior bands after measuring bounds.
fn fadedRule(gray: Image.GrayImage, b: types.BBox, columns: []const InkSpan) bool {
    if (b.h > 2 * (b.w / 80)) return false;
    var occupied: usize = 0;
    // Require an unbroken stroke in the original mask. Weak ink
    // between repeated dots must not turn a leader into a rule.
    var longest: usize = 0;
    var run: usize = 0;
    for (columns, 0..) |span, x| {
        if (span.bottom == 0) {
            run = 0;
            continue;
        }
        if (run != 0 and !touches(columns[x - 1], span)) run = 0;
        run += 1;
        longest = @max(longest, run);
        occupied += 1;
    }
    if (occupied * 2 < columns.len or longest < 4 * b.h) return false;
    var hist: [256]u64 = @splat(0);
    for (b.y..b.y + b.h) |y| {
        for (gray.row(@intCast(y))[b.x..][0..b.w]) |px| hist[px] += 1;
    }
    const level = binarize.otsuHistogram(&hist);
    // Trace the combined projection across the same two-column gaps
    // allowed in horizontal rule removal. Count only actual ink. Require
    // the weak evidence to belong to long, connected strokes.
    var previous: InkSpan = .{};
    var gap: usize = 0;
    var support: usize = 0;
    var extended: usize = 0;
    var weak: usize = 0;
    var length: usize = 0;
    var maximum: usize = 0;
    for (columns, 0..) |original, x| {
        var span = original;
        for (b.y..b.y + b.h) |y| {
            if (gray.row(@intCast(y))[b.x + x] <= level) span.include(.{ .top = @intCast(y), .bottom = @intCast(y + 1) });
        }
        if (span.bottom == 0) {
            gap += 1;
            continue;
        }
        if (span.height() > b.w / 80 or gap > 2 * b.h) return false;
        if (gap > 2 or !touches(previous, span)) {
            weak = 0;
            length = 0;
        }
        gap = 0;
        previous = span;
        const added = @as(usize, @intFromBool(original.bottom == 0));
        weak += added;
        length += 1;
        maximum = @max(maximum, length);
        if (length == 4 * b.h) {
            support += length;
            extended += weak;
        } else if (length > 4 * b.h) {
            support += 1;
            extended += added;
        }
    }
    // Only weak columns on a supported stroke count toward coverage.
    return extended > 0 and occupied + extended >= columns.len - columns.len / 10 and
        maximum >= 20 * b.h and support * 4 >= 3 * columns.len;
}

fn projectInkStrip(bin: Image.GrayImage, p: []const Point, spans: []InkSpan, left: u32, right: u32) void {
    const h = sloping.stripHeight(p);
    for (spans[left..right], left..) |*span, col| {
        const x: u32 = @intCast(col);
        const first = sloping.firstRow(p, x);
        var y: u32 = @intCast(@max(0, first));
        const stop = @min(bin.height, first + h);
        span.* = .{};
        while (y < stop) : (y += 1) {
            if (bin.at(x, y) == 0) span.include(.{ .top = y, .bottom = y + 1 });
        }
    }
}

// A detached glyph can fall on the wrong side of a horizontal
// cut. Reassign only that field when a line-height gap separates
// it from the body in both projections. Wider fields can be notes.
fn projectEdge(bin: Image.GrayImage, box: types.BBox, p: []const Point, spans: []InkSpan, comptime reverse: bool) u32 {
    const h = sloping.stripHeight(p);
    var first = box.w;
    var end: u32 = 0;
    var offset: u32 = 0;
    while (offset < box.w / 3) : (offset += 1) {
        const x = if (reverse) box.x + box.w - 1 - offset else box.x + offset;
        const top = sloping.firstRow(p, x);
        const lo: u32 = @intCast(@max(0, top));
        const hi: u32 = @intCast(std.math.clamp(top + h, 0, bin.height));
        if (spans[x].bottom != 0 or (lo < hi and supportedColumn(bin, x, lo, hi, 1))) {
            first = @min(first, offset);
            end = offset + 1;
            if (end - first > h) return 0;
        } else if (end != 0 and offset + 1 - end >= @max(h, box.h)) {
            const left = if (reverse) box.x + box.w - end else box.x + first;
            // A stroke cut by the strip can be the top of a note
            // on the next line. Require an intact, detached field.
            for (left..left + (end - first)) |col| {
                const y = sloping.firstRow(p, @intCast(col));
                for ([_]i64{ y, y + h - 1 }) |edge| {
                    if (edge >= 0 and edge < bin.height and bin.at(@intCast(col), @intCast(edge)) == 0) return 0;
                }
            }
            projectInkStrip(bin, p, spans, left, left + (end - first));
            return end;
        }
    }
    return 0;
}

fn padDetectedLines(allocator: std.mem.Allocator, bin: Image.GrayImage, opts: SegmentOptions, lines: []types.TextLine, evidence: PaddingEvidence) !usize {
    if (lines.len == 0) return 0;
    const spans = try allocator.alloc(InkSpan, bin.width);
    defer allocator.free(spans);
    var previous: InkSpan = .{};
    var cut_top = false;
    var kept: usize = 0;
    for (lines, 0..) |*l, index| {
        const bx0 = l.bbox.x;
        const by0 = l.bbox.y;
        const bx1 = @min(bin.width, l.bbox.x + l.bbox.w);
        const by1 = @min(bin.height, l.bbox.y + l.bbox.h);
        const pitch = if (l.boundary) |p| sloping.stripHeight(p) else by1 - by0;
        const reduced = if (l.boundary) |p| p[1].x - p[0].x < @as(f32, @floatFromInt(l.bbox.w)) else false;
        var body_start = bx0;
        var body_end = bx1;
        if (reduced) {
            // A pair fitted over a reduced span still owns any outlying
            // strokes. Extrapolate across the margin before tightening.
            projectInkStrip(bin, l.boundary.?, spans, bx0, bx1);
        } else {
            @memset(spans[bx0..bx1], .{});
            for (by0..by1) |y_u| {
                const y: u32 = @intCast(y_u);
                const srow = bin.row(y);
                for (spans[bx0..bx1], srow[bx0..bx1]) |*span, pixel| {
                    if (pixel == 0) span.include(.{ .top = y, .bottom = y + 1 });
                }
            }
            if (l.boundary) |p| {
                body_start += projectEdge(bin, l.bbox, p, spans, false);
                body_end -= projectEdge(bin, l.bbox, p, spans, true);
            }
        }
        var tx0 = bx1;
        var tx1 = bx0;
        var x = bx0;
        // A gap of a line height separates fields. Within a field, test
        // support on either side of a half-height word space separately.
        // A stray speck must not inherit the support of the whole word.
        while (x < bx1) {
            if (spans[x].bottom == 0) {
                x += 1;
                continue;
            }
            const h = if (reduced or x < body_start or x >= body_end) pitch else by1 - by0;
            var first = bx1;
            var last: u32 = 0;
            var occupied: u32 = 0;
            var strongest: u32 = 0;
            while (x < bx1) {
                const start = x;
                var end = x;
                var group: InkSpan = .{};
                var cols: u32 = 0;
                while (x < bx1 and x - end < (h + 1) / 2) : (x += 1) {
                    if (spans[x].bottom == 0) continue;
                    end = x + 1;
                    group.include(spans[x]);
                    cols += 1;
                }
                // Give a detached mark half the support required of a
                // field. Several dots together can form an ellipsis.
                const support = strokeSupport(bin, start, end, group, cols, h);
                if (support > h / 8) {
                    first = @min(first, start);
                    last = end;
                    occupied += cols;
                    strongest = @max(strongest, support);
                }
                while (x < bx1 and spans[x].bottom == 0) x += 1;
                if (x - end >= h) break;
            }
            if (@max(occupied, strongest) <= h / 4) continue;
            tx0 = @min(tx0, first);
            tx1 = last;
        }
        // Erasing a border can leave only isolated flecks. Expanding
        // to the original box here would feed a full row of noise to
        // the recognizer. A narrow upright still has vertical support.
        if (tx0 >= tx1) {
            l.deinit(allocator);
            continue;
        }
        var vertical: InkSpan = .{};
        for (spans[tx0..tx1]) |span| vertical.include(span);
        const ty0 = if (vertical.bottom != 0) vertical.top else by0;
        const ty1 = if (vertical.bottom != 0) vertical.bottom else by1;
        const lh = @max(1, ty1 - ty0);
        const band = types.BBox{ .x = tx0, .y = ty0, .w = tx1 - tx0, .h = lh };
        if (opts.suppress_rules and evidence.matches(bin, band, spans[tx0..tx1])) {
            l.deinit(allocator);
            continue;
        }
        const eff_pad_x: u32 = @max(opts.pad_px, @min(16, lh / 3));
        const eff_pad_y: u32 = @max(opts.pad_px, linePaddingY(lh));
        var px0 = if (tx0 > eff_pad_x) tx0 - eff_pad_x else 0;
        const py0 = if (ty0 > eff_pad_y) ty0 - eff_pad_y else 0;
        var px1 = @min(bin.width, tx1 + eff_pad_x);
        // Keep padding inside the blank separator. Even a thin
        // slice of an initial can decode as punctuation.
        for (evidence.gutters) |g| {
            if (index < g.first) break;
            if (index >= g.end) continue;
            if (index == g.first) px1 = @min(px1, g.cut) else px0 = @max(px0, g.cut);
            break;
        }
        const py1 = @min(bin.height, ty1 + eff_pad_y);
        l.bbox = .{ .x = px0, .y = py0, .w = px1 - px0, .h = py1 - py0 };
        // Suppress only a fragment already included in the neighboring
        // crop, entirely outside its ink and within its natural padding.
        if (kept != 0) {
            const prev = lines[kept - 1];
            if (cut_top and previous.bottom <= ty0 and ty0 <= linePaddingY(lh) and containsBox(l.bbox, prev.bbox)) {
                prev.deinit(allocator);
                kept -= 1;
            } else if (ty1 == bin.height and ty0 >= previous.bottom and
                bin.height - previous.bottom <= linePaddingY(previous.height()) and containsBox(prev.bbox, l.bbox) and
                cutThroughRuns(spans[tx0..tx1], bin.height - 1))
            {
                l.deinit(allocator);
                continue;
            }
        }
        cut_top = ty0 == 0 and cutThroughRuns(spans[tx0..tx1], 0);
        previous = .{ .top = ty0, .bottom = ty1 };
        lines[kept] = l.*;
        kept += 1;
    }
    return kept;
}

// Reconstruct a column from the mask once the gutter is known. These
// projections create plain boxes with no separately owned boundaries.
fn projectColumn(allocator: std.mem.Allocator, bin: Image.GrayImage, opts: SegmentOptions, a: u32, b: u32, top: u32, bottom: u32) !std.ArrayList(types.TextLine) {
    var column: std.ArrayList(types.TextLine) = .empty;
    errdefer column.deinit(allocator);
    try extractHorizontalProjectionLines(allocator, bin, @min(a, b), @max(a, b), top, bottom, opts, .{ .lines = &column });
    if (column.items.len >= 3) try splitMergedDoubleLines(allocator, bin, opts, &column);
    const kept = try padDetectedLines(allocator, bin, opts, column.items, .{});
    column.shrinkRetainingCapacity(kept);
    return column;
}

// A short marginal note may obscure just one interline valley.
// Require two independently measured grids. At the gutter their
// valleys must be offset, otherwise this can be a table or word gap.
fn splitNotedPair(a: std.mem.Allocator, bin: Image.GrayImage, opts: SegmentOptions, lines: *std.ArrayList(types.TextLine), start: usize, end: usize, x: u32, outer: u32, left: bool) !bool {
    const last = lines.items[end - 1];
    if (last.boundary != null or last.baseline != null) return false;
    var b = last.bbox;
    const top = lines.items[start].bbox.y;
    const bottom = b.y + b.h;
    const margin = paddedMarginY(b.h, opts.pad_px);
    if (b.y == 0 or bottom == bin.height or margin >= b.h -| margin) return false;
    b.y += margin;
    b.h -= 2 * margin;
    clipAt(&b, x, !left);
    var body: std.ArrayList(types.TextLine) = .empty;
    defer {
        for (body.items) |l| l.deinit(a);
        body.deinit(a);
    }
    try body.append(a, .{ .id = 0, .bbox = b, .direction = opts.direction });
    try separateSlopingLines(a, bin, opts, &body);
    if (body.items.len != 2 or body.items[0].boundary == null or body.items[1].boundary == null) return false;
    const height = bottom - top;
    const rows = try a.alloc(u32, height);
    defer a.free(rows);
    const gaps = try a.alloc(LocalGap, height);
    defer a.free(gaps);
    const lo = @min(x, outer);
    const w = @max(x, outer) - lo;
    const pair = projectStrip(bin, lo, top, w, opts, rows, gaps, false);
    // Both note bodies belong alongside the merged lines. The
    // preceding padded crop may already contain the top of a note,
    // but a previous row of text must retain its own ending.
    if (pair.bottom == 0 or top + pair.top < last.bbox.y) return false;
    const cut = top + @as(u32, @intCast(LocalGap.first(gaps).?));
    // The fitted strip may exclude a margin. Evaluate the valley
    // at the gutter itself, where the two grids meet.
    for (body.items) |*line| sloping.fit(line.boundary.?, &line.bbox, bin.height);
    const points = body.items[0].boundary.?;
    const pitch = points[3].y - points[0].y;
    const offset = points[if (left) 3 else 2].y - @as(f32, @floatFromInt(cut));
    if (@abs(offset) < pitch / 4) return false;
    if (top < last.bbox.y) {
        for (lo..lo + w) |col| {
            if (supportedColumn(bin, col, top, last.bbox.y, @max(1, margin))) return false;
        }
    }

    var notes = [_]types.TextLine{
        .{ .id = 0, .direction = opts.direction, .bbox = .{ .x = lo, .y = top, .w = w, .h = cut - top } },
        .{ .id = 0, .direction = opts.direction, .bbox = .{ .x = lo, .y = cut, .w = w, .h = bottom - cut } },
    };
    if (try padDetectedLines(a, bin, opts, &notes, .{}) != 2) return false;
    for (&notes) |*note| clipAt(&note.bbox, x, left);
    try lines.ensureUnusedCapacity(a, 3);
    for (lines.items[start .. end - 1]) |*l| clipAt(&l.bbox, x, !left);
    lines.replaceRangeAssumeCapacity(end - 1, 1, body.items);
    body.clearRetainingCapacity();
    lines.insertSliceAssumeCapacity(end + 1, &notes);
    return true;
}

// A marginal annotation can carry too little ink for a two-column cut.
// Look for a justified edge followed by a run of wider lines. Require a
// persistent gutter at the old edge and a denser, independent line grid
// outside it. An indented paragraph or table field shares the body pitch.
fn separateMarginalia(allocator: std.mem.Allocator, bin: Image.GrayImage, opts: SegmentOptions, lines: *std.ArrayList(types.TextLine)) !void {
    const items = lines.items;
    if (items.len < 5 or (opts.direction != .horizontal_lr and opts.direction != .horizontal_rl)) return;
    for (3..items.len - 1) |start| {
        const first = items[start].bbox;
        const h = items[start - 1].bbox.h;
        if (h < opts.min_line_height) continue;
        for ([_]bool{ false, true }) |left| {
            var low = bin.width;
            var high: u32 = 0;
            for (items[start - 3 .. start]) |l| {
                const b = l.bbox;
                const edge = if (left) b.x else b.x + b.w;
                low = @min(low, edge);
                high = @max(high, edge);
            }
            if (high - low > h / 4) {
                // A paragraph ending can fall short of a justified edge.
                // Keep three aligned lines in the same block, ignoring
                // only an inward outlier, never a protruding annotation.
                if (start < 4) continue;
                const block = items[start - 4 .. start];
                var edges: [4]u32 = undefined;
                for (block, items[start - 3 .. start + 1], &edges) |l, following, *edge| {
                    const b = l.bbox;
                    const next = following.bbox;
                    if (next.y <= b.y or next.y > b.y + b.h + h) break;
                    edge.* = if (left) b.x else b.x + b.w;
                } else {
                    std.mem.sort(u32, &edges, {}, std.sort.asc(u32));
                    const offset: usize = @intFromBool(!left);
                    low = edges[offset];
                    high = edges[offset + 2];
                }
                if (high - low > h / 4) continue;
            }
            // The padded edge may extend past the ink into the gutter.
            const lo = if (left) low else low -| h / 2;
            const hi = if (left) @min(bin.width, high + h / 2) else high;
            if (lo >= hi) continue;
            var end = start;
            var outer: u32 = if (left) bin.width else 0;
            var bottom = first.y;
            while (end < items.len) : (end += 1) {
                const b = items[end].bbox;
                if (b.y < first.y or b.y > bottom + h or b.y + b.h <= bottom) break;
                // Each line must contain body text on the inner side.
                if (b.x >= lo or b.x + b.w <= hi) break;
                if (left) {
                    if (b.x + h / 2 >= low) break;
                    outer = @min(outer, b.x);
                } else {
                    if (b.x + b.w <= high + h / 2) break;
                    outer = @max(outer, b.x + b.w);
                }
                bottom = b.y + b.h;
            }
            if (end == start or @abs(@as(i64, outer) - low) > bin.width / 4) continue;
            const short = end - start < 6;
            var pair_end = start;
            if (short) {
                // Unlike a long annotation, a single pair cannot
                // establish a column on its own. Require the justified
                // edge to resume immediately after the tall band.
                if (end == items.len) continue;
                // A protruding mark can also widen the next crop.
                // Locate the sole tall band and leave later rows intact.
                for (items[start..end], start..) |line, i| {
                    if (line.bbox.h < h + h / 2) continue;
                    if (pair_end != start) {
                        pair_end = start;
                        break;
                    }
                    pair_end = i + 1;
                }
                if (pair_end == start) continue;
                const next = items[end].bbox;
                const edge = if (left) next.x else next.x + next.w;
                if (next.y <= items[end - 1].bbox.y or next.y > bottom + h or
                    edge < low -| h / 4 or edge > high + h / 4) continue;
            }
            // Allow at most one stray ink pixel per row of type.
            // Prefer the middle of a blank run over either glyph edge.
            const ink = try allocator.alloc(u32, hi - lo);
            defer allocator.free(ink);
            @memset(ink, 0);
            for (first.y..bottom) |y| {
                for (bin.row(@intCast(y))[lo..hi], ink) |px, *n| n.* += @intFromBool(px == 0);
            }
            const min = std.mem.min(u32, ink);
            if (min > end - start) continue;
            const from = std.mem.indexOfScalar(u32, ink, min).?;
            var to = from + 1;
            while (to < ink.len and ink[to] == min) to += 1;
            const x = lo + @as(u32, @intCast((from + to) / 2));
            if (short) {
                if (min == 0 and try splitNotedPair(allocator, bin, opts, lines, start, pair_end, x, outer, left)) return;
                continue;
            }
            var notes = try projectColumn(allocator, bin, opts, x, outer, first.y, bottom);
            defer notes.deinit(allocator);
            const n = notes.items.len;
            if (n * 4 < 5 * (end - start)) continue;
            // Scattered edge specks can form many short runs. A
            // second text grid must cover at least half the affected
            // height, counting overlapping padding only once.
            var covered: u32 = 0;
            var through = first.y;
            for (notes.items) |note| {
                const b = note.bbox;
                const stop = @min(bottom, b.y + b.h);
                covered += stop -| @max(through, b.y);
                through = @max(through, stop);
            }
            if (2 * covered < bottom - first.y) continue;
            // Notes can fill a valley between body lines. Project the
            // inner side independently before committing the column cut.
            var inner = if (left) @as(u32, 0) else bin.width;
            var rectangular = true;
            for (items[start..end]) |l| {
                inner = if (left) @max(inner, l.bbox.x + l.bbox.w) else @min(inner, l.bbox.x);
                if (l.boundary != null or l.baseline != null) rectangular = false;
            }
            var body = if (rectangular) try projectColumn(allocator, bin, opts, inner, x, first.y, bottom) else std.ArrayList(types.TextLine).empty;
            defer body.deinit(allocator);
            const extra = body.items.len -| (end - start);
            // Reserve both insertions before changing any original box.
            try lines.ensureUnusedCapacity(allocator, n + extra);
            for (notes.items) |*l| clipAt(&l.bbox, x, left);
            lines.insertSliceAssumeCapacity(end, notes.items);
            if (extra > 0) lines.replaceRangeAssumeCapacity(start, end - start, body.items);
            for (lines.items[start .. end + extra]) |*l| clipAt(&l.bbox, x, !left);
            return;
        }
    }
}

fn clipAt(b: *types.BBox, x: u32, left: bool) void {
    if (left) {
        b.w = @min(b.x + b.w, x) - b.x;
    } else {
        const end = b.x + b.w;
        b.x = @max(b.x, x);
        b.w = end - b.x;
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

test "page borders preserve enclosed shadows but reject one-sided frame crossings" {
    const a = std.testing.allocator;
    for ([_]bool{ false, true }) |rows| {
        var gray = try Image.GrayImage.initFill(a, 320, 320, 20);
        defer gray.deinit(a);
        for (20..300) |y| @memset(gray.rowMut(@intCast(y))[20..300], 230);
        // The shadow occupies enough of each scanline to look like a
        // separator in projection. Ink remains visible on the dim paper.
        for ([_]bool{ true, false }) |enclosed| {
            for (80..122) |i| {
                for (42..(if (enclosed) @as(usize, 278) else 300)) |j| {
                    gray.set(@intCast(if (rows) j else i), @intCast(if (rows) i else j), 100);
                }
            }
            var mask = try Image.GrayImage.initFill(a, 320, 320, 255);
            defer mask.deinit(a);
            for ([_]u32{ 10, 60, 105, 180 }) |i| mask.set(i, i, 0);
            _ = try maskDarkPageBorders(a, gray, &mask, false);
            try std.testing.expectEqual(255, mask.row(10)[10]);
            try std.testing.expectEqual(@as(u8, if (enclosed) 0 else 255), mask.row(60)[60]);
            try std.testing.expectEqual(@as(u8, if (enclosed) 0 else 255), mask.row(105)[105]);
            try std.testing.expectEqual(0, mask.row(180)[180]);
        }
    }
}

test "an enclosed calibration card needs a fully dark gap and a narrower projection" {
    const a = std.testing.allocator;
    inline for (.{ true, false }) |rows| {
        const Kind = enum { card, rule, shadow, open, spread };
        for (std.enums.values(Kind)) |kind| {
            for ([_]bool{ false, true }) |reverse| {
                var gray = try Image.GrayImage.initFill(a, if (rows) 240 else 900, if (rows) 900 else 240, 32);
                defer gray.deinit(a);
                var counts: [900]u32 = @splat(0);
                const stop: usize = if (kind == .spread) 430 else 700;
                // A 16-pixel separator is below the 20-pixel bar
                // threshold. Both pieces are surrounded by dark film.
                for (0..900) |i| {
                    const pos = if (reverse) 899 - i else i;
                    if (i >= 870 or (i < 30 and kind != .open)) continue;
                    const width: u32 = if (i < stop or kind == .rule and i >= stop + 16)
                        210
                    else if (i >= stop + 16)
                        120
                    else if (kind == .shadow)
                        8
                    else
                        0;
                    counts[pos] = width;
                    for (15..15 + width) |j| gray.set(@intCast(if (rows) j else pos), @intCast(if (rows) pos else j), 225);
                }
                const span = paperSpan(gray, rows, 0, 240, &counts, 145, false);
                const expected: u32 = if (kind == .card) 670 else if (kind == .open) 870 else 840;
                try std.testing.expectEqual(expected, span.end - span.start);
            }
        }
    }
}

test "film padding cannot bridge a dark separator in either projection" {
    const a = std.testing.allocator;
    inline for (.{ true, false }) |rows| {
        var gray = try Image.GrayImage.initFill(a, 160, 160, 225);
        defer gray.deinit(a);
        var counts: [160]u32 = @splat(160);
        for (100..120) |i| {
            const offset = (i - 100) / 4;
            for (0..160) |j| {
                const canvas = j < 6 + offset or j >= 150 + offset;
                gray.set(@intCast(if (rows) j else i), @intCast(if (rows) i else j), if (canvas) 255 else 20);
            }
            counts[i] = 16;
        }
        try std.testing.expectEqual(100, paperSpan(gray, rows, 0, 160, &counts, 145, true).end);
        // Two thin interior strips of paper still connect a shadowed page.
        for (100..120) |i| {
            for ([_]usize{ 30, 125 }) |start| {
                for (start..start + border_cell) |j| {
                    gray.set(@intCast(if (rows) j else i), @intCast(if (rows) i else j), 225);
                }
            }
            counts[i] += 2 * border_cell;
        }
        try std.testing.expectEqual(160, paperSpan(gray, rows, 0, 160, &counts, 145, true).end);
    }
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

test "pageseg splits two columns separated by a tilted double vertical divider" {
    const a = std.testing.allocator;
    var page = try Image.GrayImage.initFill(a, 600, 260, 245);
    defer page.deinit(a);

    // Draw a ~2 deg tilted double vertical divider (`||`, 6px apart) down the center [295..315]
    for (20..240) |y| {
        const dx: u32 = @intCast((y - 20) / 28);
        const x1: u32 = 296 + dx;
        const x2: u32 = x1 + 6;
        page.set(x1, @intCast(y), 15);
        page.set(x1 + 1, @intCast(y), 15);
        page.set(x2, @intCast(y), 15);
        page.set(x2 + 1, @intCast(y), 15);
    }

    // Left column: 2 lines ending at x=255 (clear quiet margin before tilted divider)
    for (40..255) |x| {
        for (50..64) |y| page.set(@intCast(x), @intCast(y), 20);
        for (140..154) |y| page.set(@intCast(x), @intCast(y), 20);
    }
    // Right column: 2 lines starting at x=345
    for (345..560) |x| {
        for (50..64) |y| page.set(@intCast(x), @intCast(y), 20);
        for (140..154) |y| page.set(@intCast(x), @intCast(y), 20);
    }

    const seg = try segment(a, page, .{ .mode = .auto });
    defer seg.deinit(a);
    try std.testing.expectEqual(@as(usize, 4), seg.lines.len);
    // Left column boxes end strictly before the tilted divider; right column starts strictly after!
    try std.testing.expect(seg.lines[0].bbox.x + seg.lines[0].bbox.w <= 296);
    try std.testing.expect(seg.lines[1].bbox.x + seg.lines[1].bbox.w <= 296);
    try std.testing.expect(seg.lines[2].bbox.x >= 312);
    try std.testing.expect(seg.lines[3].bbox.x >= 312);
}

test "pageseg separates regular lines even when every row gap contains ink" {
    const a = std.testing.allocator;
    var page = try Image.GrayImage.initFill(a, 240, 160, 255);
    defer page.deinit(a);
    for (0..5) |i| {
        const top: u32 = 12 + @as(u32, @intCast(i)) * 30;
        // Solid x-height, with descenders and ascenders that overlap in
        // the projection but occupy different horizontal positions.
        for (top..top + 14) |y| {
            for (0..10) |j| @memset(page.rowMut(@intCast(y))[12 + 20 * j ..][0..12], 0);
        }
        if (i != 4) {
            for (top + 14..top + 23) |y| @memset(page.rowMut(@intCast(y))[12..16], 0);
            for (top + 21..top + 30) |y| @memset(page.rowMut(@intCast(y))[72..76], 0);
        }
    }
    const layout = try segment(a, page, .{ .mode = .block, .suppress_rules = false });
    defer layout.deinit(a);
    try std.testing.expectEqual(5, layout.lines.len);
    for (layout.lines, 0..) |l, i| {
        const center = 19 + i * 30;
        try std.testing.expect(l.bbox.y <= center and l.bbox.y + l.bbox.h > center);
        try std.testing.expect(l.bbox.y + l.bbox.h < center + 30);
        try std.testing.expect(l.bbox.x <= 12 and l.bbox.x + l.bbox.w >= 204);
    }
}

test "short marginal notes need a gutter and a valley independent of both sloping rows" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 1200, 640, 255);
    defer mask.deinit(a);
    const Kind = enum { offset, aligned, continuous, single, earlier, later };
    for ([_]bool{ false, true }) |left| {
        for (std.enums.values(Kind)) |kind| {
            @memset(mask.pixels, 255);
            var lines: std.ArrayList(types.TextLine) = .empty;
            defer {
                for (lines.items) |l| l.deinit(a);
                lines.deinit(a);
            }
            for (0..5) |i| {
                const width: u32 = if (i == 3) 1124 else 920;
                try lines.append(a, .{ .id = 0, .bbox = .{
                    .x = if (left) 1184 - width else 16,
                    .y = @intCast(if (i == 3) 178 else if (i < 3) 60 * i else 60 * (i + 1)),
                    .w = width,
                    .h = if (i == 3) 120 else 60,
                } });
            }
            for (0..900) |u| {
                if (u % 30 >= 20) continue;
                const x: u32 = @intCast(if (left) 1179 - u else 20 + u);
                for ([_]usize{ 183, 231 }) |y| {
                    const top = y + u / 30;
                    for (top..top + 28) |v| mask.set(x, @intCast(v), 0);
                }
            }
            const first: usize = if (kind == .aligned) 214 else 186;
            for (0..2) |i| {
                if (kind == .single and i == 1) break;
                for (950..1130) |u| {
                    if (u % 20 >= 12) continue;
                    const x: u32 = @intCast(if (left) 1199 - u else u);
                    const top = first + i * 48;
                    for (top..top + 26) |v| mask.set(x, @intCast(v), 0);
                }
            }
            if (kind == .continuous) {
                const x: usize = if (left) 240 else 900;
                for (212..218) |v| @memset(mask.rowMut(@intCast(v))[x..][0..60], 0);
            }
            if (kind == .later) {
                var later = lines.items[3];
                later.bbox.y = 288;
                later.bbox.h = 60;
                lines.items[4].bbox.y = 342;
                try lines.insert(a, 4, later);
                for (300..330) |y| mask.set(if (left) 100 else 1099, @intCast(y), 0);
            }
            if (kind == .earlier) {
                // A narrow upright from an earlier line must not be
                // clipped off and transferred to the note.
                var earlier = lines.items[3];
                earlier.bbox.y = 150;
                earlier.bbox.h = 30;
                try lines.insert(a, 3, earlier);
                for (150..167) |y| mask.set(if (left) 199 else 1000, @intCast(y), 0);
            }
            if (kind == .offset and !left) {
                try std.testing.checkAllAllocationFailures(a, struct {
                    fn trial(alloc: std.mem.Allocator, img: Image.GrayImage, original: []const types.TextLine) !void {
                        var copy: std.ArrayList(types.TextLine) = .empty;
                        defer {
                            for (copy.items) |l| l.deinit(alloc);
                            copy.deinit(alloc);
                        }
                        try copy.appendSlice(alloc, original);
                        try separateMarginalia(alloc, img, .{}, &copy);
                        try std.testing.expectEqual(8, copy.items.len);
                    }
                }.trial, .{ mask, @as([]const types.TextLine, lines.items) });
            }
            try separateMarginalia(a, mask, .{}, &lines);
            if (kind != .offset and kind != .later) {
                try std.testing.expectEqual(@as(usize, if (kind == .earlier) 6 else 5), lines.items.len);
                continue;
            }
            try std.testing.expectEqual(@as(usize, if (kind == .later) 9 else 8), lines.items.len);
            if (kind == .later) try std.testing.expectEqual(1124, lines.items[7].bbox.w);
            for (lines.items[3..5], lines.items[5..7]) |body, note| {
                try std.testing.expect(body.boundary != null and note.boundary == null);
                const b = body.bbox;
                const n = note.bbox;
                try std.testing.expect(if (left) n.x + n.w <= b.x else b.x + b.w <= n.x);
            }
        }
    }
}

test "marginal notes follow body text only with an independent pitch and clear gutter" {
    const a = std.testing.allocator;
    for ([_]bool{ false, true }) |left| {
        for ([_]enum { notes, table, continuous }{ .notes, .table, .continuous }) |kind| {
            var page = try Image.GrayImage.initFill(a, 320, 288, 255);
            defer page.deinit(a);
            var lines: std.ArrayList(types.TextLine) = .empty;
            defer lines.deinit(a);
            for (0..9) |i| {
                const y: u32 = @intCast(i * 32);
                const width: u32 = if (i < 3) 228 else 304;
                try lines.append(a, .{ .id = 0, .direction = .horizontal_lr, .bbox = .{
                    .x = if (left) 312 - width else 8,
                    .y = y,
                    .w = width,
                    .h = 32,
                } });
                for (y + 4..y + 28) |row| {
                    const pixels = page.rowMut(@intCast(row));
                    const edge: usize = if (i >= 3 and kind == .continuous) 260 else 224;
                    if (left) @memset(pixels[320 - edge .. 308], 0) else @memset(pixels[12..edge], 0);
                }
            }
            // The outer field in a table shares the pitch of the main column.
            const pitch: usize = if (kind == .table) 32 else 16;
            for (0..192 / pitch) |i| {
                const top = 96 + i * pitch + 3;
                const x: usize = if (left) 16 else 248;
                for (top..top + 10) |y| @memset(page.rowMut(@intCast(y))[x..][0..56], 0);
            }
            try separateMarginalia(a, page, .{}, &lines);
            if (kind == .notes) {
                try std.testing.expectEqual(21, lines.items.len);
                const body = lines.items[3].bbox;
                const note = lines.items[9].bbox;
                try std.testing.expect(if (left) note.x + note.w <= body.x else body.x + body.w <= note.x);
            } else {
                try std.testing.expectEqual(9, lines.items.len);
                try std.testing.expectEqual(304, lines.items[3].bbox.w);
            }
        }
    }
}

test "pageseg keeps short paragraph endings on the measured line grid" {
    const a = std.testing.allocator;
    var page = try Image.GrayImage.initFill(a, 250, 180, 255);
    defer page.deinit(a);
    for (0..6) |i| {
        const top = 8 + i * 30;
        const end: usize = if (i == 3) 32 else 200;
        for (top..top + 14) |y| @memset(page.rowMut(@intCast(y))[8..end], 0);
    }
    for (82..92) |y| @memset(page.rowMut(@intCast(y))[12..15], 0);
    for (90..98) |y| @memset(page.rowMut(@intCast(y))[20..23], 0);
    const layout = try segment(a, page, .{ .mode = .column, .suppress_rules = false });
    defer layout.deinit(a);
    try std.testing.expectEqual(6, layout.lines.len);
    try std.testing.expect(layout.lines[3].bbox.w < page.width / 2);
}

test "projection preserves expanding margins and counts the final row at the rule threshold" {
    const a = std.testing.allocator;
    var page = try Image.GrayImage.initFill(a, 230, 14, 255);
    defer page.deinit(a);
    var lines: std.ArrayList(types.TextLine) = .empty;
    defer lines.deinit(a);

    // Eight rows of 170 pixels cover exactly 85% of a 200-pixel band.
    // Both extremes occur after the first row. Ignore ink outside the ROI.
    for (6..14) |y| {
        const x: usize = if (y == 13) 40 else if (y == 9) 10 else 25;
        @memset(page.rowMut(@intCast(y))[x..][0..170], 0);
        page.rowMut(@intCast(y))[0] = 0;
    }
    try extractHorizontalProjectionLines(a, page, 5, 219, 2, 14, .{}, .{ .lines = &lines });
    try std.testing.expectEqual(1, lines.items.len);
    try std.testing.expectEqual(types.BBox{ .x = 10, .y = 6, .w = 200, .h = 8 }, lines.items[0].bbox);

    lines.clearRetainingCapacity();
    page.rowMut(13)[39] = 0;
    try extractHorizontalProjectionLines(a, page, 5, 219, 2, 14, .{}, .{ .lines = &lines });
    try std.testing.expectEqual(0, lines.items.len);
}

test "confirmed paragraph endings supply pitch for the following pair" {
    const a = std.testing.allocator;
    var page = try Image.GrayImage.initFill(a, 200, 290, 255);
    defer page.deinit(a);
    var rows: [290]u32 = @splat(0);
    // The short third line falls below mean ink and starts six pixels
    // earlier than extrapolation from the first pair predicts.
    for ([_]usize{ 10, 74, 132, 190, 248 }, 0..) |top, i| {
        const width: u32 = if (i == 2) 32 else 180;
        for (top..top + 32) |y| {
            @memset(page.rowMut(@intCast(y))[0..width], 0);
            rows[y] = width;
        }
    }
    // Overlapping descenders and ascenders bridge the last two gaps.
    for ([_]usize{ 164, 222 }) |top| {
        for (top..top + 26) |y| {
            const x: usize = if (y < top + 13) 4 else 20;
            @memset(page.rowMut(@intCast(y))[x..][0..4], 0);
            rows[y] = 4;
        }
    }
    _ = separateLineBodies(&rows, 2, 6, .{ .bin = page, .x0 = 0, .x1 = page.width, .y0 = 0 });
    try std.testing.expectEqual(0, std.mem.min(u32, rows[164..190]));
    try std.testing.expectEqual(0, std.mem.min(u32, rows[222..248]));
}

test "pageseg keeps large block lettering joined by straight stems" {
    const a = std.testing.allocator;
    var page = try Image.GrayImage.initFill(a, 190, 110, 255);
    defer page.deinit(a);
    for (0..3) |letter| {
        const x = 10 + letter * 60;
        for (10..100) |y| @memset(page.rowMut(@intCast(y))[x .. x + 8], 0);
        for ([_]u32{ 10, 50, 90 }) |top| {
            for (top..top + 10) |y| @memset(page.rowMut(@intCast(y))[x .. x + 48], 0);
        }
    }
    const layout = try segment(a, page, .{ .mode = .block, .suppress_rules = false });
    defer layout.deinit(a);
    try std.testing.expectEqual(1, layout.lines.len);
}

test "scattered rows do not form an upright at the edge of a line" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 280, 80, 255);
    defer mask.deinit(a);
    for (12..68) |y| @memset(mask.rowMut(@intCast(y))[100..180], 0);
    // Both margins have 16 ink-bearing rows in the same two columns.
    // Only the right margin contains a continuous upright.
    for (0..16) |i| {
        @memset(mask.rowMut(@intCast(14 + 3 * i))[20..22], 0);
        @memset(mask.rowMut(@intCast(34 + i))[250..252], 0);
    }
    var lines = [_]types.TextLine{.{
        .id = 0,
        .bbox = .{ .x = 0, .y = 12, .w = mask.width, .h = 56 },
        .direction = .horizontal_lr,
    }};
    try std.testing.expectEqual(1, try padDetectedLines(a, mask, .{}, &lines, .{}));
    try std.testing.expectEqual(100 - 16, lines[0].bbox.x);
    try std.testing.expectEqual(252 + 16, lines[0].bbox.x + lines[0].bbox.w);
}

test "word spaces separate marginal dust without dropping detached punctuation" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 320, 80, 255);
    defer mask.deinit(a);
    for (20..60) |y| @memset(mask.rowMut(@intCast(y))[142..210], 0);
    // The dots span a word space each, with the same gaps as the dust.
    for (53..59) |y| {
        for ([_]usize{ 42, 76, 110 }) |x| @memset(mask.rowMut(@intCast(y))[x..][0..6], 0);
    }
    mask.rowMut(56)[12] = 0;
    mask.rowMut(21)[237] = 0;
    mask.rowMut(55)[237] = 0;
    mask.rowMut(39)[265] = 0;
    var lines = [_]types.TextLine{.{
        .id = 0,
        .bbox = .{ .x = 0, .y = 20, .w = mask.width, .h = 40 },
        .direction = .horizontal_lr,
    }};
    try std.testing.expectEqual(1, try padDetectedLines(a, mask, .{}, &lines, .{}));
    const box = lines[0].bbox;
    try std.testing.expectEqual(42 - 13, box.x);
    try std.testing.expectEqual(210 + 13, box.x + box.w);
}

test "pageseg excludes distant specks but keeps punctuation, dashes and separate fields" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 320, 60, 255);
    defer mask.deinit(a);
    for (10..42) |y| @memset(mask.rowMut(@intCast(y))[80..104], 0);
    mask.rowMut(22)[10] = 0;
    mask.rowMut(22)[30] = 0;
    mask.rowMut(35)[310] = 0;
    mask.rowMut(12)[310] = 0; // A vertical pair is not a stroke.
    mask.rowMut(21)[305] = 0;
    mask.rowMut(41)[119] = 0; // Nearby period.
    const original = types.TextLine{
        .id = 0,
        .bbox = .{ .x = 0, .y = 10, .w = mask.width, .h = 32 },
        .direction = .horizontal_lr,
    };
    var lines = [_]types.TextLine{original};
    try std.testing.expectEqual(1, try padDetectedLines(a, mask, .{}, &lines, .{}));
    try std.testing.expectEqual(70, lines[0].bbox.x);
    try std.testing.expectEqual(60, lines[0].bbox.w);

    @memset(mask.rowMut(24)[170..190], 0);
    lines[0] = original;
    try std.testing.expectEqual(1, try padDetectedLines(a, mask, .{}, &lines, .{}));
    try std.testing.expectEqual(130, lines[0].bbox.w);

    for (14..38) |y| mask.rowMut(@intCast(y))[243] = 0;
    lines[0] = original;
    try std.testing.expectEqual(1, try padDetectedLines(a, mask, .{}, &lines, .{}));
    try std.testing.expectEqual(184, lines[0].bbox.w);
}

test "form suppression preserves crossing strokes and skips gaps in a broken rule" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 160, 160, 255);
    defer mask.deinit(a);
    for (70..73) |y| @memset(mask.rowMut(@intCast(y))[5..155], 0);
    for (5..155) |y| @memset(mask.rowMut(@intCast(y))[80..83], 0);
    for (70..73) |y| mask.rowMut(@intCast(y))[130] = 255;
    @memset(mask.rowMut(34)[80..83], 255);
    try suppressFormRules(a, &mask, 31, .{ .end = mask.height }, null, null);
    for (0..160) |y| {
        for (mask.row(@intCast(y)), 0..) |pixel, x| {
            const crossing = y >= 70 and y < 73 and x >= 80 and x < 83;
            try std.testing.expectEqual(@as(u8, if (crossing) 0 else 255), pixel);
        }
    }
}

test "pageseg drops isolated sloping rules but keeps underlined text" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 520, 90, 255);
    defer mask.deinit(a);
    for (10..490) |x| {
        const y = 5 + x / 32;
        for (y..y + 4) |row| {
            mask.rowMut(@intCast(row))[x] = 0;
            mask.rowMut(@intCast(row + 40))[x] = 0;
        }
    }
    for (44..57) |y| mask.rowMut(@intCast(y))[300] = 0;
    var lines = [_]types.TextLine{
        .{ .id = 0, .bbox = .{ .x = 0, .y = 5, .w = 500, .h = 20 }, .direction = .horizontal_lr },
        .{ .id = 1, .bbox = .{ .x = 0, .y = 44, .w = 500, .h = 21 }, .direction = .horizontal_lr },
    };
    var unfiltered = lines;
    try std.testing.expectEqual(2, try padDetectedLines(a, mask, .{ .suppress_rules = false }, &unfiltered, .{}));
    try std.testing.expectEqual(1, try padDetectedLines(a, mask, .{}, &lines, .{}));
    try std.testing.expectEqual(1, lines[0].id);
}

test "divider bounds exclude nearby text outside a double rule" {
    // The outer peaks exceed the shoulder threshold but are too sparse
    // to be dividers. Both bars have weak edges and a strong core.
    const votes = [_]u8{ 37, 34, 0, 27, 60, 26, 0, 25, 45, 30, 0, 39, 42 };
    const bounds = dividerBounds(&votes, 4, 45);
    try std.testing.expectEqual(3, bounds.start);
    try std.testing.expectEqual(9, bounds.end);
}

test "a broken sloping rule separates a spanning title from divided columns" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 600, 260, 255);
    defer mask.deinit(a);
    for (12..28) |y| @memset(mask.rowMut(@intCast(y))[160..440], 0);
    for (40..560) |x| {
        if (x >= 250 and x < 260) continue;
        const y: u32 = @intCast(54 - x / 40);
        mask.set(@intCast(x), y, 0);
        mask.set(@intCast(x), y + 1, 0);
    }
    for (60..240) |y| {
        const x: u32 = @intCast(300 + (y - 60) / 28);
        mask.set(x, @intCast(y), 0);
        mask.set(x + 1, @intCast(y), 0);
    }
    for ([_]usize{ 80, 160 }) |start| {
        for (start..start + 14) |y| {
            const row = mask.rowMut(@intCast(y));
            @memset(row[30..250], 0);
            @memset(row[350..570], 0);
        }
    }
    var lines: std.ArrayList(types.TextLine) = .empty;
    defer {
        for (lines.items) |line| line.deinit(a);
        lines.deinit(a);
    }
    try xyCutRecursive(a, &mask, 0, mask.width, 0, mask.height, 0, .{}, .{ .lines = &lines });
    try std.testing.expectEqual(5, lines.items.len);
    try std.testing.expect(lines.items[0].bbox.w >= 280);
    try std.testing.expect(lines.items[1].bbox.x < 300);
    try std.testing.expect(lines.items[3].bbox.x > 300);
    try std.testing.expectEqual(0, mask.at(300, 20));
    try std.testing.expectEqual(255, mask.at(221, 49));
}

test "a crossbar inside an unbroken grid does not create a heading" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 200, 150, 255);
    defer mask.deinit(a);
    for (0..mask.height) |y| mask.set(100, @intCast(y), 0);
    @memset(mask.rowMut(45), 0);
    try std.testing.expectEqual(0, aboveDivider(&mask, 0, 200, 0, 150, 100, 6, 24));
    try std.testing.expectEqual(0, mask.at(40, 45));
}

test "isolated broken binding shadows on either edge do not stretch text lines" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 400, 200, 255);
    defer mask.deinit(a);
    for (0..200) |y| {
        if (y % 5 == 0) continue;
        const x: u32 = @intCast(10 + y / 8);
        mask.set(x, @intCast(y), 0);
        mask.set(399 - x, @intCast(y), 0);
    }
    @memset(mask.rowMut(60)[100..300], 0);
    @memset(mask.rowMut(90)[40..150], 0);
    var counts: [400]u32 = undefined;
    maskBindingShadow(&mask, 31, true, &counts, null, 0);
    maskBindingShadow(&mask, 31, false, &counts, null, 0);
    try std.testing.expectEqual(255, mask.at(17, 61));
    try std.testing.expectEqual(255, mask.at(382, 61));
    try std.testing.expectEqual(0, mask.at(100, 60));
    try std.testing.expectEqual(0, mask.at(40, 90));
}

test "a narrow text column and a dense edge without a gutter survive shadow masking" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 400, 200, 255);
    defer mask.deinit(a);
    for (0..200) |y| {
        const row = mask.rowMut(@intCast(y));
        if (y % 20 < 13) @memset(row[20..55], 0);
        @memset(row[350..380], 0);
        @memset(row[310..330], 0);
    }
    var counts: [400]u32 = undefined;
    maskBindingShadow(&mask, 31, true, &counts, null, 0);
    maskBindingShadow(&mask, 31, false, &counts, null, 0);
    try std.testing.expectEqual(0, mask.at(25, 60));
    try std.testing.expectEqual(0, mask.at(360, 80));
}

test "xy cut keeps a wide word space and tall stem in one line" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 500, 144, 255);
    defer mask.deinit(a);
    for (12..132) |y| {
        const row = mask.rowMut(@intCast(y));
        @memset(row[12..205], 0);
        @memset(row[295..488], 0);
    }
    var lines: std.ArrayList(types.TextLine) = .empty;
    defer lines.deinit(a);
    for (0..2) |pass| {
        if (pass == 1) {
            for (12..132) |y| @memset(mask.rowMut(@intCast(y))[246..254], 0);
        }
        lines.clearRetainingCapacity();
        try xyCutRecursive(a, &mask, 0, mask.width, 0, mask.height, 0, .{}, .{ .lines = &lines });
        try std.testing.expectEqual(1, lines.items.len);
        try std.testing.expectEqual(476, lines.items[0].bbox.w);
    }
    try std.testing.expectEqual(0, mask.row(60)[250]);
}

test "xy cut keeps staggered columns with no shared blank row" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 500, 100, 255);
    defer mask.deinit(a);
    for (0..100) |y| {
        const row = mask.rowMut(@intCast(y));
        if (y < 30 or (y >= 50 and y < 80)) @memset(row[12..205], 0);
        if ((y >= 20 and y < 50) or y >= 70) @memset(row[295..488], 0);
    }
    var lines: std.ArrayList(types.TextLine) = .empty;
    defer lines.deinit(a);
    try xyCutRecursive(a, &mask, 0, mask.width, 0, mask.height, 0, .{}, .{ .lines = &lines });
    try std.testing.expectEqual(4, lines.items.len);
    try std.testing.expect(lines.items[1].bbox.x < lines.items[2].bbox.x);
}

test "aligned stems inside dense words do not erase or divide two lines" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 420, 160, 255);
    defer mask.deinit(a);
    for ([_]usize{ 12, 92 }) |start| {
        for (start..start + 56) |y| {
            const row = mask.rowMut(@intCast(y));
            @memset(row[10..202], 0);
            @memset(row[206..214], 0);
            @memset(row[218..410], 0);
        }
    }
    var lines: std.ArrayList(types.TextLine) = .empty;
    defer lines.deinit(a);
    try xyCutRecursive(a, &mask, 0, mask.width, 0, mask.height, 0, .{}, .{ .lines = &lines });
    try std.testing.expectEqual(2, lines.items.len);
    for (lines.items) |line| {
        try std.testing.expectEqual(400, line.bbox.w);
        try std.testing.expectEqual(0, mask.at(210, line.bbox.y));
    }
}

test "projection distinguishes a widening stem from equal-count offset ascenders" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 160, 100, 255);
    defer mask.deinit(a);
    for ([_]usize{ 12, 42, 72 }) |top| {
        for (top..top + 12) |y| @memset(mask.rowMut(@intCast(y))[48..112], 0);
    }
    for ([_]bool{ true, false }) |joined| {
        for ([_]usize{ 24, 54 }) |top| {
            for (top..top + 18) |y| {
                const row = mask.rowMut(@intCast(y));
                @memset(row, 255);
                const x: usize = if (joined or y < top + 9) 48 else 104;
                const width: usize = if (joined and y < top + 9) 10 else 8;
                @memset(row[x..][0..width], 0);
            }
        }
        var lines: std.ArrayList(types.TextLine) = .empty;
        defer lines.deinit(a);
        try extractHorizontalProjectionLines(a, mask, 40, 120, 8, 92, .{}, .{ .lines = &lines });
        try std.testing.expectEqual(@as(usize, if (joined) 1 else 3), lines.items.len);
    }
}

test "worn rules need long aligned strokes across irregular breaks" {
    var spans: [320]InkSpan = @splat(.{});
    @memset(spans[0..2], .{ .top = 5, .bottom = 9 });
    for (20..320) |x| {
        if (x == 96 or (x >= 145 and x < 150) or (x >= 260 and x < 263)) continue;
        const top: u32 = @intCast(4 + x / 64);
        spans[x] = .{ .top = top, .bottom = top + 4 };
    }
    try std.testing.expect(isRuleBand(&spans, 400, 8));
    const saved = spans[150];
    spans[150] = .{ .top = 11, .bottom = 12 };
    try std.testing.expect(!isRuleBand(&spans, 400, 8));
    spans[150] = saved;
    // An upright touching a horizontal stroke may belong to text.
    spans[210] = .{ .top = 4, .bottom = 12 };
    try std.testing.expect(!isRuleBand(&spans, 400, 8));
}

test "isolated dashed rules tolerate clipped ends and retain punctuation" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 240, 80, 255);
    defer mask.deinit(a);
    for (0..mask.width) |x| {
        // Twelve-pixel offset clips the first and last dashes.
        if ((x + 12) % 30 >= 26) continue;
        const top = 8 + x / 120;
        for (top..top + 8) |y| mask.set(@intCast(x), @intCast(y), 0);
    }
    // A dotted leader has regular spacing but no elongated strokes.
    for (30..38) |y| {
        for (0..20) |i| @memset(mask.rowMut(@intCast(y))[i * 12 ..][0..8], 0);
    }
    // A mixture of long dashes and a short mark is not a rule.
    for (54..62) |y| {
        const row = mask.rowMut(@intCast(y));
        for (0..8) |i| @memset(row[i * 30 ..][0..26], 0);
        @memset(row[98..116], 255);
    }
    const filtered = try segment(a, mask, .{ .mode = .block });
    defer filtered.deinit(a);
    try std.testing.expectEqual(2, filtered.lines.len);
    try std.testing.expect(filtered.lines[0].bbox.y > 20);
    const unfiltered = try segment(a, mask, .{ .mode = .block, .suppress_rules = false });
    defer unfiltered.deinit(a);
    try std.testing.expectEqual(3, unfiltered.lines.len);
}

test "a repeated word space is narrower than other gaps in the same rows" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 520, 150, 255);
    defer mask.deinit(a);
    for ([_]usize{ 50, 20 }) |height| {
        @memset(mask.pixels, 255);
        for ([_]usize{ 10, 80 }, [_]usize{ 150, 330 }) |top, space| {
            for (top..top + height) |y| {
                const row = mask.rowMut(@intCast(y));
                @memset(row[12..508], 0);
                @memset(row[space..][0..48], 255);
                @memset(row[242..278], 255);
            }
        }
        var lines: std.ArrayList(types.TextLine) = .empty;
        defer lines.deinit(a);
        try xyCutRecursive(a, &mask, 0, mask.width, 0, mask.height, 0, .{ .suppress_rules = false }, .{ .lines = &lines });
        if (height == 50) {
            try std.testing.expectEqual(2, lines.items.len);
            try std.testing.expectEqual(496, lines.items[0].bbox.w);
        } else {
            try std.testing.expectEqual(4, lines.items.len);
            try std.testing.expect(lines.items[1].bbox.x < lines.items[2].bbox.x);
        }
    }
}

test "broken binding hairlines preserve larger marks and rows touching text" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 400, 300, 255);
    defer mask.deinit(a);
    for (0..300) |y| {
        if (y % 5 >= 2) continue;
        const row = mask.rowMut(@intCast(y));
        const x = 12 + y / 18;
        @memset(row[x..][0..2], 0);
        // Same occupancy but alternating distant positions.
        row[if (y % 5 == 0) 351 else 390] = 0;
    }
    @memset(mask.rowMut(100)[20..40], 0);
    @memset(mask.rowMut(110)[65..160], 0);
    var counts: [400]u32 = undefined;
    maskBindingShadow(&mask, 31, true, &counts, null, 0);
    maskBindingShadow(&mask, 31, false, &counts, null, 0);
    try std.testing.expectEqual(255, mask.at(17, 90));
    try std.testing.expectEqual(0, mask.at(20, 100));
    try std.testing.expectEqual(0, mask.at(18, 110));
    try std.testing.expectEqual(0, mask.at(351, 90));
    try std.testing.expectEqual(0, mask.at(390, 91));
}

test "thin edge shadow bridges dropouts but sparse dots survive" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 400, 360, 255);
    defer mask.deinit(a);
    for (0..360) |y| {
        if (y < 180 and y % 2 == 0) mask.set(12, @intCast(y), 0);
        if (y % 12 == 0) mask.set(380, @intCast(y), 0);
    }
    var counts: [400]u32 = undefined;
    maskBindingShadow(&mask, 31, true, &counts, null, 0);
    maskBindingShadow(&mask, 31, false, &counts, null, 0);
    try std.testing.expectEqual(255, mask.at(12, 24));
    try std.testing.expectEqual(0, mask.at(380, 24));
}

test "overlapping stack retains valley evidence for both children only within the stack" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 100, 180, 0);
    defer mask.deinit(a);
    for ([_]u32{ 20, 60, 100 }) |y| @memset(mask.rowMut(y)[45..], 255);
    for ([_]u8{ 35, 0 }) |ink| {
        // A shallow central valley identifies four overlapping lines.
        // An empty row instead separates two independent tall headings.
        @memset(mask.rowMut(40), 255);
        @memset(mask.rowMut(40)[0..ink], 0);
        var lines: std.ArrayList(types.TextLine) = .empty;
        defer lines.deinit(a);
        for ([_]u32{ 0, 80, 120, 140, 160 }, [_]u32{ 80, 40, 20, 20, 20 }) |y, h| {
            try lines.append(a, .{
                .id = 0,
                .bbox = .{ .x = 0, .y = y, .w = 100, .h = h },
                .direction = .horizontal_lr,
            });
        }
        try splitMergedDoubleLines(a, mask, .{}, &lines);
        const count: usize = if (ink == 0) 2 else 4;
        try std.testing.expectEqual(count + 4, lines.items.len);
        for (lines.items[0..count], 0..) |line, i| {
            try std.testing.expectEqual(80 / count, line.bbox.h);
            try std.testing.expectEqual(i * (80 / count), line.bbox.y);
        }
        try std.testing.expectEqual(40, lines.items[count].bbox.h);
    }
}

test "a centered heading interrupts both reading directions at a break in the divider" {
    const a = std.testing.allocator;
    for ([_]types.TextDirection{ .horizontal_lr, .horizontal_rl }) |direction| {
        var mask = try Image.GrayImage.initFill(a, 600, 420, 255);
        defer mask.deinit(a);
        for (10..410) |y| {
            if (y >= 170 and y < 250) continue;
            @memset(mask.rowMut(@intCast(y))[299..302], 0);
        }
        for ([_]usize{ 30, 120, 270, 360 }) |start| {
            for (start..start + 18) |y| {
                const row = mask.rowMut(@intCast(y));
                @memset(row[30..260], 0);
                @memset(row[340..570], 0);
            }
        }
        for (194..222) |y| @memset(mask.rowMut(@intCast(y))[170..430], 0);

        // Separate marginalia must stay on their respective sides.
        for (198..216) |y| {
            const row = mask.rowMut(@intCast(y));
            @memset(row[30..70], 0);
            @memset(row[530..570], 0);
        }

        var lines: std.ArrayList(types.TextLine) = .empty;
        defer lines.deinit(a);
        try xyCutRecursive(a, &mask, 0, 600, 0, 420, 0, .{ .direction = direction }, .{ .lines = &lines });
        try std.testing.expectEqual(11, lines.items.len);
        try std.testing.expectEqual(direction == .horizontal_lr, lines.items[4].bbox.x < 300);
        try std.testing.expectEqual(direction == .horizontal_lr, lines.items[6].bbox.x > 300);
        try std.testing.expectEqual(260, lines.items[5].bbox.w);
        try std.testing.expectEqual(0, mask.at(300, 202));
        for ([_]usize{ 0, 7 }) |i| {
            try std.testing.expectEqual(direction == .horizontal_lr, lines.items[i].bbox.x < 300);
            try std.testing.expectEqual(direction == .horizontal_lr, lines.items[i + 2].bbox.x > 300);
            try std.testing.expect(lines.items[i + 1].bbox.y > lines.items[i + 2].bbox.y);
        }
    }
}

test "a damaged divider between two columns does not imply a spanning heading" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 600, 200, 255);
    defer mask.deinit(a);
    for (0..200) |y| {
        if (y < 70 or y >= 130) @memset(mask.rowMut(@intCast(y))[299..302], 0);
    }
    for (88..112) |y| {
        const row = mask.rowMut(@intCast(y));
        @memset(row[30..290], 0);
        @memset(row[310..570], 0);
        @memset(row[299..302], 0);
    }
    try std.testing.expect(nextDividerTitle(mask, 30, 570, 0, 200, 299, 302, 20, 6) == null);
}

test "scanner padding and isolated dust do not move a binding shadow into text" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 900, 500, 255);
    defer mask.deinit(a);
    for (0..500) |y| {
        const row = mask.rowMut(@intCast(y));
        if (y % 5 != 0) {
            const x = 110 + y / 14;
            @memset(row[x..][0..8], 0);
            @memset(row[900 - x - 8 ..][0..8], 0);
        }
        if (y % 40 < 20) @memset(row[220..680], 0);
    }
    mask.set(1, 0, 0);
    mask.set(898, 0, 0);
    @memset(mask.rowMut(200)[150..750], 0);
    var counts: [900]u32 = undefined;
    maskBindingShadow(&mask, 31, true, &counts, null, 0);
    maskBindingShadow(&mask, 31, false, &counts, null, 0);
    for (0..500) |y| {
        const row = mask.row(@intCast(y));
        try std.testing.expect(std.mem.indexOfScalar(u8, row[110..150], 0) == null);
        try std.testing.expect(std.mem.indexOfScalar(u8, row[750..790], 0) == null);
        if (y % 40 < 20) try std.testing.expectEqual(0, row[220]);
    }
    try std.testing.expectEqual(0, mask.at(150, 200));
    try std.testing.expectEqual(0, mask.at(749, 200));
}

test "padded margins retain a partial stroke and do not displace an existing edge gutter" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 900, 400, 255);
    defer mask.deinit(a);
    for (0..400) |y| {
        const row = mask.rowMut(@intCast(y));
        // The scanner edge is already in range. Moving the gutter by
        // the leading whitespace would move it into the first column.
        @memset(row[40..48], 0);
        if (y % 30 < 20) @memset(row[100..220], 0);
        if (y < 180) row[770] = 0;
    }
    var counts: [900]u32 = undefined;
    maskBindingShadow(&mask, 31, true, &counts, null, 0);
    maskBindingShadow(&mask, 31, false, &counts, null, 0);
    try std.testing.expectEqual(255, mask.at(40, 30));
    try std.testing.expectEqual(0, mask.at(100, 30));
    try std.testing.expectEqual(0, mask.at(770, 30));
}

test "a curved edge rule has a local gutter even when text enters the fixed gutter" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 800, 300, 255);
    defer mask.deinit(a);
    for (0..300) |y| {
        const row = mask.rowMut(@intCast(y));
        const x = 15 + @min(y, 300 - y) / 10;
        // Text enters the fixed 62..93 gutter on most rows.
        if (y % 20 < 16) @memset(row[70..730], 0);
        if (y % 4 == 0) continue;
        @memset(row[x..][0..3], 0);
        @memset(row[800 - x - 3 ..][0..3], 0);
    }
    // Horizontal strokes cross each rule. A detached mark also sits
    // inside the old edge band but outside the rule's path.
    @memset(mask.rowMut(101)[25..775], 0);
    mask.set(56, 120, 0);
    mask.set(743, 120, 0);
    var counts: [800]u32 = undefined;
    maskBindingShadow(&mask, 31, true, &counts, null, 0);
    maskBindingShadow(&mask, 31, false, &counts, null, 0);
    for (0..300) |y| {
        const row = mask.row(@intCast(y));
        const x = 15 + @min(y, 300 - y) / 10;
        const color: u8 = if (y == 101) 0 else 255;
        try std.testing.expectEqual(color, row[x]);
        try std.testing.expectEqual(color, row[799 - x]);
        if (y % 20 < 16) try std.testing.expectEqual(0, row[70]);
    }
    try std.testing.expectEqual(0, mask.at(56, 120));
    try std.testing.expectEqual(0, mask.at(743, 120));
}

test "two short rows ending in isolated stems do not form a curved rule" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 720, 112, 255);
    defer mask.deinit(a);
    for ([_]usize{ 8, 64 }, [_]usize{ 15, 34 }) |top, x| {
        for (top..top + 34) |y| {
            const row = mask.rowMut(@intCast(y));
            @memset(row[x..][0..3], 0);
            @memset(row[80..640], 0);
            @memset(row[720 - x - 3 ..][0..3], 0);
        }
    }
    var counts: [720]u32 = undefined;
    maskBindingShadow(&mask, 31, true, &counts, null, 0);
    maskBindingShadow(&mask, 31, false, &counts, null, 0);
    for ([_]usize{ 8, 64 }, [_]usize{ 15, 34 }) |top, x| {
        const row = mask.row(@intCast(top));
        try std.testing.expectEqual(0, row[x]);
        try std.testing.expectEqual(0, row[719 - x]);
    }
}

test "curved rule evidence distinguishes dispersed dropouts from a compact margin mark" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 960, 600, 255);
    defer mask.deinit(a);
    // Same number and thickness of observations on both sides. Only
    // the left stroke persists across the page.
    for (0..150) |i| {
        mask.set(@intCast(120 + i / 10), @intCast((i / 10) * 40 + i % 10), 0);
        mask.set(@intCast(840 - i / 10), @intCast(225 + i), 0);
    }
    var counts: [960]u32 = undefined;
    maskBindingShadow(&mask, 31, true, &counts, null, 0);
    maskBindingShadow(&mask, 31, false, &counts, null, 0);
    for (0..150) |i| {
        try std.testing.expectEqual(255, mask.at(@intCast(120 + i / 10), @intCast((i / 10) * 40 + i % 10)));
        try std.testing.expectEqual(0, mask.at(@intCast(840 - i / 10), @intCast(225 + i)));
    }
}

test "disconnected list bullets in an inset margin survive curved rule removal" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 960, 600, 255);
    defer mask.deinit(a);
    for (0..30) |i| {
        for (0..5) |dy| {
            const row = mask.rowMut(@intCast(i * 20 + dy));
            @memset(row[120..125], 0);
            @memset(row[180..700], 0);
        }
    }
    var counts: [960]u32 = undefined;
    maskBindingShadow(&mask, 31, true, &counts, null, 0);
    for (0..30) |i| try std.testing.expectEqual(0, mask.at(122, @intCast(i * 20 + 2)));
}

test "a two-degree divider still splits tall pages in either direction" {
    const a = std.testing.allocator;
    for ([_]bool{ false, true }) |reverse| {
        var page = try Image.GrayImage.initFill(a, 1600, 1680, 245);
        defer page.deinit(a);

        // A 64 px sweep at this resolution leaves no wide vertical gutter.
        for (40..1640) |y| {
            const dx = (y - 40) / 25;
            const x = if (reverse) 832 - dx else 768 + dx;
            @memset(page.rowMut(@intCast(y))[x..][0..3], 15);
        }
        for (0..26) |line| {
            const top = 60 + line * 60;
            for (top..top + 24) |y| {
                const row = page.rowMut(@intCast(y));
                for (0..7) |word| {
                    @memset(row[60 + word * 100 ..][0..70], 20);
                    @memset(row[850 + word * 100 ..][0..70], 20);
                }
            }
        }
        const seg = try segment(a, page, .{});
        defer seg.deinit(a);
        try std.testing.expectEqual(52, seg.lines.len);
        for (seg.lines[0..26], seg.lines[26..]) |left, right| {
            try std.testing.expect(left.bbox.x + left.bbox.w < 768);
            try std.testing.expect(right.bbox.x > 834);
        }
    }
}

test "vector divider votes match scalar projections at both edges" {
    const width = 73;
    const samples = 200;
    var mask: [samples * width]u8 = undefined;
    for (&mask, 0..) |*value, i| value.* = @intFromBool(i % 7 != 0);
    for ([_]i32{ -40, -4, 0, 4, 40 }) |slope| {
        var votes: [width]u8 = undefined;
        const peak = dividerPeak(&votes, &mask, slope);
        var expected: [width]u8 = @splat(0);
        for (0..samples) |s| {
            const shift = @divTrunc(slope * @as(i32, @intCast(s)), samples - 1);
            for (&expected, 0..) |*v, x| {
                const xi = @as(i32, @intCast(x)) + shift;
                if (xi >= 0 and xi < width) v.* += mask[s * width + @as(usize, @intCast(xi))];
            }
        }
        try std.testing.expectEqualSlices(u8, &expected, &votes);
        try std.testing.expectEqual(std.mem.max(u8, &expected), peak.count);
        try std.testing.expectEqual(peak.count, votes[peak.x]);
    }
}

test "local projections separate sloping rows only with consistent drift" {
    const a = std.testing.allocator;
    for ([_]usize{ 2, 5 }) |count| {
        for ([_]enum { rising, falling, chevron }{ .rising, .falling, .chevron }) |shape| {
            var page = try Image.GrayImage.initFill(a, 940, 240, 245);
            defer page.deinit(a);
            for (0..900) |x| {
                if (x % 30 >= 20) continue;
                const offset = switch (shape) {
                    .rising => (899 - x) / 40,
                    .falling => x / 40,
                    .chevron => @min(x, 899 - x) / 20,
                };
                // A 22 px sweep fills the 12 px gaps in the full projection.
                for (0..count) |i| {
                    const top = 20 + offset + i * 36;
                    for (top..top + 24) |y| page.set(@intCast(x + 20), @intCast(y), 15);
                }
            }
            const seg = try segment(a, page, .{ .mode = .column });
            defer seg.deinit(a);
            if (shape == .chevron) {
                // A repeated ornament has opposite drift at its two ends.
                try std.testing.expectEqual(1, seg.lines.len);
                continue;
            }
            try std.testing.expectEqual(count, seg.lines.len);
            for (seg.lines, 0..) |line, i| {
                const points = line.boundary.?;
                try std.testing.expect((points[0].y < points[1].y) == (shape == .falling));
                const center = 43 + i * 36;
                try std.testing.expect(line.bbox.w >= 890);
                try std.testing.expect(line.bbox.y <= center and line.bbox.y + line.bbox.h > center);
            }
        }
    }
}

test "sloping pair estimates its pitch across printed columns despite an empty outer strip" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 1200, 100, 255);
    defer mask.deinit(a);
    for ([_]bool{ false, true }) |mirror| {
        @memset(mask.pixels, 255);
        for (0..780) |x| {
            if (x % 30 >= 20) continue;
            const col: u32 = @intCast(if (mirror) 1199 - x else x);
            for ([_]usize{ 8, 48 }) |offset| {
                const top = offset + x / 30;
                for (top..top + 24) |y| mask.set(col, @intCast(y), 0);
            }
        }
        // Dust at the opposite edge does not establish text width.
        mask.set(if (mirror) 0 else 1199, 48, 0);
        var lines: std.ArrayList(types.TextLine) = .empty;
        defer {
            for (lines.items) |line| line.deinit(a);
            lines.deinit(a);
        }
        try lines.append(a, .{ .id = 0, .bbox = .{ .x = 0, .y = 0, .w = 1200, .h = 100 } });
        try separateSlopingLines(a, mask, .{}, &lines);
        try std.testing.expectEqual(2, lines.items.len);
        for (lines.items) |line| {
            const points = line.boundary.?;
            try std.testing.expectEqual(1200, line.bbox.w);
            try std.testing.expectEqual(mirror, points[0].y > points[1].y);
            try std.testing.expectApproxEqAbs(@as(f32, 40), points[3].y - points[0].y, 1);
        }
    }
}

test "sloping pair fits the body and assigns a detached upright to its own strip" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 1200, 100, 255);
    defer mask.deinit(a);
    // At 720 px the outer strip is empty. At 840 and 960 it
    // contributes to the fit even though the mark is far away.
    for ([_]usize{ 720, 840, 960 }) |extent| {
        for ([_]bool{ false, true }) |mirror| {
            for ([_]u32{ 1, 11, 16 }) |height| {
                const width: u32 = if (height == 16) 14 else 6;
                @memset(mask.pixels, 255);
                for (0..extent) |x| {
                    if (x % 30 >= 20) continue;
                    const col: u32 = @intCast(if (mirror) 1199 - x else x);
                    for ([_]usize{ 8, 48 }) |offset| {
                        const top = offset + x * 24 / 780;
                        for (top..@min(mask.height, top + 24)) |y| mask.set(col, @intCast(y), 0);
                    }
                }
                const start: u32 = if (mirror) 60 - width else 1140;
                const top = 56 - height / 2;
                for (top..top + height) |y| @memset(mask.rowMut(@intCast(y))[start .. start + width], 0);
                var lines: std.ArrayList(types.TextLine) = .empty;
                defer {
                    for (lines.items) |line| line.deinit(a);
                    lines.deinit(a);
                }
                try lines.append(a, .{ .id = 0, .bbox = .{ .x = 0, .y = 0, .w = 1200, .h = 100 } });
                try separateSlopingLines(a, mask, .{}, &lines);
                try std.testing.expectEqual(2, lines.items.len);
                lines.shrinkRetainingCapacity(try padDetectedLines(a, mask, .{}, lines.items, .{}));
                try std.testing.expectEqual(2, lines.items.len);
                for (lines.items, 0..) |*line, i| {
                    const points = line.boundary.?;
                    sloping.fit(points, &line.bbox, mask.height);
                    const b = line.bbox;
                    if (height == 1 or i == 1) {
                        try std.testing.expect(b.x >= start + width or b.x + b.w <= start);
                    } else {
                        try std.testing.expect(b.x <= start and b.x + b.w >= start + width);
                        var strip = try sloping.crop(a, mask, points, b);
                        defer strip.deinit(a);
                        var mass: u32 = 0;
                        for (start..start + width) |x| {
                            for (0..strip.height) |y| mass += 255 - strip.at(@intCast(x - b.x), @intCast(y));
                            const first = sloping.firstRow(points, @intCast(x));
                            try std.testing.expect(first <= top and first + sloping.stripHeight(points) >= top + height);
                        }
                        try std.testing.expectEqual(255 * width * height, mass);
                    }
                }
            }
        }
    }
}

test "sloping edge recovery excludes cut strokes and separate blocks" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 600, 110, 255);
    defer mask.deinit(a);
    const points = [_]Point{
        .{ .x = 0, .y = 20 },   .{ .x = 600, .y = 50 },
        .{ .x = 600, .y = 90 }, .{ .x = 0, .y = 60 },
    };
    const Kind = enum { glyph, crossing, block };
    for (std.enums.values(Kind)) |kind| {
        @memset(mask.pixels, 255);
        for (40..55) |y| @memset(mask.rowMut(@intCast(y))[20..400], 0);
        // The provisional band ends at 60. The fitted strip ends
        // around 87 here. A crossing is only a fragment of a note.
        const bottom: u32 = if (kind == .crossing) 97 else 82;
        const right: u32 = if (kind == .block) 590 else 546;
        for (66..bottom) |y| @memset(mask.rowMut(@intCast(y))[540..right], 0);
        var lines = [_]types.TextLine{.{ .id = 0, .bbox = .{ .x = 0, .y = 20, .w = 600, .h = 40 }, .boundary = try a.dupe(Point, &points) }};
        const kept = try padDetectedLines(a, mask, .{}, &lines, .{});
        defer for (lines[0..kept]) |line| line.deinit(a);
        try std.testing.expectEqual(1, kept);
        const b = lines[0].bbox;
        try std.testing.expectEqual(kind == .glyph, b.x + b.w >= right);
    }
}

test "a clipped mark cannot extend an established paragraph into a closing line" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 120, 80, 255);
    defer mask.deinit(a);
    for ([_]usize{ 3, 27, 51, 75 }) |start| {
        for (start..@min(80, start + 14)) |y| {
            for (0..120) |x| if (x % 12 < 8) {
                mask.set(@intCast(x), @intCast(y), 0);
            };
        }
    }
    var local: [80]u32 = undefined;
    var gaps: [80]LocalGap = undefined;
    _ = projectStrip(mask, 0, 0, 120, .{}, &local, &gaps, true);
    try std.testing.expect(LocalGap.first(gaps[17..27]) != null);
    try std.testing.expect(LocalGap.first(gaps[41..51]) != null);
    try std.testing.expect(LocalGap.first(gaps[65..]) == null);
}

test "only a confirmed sloping paragraph can recover a clipped outer body" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 900, 120, 255);
    defer mask.deinit(a);
    const Kind = enum { clipped, detached, middle, too_short };
    for ([_]bool{ false, true }) |flip| {
        for (std.enums.values(Kind)) |kind| {
            @memset(mask.pixels, 255);
            for (0..900) |x| {
                if (x % 30 >= 20) continue;
                for (0..3) |i| {
                    const top = i * 24 + x / 300 * 7;
                    for (top..top + 14) |dy| {
                        if (x >= 600) {
                            if (kind == .middle and i == 1 and dy >= top + 5) continue;
                            if (kind == .detached and dy >= 66) continue;
                            if (kind == .too_short and dy >= 62 and dy < 65) continue;
                        }
                        mask.set(@intCast(x), @intCast(if (flip) 86 - dy else 20 + dy), 0);
                    }
                }
            }
            var lines: std.ArrayList(types.TextLine) = .empty;
            defer {
                for (lines.items) |line| line.deinit(a);
                lines.deinit(a);
            }
            try lines.append(a, .{ .id = 0, .bbox = .{ .x = 0, .y = 20, .w = 900, .h = 67 } });
            try separateSlopingLines(a, mask, .{}, &lines);
            if (kind == .clipped) {
                try std.testing.expectEqual(3, lines.items.len);
                for (lines.items) |l| try std.testing.expect(l.boundary != null);
            } else try std.testing.expectEqual(1, lines.items.len);
        }
    }
}

test "sloping rows survive a narrow waist and clipped outer corners" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 900, 160, 255);
    defer mask.deinit(a);
    for ([_]bool{ false, true }) |broken| {
        @memset(mask.pixels, 255);
        for (0..900) |x| {
            if (x % 30 >= 20) continue;
            for (0..3) |i| {
                const top = 10 + x / 30 + 40 * i;
                for (top..top + 24) |y| {
                    if (x < 300 and y == 66 and (broken or x % 30 >= 9)) continue;
                    mask.set(@intCast(x), @intCast(y), 0);
                }
            }
        }
        var lines: std.ArrayList(types.TextLine) = .empty;
        defer {
            for (lines.items) |line| line.deinit(a);
            lines.deinit(a);
        }
        // Earlier horizontal cuts excluded the top left and bottom
        // right. The middle strip still contains all three bodies.
        try lines.append(a, .{ .id = 0, .bbox = .{ .x = 0, .y = 20, .w = 900, .h = 114 } });
        try separateSlopingLines(a, mask, .{}, &lines);
        if (broken) {
            try std.testing.expectEqual(1, lines.items.len);
            continue;
        }
        try std.testing.expectEqual(3, lines.items.len);
        for (lines.items, 0..) |line, i| {
            const points = line.boundary.?;
            const y: f32 = @floatFromInt(10 + i * 40);
            try std.testing.expect(points[0].y <= y and points[3].y >= y + 24);
            try std.testing.expect(points[1].y <= y + 30 and points[2].y >= y + 54);
        }
    }
}

test "parallel rules cannot establish a two-line paragraph" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 900, 48, 255);
    defer mask.deinit(a);
    for (0..900) |x| {
        for ([_]usize{ 0, 24 }) |offset| {
            const top = offset + x / 75;
            for (top..top + 12) |y| mask.set(@intCast(x), @intCast(y), 0);
        }
    }
    var lines: std.ArrayList(types.TextLine) = .empty;
    defer {
        for (lines.items) |line| line.deinit(a);
        lines.deinit(a);
    }
    try lines.append(a, .{ .id = 0, .bbox = .{ .x = 0, .y = 0, .w = mask.width, .h = mask.height } });
    try separateSlopingLines(a, mask, .{}, &lines);
    try std.testing.expectEqual(1, lines.items.len);
}

test "a sloping line can share a band with a short ending after a horizontal cut" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 600, 90, 255);
    defer mask.deinit(a);
    const Kind = enum { ending, centered, absent, stem, unrelated };
    for ([_]bool{ false, true }) |mirror| {
        for (std.enums.values(Kind)) |kind| {
            @memset(mask.pixels, 255);
            for (0..600) |x| {
                if (x % 30 >= 18) continue;
                const col: u32 = @intCast(if (mirror) 599 - x else x);
                const top = 2 + x / 50;
                for ([_]usize{ 0, 30 }) |offset| {
                    for (top + offset..top + offset + 16) |y| mask.set(col, @intCast(y), 0);
                }
                if (kind == .absent) continue;
                if (kind == .centered) {
                    if (x < 255 or x >= 345) continue;
                } else if (x >= 120) continue;
                const start = if (kind == .stem) top + 46 else top + 60;
                for (start..top + 76) |y| mask.set(col, @intCast(y), 0);
            }
            var lines: std.ArrayList(types.TextLine) = .empty;
            defer {
                for (lines.items) |line| line.deinit(a);
                lines.deinit(a);
            }
            const prev = types.BBox{ .x = 0, .y = 0, .w = if (kind == .unrelated) 240 else 600, .h = 32 };
            try lines.append(a, .{ .id = 0, .bbox = prev });
            try lines.append(a, .{ .id = 1, .bbox = .{ .x = 0, .y = 32, .w = 600, .h = 52 } });
            try separateSlopingLines(a, mask, .{}, &lines);
            try std.testing.expectEqual(prev, lines.items[0].bbox);
            try std.testing.expect(lines.items[0].boundary == null);
            if (kind == .ending or kind == .centered) {
                try std.testing.expectEqual(3, lines.items.len);
                const points = lines.items[1].boundary.?;
                try std.testing.expectEqual(mirror, points[0].y > points[1].y);
                const end = lines.items[2].bbox;
                const center: u32 = if (kind == .centered) 300 else if (mirror) 540 else 60;
                try std.testing.expect(end.x <= center and center < end.x + end.w and end.w < 200);
                try std.testing.expect(end.y >= 48 and end.y <= 66);
            } else try std.testing.expectEqual(2, lines.items.len);
        }
    }
}

test "a short closing line stays separate from the low end of the preceding row" {
    const a = std.testing.allocator;
    for ([_]bool{ false, true }) |mirror| {
        var page = try Image.GrayImage.initFill(a, 940, 240, 245);
        defer page.deinit(a);
        for (0..900) |x| {
            if (x % 30 >= 20) continue;
            const u = if (mirror) 899 - x else x;
            for (0..5) |i| {
                if (i == 4 and u >= 180) continue;
                const top = 20 + u / 40 + i * 36;
                for (top..top + 24) |y| page.set(@intCast(x + 20), @intCast(y), 15);
            }
        }
        // The period is too small to vote for a column of body text.
        const dot: usize = if (mirror) 725 else 204;
        for (187..192) |y| @memset(page.rowMut(@intCast(y))[dot..][0..5], 15);
        const seg = try segment(a, page, .{ .mode = .column });
        defer seg.deinit(a);
        try std.testing.expectEqual(5, seg.lines.len);
        try std.testing.expect(seg.lines[3].bbox.w >= 890);
        const last = seg.lines[4].bbox;
        try std.testing.expect(last.x <= dot and last.x + last.w >= dot + 5);
        try std.testing.expect(last.w >= 170 and last.w <= 220);
        try std.testing.expect(last.y <= 164 and last.y + last.h >= 191);
        if (mirror) {
            try std.testing.expect(last.x <= 740 and last.x + last.w >= 910);
        } else {
            try std.testing.expect(last.x <= 20 and last.x + last.w >= 190);
        }
    }
}

test "a continuous stem below a sloping row is not a closing line" {
    const a = std.testing.allocator;
    var page = try Image.GrayImage.initFill(a, 300, 150, 255);
    defer page.deinit(a);
    // A solid stem extends across the predicted boundary at y=110.
    // It has support below the gap but no valley within its own span.
    for (80..145) |y| @memset(page.rowMut(@intCast(y))[20..60], 0);
    var scratch: [150]u32 = undefined;
    try std.testing.expect(closingLine(page, .{ .x = 0, .y = 0, .w = 300, .h = 150 }, 70, 80, 40, .{}, &scratch) == null);
}

test "sloping paragraph owns each boundary through partial allocation and frame translation" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 300, 130, 255);
    defer mask.deinit(a);
    for (0..300) |x| for (0..4) |i| {
        const top = i * 30 + x / 20;
        for (top..top + 20) |y| mask.set(@intCast(x), @intCast(y), 0);
    };
    try std.testing.checkAllAllocationFailures(a, struct {
        fn run(alloc: std.mem.Allocator, img: Image.GrayImage) !void {
            var lines: std.ArrayList(types.TextLine) = .empty;
            defer {
                for (lines.items) |l| l.deinit(alloc);
                lines.deinit(alloc);
            }
            try lines.append(alloc, .{ .id = 0, .bbox = .{ .x = 0, .y = 0, .w = 300, .h = 124 } });
            try separateSlopingLines(alloc, img, .{}, &lines);
            try std.testing.expectEqual(4, lines.items.len);
            const page = AlignedPage{ .image = img };
            for (lines.items) |*l| {
                const p = l.boundary orelse return error.MissingBoundary;
                try std.testing.expect(p[1].y > p[0].y);
                const before = p[0];
                page.restore(l, 13, 19);
                try std.testing.expectEqual(before.x + 13, p[0].x);
                try std.testing.expectEqual(before.y + 19, p[0].y);
            }
        }
    }.run, .{mask});
}

test "layout shear maps pixel centers in either direction and clears vacated rows" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.init(a, 11, 4);
    defer mask.deinit(a);
    for ([_]f32{ -1, 1 }) |slope| {
        for (mask.pixels, 0..) |*p, i| p.* = @intCast(i);
        shearMask(&mask, slope);
        for (0..4) |y| for (0..11) |x| {
            const delta = @as(i32, @intCast(x)) - 5;
            const source = @as(i32, @intCast(y)) + if (slope > 0) delta else -delta;
            const expected: u8 = if (source < 0 or source >= 4) 255 else @intCast(@as(usize, @intCast(source)) * 11 + x);
            try std.testing.expectEqual(expected, mask.at(@intCast(x), @intCast(y)));
        };
    }
}

test "film inserts must be small and fully enclosed even at corners" {
    const a = std.testing.allocator;
    var bin = try Image.GrayImage.initFill(a, 80, 80, 0);
    defer bin.deinit(a);
    var runs: std.ArrayList(usize) = .empty;
    defer runs.deinit(a);
    var seen: [400]bool = @splat(true);
    // A bright counter in the film and a second one connected to
    // the edge of the photograph by just a diagonal chain.
    for (2..6) |y| {
        @memset(seen[y * 20 + 2 ..][0..4], false);
        @memset(seen[y * 20 + 12 ..][0..4], false);
    }
    seen[20 + 11] = false;
    seen[10] = false;
    // A full width page inside the film has no path to the outside.
    for (9..18) |y| @memset(seen[y * 20 + 1 ..][0..18], false);
    try maskFilmInserts(a, &bin, 0, 0, 20, 20, &seen, &runs);
    for (0..80) |y| for (0..80) |x| {
        const counter = x >= 8 and x < 24 and y >= 8 and y < 24;
        try std.testing.expectEqual(@as(u8, if (counter) 255 else 0), bin.at(@intCast(x), @intCast(y)));
    };
}

test "a text flank entering the search window is not a parallel divider" {
    var votes: [61]u8 = @splat(0);
    @memset(votes[29..32], 140);
    @memset(votes[8..14], 100);
    @memset(votes[48..56], 99);
    @memset(votes[36..40], 120);
    const bars = dividerBounds(&votes, 30, 90);
    try std.testing.expectEqual(29, bars.start);
    try std.testing.expectEqual(39, bars.end);
}

test "vertical trace preserves crossings, diagonal strokes and repeated short stems" {
    const a = std.testing.allocator;
    var bin = try Image.GrayImage.initFill(a, 480, 360, 255);
    defer bin.deinit(a);
    for (20..340) |y| {
        const row = bin.rowMut(@intCast(y));
        const rule = 64 - y / 24;
        @memset(row[rule..][0..3], 0);
        @memset(row[130 + y / 2 ..][0..2], 0);
        if (y % 12 < 9) @memset(row[400..403], 0);
    }
    for (130..133) |y| @memset(bin.rowMut(@intCast(y))[16..96], 0);
    clearVerticalRules(&bin);
    for (20..340) |y| {
        const row = bin.row(@intCast(y));
        try std.testing.expectEqual(@as(u8, if (y >= 130 and y < 133) 0 else 255), row[64 - y / 24]);
        try std.testing.expectEqual(0, row[130 + y / 2]);
        if (y % 12 < 9) try std.testing.expectEqual(0, row[400]);
    }
}

test "tightening drops empty rule bands without losing a narrow exclamation mark" {
    const a = std.testing.allocator;
    var bin = try Image.GrayImage.initFill(a, 320, 180, 255);
    defer bin.deinit(a);
    for (0..180) |y| {
        const x = 268 + y / 30;
        @memset(bin.rowMut(@intCast(y))[x..][0..3], 0);
    }
    // The middle band has only isolated specks after border removal.
    bin.set(10, 72, 0);
    bin.set(190, 80, 0);
    for (126..151) |y| @memset(bin.rowMut(@intCast(y))[32..35], 0);
    for (156..160) |y| @memset(bin.rowMut(@intCast(y))[32..35], 0);
    var lines: [3]types.TextLine = undefined;
    for (&lines, 0..) |*line, i| {
        line.* = .{ .id = @intCast(i), .bbox = .{ .x = 0, .y = @intCast(60 * i), .w = 320, .h = 60 }, .direction = .horizontal_lr };
    }
    clearVerticalRules(&bin);
    try std.testing.expectEqual(1, try padDetectedLines(a, bin, .{}, &lines, .{}));
    try std.testing.expectEqual(2, lines[0].id);
    try std.testing.expect(lines[0].bbox.x + lines[0].bbox.w < 60);
}

test "short aligned fragments do not veto a long rule or count as support" {
    var spans: [400]InkSpan = @splat(.{ .top = 3, .bottom = 7 });
    for ([_]usize{ 180, 185, 190, 195 }) |i| spans[i] = .{};
    try std.testing.expect(continuousRule(&spans, 8));
    // Even an excluded fragment must not leave the rule corridor.
    spans[188] = .{ .top = 8, .bottom = 10 };
    try std.testing.expect(!continuousRule(&spans, 8));
    spans[188] = .{ .top = 3, .bottom = 7 };
    for ([_]usize{ 200, 205, 210, 215, 220, 225 }) |i| spans[i] = .{};
    try std.testing.expect(!continuousRule(&spans, 8));
}

test "cleared film margins do not count against interrupted binding shadows" {
    const a = std.testing.allocator;
    var gray = try Image.GrayImage.initFill(a, 960, 640, 230);
    defer gray.deinit(a);
    for (0..110) |y| {
        @memset(gray.rowMut(@intCast(y)), 15);
        @memset(gray.rowMut(@intCast(639 - y)), 15);
    }
    for (130..510) |y| {
        if (y % 48 < 6) continue;
        const row = gray.rowMut(@intCast(y));
        @memset(row[8..11], 0);
        @memset(row[46..49], 0);
    }
    // A short upright in the other margin is not a page shadow.
    for (300..350) |y| @memset(gray.rowMut(@intCast(y))[934..936], 0);
    var mask = try gray.clone(a);
    defer mask.deinit(a);
    for (mask.pixels) |*px| px.* = if (px.* < 145) 0 else 255;
    const paper = try maskDarkPageBorders(a, gray, &mask, false);
    try std.testing.expect(paper.end - paper.start < 420);
    try suppressFormRules(a, &mask, 31, paper, null, null);
    for (130..510) |y| {
        try std.testing.expectEqual(255, mask.at(8, @intCast(y)));
        try std.testing.expectEqual(255, mask.at(47, @intCast(y)));
    }
    try std.testing.expectEqual(0, mask.at(935, 330));
}

test "binding bands follow sloping exposure edges and leave inside text intact" {
    const a = std.testing.allocator;
    var gray = try Image.GrayImage.initFill(a, 720, 480, 225);
    defer gray.deinit(a);
    var mask = try Image.GrayImage.initFill(a, 720, 480, 255);
    defer mask.deinit(a);
    for (0..480) |y| {
        const left = y / 12;
        const right = 720 - (39 - left);
        const src = gray.rowMut(@intCast(y));
        @memset(src[0..left], 255);
        @memset(src[right..], 255);
        const row = mask.rowMut(@intCast(y));
        for ([_]usize{ 8, 51 }) |x| {
            @memset(row[left + x ..][0..3], 0);
            @memset(row[right - x - 3 ..][0..3], 0);
        }
        if (y % 40 < 22) @memset(row[left + 104 .. right - 104], 0);
    }
    var counts: [720]u32 = undefined;
    maskBindingShadow(&mask, 31, true, &counts, gray, 0);
    maskBindingShadow(&mask, 31, false, &counts, gray, 0);
    for (0..480) |y| {
        const left = y / 12;
        const right = 720 - (39 - left);
        const row = mask.row(@intCast(y));
        try std.testing.expect(std.mem.allEqual(u8, row[0 .. left + 104], 255));
        try std.testing.expect(std.mem.allEqual(u8, row[right - 104 ..], 255));
        if (y % 40 < 22) try std.testing.expect(std.mem.allEqual(u8, row[left + 104 .. right - 104], 0));
    }
}

test "a drifting second binding stroke needs one consistent full-width gutter" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 480, 300, 255);
    defer mask.deinit(a);
    for (0..300) |y| {
        const row = mask.rowMut(@intCast(y));
        @memset(row[12..19], 0);
        const x = 59 + y / 50;
        @memset(row[x..][0..4], 0);
        @memset(row[100..150], 0);
        // Mirror both strokes. On alternate rows, the inner text
        // starts too near for any common 31-pixel gutter.
        @memset(row[461..468], 0);
        @memset(row[480 - x - 4 ..][0..4], 0);
        @memset(row[330..(if (y % 2 == 0) @as(usize, 390) else 380)], 0);
    }
    var counts: [480]u32 = undefined;
    maskBindingShadow(&mask, 31, true, &counts, null, 0);
    maskBindingShadow(&mask, 31, false, &counts, null, 0);
    for (0..300) |y| {
        const row = mask.row(@intCast(y));
        try std.testing.expect(std.mem.allEqual(u8, row[0..100], 255));
        try std.testing.expect(std.mem.allEqual(u8, row[100..150], 0));
        try std.testing.expectEqual(0, row[465]);
        try std.testing.expectEqual(0, row[480 - 59 - y / 50 - 1]);
    }
}

test "a page border can conceal a separate interrupted binding crease" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 840, 480, 255);
    defer mask.deinit(a);
    for (0..480) |y| {
        const row = mask.rowMut(@intCast(y));
        @memset(row[15..23], 0);
        @memset(row[817..825], 0);
        if (y % 24 < 10) {
            const x = 128 + y / 60;
            @memset(row[x..][0..3], 0);
            @memset(row[840 - x - 3 ..][0..3], 0);
        }
        // The right-hand stroke borders a text column. Avoid breaking
        // that stroke into short pieces where it passes between lines.
        if (y % 24 >= 10) @memset(row[250..690], 0);
    }
    var counts: [840]u32 = undefined;
    maskBindingShadow(&mask, 31, true, &counts, null, 0);
    maskBindingShadow(&mask, 31, false, &counts, null, 0);
    for (0..480) |y| {
        const row = mask.row(@intCast(y));
        try std.testing.expect(std.mem.allEqual(u8, row[0..250], 255));
        try std.testing.expectEqual(255, row[820]);
        if (y % 24 < 10) try std.testing.expectEqual(0, row[840 - 128 - y / 60 - 1]);
    }
}

test "long horizontal stroke fragments exclude labels, strokes of text and leaders" {
    var spans: [1200]InkSpan = @splat(.{});
    for (&spans, 0..) |*span, x| {
        if (x > 480 and x % 53 < 9) continue;
        const y: u32 = @intCast(5 + x / 100);
        span.* = .{ .top = y, .bottom = y + 6 };
    }
    try std.testing.expect(!continuousRule(&spans, 17));
    try std.testing.expect(isRuleBand(&spans, 1500, 17));
    const saved = spans[1199];
    spans[1199] = .{ .top = 5, .bottom = 22 };
    try std.testing.expect(!isRuleBand(&spans, 1500, 17));
    spans[1199] = saved;
    const before = spans;
    @memset(spans[1050..1100], .{});
    try std.testing.expect(!isRuleBand(&spans, 1500, 17));
    spans = before;
    // Subdivide the only long run without changing the overall slope.
    for ([_]usize{ 100, 220, 330, 440 }) |x| spans[x] = .{};
    try std.testing.expect(!fragmentedRule(&spans, 17));
}

test "dashed rules tolerate narrow dropouts without joining punctuation" {
    var spans: [200]InkSpan = @splat(.{});
    for (0..8) |i| {
        const dash = spans[i * 25 ..][0..20];
        @memset(dash, .{ .top = 3, .bottom = 10 });
        dash[7] = .{};
    }
    try std.testing.expect(!dashPattern(&spans, 7, false));
    try std.testing.expect(dashedRule(&spans, 7));
    // A raised mark after a gap does not continue the preceding dash.
    spans[56] = .{ .top = 7, .bottom = 10 };
    spans[58] = .{ .top = 3, .bottom = 5 };
    try std.testing.expect(!dashedRule(&spans, 7));
    // Closely spaced dots can have a large total width without any
    // solid run that is longer than the marks are tall.
    for (0..8) |i| {
        const group = spans[i * 25 ..][0..20];
        @memset(group, .{ .top = 3, .bottom = 10 });
        group[6] = .{};
        group[13] = .{};
    }
    try std.testing.expect(!dashedRule(&spans, 7));
}

test "padding excludes wholly clipped neighboring tips but keeps complete marks" {
    const a = std.testing.allocator;
    for ([_]bool{ true, false }) |top| {
        for ([_]bool{ true, false }) |clipped| {
            var bin = try Image.GrayImage.initFill(a, 300, 80, 255);
            defer bin.deinit(a);
            const main_y: u32 = if (top) 9 else 11;
            const edge_y: u32 = if (top) 0 else 74;
            for (main_y..main_y + 60) |y| @memset(bin.rowMut(@intCast(y))[10..290], 0);
            for (edge_y..edge_y + 6) |y| {
                const row = bin.rowMut(@intCast(y));
                @memset(row[50..60], 0);
                if (clipped or (y != 0 and y != 79)) @memset(row[95..105], 0);
            }
            const body: types.TextLine = .{ .id = 2, .bbox = .{ .x = 10, .y = main_y, .w = 280, .h = 60 } };
            const tips: types.TextLine = .{ .id = 1, .bbox = .{ .x = 50, .y = edge_y, .w = 55, .h = 6 } };
            var lines = if (top) [_]types.TextLine{ tips, body } else [_]types.TextLine{ body, tips };
            const kept = try padDetectedLines(a, bin, .{}, &lines, .{});
            try std.testing.expectEqual(@as(usize, if (clipped) 1 else 2), kept);
            try std.testing.expectEqual(2, lines[if (top and !clipped) @as(usize, 1) else 0].id);
        }
    }
}

test "interrupted creases are measured from the trimmed paper on either side" {
    const a = std.testing.allocator;
    var gray = try Image.GrayImage.initFill(a, 960, 660, 230);
    defer gray.deinit(a);
    for (0..gray.height) |y| {
        const row = gray.rowMut(@intCast(y));
        @memset(row[0..110], 15);
        @memset(row[850..], 15);
    }
    // The same interrupted stroke in an untrimmed margin could be
    // part of a note. Only the scanner surround establishes the edge.
    for (90..370) |y| {
        if (y % 44 < 13) continue;
        const row = gray.rowMut(@intCast(y));
        @memset(row[140..143], 0);
        @memset(row[817..820], 0);
    }
    var mask = try gray.clone(a);
    defer mask.deinit(a);
    for (mask.pixels) |*px| px.* = if (px.* < 145) 0 else 255;
    const paper = try maskDarkPageBorders(a, gray, &mask, false);
    try std.testing.expect(paper.left_trim > 110 and paper.right_trim > 110);
    var control = try mask.clone(a);
    defer control.deinit(a);
    try suppressFormRules(a, &control, 31, .{ .end = control.height }, null, null);
    try suppressFormRules(a, &mask, 31, paper, null, null);
    try std.testing.expectEqual(0, control.at(141, 110));
    try std.testing.expectEqual(0, control.at(818, 110));
    try std.testing.expectEqual(255, mask.at(141, 110));
    try std.testing.expectEqual(255, mask.at(818, 110));
}

test "separated pieces of a curved rule require elongated strokes on both sides" {
    var spans: [1200]InkSpan = @splat(.{});
    for ([_]usize{ 0, 660 }) |base| {
        for (0..3) |i| {
            const top: u32 = @intCast(6 * i);
            const at = base + i * 185;
            @memset(spans[at..][0..170], .{ .top = top, .bottom = top + 6 });
        }
    }
    try std.testing.expect(isRuleBand(&spans, 1600, 18));
    // A horizontal arm ending in a tall stem has to be measured
    // as one stroke, even if the arm alone would look like a rule.
    const before = spans;
    for (0..3) |i| {
        spans[660 + i * 185 + 169] = .{ .top = 2, .bottom = 16 };
    }
    try std.testing.expect(!isRuleBand(&spans, 1600, 18));
    spans = before;
    // Replace the right stroke with a separate run of short marks.
    for (660..1200) |i| {
        if (i % 32 == 0) spans[i] = .{};
    }
    try std.testing.expect(!isRuleBand(&spans, 1600, 18));
}

test "projection follows stems through shallow valleys without joining adjacent labels" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 1320, 62, 255);
    defer img.deinit(a);
    var lines: std.ArrayList(types.TextLine) = .empty;
    defer lines.deinit(a);

    // The stems occupy eight columns, below the page threshold of 12.
    for (12..46) |y| {
        const row = img.rowMut(@intCast(y));
        @memset(row[620..624], 0);
        @memset(row[639..643], 0);
        if (y < 25 or y >= 32) @memset(row[630..637], 0);
    }
    try extractHorizontalProjectionLines(a, img, 0, img.width, 0, img.height, .{}, .{ .lines = &lines });
    try std.testing.expectEqual(1, lines.items.len);
    try std.testing.expectEqual(34, lines.items[0].bbox.h);

    // Identical row counts, but the intervening strokes no longer
    // connect to either body.
    for (25..32) |y| {
        const row = img.rowMut(@intCast(y));
        @memset(row, 255);
        @memset(row[651..659], 0);
    }
    lines.clearRetainingCapacity();
    try extractHorizontalProjectionLines(a, img, 0, img.width, 0, img.height, .{}, .{ .lines = &lines });
    try std.testing.expectEqual(2, lines.items.len);
}

test "a vertical divider spanning both labels does not bridge their gap" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 1320, 62, 255);
    defer img.deinit(a);
    var lines: std.ArrayList(types.TextLine) = .empty;
    defer lines.deinit(a);
    for (0..62) |y| {
        const row = img.rowMut(@intCast(y));
        @memset(row[612..620], 0);
        if ((y >= 12 and y < 25) or (y >= 32 and y < 46)) @memset(row[632..644], 0);
    }
    try extractHorizontalProjectionLines(a, img, 0, img.width, 0, img.height, .{}, .{ .lines = &lines });
    try std.testing.expectEqual(2, lines.items.len);

    // The lower label may end at the boundary of a subregion.
    lines.clearRetainingCapacity();
    try extractHorizontalProjectionLines(a, img, 0, img.width, 0, 46, .{}, .{ .lines = &lines });
    try std.testing.expectEqual(2, lines.items.len);
}

test "a pair below the stack threshold needs separate substantial bodies" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 240, 152, 255);
    defer mask.deinit(a);
    const Shape = enum { pair, stem, rule, weak };
    for (std.enums.values(Shape)) |shape| {
        @memset(mask.pixels, 255);
        for (0..72) |y| {
            const row = mask.rowMut(@intCast(y));
            if (y == 36) {
                @memset(row[0..12], 0);
            } else if (y < 36) {
                // A tilted border can have the same peak as a text row.
                const width: usize = if (shape == .rule and y != 12) 24 else 160;
                @memset(row[0..width], 0);
            } else {
                const left: usize = if (shape == .stem) 0 else 60;
                const width: usize = if (shape == .weak) 40 else 100;
                @memset(row[left..][0..width], 0);
            }
        }
        var lines: std.ArrayList(types.TextLine) = .empty;
        defer lines.deinit(a);
        for ([_]u32{ 0, 72, 112 }) |y| {
            try lines.append(a, .{
                .id = 0,
                .bbox = .{ .x = 0, .y = y, .w = mask.width, .h = if (y == 0) 72 else 40 },
                .direction = .horizontal_lr,
            });
        }
        try splitMergedDoubleLines(a, mask, .{}, &lines);
        if (shape == .pair) {
            try std.testing.expectEqual(4, lines.items.len);
            try std.testing.expectEqual(36, lines.items[0].bbox.h);
            try std.testing.expectEqual(36, lines.items[1].bbox.y);
        } else {
            try std.testing.expectEqual(3, lines.items.len);
        }
    }
}

test "short row in an overlapping stack splits before a hollow glyph" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 192, 192, 255);
    defer mask.deinit(a);
    for ([_]bool{ false, true }) |deep| {
        for ([_]bool{ false, true }) |connected| {
            @memset(mask.pixels, 255);
            for (0..103) |y| @memset(mask.rowMut(@intCast(y)), 0);
            @memset(mask.rowMut(77)[if (deep) @as(usize, 0) else 72..], 255);
            // The descender ends against a short row. A connected
            // stem instead continues into the hollow shape below.
            // With three common columns, the diagonal contacts
            // on both edges account for the rest of the valley.
            const stop: usize = if (connected) 43 else 41;
            for (103..109) |y| @memset(mask.rowMut(@intCast(y))[24..stop], 0);
            for (109..128) |y| {
                const row = mask.rowMut(@intCast(y));
                @memset(row[40..88], 0);
                if (y >= 112 and y < 116) @memset(row[44..84], 255);
            }
            var lines: std.ArrayList(types.TextLine) = .empty;
            defer lines.deinit(a);
            for ([_]u32{ 0, 128, 160 }) |y| {
                try lines.append(a, .{ .id = 0, .bbox = .{ .x = 0, .y = y, .w = mask.width, .h = if (y == 0) 128 else 32 } });
            }
            try splitMergedDoubleLines(a, mask, .{}, &lines);
            if (deep or connected) {
                try std.testing.expectEqual(4, lines.items.len);
            } else {
                try std.testing.expectEqual(5, lines.items.len);
                try std.testing.expectEqual(109, lines.items[2].bbox.y);
                try std.testing.expectEqual(19, lines.items[2].bbox.h);
            }
        }
    }
}

test "a deep stack split does not reclassify isolated parts as new pairs" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 180, 224, 0);
    defer mask.deinit(a);
    @memset(mask.rowMut(72), 255);
    // Each half would look like an independent pair in isolation.
    for ([_]u32{ 36, 108 }) |y| {
        @memset(mask.rowMut(y)[12..], 255);
        @memset(mask.rowMut(y + 1)[0..12], 255);
    }
    var lines: std.ArrayList(types.TextLine) = .empty;
    defer lines.deinit(a);
    for ([_]u32{ 0, 144, 184 }) |y| {
        try lines.append(a, .{
            .id = 0,
            .bbox = .{ .x = 0, .y = y, .w = mask.width, .h = if (y == 0) 144 else 40 },
            .direction = .horizontal_lr,
        });
    }
    try splitMergedDoubleLines(a, mask, .{}, &lines);
    try std.testing.expectEqual(4, lines.items.len);
    try std.testing.expectEqual(72, lines.items[1].bbox.h);
}

test "an inset line before marginal notes does not hide the gutter or merge body rows" {
    const a = std.testing.allocator;
    for ([_]bool{ false, true }) |left| {
        for ([_]bool{ false, true }) |sparse| {
            var page = try Image.GrayImage.initFill(a, 480, 528, 255);
            defer page.deinit(a);
            var lines: std.ArrayList(types.TextLine) = .empty;
            defer lines.deinit(a);
            // One paragraph ends short. A note then spans the gap
            // between two rows of the next paragraph.
            for (0..11) |i| {
                const y: u32 = @intCast(i * 48);
                const edge: u32 = if (i == 2) 220 else 352;
                for (y + 8..y + 40) |row| {
                    const px = page.rowMut(@intCast(row));
                    if (left) @memset(px[480 - edge .. 464], 0) else @memset(px[16..edge], 0);
                }
                if (i == 6) continue;
                const w = if (i < 4) edge else 464;
                try lines.append(a, .{ .id = 0, .direction = .horizontal_lr, .bbox = .{
                    .x = if (left) 472 - w else 8,
                    .y = y,
                    .w = w,
                    .h = if (i == 5) 96 else 48,
                } });
            }
            const count: usize = if (sparse) 8 else 14;
            for (0..count) |i| {
                const top = 192 + i * (336 / count) + 2;
                const x: usize = if (left) 20 else 360;
                const h: usize = if (sparse) 6 else 16;
                for (top..top + h) |y| @memset(page.rowMut(@intCast(y))[x..][0..100], 0);
            }
            try separateMarginalia(a, page, .{}, &lines);
            if (sparse) {
                try std.testing.expectEqual(10, lines.items.len);
                try std.testing.expectEqual(464, lines.items[5].bbox.w);
            } else {
                try std.testing.expectEqual(25, lines.items.len);
                try std.testing.expect(lines.items[5].bbox.h < 96);
                const body = lines.items[6].bbox;
                const note = lines.items[11].bbox;
                try std.testing.expect(if (left) note.x + note.w <= body.x else body.x + body.w <= note.x);
            }
        }
    }
}

test "deskew recovers the assigned rows for all padding regimes" {
    for (0..30) |m| {
        const minimum: u32 = @intCast(m);
        for (1..200) |h| {
            const height: u32 = @intCast(h);
            const pad = @max(minimum, linePaddingY(height));
            try std.testing.expectEqual(pad, paddedMarginY(height + 2 * pad, minimum));
        }
    }
}

test "deskew source bounds keep detached marks and exclude adjacent rows inside the crop padding" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 320, 96, 255);
    defer mask.deinit(a);
    const page = try Image.GrayImage.initFill(a, 400, 180, 255);
    defer page.deinit(a);
    // Ink height 40, vertical padding 10. Neighbors enter both margins.
    for ([_]u32{ 18, 77 }) |y| @memset(mask.rowMut(y), 0);
    for (32..64) |y| @memset(mask.rowMut(@intCast(y))[25..295], 0);
    mask.rowMut(28)[160] = 0;
    mask.rowMut(67)[160] = 0;

    for ([_]f32{ -2, 2 }) |angle| {
        const region: PageRegion = .{ .page = .{ .image = page, .degrees = angle }, .x = 40, .y = 35 };
        var line: types.TextLine = .{ .id = 0, .bbox = .{ .x = 12, .y = 18, .w = 296, .h = 60 } };
        region.restoreLine(&line, mask, .{});
        const body = region.page.sourceBox(.{ .x = 65, .y = 67, .w = 270, .h = 32 });
        const marks = region.page.sourceBox(.{ .x = 200, .y = 63, .w = 1, .h = 40 });
        try std.testing.expectEqual(@min(body.y, marks.y) - 4, line.bbox.y);
        try std.testing.expectEqual(@max(body.y + body.h, marks.y + marks.h) + 4, line.bbox.y + line.bbox.h);

        line.bbox = .{ .x = 12, .y = 0, .w = 296, .h = 30 };
        mask.rowMut(0)[30] = 0;
        region.restoreLine(&line, mask, .{});
        const edge = region.page.sourceBox(.{ .x = 70, .y = 35, .w = 1, .h = 1 });
        try std.testing.expect(line.bbox.y <= edge.y);
    }
}

test "staggered text bodies can overlap at their tips in either horizontal order" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 240, 76, 255);
    defer mask.deinit(a);
    const b: types.BBox = .{ .x = 0, .y = 0, .w = 240, .h = 76 };
    for ([_]bool{ false, true }) |reverse| {
        @memset(mask.pixels, 255);
        const upper: usize = if (reverse) 160 else 10;
        const lower: usize = if (reverse) 10 else 160;
        for (0..32) |y| @memset(mask.rowMut(@intCast(y))[upper..][0..70], 0);
        for (32..43) |y| @memset(mask.rowMut(@intCast(y))[upper..][0..12], 0);
        for (35..44) |y| @memset(mask.rowMut(@intCast(y))[lower..][0..12], 0);
        for (44..76) |y| @memset(mask.rowMut(@intCast(y))[lower..][0..25], 0);
        const boxes = staggeredPair(mask, b, 40).?;
        try std.testing.expectEqual(reverse, boxes[0].x > boxes[1].x);
        try std.testing.expectEqual(43, boxes[0].h);
        try std.testing.expectEqual(35, boxes[1].y);
        for (0..32) |y| @memset(mask.rowMut(@intCast(y))[lower..][0..25], 0);
        try std.testing.expect(staggeredPair(mask, b, 40) == null);
    }
}

test "staggered crossbars in a stretched word do not constitute separate lines" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 180, 72, 255);
    defer mask.deinit(a);
    for (0..72) |y| {
        const row = mask.rowMut(@intCast(y));
        @memset(row[10..22], 0);
        @memset(row[130..142], 0);
        if (y < 18) @memset(row[10..62], 0);
        if (y >= 54) @memset(row[130..180], 0);
    }
    try std.testing.expect(staggeredPair(mask, .{ .x = 0, .y = 0, .w = 180, .h = 72 }, 40) == null);
}

test "a wide gap inside the lower line does not attach its first field to the upper line" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 360, 192, 255);
    defer mask.deinit(a);
    for (0..34) |y| @memset(mask.rowMut(@intCast(y))[4..134], 0);
    for (40..76) |y| {
        const row = mask.rowMut(@intCast(y));
        @memset(row[157..180], 0);
        @memset(row[310..346], 0);
    }
    var lines: std.ArrayList(types.TextLine) = .empty;
    defer lines.deinit(a);
    for ([_]u32{ 0, 90, 145 }) |y| try lines.append(a, .{ .id = 0, .bbox = .{ .x = 0, .y = y, .w = 360, .h = if (y == 0) 76 else 40 } });
    try splitMergedDoubleLines(a, mask, .{}, &lines);
    try std.testing.expectEqual(4, lines.items.len);
    const upper = lines.items[0].bbox;
    const lower = lines.items[1].bbox;
    try std.testing.expect(upper.x + upper.w <= 157 and upper.h == 34);
    try std.testing.expect(lower.x <= 157 and lower.x + lower.w >= 346 and lower.y == 40);
}

test "staggered rows keep thin attached tips and punctuation across the gutter" {
    const a = std.testing.allocator;
    var page = try Image.GrayImage.initFill(a, 360, 350, 255);
    defer page.deinit(a);
    for ([_]bool{ false, true }) |reverse| {
        for ([_]u32{ 1, 2, 9, 10 }) |tip| {
            @memset(page.pixels, 255);
            for ([_]u32{ 20, 210, 280 }) |y0| for (y0..y0 + 40) |y| {
                for (0..8) |k| @memset(page.rowMut(@intCast(y))[40 + 34 * k ..][0..18], 0);
            };
            for ([_]types.BBox{
                .{ .x = 70, .y = 100, .w = 64, .h = 32 },
                .{ .x = 215, .y = 144, .w = 64, .h = 32 },
                .{ .x = 70, .y = 132, .w = tip, .h = 14 },
                .{ .x = 215, .y = 130, .w = tip, .h = 14 },
                .{ .x = 154, .y = 125, .w = 6, .h = 6 },
            }) |b| {
                const x = if (reverse) page.width - b.x - b.w else b.x;
                for (b.y..b.y + b.h) |y| @memset(page.rowMut(@intCast(y))[x..][0..b.w], 0);
            }
            for ([_]types.PageSegMode{ .auto, .block }) |mode| {
                const seg = try segment(a, page, .{ .mode = mode });
                defer seg.deinit(a);
                try std.testing.expectEqual(5, seg.lines.len);
                const upper = seg.lines[1].bbox;
                const lower = seg.lines[2].bbox;
                try std.testing.expect(upper.y <= 100 and upper.y + upper.h >= 146);
                try std.testing.expect(containsBox(lower, .{ .x = if (reverse) 81 else 215, .y = 130, .w = 64, .h = 46 }));
                try std.testing.expect(upper.y >= 60 and lower.y + lower.h <= 210);
                if (reverse) {
                    try std.testing.expect(upper.x <= 200 and upper.x + upper.w >= 290);
                    try std.testing.expect(lower.x + lower.w <= upper.x);
                } else {
                    try std.testing.expect(upper.x <= 70 and upper.x + upper.w >= 160);
                    try std.testing.expect(upper.x + upper.w <= lower.x);
                }
            }
        }
    }
}

test "facing page needs a shadow and an unbroken gutter in either orientation" {
    const a = std.testing.allocator;
    var gray = try Image.GrayImage.initFill(a, 800, 600, 20);
    defer gray.deinit(a);
    var bin = try Image.GrayImage.initFill(a, 800, 600, 255);
    defer bin.deinit(a);
    for ([_]bool{ true, false }) |left| {
        for ([_]enum { separate, bright, crossing }{ .separate, .bright, .crossing }) |kind| {
            @memset(gray.pixels, 20);
            @memset(bin.pixels, 255);
            for (40..560) |y| {
                const paper = gray.rowMut(@intCast(y));
                @memset(paper[40..760], 220);
                @memset(if (left) paper[0..90] else paper[710..], if (kind == .bright) 220 else 160);
                if (y % 30 < 12) {
                    const ink = bin.rowMut(@intCast(y));
                    @memset(if (left) ink[10..60] else ink[740..790], 0);
                    @memset(ink[170..630], 0);
                }
            }
            if (kind == .crossing) @memset(bin.rowMut(300)[10..790], 0);
            _ = try maskDarkPageBorders(a, gray, &bin, false);
            try std.testing.expectEqual(if (kind == .separate) @as(u8, 255) else 0, bin.at(if (left) 30 else 769, 300));
            try std.testing.expectEqual(0, bin.at(400, 300));
        }
    }
}

test "uneven printed rule has a common horizontal stroke across narrow breaks" {
    const a = std.testing.allocator;
    var bin = try Image.GrayImage.initFill(a, 920, 80, 255);
    defer bin.deinit(a);
    const box = types.BBox{ .x = 60, .y = 20, .w = 800, .h = 20 };
    for (0..5) |i| {
        const x = 60 + i * 160;
        for (20 + i..40 - i) |y| @memset(bin.rowMut(@intCast(y))[x..][0..152], 0);
    }
    try std.testing.expect(hasRuleCore(bin, box));
    // Dense rows of separate characters can also cover most columns.
    for (20..40) |y| for (0..40) |i| {
        bin.rowMut(@intCast(y))[65 + 20 * i] = 255;
    };
    try std.testing.expect(!hasRuleCore(bin, box));
}

test "suppressed rule core joins residual strokes only for final rule classification" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 1000, 240, 255);
    defer mask.deinit(a);
    // Two thick ends and a short thick patch remain after the thin
    // connecting stroke is removed. A one-pixel dropout is real paper.
    for (110..113) |y| @memset(mask.rowMut(@intCast(y))[100..900], 0);
    for (107..116) |y| {
        const row = mask.rowMut(@intCast(y));
        @memset(row[100..430], 0);
        @memset(row[490..510], 0);
        @memset(row[570..900], 0);
        row[473] = 255;
    }
    var erased: std.ArrayList(RuleRun) = .empty;
    defer {
        for (erased.items) |*run| run.ink.deinit(a);
        erased.deinit(a);
    }
    try suppressFormRules(a, &mask, 31, .{ .end = mask.height }, null, &erased);
    try std.testing.expectEqual(3, erased.items.len);
    for (erased.items) |run| try std.testing.expect(!run.ink.isSet(473 - run.start));
    const candidate = types.TextLine{ .id = 0, .bbox = .{ .x = 100, .y = 107, .w = 800, .h = 9 }, .direction = .horizontal_lr };
    var isolated = [_]types.TextLine{candidate};
    var connected = isolated;
    try std.testing.expectEqual(1, try padDetectedLines(a, mask, .{}, &isolated, .{}));
    try std.testing.expectEqual(0, try padDetectedLines(a, mask, .{}, &connected, .{ .erased = erased.items }));
    try std.testing.expectEqual(255, mask.at(450, 110));
}

test "a fold needs aligned bright ends outside the paper and a clear interior gutter" {
    const a = std.testing.allocator;
    var gray = try Image.GrayImage.initFill(a, 800, 600, 20);
    defer gray.deinit(a);
    var bin = try Image.GrayImage.initFill(a, 800, 600, 255);
    defer bin.deinit(a);
    for ([_]bool{ false, true }) |left| {
        for ([_]enum { fold, divider, offset, crossing, no_shadow }{ .fold, .divider, .offset, .crossing, .no_shadow }) |kind| {
            @memset(gray.pixels, 20);
            @memset(bin.pixels, 255);
            for (0..600) |y| {
                const page = gray.rowMut(@intCast(y));
                const row = bin.rowMut(@intCast(y));
                const depth: usize = if (kind == .offset and y >= 560) 130 else 80;
                const x = if (left) depth else 800 - depth - 4;
                if (y < 40 or y >= 560) {
                    if (kind != .divider) @memset(page[x..][0..4], 90);
                    continue;
                }
                @memset(page, 220);
                if (kind != .no_shadow) {
                    @memset(page[x..][0..4], 110);
                    @memset(row[x..][0..4], 0);
                }
                if (y % 30 < 12) {
                    @memset(if (left) row[5..25] else row[775..795], 0);
                    @memset(row[170..630], 0);
                }
            }
            if (kind == .crossing) @memset(bin.rowMut(300)[5..795], 0);
            _ = try maskDarkPageBorders(a, gray, &bin, false);
            try std.testing.expectEqual(if (kind == .fold) @as(u8, 255) else 0, bin.at(if (left) 15 else 784, 300));
            try std.testing.expectEqual(0, bin.at(400, 300));
        }
    }
}

test "interline noise needs local ink evidence and preserves small type and footers" {
    const a = std.testing.allocator;
    var src = try Image.GrayImage.initFill(a, 240, 144, 210);
    defer src.deinit(a);
    var bin = try Image.GrayImage.initFill(a, 240, 144, 255);
    defer bin.deinit(a);
    const Kind = enum { scattered, dark, near_ink, faded_round, faded_stem, pale_body, dense, other_column };
    for (std.enums.values(Kind)) |kind| {
        @memset(bin.pixels, 255);
        @memset(src.pixels, 210);
        var lines: std.ArrayList(types.TextLine) = .empty;
        defer lines.deinit(a);
        for ([_]u32{ 0, 24, 50, 66, 96, 124 }, 0..) |y, id| {
            const short = id == 2 or id == 5;
            const h: u32 = if (short) 10 else 20;
            const w: u32 = if (kind == .other_column and id == 3) 80 else 240;
            try lines.append(a, .{ .id = @intCast(id), .bbox = .{ .x = 0, .y = y, .w = w, .h = h } });
            for (y..y + h) |row| {
                const gray = src.rowMut(@intCast(row));
                const mask = bin.rowMut(@intCast(row));
                for (0..w) |x| {
                    // A repeated outline with rounded corners, no column
                    // spanning its full height, and wide interglyph gaps.
                    const marked = if (!short or kind == .dense) x % 4 == 0 else if (kind == .faded_round) switch (row - y) {
                        0, 9 => x % 32 >= 1 and x % 32 <= 6,
                        else => x % 32 == 0 or x % 32 == 7,
                    } else (x + 7 * row) % 24 == 0;
                    if (!marked and !(kind == .faded_stem and x == 31)) continue;
                    mask[x] = 0;
                    gray[x] = if (short and kind == .near_ink) 61 else if ((short and kind != .dark) or kind == .pale_body) 130 else 60;
                }
            }
        }
        try suppressInterlineNoise(a, src, bin, &lines);
        const expected: []const u32 = if (kind == .scattered) &.{ 0, 1, 3, 4, 5 } else &.{ 0, 1, 2, 3, 4, 5 };
        try std.testing.expectEqual(expected.len, lines.items.len);
        for (lines.items, expected) |line, id| try std.testing.expectEqual(id, line.id);
    }
}

test "connected drawings separate text blocks but grids and separate type survive" {
    const a = std.testing.allocator;
    var bin = try Image.GrayImage.initFill(a, 300, 260, 255);
    defer bin.deinit(a);
    const Kind = enum { hatching, grid, type };
    for (std.enums.values(Kind)) |kind| {
        @memset(bin.pixels, 255);
        // Offset block with a caption above and below. Cross-hatching
        // connects through diagonals while a table has straight edges.
        var rows: [230]u32 = @splat(0);
        for (&rows, 0..) |*ink, y| {
            const row = bin.rowMut(@intCast(13 + y))[26..266];
            if (y < 16 or y >= 214) {
                @memset(row[30..205], 0);
            } else if (y >= 35 and y < 195) {
                for (20..220) |x| {
                    const marked = switch (kind) {
                        .hatching => (x + y) % 16 < 2 or (x + 208 - y) % 16 < 2,
                        .grid => x % 16 < 2 or y % 16 < 2,
                        .type => (x % 14 < 5 and (y + x / 14) % 16 < 12),
                    };
                    if (marked) row[x] = 0;
                }
            }
            ink.* = @intCast(std.mem.countScalar(u8, row, 0));
        }
        var drawings: std.ArrayList(types.BBox) = .empty;
        defer drawings.deinit(a);
        try findDrawings(a, .{ .bin = bin, .x0 = 26, .x1 = 266, .y0 = 13 }, &rows, 2, 6, &drawings);
        try std.testing.expectEqual(@as(usize, @intFromBool(kind == .hatching)), drawings.items.len);
        if (kind == .hatching) try std.testing.expectEqual(types.BBox{ .x = 26, .y = 48, .w = 240, .h = 160 }, drawings.items[0]);
    }
}

test "auto layout omits a wide engraving and preserves its flanking captions" {
    const a = std.testing.allocator;
    var page = try Image.GrayImage.initFill(a, 640, 260, 240);
    defer page.deinit(a);
    for (0..page.height) |y| {
        const row = page.rowMut(@intCast(y));
        for (40..600) |x| {
            if ((y >= 18 and y < 42) or (y >= 218 and y < 242)) {
                if (x % 20 < 12) row[x] = 24;
            } else if (y >= 70 and y < 190) {
                if ((x + y) % 18 < 4 or (x + 198 - y) % 18 < 4) row[x] = 24;
            }
        }
    }
    const auto = try segment(a, page, .{});
    defer auto.deinit(a);
    try std.testing.expectEqual(@as(usize, 2), auto.lines.len);
    for (auto.lines, [_]u32{ 18, 218 }) |line, y| {
        try std.testing.expect(containsBox(line.bbox, .{ .x = 40, .y = y, .w = 552, .h = 24 }));
    }
    const explicit = try segment(a, page, .{ .mode = .block });
    defer explicit.deinit(a);
    try std.testing.expect(explicit.lines.len > auto.lines.len);
}

test "frame peak compares the same cells on mirrored book edges" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 960, border_cell, 20);
    defer img.deinit(a);
    const at = 94;
    const window = 31;
    for ([_]usize{ at - window, at + window }) |flank| {
        for (0..8) |shift| {
            @memset(img.pixels, 20);
            const start = flank + shift - 3;
            for (0..border_cell) |y| {
                const row = img.rowMut(@intCast(y));
                @memset(row[at..][0..border_cell], 96);
                @memset(row[start..][0..3], 94);
            }
            const overlap = @min(start + 3, flank + border_cell) -| @max(start, flank);
            const expected: ?u32 = if (overlap == 3) null else at + 1;
            try std.testing.expectEqual(expected, framePeak(img, true, 0, window));
            for (0..border_cell) |y| std.mem.reverse(u8, img.rowMut(@intCast(y)));
            try std.testing.expectEqual(expected, framePeak(img, false, 0, window));
        }
    }
}

test "a faded rule needs aligned grayscale ink between real horizontal strokes" {
    const a = std.testing.allocator;
    var gray = try Image.GrayImage.initFill(a, 1000, 60, 215);
    defer gray.deinit(a);
    var mask = try Image.GrayImage.initFill(a, 1000, 60, 255);
    defer mask.deinit(a);
    const b = types.BBox{ .x = 20, .w = 960, .y = 20, .h = 16 };
    const Kind = enum { rule, blank, leader, upright, offset };
    for (std.enums.values(Kind)) |kind| {
        @memset(gray.pixels, 215);
        @memset(mask.pixels, 255);
        for (0..b.w) |x| {
            // The weaker ink is present on the page but was missed by
            // the local mask. Each stroke still has a two-column break.
            const phase = x % 120;
            if (phase == 80 or phase == 81) continue;
            const dark = if (kind == .leader) x % 10 < 6 else phase < 80;
            if (!dark and kind == .blank) continue;
            const y0: u32 = @intCast(if (kind == .offset and !dark) 20 else 20 + x / 80);
            for (y0..y0 + 5) |y| {
                gray.set(@intCast(x + b.x), @intCast(y), if (dark) 65 else 125);
                if (dark) mask.set(@intCast(x + b.x), @intCast(y), 0);
            }
        }
        if (kind == .upright) for (20..36) |y| {
            mask.set(390, @intCast(y), 0);
            gray.set(390, @intCast(y), 65);
        };
        var lines = [_]types.TextLine{.{ .id = 0, .bbox = b }};
        try std.testing.expectEqual(1, try padDetectedLines(a, mask, .{}, &lines, .{}));
        lines[0] = .{ .id = 0, .bbox = b };
        const kept = try padDetectedLines(a, mask, .{}, &lines, .{ .gray = gray });
        try std.testing.expectEqual(@as(usize, @intFromBool(kind != .rule)), kept);
    }
}

test "a connected initial spans paired rows without entering their padding" {
    const a = std.testing.allocator;
    var bin = try Image.GrayImage.initFill(a, 420, 176, 255);
    defer bin.deinit(a);
    const Kind = enum { initial, later_polygon, dust, tail, label, next_row, grid, touching, separate, blank };
    for (std.enums.values(Kind)) |kind| {
        @memset(bin.pixels, 255);
        for (0..144) |y| {
            const row = bin.rowMut(@intCast(y + 16));
            for (0..144) |x| {
                const ink = switch (kind) {
                    .grid => x % 16 < 2 or y % 16 < 2,
                    .separate => (x + y) % 16 < 3,
                    else => (x + y) % 16 < 3 or (x + 160 - y) % 16 < 3,
                };
                if (ink) row[x + 12] = 0;
            }
            switch (kind) {
                .dust => if (y % 17 == 0) {
                    row[2 + y % 4] = 0;
                },
                .label => if (y >= 4 and y < 20) {
                    row[3] = 0;
                },
                .tail, .next_row => if (y >= 138) {
                    @memset(row[12..156], 255);
                    if (y == 142) row[24] = 0;
                    if (kind == .next_row and y >= 141) @memset(row[50..80], 0);
                },
                else => {},
            }
            if (kind == .touching) @memset(row[155..164], 0);
            if (kind != .blank and y % 24 >= 4 and y % 24 < 20) {
                for (158..398) |x| if ((x - 158) % 16 < 10) {
                    row[x] = 0;
                };
            }
        }
        var lines: std.ArrayList(types.TextLine) = .empty;
        defer lines.deinit(a);
        var gutters: std.ArrayList(InitialGutter) = .empty;
        defer gutters.deinit(a);
        for (0..3) |i| try lines.append(a, .{ .id = 0, .bbox = .{ .x = 0, .y = @intCast(16 + 48 * i), .w = 398, .h = 48 } });
        var points = [_]Point{ .{ .x = 0, .y = 160 }, .{ .x = 398, .y = 161 }, .{ .x = 398, .y = 176 }, .{ .x = 0, .y = 175 } };
        if (kind == .later_polygon) try lines.append(a, .{ .id = 0, .bbox = .{ .x = 0, .y = 160, .w = 398, .h = 16 }, .boundary = &points });
        try separateInitials(a, bin, .{}, &lines, &gutters);
        if (kind == .later_polygon) {
            try std.testing.expectEqual(8, lines.items.len);
            try std.testing.expectEqualSlices(Point, &points, lines.items[7].boundary.?);
            continue;
        }
        if (kind != .initial and kind != .dust and kind != .tail) {
            try std.testing.expectEqual(3, lines.items.len);
            try std.testing.expectEqual(0, gutters.items.len);
            continue;
        }
        try std.testing.expectEqual(7, try padDetectedLines(a, bin, .{}, lines.items, .{ .gutters = gutters.items }));
        const cap = lines.items[0].bbox;
        try std.testing.expect(cap.x <= 12 and cap.y <= 16 and cap.y + cap.h >= 160);
        try std.testing.expect(cap.x + cap.w >= 156 and cap.x + cap.w <= 158);
        for (lines.items[1..7], 0..) |line, i| {
            const box = line.bbox;
            try std.testing.expect(box.x >= cap.x + cap.w and box.x <= 158);
            try std.testing.expect(box.y <= 20 + i * 24 and box.y + box.h >= 36 + i * 24);
        }
    }
}

test "fragmented hatching must leave neither half with interline valleys" {
    const a = std.testing.allocator;
    const Layout = enum { engraving, left_text, right_text, separated };
    for ([_]u32{ 1, 2 }) |scale| {
        const w = 384 * scale;
        const h = 144 * scale;
        var bin = try Image.GrayImage.init(a, w + 20, h + 16);
        defer bin.deinit(a);
        for (std.enums.values(Layout)) |layout| {
            @memset(bin.pixels, 255);
            var ink: u64 = 0;
            for (0..h) |dy| {
                const y = dy / scale;
                const row = bin.rowMut(@intCast(dy + 8));
                for (0..w) |dx| {
                    const x = dx / scale;
                    // Four panels separated by a vertical crack. The
                    // decoration continues through both lines of type.
                    const text = (layout == .left_text and x < 192) or (layout == .right_text and x >= 192);
                    const gap: usize = if (layout == .separated) 18 else 1;
                    const mark = if (text) y % 48 < 36 and x % 12 < 6 else x % 96 >= gap and ((x + y) % 24 < 3 or (x + 144 - y) % 24 < 3);
                    if (mark) {
                        row[dx + 10] = 0;
                        ink += 1;
                    }
                }
            }
            try std.testing.expect(try drawingEvidence(a, bin, 10, 8, w, h, ink) != .dominant);
            try std.testing.expectEqual(layout == .engraving, try isIllustration(a, bin, 10, 8, w, h, ink));
        }
    }
}

test "fitted rule core follows sloping pressure changes and rejects crossing strokes" {
    var spans: [960]InkSpan = @splat(.{});
    for (&spans, 0..) |*span, x| {
        const y: u32 = @intCast(40 + x / 64);
        const radius: u32 = @intCast(3 + (96 -| @min(x, 959 - x)) / 20);
        span.* = .{ .top = y - radius, .bottom = y + radius };
    }
    try std.testing.expect(fittedRuleCore(&spans));
    @memset(spans[790..870], .{});
    // A small fleck in the break supplies no support.
    spans[830] = .{ .top = 56, .bottom = 58 };
    try std.testing.expect(fittedRuleCore(&spans));
    std.mem.reverse(InkSpan, &spans);
    try std.testing.expect(fittedRuleCore(&spans));
    const before = spans;
    @memset(spans[430..433], .{ .top = 38, .bottom = 58 });
    try std.testing.expect(!fittedRuleCore(&spans));
    spans = before;
    @memset(spans[0..90], .{ .top = 22, .bottom = 28 });
    try std.testing.expect(!fittedRuleCore(&spans));
    spans = before;
    // An isolated terminal mark is not a second rule fragment.
    @memset(spans[0..8], .{ .top = 51, .bottom = 55 });
    @memset(spans[8..16], .{});
    try std.testing.expect(!fittedRuleCore(&spans));
    // Dense, individually aligned strokes do not form a single rule.
    for (&spans, 0..) |*span, x| {
        span.* = if (x % 24 == 12) .{} else .{ .top = 40, .bottom = 45 };
    }
    try std.testing.expect(!fittedRuleCore(&spans));
}

test "a narrow row stays intact when the wider row has a much higher peak" {
    const a = std.testing.allocator;
    var mask = try Image.GrayImage.initFill(a, 320, 220, 255);
    defer mask.deinit(a);
    const Growth = enum { touching, separate, one, brief };
    for ([_]bool{ false, true }) |reverse| {
        for (std.enums.values(Growth)) |growth| {
            @memset(mask.pixels, 255);
            for (0..82) |i| {
                const y: u32 = @intCast(12 + if (reverse) 81 - i else i);
                const row = mask.rowMut(y);
                // The waist is shallow relative to the narrow line
                // but deep relative to the wide one.
                for (0..4) |k| {
                    const start = 110 + 24 * k;
                    @memset(row[start..][0..if (i == 35) @as(usize, 8) else 12], 0);
                }
                if (i >= 50 and (growth != .brief or i == 50 or i >= 62)) {
                    if (growth == .separate) @memset(row[110..200], 255);
                    if (growth != .one) @memset(row[20..110], 0);
                    @memset(row[200..300], 0);
                }
            }
            var lines: std.ArrayList(types.TextLine) = .empty;
            defer lines.deinit(a);
            try lines.append(a, .{ .id = 0, .bbox = .{ .x = 20, .w = 280, .y = 12, .h = 82 } });
            for ([_]u32{ 110, 160 }) |y| try lines.append(a, .{ .id = 0, .bbox = .{ .x = 20, .w = 280, .y = y, .h = 32 } });
            try splitMergedDoubleLines(a, mask, .{}, &lines);
            try std.testing.expectEqual(4, lines.items.len);
            const valley: u32 = if (reverse) 46 else 35;
            const onset: u32 = if (reverse) 32 else 50;
            const narrow = if (growth == .separate or growth == .touching) onset else valley;
            const wide = if (growth == .separate) onset else valley;
            try std.testing.expectEqual(if (reverse) wide else narrow, lines.items[0].bbox.h);
            try std.testing.expectEqual(12 + if (reverse) narrow else wide, lines.items[1].bbox.y);
        }
    }
}
