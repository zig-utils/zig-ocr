//! Detect a clipped neighboring line in a bilevel text strip.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const BBox = @import("../segment/types.zig").BBox;

pub const Band = struct {
    image: GrayImage,
    box: BBox,
};

pub const Ink = struct {
    top: u32,
    end: u32,
    paper: u8,

    fn margin(self: Ink) u32 {
        return (self.end - self.top + 3) / 6;
    }

    pub fn compact(self: Ink, src: GrayImage, box: BBox) Band {
        const m = self.margin();
        return slice(src, box, self.top -| m, @min(src.height, self.end + m));
    }

    /// Keep one row for edge uncertainty, one for interpolation and one
    /// for background. Retain real paper where available. Any additional
    /// rows belong to the model input only, never to the page coordinates.
    pub fn balanced(self: Ink, tmp: std.mem.Allocator, src: GrayImage, box: BBox) !?Band {
        return self.withMargin(tmp, src, box, @max(3, self.margin()));
    }

    /// Sample with an equal total height of paper and ink. This provides
    /// a second grid independent of the tighter three-quarter ink band.
    pub fn halfHeight(self: Ink, tmp: std.mem.Allocator, src: GrayImage, box: BBox) !?Band {
        return self.withMargin(tmp, src, box, (self.end - self.top + 1) / 2);
    }

    pub fn withMargin(self: Ink, tmp: std.mem.Allocator, src: GrayImage, box: BBox, m: u32) !?Band {
        const top = self.top -| m;
        const end = @min(src.height, self.end + m);
        const above = m -| self.top;
        const below = m -| (src.height - self.end);
        if (above + below == 0 and end - top == src.height) return null;
        var band = slice(src, box, top, end);
        if (above + below != 0) {
            _ = @import("../image/Image.zig").validateDimensions(src.width, end - top + above + below) catch return null;
            band.image = try band.image.pad(tmp, 0, above, 0, below, self.paper);
        }
        return band;
    }
};

/// When margins consume more than a third of a strip, the model can
/// see a much smaller writing body than its training scale. Borrow the
/// rows around ALL foreground, including detached dots and accents.
pub fn measure(src: GrayImage) ?Ink {
    return measureScale(src, false);
}

/// Baseline centering uses a twelve-row minimum for its stroke profile.
/// On shorter type a one-sided margin can displace the ink even when
/// it already fills two thirds of the image. Only retry if the crop
/// actually removes paper outside the target three-quarter ink band.
pub fn baselineScale(src: GrayImage) ?Ink {
    return measureScale(src, true);
}

fn measureScale(src: GrayImage, baseline: bool) ?Ink {
    if (src.height < 8 or src.width < src.height) return null;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    if (hi - lo < 48) return null;
    const mid = (@as(u16, lo) + hi) / 2;
    var total: u64 = 0;
    for (src.pixels) |px| total += px;
    const dark = total >= @as(u64, mid) * src.pixels.len;
    var top = src.height;
    var end: u32 = 0;
    var rows: u32 = 0;
    for (0..src.height) |y| {
        var count: u32 = 0;
        for (src.row(@intCast(y))) |px| count += @intFromBool((px <= mid) == dark);
        if (count == 0) continue;
        top = @min(top, @as(u32, @intCast(y)));
        end = @intCast(y + 1);
        if (count >= 2 and 12 * count >= src.width and 5 * count < 4 * src.width) rows += 1;
    }
    const height = end -| top;
    if (height < 5 or 4 * rows < 3 * height) return null;
    const ink: Ink = .{ .top = top, .end = end, .paper = if (dark) hi else lo };
    if (3 * height > 2 * src.height) {
        if (!baseline or height >= 12 or 4 * height > 3 * src.height) return null;
        if (@max(top, src.height - end) <= ink.margin()) return null;
    }
    return ink;
}

fn edgeDepth(src: GrayImage, ink: u8, bottom: bool, comptime sparse: bool) u32 {
    // A neighboring line must cross the edge in several distinct strokes.
    // Preserve isolated dots, short rules and thin borders. Stop at the
    // first paper gap, allowing a little dirt or skew across a long line.
    var strokes: u32 = 0;
    var gap: u32 = 0;
    var outer: u32 = 0;
    const gap_rows = if (sparse) @max(3, src.height / 16) else @max(2, src.height / 32);
    // The outer third bounds the rows we may discard. A separator that
    // begins at that boundary needs its full run of paper as evidence.
    const max_depth = src.height / 3;
    for (0..max_depth + gap_rows) |i| {
        const depth: u32 = @intCast(i);
        const row = src.row(if (bottom) src.height - 1 - depth else depth);
        var coverage: u32 = 0;
        var runs: u32 = 0;
        var prev = false;
        for (row) |px| {
            const cur = px == ink;
            coverage += @intFromBool(cur);
            runs += @intFromBool(cur and !prev);
            prev = cur;
        }
        if (depth == 0) {
            if (2 * coverage > src.width or 128 * coverage <= src.width) return 0;
            if ((16 * coverage < src.width) != sparse) return 0;
            outer = coverage;
        }
        // Sparse remnants must taper away from the cut edge. Accents
        // usually grow wider toward the body of the line.
        if (sparse and coverage > 2 * outer) return 0;
        if ((if (sparse) @as(u32, 128) else 64) * coverage <= src.width) {
            gap += 1;
            if (gap >= gap_rows) return if (strokes >= 2) depth + 1 - gap else 0;
        } else {
            gap = 0;
            if (runs >= 3) strokes += 1;
        }
    }
    return 0;
}

fn foreground(src: GrayImage) ?u8 {
    if (src.height < 16 or src.width < 3 * src.height) return null;
    var black: usize = 0;
    for (src.pixels) |px| {
        if (px != 0 and px != 255) return null;
        black += @intFromBool(px == 0);
    }
    return if (2 * black > src.pixels.len) 255 else 0;
}

fn hasCenter(src: GrayImage, ink: u8) bool {
    for (src.height / 3..src.height - src.height / 3) |y| {
        if (8 * std.mem.countScalar(u8, src.row(@intCast(y)), ink) >= src.width) return true;
    }
    return false;
}

// Broken gutter ink sits against a cut edge across a wide strip of
// unprinted paper. Require four disconnected vertical runs so a colon,
// an ellipsis, a bullet or an isolated stroke cannot qualify.
fn gutter(src: GrayImage, ink: u8, right: bool) u32 {
    if (src.height < 20 or src.width < 4 * src.height) return 0;
    var end: u32 = 0;
    var count: u32 = 0;
    var depth: u32 = 0;
    while (depth < src.height + src.height / 3) : (depth += 1) {
        const x = if (right) src.width - depth - 1 else depth;
        const before = count;
        for (0..src.height) |y| count += @intFromBool(src.row(@intCast(y))[x] == ink);
        if (count > 2 * src.height) return 0;
        if (count != before) {
            if (depth >= src.height / 3 or (before == 0 and depth > src.height / 8)) return 0;
            end = depth + 1;
        } else if (end == 0) {
            if (depth >= src.height / 8) return 0;
        } else if (depth + 1 - end >= src.height) {
            const start = if (right) src.width - end else 0;
            var runs: u32 = 0;
            var active = false;
            for (0..src.height) |y| {
                const row = src.row(@intCast(y))[start..][0..end];
                const next = std.mem.findScalar(u8, row, ink) != null;
                runs += @intFromBool(next and !active);
                active = next;
            }
            return if (runs >= 4) end else 0;
        }
    }
    return 0;
}

/// A few clipped descenders can distort the stroke height and slope.
/// Keep the paper margin around the main line on the original grid.
/// The caller owns the returned copy. The source remains untouched.
pub fn clearFragments(a: std.mem.Allocator, src: GrayImage) !?GrayImage {
    const ink = foreground(src) orelse return null;
    const top = edgeDepth(src, ink, false, true);
    const bottom = edgeDepth(src, ink, true, true);
    const left = gutter(src, ink, false);
    const right = gutter(src, ink, true);
    if ((top + bottom + left + right == 0) or !hasCenter(src, ink)) return null;
    var out = try src.clone(a);
    if (left + right != 0) {
        for (0..src.height) |y| {
            const row = out.rowMut(@intCast(y));
            @memset(row[0..left], 255 - ink);
            @memset(row[src.width - right ..], 255 - ink);
        }
    }
    @memset(out.pixels[0 .. top * src.width], 255 - ink);
    @memset(out.pixels[(src.height - bottom) * src.width ..], 255 - ink);
    return out;
}

/// Both the returned pixels and the original pixels belong to the caller.
/// The returned view borrows whole rows and retains the separator as context.
pub fn center(src: GrayImage, box: BBox) Band {
    const original: Band = .{ .image = src, .box = box };
    const ink = foreground(src) orelse return original;
    const top = edgeDepth(src, ink, false, false);
    const bottom = edgeDepth(src, ink, true, false);
    if ((top == 0 and bottom == 0) or !hasCenter(src, ink)) return original;

    const end = src.height - bottom;
    return slice(src, box, top, end);
}

fn slice(src: GrayImage, box: BBox, top: u32, end: u32) Band {
    const y0 = @as(u64, top) * box.h / src.height;
    const y1 = (@as(u64, end) * box.h + src.height - 1) / src.height;
    var mapped = box;
    mapped.y +|= @intCast(y0);
    mapped.h = @intCast(y1 - y0);
    return .{
        .image = .{ .width = src.width, .height = end - top, .pixels = src.pixels[top * src.width .. end * src.width] },
        .box = mapped,
    };
}

test "neighboring fragments are excluded on both polarities with outward page rounding" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 100, 30, 255);
    defer src.deinit(a);
    const box: BBox = .{ .x = 10, .y = 20, .w = 200, .h = 53 };
    for (0..30) |y| {
        if (y >= 4 and y < 9 or y >= 23 and y < 27) continue;
        for (0..5) |i| @memset(src.rowMut(@intCast(y))[10 + 12 * i ..][0..4], 0);
    }
    for (0..2) |_| {
        const band = center(src, box);
        try std.testing.expectEqual(23, band.image.height);
        try std.testing.expectEqual(src.row(4).ptr, band.image.pixels.ptr);
        try std.testing.expectEqual(BBox{ .x = 10, .y = 27, .w = 200, .h = 41 }, band.box);
        for (src.pixels) |*px| px.* = 255 - px.*;
    }
}

test "a separator may extend past the outer third but the discarded ink may not" {
    const a = std.testing.allocator;
    var src = try GrayImage.init(a, 144, 36);
    defer src.deinit(a);
    const box: BBox = .{ .x = 5, .y = 9, .w = 144, .h = 36 };
    for ([_]u8{ 0, 255 }) |ink| {
        for ([_]bool{ false, true }) |bottom| {
            @memset(src.pixels, 255 - ink);
            for (0..12) |i| {
                const y: u32 = @intCast(if (bottom) 35 - i else i);
                for (0..6) |x| @memset(src.rowMut(y)[12 + 16 * x ..][0..3], ink);
            }
            for (15..21) |y| @memset(src.rowMut(@intCast(y))[30..110], ink);
            const band = center(src, box);
            try std.testing.expectEqual(24, band.image.height);
            try std.testing.expectEqual(if (bottom) box.y else box.y + 12, band.box.y);
            try std.testing.expect(std.mem.allEqual(u8, band.image.row(if (bottom) 23 else 0), 255 - ink));
            @memset(src.rowMut(if (bottom) 23 else 12)[30..110], ink);
            try std.testing.expectEqual(box, center(src, box).box);
        }
    }
}

test "edge marks, borders and empty centers do not establish another line" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 100, 30, 255);
    defer src.deinit(a);
    const box: BBox = .{ .x = 0, .y = 0, .w = 100, .h = 30 };
    for (0..4) |y| {
        for (0..5) |i| @memset(src.rowMut(@intCast(y))[10 + 12 * i ..][0..4], 0);
    }
    try std.testing.expectEqual(box, center(src, box).box);
    @memset(src.rowMut(15)[20..60], 0);
    for (0..4) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row, 255);
        @memset(row[30..40], 0);
    }
    @memset(src.rowMut(29), 0);
    try std.testing.expectEqual(box, center(src, box).box);
}

/// A sheared strip still uses the original x coordinates. For cropped
/// vertical bands map both sloped edges back to an enclosing page box.
pub fn undoShear(word: BBox, line: BBox, height: u32, rise: i32) BBox {
    if (line.w == 0 or height == 0 or word.h == line.h) return word;
    const scale = @as(f64, @floatFromInt(rise)) * @as(f64, @floatFromInt(line.h)) /
        @as(f64, @floatFromInt(height));
    const w: f64 = @floatFromInt(line.w);
    const start: f64 = @floatFromInt(word.x -| line.x);
    const finish = start + @as(f64, @floatFromInt(word.w));
    const a = scale * (start / w - 0.5);
    const b = scale * (finish / w - 0.5);
    const top: f64 = @floatFromInt(word.y -| line.y);
    const bottom = top + @as(f64, @floatFromInt(word.h));
    const limit: f64 = @floatFromInt(line.h);
    const first: u32 = @intFromFloat(@floor(std.math.clamp(top + @min(a, b), 0, limit)));
    const end: u32 = @intFromFloat(@ceil(std.math.clamp(bottom + @max(a, b), 0, limit)));
    return .{ .x = word.x, .w = word.w, .y = line.y +| first, .h = end -| first };
}

test "undo line shear in scaled page coordinates" {
    const line: BBox = .{ .x = 100, .y = 50, .w = 320, .h = 80 };
    const word: BBox = .{ .x = 180, .y = 60, .w = 160, .h = 60 };
    for ([_]i32{ -8, 8 }) |rise| {
        try std.testing.expectEqual(BBox{ .x = 180, .y = 56, .w = 160, .h = 68 }, undoShear(word, line, 40, rise));
    }
}

test "sparse clipped strokes retain the margin and detached accents survive" {
    const a = std.testing.allocator;
    var src = try GrayImage.init(a, 240, 48);
    defer src.deinit(a);
    for ([_]u8{ 0, 255 }) |ink| {
        @memset(src.pixels, 255 - ink);
        for (0..4) |y| {
            for (0..4) |i| {
                const x = 10 + 55 * i;
                @memset(src.rowMut(@intCast(y))[x..][0..2], ink);
                @memset(src.rowMut(@intCast(47 - y))[x..][0..2], ink);
            }
        }
        try std.testing.expect(try clearFragments(a, src) == null);
        for (14..34) |y| @memset(src.rowMut(@intCast(y))[30..200], ink);
        const clean = (try clearFragments(a, src)).?;
        defer clean.deinit(a);
        try std.testing.expectEqual(ink, src.row(0)[10]);
        try std.testing.expectEqualSlices(u8, src.row(14), clean.row(14));
        for ([_]u32{ 0, 3, 44, 47 }) |y| try std.testing.expect(std.mem.allEqual(u8, clean.row(y), 255 - ink));
        // A wider base is evidence of a mark belonging to the main line.
        @memset(src.rowMut(3)[50..70], ink);
        @memset(src.rowMut(44)[50..70], ink);
        try std.testing.expect(try clearFragments(a, src) == null);
    }
}

fn edgeRow(src: GrayImage, bottom: bool, depth: u32) []const u8 {
    return src.row(if (bottom) src.height - 1 - depth else depth);
}

fn columnDepth(src: GrayImage, ink: u8, bottom: bool, x: u32, limit: u32) u32 {
    var depth = limit;
    while (depth != 0) : (depth -= 1) {
        if (edgeRow(src, bottom, depth - 1)[x] == ink) return depth;
    }
    return 0;
}

/// A few pixels of an adjacent line can occupy the very first or last
/// row without forming a complete band. Tesseract uses these extrema to
/// set the scale of every glyph. Only clear islands that touch the cut,
/// with a local paper gap below them (above for the bottom edge).
pub fn clearEdgeIslands(a: std.mem.Allocator, src: GrayImage) !?GrayImage {
    const ink = foreground(src) orelse return null;
    if (!hasCenter(src, ink)) return null;
    const limit = src.height / 12;
    const gap = (src.height + 5) / 6;
    const margin = src.height / 20;
    var out: ?GrayImage = null;
    for ([_]bool{ false, true }) |bottom| {
        const edge = edgeRow(src, bottom, 0);
        if (std.mem.findScalar(u8, edge, ink) == null) continue;
        var x: u32 = 0;
        while (x < src.width) {
            const start = x;
            var depth: u32 = 0;
            while (x < src.width) : (x += 1) {
                const d = columnDepth(src, ink, bottom, x, limit);
                if (d == 0) break;
                depth = @max(depth, d);
            }
            const end = x;
            if (x < src.width) x += 1;
            if (depth == 0 or end - start > src.height / 2 or
                std.mem.findScalar(u8, edge[start..end], ink) == null) continue;
            const left = start -| margin;
            const right = @min(src.width, end + margin);
            for (depth..depth + gap) |y| {
                const row = edgeRow(src, bottom, @intCast(y));
                if (std.mem.findScalar(u8, row[left..right], ink) != null) break;
            } else {
                if (out == null) out = try src.clone(a);
                for (0..depth) |y| {
                    const row: u32 = @intCast(if (bottom) src.height - 1 - y else y);
                    @memset(out.?.rowMut(row)[start..end], 255 - ink);
                }
            }
        }
    }
    return out;
}

test "clear isolated edge fragments without erasing accents or punctuation" {
    const a = std.testing.allocator;
    var src = try GrayImage.init(a, 180, 48);
    defer src.deinit(a);
    for ([_]u8{ 0, 255 }) |ink| {
        @memset(src.pixels, 255 - ink);
        for (15..33) |y| @memset(src.rowMut(@intCast(y))[20..150], ink);
        // An accent over a nearby stem, a tall mark and a floating dot.
        @memset(src.rowMut(0)[35..39], ink);
        for (8..16) |y| @memset(src.rowMut(@intCast(y))[38..41], ink);
        for (0..6) |y| @memset(src.rowMut(@intCast(y))[72..75], ink);
        @memset(src.rowMut(2)[95..98], ink);
        try std.testing.expect(try clearEdgeIslands(a, src) == null);
        @memset(src.rowMut(0)[120..124], ink);
        @memset(src.rowMut(47)[45..47], ink);
        const clean = (try clearEdgeIslands(a, src)).?;
        defer clean.deinit(a);
        try std.testing.expectEqual(ink, src.row(0)[121]);
        @memset(src.rowMut(0)[120..124], 255 - ink);
        @memset(src.rowMut(47)[45..47], 255 - ink);
        try std.testing.expectEqualSlices(u8, src.pixels, clean.pixels);
    }
}

test "scattered gutter ink needs a full height of paper separating it from real text" {
    const a = std.testing.allocator;
    var src = try GrayImage.init(a, 200, 40);
    defer src.deinit(a);
    for ([_]u8{ 0, 255 }) |ink| {
        @memset(src.pixels, 255 - ink);
        for (10..30) |y| @memset(src.rowMut(@intCast(y))[45..155], ink);
        for ([_]u32{ 4, 15, 22 }) |y| {
            src.rowMut(y)[4] = ink;
            src.rowMut(y)[195] = ink;
        }
        try std.testing.expect(try clearFragments(a, src) == null);
        src.rowMut(35)[2] = ink;
        src.rowMut(35)[198] = ink;
        const cleaned = (try clearFragments(a, src)).?;
        defer cleaned.deinit(a);
        try std.testing.expectEqual(ink, src.row(35)[2]);
        for (0..src.height) |y| {
            const row = cleaned.row(@intCast(y));
            try std.testing.expect(std.mem.allEqual(u8, row[0..45], 255 - ink));
            try std.testing.expect(std.mem.allEqual(u8, row[155..], 255 - ink));
            try std.testing.expectEqualSlices(u8, src.row(@intCast(y))[45..155], row[45..155]);
        }
        src.rowMut(14)[44] = ink;
        src.rowMut(14)[155] = ink;
        try std.testing.expect(try clearFragments(a, src) == null);
    }
}

test "compact borrows an oversized line's ink and maps its margins outward" {
    const a = std.testing.allocator;
    var src = try GrayImage.init(a, 60, 24);
    defer src.deinit(a);
    const box: BBox = .{ .x = 9, .y = 10, .w = 120, .h = 49 };
    for ([_]u8{ 20, 235 }) |ink| {
        @memset(src.pixels, 255 - ink);
        for (8..20) |y| {
            const row = src.rowMut(@intCast(y));
            for (0..6) |x| @memset(row[10 * x ..][0..3], ink);
        }
        const view = measure(src).?.compact(src, box);
        try std.testing.expectEqual(16, view.image.height);
        try std.testing.expectEqual(src.row(6).ptr, view.image.pixels.ptr);
        try std.testing.expectEqual(BBox{ .x = 9, .y = 22, .w = 120, .h = 33 }, view.box);
        try std.testing.expect(measure(view.image) == null);
        // A detached dot must expand the band, even at the edge.
        src.rowMut(0)[4] = ink;
        try std.testing.expect(measure(src) == null);
        @memset(src.pixels, 255 - ink);
        for (6..10) |y| @memset(src.rowMut(@intCast(y)), ink);
        try std.testing.expect(measure(src) == null);
    }
}

test "balanced scale fills missing paper without projecting it onto the page" {
    const a = std.testing.allocator;
    var src = try GrayImage.init(a, 32, 12);
    defer src.deinit(a);
    const box: BBox = .{ .x = 5, .y = 8, .w = 64, .h = 24 };
    for ([_]u8{ 20, 235 }) |ink| {
        const paper = 255 - ink;
        @memset(src.pixels, paper);
        for (5..11) |y| @memset(src.rowMut(@intCast(y))[4..10], ink);
        src.rowMut(11)[8] = if (ink == 20) 220 else 35;
        const band = (try measure(src).?.balanced(a, src, box)).?;
        defer band.image.deinit(a);
        try std.testing.expectEqual(12, band.image.height);
        try std.testing.expectEqualSlices(u8, src.pixels[64..], band.image.pixels[0..320]);
        for (band.image.pixels[320..]) |px| try std.testing.expectEqual(paper, px);
        try std.testing.expectEqual(BBox{ .x = 5, .y = 12, .w = 64, .h = 20 }, band.box);
    }
}

test "half-height verification requires a distinct view and preserves original margins" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 32, 16, 250);
    defer src.deinit(a);
    const box: BBox = .{ .x = 5, .y = 8, .w = 32, .h = 16 };
    for (4..12) |y| @memset(src.rowMut(@intCast(y))[6..14], 10);
    const ink = measure(src).?;
    try std.testing.expect(try ink.halfHeight(a, src, box) == null);
    const tighter = (try ink.balanced(a, src, box)).?;
    try std.testing.expectEqual(14, tighter.image.height);
    try std.testing.expectEqual(src.row(1).ptr, tighter.image.pixels.ptr);
}

test "off-center short baseline has excess paper on only one side" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 36, 14, 255);
    defer src.deinit(a);
    for (4..14) |y| @memset(src.rowMut(@intCast(y))[6..14], 0);
    try std.testing.expect(measure(src) == null);
    const box: BBox = .{ .x = 2, .y = 5, .w = 36, .h = 14 };
    const view = baselineScale(src).?.compact(src, box);
    try std.testing.expectEqual(12, view.image.height);
    try std.testing.expectEqual(7, view.box.y);
    @memset(src.pixels, 255);
    for (2..12) |y| @memset(src.rowMut(@intCast(y))[6..14], 0);
    try std.testing.expect(baselineScale(src) == null);
}

/// A short wrapped paragraph can arrive as one bilevel strip. Only
/// split similarly sized text bodies. Detached marks and clipped
/// neighboring lines lack the height or the repeated stroke edges.
pub fn wrapped(src: GrayImage, box: BBox, bands: *[3]Band) ?[]const Band {
    const ink = foreground(src) orelse return null;
    const h = src.height;
    const w = src.width;
    const gap = @max(2, h / 32);
    var count: usize = 0;
    var start: u32 = 0;
    var end: u32 = 0;
    var strokes: u32 = 0;
    var previous_end: u32 = 0;
    var top: u32 = 0;
    var shortest = h;
    var tallest: u32 = 0;
    for (0..h + 1) |i| {
        const y: u32 = @intCast(i);
        if (y < h) {
            const row = src.row(y);
            const coverage = std.mem.countScalar(u8, row, ink);
            if (coverage >= 2 and 100 * coverage >= w) {
                if (end == 0) start = y;
                end = y + 1;
                var runs: u32 = 0;
                var prev = false;
                for (row) |v| {
                    runs += @intFromBool(v == ink and !prev);
                    prev = v == ink;
                }
                strokes += @intFromBool(runs >= 5);
                continue;
            }
        }
        if (end == 0 or (y < h and y + 1 - end < gap)) continue;
        const height = end - start;
        if (7 * height >= h and 4 * strokes >= height) {
            if (count == bands.len) return null;
            if (count != 0) {
                const cut = (previous_end + start) / 2;
                bands[count - 1] = slice(src, box, top, cut);
                top = cut;
            }
            previous_end = end;
            shortest = @min(shortest, height);
            tallest = @max(tallest, height);
            count += 1;
        }
        end = 0;
        strokes = 0;
    }
    if (count < 2 or 3 * shortest < 2 * tallest) return null;
    // A shared vertical gutter suggests parallel columns. Reading
    // across it would interleave words from different paragraphs.
    var blank: u32 = 0;
    for (w / 4..w - w / 4) |x| {
        for (0..h) |y| {
            if (src.pixels[y * w + x] == ink) {
                blank = 0;
                break;
            }
        } else {
            blank += 1;
            if (blank >= tallest) return null;
        }
    }
    bands[count - 1] = slice(src, box, top, h);
    return bands[0..count];
}

test "wrapped rows keep every scanline and exclude columns, accents and clipped neighbors" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 240, 60, 255);
    defer img.deinit(a);
    const box = BBox{ .x = 7, .y = 10, .w = 480, .h = 90 };
    var bands: [3]Band = undefined;
    for (0..3) |i| {
        for (i * 20 + 2..i * 20 + 18) |y| {
            for (0..24) |x| @memset(img.rowMut(@intCast(y))[10 * x ..][0..4], 0);
        }
    }
    for (0..2) |_| {
        const parts = wrapped(img, box, &bands).?;
        try std.testing.expectEqual(3, parts.len);
        for (parts, 0..) |part, i| {
            try std.testing.expectEqual(img.row(@intCast(i * 20)).ptr, part.image.pixels.ptr);
            try std.testing.expectEqual(20, part.image.height);
            try std.testing.expectEqual(10 + 30 * i, part.box.y);
            try std.testing.expectEqual(30, part.box.h);
        }
        for (img.pixels) |*px| px.* = 255 - px.*;
    }
    for (0..60) |y| @memset(img.rowMut(@intCast(y))[90..130], 255);
    try std.testing.expect(wrapped(img, box, &bands) == null);
    @memset(img.pixels[4 * 240 .. 20 * 240], 255);
    @memset(img.pixels[40 * 240 .. 54 * 240], 255);
    for (22..38) |y| @memset(img.rowMut(@intCast(y))[92..128], 0);
    try std.testing.expect(wrapped(img, box, &bands) == null);
}
