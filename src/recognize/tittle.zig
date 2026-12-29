//! A blurred dot and stem can share a single scan row. Measure the
//! valley on the source grid before the line is enlarged for inference.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;

pub const Views = struct {
    light: GrayImage,
    medium: GrayImage,

    // A local change can shift a different CTC peak in the word.
    // Allow one stem width around the projected inclusive frame span.
    pub fn overlaps(self: Views, first: u32, last: u32, steps: usize, scaled: u32, pad: u32) bool {
        const margin = @max(1, self.light.height / 6);
        const span = @import("projection.zig").columns(self.light.width, margin, first, last, steps, scaled, pad) orelse return false;
        for (0..self.light.height) |y| {
            const a = self.light.row(@intCast(y));
            const b = self.medium.row(@intCast(y));
            if (!std.mem.eql(u8, a[span.start..span.end], b[span.start..span.end])) return true;
        }
        return false;
    }

    // Check the changed source columns against the selected token.
    // A blurred dot on a neighboring i can otherwise affect a later l.
    pub fn aligned(self: Views, spans: []const @import("ctc.zig").CharSpan, i: usize, grid: @import("GlyphField.zig").Grid) bool {
        for (0..self.light.height) |y| {
            const a = self.light.row(@intCast(y));
            const b = self.medium.row(@intCast(y));
            var x: u32 = 0;
            while (x < a.len) {
                if (a[x] == b[x]) {
                    x += 1;
                    continue;
                }
                const start = x;
                while (x < a.len and a[x] != b[x]) x += 1;
                if (grid.alignedToken(spans, i, self.light.width, 0, .{ .start = start, .end = x })) return true;
            }
        }
        return false;
    }

    pub fn deinit(self: Views, a: std.mem.Allocator) void {
        self.light.deinit(a);
        self.medium.deinit(a);
    }
};

pub const Stem = enum { flared, straight, offset, narrow, blurred };

const Patch = struct {
    image: GrayImage,
    paper: u8,
    range: u32,

    fn ink(self: Patch, x: u32, y: u32) u32 {
        return @abs(@as(i16, self.paper) - self.image.row(y)[x]);
    }

    fn mass(self: Patch, x: u32, y: u32) u32 {
        return self.ink(x - 1, y) + self.ink(x, y) + self.ink(x + 1, y);
    }

    fn left(self: Patch, x: u32, y: u32) u32 {
        return self.ink(x - 2, y) + self.ink(x - 1, y);
    }

    fn valley(self: Patch, x: u32, y: u32, kind: Stem) bool {
        const r = self.range;
        const peak = self.ink(x, y - 1);
        if (2 * peak < r or 2 * self.ink(x, y + 1) < r) return false;
        // The top peak is compact, with paper on both sides. Count a
        // plateau only once, at its rightmost column.
        const l = self.ink(x - 1, y - 1);
        const right = self.ink(x + 1, y - 1);
        if (l > peak or right >= peak) return false;
        if (kind == .offset or kind == .narrow or kind == .blurred) {
            // A low-resolution dot may occupy just one sample. Its
            // outside edges still need to fall below half coverage.
            if (2 * @max(self.ink(x - 2, y - 1), self.ink(x + 2, y - 1)) > r) return false;
        } else {
            if (4 * @max(l, right) < r) return false;
            for (y - 2..y) |row| {
                if (3 * @max(self.ink(x - 2, @intCast(row)), self.ink(x + 2, @intCast(row))) > r) return false;
            }
        }
        if (y >= 3 and 2 * self.strongest(x, y - 3) >= r) return false;
        if (3 * @min(self.strongest(x, y + 2), self.strongest(x, y + 3)) < r) return false;

        const trough = self.mass(x, y);
        const dot = self.mass(x, y - 1);
        const stem = self.mass(x, y + 1);
        const shoulder = @min(dot, stem);
        if (trough == 0) return false;
        if (kind == .blurred) {
            // Blur fills the gap above half coverage. Compare the
            // trough with three rows of shaft so a flared top serif
            // alone cannot establish recovery. Both the center and
            // total ink must drop, even if the stroke shifts sideways.
            const shaft = @min(self.ink(x, y + 1), self.ink(x, y + 2), self.ink(x, y + 3));
            if (2 * shaft < r or 8 * self.strongest(x, y) + r > 8 * @min(shaft, peak)) return false;
            const level = @min(shoulder, self.mass(x, y + 2), self.mass(x, y + 3));
            if (4 * trough > 3 * level or 4 * trough + r > 4 * level) return false;
            if (3 * @min(self.ink(x - 1, y + 1), self.ink(x + 1, y + 1)) >= 2 * r) return false;

            // A compact dot has paper on each side. Reject a widening
            // cap or a horizontal line above the measured peak.
            const sides = self.ink(x - 2, y - 1) + self.ink(x + 2, y - 1);
            if (3 * @max(self.ink(x - 2, y - 1), self.ink(x + 2, y - 1)) > r) return false;
            if (y == 1) return true;
            const a = self.ink(x - 2, y - 2);
            const b = self.ink(x + 2, y - 2);
            return 3 * @max(a, b) <= r and a + b + self.mass(x, y - 2) <= dot + sides;
        }
        if (kind == .narrow) {
            // A narrow shaft can be part of a larger column run.
            // Test the entire trough for a through stroke. A shift
            // to either side can leave a light central pixel on an l.
            const through = self.strongest(x, y);
            if (2 * through > r or 4 * stem < 3 * dot or
                3 * @min(self.ink(x, y + 2), self.ink(x, y + 3)) < r) return false;
            const recovery = @min(peak, self.ink(x, y + 1)) -| through;
            if (6 * recovery < r or 5 * (shoulder -| trough) < r) return false;
            // A top serif may taper into the upright. The central
            // stroke must regain coverage below the gap as well.
            return 2 * @min(peak, self.ink(x, y + 1)) >= r and
                3 * @min(self.ink(x - 1, y + 1), self.ink(x + 1, y + 1)) < 2 * r;
        }
        if (kind == .offset) {
            // An off-axis dot can overlap the stem in the center
            // column. The shoulder then appears mainly on one side.
            // Require a localized left serif directly below the dip.
            // Persistent ink beside the stem indicates a neighboring
            // stroke or crossbar, not the start of a dotted stem.
            const flare = self.left(x, y + 1);
            const adjacent = @max(self.left(x, y - 1), self.left(x, y), self.left(x, y + 2));
            if (3 * flare < 3 * adjacent + r or 2 * self.ink(x - 2, y + 2) >= r or
                2 * @min(self.ink(x - 1, y + 1), self.ink(x + 1, y + 1)) >= r) return false;
            if (8 * shoulder >= 8 * trough + r) return true;

            // The serif can extend outside the three-column stem.
            // Look for a fading dot and a stronger flare when the
            // center of the stem alone does not regain enough ink.
            return 2 * flare >= 2 * adjacent + r and 8 * dot >= 8 * trough + r;
        }
        if (5 * trough > 4 * shoulder or 4 * (shoulder - trough) < r) return false;
        // A continuous ascender often has a serif at its very top. A
        // dotted serif stem flares below the valley, then narrows again.
        const flare = self.left(x, y + 1);
        if (3 * flare >= 3 * @max(self.left(x, y - 1), self.left(x, y)) + r and
            4 * flare >= 4 * self.left(x, y + 2) + r) return kind == .flared;
        if (kind != .straight) return false;

        // A dark crossbar on both sides of the stroke is part of
        // the letter, even if the ascender above it has a weak row.
        if (3 * @min(self.ink(x - 1, y + 1), self.ink(x + 1, y + 1)) >= 2 * r) return false;

        // An unflared stem must recover on its own axis. A drop only
        // at the edges is consistent with the end of a top serif, as
        // is a cap substantially broader than the stroke underneath.
        const center = self.ink(x, y);
        return 4 * stem >= 3 * dot and 3 * center <= 2 * r and
            4 * center <= 3 * @min(peak, self.ink(x, y + 1));
    }

    fn strongest(self: Patch, x: u32, y: u32) u32 {
        return @max(self.ink(x - 1, y), self.ink(x, y), self.ink(x + 1, y));
    }
};

pub fn measure(a: std.mem.Allocator, src: GrayImage, kind: Stem) !?Views {
    if (src.height < 7 or src.width < src.height or src.width > 12 * src.height) return null;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    if (hi - lo < 64) return null;
    var sum: u64 = 0;
    for (src.pixels) |v| sum += v;
    const paper = if (2 * sum > (@as(u64, lo) + hi) * src.pixels.len) hi else lo;
    const patch = Patch{ .image = src, .paper = paper, .range = hi - lo };
    var views: ?Views = null;
    // The offset test can measure a single dot row touching the top.
    const start: usize = if (kind == .offset or kind == .narrow or kind == .blurred) 1 else 2;
    for (start..src.height / 2 + 1) |row| {
        const y: u32 = @intCast(row);
        for (2..src.width - 2) |col| {
            const x: u32 = @intCast(col);
            if (!patch.valley(x, y, kind)) continue;
            if (views == null) {
                const light = try src.clone(a);
                errdefer light.deinit(a);
                views = .{ .light = light, .medium = try src.clone(a) };
            }
            for (x - 1..x + 2) |i| {
                const ink = patch.ink(@intCast(i), y);
                // With central overlap, a faint attenuation can still
                // leave a continuous stem after vertical pooling.
                const weight: u32 = if (kind == .offset) 1 else 3;
                // A subpixel gap loses separation during pooling.
                // Keep some coverage in both views, even on the
                // stronger pass for a single-column shaft.
                const light: u8 = @intCast(if (kind == .narrow or kind == .blurred) (ink + 4) / 8 else (weight * ink + 2) / 4);
                const medium: u8 = @intCast(if (kind == .narrow or kind == .blurred) (3 * ink + 4) / 8 else (ink + 1) / 2);
                views.?.light.rowMut(y)[i] = if (paper == hi) hi - light else lo + light;
                views.?.medium.rowMut(y)[i] = if (paper == hi) hi - medium else lo + medium;
            }
        }
    }
    return views;
}

test "partial separation attenuates only a measured valley above a flared stem" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 14, 10, 240);
    defer img.deinit(a);
    for (2..8) |y| img.rowMut(@intCast(y))[6] = 40;
    img.rowMut(2)[7] = 90;
    img.rowMut(3)[6] = 120;
    try std.testing.expect(try measure(a, img, .flared) == null);
    img.rowMut(4)[5] = 50;
    for (0..2) |i| {
        const views = (try measure(a, img, .flared)).?;
        defer views.deinit(a);
        for (img.pixels, views.light.pixels, views.medium.pixels, 0..) |v, p, q, idx| {
            if (idx == 3 * img.width + 6) {
                try std.testing.expectEqual(@as(u8, if (i == 0) 150 else 105), p);
                try std.testing.expectEqual(@as(u8, if (i == 0) 180 else 75), q);
            } else {
                try std.testing.expectEqual(v, p);
                try std.testing.expectEqual(v, q);
            }
        }
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
    img.rowMut(3)[6] = 240;
    try std.testing.expect(try measure(a, img, .flared) == null);
    img.rowMut(3)[6] = 120;
    img.rowMut(2)[8] = 40;
    try std.testing.expect(try measure(a, img, .flared) == null);
}

test "unflared stems require a central trough and a compact top" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 12, 10, 240);
    defer img.deinit(a);
    for (2..9) |y| img.rowMut(@intCast(y))[5] = 40;
    img.rowMut(2)[6] = 180;
    img.rowMut(3)[5] = 135;
    for (0..2) |_| {
        const views = (try measure(a, img, .straight)).?;
        defer views.deinit(a);
        try std.testing.expect(views.light.row(3)[5] != img.row(3)[5]);
        try std.testing.expectEqual(img.row(4)[5], views.medium.row(4)[5]);
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
    img.rowMut(4)[4] = 60;
    img.rowMut(4)[6] = 60;
    try std.testing.expect(try measure(a, img, .straight) == null);
    img.rowMut(4)[4] = 240;
    img.rowMut(4)[6] = 240;
    // A wide cap can produce the same trough above an ascender.
    img.rowMut(2)[4] = 130;
    try std.testing.expect(try measure(a, img, .straight) == null);
    // The stem is continuous even though the stroke edges thin out.
    img.rowMut(2)[4] = 240;
    img.rowMut(4)[6] = 180;
    img.rowMut(3)[5] = 40;
    try std.testing.expect(try measure(a, img, .straight) == null);
}

test "an offset dot needs a short flare below a shallow trough" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 15, 12, 240);
    defer img.deinit(a);
    for (2..10) |y| img.rowMut(@intCast(y))[7] = 40;
    img.rowMut(2)[6] = 125;
    img.rowMut(3)[6] = 160;
    img.rowMut(4)[6] = 45;
    img.rowMut(4)[5] = 115;
    try std.testing.expect(try measure(a, img, .flared) == null);
    for (0..2) |i| {
        const views = (try measure(a, img, .offset)).?;
        defer views.deinit(a);
        try std.testing.expectEqual(@as(u8, if (i == 0) 190 else 65), views.light.row(3)[7]);
        try std.testing.expect(views.overlaps(11, 11, 23, 60, 16));
        try std.testing.expect(!views.overlaps(4, 5, 23, 60, 16));
        try std.testing.expect(!views.overlaps(17, 18, 23, 60, 16));
        try std.testing.expectEqualSlices(u8, img.row(4), views.medium.row(4));
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
    img.rowMut(5)[5] = 115;
    try std.testing.expect(try measure(a, img, .offset) == null);
    img.rowMut(5)[5] = 240;
    img.rowMut(4)[8] = 45;
    try std.testing.expect(try measure(a, img, .offset) == null);
}

test "a top-edge dot can fade into a flared shoulder without a full row gap" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 13, 9, 240);
    defer img.deinit(a);
    for (0..7) |y| img.set(6, @intCast(y), 40);
    // The dot fades on the right. The serif starts two columns
    // to the left, outside the three central samples of the stem.
    img.set(7, 0, 120);
    img.set(7, 1, 175);
    img.set(4, 2, 65);
    for (0..2) |_| {
        const views = (try measure(a, img, .offset)).?;
        defer views.deinit(a);
        try std.testing.expect(views.light.row(1)[6] != views.medium.row(1)[6]);
        try std.testing.expectEqualSlices(u8, img.row(0), views.light.row(0));
        try std.testing.expectEqualSlices(u8, img.row(2), views.medium.row(2));
        for (img.pixels) |*px| px.* = 255 - px.*;
    }
    img.set(4, 3, 80);
    try std.testing.expect(try measure(a, img, .offset) == null);
    img.set(4, 3, 240);
    img.set(7, 1, 120);
    try std.testing.expect(try measure(a, img, .offset) == null);
}

test "a narrow tittle needs a local gap across the whole shaft" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 15, 10, 230);
    defer img.deinit(a);
    for (1..9) |y| img.set(6, @intCast(y), 30);
    img.set(6, 2, 150);
    // An adjacent letter touches the foot. The column run alone
    // cannot identify the two letters.
    @memset(img.rowMut(8)[6..13], 30);
    for (3..9) |y| img.set(12, @intCast(y), 30);
    for (0..2) |i| {
        const views = (try measure(a, img, .narrow)).?;
        defer views.deinit(a);
        try std.testing.expectEqual(@as(u8, if (i == 0) 220 else 35), views.light.at(6, 2));
        try std.testing.expectEqual(@as(u8, if (i == 0) 200 else 55), views.medium.at(6, 2));
        try std.testing.expectEqualSlices(u8, img.row(8), views.medium.row(8));
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
    img.set(7, 2, 35);
    try std.testing.expect(try measure(a, img, .narrow) == null);
}

test "a blurred dot needs a compact peak and sustained recovery down the stem" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 14, 11, 240);
    defer img.deinit(a);
    for (1..10) |y| @memset(img.rowMut(@intCast(y))[5..7], 40);
    // The shaft stays above half coverage even in the gap.
    @memset(img.rowMut(2)[5..7], 120);
    const spans = [_]@import("ctc.zig").CharSpan{
        .{ .start_t = 0, .end_t = 0, .label = 1, .prob = 1 },
        .{ .start_t = 12, .end_t = 12, .label = 2, .prob = 1 },
    };
    const grid = @import("GlyphField.zig").Grid{ .steps = 22, .scaled = img.width, .pad = 4 };
    for (0..2) |_| {
        try std.testing.expect(try measure(a, img, .narrow) == null);
        const views = (try measure(a, img, .blurred)).?;
        defer views.deinit(a);
        try std.testing.expect(views.aligned(&spans, 0, grid));
        try std.testing.expect(!views.aligned(&spans, 1, grid));
        try std.testing.expectEqualSlices(u8, img.row(1), views.light.row(1));
        try std.testing.expectEqualSlices(u8, img.row(3), views.medium.row(3));
        try std.testing.expect(views.light.at(6, 2) != views.medium.at(6, 2));
        for (img.pixels) |*px| px.* = 255 - px.*;
    }
    @memset(img.rowMut(4)[5..7], 120);
    try std.testing.expect(try measure(a, img, .blurred) == null);
    @memset(img.rowMut(4)[5..7], 40);
    @memset(img.rowMut(0)[4..8], 40);
    try std.testing.expect(try measure(a, img, .blurred) == null);
}
