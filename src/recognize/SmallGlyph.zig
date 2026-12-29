//! Stroke evidence on the original sampling grid of small print.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const projection = @import("projection.zig");
const SmallGlyph = @This();

src: GrayImage,
paper: u8,
dark: bool,
range: i32,
window: ?projection.Columns = null,

pub fn init(src: GrayImage) ?SmallGlyph {
    if (src.width < 5 or src.height < 7 or src.height > 20) return null;
    return fromRuns(projection.Runs.init(src) orelse return null);
}

pub fn fromRuns(runs: projection.Runs) SmallGlyph {
    return .{ .src = runs.src, .paper = runs.paper, .dark = runs.dark, .range = @intCast(runs.contrast()) };
}

fn ink(self: SmallGlyph, x: u32, y: u32) i32 {
    return @abs(@as(i16, self.paper) - self.src.at(x, y));
}

// A descender reaching the image boundary lacks a paper sample below
// its hook. Reject horizontal rules and isolated speckles at the edge.
pub fn touchesBottom(self: SmallGlyph, cols: projection.Columns) bool {
    return self.touchesRow(cols, self.src.height - 1);
}

// A rule can occupy the last rows of the crop, hiding the end of a
// descender. Look for a supported stroke above it, below the body of
// the line. Never treat the rule itself as evidence of a tail.
pub fn hasTail(self: SmallGlyph, cols: projection.Columns) bool {
    const rule = projection.bottomRule(self.src, self.paper, @intCast(self.range));
    const y = self.src.height - 1 - rule;
    var occupied: usize = 0;
    for (self.src.row(y)) |v| {
        if (3 * @abs(@as(i16, self.paper) - v) >= self.range) occupied += 1;
    }
    return 3 * occupied <= self.src.width and self.touchesRow(cols, y);
}

fn touchesRow(self: SmallGlyph, cols: projection.Columns, y: u32) bool {
    var x = cols.start;
    while (x < cols.end) : (x += 1) {
        if (3 * self.ink(x, y) < self.range or
            2 * @max(self.ink(x -| 1, y - 1), self.ink(x, y - 1), self.ink(@min(x + 1, self.src.width - 1), y - 1)) < self.range) continue;
        var left = x;
        while (left > 0 and 3 * self.ink(left - 1, y) >= self.range) left -= 1;
        var right = x + 1;
        while (right < self.src.width and 3 * self.ink(right, y) >= self.range) right += 1;
        return 2 * (right - left) <= self.src.height;
    }
    return false;
}

test "a supported descender touches only its own span in either polarity" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 12, 8, 240);
    defer img.deinit(a);
    img.set(2, 6, 20);
    img.set(3, 7, 125);
    img.set(9, 7, 20);
    const cols = projection.Columns{ .start = 1, .end = 5 };
    for (0..2) |_| {
        const glyph = init(img).?;
        try std.testing.expect(glyph.touchesBottom(cols));
        try std.testing.expect(!glyph.touchesBottom(.{ .start = 6, .end = 10 }));
        for (img.pixels) |*px| px.* = 255 - px.*;
    }
    @memset(img.pixels[84..], 20);
    try std.testing.expect(!init(img).?.touchesBottom(cols));
}

test "only a localized tail above a thin rule supports a descender" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 18, 12, 230);
    defer img.deinit(a);
    const cols = projection.Columns{ .start = 4, .end = 8 };
    img.set(6, 8, 20);
    img.set(5, 9, 20);
    @memset(img.rowMut(10), 20);
    @memset(img.rowMut(11), 20);
    for (0..2) |_| {
        const glyph = init(img).?;
        try std.testing.expect(!glyph.touchesBottom(cols));
        try std.testing.expect(glyph.hasTail(cols));
        try std.testing.expect(!glyph.hasTail(.{ .start = 9, .end = 16 }));
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
    img.set(5, 9, 230);
    try std.testing.expect(!init(img).?.hasTail(cols));
    @memset(img.rowMut(9), 20);
    try std.testing.expect(!init(img).?.hasTail(cols));
}

fn across(self: SmallGlyph, x: u32, y: u32) i32 {
    return self.ink(x -| 1, y) + self.ink(x, y) + self.ink(@min(x + 1, self.src.width - 1), y);
}

// Look for the middle ridge of an e between two curved strokes.
// Below the ridge, the bowl continues on the left and opens on the right.
fn ridge(self: SmallGlyph, x: u32, y: u32) bool {
    const r = self.range;
    const mid = self.ink(x, y);
    if (4 * mid <= r) return false;
    const up = self.ink(x, y - 1);
    const down = self.ink(x, y + 1);
    if (12 * (mid - @max(up, down)) < r) return false;
    const top = self.ink(x, y - 2);
    const bottom = self.ink(x, y + 2);
    if (4 * @min(top, bottom) < r or 12 * @min(top - up, bottom - down) < -r) return false;
    if (5 * @min(self.ink(x - 1, y), self.ink(x + 1, y)) <= r or
        3 * @max(self.ink(x - 2, y + 1), self.ink(x - 1, y + 1)) < r or
        2 * @min(self.ink(x + 1, y + 1), self.ink(x + 2, y + 1)) > r) return false;
    return self.across(x, y) > @max(self.across(x, y - 1), self.across(x, y + 1));
}

pub fn hasBar(self: SmallGlyph, cols: projection.Columns) bool {
    var x = @max(2, cols.start);
    while (x < @min(cols.end, self.src.width - 2)) : (x += 1) {
        var y: u32 = 2;
        while (y < self.src.height - 2) : (y += 1) {
            if (self.ridge(x, y)) return true;
        }
    }
    return false;
}

// Estimate vertical blur on a three-column support to avoid boosting
// individual noisy pixels. Leave the outer rows and paper level intact.
pub fn sharpen(self: SmallGlyph, a: std.mem.Allocator, strength: u2) !GrayImage {
    var view = try self.src.clone(a);
    var x: u32 = 0;
    while (x < self.src.width) : (x += 1) {
        var above = @divTrunc(self.across(x, 0), 3);
        var center = @divTrunc(self.across(x, 1), 3);
        var y: u32 = 1;
        while (y < self.src.height - 1) : (y += 1) {
            const below = @divTrunc(self.across(x, y + 1), 3);
            const detail = @divFloor((center * 2 - above - below) * strength, 4);
            const depth = std.math.clamp(self.ink(x, y) + detail, 0, self.range);
            view.set(x, y, projection.shade(self.paper, self.dark, @intCast(depth)));
            above = center;
            center = below;
        }
    }
    return view;
}

test "a weak crossbar needs a ridge in the projected bowl" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 10, 7, 250);
    defer img.deinit(a);
    for (1..6) |y| img.set(1, @intCast(y), 10);
    for (2..6) |x| {
        img.set(@intCast(x), 1, 35);
        img.set(@intCast(x), 5, 35);
    }
    const bowl = projection.Columns{ .start = 2, .end = 5 };
    try std.testing.expect(!init(img).?.hasBar(bowl));
    for (2..6) |x| img.set(@intCast(x), 3, 150);
    const expected = try a.alloc(u8, img.pixels.len);
    defer a.free(expected);
    for (0..2) |pass| {
        const glyph = init(img).?;
        try std.testing.expect(glyph.hasBar(bowl));
        try std.testing.expect(!glyph.hasBar(.{ .start = 6, .end = 10 }));
        const view = try glyph.sharpen(a, 1);
        defer view.deinit(a);
        try std.testing.expect(init(view).?.ink(3, 3) > glyph.ink(3, 3));
        try std.testing.expectEqualSlices(u8, img.row(0), view.row(0));
        try std.testing.expectEqualSlices(u8, img.row(6), view.row(6));
        if (pass == 0) {
            for (expected, view.pixels) |*out, v| out.* = 255 - v;
        } else try std.testing.expectEqualSlices(u8, expected, view.pixels);
        for (img.pixels) |*px| px.* = 255 - px.*;
    }
}

pub const Cap = enum { arm, crosspiece };

// A cap and a narrow shaft can share one pooling cell. Require the
// projected peak to meet a separate run before measuring its arms.
pub fn hasCap(self: SmallGlyph, cols: projection.Columns, index: usize, count: usize, kind: Cap) bool {
    if (count < 2 or index >= count) return false;
    var runs = projection.Runs.init(self.src) orelse return false;
    const rule = projection.bottomRule(self.src, runs.paper, runs.contrast());
    runs.src.height -= rule;
    var n: usize = 0;
    var selected: ?projection.Bounds = null;
    while (runs.next()) |r| : (n += 1) {
        if (n == index or index + 1 == count) selected = r;
        if (index == 0) break;
    }
    if (index != 0 and index + 1 != count and n != count) return false;
    const b = selected orelse return false;
    const w = b.end - b.start;
    const h = b.height();
    if (cols.start >= b.end or cols.end <= b.start or h < 6 or h * 2 < runs.src.height or w < 3 or w > h) return false;
    const quarter = (h + 2) / 4;
    var cap: u32 = 0;
    for (b.top..b.top + quarter) |y| {
        var width: u32 = 0;
        for (b.start..b.end) |x| {
            if (3 * self.ink(@intCast(x), @intCast(y)) >= self.range) width += 1;
        }
        cap = @max(cap, width);
    }
    if (4 * cap < 3 * w) return false;
    switch (kind) {
        .arm => {
            // Unlike a closed bowl the outer edge of the top arm
            // retreats before the middle bar reaches the stem.
            if (w * 2 < h) return false;
            var open = false;
            for (b.top + quarter..b.top + (h + 1) / 2) |row| {
                const y: u32 = @intCast(row);
                var left: i32 = 0;
                for (b.start..b.start + (w + 1) / 2) |x| left = @max(left, self.ink(@intCast(x), y));
                if (2 * left < self.range) return false;
                if (2 * self.ink(b.end - 1, y) < self.range) open = true;
            }
            return open;
        },
        .crosspiece => {
            // Both ends overhang a centered shaft. A matching foot
            // would instead be evidence for a serifed capital I.
            // A thin serif can fall between rows and miss the
            // half-coverage bounds entirely. Include the adjacent
            // baseline row, stopping before any measured rule.
            for (b.bottom - quarter..@min(b.bottom + 1, runs.src.height)) |row| {
                var foot: u32 = 0;
                for (b.start..b.end) |col| {
                    if (3 * self.ink(@intCast(col), @intCast(row)) >= self.range) foot += 1;
                }
                if (4 * foot >= 3 * cap) return false;
            }
            var shaft: projection.Bounds = .{};
            for (b.top + quarter..b.bottom) |row| {
                var occupied = false;
                for (b.start..b.end) |col| {
                    const x: u32 = @intCast(col);
                    if (2 * self.ink(x, @intCast(row)) < self.range) continue;
                    shaft.start = @min(shaft.start, x);
                    shaft.end = @max(shaft.end, x + 1);
                    occupied = true;
                }
                if (!occupied) return false;
            }
            return shaft.start > b.start and shaft.end < b.end and 2 * (shaft.end - shaft.start) <= cap;
        },
    }
}

test "capital arms need a gap in the bowl or a centered shaft without a foot" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 20, 14, 220);
    defer img.deinit(a);
    for (1..13) |y| {
        img.set(1, @intCast(y), 20);
        img.set(14, @intCast(y), 20);
    }
    @memset(img.rowMut(1)[1..9], 20);
    @memset(img.rowMut(1)[11..18], 20);
    @memset(img.rowMut(7)[1..7], 20);
    const left = projection.Columns{ .start = 2, .end = 6 };
    const right = projection.Columns{ .start = 13, .end = 17 };
    for (0..2) |_| {
        const glyph = init(img).?;
        try std.testing.expect(glyph.hasCap(left, 0, 2, .arm));
        try std.testing.expect(!glyph.hasCap(right, 0, 2, .arm));
        try std.testing.expect(glyph.hasCap(right, 1, 2, .crosspiece));
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
    @memset(img.rowMut(13)[11..18], 140);
    try std.testing.expect(!init(img).?.hasCap(right, 1, 2, .crosspiece));
    @memset(img.rowMut(13)[11..18], 220);
    for (1..8) |y| img.set(8, @intCast(y), 20);
    @memset(img.rowMut(12)[11..18], 20);
    try std.testing.expect(!init(img).?.hasCap(left, 0, 2, .arm));
    try std.testing.expect(!init(img).?.hasCap(right, 1, 2, .crosspiece));
}
