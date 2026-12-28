//! Quarter turns for isolated lines scanned along the page margin.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const BBox = @import("../segment/types.zig").BBox;

pub fn isSideways(src: GrayImage) bool {
    if (src.width < 3 or src.height < 2 * src.width) return false;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    if (hi - lo < 2) return false;
    const mid = (@as(u16, lo) + hi) / 2;
    var dark: usize = 0;
    for (src.pixels) |px| dark += @intFromBool(px <= mid);
    const dark_ink = 2 * dark <= src.pixels.len;

    // A tall digit or delimiter is still a single glyph. Look for
    // repeated stroke groups over a substantial part of the long axis.
    var first = src.height;
    var end: u32 = 0;
    var groups: u32 = 0;
    var previous = false;
    var components: u32 = 0;
    var wide: u32 = 0;
    var left = src.width;
    var right: u32 = 0;
    var depth: u32 = 0;
    for (0..src.height) |y| {
        var coverage: u32 = 0;
        for (src.row(@intCast(y)), 0..) |px, x| {
            if ((px <= mid) != dark_ink) continue;
            left = @min(left, @as(u32, @intCast(x)));
            right = @max(right, @as(u32, @intCast(x + 1)));
            coverage += 1;
        }
        const strong = coverage >= @max(1, src.width / 4);
        if (strong) {
            first = @min(first, @as(u32, @intCast(y)));
            end = @intCast(y + 1);
            groups += @intFromBool(!previous);
        }
        previous = strong;
        if (coverage != 0) depth += 1;
        if (depth != 0 and (coverage == 0 or y + 1 == src.height)) {
            // Sideways letters are usually wider than tall in this frame.
            // Upright letters stacked one above another should stay upright.
            components += 1;
            wide += @intFromBool(right - left > depth and 3 * (right - left) >= src.width);
            depth = 0;
            left = src.width;
            right = 0;
        }
    }
    if (groups < 4 or 2 * (end -| first) < 3 * src.width) return false;
    if (components >= 4 and wide >= 2) return true;

    // Joined letters may have no completely blank rows. Require repeated
    // ink crossings across half the strip, beyond one narrow scratch.
    var dense: u32 = 0;
    for (0..src.width) |x| {
        var runs: u32 = 0;
        var prev = false;
        for (0..src.height) |y| {
            const ink = (src.row(@intCast(y))[x] <= mid) == dark_ink;
            runs += @intFromBool(ink and !prev);
            prev = ink;
        }
        dense += @intFromBool(runs >= 5);
    }
    return 2 * dense >= src.width;
}

/// A 180 degree reversal of the result gives the other quarter turn.
pub fn counterclockwise(a: std.mem.Allocator, src: GrayImage) !GrayImage {
    const dst = try GrayImage.init(a, src.height, src.width);
    for (src.pixels, 0..) |px, i| {
        dst.pixels[(src.width - 1 - i % src.width) * src.height + i / src.width] = px;
    }
    return dst;
}

/// The decoder uses a local box with the original page extents swapped.
/// Undo the transform on half-open intervals before adding the page origin.
pub fn pageBox(word: BBox, line: BBox, clockwise: bool) BBox {
    return .{
        .x = line.x +| (if (clockwise) word.y else line.w -| word.y -| word.h),
        .y = line.y +| (if (clockwise) line.h -| word.x -| word.w else word.x),
        .w = word.h,
        .h = word.w,
    };
}

test "quarter turns preserve pixels and invert word bounds at nonzero origins" {
    const a = std.testing.allocator;
    var pixels = [_]u8{ 1, 2, 3, 4, 5, 6 };
    const image: GrayImage = .{ .width = 2, .height = 3, .pixels = &pixels };
    const turned = try counterclockwise(a, image);
    defer turned.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 2, 4, 6, 1, 3, 5 }, turned.pixels);
    std.mem.reverse(u8, turned.pixels);
    try std.testing.expectEqualSlices(u8, &.{ 5, 3, 1, 6, 4, 2 }, turned.pixels);
    const line: BBox = .{ .x = 7, .y = 12, .w = 20, .h = 60 };
    const word: BBox = .{ .x = 9, .y = 2, .w = 21, .h = 15 };
    try std.testing.expectEqual(BBox{ .x = 10, .y = 21, .w = 15, .h = 21 }, pageBox(word, line, false));
    try std.testing.expectEqual(BBox{ .x = 9, .y = 42, .w = 15, .h = 21 }, pageBox(word, line, true));
}

test "distinguish sideways type on either polarity from a narrow mark and stacked letters" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 12, 48, 255);
    defer src.deinit(a);
    for (0..48) |y| src.rowMut(@intCast(y))[5] = 0;
    try std.testing.expect(!isSideways(src));
    for ([_]bool{ false, true }) |side| {
        @memset(src.pixels, 255);
        for (0..4) |i| {
            const start = i * 12 + 1;
            for (start..start + @as(usize, if (side) 6 else 9)) |y| {
                const row = src.rowMut(@intCast(y));
                if (side) @memset(row[1..11], 0) else @memset(row[3..9], 0);
            }
        }
        try std.testing.expectEqual(side, isSideways(src));
        for (src.pixels) |*px| px.* = 255 - px.*;
        try std.testing.expectEqual(side, isSideways(src));
    }
}

const Mask = struct {
    image: GrayImage,
    mid: u16,
    dark: bool,

    fn ink(self: Mask, px: u8) bool {
        return (px <= self.mid) == self.dark;
    }

    // A clipped rule can span the strip even though the letters occupy
    // only its middle. Require a long run of paper after the edge ink.
    fn ruleDepth(self: Mask, bottom: bool) u32 {
        const limit = @max(2, self.image.width / 8);
        var end: u32 = 0;
        for (0..limit + self.image.width / 2) |i| {
            const depth: u32 = @intCast(i);
            const row = self.image.row(if (bottom) self.image.height - 1 - depth else depth);
            for (row) |px| {
                if (!self.ink(px)) continue;
                if (depth >= limit) return 0;
                end = depth + 1;
                break;
            }
            if (end == 0) return 0;
        }
        return end;
    }

    fn spans(self: Mask, start: u32, end: u32, left: u32, right: u32) bool {
        var before = false;
        var after = false;
        for (start..end) |y| {
            const row = self.image.row(@intCast(y));
            for (row[0..left]) |px| before = before or self.ink(px);
            for (row[right..]) |px| after = after or self.ink(px);
        }
        return before and after;
    }
};

/// A wide scanner margin dilutes the crossing count in isSideways.
/// Return a smaller candidate only when the ink occupies at most half
/// the width. The caller must still verify the direction on that grid.
pub fn inset(src: GrayImage) ?BBox {
    if (src.width < 8 or src.height < 2 * src.width) return null;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    if (hi - lo < 32) return null;
    const mid = (@as(u16, lo) + hi) / 2;
    var dark: usize = 0;
    for (src.pixels) |px| dark += @intFromBool(px <= mid);
    const mask = Mask{ .image = src, .mid = mid, .dark = dark * 2 <= src.pixels.len };
    const start = mask.ruleDepth(false);
    const stop = src.height - mask.ruleDepth(true);
    var left = src.width;
    var right: u32 = 0;
    var top = stop;
    var end: u32 = 0;
    for (start..stop) |y| {
        for (src.row(@intCast(y)), 0..) |px, x| {
            if (!mask.ink(px)) continue;
            left = @min(left, @as(u32, @intCast(x)));
            right = @max(right, @as(u32, @intCast(x + 1)));
            top = @min(top, @as(u32, @intCast(y)));
            end = @intCast(y + 1);
        }
    }
    const width = right -| left;
    if (width < 4 or 2 * width > src.width or end -| top < 3 * width) return null;
    // Do not drop punctuation or a detached letter. A transverse rule
    // must extend beyond BOTH sides of the measured text.
    if (start != 0 and !mask.spans(0, start, left, right)) return null;
    if (stop != src.height and !mask.spans(stop, src.height, left, right)) return null;
    const margin = (width + 3) / 6;
    const x = left -| margin;
    const y = @max(start, top -| margin);
    return .{ .x = x, .y = y, .w = @min(src.width, right + margin) - x, .h = @min(stop, end + margin) - y };
}

pub fn sourceBox(src: GrayImage, crop: BBox, box: BBox) BBox {
    const x0 = @as(u64, crop.x) * box.w / src.width;
    const y0 = @as(u64, crop.y) * box.h / src.height;
    const x1 = (@as(u64, crop.x + crop.w) * box.w + src.width - 1) / src.width;
    const y1 = (@as(u64, crop.y + crop.h) * box.h + src.height - 1) / src.height;
    return .{ .x = box.x +| @as(u32, @intCast(x0)), .y = box.y +| @as(u32, @intCast(y0)), .w = @intCast(x1 - x0), .h = @intCast(y1 - y0) };
}

test "wide scanner margins and a crossing rule do not obscure sideways type" {
    const a = std.testing.allocator;
    var src = try GrayImage.init(a, 40, 120);
    defer src.deinit(a);
    for ([_]u8{ 0, 255 }) |ink| {
        @memset(src.pixels, 255 - ink);
        @memset(src.rowMut(0)[4..36], ink);
        for (0..6) |i| {
            const y = 30 + 10 * i;
            for (y..y + 5) |row| @memset(src.rowMut(@intCast(row))[16..24], ink);
        }
        try std.testing.expect(!isSideways(src));
        const b = inset(src).?;
        try std.testing.expectEqual(BBox{ .x = 15, .y = 29, .w = 10, .h = 57 }, b);
        const crop = try src.crop(a, b.x, b.y, b.w, b.h);
        defer crop.deinit(a);
        try std.testing.expect(isSideways(crop));
        const page = sourceBox(src, b, .{ .x = 7, .y = 19, .w = 81, .h = 241 });
        try std.testing.expectEqual(BBox{ .x = 37, .y = 77, .w = 21, .h = 115 }, page);
        // A detached dot above the line must never be discarded as a rule.
        @memset(src.rowMut(0), 255 - ink);
        src.rowMut(0)[18] = ink;
        try std.testing.expect(inset(src) == null);
    }
}

test "a narrow upright stroke still needs directional evidence after trimming" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 24, 64, 255);
    defer src.deinit(a);
    for (10..50) |row| @memset(src.rowMut(@intCast(row))[10..14], 0);
    const b = inset(src).?;
    const crop = try src.crop(a, b.x, b.y, b.w, b.h);
    defer crop.deinit(a);
    try std.testing.expect(!isSideways(crop));
}

/// A stack of upright glyphs uses the same reading order as a horizontal
/// line, but the axes of the individual glyphs must not be exchanged.
pub const Stack = struct {
    image: GrayImage,
    cells: []BBox,
    pitch: u32,

    pub fn deinit(self: Stack, a: std.mem.Allocator) void {
        self.image.deinit(a);
        a.free(self.cells);
    }

    pub fn sourceWord(self: Stack, src: GrayImage, word: BBox, box: BBox) BBox {
        const first = @min(word.x / self.pitch, self.cells.len - 1);
        const last = @min((word.x +| (word.w -| 1)) / self.pitch, self.cells.len - 1);
        var bounds = self.cells[first];
        var right = bounds.x + bounds.w;
        for (self.cells[first .. last + 1]) |cell| {
            bounds.x = @min(bounds.x, cell.x);
            right = @max(right, cell.x + cell.w);
            bounds.h = cell.y + cell.h - bounds.y;
        }
        bounds.w = right - bounds.x;
        return sourceBox(src, bounds, box);
    }
};

pub fn uprightStack(a: std.mem.Allocator, src: GrayImage) !?Stack {
    if (src.width < 4 or src.height < 3 * src.width) return null;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    if (hi - lo < 32) return null;
    const mid = (@as(u16, lo) + hi) / 2;
    var dark: usize = 0;
    for (src.pixels) |px| dark += @intFromBool(px <= mid);
    const mask = Mask{ .image = src, .mid = mid, .dark = dark * 2 <= src.pixels.len };
    var cells: std.ArrayList(BBox) = .empty;
    defer cells.deinit(a);
    var left = src.width;
    var right: u32 = 0;
    var height: u32 = 0;
    var shortest = src.height;
    var tallest: u32 = 0;
    var narrow: usize = 0;
    var longest_gap: u32 = 0;
    for (0..src.height + 1) |i| {
        const y: u32 = @intCast(i);
        var occupied = false;
        if (y < src.height) {
            for (src.row(y), 0..) |px, x| {
                if (!mask.ink(px)) continue;
                left = @min(left, @as(u32, @intCast(x)));
                right = @max(right, @as(u32, @intCast(x + 1)));
                occupied = true;
            }
        }
        if (occupied) {
            height += 1;
            continue;
        }
        if (height == 0) continue;
        const top = y - height;
        const width = right - left;
        // A thin rule crossing the entire edge is not a glyph cell.
        if (!((top == 0 or y == src.height) and width == src.width and 4 * height <= src.width)) {
            if (height < 3 or 3 * height < src.width or height > src.width) return null;
            if (cells.getLastOrNull()) |prev| {
                const gap = top - (prev.y + prev.h);
                if (gap < 2 or left >= prev.x + prev.w or prev.x >= right) return null;
                longest_gap = @max(longest_gap, gap);
            }
            try cells.append(a, .{ .x = left, .y = top, .w = width, .h = height });
            shortest = @min(shortest, height);
            tallest = @max(tallest, height);
            narrow += @intFromBool(width <= height);
        }
        height = 0;
        left = src.width;
        right = 0;
    }
    if (cells.items.len < 4 or 4 * narrow < 3 * cells.items.len or
        2 * tallest > 3 * shortest or longest_gap > tallest) return null;

    // Use a square em plus one sample of tracking. Copy directly from
    // the scan to avoid resampling strokes that are only one pixel wide.
    const pitch = tallest + 1;
    for (cells.items) |cell| if (cell.w > pitch) return null;
    const w = pitch * @as(u32, @intCast(cells.items.len));
    _ = @import("../image/Image.zig").validateDimensions(w, tallest) catch return null;
    var result = try GrayImage.initFill(a, w, tallest, if (mask.dark) hi else lo);
    errdefer result.deinit(a);
    for (cells.items, 0..) |cell, i| {
        const x0 = @as(i32, @intCast(cell.x)) - @as(i32, @intCast((pitch - cell.w + 1) / 2));
        const x: u32 = @intCast(@max(0, x0));
        const pad: u32 = @intCast(@max(0, -x0));
        const n = @min(pitch - pad, src.width - x);
        const y0 = cell.y -| ((tallest - cell.h) / 2);
        for (0..@min(tallest, src.height - y0)) |j| {
            const row = src.row(y0 + @as(u32, @intCast(j)));
            @memcpy(result.rowMut(@intCast(j))[i * pitch + pad ..][0..n], row[x..][0..n]);
        }
    }
    return .{ .image = result, .cells = try cells.toOwnedSlice(a), .pitch = pitch };
}

test "stacked upright cells stay upright and project words to the scanned column" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 10, 42, 255);
    defer src.deinit(a);
    @memset(src.rowMut(0), 0);
    for (0..5) |i| {
        const y: u32 = @intCast(3 + 8 * i);
        @memset(src.rowMut(y)[3..7], 0);
        for (1..5) |j| src.rowMut(y + @as(u32, @intCast(j)))[3] = 0;
    }
    const box = BBox{ .x = 10, .y = 20, .w = 20, .h = 84 };
    for (0..2) |_| {
        const stack = (try uprightStack(a, src)).?;
        defer stack.deinit(a);
        try std.testing.expectEqual(30, stack.image.width);
        try std.testing.expectEqualSlices(u8, src.row(3)[2..8], stack.image.row(0)[6..12]);
        try std.testing.expectEqualSlices(u8, src.row(7)[2..8], stack.image.row(4)[24..30]);
        const word = BBox{ .x = 6, .y = 0, .w = 12, .h = 5 };
        try std.testing.expectEqual(BBox{ .x = 16, .y = 42, .w = 8, .h = 26 }, stack.sourceWord(src, word, box));
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    for (0..5) |i| @memset(src.rowMut(@intCast(3 + 8 * i))[1..9], 0);
    try std.testing.expect(try uprightStack(a, src) == null);
}
