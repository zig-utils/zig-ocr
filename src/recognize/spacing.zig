//! Identify isolated midline symbols flanked by two word-sized gaps.
//! A short mark contributes very little ink to the vertical LSTM. At
//! tight pitch the two spaces can collapse into its recurrent steps.
const std = @import("std");
const Image = @import("../image/Image.zig");
const GrayImage = Image.GrayImage;
const types = @import("../segment/types.zig");

pub const Map = struct {
    // The boundary after each inserted paper column maps to the same
    // source boundary. The final entry maps the exclusive right edge.
    boundaries: []const u32,
    box: types.BBox,

    fn pageX(self: Map, x: u32) u32 {
        const width = self.boundaries[self.boundaries.len - 1];
        return self.box.x + @as(u32, @intCast((@as(u64, self.boundaries[x]) * self.box.w + width / 2) / width));
    }

    pub fn restore(self: Map, words: []types.WordBox) void {
        for (words) |*word| {
            const b = &word.bbox;
            const end = self.pageX(b.x + b.w);
            b.x = @min(self.pageX(b.x), self.box.x + self.box.w - 1);
            b.w = @max(1, end -| b.x);
        }
    }
};

const View = struct { image: GrayImage, map: Map };
const Gap = struct {
    start: u32,
    width: u32,

    fn middle(self: Gap) u32 {
        return self.start + self.width / 2;
    }
};

const Band = struct {
    top: u32,
    end: u32,
    mid: u16,
    dark: bool,

    fn ink(self: Band, v: u8) bool {
        return (2 * @as(u16, v) <= self.mid) == self.dark;
    }

    fn column(self: Band, src: GrayImage, x: u32) bool {
        for (0..src.height) |y| {
            if (self.ink(src.row(@intCast(y))[x])) return true;
        }
        return false;
    }

    fn symbol(self: Band, src: GrayImage, left: Gap, right: Gap, normal: u32) bool {
        const h = self.end - self.top;
        const small = @min(left.width, right.width);
        const large = @max(left.width, right.width);
        // Both flanks must stand out from the interletter gaps and be
        // similar in width. Wide spaces already have room on the grid.
        if (small * 4 < h or large * 2 >= h or 4 * small < 3 * large or 2 * small < 3 * normal) return false;
        const x = left.start + left.width;
        if (4 * (right.start - x) < h) return false;
        var top = src.height;
        var end: u32 = 0;
        for (0..src.height) |y| {
            for (src.row(@intCast(y))[x..right.start]) |v| {
                if (!self.ink(v)) continue;
                top = @min(top, @as(u32, @intCast(y)));
                end = @intCast(y + 1);
                break;
            }
        }
        // Exclude thin joining strokes, baseline dots and full letters.
        const height = end -| top;
        return height * 4 >= h and height * 2 < h and
            6 * top >= 6 * self.top + h and 6 * end + h <= 6 * self.end;
    }
};

/// Both allocators are arenas. Keep only the inverse map with the
/// line, so the enlarged image can be released after this model pass.
pub fn expand(tmp: std.mem.Allocator, line: std.mem.Allocator, src: GrayImage, box: types.BBox) !?View {
    if (src.height < 12 or src.width < 2 * src.height or box.w == 0) return null;
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    if (hi - lo < 64) return null;
    var total: u64 = 0;
    for (src.pixels) |px| total += px;
    const mid = @as(u16, lo) + hi;
    var band = Band{ .top = src.height, .end = 0, .mid = mid, .dark = 2 * total > @as(u64, mid) * src.pixels.len };
    for (0..src.height) |y| {
        var count: u32 = 0;
        for (src.row(@intCast(y))) |px| count += @intFromBool(band.ink(px));
        if (count <= @max(1, src.width / 32)) continue;
        band.top = @min(band.top, @as(u32, @intCast(y)));
        band.end = @intCast(y + 1);
    }
    const h = band.end -| band.top;
    if (h < 12) return null;
    var gaps: std.ArrayList(Gap) = .empty;
    var normal: u32 = 0;
    var samples: u32 = 0;
    var end: u32 = 0;
    for (0..src.width) |col| {
        const x: u32 = @intCast(col);
        if (!band.column(src, x)) continue;
        if (end > 0 and end < x) {
            const width = x - end;
            if (4 * width < h) {
                normal = @max(normal, width);
                samples += 1;
            }
            try gaps.append(tmp, .{ .start = end, .width = width });
        }
        end = x + 1;
    }
    if (samples < 2 or gaps.items.len < 4) return null;
    var cuts: std.ArrayList(u32) = .empty;
    for (gaps.items[0 .. gaps.items.len - 1], gaps.items[1..]) |left, right| {
        if (!band.symbol(src, left, right, normal)) continue;
        if (cuts.getLastOrNull() != left.middle()) try cuts.append(tmp, left.middle());
        try cuts.append(tmp, right.middle());
    }
    if (cuts.items.len == 0) return null;
    const extra = (h + 2) / 4;
    const width = src.width + extra * @as(u32, @intCast(cuts.items.len));
    _ = Image.validateDimensions(width, src.height) catch return null;
    const boundaries = try line.alloc(u32, width + 1);
    var i: usize = 0;
    var k: usize = 0;
    for (0..src.width) |x| {
        if (k < cuts.items.len and cuts.items[k] == x) {
            @memset(boundaries[i..][0..extra], @intCast(x));
            i += extra;
            k += 1;
        }
        boundaries[i] = @intCast(x);
        i += 1;
    }
    boundaries[width] = src.width;
    var out = try GrayImage.init(tmp, width, src.height);
    for (0..src.height) |y| {
        const row = src.row(@intCast(y));
        for (out.rowMut(@intCast(y)), boundaries[0..width]) |*dest, x| dest.* = row[x];
    }
    return .{ .image = out, .map = .{ .boundaries = boundaries, .box = box } };
}

/// A spacing measurement can support missing internal word boundaries.
/// It cannot justify replacing a glyph or moving an existing boundary.
pub fn confirms(original: []const u8, candidate: []const u8) bool {
    if (candidate.len <= original.len or original.len == 0) return false;
    var i: usize = 0;
    for (candidate, 0..) |ch, j| {
        if (i == original.len) return false;
        if (ch == original[i]) {
            i += 1;
        } else if (ch != ' ' or j == 0 or candidate[j - 1] == ' ') return false;
    }
    return i == original.len;
}

test "symmetric gaps around a midline symbol preserve ink and map back to a scaled page" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var src = try GrayImage.initFill(a, 60, 24, 255);
    const box: types.BBox = .{ .x = 7, .y = 4, .w = 120, .h = 48 };
    for (2..22) |y| {
        for ([_]usize{ 1, 11, 40, 50 }) |start| @memset(src.rowMut(@intCast(y))[start..][0..8], 0);
    }
    for (9..15) |y| @memset(src.rowMut(@intCast(y))[26..33], 0);
    for (0..2) |_| {
        const alt = (try expand(a, a, src, box)).?;
        try std.testing.expectEqual(70, alt.image.width);
        try std.testing.expectEqualSlices(u8, src.row(10)[26..33], alt.image.row(10)[31..38]);
        try std.testing.expectEqual(22, alt.map.boundaries[22]);
        try std.testing.expectEqual(22, alt.map.boundaries[27]);
        try std.testing.expectEqual(60, alt.map.boundaries[70]);
        var words = [_]types.WordBox{
            .{ .text = &.{}, .conf = 90, .bbox = .{ .x = 31, .w = 7, .y = 4, .h = 48 } },
            .{ .text = &.{}, .conf = 90, .bbox = .{ .x = 50, .w = 20, .y = 4, .h = 48 } },
        };
        alt.map.restore(&words);
        try std.testing.expectEqual(59, words[0].bbox.x);
        try std.testing.expectEqual(14, words[0].bbox.w);
        try std.testing.expectEqual(87, words[1].bbox.x);
        try std.testing.expectEqual(40, words[1].bbox.w);
        for (src.pixels) |*px| px.* = 255 - px.*;
    }
    for (10..15) |y| @memset(src.rowMut(@intCast(y))[26..33], 255);
    try std.testing.expect(try expand(a, a, src, box) == null);
    for (16..22) |y| @memset(src.rowMut(@intCast(y))[26..33], 0);
    try std.testing.expect(try expand(a, a, src, box) == null);
}

test "spacing evidence supports only new internal breaks between unchanged labels" {
    try std.testing.expect(confirms("a+b c", "a + b c"));
    try std.testing.expect(!confirms("a+b c", "a + bc"));
    try std.testing.expect(!confirms("a+b c", "a + B c"));
    try std.testing.expect(!confirms("a+b", " a+b"));
    try std.testing.expect(!confirms("a+b", "a+b "));
    try std.testing.expect(!confirms("a+b", "a  +b"));
}
