//! A row of figures and a low, detached mark provide two measurements
//! independent of CTC confidence: the figure pitch and the baseline.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const ctc = @import("ctc.zig");
const Codec = @import("../model/codec.zig").Codec;

const projection = @import("projection.zig");
const Bounds = projection.Bounds;
const WeakPoint = @import("WeakPoint.zig");

// A decimal stop occupies very little of its advance. At small sizes
// the paper beside it can look like a word break. Contract the middle
// of each blank interval, retaining at least one separating column.
const Cut = struct {
    start: u32,
    count: u32,

    fn middle(left: u32, right: u32, limit: u32) Cut {
        const count = @min(right - left - 1, limit);
        return .{ .start = left + (right - left - count) / 2, .count = count };
    }
};

pub const Compact = struct {
    space: usize,
    left: u32,
    point: Bounds,
    right: u32,
    height: u32,
    tight: bool = false,

    fn cuts(self: Compact, more: bool) [2]Cut {
        const scale: u32 = if (self.tight) 5 else 2;
        const limit = ((scale + @as(u32, @intFromBool(more))) * self.height + 10) / 20;
        return .{ Cut.middle(self.left, self.point.start, limit), Cut.middle(self.point.end, self.right, limit) };
    }

    // Wide bearings can leave a word-sized gap after the first pair
    // of cuts. Only resample if both new grids are distinct and the
    // blank columns alone can absorb the larger contraction.
    pub fn tighter(self: Compact) ?Compact {
        if (self.tight) return null;
        var result = self;
        result.tight = true;
        if (std.meta.eql(self.cuts(true), result.cuts(false)) or
            std.meta.eql(result.cuts(false), result.cuts(true))) return null;
        return result;
    }

    pub fn sample(self: Compact, a: std.mem.Allocator, src: GrayImage, more: bool) !GrayImage {
        const left, const right = self.cuts(more);
        const mid = right.start - left.count;
        var dst = try GrayImage.init(a, src.width - left.count - right.count, src.height);
        for (0..src.height) |y| {
            const row = src.row(@intCast(y));
            const out = dst.rowMut(@intCast(y));
            @memcpy(out[0..left.start], row[0..left.start]);
            @memcpy(out[left.start..mid], row[left.start + left.count .. right.start]);
            @memcpy(out[mid..], row[right.start + right.count ..]);
        }
        return dst;
    }

    // Restore both cuts on the accepted (more compact) grid.
    pub fn boundaries(self: Compact, a: std.mem.Allocator, size: u32) ![]const u32 {
        const left, const right = self.cuts(true);
        const map = try a.alloc(u32, size + 1);
        for (map, 0..) |*x, i| {
            x.* = @intCast(i);
            if (x.* >= left.start) x.* += left.count;
            if (x.* >= right.start) x.* += right.count;
        }
        return map;
    }
};

const PointCell = struct {
    dot: Bounds,
    extra: u32,
    short: bool,

    // A lone speck can be dust. Require partial coverage beside a
    // single dark pixel before treating it as an undersampled mark.
    fn supported(runs: projection.Runs, dot: Bounds) bool {
        if (dot.height() > 1 or dot.end - dot.start > 1) return true;
        const bottom = @min(dot.bottom + 1, runs.src.height);
        for (dot.top - 1..bottom) |y| {
            for (dot.start - 1..dot.end + 1) |x| {
                if (y == dot.top and x == dot.start) continue;
                const v = runs.src.at(@intCast(x), @intCast(y));
                if (3 * @abs(@as(i16, runs.paper) - v) >= runs.contrast()) return true;
            }
        }
        return false;
    }

    fn sample(self: PointCell, a: std.mem.Allocator, src: GrayImage, full: bool) !GrayImage {
        const b = self.dot;
        const extra = if (full) self.extra else self.extra - 1;
        // A dot shorter than the surrounding strokes loses coverage
        // vertically too. Keep the lower edge fixed at its measured row.
        const top = if (self.short) b.top - extra else b.top;
        const patch = try src.crop(a, b.start, b.top, b.end - b.start, b.height());
        defer patch.deinit(a);
        const wide = try patch.resizeLanczos3(a, patch.width + 2 * extra, b.bottom - top);
        defer wide.deinit(a);
        var result = try src.clone(a);
        for (0..wide.height) |i| {
            const y: u32 = @intCast(i);
            @memcpy(result.rowMut(top + y)[b.start - extra .. b.end + extra], wide.row(y));
        }
        return result;
    }
};

pub const Mark = struct {
    compact: ?Compact = null,
    index: usize,
    faint: ?Bounds = null,
    weak: ?WeakPoint = null,
    cell: ?PointCell = null,
    strip: ?@import("GlyphStrip.zig") = null,
    widen: bool = false,
    dark: bool = true,

    // A one- or two-sample point can disappear at a pooling boundary.
    // Compare half and full edge coverage, extending only into the
    // measured blank columns and never below the original baseline.
    pub fn spread(self: Mark, a: std.mem.Allocator, src: GrayImage, full: bool) !GrayImage {
        if (self.weak) |point| return point.enhance(a, src, full);
        if (self.widen) return self.cell.?.sample(a, src, full);
        const dot = self.faint.?;
        var dst = try src.clone(a);
        for (dot.top..dot.bottom) |y| {
            for (dot.start..dot.end) |x| {
                const ink = src.row(@intCast(y))[x];
                for (y - 1..y + 1) |row| {
                    for (x - 1..x + 2) |col| {
                        const old = src.row(@intCast(row))[col];
                        const v: u8 = if (full) ink else @intCast((@as(u16, ink) + old + 1) / 2);
                        const pixel = &dst.rowMut(@intCast(row))[col];
                        pixel.* = if (self.dark) @min(pixel.*, v) else @max(pixel.*, v);
                    }
                }
            }
        }
        return dst;
    }
};

// Require one detached dot between two similarly tall groups. The
// groups can have touching digits, so measure their collective extents
// rather than assuming a blank column between each pair of digits.
fn aligned(grid: projection.Runs, digits: u32, mark: ?usize, faint: bool, space: ?usize) ?Mark {
    const src = grid.src;
    var runs = grid;
    var left: Bounds = .{};
    var dot: Bounds = .{};
    var right: Bounds = .{};
    while (runs.next()) |run| {
        if (left.end != 0 and 2 * run.height() <= left.height() and
            2 * run.top >= left.top + left.bottom)
        {
            if (dot.end != 0) return null;
            dot = run;
        } else if (dot.end == 0) {
            left.add(run);
        } else {
            right.add(run);
        }
    }
    if (dot.end == 0 or right.end == 0) return null;
    const h = @max(left.height(), right.height());
    if (h < 6 or 2 * (dot.end - dot.start) > h) return null;
    if (4 * @abs(@as(i64, left.top) - right.top) > h or
        4 * @abs(@as(i64, left.bottom) - right.bottom) > h) return null;
    // Allow for rounding of the two neighboring baselines. A comma
    // whose tail drops below the baseline is evidence against a dot.
    const baseline = (left.bottom + right.bottom + 1) / 2;
    // When a descending mark runs into the crop edge we cannot see
    // where the tail ends, even if the visible overhang is one pixel.
    if (space != null) {
        // The point is already visible in the decode. Check its
        // baseline and rule out a word-sized gap on either side.
        if (4 * @abs(@as(i64, dot.bottom) - baseline) > h or
            4 * @max(dot.start - left.end, right.start - dot.end) > 3 * h) return null;
    } else {
        if (dot.bottom == src.height and dot.bottom > baseline) return null;
        if (dot.bottom > baseline + h / 16 or dot.bottom + h / 4 < baseline) return null;
    }
    const l = dot.start - left.start;
    const r = right.end - dot.end;
    // For a missing peak, predict the division using the measured
    // advance on the two sides. The decoder still has to put a point
    // there, with all surrounding digit mappings intact.
    const w = dot.end - dot.start;
    // At high resolution a small point may span more than two pixels
    // on both axes. Measure it relative to the neighboring figures.
    // A descending tail or a digit fragment must not grow into a stop.
    const compact_point = 4 * w <= h and 3 * dot.height() <= h and dot.bottom <= baseline and
        2 * @min(dot.start - left.end, right.start - dot.end) >= w;
    if (faint and @min(w, dot.height()) > 2 and !compact_point) return null;
    const estimate = (digits * l + (l + r) / 2) / (l + r);
    const nleft: u32 = if (mark) |i| @intCast(i) else estimate;
    if (nleft == 0 or nleft >= digits or (faint and nleft != estimate)) return null;
    const nright = digits - nleft;
    if (3 * l < h * nleft or 3 * r < h * nright or 2 * l > 3 * h * nleft or 2 * r > 3 * h * nright) return null;
    const wide = @max(l * nright, r * nleft);
    const narrow_pitch = @min(l * nright, r * nleft);
    if (wide > 2 * narrow_pitch) return null;
    // A well-resolved component between digits could also be stray
    // ink. Before inserting a missing stop, require comparable average
    // advances on both sides, allowing for a narrow outer digit.
    if (faint and mark == null and @min(w, dot.height()) > 2 and
        2 * @as(u64, wide) > 3 * @as(u64, narrow_pitch)) return null;
    if (space) |i| {
        const compact = Compact{ .space = i, .left = left.end, .point = dot, .right = right.start, .height = h };
        if (std.meta.eql(compact.cuts(false), compact.cuts(true))) return null;
        return .{ .index = nleft, .compact = compact };
    }
    // Leave one clear column on each side. A mark that is small
    // along both axes needs coverage proportional to the digit height.
    const gap = @min(dot.start - left.end, right.start - dot.end);
    const short = faint and 6 * @max(w, dot.height()) <= h;
    const narrow = compact_point and gap >= 3 and (short or w <= dot.height()) and
        PointCell.supported(runs, dot);
    // A detached point can sit too close to a digit to spread into
    // neighboring columns. Give just its ink a separate sampling grid,
    // preserving the measured gap and the baseline on both sides.
    const width = (h + 2) / 5;
    const wider = (h + 2) / 4;
    const isolated = faint and dot.bottom <= baseline and 3 * dot.height() <= h and
        w < width and width < wider and PointCell.supported(runs, dot);
    const extra = if (short) @min(gap - 1, @max(2, (h + 5) / 10)) else 2;
    return .{
        .index = nleft,
        .faint = if (faint) dot else null,
        .strip = if (isolated) .{ .glyph = dot, .widths = .{ width, wider } } else null,
        .cell = if (narrow) .{ .dot = dot, .extra = extra, .short = short } else null,
        .dark = runs.dark,
    };
}

pub fn measure(src: GrayImage, text: []const u8) ?Mark {
    if (text.len < 2 or text.len > src.width or src.height < 6) return null;
    if (std.ascii.isUpper(text[0]) and std.mem.indexOfScalar(u8, text, ' ') != null) {
        if (prefixedDecimal(src, text)) |field| return field;
    }
    if (text[0] != '-') return measureDigits(src, text, 0);
    // The sign has its own advance. Exclude it from both digit pitch
    // and gap estimates but retain it in the original inference grid.
    if (text.len < 3 or !std.ascii.isDigit(text[1])) return null;
    const sign = signBounds(src) orelse return null;
    var result = measureDigits(src, text[1..], sign.rest.start) orelse return null;
    result.index += 1;
    if (result.compact) |*compact| compact.space += 1;
    return result;
}

// A label before the amount can be separated by a real word space.
// Keep that space and the label in both readings, but start the pitch
// measurement at the first digit. Only a break next to an existing
// decimal point can be reconsidered here.
fn prefixedDecimal(src: GrayImage, text: []const u8) ?Mark {
    var letters: usize = 0;
    while (letters < text.len and std.ascii.isUpper(text[letters])) letters += 1;
    if (letters == text.len) return null;
    const offset = letters + @as(usize, @intFromBool(text[letters] == ' '));
    const number = text[offset..];
    if (number.len < 4 or !std.ascii.isDigit(number[0])) return null;
    const point = std.mem.indexOfScalar(u8, number, '.') orelse return null;
    if (point + 1 == number.len or (number[point - 1] != ' ' and number[point + 1] != ' ')) return null;

    var runs = projection.Runs.init(src) orelse return null;
    for (0..letters) |_| _ = runs.next() orelse return null;
    const first = runs.next() orelse return null;
    var field = measureDigits(src, number, first.start) orelse return null;
    if (field.compact == null) return null;
    field.compact.?.space += offset;
    field.index += offset;
    return field;
}

fn measureDigits(src: GrayImage, text: []const u8, start: u32) ?Mark {
    var mark: ?usize = null;
    var letters = false;
    var space: ?usize = null;
    for (text, 0..) |c, i| {
        if (c == ' ' and i > 0 and i + 1 < text.len and (text[i - 1] == '.' or text[i + 1] == '.')) {
            if (space != null) return null;
            space = i;
        } else if (c == '.' or c == ',' or c == ' ') {
            if (mark != null or i == 0 or i + 1 == text.len) return null;
            mark = i;
        } else if (std.ascii.isAlphabetic(c)) {
            letters = true;
        } else if (!std.ascii.isDigit(c)) return null;
    }
    const faint = if (mark) |i| text[i] == ' ' else true;
    if (letters and (start != 0 or space != null or faint)) return null;
    if (!faint and !letters and space == null and text[mark.?] == '.') return null;
    var grid = projection.Runs.init(src) orelse return null;
    grid.x = start;
    if (space) |i| {
        if (mark == null) return null;
        const index = @min(mark.?, i);
        if (index == 0 or index + 2 >= text.len) return null;
        return aligned(grid, @intCast(text.len - 2), index, false, i);
    }
    if (aligned(grid, @intCast(text.len - @as(usize, @intFromBool(mark != null))), mark, faint, null)) |field| {
        var result = field;
        if (letters) result.cell = null;
        return result;
    }
    if (!faint) return null;
    const weak = WeakPoint.findIn(grid, mark, text.len) orelse return null;
    return .{ .index = weak.index, .weak = weak };
}

// Only accept a complete, independently decoded field. Preserve every
// existing digit and its full codec entry, including multi-ID tokens.
pub fn supports(codec: Codec, original: ctc.DecodedSequence, candidate: ctc.DecodedSequence, mark: Mark) bool {
    if (mark.compact) |field| {
        if (candidate.confidence < 85 or original.spans.len != original.text.len or
            candidate.spans.len + 1 != original.spans.len or candidate.spans.len != candidate.text.len or
            !std.mem.eql(u8, original.spans[field.space].text(codec), " ")) return false;
        for (candidate.spans, 0..) |after, i| {
            const j = i + @as(usize, @intFromBool(i >= field.space));
            const before = original.spans[j];
            if (before.label != after.label or before.mapping != after.mapping or
                original.text[j] != candidate.text[i] or !std.mem.eql(u8, after.text(codec), candidate.text[i..][0..1])) return false;
        }
        return true;
    }
    const inserted = (mark.faint != null or mark.weak != null) and
        std.mem.indexOfScalar(u8, original.text, ' ') == null;
    if (candidate.confidence < 85 or original.spans.len != original.text.len or
        candidate.spans.len != candidate.text.len or candidate.text.len != original.text.len + @as(usize, @intFromBool(inserted))) return false;
    for (candidate.spans, 0..) |after, i| {
        const b = after.text(codec);
        if (b.len != 1 or b[0] != candidate.text[i]) return false;
        if (i == 0 and original.text[0] == '-') {
            const sign = original.spans[0];
            if (b[0] != '-' or sign.label != after.label or sign.mapping != after.mapping) return false;
            continue;
        }
        if (if (i == mark.index) b[0] != '.' else !std.ascii.isDigit(b[0])) return false;
        if (inserted and i == mark.index) continue;
        const j = i - @as(usize, @intFromBool(inserted and i > mark.index));
        const before = original.spans[j];
        const a = before.text(codec);
        if (a.len != 1 or a[0] != original.text[j]) return false;
        if ((std.ascii.isDigit(a[0]) or a[0] == '.') and
            (before.label != after.label or before.mapping != after.mapping)) return false;
    }
    return true;
}

test "figure pitch uses both sides of a low mark and rejects a descending comma" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 27, 16, 240);
    defer img.deinit(a);
    for (2..12) |y| {
        for ([_]usize{ 1, 12, 20 }) |x| @memset(img.rowMut(@intCast(y))[x..][0..5], 12);
    }
    for (10..12) |y| @memset(img.rowMut(@intCast(y))[8..10], 12);
    for (0..2) |_| {
        try std.testing.expectEqual(@as(usize, 1), measure(img, "O.OO").?.index);
        try std.testing.expectEqual(@as(usize, 1), measure(img, "0,00").?.index);
        for ([_][]const u8{ "0.00", "0.0.", "0.0", "0,000000", "0. 0", ".000", "000." }) |s|
            try std.testing.expect(measure(img, s) == null);
        const paper = img.pixels[0];
        img.rowMut(12)[8] = img.row(11)[8];
        try std.testing.expect(measure(img, "0,00") == null);
        img.rowMut(12)[8] = paper;
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
}

test "a clipped descender cannot establish a decimal point" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 38, 22, 255);
    defer img.deinit(a);
    for (1..21) |y| {
        @memset(img.rowMut(@intCast(y))[2..9], 0);
        @memset(img.rowMut(@intCast(y))[29..36], 0);
    }
    for (17..21) |y| @memset(img.rowMut(@intCast(y))[18..20], 0);
    try std.testing.expectEqual(@as(usize, 1), measure(img, "1,2").?.index);
    img.rowMut(21)[18] = 0;
    try std.testing.expect(measure(img, "1,2") == null);
}

test "pitch evidence cannot replace a recognized digit with a different multi-ID entry" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "0", .ids = &.{ 1, 2 } },
        .{ .text = "6", .ids = &.{ 1, 3 } },
        .{ .text = "O", .ids = &.{ 1, 4 } },
        .{ .text = ".", .ids = &.{5} },
    }, 6, .nfc, .kraken);
    defer codec.deinit(a);
    const zero = ctc.CharSpan{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 1, .prob = 1 };
    var dot = zero;
    dot.label = 5;
    dot.mapping = 3;
    var before = [_]ctc.CharSpan{ zero, dot, zero };
    before[0].mapping = 2;
    var after = [_]ctc.CharSpan{ zero, dot, zero };
    var text = "O.0".*;
    var other = "0.0".*;
    const initial = ctc.DecodedSequence{ .text = &text, .spans = &before, .confidence = 93, .entropy = 0.02 };
    const trial = ctc.DecodedSequence{ .text = &other, .spans = &after, .confidence = 99, .entropy = 0.01 };
    try std.testing.expect(supports(codec, initial, trial, .{ .index = 1 }));
    after[2].mapping = 1;
    other[2] = '6';
    try std.testing.expect(!supports(codec, initial, trial, .{ .index = 1 }));
}

test "a missed point needs ink near the baseline at a plausible digit boundary" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 28, 16, 230);
    defer src.deinit(a);
    for (2..12) |y| {
        for ([_]usize{ 1, 12, 20 }) |x| @memset(src.rowMut(@intCast(y))[x..][0..4], 30);
    }
    try std.testing.expect(measure(src, "123") == null);
    src.rowMut(11)[8] = 30;
    for (0..2) |_| {
        const mark = measure(src, "123").?;
        try std.testing.expectEqual(@as(usize, 1), mark.index);
        try std.testing.expectEqual(@as(usize, 1), measure(src, "1 23").?.index);
        try std.testing.expect(measure(src, "12 3") == null);
        try std.testing.expect(measure(src, "I23") == null);
        const spread = try mark.spread(a, src, false);
        defer spread.deinit(a);
        for (0..src.height) |y| {
            for (0..src.width) |x| {
                const expected = if (x >= 7 and x <= 9 and y >= 10 and y <= 11 and !(x == 8 and y == 11))
                    @as(u8, if (src.pixels[0] == 230) 130 else 125)
                else
                    src.row(@intCast(y))[x];
                try std.testing.expectEqual(expected, spread.row(@intCast(y))[x]);
            }
        }
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    for (9..12) |y| @memset(src.rowMut(@intCast(y))[7..10], 30);
    try std.testing.expect(measure(src, "123") == null);
}

test "recovering an omitted separator preserves multi-ID digits on both sides" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "3", .ids = &.{ 1, 2 } },
        .{ .text = "8", .ids = &.{ 1, 3 } },
        .{ .text = ".", .ids = &.{4} },
    }, 5, .nfc, .kraken);
    defer codec.deinit(a);
    const three = ctc.CharSpan{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 1, .prob = 1 };
    var eight = three;
    eight.mapping = 1;
    var point = three;
    point.mapping = 2;
    point.label = 4;
    var original = "38".*;
    var recovered = "3.8".*;
    var left = [_]ctc.CharSpan{ three, eight };
    var right = [_]ctc.CharSpan{ three, point, eight };
    const before = ctc.DecodedSequence{ .text = &original, .spans = &left, .confidence = 90, .entropy = 0.01 };
    const after = ctc.DecodedSequence{ .text = &recovered, .spans = &right, .confidence = 99, .entropy = 0.01 };
    const mark = Mark{ .index = 1, .faint = .{} };
    try std.testing.expect(supports(codec, before, after, mark));
    right[2] = three;
    recovered[2] = '3';
    try std.testing.expect(!supports(codec, before, after, mark));
}

/// Vary the advance of a leading sign or stem independently, keeping
/// the rest of the field on the original grid.
pub const Prefix = struct {
    glyph: Bounds,
    kind: enum { sign, one, five } = .sign,
    rest: Bounds,
    paper: u8,
    bearing: u32 = 0,
    short: ?struct { pitch: u32, margin: u32 } = null,

    pub fn confirms(self: Prefix, codec: Codec, before: ctc.DecodedSequence, after: ctc.DecodedSequence) bool {
        if (self.kind == .sign) return confirmsSign(codec, before, after);
        if (before.spans.len < 2 or after.confidence < 80) return false;
        const original = before.spans[0].text(codec);
        if (original.len == 0 or !std.mem.startsWith(u8, before.text, original) or
            before.text.len - original.len != before.spans.len - 1) return false;
        const digit: u8 = if (self.kind == .one) '1' else '5';
        return confirmsPrefix(codec, before, after, 1, digit) and after.spans[0].prob >= 0.85;
    }

    // In a tightly cropped field the minus can start within one
    // stroke of the edge. Sample it with the same clearance on its
    // left as the minimum gap to the digits on its right.
    pub fn spaced(self: Prefix) ?Prefix {
        if (self.kind != .sign) return null;
        const margin = (3 * self.rest.height() + 5) / 10;
        if (self.glyph.start >= margin) return null;
        var result = self;
        result.bearing = margin - self.glyph.start;
        return result;
    }

    // The paper after a minus may already be a full digit bearing.
    // Vary just the stroke's advance and leave all of that paper intact.
    pub fn signStrip(self: Prefix) @import("GlyphStrip.zig") {
        std.debug.assert(self.kind == .sign);
        const h = self.rest.height();
        return .{ .glyph = self.glyph, .widths = .{ h, (6 * h + 2) / 5 } };
    }

    pub fn canVaryGap(self: Prefix) bool {
        return self.gap(false) != self.gap(true);
    }

    fn gap(self: Prefix, wide: bool) u32 {
        if (self.short != null) return @max(self.rest.start - self.glyph.end, (self.rest.height() + 2) / 5);
        if (self.kind != .sign) return self.rest.start - self.glyph.end;
        return @max(self.rest.start - self.glyph.end, ((if (wide) @as(u32, 4) else 3) * self.rest.height() + 5) / 10);
    }

    fn width(self: Prefix, wide: bool) u32 {
        if (self.short) |short| {
            const first = @max(self.glyph.end - self.glyph.start + 1, (short.pitch * self.rest.height() + 5) / 10);
            return if (wide) @max(first + 1, ((short.pitch + 1) * self.rest.height() + 5) / 10) else first;
        }
        if (self.kind != .sign) {
            const scale: u32 = if (wide) 16 else 13;
            return ((self.glyph.end - self.glyph.start) * scale + 5) / 10;
        }
        const advance: u32 = if (self.bearing == 0) 3 else 4;
        return @max(self.glyph.end - self.glyph.start, (advance * self.rest.height() + 2) / 5);
    }

    pub fn expand(self: Prefix, a: std.mem.Allocator, src: GrayImage, wide: bool) !GrayImage {
        const view = try self.expandColumns(a, src, wide);
        const margin = if (self.short) |short| short.margin else 0;
        if (margin == 0) return view;
        defer view.deinit(a);
        return view.pad(a, 0, margin, 0, margin, self.paper);
    }

    fn expandColumns(self: Prefix, a: std.mem.Allocator, src: GrayImage, wide: bool) !GrayImage {
        const x = self.bearing + self.glyph.start;
        const end = self.restStart(wide);
        const size = end + src.width - self.rest.start;
        const Image = @import("../image/Image.zig");
        _ = try Image.validateDimensions(size, src.height);
        const strip = try src.crop(a, self.glyph.start, 0, self.glyph.end - self.glyph.start, src.height);
        defer strip.deinit(a);
        const mark = try strip.resizeLanczos3(a, self.width(wide), src.height);
        defer mark.deinit(a);
        var result = try GrayImage.init(a, size, src.height);
        for (0..src.height) |row| {
            const y: u32 = @intCast(row);
            const dest = result.rowMut(y);
            const source = src.row(y);
            @memset(dest[0..self.bearing], self.paper);
            @memcpy(dest[self.bearing..x], source[0..self.glyph.start]);
            @memcpy(dest[x..][0..mark.width], mark.row(y));
            for (dest[x + mark.width .. end], 0..) |*px, i| {
                px.* = source[self.glyph.end + i * (self.rest.start - self.glyph.end) / self.gap(wide)];
            }
            @memcpy(dest[end..], source[self.rest.start..]);
        }
        return result;
    }

    fn restStart(self: Prefix, wide: bool) u32 {
        return self.bearing + self.glyph.start + self.width(wide) + self.gap(wide);
    }

    // The accepted reading uses the wider grid. Undo both the change
    // of advance and the spacing before projecting the word to the page.
    pub fn boundaries(self: Prefix, a: std.mem.Allocator, size: u32) ![]const u32 {
        const start = self.glyph.start;
        const end = start + self.width(true);
        const digit = self.restStart(true) - self.bearing;
        const map = try a.alloc(u32, size + 1);
        for (map, 0..) |*v, i| {
            const x: u32 = @as(u32, @intCast(i)) -| self.bearing;
            v.* = if (x <= start) x else if (x <= end)
                start + ((x - start) * (self.glyph.end - start) + self.width(true) / 2) / self.width(true)
            else if (x < digit)
                self.glyph.end + ((x - end) * (self.rest.start - self.glyph.end) + self.gap(true) / 2) / self.gap(true)
            else
                self.rest.start + x - digit;
        }
        return map;
    }
};

// A narrow flag or cap can share the same pooled column as a vertical
// stroke. Measure only the first glyph and leave the following unit,
// separator or digits untouched, including the gap before them.
pub fn leadingDigit(src: GrayImage, text: []const u8) ?Prefix {
    const Core = @import("InkBox.zig");
    if (text.len < 2 or src.height < 9 or src.height > Core.max_height) return null;
    const section = std.mem.startsWith(u8, text, "§");
    const five = section or text[0] == '$' or text[0] == 'S' or text[0] == 's';
    if (!five and std.mem.indexOfScalar(u8, "4iIlLt{", text[0]) == null) return null;
    var tail = text[if (section) @as(usize, 2) else 1..];
    if (tail.len == 0) return null;
    const multiplier = !five and (tail[0] == 'x' or tail[0] == 'X');
    if (multiplier) tail = std.mem.trimStart(u8, tail[1..], " ");
    var digit = false;
    for (tail) |c| {
        if (std.ascii.isDigit(c)) digit = true else if (c != '.' and c != ',') return null;
    }
    if (!digit and (!multiplier or tail.len != 0)) return null;
    var runs = projection.Runs.init(src) orelse return null;
    const first = runs.next() orelse return null;
    const next = runs.next() orelse return null;
    if (2 * first.height() < src.height) return null;
    const core = Core.fromRun(runs, first);
    if (five) {
        if (!core.flatFive()) return null;
    } else if (!core.straightOne(next.start) and !core.serifOne()) return null;
    const field = Prefix{
        .glyph = first,
        .rest = next,
        .kind = if (five) .five else .one,
        .paper = runs.paper,
        .bearing = ((2 * core.h + 2) / 5) -| first.start,
    };
    if (field.width(false) == field.width(true)) return null;
    return field;
}

pub fn leadingSign(src: GrayImage, text: []const u8) ?Prefix {
    if (text.len == 0 or text.len > src.width or src.height < 8) return null;
    const number = if (text[0] == '~') text[1..] else text;
    var separator = false;
    for (number, 0..) |c, i| {
        if (std.ascii.isDigit(c)) continue;
        if ((c != '.' and c != ',') or separator or i == 0 or i + 1 == number.len) return null;
        separator = true;
    }
    if (number.len == 0) return null;
    return signBounds(src);
}

fn signBounds(src: GrayImage) ?Prefix {
    var runs = projection.Runs.init(src) orelse return null;
    var dash = runs.next() orelse return null;
    var digits = runs.next() orelse return null;
    // A broken horizontal stroke can have several ink runs. Require
    // overlapping rows and a break no wider than either fragment.
    while (digits.start - dash.end <= @min(dash.end - dash.start, digits.end - digits.start) and
        @max(dash.top, digits.top) < @min(dash.bottom, digits.bottom) and
        @abs(@as(i64, dash.top) - digits.top) <= @max(1, dash.height() / 2) and
        @abs(@as(i64, dash.bottom) - digits.bottom) <= @max(1, dash.height() / 2))
    {
        dash.add(digits);
        digits = runs.next() orelse return null;
    }
    const w = dash.end - dash.start;
    // A clipped rule or a square dot cannot establish a sign.
    if (dash.start == 0 or w < 3 or w < 2 * dash.height()) return null;
    while (runs.next()) |run| digits.add(run);
    const h = digits.height();
    if (h < 8 or 5 * w < h or w > h or dash.top <= digits.top or dash.bottom >= digits.bottom) return null;
    const center = dash.top + dash.bottom - 2 * digits.top;
    if (2 * center < h or 4 * center > 7 * h) return null;
    return .{ .glyph = dash, .rest = digits, .paper = runs.paper };
}

// A slash before a short number can occupy the advance of a seven.
// Check the actual ink path before varying the horizontal pitch.
// A seven or Z has a broad bar, even if its diagonal has the same slope.
pub fn leadingSlash(src: GrayImage, text: []const u8) bool {
    if (text.len < 2 or text.len > src.width or (text[0] != '7' and text[0] != 'Z')) return false;
    for (text[1..]) |c| if (!std.ascii.isDigit(c)) return false;
    var runs = projection.Runs.init(src) orelse return false;
    const stroke = runs.next() orelse return false;
    const w = stroke.end - stroke.start;
    const h = stroke.height();
    if (h < 7 or w < 4 or w > h) return false;
    var digits = runs.next() orelse return false;
    while (runs.next()) |run| digits.add(run);
    if (h < digits.height() or h > 2 * digits.height() or
        stroke.top > digits.top + 1 or stroke.bottom + 1 < digits.bottom) return false;

    // Track centers in half-pixels and allow one pixel of raster error.
    const first = strokeCenter(runs, stroke, stroke.top) orelse return false;
    const last = strokeCenter(runs, stroke, stroke.bottom - 1) orelse return false;
    if (first < last + w or 3 * (first - last) < 2 * h) return false;
    for (1..h - 1) |i| {
        const y: u32 = @intCast(i);
        const c = strokeCenter(runs, stroke, stroke.top + y) orelse return false;
        const expected = @as(i64, first) * (h - 1 - y) + @as(i64, last) * y;
        if (@abs(@as(i64, c) * (h - 1) - expected) > 2 * (h - 1)) return false;
    }
    return true;
}

fn strokeCenter(runs: projection.Runs, stroke: Bounds, y: u32) ?u32 {
    const row = runs.src.row(y);
    var start = stroke.start;
    while (start < stroke.end and !runs.ink(row[start])) start += 1;
    if (start == stroke.end) return null;
    var end = start + 1;
    while (end < stroke.end and runs.ink(row[end])) end += 1;
    if (2 * (end - start) > stroke.end - stroke.start) return null;
    for (row[end..stroke.end]) |v| if (runs.ink(v)) return null;
    return start + end - 1;
}

test "a leading slash is one straight stroke without the top bar of a seven" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 18, 14, 225);
    defer src.deinit(a);
    for (0..12) |y| {
        const row = src.rowMut(@intCast(y + 1));
        const x = 7 - y / 2;
        @memset(row[x..][0..2], 25);
        @memset(row[13..15], 25);
    }
    for (0..2) |_| {
        try std.testing.expect(leadingSlash(src, "71"));
        try std.testing.expect(!leadingSlash(src, "7A"));
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    src.set(7, 7, 25);
    try std.testing.expect(!leadingSlash(src, "71"));
    src.set(7, 7, 225);
    @memset(src.rowMut(1)[2..9], 25);
    try std.testing.expect(!leadingSlash(src, "71"));
}

// A single leading point has no digit on its left to establish pitch.
// Measure the baseline and height from the following figures instead.
// Require a complete mark, separated from the left crop boundary.
pub const LeadingPoint = struct {
    bounds: Bounds,
    paper: u8,
    height: u32,
    skip: usize,
};

pub fn leadingPoint(src: GrayImage, text: []const u8) ?LeadingPoint {
    if (src.height < 7 or src.height > @import("InkBox.zig").max_height or text.len == 0) return null;
    if (!std.ascii.isDigit(text[0]) and std.mem.indexOfScalar(u8, "-~,", text[0]) == null) return null;
    for (text[1..]) |c| if (!std.ascii.isDigit(c)) return null;
    var runs = projection.aboveRule(src) orelse return null;
    const dot = runs.next() orelse return null;
    const w = dot.end - dot.start;
    if (dot.start == 0 or w < 2 or dot.height() < 2 or w > 2 * dot.height() or dot.height() > 2 * w) return null;
    const first = runs.next() orelse return null;
    const h = first.height();
    if (h < 7 or 2 * @max(w, dot.height()) > h or first.start - dot.end > h or
        dot.top < first.top + h / 2 or dot.bottom + 1 < first.bottom or dot.bottom > first.bottom + 1) return null;
    if (dot.bottom > first.bottom and (text[0] == ',' or dot.height() > w + 1)) return null;
    var bounds = first;
    bounds.add(dot);
    var digits: usize = 1;
    while (runs.next()) |run| {
        if (4 * run.height() < 3 * h or 4 * h < 3 * run.height() or
            run.start - bounds.end > h or @abs(@as(i32, @intCast(run.bottom)) - @as(i32, @intCast(first.bottom))) > @max(1, h / 5)) return null;
        bounds.add(run);
        digits += 1;
    }
    if (digits > text.len or text.len - digits > 1 or (digits == text.len and !std.ascii.isDigit(text[0]))) return null;
    return .{ .bounds = bounds, .height = h, .paper = runs.paper, .skip = text.len - digits };
}

pub fn confirmsLeadingPoint(codec: Codec, before: ctc.DecodedSequence, after: ctc.DecodedSequence, skip: usize) bool {
    if (skip > 1 or before.text.len <= skip or before.spans.len != before.text.len or after.confidence < 75) return false;
    // The point may occupy just one frame. Use the confidence of the
    // complete reading and agreement on the full point mapping.
    return confirmsPrefix(codec, before, after, skip, '.');
}

test "a leading point needs a baseline, complete left edge and one run per digit" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 24, 14, 220);
    defer src.deinit(a);
    for (2..12) |y| {
        @memset(src.rowMut(@intCast(y))[8..12], 30);
        @memset(src.rowMut(@intCast(y))[15..20], 30);
    }
    for (9..12) |y| @memset(src.rowMut(@intCast(y))[2..5], 30);
    @memset(src.rowMut(13), 30);
    for (0..2) |_| {
        const point = leadingPoint(src, "83").?;
        try std.testing.expectEqual(@as(usize, 0), point.skip);
        try std.testing.expectEqual(@as(u32, 12), point.bounds.bottom);
        try std.testing.expectEqual(@as(usize, 1), leadingPoint(src, "-83").?.skip);
        try std.testing.expect(leadingPoint(src, "8") == null);
        try std.testing.expect(leadingPoint(src, "83x") == null);
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    @memset(src.rowMut(10)[0..2], 30);
    try std.testing.expect(leadingPoint(src, "83") == null);
    @memset(src.rowMut(10)[0..2], 220);
    src.set(3, 6, 30);
    try std.testing.expect(leadingPoint(src, "83") == null);
}

pub fn confirmsSign(codec: Codec, original: ctc.DecodedSequence, candidate: ctc.DecodedSequence) bool {
    if (candidate.confidence < 80 or original.text.len == 0 or original.spans.len != original.text.len) return false;
    const skip: usize = @intFromBool(original.text[0] == '~');
    return confirmsPrefix(codec, original, candidate, skip, '-');
}

pub fn confirmsSlash(codec: Codec, original: ctc.DecodedSequence, candidate: ctc.DecodedSequence) bool {
    if (original.text.len < 2 or original.spans.len != original.text.len or candidate.confidence < 80 or
        !std.mem.eql(u8, original.spans[0].text(codec), original.text[0..1])) return false;
    return confirmsPrefix(codec, original, candidate, 1, '/');
}

fn confirmsPrefix(codec: Codec, original: ctc.DecodedSequence, candidate: ctc.DecodedSequence, skip: usize, prefix: u8) bool {
    // A single decoded span can occupy several UTF-8 bytes.
    const bytes = if (skip == 0) 0 else original.spans[0].text(codec).len;
    if (bytes > original.text.len or candidate.spans.len != original.spans.len + 1 - skip or
        candidate.text.len != candidate.spans.len or candidate.text[0] != prefix or
        !std.mem.eql(u8, candidate.spans[0].text(codec), &.{prefix}) or
        !std.mem.eql(u8, original.text[bytes..], candidate.text[1..])) return false;
    for (original.spans[skip..], candidate.spans[1..]) |before, after| {
        if (before.label != after.label or before.mapping != after.mapping) return false;
    }
    return true;
}

test "a leading sign expands independently and maps each digit boundary back" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 21, 16, 230);
    defer src.deinit(a);
    for (2..12) |y| {
        @memset(src.rowMut(@intCast(y))[7..10], 30);
        @memset(src.rowMut(@intCast(y))[15..18], 40);
    }
    @memset(src.rowMut(7)[1..5], 30);
    for (0..2) |_| {
        const sign = leadingSign(src, "73").?;
        try std.testing.expect(sign.canVaryGap());
        try std.testing.expect(leadingSign(src, "~7.3") != null);
        try std.testing.expect(leadingSign(src, "-73") == null);
        try std.testing.expect(leadingSign(src, "7B") == null);
        const sample = try sign.expand(a, src, true);
        defer sample.deinit(a);
        const map = try sign.boundaries(a, sample.width);
        defer a.free(map);
        try std.testing.expectEqual(@as(u32, 25), sample.width);
        try std.testing.expectEqual(@as(u32, 5), map[7]);
        for (map[1..], 0..) |x, i| try std.testing.expect(x >= map[i]);
        for (map[11..], 7..) |x, i| try std.testing.expectEqual(@as(u32, @intCast(i)), x);
        for (0..src.height) |y| try std.testing.expectEqualSlices(u8, src.row(@intCast(y))[7..], sample.row(@intCast(y))[11..]);
        const spaced = sign.spaced().?;
        const expanded = try spaced.expand(a, src, true);
        defer expanded.deinit(a);
        const bounds = try spaced.boundaries(a, expanded.width);
        defer a.free(bounds);
        try std.testing.expectEqual(@as(u32, 2), spaced.bearing);
        try std.testing.expectEqual(@as(u32, 0), bounds[2]);
        try std.testing.expectEqual(@as(u32, 1), bounds[3]);
        try std.testing.expectEqual(@as(u32, 5), bounds[11]);
        for (bounds[15..], 7..) |x, i| try std.testing.expectEqual(@as(u32, @intCast(i)), x);
        for (0..src.height) |y| {
            const row = expanded.row(@intCast(y));
            try std.testing.expectEqual(sign.paper, row[0]);
            try std.testing.expectEqualSlices(u8, src.row(@intCast(y))[7..], row[15..]);
        }
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    for (2..12) |y| @memset(src.rowMut(@intCast(y))[7..9], 230);
    try std.testing.expect(!leadingSign(src, "73").?.canVaryGap());
    for (2..12) |y| @memset(src.rowMut(@intCast(y))[7..9], 30);
    src.rowMut(7)[0] = 30;
    try std.testing.expect(leadingSign(src, "73") == null);
    @memset(src.rowMut(7)[0..5], 230);
    @memset(src.rowMut(11)[1..5], 30);
    try std.testing.expect(leadingSign(src, "73") == null);
}

test "a confirmed prefix cannot change an existing multi-ID digit" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "3", .ids = &.{ 1, 2 } },
        .{ .text = "8", .ids = &.{ 1, 3 } },
        .{ .text = "-", .ids = &.{4} },
        .{ .text = ".", .ids = &.{ 1, 4 } },
    }, 5, .nfc, .kraken);
    defer codec.deinit(a);
    const three = ctc.CharSpan{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 1, .prob = 1 };
    const minus = ctc.CharSpan{ .label = 4, .mapping = 2, .start_t = 0, .end_t = 1, .prob = 1 };
    var original = "3".*;
    var recovered = "-3".*;
    var left = [_]ctc.CharSpan{three};
    var right = [_]ctc.CharSpan{ minus, three };
    const before = ctc.DecodedSequence{ .text = &original, .spans = &left, .confidence = 90, .entropy = 0.01 };
    const after = ctc.DecodedSequence{ .text = &recovered, .spans = &right, .confidence = 99, .entropy = 0.01 };
    try std.testing.expect(confirmsSign(codec, before, after));
    right[1].mapping = 1;
    try std.testing.expect(!confirmsSign(codec, before, after));
    right[0].label = 1;
    right[0].mapping = 3;
    recovered[0] = '.';
    try std.testing.expect(!confirmsLeadingPoint(codec, before, after, 0));
    right[1] = three;
    try std.testing.expect(confirmsLeadingPoint(codec, before, after, 0));
    var misread = "-3".*;
    var both = [_]ctc.CharSpan{ minus, three };
    var prior = before;
    prior.text = &misread;
    prior.spans = &both;
    try std.testing.expect(confirmsLeadingPoint(codec, prior, after, 1));
    try std.testing.expect(!confirmsLeadingPoint(codec, prior, after, 0));
}

test "contracting a decimal cell preserves ink and maps both sides to the source" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 56, 24, 240);
    defer img.deinit(a);
    for (2..22) |y| {
        @memset(img.rowMut(@intCast(y))[2..13], 10);
        @memset(img.rowMut(@intCast(y))[27..38], 10);
        @memset(img.rowMut(@intCast(y))[41..52], 10);
    }
    for (19..22) |y| @memset(img.rowMut(@intCast(y))[18..21], 10);
    for (0..2) |_| {
        const cell = measure(img, "3. 83").?.compact.?;
        try std.testing.expectEqual(@as(usize, 2), cell.space);
        try std.testing.expectEqual(@as(usize, 1), measure(img, "3 .83").?.compact.?.space);
        try std.testing.expect(measure(img, "3.  83") == null);
        try std.testing.expect(measure(img, "3, 83") == null);
        try std.testing.expect(measure(img, "B. 83") == null);
        const short = try cell.sample(a, img, false);
        defer short.deinit(a);
        const shorter = try cell.sample(a, img, true);
        defer shorter.deinit(a);
        try std.testing.expectEqual(@as(u32, 52), short.width);
        try std.testing.expectEqual(@as(u32, 50), shorter.width);
        const map = try cell.boundaries(a, shorter.width);
        defer a.free(map);
        try std.testing.expectEqual(img.width, map[shorter.width]);
        try std.testing.expectEqual(@as(u32, 18), map[15]);
        try std.testing.expectEqual(@as(u32, 27), map[21]);
        for (0..img.height) |y| {
            for (shorter.row(@intCast(y)), map[0..shorter.width]) |v, x| {
                try std.testing.expectEqual(img.row(@intCast(y))[x], v);
            }
        }
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
    for (19..22) |y| @memset(img.rowMut(@intCast(y))[18..21], 240);
    try std.testing.expect(measure(img, "3. 83") == null);
}

test "local contrast isolates a weak point between digits in either polarity" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 36, 26, 240);
    defer img.deinit(a);
    for (2..22) |y| {
        @memset(img.rowMut(@intCast(y))[2..12], 40);
        @memset(img.rowMut(@intCast(y))[24..34], 40);
    }
    try std.testing.expect(measure(img, "1 2") == null);
    for (16..22) |y| img.rowMut(@intCast(y))[17] = 204;
    try std.testing.expect(measure(img, "1 2") == null);
    for (16..20) |y| img.rowMut(@intCast(y))[17] = 240;
    img.rowMut(20)[18] = 215;
    img.rowMut(21)[18] = 204;
    img.rowMut(23)[17] = 204;
    try std.testing.expect(measure(img, "1 2") == null);
    img.rowMut(23)[17] = 240;
    try std.testing.expect(measure(img, "1,2") == null);
    try std.testing.expect(measure(img, "A 2") == null);
    for (0..2) |i| {
        const mark = measure(img, "1 2").?;
        try std.testing.expect(mark.weak != null and mark.index == 1);
        const low = try mark.spread(a, img, false);
        defer low.deinit(a);
        const high = try mark.spread(a, img, true);
        defer high.deinit(a);
        try std.testing.expectEqual(img.row(2)[2], low.row(21)[17]);
        try std.testing.expect(low.row(20)[18] != high.row(20)[18]);
        try std.testing.expectEqual(@as(u8, if (i == 0) 215 else 40), img.row(20)[18]);
        try std.testing.expectEqualSlices(u8, img.row(20)[0..17], high.row(20)[0..17]);
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
}

test "a weak point between digits needs no decoded space" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 50, 26, 230);
    defer src.deinit(a);
    for (2..22) |y| {
        for ([_]usize{ 2, 26, 38 }) |x| @memset(src.rowMut(@intCast(y))[x..][0..10], 30);
    }
    try std.testing.expect(measure(src, "388") == null);
    for (20..22) |y| @memset(src.rowMut(@intCast(y))[18..20], 196);
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "3", .ids = &.{ 1, 2 } },
        .{ .text = "8", .ids = &.{ 1, 3 } },
        .{ .text = ".", .ids = &.{4} },
    }, 5, .nfc, .kraken);
    defer codec.deinit(a);
    const three = ctc.CharSpan{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 1, .prob = 1 };
    var eight = three;
    eight.mapping = 1;
    const point = ctc.CharSpan{ .label = 4, .mapping = 2, .start_t = 2, .end_t = 2, .prob = 1 };
    var original = "388".*;
    var recovered = "3.88".*;
    var left = [_]ctc.CharSpan{ three, eight, eight };
    var right = [_]ctc.CharSpan{ three, point, eight, eight };
    const before = ctc.DecodedSequence{ .text = &original, .spans = &left, .confidence = 90, .entropy = 0.01 };
    const after = ctc.DecodedSequence{ .text = &recovered, .spans = &right, .confidence = 99, .entropy = 0.01 };
    for (0..2) |_| {
        const mark = measure(src, before.text).?;
        try std.testing.expect(mark.weak != null and mark.index == 1);
        try std.testing.expect(supports(codec, before, after, mark));
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    std.mem.swap(ctc.CharSpan, &right[1], &right[2]);
    std.mem.swap(u8, &recovered[1], &recovered[2]);
    try std.testing.expect(!supports(codec, before, after, measure(src, before.text).?));
}

test "a high resolution decimal point can span several pixels on both axes" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 54, 36, 235);
    defer src.deinit(a);
    for (3..33) |y| {
        const row = src.rowMut(@intCast(y));
        for ([_]usize{ 3, 35 }) |x| {
            @memset(row[x..][0..16], 35);
            if (y >= 6 and y < 30) @memset(row[x..][3..13], 235);
        }
    }
    for (27..33) |y| @memset(src.rowMut(@intCast(y))[25..29], 35);
    for (0..2) |_| {
        var mark = measure(src, "00").?;
        try std.testing.expectEqual(@as(usize, 1), mark.index);
        try std.testing.expect(mark.faint != null);
        try std.testing.expect(mark.cell != null);
        mark.widen = true;
        const wide = try mark.spread(a, src, true);
        defer wide.deinit(a);
        for (0..src.height) |row| {
            const y: u32 = @intCast(row);
            if (y < 27 or y >= 33) {
                try std.testing.expectEqualSlices(u8, src.row(y), wide.row(y));
                continue;
            }
            try std.testing.expectEqualSlices(u8, src.row(y)[0..23], wide.row(y)[0..23]);
            try std.testing.expectEqualSlices(u8, src.row(y)[31..], wide.row(y)[31..]);
            try std.testing.expectEqual(src.at(25, y), wide.at(23, y));
        }
        try std.testing.expect(measure(src, "0,0").?.cell != null);
        try std.testing.expect(measure(src, "B,5").?.cell == null);
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    src.set(25, 33, 35);
    try std.testing.expect(measure(src, "0,0").?.cell == null);
    try std.testing.expect(measure(src, "00") == null);
}

test "one pixel of dust is not evidence for enlarging a decimal cell" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 44, 28, 235);
    defer src.deinit(a);
    for (3..23) |y| {
        @memset(src.rowMut(@intCast(y))[4..13], 35);
        @memset(src.rowMut(@intCast(y))[30..39], 35);
    }
    src.set(21, 22, 35);
    try std.testing.expect(measure(src, "00").?.cell == null);
    src.set(20, 22, 150);
    for (0..2) |_| {
        const cell = measure(src, "00").?.cell.?;
        try std.testing.expect(cell.short);
        const sample = try cell.sample(a, src, true);
        defer sample.deinit(a);
        try std.testing.expectEqual(src.at(21, 22), sample.at(21, 20));
        try std.testing.expectEqualSlices(u8, src.row(23), sample.row(23));
        try std.testing.expectEqualSlices(u8, src.row(19), sample.row(19));
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
}

test "a resolved spot between figures needs compatible advances before insertion" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 50, 36, 245);
    defer src.deinit(a);
    for (3..33) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[6..12], 15);
        @memset(row[28..32], 15);
        @memset(row[38..42], 15);
    }
    for (29..33) |y| @memset(src.rowMut(@intCast(y))[17..21], 15);
    try std.testing.expect(measure(src, "10") == null);
    // The existing separator supplies its own position.
    try std.testing.expect(measure(src, "1,0") != null);
    for (29..33) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[17..21], 245);
        @memset(row[21..25], 15);
    }
    try std.testing.expectEqual(@as(usize, 1), measure(src, "10").?.index);
}

test "expanding a leading stem leaves every following column in place" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 30, 24, 230);
    defer src.deinit(a);
    for (2..22) |y| {
        @memset(src.rowMut(@intCast(y))[6..9], 30);
        @memset(src.rowMut(@intCast(y))[15..20], 30);
    }
    for (5..7) |y| @memset(src.rowMut(@intCast(y))[2..7], 30);
    const prefix = leadingDigit(src, "47").?;
    try std.testing.expect(leadingDigit(src, "4A") == null);
    try std.testing.expect(leadingDigit(src, "I.") == null);
    try std.testing.expect(prefix.spaced() == null);
    const view = try prefix.expand(a, src, true);
    defer view.deinit(a);
    const map = try prefix.boundaries(a, view.width);
    defer a.free(map);
    const start = view.width - (src.width - 9);
    for (map[1..], 0..) |x, i| try std.testing.expect(x >= map[i]);
    for (map[start..], 9..) |x, i| try std.testing.expectEqual(@as(u32, @intCast(i)), x);
    for (0..src.height) |y| try std.testing.expectEqualSlices(u8, src.row(@intCast(y))[9..], view.row(@intCast(y))[start..]);
    @memset(src.rowMut(13)[2..9], 30);
    try std.testing.expect(leadingDigit(src, "47") == null);
}

test "a five needs a flat cap and an opening clear of a currency stroke" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 33, 24, 225);
    defer src.deinit(a);
    for (2..22) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[22..25], 15);
        if (y < 5 or (y >= 10 and y < 13) or y >= 19) @memset(row[3..15], 15);
        if (y < 10) @memset(row[3..6], 15);
        if (y >= 12) @memset(row[12..15], 15);
    }
    for (0..2) |_| {
        try std.testing.expect(leadingDigit(src, "§2").?.kind == .five);
        try std.testing.expect(leadingDigit(src, "§") == null);
        try std.testing.expect(leadingDigit(src, "S.") == null);
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    for (1..23) |y| src.set(8, @intCast(y), 15);
    try std.testing.expect(leadingDigit(src, "$2") == null);
}

test "prefix confirmation consumes one whole UTF-8 token before multi-ID digits" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "§", .ids = &.{ 1, 2 } },
        .{ .text = "5", .ids = &.{ 1, 3 } },
        .{ .text = "7", .ids = &.{ 4, 2 } },
        .{ .text = "9", .ids = &.{ 4, 3 } },
    }, 5, .nfc, .kraken);
    defer codec.deinit(a);
    const first = ctc.CharSpan{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 1, .prob = 1 };
    var prior = [_]ctc.CharSpan{ first, .{ .label = 4, .mapping = 2, .start_t = 3, .end_t = 4, .prob = 1 } };
    var next = prior;
    next[0].mapping = 1;
    var x = "§7".*;
    var y = "57".*;
    const before = ctc.DecodedSequence{ .text = &x, .spans = &prior, .confidence = 90, .entropy = 0.03 };
    const after = ctc.DecodedSequence{ .text = &y, .spans = &next, .confidence = 99, .entropy = 0.01 };
    const field = Prefix{ .glyph = .{}, .rest = .{}, .paper = 255, .kind = .five };
    try std.testing.expect(field.confirms(codec, before, after));
    next[1].mapping = 3;
    try std.testing.expect(!field.confirms(codec, before, after));
}

test "a sign is outside the digit pitch but must survive decimal recognition" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "-", .ids = &.{ 1, 2 } },
        .{ .text = "+", .ids = &.{ 1, 3 } },
        .{ .text = "3", .ids = &.{4} },
        .{ .text = ",", .ids = &.{5} },
        .{ .text = ".", .ids = &.{6} },
    }, 7, .nfc, .kraken);
    defer codec.deinit(a);
    var img = try GrayImage.initFill(a, 55, 24, 240);
    defer img.deinit(a);
    for (11..13) |y| @memset(img.rowMut(@intCast(y))[2..12], 30);
    for (2..22) |y| {
        @memset(img.rowMut(@intCast(y))[21..29], 30);
        @memset(img.rowMut(@intCast(y))[42..51], 30);
    }
    for (19..22) |y| @memset(img.rowMut(@intCast(y))[34..37], 30);
    var left: [4]ctc.CharSpan = undefined;
    for (&left, [_]u32{ 1, 4, 5, 4 }, [_]u32{ 0, 2, 3, 2 }) |*span, label, mapping| {
        span.* = .{ .label = label, .mapping = mapping, .start_t = 0, .end_t = 1, .prob = 1 };
    }
    var right = left;
    right[2].mapping = 4;
    right[2].label = 6;
    var original = "-3,3".*;
    var recovered = "-3.3".*;
    const before = ctc.DecodedSequence{ .text = &original, .spans = &left, .confidence = 90, .entropy = 0.01 };
    const after = ctc.DecodedSequence{ .text = &recovered, .spans = &right, .confidence = 99, .entropy = 0.01 };
    const mark = measure(img, before.text).?;
    try std.testing.expectEqual(@as(usize, 2), mark.index);
    try std.testing.expect(supports(codec, before, after, mark));
    right[0].mapping = 1;
    try std.testing.expect(!supports(codec, before, after, mark));
    for (19..22) |y| @memset(img.rowMut(@intCast(y))[34..37], 202);
    const weak = measure(img, "-33").?;
    try std.testing.expect(weak.weak != null and weak.index == 2);
    for (11..13) |y| @memset(img.rowMut(@intCast(y))[2..12], 240);
    try std.testing.expect(measure(img, "-33") == null);
}

test "decimal spacing keeps a separated label and its multi-ID entries" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 74, 24, 240);
    defer src.deinit(a);
    for (2..22) |y| {
        for ([_]usize{ 1, 12, 30, 52, 64 }) |x| @memset(src.rowMut(@intCast(y))[x..][0..8], 20);
    }
    for (19..22) |y| @memset(src.rowMut(@intCast(y))[43..46], 20);
    const field = measure(src, "AB 3. 33").?;
    try std.testing.expectEqual(@as(usize, 5), field.compact.?.space);
    try std.testing.expectEqual(@as(usize, 3), measure(src, "AB3 .33").?.compact.?.space);
    try std.testing.expect(measure(src, "AB 3.33") == null);
    try std.testing.expect(measure(src, "AB 3 33") == null);
    const view = try field.compact.?.sample(a, src, true);
    defer view.deinit(a);
    try std.testing.expect(field.compact.?.tighter() == null);
    for (0..src.height) |y| {
        const row: u32 = @intCast(y);
        try std.testing.expectEqualSlices(u8, src.row(row)[0..38], view.row(row)[0..38]);
    }
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "A", .ids = &.{ 1, 2 } },
        .{ .text = "B", .ids = &.{ 1, 3 } },
        .{ .text = " ", .ids = &.{4} },
        .{ .text = "3", .ids = &.{5} },
        .{ .text = ".", .ids = &.{6} },
    }, 7, .nfc, .kraken);
    defer codec.deinit(a);
    var spans: [8]ctc.CharSpan = undefined;
    for (&spans, [_]u32{ 1, 1, 4, 5, 6, 4, 5, 5 }, [_]u32{ 0, 1, 2, 3, 4, 2, 3, 3 }) |*token, label, mapping| {
        token.* = .{ .label = label, .mapping = mapping, .start_t = 0, .end_t = 1, .prob = 1 };
    }
    var joined = spans[0..5].* ++ spans[6..].*;
    var split = "AB 3. 33".*;
    var amount = "AB 3.33".*;
    const before = ctc.DecodedSequence{ .text = &split, .spans = &spans, .confidence = 95, .entropy = 0.01 };
    const after = ctc.DecodedSequence{ .text = &amount, .spans = &joined, .confidence = 98, .entropy = 0.01 };
    try std.testing.expect(supports(codec, before, after, field));
    joined[1].mapping = 0;
    try std.testing.expect(!supports(codec, before, after, field));
}

test "wide decimal bearings contract without consuming the point or adjacent figures" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 48, 24, 240);
    defer img.deinit(a);
    for (2..22) |y| {
        @memset(img.rowMut(@intCast(y))[1..11], 10);
        @memset(img.rowMut(@intCast(y))[34..44], 10);
    }
    for (19..22) |y| @memset(img.rowMut(@intCast(y))[21..24], 10);
    const cell = measure(img, "1. 2").?.compact.?;
    const tight = cell.tighter().?;
    try std.testing.expect(tight.tighter() == null);
    const view = try tight.sample(a, img, true);
    defer view.deinit(a);
    const map = try tight.boundaries(a, view.width);
    defer a.free(map);
    try std.testing.expectEqual(@as(u32, 36), view.width);
    try std.testing.expectEqual(img.width, map[view.width]);
    for (0..img.height) |y| {
        const row: u32 = @intCast(y);
        for (view.row(row), map[0..view.width]) |v, x| try std.testing.expectEqual(img.row(row)[x], v);
        try std.testing.expectEqual(std.mem.countScalar(u8, img.row(row), 10), std.mem.countScalar(u8, view.row(row), 10));
    }
}

test "an undersampled point can expand without consuming the last clear column" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 40, 24, 245);
    defer img.deinit(a);
    for (2..22) |y| {
        for ([_]usize{ 2, 16, 28 }) |x| {
            const row = img.rowMut(@intCast(y))[x..][0..10];
            @memset(row, 15);
            if (y >= 4 and y < 20) @memset(row[2..8], 245);
        }
    }
    for (20..22) |y| @memset(img.rowMut(@intCast(y))[13..15], 15);
    for (0..2) |_| {
        const mark = measure(img, "000").?;
        try std.testing.expect(mark.cell == null);
        const strip = mark.strip.?;
        try std.testing.expectEqual(@as(usize, 1), mark.index);
        const thin = try strip.sample(a, img, false);
        defer thin.deinit(a);
        const wide = try strip.sample(a, img, true);
        defer wide.deinit(a);
        try std.testing.expect(wide.width > thin.width);
        const map = try strip.boundaries(a, wide.width);
        defer a.free(map);
        try std.testing.expectEqual(img.width, map[wide.width]);
        try std.testing.expectEqual(@as(u32, 15), map[18]);
        for (map[0..wide.width], map[1..]) |x, y| try std.testing.expect(y == x or y == x + 1);
        for (0..img.height) |i| {
            const y: u32 = @intCast(i);
            try std.testing.expectEqualSlices(u8, img.row(y)[0..13], wide.row(y)[0..13]);
            try std.testing.expectEqualSlices(u8, img.row(y)[15..], wide.row(y)[18..]);
        }
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
    for (20..22) |y| @memset(img.rowMut(@intCast(y))[13..15], 245);
    try std.testing.expect(measure(img, "000") == null);
}

test "two aligned runs share the minus advance without losing the digit bearing" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 45, 26, 235);
    defer img.deinit(a);
    for (3..23) |y| {
        @memset(img.rowMut(@intCast(y))[22..28], 20);
        @memset(img.rowMut(@intCast(y))[32..39], 20);
    }
    for (12..15) |y| {
        @memset(img.rowMut(@intCast(y))[3..7], 20);
        @memset(img.rowMut(@intCast(y))[9..14], 20);
    }
    for (0..2) |_| {
        const sign = leadingSign(img, "~23").?;
        try std.testing.expectEqual(@as(u32, 14), sign.glyph.end);
        try std.testing.expectEqual(@as(u32, 22), sign.rest.start);
        const strip = sign.signStrip();
        const sample = try strip.sample(a, img, true);
        defer sample.deinit(a);
        const map = try strip.boundaries(a, sample.width);
        defer a.free(map);
        try std.testing.expectEqual(@as(u32, 22), map[35]);
        for (0..img.height) |y| {
            const row: u32 = @intCast(y);
            try std.testing.expectEqualSlices(u8, img.row(row)[14..], sample.row(row)[27..]);
        }
        for (img.pixels) |*v| v.* = 255 - v.*;
    }
    for (4..20) |y| @memset(img.rowMut(@intCast(y))[9..14], 20);
    try std.testing.expect(leadingSign(img, "123") == null);
}
