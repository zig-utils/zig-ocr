//! An isolated character has no neighboring text to establish a baseline.
//! Classify its ink directly, with a rejection class for other glyphs.
//! See models/training/symbols.py for the scan generator and weight layout.
const std = @import("std");
const projection = @import("projection.zig");
const GrayImage = @import("../image/Image.zig").GrayImage;
const Codec = @import("../model/codec.zig").Codec;
const ctc = @import("ctc.zig");
const Symbol = @This();

byte: u8,
prob: f32,
entropy: f32,

const side = 12;
const input = side * side;
const Print = Classifier("&#%$*+@?", 128, @embedFile("symbols.f32"));
const Stops = Classifier(".,", 64, @embedFile("stops.f32"));
const Marks = Classifier(":/-", 64, @embedFile("marks.f32"));
const Counters = Classifier("069", 128, @embedFile("counters.f32"));
const Digits = Classifier("0123456789", 128, @embedFile("digits.f32"));
const Inline = Classifier("&#%$*+@?:/-", 160, @embedFile("inline.f32"));
const Letters = Classifier("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", 192, @embedFile("letters.f32"));
const Field = Classifier("0123456789", 128, @embedFile("field.f32"));

fn Classifier(comptime symbols: []const u8, comptime hidden: usize, comptime weights: []const u8) type {
    return struct {
        const classes = 1 + symbols.len;
        comptime {
            if (weights.len != 4 * ((input + 1) * hidden + (hidden + 1) * classes))
                @compileError("Invalid print symbol weights");
        }

        fn weight(i: usize) f32 {
            return @bitCast(std.mem.readInt(u32, weights[4 * i ..][0..4], .little));
        }

        fn classify(grid: *const [input]f32, minimum: f32) ?Symbol {
            const bias = input * hidden;
            const output = bias + hidden;
            var layer: [hidden]f32 = undefined;
            for (&layer, 0..) |*h, j| h.* = weight(bias + j);
            for (grid, 0..) |v, i| {
                if (v == 0) continue;
                for (&layer, 0..) |*h, j| h.* += v * weight(i * hidden + j);
            }
            var scores: [classes]f32 = undefined;
            for (&scores, 0..) |*s, j| s.* = weight(output + hidden * classes + j);
            for (layer, 0..) |h, i| {
                if (h <= 0) continue;
                for (&scores, 0..) |*s, j| s.* += h * weight(output + i * classes + j);
            }
            const best = std.mem.indexOfMax(f32, &scores);
            if (best == 0) return null;
            const peak = scores[best];
            var sum: f32 = 0;
            for (&scores) |*s| {
                s.* = @exp(s.* - peak);
                sum += s.*;
            }
            if (1 / sum < minimum) return null;
            var entropy: f32 = 0;
            for (scores) |s| {
                const p = s / sum;
                if (p > 0) entropy -= p * @log(p);
            }
            return .{ .byte = symbols[best - 1], .prob = 1 / sum, .entropy = entropy / @log(@as(f32, classes)) };
        }
    };
}

fn ink(runs: projection.Runs, x: u32, y: u32) u32 {
    return @abs(@as(i16, runs.paper) - runs.src.row(y)[x]);
}

fn bounds(runs: projection.Runs, percent: u32) ?projection.Bounds {
    const box = threshold(runs, percent) orelse return null;
    if (@max(box.end - box.start, box.height()) < 4) return null;
    return box;
}

fn threshold(runs: projection.Runs, percent: u32) ?projection.Bounds {
    var box: projection.Bounds = .{};
    const cutoff = runs.contrast() * percent;
    for (0..runs.src.height) |j| {
        const y: u32 = @intCast(j);
        for (0..runs.src.width) |i| {
            const x: u32 = @intCast(i);
            if (100 * ink(runs, x, y) >= cutoff)
                box.add(.{ .start = x, .end = x + 1, .top = y, .bottom = y + 1 });
        }
    }
    if (box.end == 0) return null;
    return box;
}

// Integrate the original pixels over a 12 by 12 grid. In these units a
// source pixel spans 'side' and a destination cell spans w or h. Keeping
// fractional coverage preserves narrow strokes in both scale directions.
fn sample(runs: projection.Runs, box: projection.Bounds) [input]f32 {
    const width = box.end - box.start;
    const height = box.height();
    // Center a narrow stroke in virtual paper. Its shorter axis
    // should not stretch by more than twice the longer axis.
    const w = @max(width, (height + 1) / 2);
    const h = @max(height, (width + 1) / 2);
    return raster(runs, box, w, h, (h - height) / 2);
}

fn raster(runs: projection.Runs, box: projection.Bounds, w: u32, h: u32, offset: u32) [input]f32 {
    const width = box.end - box.start;
    const height = box.height();
    var sums: [input]u32 = @splat(0);
    for (0..height) |j| {
        const y: u32 = @intCast(j);
        const top = (y + offset) * side;
        for (0..width) |i| {
            const x: u32 = @intCast(i);
            const depth = ink(runs, box.start + x, box.top + y);
            if (depth == 0) continue;
            const left = (x + (w - width) / 2) * side;
            for (top / h..(top + side - 1) / h + 1) |row| {
                const dy = @min(top + side, (row + 1) * h) - @max(top, row * h);
                for (left / w..(left + side - 1) / w + 1) |col| {
                    const dx = @min(left + side, (col + 1) * w) - @max(left, col * w);
                    sums[row * side + col] += @intCast(depth * dx * dy);
                }
            }
        }
    }
    const norm: f32 = @floatFromInt(w * h * runs.contrast());
    var grid: [input]f32 = undefined;
    for (&grid, sums) |*v, s| v.* = @as(f32, @floatFromInt(s)) / norm;
    return grid;
}

// A comma tail can be only one scan row deep. Keep the mark at its
// original distance from the baseline, including any paper below it.
fn stopView(runs: projection.Runs, body: projection.Bounds, percent: u32) ?Symbol {
    var box = threshold(runs, percent) orelse return null;
    const size = (3 * body.height() + 2) / 4;
    if (size == 0 or box.end - box.start > size or box.height() > size) return null;
    const top = body.bottom - size / 2;
    box.top = @max(box.top, top);
    box.bottom = @min(box.bottom, top + size);
    if (box.top >= box.bottom) return null;
    return Stops.classify(&raster(runs, box, size, size, box.top - top), 0.90);
}

/// Use the contrast of the parent line so that faint dust in a small
/// patch cannot establish a new black level.
pub fn stop(runs: projection.Runs, body: projection.Bounds) ?Symbol {
    const outer = stopView(runs, body, 35) orelse return null;
    const inner = stopView(runs, body, 55) orelse return null;
    if (outer.byte != inner.byte) return null;
    const symbol = if (outer.prob < inner.prob) outer else inner;
    if (symbol.byte == ',' and symbol.prob < 0.99) return null;
    return symbol;
}

fn compact(box: projection.Bounds) bool {
    const w = box.end - box.start;
    const h = box.height();
    return @min(w, h) >= 4 and @max(w, h) <= 2 * @min(w, h);
}

fn agree(comptime Model: type, runs: projection.Runs, outer: projection.Bounds, inner: projection.Bounds, minimum: f32) ?Symbol {
    const full = Model.classify(&sample(runs, outer), minimum) orelse return null;
    if (std.meta.eql(outer, inner)) return full;
    const core = Model.classify(&sample(runs, inner), minimum) orelse return null;
    if (full.byte != core.byte) return null;
    return if (full.prob < core.prob) full else core;
}

// Unlike a period, an apostrophe is identified by the paper below
// its stroke. Preserve its distance from the neighboring baseline.
const Apostrophe = Classifier("'", 48, @embedFile("apostrophes.f32"));

fn raisedView(runs: projection.Runs, body: projection.Bounds, percent: u32) ?Symbol {
    var box = threshold(runs, percent) orelse return null;
    const top = @min(body.top, box.top);
    const size = body.bottom -| top;
    if (size < 6 or box.end - box.start > size or box.top >= body.bottom) return null;
    box.bottom = @min(box.bottom, body.bottom);
    return Apostrophe.classify(&raster(runs, box, size, size, box.top - top), 0.95);
}

pub fn apostrophe(src: GrayImage, dark: bool, body: projection.Bounds) ?Symbol {
    const runs = withPolarity(src, dark) orelse return null;
    const outer = raisedView(runs, body, 35) orelse return null;
    const inner = raisedView(runs, body, 55) orelse return null;
    return if (inner.prob < outer.prob) inner else outer;
}

// The two foreground classes describe frame occupancy. They belong to
// this classifier, independently of the line network's CTC alphabet.
const Boxes = Classifier("01", 96, @embedFile("boxes.f32"));

pub const FormBox = struct {
    checked: bool,
    frame: projection.Bounds,
    prob: f32,
    entropy: f32,
};

// Require a substantially continuous straight stroke on every side.
// Two touching digits can form a square envelope and still lack sides.
fn ruled(runs: projection.Runs, b: projection.Bounds, horizontal: bool, far: bool) bool {
    const w = b.end - b.start;
    const length = if (horizontal) w else b.height();
    const depth = if (horizontal) b.height() else w;
    for (0..1 + depth / 6) |i| {
        const offset: u32 = @intCast(if (far) depth - 1 - i else i);
        var count: u32 = 0;
        for (0..length) |j| {
            const x = if (horizontal) @as(u32, @intCast(j)) else offset;
            const y = if (horizontal) offset else @as(u32, @intCast(j));
            count += @intFromBool(10 * ink(runs, b.start + x, b.top + y) >= 3 * runs.contrast());
        }
        if (4 * count >= 3 * length) return true;
    }
    return false;
}

pub fn formBox(src: GrayImage) ?FormBox {
    if (@min(src.width, src.height) < 6 or @max(src.width, src.height) > 96 or
        @max(src.width, src.height) > 2 * @min(src.width, src.height)) return null;
    const runs = projection.Runs.init(src) orelse return null;
    const frame = bounds(runs, 50) orelse return null;
    const w = frame.end - frame.start;
    const h = frame.height();
    if (@min(w, h) < 6 or 3 * @max(w, h) > 4 * @min(w, h)) return null;
    for ([_]bool{ true, false }) |horizontal| {
        if (!ruled(runs, frame, horizontal, false) or !ruled(runs, frame, horizontal, true)) return null;
    }
    // A pair of separate glyphs can have long straight outer edges.
    // The outline of a frame must bridge every interior column.
    var outline = runs;
    const connected = outline.nextOutline() orelse return null;
    if (connected.start > frame.start or connected.end < frame.end or outline.nextOutline() != null) return null;
    const outer = bounds(runs, 35) orelse return null;
    const inner = bounds(runs, 55) orelse return null;
    const result = agree(Boxes, runs, outer, inner, 0.95) orelse return null;
    const checked = result.byte == '1';

    // The interior must support the predicted state on the source grid.
    var center: u32 = 0;
    for (frame.top + h / 3..frame.bottom - h / 3) |y| {
        for (frame.start + w / 3..frame.end - w / 3) |x| {
            center += ink(runs, @intCast(x), @intCast(y));
        }
    }
    const scale = runs.contrast() * (w - 2 * (w / 3)) * (h - 2 * (h / 3));
    if (if (checked) 5 * center < scale else 8 * center > scale) return null;
    return .{ .checked = checked, .frame = frame, .prob = result.prob, .entropy = result.entropy };
}

test "a form mark needs a complete frame and distinct interior evidence" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 22, 22, 245);
    defer src.deinit(a);
    for (0..2) |polarity| {
        const paper: u8 = if (polarity == 0) 245 else 10;
        const pen: u8 = 255 - paper;
        @memset(src.pixels, paper);
        for (3..19) |y| {
            const row = src.rowMut(@intCast(y));
            @memset(row[3..5], pen);
            @memset(row[17..19], pen);
            if (y < 5 or y >= 17) @memset(row[3..19], pen);
        }
        const empty = formBox(src).?;
        try std.testing.expect(!empty.checked);
        for (3..19) |y| src.rowMut(@intCast(y))[11] = paper;
        try std.testing.expect(formBox(src) == null);
        for ([_]u32{ 3, 4, 17, 18 }) |y| src.rowMut(y)[11] = pen;
        try std.testing.expectEqual(projection.Bounds{ .start = 3, .end = 19, .top = 3, .bottom = 19 }, empty.frame);
        for (6..16) |j| {
            const row = src.rowMut(@intCast(j));
            @memset(row[j..][0..2], pen);
            @memset(row[20 - j ..][0..2], pen);
        }
        try std.testing.expect(formBox(src).?.checked);
        for (3..5) |y| @memset(src.rowMut(@intCast(y))[3..19], paper);
        try std.testing.expect(formBox(src) == null);
        for (5..19) |y| {
            const row = src.rowMut(@intCast(y));
            @memset(row[3..5], paper);
            @memset(row[17..19], paper);
            if (y >= 17) @memset(row[3..19], paper);
        }
        try std.testing.expect(formBox(src) == null);
    }
}

// Verify the stroke layout at half contrast, separately from the
// two normalized views. A word cut through its baseline can have
// the overall proportions of a dash without a continuous bar.
fn supports(mark: u8, runs: projection.Runs, box: projection.Bounds) bool {
    const w = box.end - box.start;
    const h = box.height();
    var bands: u32 = 0;
    var in_band = false;
    var first: u32 = 0;
    var last: u32 = 0;
    for (box.top..box.bottom) |j| {
        var count: u32 = 0;
        var left = box.end;
        var right = box.start;
        for (box.start..box.end) |i| {
            if (2 * ink(runs, @intCast(i), @intCast(j)) < runs.contrast()) continue;
            count += 1;
            left = @min(left, @as(u32, @intCast(i)));
            right = @intCast(i);
        }
        if (mark == '-' and count == w) return w > h;
        if (count != 0 and !in_band) bands += 1;
        in_band = count != 0;
        if (mark == '/') {
            if (count == 0 or right - left + 1 != count) return false;
            if (j == box.top) first = left + right;
            last = left + right;
        }
    }
    return switch (mark) {
        ':' => bands == 2 and h > w,
        '/' => first >= last + w and h >= w,
        else => false,
    };
}

fn predict(src: GrayImage) ?Symbol {
    if (src.height < 2 or src.height > 96 or src.width < 2 or src.width > 8 * src.height) return null;
    const runs = projection.Runs.init(src) orelse return null;
    const outer = bounds(runs, 35) orelse return null;
    const inner = bounds(runs, 55) orelse return null;
    if (src.height >= 6 and src.width >= 4 and src.width <= 2 * src.height and compact(outer) and compact(inner)) {
        if (agree(Print, runs, outer, inner, 0.999)) |symbol| return symbol;
    }
    if (agree(Marks, runs, outer, inner, 0.999)) |mark| {
        const center = bounds(runs, 50) orelse return null;
        return if (supports(mark.byte, runs, center)) mark else null;
    }
    // A numeric classifier alone cannot distinguish an isolated
    // numeral from a similarly shaped letter. Require the classifier
    // trained on letter negatives to recognize the same character.
    var parts = runs;
    const glyph = parts.next() orelse return null;
    if (glyph.height() < 5 or parts.next() != null) return null;
    const digit = agree(Digits, runs, outer, inner, 0.99) orelse return null;
    const field = agree(Field, runs, outer, inner, 0.99) orelse return null;
    if (digit.byte != field.byte) return null;
    return if (digit.prob < field.prob) digit else field;
}

pub fn span(self: Symbol, codec: Codec, anchor: ctc.CharSpan) ?ctc.CharSpan {
    var result = anchor;
    result.prob = self.prob;
    if (codec.book) |book| {
        const entry = book.match(&.{self.byte}) orelse return null;
        const token = book.entries[entry.index];
        if (!std.mem.eql(u8, token.text, &.{self.byte})) return null;
        result.mapping = entry.index;
        result.label = token.ids[0];
    } else {
        const label = for (codec.labels, 0..) |s, i| {
            if (i != 0 and std.mem.eql(u8, s, &.{self.byte})) break i;
        } else return null;
        result.mapping = null;
        result.label = @intCast(label);
    }
    return result;
}

// Use the line model's alignment only for a single, uncertain glyph.
// A ligature, word, or unsupported class must stay with the line model.
pub fn recognize(a: std.mem.Allocator, src: GrayImage, codec: Codec, line: ctc.DecodedSequence) !?ctc.DecodedSequence {
    if (line.spans.len != 1 or line.text.len == 0 or line.confidence >= 99 or
        (std.unicode.utf8ByteSequenceLength(line.text[0]) catch return null) != line.text.len or
        !std.mem.eql(u8, line.text, line.spans[0].text(codec))) return null;
    const symbol = predict(src) orelse return null;
    if (std.mem.eql(u8, line.text, &.{symbol.byte})) return null;
    const token = symbol.span(codec, line.spans[0]) orelse return null;
    const spans = try a.dupe(ctc.CharSpan, &.{token});
    errdefer a.free(spans);
    return .{
        .text = try a.dupe(u8, token.text(codec)),
        .spans = spans,
        .confidence = @intFromFloat(@round(100 * symbol.prob)),
        .entropy = symbol.entropy,
    };
}

test "fractional ink coverage conserves mass across grid boundaries" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 17, 9, 235);
    defer src.deinit(a);
    src.set(8, 4, 15);
    src.set(0, 0, 125);
    const grid = sample(projection.Runs.init(src).?, .{ .start = 0, .end = 17, .top = 0, .bottom = 9 });
    var total: f32 = 0;
    for (grid) |v| total += v;
    try std.testing.expectApproxEqAbs(@as(f32, 1.5 * input / (17.0 * 9.0)), total, 0.00001);
}

test "symbol inference rejects empty paper and preserves polarity and margins" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 18, 20, 230);
    defer src.deinit(a);
    try std.testing.expect(predict(src) == null);
    for (4..16) |i| {
        const row = src.rowMut(@intCast(i));
        @memset(row[8..10], 30);
        if (i == 9 or i == 10) @memset(row[3..15], 30);
    }
    for (0..2) |_| {
        const plus = predict(src).?;
        try std.testing.expectEqual(@as(u8, '+'), plus.byte);
        try std.testing.expect(plus.prob >= 0.999 and plus.prob <= 1);
        try std.testing.expect(plus.entropy >= 0 and plus.entropy <= 1);
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    for (4..16) |i| @memset(src.rowMut(@intCast(i))[3..15], 30);
    try std.testing.expect(predict(src) == null);
}

test "a symbol keeps the line alignment and resolves the complete model token" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "8", .ids = &.{1} },
        .{ .text = "#", .ids = &.{ 2, 3 } },
        .{ .text = "88", .ids = &.{ 2, 4 } },
    }, 5, .nfc, .kraken);
    defer codec.deinit(a);
    var src = try GrayImage.initFill(a, 18, 20, 230);
    defer src.deinit(a);
    for (0..12) |i| {
        const row = src.rowMut(@intCast(i + 4));
        @memset(row[6..8], 30);
        @memset(row[10..12], 30);
        if (i == 3 or i == 4 or i == 7 or i == 8) @memset(row[3..15], 30);
    }
    var bytes = "88".*;
    var tokens = [_]ctc.CharSpan{.{ .label = 1, .mapping = 0, .start_t = 4, .end_t = 6, .prob = 0.6 }};
    var before = ctc.DecodedSequence{ .text = bytes[0..1], .spans = &tokens, .confidence = 60, .entropy = 0.04 };
    const after = (try recognize(a, src, codec, before)).?;
    defer after.deinit(a);
    try std.testing.expectEqualStrings("#", after.text);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3 }, after.spans[0].ids(codec));
    try std.testing.expectEqual(tokens[0].start_t, after.spans[0].start_t);
    try std.testing.expectEqual(tokens[0].end_t, after.spans[0].end_t);
    try std.testing.expectEqualStrings("8", before.text);
    const digits = try Codec.initFromAlphabet(a, &.{"8"}, .nfc);
    defer digits.deinit(a);
    tokens[0].mapping = null;
    try std.testing.expect(try recognize(a, src, digits, before) == null);
    before.confidence = 100;
    try std.testing.expect(try recognize(a, src, codec, before) == null);
    before.confidence = 60;
    tokens[0].mapping = 2;
    before.text = &bytes;
    try std.testing.expect(try recognize(a, src, codec, before) == null);
}

test "narrow symbols retain their ink layout after removing crop margins" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 20, 20, 230);
    defer src.deinit(a);
    for (":/-") |mark| {
        @memset(src.pixels, 230);
        for (0..12) |i| {
            const row = src.rowMut(@intCast(4 + i));
            switch (mark) {
                ':' => if (i < 3 or i >= 9) @memset(row[8..11], 30),
                '-' => if (i >= 4 and i < 7) @memset(row[4..16], 30),
                '/' => @memset(row[6 + (11 - i) / 2 ..][0..2], 30),
                else => unreachable,
            }
        }
        for (0..2) |_| {
            try std.testing.expectEqual(mark, predict(src).?.byte);
            for (src.pixels) |*v| v.* = 255 - v.*;
        }
        switch (mark) {
            ':' => src.set(9, 9, 30),
            '-' => for (8..11) |j| src.set(12, @intCast(j), 230),
            '/' => @memset(src.rowMut(8)[6..13], 230),
            else => unreachable,
        }
        const runs = projection.Runs.init(src).?;
        try std.testing.expect(!supports(mark, runs, bounds(runs, 50).?));
        try std.testing.expect(predict(src) == null or predict(src).?.byte != mark);
    }
}

/// Keep the polarity of the parent line. Tight crops of heavy print
/// can have more ink than paper even when the full line does not.
fn withPolarity(src: GrayImage, dark: bool) ?projection.Runs {
    var runs = projection.Runs.init(src) orelse return null;
    if (runs.dark != dark) {
        runs.dark = dark;
        runs.paper = @intCast(runs.mid - runs.paper);
    }
    return runs;
}

/// Verify a candidate with a classifier trained jointly on compact
/// symbols and narrow marks, including Greek and Latin negatives.
pub fn embedded(src: GrayImage, dark: bool) ?Symbol {
    return agreement(src, dark, false);
}

// An adjacent matching glyph supplies independent evidence for the
// repeat. Both models still have to agree on both views of each mark.
pub fn star(src: GrayImage, dark: bool, repeated: bool) ?Symbol {
    const symbol = agreement(src, dark, repeated) orelse return null;
    return if (symbol.byte == '*') symbol else null;
}

fn agreement(src: GrayImage, dark: bool, repeated: bool) ?Symbol {
    const runs = withPolarity(src, dark) orelse return null;
    const outer = bounds(runs, 35) orelse return null;
    const inner = bounds(runs, 55) orelse return null;
    const check = agree(Inline, runs, outer, inner, 0.99) orelse return null;
    const specific = switch (check.byte) {
        ':', '/', '-' => blk: {
            const center = bounds(runs, 50) orelse return null;
            if (!supports(check.byte, runs, center)) return null;
            break :blk agree(Marks, runs, outer, inner, 0.99) orelse return null;
        },
        else => blk: {
            if (!compact(outer) or !compact(inner)) return null;
            break :blk agree(Print, runs, outer, inner, 0.99) orelse return null;
        },
    };
    if (specific.byte != check.byte or (!repeated and @max(specific.prob, check.prob) < 0.999)) return null;
    return if (specific.prob < check.prob) specific else check;
}

pub fn readGlyph(src: GrayImage, dark: bool, comptime model: enum { digit, numeric, letter, counter }, minimum: f32) ?Symbol {
    const runs = withPolarity(src, dark) orelse return null;
    const outer = bounds(runs, 35) orelse return null;
    const inner = bounds(runs, 55) orelse return null;
    return agree(switch (model) {
        .counter => Counters,
        .letter => Letters,
        .digit => Digits,
        .numeric => Field,
    }, runs, outer, inner, minimum);
}

test "an isolated numeral needs consistent ink across both digit models" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 12, 14, 240);
    defer src.deinit(a);
    for (2..12) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[5..7], 10);
        if (y == 3 or y == 4) row[4] = 10;
        if (y == 4) row[3] = 10;
    }
    for (0..2) |_| {
        try std.testing.expectEqual(@as(u8, '1'), predict(src).?.byte);
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    src.set(10, 5, 10);
    try std.testing.expect(predict(src) == null or predict(src).?.byte != '1');
}
