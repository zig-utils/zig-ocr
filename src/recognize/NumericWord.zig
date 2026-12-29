//! Measure an isolated run of figures with letter-shaped peaks. Require
//! fresh CTC readings of the whole field, preserving both neighbors.
const std = @import("std");
const ctc = @import("ctc.zig");
const Codec = @import("../model/codec.zig").Codec;
const GrayImage = @import("../image/Image.zig").GrayImage;
const projection = @import("projection.zig");
const FrameRange = @import("FrameRange.zig");
const max_height = @import("InkBox.zig").max_height;
const Word = @This();

src: GrayImage,
paper: u8,
left: u32,
right: u32,
height: u32,
first: usize,
end: usize,
layout: Layout,

const Layout = enum { separated, standalone, attached };

fn figure(c: u8) ?u8 {
    return switch (c) {
        'O', 'o' => '0',
        'I', 'l', 'i' => '1',
        else => null,
    };
}

fn ambiguous(text: []const u8) bool {
    if (text.len < 3) return false;
    var digits: usize = 0;
    var letters: usize = 0;
    var stops: usize = 0;
    for (text) |c| {
        if (std.ascii.isDigit(c)) {
            digits += 1;
        } else if (figure(c) != null) {
            letters += 1;
        } else if (c == '.' or c == ',' or c == '-') {
            stops += 1;
        } else return false;
    }
    if (letters == 0 or letters + digits < 3) return false;
    if (digits >= 2) return true;
    // Repeated ovals also occur in ordinary words. Require a digit,
    // a decimal separator, or a longer uniform run.
    return std.mem.indexOf(u8, text, "OO") != null and
        (digits != 0 or stops != 0 or std.mem.indexOf(u8, text, "OOO") != null or
            std.mem.indexOfScalar(u8, text, 'I') != null);
}

const Group = struct {
    first: projection.Bounds,
    second: ?projection.Bounds = null,
    right: u32,

    fn init(run: projection.Bounds) Group {
        return .{ .first = run, .right = run.end };
    }
};

// Use the upper quartile of the column-run heights so decimal points
// and fragments do not set the scale for word separation.
fn locate(grid: projection.Runs, index: usize, count: usize, height: *u32) ?Group {
    var runs = grid;
    var hist: [max_height + 1]usize = @splat(0);
    var total: usize = 0;
    while (runs.next()) |r| {
        hist[r.height()] += 1;
        total += 1;
    }
    if (total < 2) return null;
    var rank = 3 * (total - 1) / 4;
    for (hist, 0..) |n, h| {
        if (rank < n) {
            height.* = @intCast(h);
            break;
        }
        rank -= n;
    }
    if (height.* < 7) return null;
    runs.x = 0;
    var current = Group.init(runs.next().?);
    var found: ?Group = null;
    var i: usize = 0;
    while (runs.next()) |r| {
        if (3 * (r.start - current.right) > height.*) {
            if (i == index) found = current;
            i += 1;
            current = Group.init(r);
        } else {
            if (current.second == null) current.second = r;
            current.right = r.end;
        }
    }
    if (i == 0) return null;
    // An extra gap away from the word cannot change which group is
    // at either edge. Interior words need an unambiguous alignment.
    if (index + 1 == count) return current;
    if (index != 0 and i + 1 != count) return null;
    return found;
}

pub fn measure(src: GrayImage, codec: Codec, dec: ctc.DecodedSequence) ?Word {
    if (src.height < 7 or src.height > max_height or dec.text.len < 3 or
        std.mem.indexOfAny(u8, dec.text, "OoIli") == null) return null;
    const count = std.mem.countScalar(u8, dec.text, ' ') + 1;
    var words = std.mem.splitScalar(u8, dec.text, ' ');
    var index: usize = 0;
    while (words.next()) |text| : (index += 1) {
        if (!ambiguous(text)) continue;
        // Locate word boundaries by codec entries. The bytes before
        // the word need not occupy one span each.
        var first: usize = 0;
        var spaces: usize = 0;
        while (spaces < index) : (first += 1) {
            if (first >= dec.spans.len) return null;
            if (std.mem.eql(u8, dec.spans[first].text(codec), " ")) spaces += 1;
        }
        if (dec.spans.len - first < text.len) return null;
        const end = first + text.len;
        for (dec.spans[first..end], 0..) |span, i| {
            if (!std.mem.eql(u8, span.text(codec), text[i..][0..1])) return null;
        }
        if (end < dec.spans.len and !std.mem.eql(u8, dec.spans[end].text(codec), " ")) return null;
        var runs = projection.Runs.init(src) orelse return null;
        if (count == 1) {
            if (end != dec.spans.len or 3 * src.width < text.len * src.height or
                src.width > 2 * text.len * src.height) return null;
            if (runs.next() == null or runs.next() == null) return null;
            return .{
                .src = src,
                .paper = runs.paper,
                .left = 0,
                .right = src.width,
                .height = src.height,
                .first = 0,
                .end = end,
                .layout = .standalone,
            };
        }
        var h: u32 = 0;
        const group = locate(runs, index, count, &h) orelse continue;
        if (select(runs, group, h, text, first, .separated)) |word| return word;
    }
    return attached(src, codec, dec);
}

fn select(runs: projection.Runs, group: Group, h: u32, text: []const u8, first: usize, layout: Layout) ?Word {
    const second = group.second orelse return null;
    const width = group.right - group.first.start;
    if (3 * width < text.len * h or width > 2 * text.len * h) return null;
    // A bare leading shaft can be an identifier prefix. Keep its
    // original frames when the following figures have their own gap.
    const stem = group.first;
    const keep = text[0] == 'I' and 4 * (stem.end - stem.start) < stem.height() and
        2 * stem.height() >= h and second.start > stem.end;
    if (keep and !ambiguous(text[1..])) return null;
    return .{
        .src = runs.src,
        .layout = layout,
        .paper = runs.paper,
        .left = if (keep) second.start else stem.start,
        .right = group.right,
        .height = h,
        .first = first + @as(usize, @intFromBool(keep)),
        .end = first + text.len,
    };
}

// Within a single token there is no word gap to anchor the field.
// Count occupied column runs from the nearest unambiguous edge. For
// an interior field both edges must give exactly the same alignment.
fn alignRuns(grid: projection.Runs, offset: usize, length: usize, count: usize) ?Group {
    var runs = grid;
    var total: usize = 0;
    while (runs.next() != null) total += 1;
    if (total < length) return null;
    const start = if (offset + length == count) total - length else if (offset == 0 or total == count) offset else return null;
    runs = grid;
    for (0..start) |_| _ = runs.next();
    var group = Group.init(runs.next().?);
    for (1..length) |_| {
        const run = runs.next().?;
        if (group.second == null) group.second = run;
        group.right = run.end;
    }
    return group;
}

fn possible(c: u8) bool {
    return std.ascii.isDigit(c) or figure(c) != null;
}

fn attached(src: GrayImage, codec: Codec, dec: ctc.DecodedSequence) ?Word {
    const s = dec.text;
    if (s.len != dec.spans.len) return null;
    const count = s.len - std.mem.countScalar(u8, s, ' ');
    var end: usize = 0;
    while (end < s.len) {
        if (!possible(s[end])) {
            end += 1;
            continue;
        }
        const first = end;
        while (end < s.len and possible(s[end])) end += 1;
        if (end - first < 3) continue;
        if (end + 1 < s.len and (s[end] == '.' or s[end] == ',') and possible(s[end + 1])) {
            end += 1;
            while (end < s.len and possible(s[end])) end += 1;
        }
        if ((first == 0 or s[first - 1] == ' ') and (end == s.len or s[end] == ' ')) continue;
        const text = s[first..end];
        if (text.len < 4 or !ambiguous(text)) continue;
        var digits: usize = 0;
        for (text) |c| {
            if (std.ascii.isDigit(c)) digits += 1;
        }
        if (digits < 2) continue;
        for (dec.spans, s) |span, c| {
            if (!std.mem.eql(u8, span.text(codec), &.{c})) return null;
        }
        const grid = projection.Runs.init(src) orelse return null;
        const offset = first - std.mem.countScalar(u8, s[0..first], ' ');
        const group = alignRuns(grid, offset, text.len, count) orelse continue;
        if (select(grid, group, src.height, text, first, .attached)) |word| return word;
    }
    return null;
}

pub fn frames(self: Word, _: Codec, dec: ctc.DecodedSequence, steps: usize) ?FrameRange {
    const spans = dec.spans;
    const lo = if (self.first == 0) 0 else @as(usize, spans[self.first - 1].end_t) + 1;
    const hi = if (self.end == spans.len) steps else spans[self.end].start_t;
    if (hi > steps or lo >= hi) return null;
    for (spans[self.first..self.end]) |span| {
        if (span.start_t < lo or span.end_t >= hi) return null;
    }
    return .{ .start = lo, .end = hi };
}

pub fn sample(self: Word, a: std.mem.Allocator, wide: bool) !GrayImage {
    // A standalone field already includes its original margins. Keep
    // those and vary only the horizontal pitch of the line.
    if (self.layout == .standalone) {
        const ratio: u32 = if (wide) 15 else 14;
        return self.src.resizeLanczos3(a, (ratio * self.src.width + 10) / 20, self.src.height);
    }
    const crop = try self.src.crop(a, self.left, 0, self.right - self.left, self.src.height);
    defer crop.deinit(a);
    const side = if (self.layout == .attached) self.height / 6 else self.height / 5;
    const padded = try crop.pad(a, side, 0, side, 0, self.paper);
    if (self.layout == .attached and wide) return padded;
    defer padded.deinit(a);
    const pitch: u32 = if (wide or self.layout == .attached) 9 else 8;
    return padded.resizeLanczos3(a, (pitch * padded.width + 5) / 10, padded.height);
}

pub fn accepts(self: Word, codec: Codec, before: ctc.DecodedSequence, after: ctc.DecodedSequence, window: FrameRange, length: usize) bool {
    if (after.spans.len != before.spans.len or after.text.len != before.text.len) return false;
    var confidence: f32 = 0;
    var changed = false;
    for (before.spans, after.spans, 0..) |old, new, i| {
        const same = old.label == new.label and old.mapping == new.mapping;
        if (i < self.first) {
            if (!same or old.start_t != new.start_t or old.end_t != new.end_t) return false;
        } else if (i >= self.end) {
            if (!same or old.start_t < window.end or old.end_t < window.end or
                new.start_t < window.start + length or new.end_t < window.start + length or
                old.start_t - window.end != new.start_t - (window.start + length) or
                old.end_t - window.end != new.end_t - (window.start + length)) return false;
        } else {
            if (new.start_t < window.start or new.end_t >= window.start + length) return false;
            confidence += new.prob;
            const target = figure(old.text(codec)[0]) orelse {
                if (!same) return false;
                continue;
            };
            if (new.prob < 0.6 or !std.mem.eql(u8, new.text(codec), &.{target})) return false;
            changed = true;
        }
    }
    return changed and confidence >= 0.85 * @as(f32, @floatFromInt(self.end - self.first));
}

test "an interior field preserves the full surrounding codec entries and their timing" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "A", .ids = &.{ 1, 2 } },
        .{ .text = "B", .ids = &.{ 1, 3 } },
        .{ .text = " ", .ids = &.{4} },
        .{ .text = "2", .ids = &.{5} },
        .{ .text = "O", .ids = &.{ 6, 2 } },
        .{ .text = "0", .ids = &.{ 6, 3 } },
    }, 7, .nfc, .kraken);
    defer codec.deinit(a);
    var src = try GrayImage.initFill(a, 41, 14, 240);
    defer src.deinit(a);
    for (2..12) |y| {
        for ([_]u32{ 1, 12, 18, 24, 36 }) |x| @memset(src.rowMut(@intCast(y))[x..][0..4], 20);
    }
    var spans: [7]ctc.CharSpan = undefined;
    for (&spans, [_]u32{ 1, 4, 5, 6, 6, 4, 1 }, [_]u32{ 0, 2, 3, 4, 4, 2, 0 }, 0..) |*token, label, mapping, i| {
        const t: u32 = @intCast(2 * i);
        token.* = .{ .label = label, .mapping = mapping, .start_t = t, .end_t = t + 1, .prob = 0.98 };
    }
    var text = "A 2OO A".*;
    const before = ctc.DecodedSequence{ .text = &text, .spans = &spans, .confidence = 98, .entropy = 0.01 };
    var proposed = spans;
    proposed[3].mapping = 5;
    proposed[4].mapping = 5;
    for (proposed[5..]) |*span| {
        span.start_t += 3;
        span.end_t += 3;
    }
    var digits = "A 200 A".*;
    const after = ctc.DecodedSequence{ .text = &digits, .spans = &proposed, .confidence = 98, .entropy = 0.01 };
    for (0..2) |_| {
        const word = measure(src, codec, before).?;
        try std.testing.expectEqual(@as(u32, 12), word.left);
        try std.testing.expectEqual(@as(u32, 28), word.right);
        const window = word.frames(codec, before, 14).?;
        try std.testing.expectEqual(FrameRange{ .start = 4, .end = 10 }, window);
        try std.testing.expect(word.accepts(codec, before, after, window, 9));
        try std.testing.expect(!word.accepts(codec, before, after, window, 8));
        proposed[6].mapping = 1;
        try std.testing.expect(!word.accepts(codec, before, after, window, 9));
        proposed[6].mapping = 0;
        proposed[4].mapping = 4;
        try std.testing.expect(!word.accepts(codec, before, after, window, 9));
        proposed[4].mapping = 5;
        for (src.pixels) |*v| v.* = 255 - v.*;
    }
    @memset(src.rowMut(5)[28..36], 20);
    try std.testing.expect(measure(src, codec, before) == null);
}

test "a narrow prefix stays attached to the original frame grid" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "I", .ids = &.{1} },
        .{ .text = "O", .ids = &.{2} },
        .{ .text = "2", .ids = &.{3} },
        .{ .text = " ", .ids = &.{4} },
    }, 5, .nfc, .kraken);
    defer codec.deinit(a);
    var src = try GrayImage.initFill(a, 41, 14, 240);
    defer src.deinit(a);
    for (2..12) |y| {
        src.rowMut(@intCast(y))[1] = 20;
        for ([_]u32{ 5, 11, 17, 30 }) |x| @memset(src.rowMut(@intCast(y))[x..][0..4], 20);
    }
    var spans: [6]ctc.CharSpan = undefined;
    for (&spans, [_]u32{ 1, 2, 3, 3, 4, 3 }, 0..) |*token, label, i| {
        const t: u32 = @intCast(i);
        token.* = .{ .label = label, .mapping = label - 1, .start_t = t, .end_t = t, .prob = 0.98 };
    }
    var text = "IO22 2".*;
    const dec = ctc.DecodedSequence{ .text = &text, .spans = &spans, .confidence = 98, .entropy = 0.01 };
    const word = measure(src, codec, dec).?;
    try std.testing.expectEqual(@as(u32, 5), word.left);
    try std.testing.expectEqual(FrameRange{ .start = 1, .end = 4 }, word.frames(codec, dec, 6).?);
    const single = ctc.DecodedSequence{ .text = text[0..4], .spans = spans[0..4], .confidence = 98, .entropy = 0.01 };
    const field = measure(src, codec, single).?;
    try std.testing.expectEqual(FrameRange{ .start = 0, .end = 8 }, field.frames(codec, single, 8).?);
    const sample_image = try field.sample(a, false);
    defer sample_image.deinit(a);
    try std.testing.expectEqual(@as(u32, 29), sample_image.width);
    try std.testing.expect(!ambiguous("III."));
    try std.testing.expect(!ambiguous("oil"));
    try std.testing.expect(ambiguous("o.00"));
}

test "attached digits require a matching column grid between letters" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "A", .ids = &.{ 1, 2 } },
        .{ .text = "O", .ids = &.{ 1, 3 } },
        .{ .text = "5", .ids = &.{4} },
    }, 5, .nfc, .kraken);
    defer codec.deinit(a);
    var src = try GrayImage.initFill(a, 41, 12, 255);
    defer src.deinit(a);
    for (1..11) |y| {
        for ([_]u32{ 1, 8, 15, 22, 29, 36 }) |x| @memset(src.rowMut(@intCast(y))[x..][0..4], 0);
    }
    var spans: [6]ctc.CharSpan = undefined;
    for (&spans, [_]u32{ 0, 1, 2, 2, 2, 0 }, 0..) |*token, mapping, i| {
        const t: u32 = @intCast(i * 2);
        token.* = .{ .label = if (mapping == 2) 4 else 1, .mapping = mapping, .start_t = t, .end_t = t + 1, .prob = 0.98 };
    }
    var text = "AO555A".*;
    const dec = ctc.DecodedSequence{ .text = &text, .spans = &spans, .confidence = 98, .entropy = 0.01 };
    const word = measure(src, codec, dec).?;
    try std.testing.expectEqual(@as(u32, 8), word.left);
    try std.testing.expectEqual(@as(u32, 33), word.right);
    try std.testing.expectEqual(FrameRange{ .start = 2, .end = 10 }, word.frames(codec, dec, 12).?);
    @memset(src.rowMut(5)[5..8], 0);
    try std.testing.expect(measure(src, codec, dec) == null);
}
