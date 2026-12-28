//! Compare model readings on their shared source grid. Word indices
//! alone are unreliable when an alphabet cannot represent a passage.
const std = @import("std");
const Codec = @import("../model/codec.zig").Codec;
const WordBox = @import("../segment/types.zig").WordBox;
const Allocator = std.mem.Allocator;

pub const View = struct {
    words: []const WordBox,
    codec: Codec,
    confidence: u8,
};

fn samePosition(a: WordBox, b: WordBox) bool {
    const start = @max(a.bbox.x, b.bbox.x);
    const end = @min(a.bbox.x +| a.bbox.w, b.bbox.x +| b.bbox.w);
    // Require a strict majority of BOTH intervals. A merged word may
    // straddle several other boxes and should not replace them all.
    return 2 * @as(u64, end -| start) > @max(a.bbox.w, b.bbox.w);
}

pub const Result = union(enum) {
    shared,
    distinct,
    changed: []u8,
};

/// Copy a whole run only when its local confidence gain outweighs the
/// model's deficit on the full line and the usual seven-point margin.
/// Do not let the order of models change the baseline for later votes.
fn vote(base: View, other: View, aligned: []const ?WordBox, selected: []?WordBox) void {
    const deficit = base.confidence -| other.confidence;
    var i: usize = 0;
    while (i < aligned.len) {
        const first = i;
        var gain: usize = 0;
        while (i < aligned.len) : (i += 1) {
            const word = aligned[i] orelse break;
            if (word.conf < 84 or word.conf <= base.words[i].conf) break;
            gain += word.conf - base.words[i].conf;
        }
        if (gain >= 7 + deficit) {
            for (aligned[first..i], selected[first..i]) |candidate, *choice| {
                if (choice.* == null or candidate.?.conf > choice.*.?.conf) choice.* = candidate;
            }
        }
        i += 1;
    }
}

/// Keep the original separators, including repeated spaces and tabs.
/// Only a whole word whose reading agrees with the CTC projection may
/// be replaced. Tokens can themselves contain spaces.
fn assemble(a: Allocator, raw: []const u8, words: []const WordBox, selected: []const ?WordBox) !?[]u8 {
    var result: std.ArrayList(u8) = .empty;
    defer result.deinit(a);
    var offset: usize = 0;
    for (words, selected) |word, replacement| {
        const start = offset;
        while (!std.mem.startsWith(u8, raw[offset..], word.text)) : (offset += 1) {
            if (offset == raw.len or !std.ascii.isWhitespace(raw[offset])) return null;
        }
        try result.appendSlice(a, raw[start..offset]);
        try result.appendSlice(a, (replacement orelse word).text);
        offset += word.text.len;
    }
    if (std.mem.trim(u8, raw[offset..], " \t\r\n").len != 0) return null;
    try result.appendSlice(a, raw[offset..]);
    return try result.toOwnedSlice(a);
}

fn hasUnknownWord(tmp: Allocator, codec: Codec, words: []const WordBox) !bool {
    for (words) |word| {
        if (try codec.mostlyUnknown(tmp, word.text)) return true;
    }
    return false;
}

/// The caller owns the words and any changed raw text. Scratch storage
/// belongs to the line arena. A distinct alphabet rules out positional
/// spelling votes even if the original word wins the optical comparison.
pub fn combine(a: Allocator, tmp: Allocator, raw: []const u8, words: []WordBox, codec: Codec, confidence: u8, views: []const View) !Result {
    const base = View{ .words = words, .codec = codec, .confidence = confidence };
    const selected = try tmp.alloc(?WordBox, words.len);
    @memset(selected, null);
    const aligned = try tmp.alloc(?WordBox, words.len);
    var distinct = false;
    for (views) |view| {
        if (view.codec.labels.ptr == codec.labels.ptr) continue;
        // Even when no boxes align, positional votes between mutually
        // unsupported alphabets can corrupt the selected transcription.
        if (!try hasUnknownWord(tmp, codec, view.words) or
            !try hasUnknownWord(tmp, view.codec, words)) continue;
        distinct = true;
        @memset(aligned, null);
        for (words, aligned) |word, *candidate| {
            for (view.words) |other| {
                if (!samePosition(word, other) or std.mem.eql(u8, word.text, other.text)) continue;
                if (!try codec.mostlyUnknown(tmp, other.text) or
                    !try view.codec.mostlyUnknown(tmp, word.text)) continue;
                candidate.* = other;
                break;
            }
        }
        vote(base, view, aligned, selected);
    }
    if (!distinct) return .shared;
    for (selected) |choice| {
        if (choice != null) break;
    } else return .distinct;
    const text = try assemble(a, raw, words, selected) orelse return .distinct;
    errdefer a.free(text);
    for (words, selected) |*word, choice| {
        const chosen = choice orelse continue;
        const replacement = try a.dupe(u8, chosen.text);
        a.free(word.text);
        word.* = chosen;
        word.text = replacement;
    }
    return .{ .changed = text };
}

fn sample(text: []const u8, conf: u8, x: u32, width: u32) !WordBox {
    return .{
        .text = try std.testing.allocator.dupe(u8, text),
        .conf = conf,
        .line_idx = 3,
        .bbox = .{ .x = x, .y = 19, .w = width, .h = 20 },
    };
}

test "complementary codecs use aligned confidence runs and preserve original separators" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const latin = try Codec.initFromAlphabet(a, &.{ "a", "b", " " }, .nfc);
    defer latin.deinit(a);
    const greek = try Codec.initFromMappings(a, &.{
        .{ .text = "αβ", .ids = &.{ 1, 2 } },
        .{ .text = " ", .ids = &.{3} },
    }, 4, .nfc, .kraken);
    defer greek.deinit(a);
    var words = [_]WordBox{ try sample("ba", 98, 0, 20), try sample("ab", 82, 35, 31), try sample("ab", 86, 80, 22) };
    defer for (words) |word| word.deinit(a);
    // The first base word has no counterpart. Positional voting would
    // align the first Greek word to the wrong part of the image.
    const alt = [_]WordBox{ try sample("αβ", 91, 36, 30), try sample("αβ", 96, 82, 23) };
    defer for (alt) |word| word.deinit(a);
    const view = View{ .codec = greek, .words = &alt, .confidence = 80 };
    const raw = " ba  ab\tab ";
    const rejected = try combine(a, arena.allocator(), raw, &words, latin, 99, &.{view});
    try std.testing.expect(rejected == .distinct);
    const result = try combine(a, arena.allocator(), raw, &words, latin, 90, &.{view});
    defer a.free(result.changed);
    try std.testing.expectEqualStrings(" ba  αβ\tαβ ", result.changed);
    try std.testing.expectEqualStrings("ba", words[0].text);
    try std.testing.expectEqualStrings("αβ", words[1].text);
    try std.testing.expect(words[1].text.ptr != alt[0].text.ptr);
    try std.testing.expectEqual(alt[0].bbox, words[1].bbox);
    try std.testing.expectEqual(alt[1].conf, words[2].conf);
}

test "one merged or weak word cannot replace two readings" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const latin = try Codec.initFromAlphabet(a, &.{"a"}, .nfc);
    defer latin.deinit(a);
    const greek = try Codec.initFromAlphabet(a, &.{"α"}, .nfc);
    defer greek.deinit(a);
    var words = [_]WordBox{ try sample("a", 60, 0, 20), try sample("a", 50, 20, 20) };
    defer for (words) |word| word.deinit(a);
    var alt = [_]WordBox{try sample("α", 100, 0, 40)};
    defer alt[0].deinit(a);
    const view = View{ .codec = greek, .words = &alt, .confidence = 90 };
    const raw = "a a";
    const merged = try combine(a, arena.allocator(), raw, &words, latin, 84, &.{view});
    try std.testing.expect(merged == .distinct);
    alt[0].bbox.w = 20;
    alt[0].conf = 61;
    const weak = try combine(a, arena.allocator(), raw, &words, latin, 84, &.{view});
    try std.testing.expect(weak == .distinct);
    try std.testing.expectEqualStrings("a", words[0].text);
}
