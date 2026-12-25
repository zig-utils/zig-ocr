//! UTF-8 codepoint Levenshtein CER, WER, and exact-match evaluation metrics.
const std = @import("std");
const unicode = @import("unicode.zig");

pub const EvalPair = struct {
    expected: []const u8,
    predicted: []const u8,
};

pub const EvalSummary = struct {
    total: usize,
    exact_matches: usize,
    case_insensitive_matches: usize,
    total_char_errors: usize,
    total_char_length: usize,
    total_word_errors: usize,
    total_word_length: usize,
    cer: f64,
    wer: f64,
    exact_match_rate: f64,
    case_insensitive_rate: f64,
};

pub fn levenshtein(comptime T: type, allocator: std.mem.Allocator, left: []const T, right: []const T) !usize {
    const m = left.len;
    const n = right.len;
    if (m == 0) return n;
    if (n == 0) return m;

    var prev = try allocator.alloc(usize, n + 1);
    defer allocator.free(prev);
    var curr = try allocator.alloc(usize, n + 1);
    defer allocator.free(curr);

    for (0..n + 1) |j| prev[j] = j;

    for (0..m) |i| {
        curr[0] = i + 1;
        for (0..n) |j| {
            const eq = if (T == []const u8) std.mem.eql(u8, left[i], right[j]) else left[i] == right[j];
            const cost: usize = if (eq) 0 else 1;
            const del = prev[j + 1] + 1;
            const ins = curr[j] + 1;
            const sub = prev[j] + cost;
            curr[j + 1] = @min(@min(del, ins), sub);
        }
        std.mem.swap([]usize, &prev, &curr);
    }
    return prev[n];
}

fn decodeCodepointsNormalized(allocator: std.mem.Allocator, text: []const u8, lowercase: bool) ![]u21 {
    const norm = try unicode.normalize(allocator, text, .nfc);
    defer allocator.free(norm);

    var out: std.ArrayList(u21) = .empty;
    errdefer out.deinit(allocator);

    var prev_space = true;
    var i: usize = 0;
    while (i < norm.len) {
        const len = std.unicode.utf8ByteSequenceLength(norm[i]) catch {
            i += 1;
            continue;
        };
        if (i + len > norm.len) break;
        var cp = std.unicode.utf8Decode(norm[i .. i + len]) catch {
            i += 1;
            continue;
        };
        i += len;

        const is_ws = cp == ' ' or cp == '\t' or cp == '\n' or cp == '\r';
        if (is_ws) {
            if (!prev_space) {
                try out.append(allocator, ' ');
                prev_space = true;
            }
            continue;
        }
        prev_space = false;
        if (lowercase) cp = unicode.toLowerCodepoint(cp);
        try out.append(allocator, cp);
    }
    if (out.items.len > 0 and out.items[out.items.len - 1] == ' ') {
        _ = out.pop();
    }
    return try out.toOwnedSlice(allocator);
}

fn splitWords(allocator: std.mem.Allocator, text: []const u8) !struct { owned: []u8, words: [][]const u8 } {
    const owned = try unicode.normalize(allocator, text, .nfc);
    errdefer allocator.free(owned);
    var words: std.ArrayList([]const u8) = .empty;
    errdefer words.deinit(allocator);
    var it = std.mem.tokenizeAny(u8, owned, " \t\r\n");
    while (it.next()) |tok| {
        try words.append(allocator, tok);
    }
    return .{ .owned = owned, .words = try words.toOwnedSlice(allocator) };
}

pub fn evaluate(allocator: std.mem.Allocator, pairs: []const EvalPair) !EvalSummary {
    if (pairs.len == 0) {
        return .{
            .total = 0,
            .exact_matches = 0,
            .case_insensitive_matches = 0,
            .total_char_errors = 0,
            .total_char_length = 0,
            .total_word_errors = 0,
            .total_word_length = 0,
            .cer = 0,
            .wer = 0,
            .exact_match_rate = 0,
            .case_insensitive_rate = 0,
        };
    }

    var exact: usize = 0;
    var ci_exact: usize = 0;
    var char_err: usize = 0;
    var char_len: usize = 0;
    var word_err: usize = 0;
    var word_len: usize = 0;

    for (pairs) |pair| {
        const exp_cp = try decodeCodepointsNormalized(allocator, pair.expected, false);
        defer allocator.free(exp_cp);
        const pred_cp = try decodeCodepointsNormalized(allocator, pair.predicted, false);
        defer allocator.free(pred_cp);

        const ce = try levenshtein(u21, allocator, exp_cp, pred_cp);
        char_err += ce;
        char_len += @max(exp_cp.len, 1);
        if (ce == 0) exact += 1;

        const exp_ci = try decodeCodepointsNormalized(allocator, pair.expected, true);
        defer allocator.free(exp_ci);
        const pred_ci = try decodeCodepointsNormalized(allocator, pair.predicted, true);
        defer allocator.free(pred_ci);
        if (std.mem.eql(u21, exp_ci, pred_ci)) ci_exact += 1;

        const exp_w = try splitWords(allocator, pair.expected);
        defer allocator.free(exp_w.owned);
        defer allocator.free(exp_w.words);
        const pred_w = try splitWords(allocator, pair.predicted);
        defer allocator.free(pred_w.owned);
        defer allocator.free(pred_w.words);

        word_err += try levenshtein([]const u8, allocator, exp_w.words, pred_w.words);
        word_len += @max(exp_w.words.len, 1);
    }

    const total_f: f64 = @floatFromInt(pairs.len);
    return .{
        .total = pairs.len,
        .exact_matches = exact,
        .case_insensitive_matches = ci_exact,
        .total_char_errors = char_err,
        .total_char_length = char_len,
        .total_word_errors = word_err,
        .total_word_length = word_len,
        .cer = @as(f64, @floatFromInt(char_err)) / @as(f64, @floatFromInt(@max(char_len, 1))),
        .wer = @as(f64, @floatFromInt(word_err)) / @as(f64, @floatFromInt(@max(word_len, 1))),
        .exact_match_rate = @as(f64, @floatFromInt(exact)) / total_f,
        .case_insensitive_rate = @as(f64, @floatFromInt(ci_exact)) / total_f,
    };
}

test "eval computes exact CER, WER, and German umlaut normalization" {
    const a = std.testing.allocator;
    const summary = try evaluate(a, &.{
        .{ .expected = "Müller Hans", .predicted = "Mu\u{0308}ller Hans" },
        .{ .expected = "Zimmer Heinrich", .predicted = "zimmer heinrich" },
    });
    try std.testing.expectEqual(@as(usize, 2), summary.total);
    try std.testing.expectEqual(@as(usize, 1), summary.exact_matches);
    try std.testing.expectEqual(@as(usize, 2), summary.case_insensitive_matches);
    try std.testing.expectEqual(@as(usize, 2), summary.total_char_errors);
}
