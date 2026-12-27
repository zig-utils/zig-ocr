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
    var rows: std.ArrayList(usize) = .empty;
    defer rows.deinit(allocator);
    return distance(T, allocator, &rows, left, right);
}

fn distance(comptime T: type, allocator: std.mem.Allocator, rows: *std.ArrayList(usize), a: []const T, b: []const T) !usize {
    const left = if (a.len >= b.len) a else b;
    const right = if (a.len >= b.len) b else a;
    const m = left.len;
    const n = right.len;
    if (n == 0) return m;
    try rows.resize(allocator, 2 * (n + 1));
    var prev = rows.items[0 .. n + 1];
    var curr = rows.items[n + 1 ..];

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

fn decodeCodepointsNormalized(allocator: std.mem.Allocator, norm: []const u8) ![]u21 {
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
        const cp = std.unicode.utf8Decode(norm[i .. i + len]) catch {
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
        try out.append(allocator, cp);
    }
    if (out.items.len > 0 and out.items[out.items.len - 1] == ' ') {
        _ = out.pop();
    }
    return try out.toOwnedSlice(allocator);
}

fn splitWords(allocator: std.mem.Allocator, owned: []const u8) ![][]const u8 {
    var words: std.ArrayList([]const u8) = .empty;
    errdefer words.deinit(allocator);
    var it = std.mem.tokenizeAny(u8, owned, " \t\r\n");
    while (it.next()) |tok| {
        try words.append(allocator, tok);
    }
    return words.toOwnedSlice(allocator);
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

    var rows: std.ArrayList(usize) = .empty;
    defer rows.deinit(allocator);
    for (pairs) |pair| {
        const expected = try unicode.normalize(allocator, pair.expected, .nfc);
        defer allocator.free(expected);
        const predicted = try unicode.normalize(allocator, pair.predicted, .nfc);
        defer allocator.free(predicted);
        const exp_cp = try decodeCodepointsNormalized(allocator, expected);
        defer allocator.free(exp_cp);
        const pred_cp = try decodeCodepointsNormalized(allocator, predicted);
        defer allocator.free(pred_cp);

        const ce = try distance(u21, allocator, &rows, exp_cp, pred_cp);
        char_err += ce;
        char_len += exp_cp.len;
        if (ce == 0) exact += 1;

        if (exp_cp.len == pred_cp.len) {
            for (exp_cp, pred_cp) |x, y| {
                if (unicode.toLowerCodepoint(x) != unicode.toLowerCodepoint(y)) break;
            } else ci_exact += 1;
        }
        const exp_w = try splitWords(allocator, expected);
        defer allocator.free(exp_w);
        const pred_w = try splitWords(allocator, predicted);
        defer allocator.free(pred_w);
        word_err += try distance([]const u8, allocator, &rows, exp_w, pred_w);
        word_len += exp_w.len;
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

test "empty references and Polish case mappings" {
    const val = try evaluate(std.testing.allocator, &.{ .{ .expected = "Łódź", .predicted = "łódź" }, .{ .expected = "", .predicted = "" } });
    try std.testing.expectEqual(@as(f64, 0.25), val.cer);
    try std.testing.expectEqual(@as(f64, 1), val.wer);
    try std.testing.expectEqual(@as(usize, 2), val.case_insensitive_matches);
}
