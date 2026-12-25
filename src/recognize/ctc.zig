//! Superior CTC decoding engine:
//! - Fast Greedy CTC (Kraken-compatible best path + character spans + confidence)
//! - Exact Log-Space Prefix Beam Search (`beam_width > 1`)
//! - Optional Prefix-Trie Lexicon shallow fusion (`score = log P_ctc + alpha * lm + beta * word`)
//! - Calibrated per-character/line confidence (0..100) & normalized Shannon entropy (0..1)
const std = @import("std");
const Codec = @import("../model/codec.zig").Codec;
const unicode = @import("../unicode.zig");

pub const CharSpan = struct {
    label: u32,
    start_t: u32,
    end_t: u32,
    prob: f32,
};

pub const DecodedSequence = struct {
    text: []u8,
    spans: []CharSpan,
    /// Calibrated confidence 0..100 (geometric/arithmetic mean of per-char probs).
    confidence: u8,
    /// Normalized frame Shannon entropy 0.0 (certain) .. 1.0 (uniform uncertainty).
    entropy: f32,

    pub fn deinit(self: DecodedSequence, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        allocator.free(self.spans);
    }
};

/// Compact prefix lexicon for beam-search shallow fusion (e.g., German surnames,
/// given names, and place names in `nsdap-registry`).
pub const Lexicon = struct {
    words: std.StringHashMap(f32),
    prefixes: std.StringHashMap(void),
    owned_keys: [][]u8,

    pub fn loadFromText(allocator: std.mem.Allocator, content: []const u8) !Lexicon {
        var words = std.StringHashMap(f32).init(allocator);
        errdefer words.deinit();
        var prefixes = std.StringHashMap(void).init(allocator);
        errdefer prefixes.deinit();
        var owned: std.ArrayList([]u8) = .empty;
        errdefer {
            for (owned.items) |k| allocator.free(k);
            owned.deinit(allocator);
        }

        var lines = std.mem.splitScalar(u8, content, '\n');
        while (lines.next()) |raw| {
            const w = std.mem.trim(u8, raw, " \t\r");
            if (w.len == 0) continue;
            if (!words.contains(w)) {
                const dup = try allocator.dupe(u8, w);
                try owned.append(allocator, dup);
                try words.put(dup, 1.0);
                // Index every UTF-8 prefix slice of `dup` (borrows directly from `dup` — zero extra allocs!).
                var i: usize = 0;
                while (i < dup.len) {
                    const step = std.unicode.utf8ByteSequenceLength(dup[i]) catch 1;
                    i += @min(step, dup.len - i);
                    try prefixes.put(dup[0..i], {});
                }
            }
        }
        return .{ .words = words, .prefixes = prefixes, .owned_keys = try owned.toOwnedSlice(allocator) };
    }

    pub fn deinit(self: *Lexicon, allocator: std.mem.Allocator) void {
        self.words.deinit();
        self.prefixes.deinit();
        for (self.owned_keys) |k| allocator.free(k);
        allocator.free(self.owned_keys);
    }

    pub fn bonus(self: *const Lexicon, partial_word: []const u8, word_complete: bool) f32 {
        if (partial_word.len == 0) return 0.0;
        if (word_complete) {
            return if (self.words.contains(partial_word)) 1.5 else -0.35;
        }
        return if (self.prefixes.contains(partial_word)) 0.25 else -0.5;
    }
};

pub const DecodeOptions = struct {
    beam_width: u32 = 1,
    temperature: f32 = 1.0,
    lexicon: ?*const Lexicon = null,
    lexicon_weight: f32 = 0.35,
    norm_form: unicode.Form = .nfc,
};

inline fn logAddExp(a: f32, b: f32) f32 {
    if (a == -std.math.inf(f32)) return b;
    if (b == -std.math.inf(f32)) return a;
    const m = @max(a, b);
    return m + @log(@exp(a - m) + @exp(b - m));
}

/// Decode raw logits `[C, T]` (channel-major: `logits[c * T + t]`) into text,
/// character spans, calibrated confidence (0..100), and normalized entropy.
pub fn decode(
    allocator: std.mem.Allocator,
    logits: []const f32,
    num_classes: usize,
    seq_len: usize,
    codec: Codec,
    opts: DecodeOptions,
) !DecodedSequence {
    if (num_classes == 0 or seq_len == 0) {
        return .{
            .text = try allocator.dupe(u8, ""),
            .spans = try allocator.alloc(CharSpan, 0),
            .confidence = 0,
            .entropy = 1.0,
        };
    }

    // Compute temperature-scaled log-softmax & probs `[T, C]` + frame entropy.
    const log_probs = try allocator.alloc(f32, seq_len * num_classes);
    defer allocator.free(log_probs);
    const inv_temp = 1.0 / @max(0.05, opts.temperature);
    const max_ent = @log(@as(f32, @floatFromInt(@max(2, num_classes))));
    var ent_sum: f64 = 0.0;

    for (0..seq_len) |t| {
        var max_v: f32 = -std.math.inf(f32);
        for (0..num_classes) |c| {
            const v = logits[c * seq_len + t] * inv_temp;
            if (v > max_v) max_v = v;
        }
        var sum_e: f32 = 0.0;
        for (0..num_classes) |c| {
            sum_e += @exp(logits[c * seq_len + t] * inv_temp - max_v);
        }
        const lse = max_v + @log(sum_e);
        var frame_ent: f64 = 0.0;
        for (0..num_classes) |c| {
            const lp = logits[c * seq_len + t] * inv_temp - lse;
            log_probs[t * num_classes + c] = lp;
            const p = @exp(lp);
            if (p > 1e-8) frame_ent -= @as(f64, p) * @as(f64, lp);
        }
        ent_sum += frame_ent / @as(f64, max_ent);
    }
    const mean_entropy: f32 = @floatCast(std.math.clamp(ent_sum / @as(f64, @floatFromInt(seq_len)), 0.0, 1.0));

    if (opts.beam_width <= 1) {
        return decodeGreedy(allocator, log_probs, num_classes, seq_len, codec, mean_entropy, opts.norm_form);
    }
    return decodePrefixBeam(allocator, log_probs, num_classes, seq_len, codec, mean_entropy, opts);
}

fn decodeGreedy(
    allocator: std.mem.Allocator,
    log_probs: []const f32,
    num_classes: usize,
    seq_len: usize,
    codec: Codec,
    entropy: f32,
    norm_form: unicode.Form,
) !DecodedSequence {
    var spans: std.ArrayList(CharSpan) = .empty;
    errdefer spans.deinit(allocator);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(allocator);

    var prev_lbl: u32 = 0;
    var span_start: u32 = 0;
    var span_max_p: f32 = 0.0;

    for (0..seq_len) |t| {
        const row = log_probs[t * num_classes .. (t + 1) * num_classes];
        var best_c: u32 = 0;
        var best_lp: f32 = row[0];
        for (1..num_classes) |c| {
            if (row[c] > best_lp) {
                best_lp = row[c];
                best_c = @intCast(c);
            }
        }
        const p = @exp(best_lp);
        if (best_c == prev_lbl) {
            if (best_c != 0 and p > span_max_p) span_max_p = p;
        } else {
            if (prev_lbl != 0) {
                try spans.append(allocator, .{ .label = prev_lbl, .start_t = span_start, .end_t = @intCast(t - 1), .prob = span_max_p });
                try ids.append(allocator, prev_lbl);
            }
            prev_lbl = best_c;
            span_start = @intCast(t);
            span_max_p = p;
        }
    }
    if (prev_lbl != 0) {
        try spans.append(allocator, .{ .label = prev_lbl, .start_t = span_start, .end_t = @intCast(seq_len - 1), .prob = span_max_p });
        try ids.append(allocator, prev_lbl);
    }

    const text = try codec.decode(allocator, ids.items, norm_form);
    const conf = computeConfidence(spans.items);
    return .{
        .text = text,
        .spans = try spans.toOwnedSlice(allocator),
        .confidence = conf,
        .entropy = entropy,
    };
}

const Beam = struct {
    ids: []u32,
    p_blank: f32,
    p_non_blank: f32,
    lm_score: f32,
    prob_sum: f32,

    inline fn totalScore(self: Beam, lm_weight: f32) f32 {
        return logAddExp(self.p_blank, self.p_non_blank) + lm_weight * self.lm_score;
    }
};

fn decodePrefixBeam(
    allocator: std.mem.Allocator,
    log_probs: []const f32,
    num_classes: usize,
    seq_len: usize,
    codec: Codec,
    entropy: f32,
    opts: DecodeOptions,
) !DecodedSequence {
    const beam_w: usize = @min(@as(usize, opts.beam_width), 32);
    const top_k: usize = @min(num_classes, @max(beam_w * 2, 8));

    var beams: std.ArrayList(Beam) = .empty;
    defer {
        for (beams.items) |b| allocator.free(b.ids);
        beams.deinit(allocator);
    }
    try beams.append(allocator, .{
        .ids = try allocator.alloc(u32, 0),
        .p_blank = 0.0,
        .p_non_blank = -std.math.inf(f32),
        .lm_score = 0.0,
        .prob_sum = 0.0,
    });

    const TopEntry = struct { c: u32, lp: f32 };
    const top_buf = try allocator.alloc(TopEntry, top_k);
    defer allocator.free(top_buf);

    for (0..seq_len) |t| {
        const row = log_probs[t * num_classes .. (t + 1) * num_classes];

        // Select top_k classes at timestep t (always including blank=0).
        var n_top: usize = 0;
        for (0..num_classes) |c| {
            const lp = row[c];
            if (n_top < top_k) {
                top_buf[n_top] = .{ .c = @intCast(c), .lp = lp };
                n_top += 1;
            } else {
                var min_i: usize = 0;
                for (1..top_k) |i| {
                    if (top_buf[i].lp < top_buf[min_i].lp) min_i = i;
                }
                if (lp > top_buf[min_i].lp) top_buf[min_i] = .{ .c = @intCast(c), .lp = lp };
            }
        }
        // Ensure blank=0 is present.
        var has_blank = false;
        for (top_buf[0..n_top]) |e| if (e.c == 0) {
            has_blank = true;
            break;
        };
        if (!has_blank and n_top > 0) top_buf[n_top - 1] = .{ .c = 0, .lp = row[0] };

        var next_beams: std.ArrayList(Beam) = .empty;
        errdefer {
            for (next_beams.items) |b| allocator.free(b.ids);
            next_beams.deinit(allocator);
        }

        for (beams.items) |beam| {
            const p_total = logAddExp(beam.p_blank, beam.p_non_blank);
            const last_id: u32 = if (beam.ids.len > 0) beam.ids[beam.ids.len - 1] else 0;

            for (top_buf[0..n_top]) |cand| {
                if (cand.c == 0) {
                    try mergeBeam(allocator, &next_beams, beam.ids, p_total + cand.lp, -std.math.inf(f32), beam.lm_score, beam.prob_sum);
                } else if (cand.c == last_id) {
                    // Case A: repeat without intervening blank -> same prefix
                    try mergeBeam(allocator, &next_beams, beam.ids, -std.math.inf(f32), beam.p_non_blank + cand.lp, beam.lm_score, beam.prob_sum);
                    // Case B: extend after blank -> new prefix with repeated char
                    if (beam.p_blank > -1e30) {
                        const ext = try appendId(allocator, beam.ids, cand.c);
                        defer allocator.free(ext);
                        const lm_b = try scoreLexiconExtension(allocator, opts.lexicon, codec, ext, cand.c);
                        try mergeBeam(allocator, &next_beams, ext, -std.math.inf(f32), beam.p_blank + cand.lp, beam.lm_score + lm_b, beam.prob_sum + @exp(cand.lp));
                    }
                } else {
                    const ext = try appendId(allocator, beam.ids, cand.c);
                    defer allocator.free(ext);
                    const lm_b = try scoreLexiconExtension(allocator, opts.lexicon, codec, ext, cand.c);
                    try mergeBeam(allocator, &next_beams, ext, -std.math.inf(f32), p_total + cand.lp, beam.lm_score + lm_b, beam.prob_sum + @exp(cand.lp));
                }
            }
        }

        // Sort descending by total score and prune to beam_w.
        const Ctx = struct { lm_w: f32 };
        std.mem.sort(Beam, next_beams.items, Ctx{ .lm_w = opts.lexicon_weight }, struct {
            fn gt(ctx: Ctx, a: Beam, b: Beam) bool {
                return a.totalScore(ctx.lm_w) > b.totalScore(ctx.lm_w);
            }
        }.gt);

        if (next_beams.items.len > beam_w) {
            for (next_beams.items[beam_w..]) |b| allocator.free(b.ids);
            next_beams.shrinkRetainingCapacity(beam_w);
        }

        for (beams.items) |b| allocator.free(b.ids);
        beams.deinit(allocator);
        beams = next_beams;
    }

    const best = beams.items[0];
    const text = try codec.decode(allocator, best.ids, opts.norm_form);
    // Approximate uniform spans for beam-decoded characters (exact greedy spans used when beam_width==1).
    const spans = try allocator.alloc(CharSpan, best.ids.len);
    const mean_p: f32 = if (best.ids.len > 0) std.math.clamp(best.prob_sum / @as(f32, @floatFromInt(best.ids.len)), 0.0, 1.0) else 0.0;
    for (best.ids, 0..) |id, i| {
        const s_t: u32 = @intCast((i * seq_len) / @max(1, best.ids.len));
        const e_t: u32 = @intCast(@min(seq_len - 1, ((i + 1) * seq_len) / @max(1, best.ids.len)));
        spans[i] = .{ .label = id, .start_t = s_t, .end_t = e_t, .prob = mean_p };
    }
    return .{
        .text = text,
        .spans = spans,
        .confidence = computeConfidence(spans),
        .entropy = entropy,
    };
}

fn appendId(allocator: std.mem.Allocator, ids: []const u32, next_id: u32) ![]u32 {
    const out = try allocator.alloc(u32, ids.len + 1);
    @memcpy(out[0..ids.len], ids);
    out[ids.len] = next_id;
    return out;
}

fn mergeBeam(allocator: std.mem.Allocator, list: *std.ArrayList(Beam), ids: []const u32, p_b: f32, p_nb: f32, lm: f32, prob_sum: f32) !void {
    for (list.items) |*existing| {
        if (std.mem.eql(u32, existing.ids, ids)) {
            existing.p_blank = logAddExp(existing.p_blank, p_b);
            existing.p_non_blank = logAddExp(existing.p_non_blank, p_nb);
            existing.lm_score = @max(existing.lm_score, lm);
            existing.prob_sum = @max(existing.prob_sum, prob_sum);
            return;
        }
    }
    try list.append(allocator, .{
        .ids = try allocator.dupe(u32, ids),
        .p_blank = p_b,
        .p_non_blank = p_nb,
        .lm_score = lm,
        .prob_sum = prob_sum,
    });
}

fn scoreLexiconExtension(allocator: std.mem.Allocator, lexicon: ?*const Lexicon, codec: Codec, ids: []const u32, added_id: u32) !f32 {
    const lex = lexicon orelse return 0.0;
    const is_space = added_id < codec.labels.len and std.mem.eql(u8, codec.labels[added_id], " ");
    const end_idx = if (is_space and ids.len > 0) ids.len - 1 else ids.len;
    var word_start = end_idx;
    while (word_start > 0) {
        const lid = ids[word_start - 1];
        if (lid < codec.labels.len and std.mem.eql(u8, codec.labels[lid], " ")) break;
        word_start -= 1;
    }
    if (word_start >= end_idx) return 0.0;
    const word = try codec.decode(allocator, ids[word_start..end_idx], .nfc);
    defer allocator.free(word);
    return lex.bonus(word, is_space);
}

fn computeConfidence(spans: []const CharSpan) u8 {
    if (spans.len == 0) return 0;
    var sum: f64 = 0.0;
    for (spans) |s| sum += s.prob;
    const mean = (sum / @as(f64, @floatFromInt(spans.len))) * 100.0;
    return @intFromFloat(std.math.clamp(@round(mean), 0.0, 100.0));
}

test "CTC greedy and lexicon prefix beam search decode accurately" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromCorpus(a, &.{"ab"}, .nfc);
    defer codec.deinit(a);
    // Label 0 = blank, label 1 = 'a', label 2 = 'b'.
    // Sequence of 5 timesteps: a, a, blank, b, b -> "ab"
    const T = 5;
    const C = 3;
    var logits: [C * T]f32 = @splat(-5.0);
    logits[1 * T + 0] = 5.0; // a
    logits[1 * T + 1] = 5.0; // a
    logits[0 * T + 2] = 5.0; // blank
    logits[2 * T + 3] = 5.0; // b
    logits[2 * T + 4] = 5.0; // b

    const g = try decode(a, &logits, C, T, codec, .{ .beam_width = 1 });
    defer g.deinit(a);
    try std.testing.expectEqualStrings("ab", g.text);
    try std.testing.expect(g.confidence >= 95);
    try std.testing.expect(g.entropy < 0.1);

    var lex = try Lexicon.loadFromText(a, "ab\n");
    defer lex.deinit(a);
    const b = try decode(a, &logits, C, T, codec, .{ .beam_width = 5, .lexicon = &lex });
    defer b.deinit(a);
    try std.testing.expectEqualStrings("ab", b.text);
}
