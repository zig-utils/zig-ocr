//! Superior CTC decoding engine:
//! - Fast Greedy CTC (Kraken-compatible best path + exact character spans + confidence)
//! - Exact Log-Space Prefix Beam Search (`beam_width > 1`) with exact per-character
//!   timestep span tracking (so word bounding boxes stay pixel-exact under beam search!)
//! - Frequency-weighted & case-aware Prefix-Trie Lexicon shallow fusion (including
//!   end-of-line final-word completion bonus!)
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
    /// Calibrated confidence 0..100 (mean per-character posterior probability).
    confidence: u8,
    /// Normalized frame Shannon entropy 0.0 (certain) .. 1.0 (uniform uncertainty).
    entropy: f32,

    pub fn deinit(self: DecodedSequence, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        allocator.free(self.spans);
    }
};

/// Compact frequency-weighted prefix lexicon for beam-search shallow fusion
/// (e.g., German surnames, given names, and place names in `nsdap-registry`).
/// Supports plain `word` lines or `word\tcount` TSV frequency lines.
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
            const line = std.mem.trim(u8, raw, " \t\r");
            if (line.len == 0 or line[0] == '#') continue;

            // Optional TSV frequency column: `word\tcount`
            var w_slice = line;
            var freq_weight: f32 = 1.0;
            if (std.mem.indexOfScalar(u8, line, '\t')) |tab| {
                w_slice = std.mem.trim(u8, line[0..tab], " ");
                const freq_str = std.mem.trim(u8, line[tab + 1 ..], " \t");
                if (std.fmt.parseFloat(f32, freq_str)) |freq| {
                    if (freq > 1.0 and std.math.isFinite(freq)) {
                        freq_weight = 1.0 + 0.15 * @log10(freq);
                    }
                } else |_| {}
            }
            if (w_slice.len == 0) continue;

            // Store exact form + lowercase ASCII/German-umlaut folded form for case-insensitive recall.
            try insertWord(allocator, &words, &prefixes, &owned, w_slice, freq_weight);
            const lower = try foldLowercase(allocator, w_slice);
            defer allocator.free(lower);
            if (!std.mem.eql(u8, lower, w_slice)) {
                try insertWord(allocator, &words, &prefixes, &owned, lower, freq_weight * 0.85);
            }
        }
        return .{ .words = words, .prefixes = prefixes, .owned_keys = try owned.toOwnedSlice(allocator) };
    }

    fn insertWord(
        allocator: std.mem.Allocator,
        words: *std.StringHashMap(f32),
        prefixes: *std.StringHashMap(void),
        owned: *std.ArrayList([]u8),
        w: []const u8,
        weight: f32,
    ) !void {
        if (words.getPtr(w)) |existing| {
            existing.* = @max(existing.*, weight);
            return;
        }
        const dup = try allocator.dupe(u8, w);
        try owned.append(allocator, dup);
        try words.put(dup, weight);
        var i: usize = 0;
        while (i < dup.len) {
            const step = std.unicode.utf8ByteSequenceLength(dup[i]) catch 1;
            i += @min(step, dup.len - i);
            try prefixes.put(dup[0..i], {});
        }
    }

    pub fn deinit(self: *Lexicon, allocator: std.mem.Allocator) void {
        self.words.deinit();
        self.prefixes.deinit();
        for (self.owned_keys) |k| allocator.free(k);
        allocator.free(self.owned_keys);
    }

    pub fn bonus(self: *const Lexicon, allocator: std.mem.Allocator, partial_word: []const u8, word_complete: bool) f32 {
        if (partial_word.len == 0) return 0.0;
        if (word_complete) {
            if (self.words.get(partial_word)) |w| return 2.5 * w;
            const low = foldLowercase(allocator, partial_word) catch return 0.0;
            defer allocator.free(low);
            if (self.words.get(low)) |w| return 2.2 * w;
            return 0.0;
        }
        // Only reward valid lexicon prefixes of length >= 2; never penalize OOV words!
        if (partial_word.len < 2) return 0.0;
        if (self.prefixes.contains(partial_word)) return 0.08;
        const low = foldLowercase(allocator, partial_word) catch return 0.0;
        defer allocator.free(low);
        if (self.prefixes.contains(low)) return 0.06;
        return 0.0;
    }
};

fn foldLowercase(allocator: std.mem.Allocator, s: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var i: usize = 0;
    while (i < s.len) {
        const b = s[i];
        if (b < 0x80) {
            try out.append(allocator, std.ascii.toLower(b));
            i += 1;
        } else if (i + 1 < s.len and b == 0xC3) {
            // Fold Latin-1 uppercase umlauts/diacritics (Ä->ä, Ö->ö, Ü->ü, etc.: 0x80..0x9E -> +0x20)
            const b2 = s[i + 1];
            try out.append(allocator, 0xC3);
            if (b2 >= 0x80 and b2 <= 0x9E and b2 != 0x97) {
                try out.append(allocator, b2 + 0x20);
            } else {
                try out.append(allocator, b2);
            }
            i += 2;
        } else {
            const step = std.unicode.utf8ByteSequenceLength(b) catch 1;
            const end = @min(s.len, i + step);
            try out.appendSlice(allocator, s[i..end]);
            i = end;
        }
    }
    return try out.toOwnedSlice(allocator);
}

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
    spans: []CharSpan,
    p_blank: f32,
    p_non_blank: f32,
    lm_score: f32,

    inline fn totalScore(self: Beam, lm_weight: f32) f32 {
        return logAddExp(self.p_blank, self.p_non_blank) + lm_weight * self.lm_score;
    }

    fn deinit(self: Beam, allocator: std.mem.Allocator) void {
        allocator.free(self.ids);
        allocator.free(self.spans);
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
        for (beams.items) |b| b.deinit(allocator);
        beams.deinit(allocator);
    }
    try beams.append(allocator, .{
        .ids = try allocator.alloc(u32, 0),
        .spans = try allocator.alloc(CharSpan, 0),
        .p_blank = 0.0,
        .p_non_blank = -std.math.inf(f32),
        .lm_score = 0.0,
    });

    const TopEntry = struct { c: u32, lp: f32 };
    const top_buf = try allocator.alloc(TopEntry, top_k);
    defer allocator.free(top_buf);

    for (0..seq_len) |t| {
        const row = log_probs[t * num_classes .. (t + 1) * num_classes];
        const t_u32: u32 = @intCast(t);

        // Fast blank-frame skip: when blank probability > 98.5% (empty margins / word gaps),
        // advance all beams with blank-only in O(B) instead of expanding low-prob punctuation noise!
        if (row[0] > -0.015) {
            for (beams.items) |*beam| {
                const p_total = logAddExp(beam.p_blank, beam.p_non_blank);
                beam.p_blank = p_total + row[0];
                beam.p_non_blank = -std.math.inf(f32);
            }
            continue;
        }

        // Select top_k classes at timestep t (always including blank=0), filtering sub-0.4% noise.
        var n_top: usize = 0;
        for (0..num_classes) |c| {
            const lp = row[c];
            if (c != 0 and lp < -5.5) continue;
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
        var has_blank = false;
        for (top_buf[0..n_top]) |e| if (e.c == 0) {
            has_blank = true;
            break;
        };
        if (!has_blank) {
            if (n_top < top_k) {
                top_buf[n_top] = .{ .c = 0, .lp = row[0] };
                n_top += 1;
            } else if (n_top > 0) {
                top_buf[n_top - 1] = .{ .c = 0, .lp = row[0] };
            }
        }

        var next_beams: std.ArrayList(Beam) = .empty;
        errdefer {
            for (next_beams.items) |b| b.deinit(allocator);
            next_beams.deinit(allocator);
        }

        for (beams.items) |beam| {
            const p_total = logAddExp(beam.p_blank, beam.p_non_blank);
            const last_id: u32 = if (beam.ids.len > 0) beam.ids[beam.ids.len - 1] else 0;

            for (top_buf[0..n_top]) |cand| {
                const cand_p = @exp(cand.lp);
                if (cand.c == 0) {
                    try mergeBeam(allocator, &next_beams, beam.ids, beam.spans, p_total + cand.lp, -std.math.inf(f32), beam.lm_score);
                } else if (cand.c == last_id) {
                    // Case A: repeat without intervening blank -> same prefix, extend end_t of last span
                    var same_spans = try allocator.dupe(CharSpan, beam.spans);
                    defer allocator.free(same_spans);
                    if (same_spans.len > 0) {
                        same_spans[same_spans.len - 1].end_t = t_u32;
                        same_spans[same_spans.len - 1].prob = @max(same_spans[same_spans.len - 1].prob, cand_p);
                    }
                    try mergeBeam(allocator, &next_beams, beam.ids, same_spans, -std.math.inf(f32), beam.p_non_blank + cand.lp, beam.lm_score);

                    // Case B: extend after blank -> new prefix with repeated char
                    if (beam.p_blank > -1e30) {
                        const ext = try appendId(allocator, beam.ids, cand.c);
                        defer allocator.free(ext);
                        const ext_sp = try appendSpan(allocator, beam.spans, .{ .label = cand.c, .start_t = t_u32, .end_t = t_u32, .prob = cand_p });
                        defer allocator.free(ext_sp);
                        const lm_b = try scoreLexiconExtension(allocator, opts.lexicon, codec, ext, cand.c);
                        try mergeBeam(allocator, &next_beams, ext, ext_sp, -std.math.inf(f32), beam.p_blank + cand.lp, beam.lm_score + lm_b);
                    }
                } else {
                    const ext = try appendId(allocator, beam.ids, cand.c);
                    defer allocator.free(ext);
                    const ext_sp = try appendSpan(allocator, beam.spans, .{ .label = cand.c, .start_t = t_u32, .end_t = t_u32, .prob = cand_p });
                    defer allocator.free(ext_sp);
                    const lm_b = try scoreLexiconExtension(allocator, opts.lexicon, codec, ext, cand.c);
                    try mergeBeam(allocator, &next_beams, ext, ext_sp, -std.math.inf(f32), p_total + cand.lp, beam.lm_score + lm_b);
                }
            }
        }

        const Ctx = struct { lm_w: f32 };
        std.mem.sort(Beam, next_beams.items, Ctx{ .lm_w = opts.lexicon_weight }, struct {
            fn gt(ctx: Ctx, a: Beam, b: Beam) bool {
                return a.totalScore(ctx.lm_w) > b.totalScore(ctx.lm_w);
            }
        }.gt);

        if (next_beams.items.len > beam_w) {
            for (next_beams.items[beam_w..]) |b| b.deinit(allocator);
            next_beams.shrinkRetainingCapacity(beam_w);
        }

        for (beams.items) |b| b.deinit(allocator);
        beams.deinit(allocator);
        beams = next_beams;
    }

    // Apply end-of-line complete-word lexicon bonus so the final word on the line
    // (or single-word surname crops!) receives full lexicon scoring!
    if (opts.lexicon) |lex| {
        for (beams.items) |*b| {
            const final_b = try scoreFinalWord(allocator, lex, codec, b.ids);
            b.lm_score += final_b;
        }
        const Ctx = struct { lm_w: f32 };
        std.mem.sort(Beam, beams.items, Ctx{ .lm_w = opts.lexicon_weight }, struct {
            fn gt(ctx: Ctx, a: Beam, b: Beam) bool {
                return a.totalScore(ctx.lm_w) > b.totalScore(ctx.lm_w);
            }
        }.gt);
    }

    const best = beams.items[0];
    const text = try codec.decode(allocator, best.ids, opts.norm_form);
    const spans = try allocator.dupe(CharSpan, best.spans);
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

fn appendSpan(allocator: std.mem.Allocator, spans: []const CharSpan, next_sp: CharSpan) ![]CharSpan {
    const out = try allocator.alloc(CharSpan, spans.len + 1);
    @memcpy(out[0..spans.len], spans);
    out[spans.len] = next_sp;
    return out;
}

fn mergeBeam(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(Beam),
    ids: []const u32,
    spans: []const CharSpan,
    p_b: f32,
    p_nb: f32,
    lm: f32,
) !void {
    const new_total = logAddExp(p_b, p_nb);
    for (list.items) |*existing| {
        if (std.mem.eql(u32, existing.ids, ids)) {
            const old_total = logAddExp(existing.p_blank, existing.p_non_blank);
            existing.p_blank = logAddExp(existing.p_blank, p_b);
            existing.p_non_blank = logAddExp(existing.p_non_blank, p_nb);
            if (new_total > old_total) {
                existing.lm_score = lm;
                if (existing.spans.len == spans.len) @memcpy(existing.spans, spans);
            }
            return;
        }
    }
    try list.append(allocator, .{
        .ids = try allocator.dupe(u32, ids),
        .spans = try allocator.dupe(CharSpan, spans),
        .p_blank = p_b,
        .p_non_blank = p_nb,
        .lm_score = lm,
    });
}

fn scoreLexiconExtension(allocator: std.mem.Allocator, lexicon: ?*const Lexicon, codec: Codec, ids: []const u32, added_id: u32) !f32 {
    const lex = lexicon orelse return 0.0;
    const is_space = added_id < codec.labels.len and std.mem.eql(u8, codec.labels[added_id], " ");
    // Mildly discourage leading or consecutive spaces under beam search.
    if (is_space) {
        if (ids.len <= 1) return -0.4;
        const prev_id = ids[ids.len - 2];
        if (prev_id < codec.labels.len and std.mem.eql(u8, codec.labels[prev_id], " ")) return -0.4;
    }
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
    return lex.bonus(allocator, word, is_space);
}

fn scoreFinalWord(allocator: std.mem.Allocator, lex: *const Lexicon, codec: Codec, ids: []const u32) !f32 {
    if (ids.len == 0) return 0.0;
    const last_id = ids[ids.len - 1];
    if (last_id < codec.labels.len and std.mem.eql(u8, codec.labels[last_id], " ")) return 0.0;
    var word_start = ids.len;
    while (word_start > 0) {
        const lid = ids[word_start - 1];
        if (lid < codec.labels.len and std.mem.eql(u8, codec.labels[lid], " ")) break;
        word_start -= 1;
    }
    if (word_start >= ids.len) return 0.0;
    const word = try codec.decode(allocator, ids[word_start..], .nfc);
    defer allocator.free(word);
    return lex.bonus(allocator, word, true);
}

fn computeConfidence(spans: []const CharSpan) u8 {
    if (spans.len == 0) return 0;
    var sum: f64 = 0.0;
    for (spans) |s| sum += s.prob;
    const mean = (sum / @as(f64, @floatFromInt(spans.len))) * 100.0;
    return @intFromFloat(std.math.clamp(@round(mean), 0.0, 100.0));
}

test "CTC greedy and lexicon prefix beam search decode with exact spans and final-word bonus" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromCorpus(a, &.{"abc"}, .nfc);
    defer codec.deinit(a);
    // Label 0 = blank, label 1 = 'a', label 2 = 'b', label 3 = 'c'.
    const T = 6;
    const C = 4;
    var logits: [C * T]f32 = @splat(-5.0);
    logits[1 * T + 0] = 5.0; // a at t=0..1
    logits[1 * T + 1] = 5.0;
    logits[0 * T + 2] = 5.0; // blank at t=2
    // Ambiguous between 'b' (2.0) and 'c' (1.9) at t=3..4 -> lexicon "ac" should win!
    logits[2 * T + 3] = 2.0;
    logits[3 * T + 3] = 1.9;
    logits[2 * T + 4] = 2.0;
    logits[3 * T + 4] = 1.9;
    logits[0 * T + 5] = 5.0;

    const g = try decode(a, &logits, C, T, codec, .{ .beam_width = 1 });
    defer g.deinit(a);
    try std.testing.expectEqualStrings("ab", g.text);

    var lex = try Lexicon.loadFromText(a, "ac\t500\n");
    defer lex.deinit(a);
    const b = try decode(a, &logits, C, T, codec, .{ .beam_width = 5, .lexicon = &lex, .lexicon_weight = 0.5 });
    defer b.deinit(a);
    try std.testing.expectEqualStrings("ac", b.text);
    // Exact timestep spans preserved in beam search!
    try std.testing.expectEqual(@as(usize, 2), b.spans.len);
    try std.testing.expectEqual(@as(u32, 0), b.spans[0].start_t);
    try std.testing.expectEqual(@as(u32, 1), b.spans[0].end_t);
    try std.testing.expectEqual(@as(u32, 3), b.spans[1].start_t);
    try std.testing.expectEqual(@as(u32, 4), b.spans[1].end_t);
}
