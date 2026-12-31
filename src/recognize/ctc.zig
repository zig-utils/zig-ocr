//! Greedy CTC and log-space prefix beam search with optional lexicon scoring.
//! Beam ranking sums retained path probabilities. Character spans follow
//! the highest-probability retained alignment for the selected transcript.
const std = @import("std");
const Codec = @import("../model/codec.zig").Codec;
const unicode = @import("../unicode.zig");
const bidi = @import("../bidi.zig");
const gemm = @import("../tensor/gemm.zig");

pub const CharSpan = struct {
    /// First class for compatibility. Use ids() for the complete token.
    label: u32,
    mapping: ?u32 = null,
    start_t: u32,
    end_t: u32,
    /// Peak frame posterior, averaged over components for a multi-ID token.
    prob: f32,

    pub fn text(self: CharSpan, codec: Codec) []const u8 {
        if (self.mapping) |index| return codec.book.?.entries[index].text;
        return if (self.label < codec.labels.len) codec.labels[self.label] else "";
    }

    pub fn ids(self: *const CharSpan, codec: Codec) []const u32 {
        if (self.mapping) |index| return codec.book.?.entries[index].ids;
        return @as(*const [1]u32, @ptrCast(&self.label));
    }
};

pub const DecodedSequence = struct {
    text: []u8,
    spans: []CharSpan,
    /// Mean span score scaled to 0..100 and rounded.
    confidence: u8,
    /// Normalized frame Shannon entropy 0.0 (certain) .. 1.0 (uniform uncertainty).
    entropy: f32,

    pub fn deinit(self: DecodedSequence, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        allocator.free(self.spans);
    }
};

/// Compact frequency-weighted prefix + OCR-confusion-aware lexicon for CTC beam-search
/// shallow fusion and confusion-bounded post-recognition word reranking.
/// Supports plain `word` lines or `word\tcount` TSV frequency lines.
pub const Lexicon = struct {
    const end = std.math.maxInt(usize);
    pub const Entry = struct {
        word: []const u8,
        cps: []u21,
        weight: f32,
        next: usize = end,
    };

    words: std.StringHashMap(f32),
    prefixes: std.StringHashMap(void),
    rtl_suffixes: std.StringHashMap(void),
    lower_to_canon: std.StringHashMap([]const u8),
    entries: []Entry,
    heads: [45]usize,
    owned_keys: [][]u8,

    // Merge the eligible length lists in file order so tied rankings stay stable.
    const Candidates = struct {
        entries: []const Entry,
        current: [7]usize = @splat(end),
        fn next(it: *Candidates) ?usize {
            const slot = std.mem.indexOfMin(usize, &it.current);
            const i = it.current[slot];
            if (i == end) return null;
            it.current[slot] = it.entries[i].next;
            return i;
        }
    };

    fn candidates(self: *const Lexicon, a: usize, b: usize) Candidates {
        var it: Candidates = .{ .entries = self.entries };
        const lo = @max(a, b) - 3;
        const hi = @min(44, @min(a, b) + 3);
        if (lo <= hi) @memcpy(it.current[0 .. hi - lo + 1], self.heads[lo .. hi + 1]);
        return it;
    }

    pub fn loadFromText(allocator: std.mem.Allocator, content: []const u8) !Lexicon {
        var words = std.StringHashMap(f32).init(allocator);
        errdefer words.deinit();
        var prefixes = std.StringHashMap(void).init(allocator);
        errdefer prefixes.deinit();
        var suffixes = std.StringHashMap(void).init(allocator);
        errdefer suffixes.deinit();
        var lower_to_canon = std.StringHashMap([]const u8).init(allocator);
        errdefer lower_to_canon.deinit();
        var entries: std.ArrayList(Entry) = .empty;
        errdefer {
            for (entries.items) |e| allocator.free(e.cps);
            entries.deinit(allocator);
        }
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

            // Match tokenBonus before building *any* index, including RTL
            // suffixes and folded aliases. Equivalent keys share the maximum
            // frequency, just like repeated rows in the same spelling.
            const normalized = try normalizeQuery(allocator, w_slice);
            defer if (normalized) |owned_word| allocator.free(owned_word);
            w_slice = normalized orelse w_slice;

            _ = try insertWord(allocator, &words, &prefixes, &owned, w_slice, freq_weight);
        }

        // Index all literal spellings before deriving lowercase aliases.
        // Appending an alias can relocate owned.items, so access it by index.
        const literal_count = owned.items.len;
        for (0..literal_count) |idx| {
            const canon_word = owned.items[idx];
            const freq_weight = words.get(canon_word).?;
            const lower = try foldLowercase(allocator, canon_word);
            defer allocator.free(lower);
            const key = try insertWord(allocator, &words, &prefixes, &owned, lower, 0);
            const preferred = try lower_to_canon.getOrPut(key);
            // Retain file order for tied frequencies.
            if (!preferred.found_existing or freq_weight > words.get(preferred.value_ptr.*).?) preferred.value_ptr.* = canon_word;
            // A partial right-to-left word starts at its logical end.
            if (bidi.containsRtl(canon_word)) {
                var suffix = canon_word;
                while (suffix.len != 0) {
                    try suffixes.put(suffix, {});
                    suffix = suffix[std.unicode.utf8ByteSequenceLength(suffix[0]) catch unreachable ..];
                }
            }
            const cps = try utf8ToCodepoints(allocator, lower);
            if (cps.len >= 3 and cps.len <= 44) {
                errdefer allocator.free(cps);
                try entries.append(allocator, .{ .word = canon_word, .cps = cps, .weight = freq_weight });
            } else {
                allocator.free(cps);
            }
        }
        // The alias discount applies only when the dictionary did not
        // supply its own frequency for that literal lowercase spelling.
        for (owned.items[literal_count..]) |alias| {
            words.getPtr(alias).?.* = words.get(lower_to_canon.get(alias).?).? * 0.85;
        }
        var heads: [45]usize = @splat(end);
        var i = entries.items.len;
        while (i > 0) {
            i -= 1;
            const entry = &entries.items[i];
            entry.next = heads[entry.cps.len];
            heads[entry.cps.len] = i;
        }
        const keys = try owned.toOwnedSlice(allocator);
        errdefer {
            for (keys) |k| allocator.free(k);
            allocator.free(keys);
        }
        return .{
            .heads = heads,
            .words = words,
            .prefixes = prefixes,
            .rtl_suffixes = suffixes,
            .lower_to_canon = lower_to_canon,
            .entries = try entries.toOwnedSlice(allocator),
            .owned_keys = keys,
        };
    }

    fn insertWord(
        allocator: std.mem.Allocator,
        words: *std.StringHashMap(f32),
        prefixes: *std.StringHashMap(void),
        owned: *std.ArrayList([]u8),
        w: []const u8,
        weight: f32,
    ) ![]const u8 {
        if (words.getEntry(w)) |existing| {
            existing.value_ptr.* = @max(existing.value_ptr.*, weight);
            return existing.key_ptr.*;
        }
        try owned.ensureUnusedCapacity(allocator, 1);
        const dup = try allocator.dupe(u8, w);
        owned.appendAssumeCapacity(dup);
        try words.put(dup, weight);
        var i: usize = 0;
        while (i < dup.len) {
            const step = std.unicode.utf8ByteSequenceLength(dup[i]) catch 1;
            i += @min(step, dup.len - i);
            try prefixes.put(dup[0..i], {});
        }
        return dup;
    }

    pub fn deinit(self: *Lexicon, allocator: std.mem.Allocator) void {
        self.words.deinit();
        self.prefixes.deinit();
        self.rtl_suffixes.deinit();
        self.lower_to_canon.deinit();
        for (self.entries) |e| allocator.free(e.cps);
        allocator.free(self.entries);
        for (self.owned_keys) |k| allocator.free(k);
        allocator.free(self.owned_keys);
    }

    pub fn bonus(self: *const Lexicon, allocator: std.mem.Allocator, partial_word: []const u8, word_complete: bool) f32 {
        const normalized = normalizeQuery(allocator, partial_word) catch return 0;
        defer if (normalized) |owned| allocator.free(owned);
        return self.bonusNfc(normalized orelse partial_word, word_complete);
    }

    fn bonusNfc(self: *const Lexicon, partial_word: []const u8, word_complete: bool) f32 {
        if (partial_word.len == 0) return 0.0;
        var stack_buf: [128]u8 = undefined;
        if (word_complete) {
            if (self.words.get(partial_word)) |w| return 2.5 * w;
            if (foldLowercaseIntoBuf(&stack_buf, partial_word)) |low| {
                if (self.words.get(low)) |w| return 2.2 * w;
            }
            return 0.0;
        }
        // Only reward valid lexicon prefixes of length >= 2; never penalize OOV words!
        if (partial_word.len < 2) return 0.0;
        if (self.prefixes.contains(partial_word)) return 0.08;
        if (foldLowercaseIntoBuf(&stack_buf, partial_word)) |low| {
            if (self.prefixes.contains(low)) return 0.06;
        }
        return 0.0;
    }

    /// Count how many words in `text` match the lexicon (exact or case-folded).
    pub fn countExactHits(self: *const Lexicon, allocator: std.mem.Allocator, text: []const u8) u32 {
        var hits: u32 = 0;
        var it = std.mem.tokenizeScalar(u8, text, ' ');
        while (it.next()) |tok| {
            const clean = std.mem.trim(u8, tok, " .,:;-/|()");
            if (self.containsWord(allocator, clean) catch false) hits += 1;
        }
        return hits;
    }

    /// OCR visual-confusion-weighted fuzzy correction for a single decoded word.
    /// Returns an owned canonical lexicon word only when the match is tight, unambiguous,
    /// and visually plausible (never mangles numbers, short particles, or unrelated OOV words!).
    pub fn correctWord(self: *const Lexicon, allocator: std.mem.Allocator, raw_word: []const u8) !?[]u8 {
        if (self.entries.len == 0 or raw_word.len < 3) return null;
        if (self.words.contains(raw_word)) return null;

        const normalized = try normalizeQuery(allocator, raw_word);
        defer if (normalized) |owned| allocator.free(owned);
        if (normalized) |word| if (word.len < 3 or self.words.contains(word)) return null;
        var low_buf: [128]u8 = undefined;
        const lower = foldLowercaseIntoBuf(&low_buf, normalized orelse raw_word) orelse return null;
        if (self.lower_to_canon.get(lower)) |canon| {
            return try allocator.dupe(u8, canon);
        }
        if (self.words.contains(lower)) return null;

        const src_cps = try utf8ToCodepoints(allocator, lower);
        defer allocator.free(src_cps);
        if (src_cps.len < 3 or src_cps.len > 44) return null;

        // Guardrail: at least 60% of codepoints must be alphabetic (never touch membership numbers/dates!).
        var alpha_cnt: usize = 0;
        for (src_cps) |cp| {
            if ((cp >= 'a' and cp <= 'z') or (cp >= 0x00C0 and cp <= 0x024F)) alpha_cnt += 1;
        }
        if (alpha_cnt * 10 < src_cps.len * 6) return null;

        var best_idx: ?usize = null;
        var best_score: f32 = 1e9;
        var best_norm: f32 = 1e9;
        var second_score: f32 = 1e9;
        var second_weight: f32 = 1.0;

        var eligible = self.candidates(src_cps.len, src_cps.len);
        while (eligible.next()) |idx| {
            const entry = self.entries[idx];
            const d = ocrConfusionDistance(src_cps, entry.cps);
            const max_l: f32 = @floatFromInt(@max(src_cps.len, entry.cps.len));
            const norm = d / max_l;
            if (norm > 0.42) continue;
            const score = norm - 0.025 * (entry.weight - 1.0);
            if (score < best_score) {
                if (best_idx != null) {
                    second_score = best_score;
                    second_weight = self.entries[best_idx.?].weight;
                }
                best_score = score;
                best_norm = norm;
                best_idx = idx;
            } else if (score < second_score) {
                second_score = score;
                second_weight = entry.weight;
            }
        }

        const bi = best_idx orelse return null;
        const winner = self.entries[bi];
        const max_norm: f32 = if (src_cps.len <= 3) 0.34 else 0.36;
        if (best_norm > max_norm) return null;
        // Require a clear margin over 2nd-best candidate OR stronger frequency prior.
        const clear_margin = (second_score - best_score >= 0.03) or (winner.weight >= second_weight * 1.15);
        if (!clear_margin) return null;
        return try allocator.dupe(u8, winner.word);
    }

    /// Apply confusion-weighted lexicon correction to each whitespace-separated word of `text`.
    pub fn correctText(self: *const Lexicon, allocator: std.mem.Allocator, text: []const u8) ![]u8 {
        if (self.entries.len == 0 or text.len == 0) return allocator.dupe(u8, text);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        var it = std.mem.tokenizeScalar(u8, text, ' ');
        while (it.next()) |tok| {
            if (out.items.len > 0) try out.append(allocator, ' ');
            if (try self.correctWord(allocator, tok)) |fixed| {
                defer allocator.free(fixed);
                try out.appendSlice(allocator, fixed);
            } else {
                try out.appendSlice(allocator, tok);
            }
        }
        return try out.toOwnedSlice(allocator);
    }

    /// Two-view / two-model hybrid consensus match: given two OCR readings `word_a` and `word_b`
    /// for the SAME word position (e.g. `deu="Achonbach"` and `mc="Ackenbach"`), find a canonical
    /// lexicon entry whose combined OCR confusion distance to BOTH readings is tighter than either alone.
    pub fn matchHybridConsensus(self: *const Lexicon, allocator: std.mem.Allocator, word_a: []const u8, word_b: []const u8) !?[]u8 {
        if (self.entries.len == 0 or word_a.len < 3 or word_b.len < 3) return null;
        const norm_a = try normalizeQuery(allocator, word_a);
        defer if (norm_a) |owned| allocator.free(owned);
        const norm_b = try normalizeQuery(allocator, word_b);
        defer if (norm_b) |owned| allocator.free(owned);
        var low_a_buf: [128]u8 = undefined;
        var low_b_buf: [128]u8 = undefined;
        const low_a = foldLowercaseIntoBuf(&low_a_buf, norm_a orelse word_a) orelse return null;
        const low_b = foldLowercaseIntoBuf(&low_b_buf, norm_b orelse word_b) orelse return null;
        if (std.mem.eql(u8, low_a, low_b)) return null;

        const cps_a = try utf8ToCodepoints(allocator, low_a);
        defer allocator.free(cps_a);
        const cps_b = try utf8ToCodepoints(allocator, low_b);
        defer allocator.free(cps_b);
        if (cps_a.len < 3 or cps_b.len < 3 or cps_a.len > 44 or cps_b.len > 44) return null;

        var best_idx: ?usize = null;
        var best_score: f32 = 1e9;
        var second_score: f32 = 1e9;
        var best_avg: f32 = 1e9;

        var eligible = self.candidates(cps_a.len, cps_b.len);
        while (eligible.next()) |idx| {
            const entry = self.entries[idx];
            const da = ocrConfusionDistance(cps_a, entry.cps) / @as(f32, @floatFromInt(@max(cps_a.len, entry.cps.len)));
            const db = ocrConfusionDistance(cps_b, entry.cps) / @as(f32, @floatFromInt(@max(cps_b.len, entry.cps.len)));
            if (da > 0.45 or db > 0.45) continue;
            const avg = 0.5 * (da + db);
            var hybrid_bonus: f32 = 0.0;
            if (cps_a.len == entry.cps.len and cps_b.len == entry.cps.len) {
                var all_covered = true;
                for (entry.cps, 0..) |ec, ci| {
                    if (ec != cps_a[ci] and ec != cps_b[ci]) {
                        all_covered = false;
                        break;
                    }
                }
                if (all_covered) hybrid_bonus = 0.14;
            }
            const score = avg - hybrid_bonus - 0.02 * (entry.weight - 1.0);
            if (score < best_score) {
                if (best_idx != null) second_score = best_score;
                best_score = score;
                best_avg = avg;
                best_idx = idx;
            } else if (score < second_score) {
                second_score = score;
            }
        }

        const bi = best_idx orelse return null;
        if (best_avg > 0.30) return null;
        if (second_score - best_score < 0.025) return null;
        return try allocator.dupe(u8, self.entries[bi].word);
    }

    pub fn hasExactWord(self: *const Lexicon, word: []const u8) bool {
        // This API has no scratch allocator. Keep normal queries local
        // and avoid mutating the shared dictionary arena on long inputs.
        var bytes: [2048]u8 = undefined;
        var scratch = std.heap.FixedBufferAllocator.init(&bytes);
        return self.containsWord(scratch.allocator(), word) catch
            self.containsWord(std.heap.page_allocator, word) catch false;
    }

    fn containsWord(self: *const Lexicon, a: std.mem.Allocator, word: []const u8) !bool {
        if (word.len < 2) return false;
        if (self.words.contains(word)) return true;
        const normalized = try normalizeQuery(a, word);
        defer if (normalized) |owned| a.free(owned);
        const key = normalized orelse word;
        if (normalized != null and self.words.contains(key)) return true;
        var buf: [128]u8 = undefined;
        const lower = foldLowercaseIntoBuf(&buf, key) orelse return false;
        return self.words.contains(lower);
    }
};

fn utf8ToCodepoints(allocator: std.mem.Allocator, s: []const u8) ![]u21 {
    var out: std.ArrayList(u21) = .empty;
    errdefer out.deinit(allocator);
    var i: usize = 0;
    while (i < s.len) {
        const step = std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
        const end = @min(s.len, i + step);
        const cp = std.unicode.utf8Decode(s[i..end]) catch @as(u21, s[i]);
        try out.append(allocator, cp);
        i = end;
    }
    return try out.toOwnedSlice(allocator);
}

fn isVisualConfusionPair(a: u21, b: u21) bool {
    const x = @min(a, b);
    const y = @max(a, b);
    const pairs = [_][2]u21{
        .{ 'a', 'e' }, .{ 'a', 'o' }, .{ 'a', 'r' }, .{ 'a', 'u' }, .{ 'a', 'z' }, .{ 'a', 0x00E4 }, // ä
        .{ 'b', 'd' },    .{ 'b', 'h' }, .{ 'b', 'l' }, .{ 'b', 'z' }, .{ 'b', 0x00DF }, // ß
        .{ 'c', 'e' },    .{ 'c', 'f' }, .{ 'c', 'k' }, .{ 'c', 'o' }, .{ 'd', 'l' },
        .{ 'd', 'o' },    .{ 'd', 't' }, .{ 'e', 'g' }, .{ 'e', 'o' }, .{ 'e', 's' },
        .{ 'e', 0x00E4 }, .{ 'f', 'h' }, .{ 'f', 'p' }, .{ 'f', 't' }, .{ '7', 'f' },
        .{ 'g', 'q' },    .{ 'g', 'y' }, .{ 'h', 'k' }, .{ 'h', 'l' }, .{ 'h', 'm' },
        .{ 'h', 'n' },    .{ 'h', 'r' }, .{ 'h', 'w' },
        .{ '1', 'i' },    .{ 'i', 'l' }, .{ 'i', 'r' }, .{ 'i', 't' }, .{ 'i', 0x0131 }, // dotless ı
        .{ '1', 'l' },    .{ 'l', 't' }, .{ 'm', 'n' }, .{ 'm', 'p' }, .{ 'm', 'r' },
        .{ 'm', 's' },    .{ 'm', 'u' }, .{ 'n', 'p' }, .{ 'n', 'r' }, .{ 'n', 'u' },
        .{ 'n', 0x00E4 },
        .{ 'o', 0x00F6 }, // ö
        .{ 'r', 't' },
        .{ 'r', 'v' },
        .{ 'u', 0x00FC }, // ü
        .{ 'v', 'z' },
        .{ '2', 'z' }, .{ 's', 'z' }, .{ 'z', 0x00AE }, // ®
    };
    for (pairs) |pr| {
        if (pr[0] == x and pr[1] == y) return true;
    }
    return false;
}

fn isVisualStrokeSplit(c1: u21, c2: u21, single: u21) bool {
    return switch (single) {
        'm' => (c1 == 'r' and c2 == 'n') or (c1 == 'n' and c2 == 'm') or (c1 == 'm' and c2 == 'n') or
            (c1 == 'i' and c2 == 'n') or (c1 == 'i' and c2 == 'm') or (c1 == 'n' and c2 == 'n') or
            (c1 == 'r' and c2 == 'm') or (c1 == 'm' and c2 == 'a') or (c1 == 'i' and c2 == 'i') or
            (c1 == 'd' and c2 == 'm'),
        'h' => (c1 == 'l' and c2 == 'i') or (c1 == 'l' and c2 == 'l') or (c1 == 'i' and c2 == 'i') or
            (c1 == 'i' and c2 == 'h') or (c1 == 'h' and c2 == 'i'),
        'c' => (c1 == 'i' and c2 == 'c'),
        'n' => (c1 == 'i' and c2 == 'i') or (c1 == 'r' and c2 == 'i'),
        'u' => (c1 == 'i' and c2 == 'i'),
        'w' => (c1 == 'v' and c2 == 'v') or (c1 == 'u' and c2 == 'u'),
        'd' => (c1 == 'c' and c2 == 'l'),
        else => false,
    };
}

/// Stack-allocated OCR visual-confusion weighted Damerau-Levenshtein + 2:1 stroke-merge distance.
pub fn ocrConfusionDistance(src: []const u21, dst: []const u21) f32 {
    const m = @min(src.len, 47);
    const n = @min(dst.len, 47);
    var dp: [48][48]f32 = undefined;
    dp[0][0] = 0.0;
    for (1..m + 1) |i| dp[i][0] = @as(f32, @floatFromInt(i)) * 0.85;
    for (1..n + 1) |j| dp[0][j] = @as(f32, @floatFromInt(j)) * 0.85;

    for (1..m + 1) |i| {
        const a = src[i - 1];
        for (1..n + 1) |j| {
            const b = dst[j - 1];
            const sub_cost: f32 = if (a == b) 0.0 else if (isVisualConfusionPair(a, b)) 0.32 else 1.0;
            const del_cost: f32 = if (i >= 2 and src[i - 2] == a) 0.38 else 0.85;
            const ins_cost: f32 = if (j >= 2 and dst[j - 2] == b) 0.38 else 0.85;

            var best = @min(dp[i - 1][j - 1] + sub_cost, @min(dp[i - 1][j] + del_cost, dp[i][j - 1] + ins_cost));
            // 2-to-1 stroke merge (e.g. "rn" / "ll" -> "m" / "h")
            if (i >= 2 and isVisualStrokeSplit(src[i - 2], a, b)) {
                best = @min(best, dp[i - 2][j - 1] + 0.35);
            }
            // 1-to-2 stroke split (e.g. "m" -> "mm" / "rn")
            if (j >= 2 and isVisualStrokeSplit(dst[j - 2], b, a)) {
                best = @min(best, dp[i - 1][j - 2] + 0.35);
            }
            // Adjacent transposition
            if (i >= 2 and j >= 2 and src[i - 2] == b and dst[j - 2] == a) {
                best = @min(best, dp[i - 2][j - 2] + 0.55);
            }
            dp[i][j] = best;
        }
    }
    return dp[m][n];
}

fn foldLowercaseIntoBuf(buf: []u8, s: []const u8) ?[]const u8 {
    var out_i: usize = 0;
    var i: usize = 0;
    while (i < s.len) {
        const b = s[i];
        if (b < 0x80) {
            if (out_i >= buf.len) return null;
            buf[out_i] = std.ascii.toLower(b);
            out_i += 1;
            i += 1;
        } else if (i + 1 < s.len and b == 0xC3) {
            if (out_i + 2 > buf.len) return null;
            const b2 = s[i + 1];
            buf[out_i] = 0xC3;
            buf[out_i + 1] = if (b2 >= 0x80 and b2 <= 0x9E and b2 != 0x97) b2 + 0x20 else b2;
            out_i += 2;
            i += 2;
        } else {
            const step = std.unicode.utf8ByteSequenceLength(b) catch 1;
            const end = @min(s.len, i + step);
            const n = end - i;
            if (out_i + n > buf.len) return null;
            @memcpy(buf[out_i .. out_i + n], s[i..end]);
            out_i += n;
            i = end;
        }
    }
    return buf[0..out_i];
}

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

// Write log probabilities in place and probabilities to a second row.
// A large codebook can contain thousands of probabilities below a single
// float32 ulp at the winning class. Keep their mass in both sums.
fn normalizeFrame(row: []f32, probs: []f32, max_v: f32, inv_temp: f32) !f64 {
    if (!std.math.isFinite(max_v)) return error.InvalidLogits;
    // Subtract before scaling. Multiplying a large shared offset by the
    // inverse temperature can round distinct logits to the same value.
    const VL = gemm.VecLen;
    const Vec = gemm.Vec;
    const mv: Vec = @splat(max_v);
    const scale: Vec = @splat(inv_temp);
    var sums: @Vector(VL, f64) = @splat(0);
    var i: usize = 0;
    while (i + VL <= row.len) : (i += VL) {
        const centered = (@as(Vec, row[i..][0..VL].*) - mv) * scale;
        row[i..][0..VL].* = centered;
        const e = gemm.fastExpVec(centered);
        probs[i..][0..VL].* = e;
        sums += @floatCast(e);
    }
    var sum = @reduce(.Add, sums);
    while (i < row.len) : (i += 1) {
        row[i] = (row[i] - max_v) * inv_temp;
        probs[i] = @exp(row[i]);
        sum += probs[i];
    }
    const log_sum: f32 = @floatCast(@log(sum));
    const inv_sum: f32 = @floatCast(1.0 / sum);
    var entropy: f64 = 0;
    for (row, probs) |*lp, *p| {
        lp.* -= log_sum;
        p.* *= inv_sum;
        if (p.* > 0) entropy -= @as(f64, p.*) * lp.*;
    }
    return entropy;
}

/// Decode raw logits `[C, T]` (channel-major: `logits[c * T + t]`) into text,
/// character spans, calibrated confidence (0..100), and normalized entropy.
/// Negative infinity masks individual classes. Each frame needs at least
/// one finite logit. NaN, positive infinity and short buffers are invalid.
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

    if (num_classes != codec.numClasses()) return error.InvalidCodec;
    if (num_classes > logits.len / seq_len or seq_len - 1 > std.math.maxInt(u32) or
        !std.math.isFinite(opts.temperature)) return error.InvalidLogits;
    const inv_temp = 1.0 / @max(0.05, opts.temperature);
    const max_ent = @log(@as(f32, @floatFromInt(@max(2, num_classes))));

    // Zero-allocation streaming single-pass greedy CTC decoder (halves exp calls via SIMD fastExpVec
    // and avoids allocating the entire `[T, C]` log_probs matrix!).
    if (opts.beam_width <= 1) {
        var row_stack: [256]f32 = undefined;
        const row_heap = if (num_classes > row_stack.len) try allocator.alloc(f32, num_classes) else null;
        defer if (row_heap) |rh| allocator.free(rh);
        const row = if (row_heap) |rh| rh else row_stack[0..num_classes];

        var exp_stack: [256]f32 = undefined;
        const exp_heap = if (num_classes > exp_stack.len) try allocator.alloc(f32, num_classes) else null;
        defer if (exp_heap) |eh| allocator.free(eh);
        const exps = if (exp_heap) |eh| eh else exp_stack[0..num_classes];

        var spans: std.ArrayList(CharSpan) = .empty;
        defer spans.deinit(allocator);
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(allocator);

        var prev_lbl: u32 = 0;
        var span_start: u32 = 0;
        var span_max_p: f32 = 0.0;
        var ent_sum: f64 = 0.0;

        for (0..seq_len) |t| {
            var best_c: u32 = 0;
            var max_v: f32 = -std.math.inf(f32);
            for (0..num_classes) |c| {
                const v = logits[c * seq_len + t];
                if (!(v < std.math.inf(f32))) return error.InvalidLogits;
                row[c] = v;
                // Keep the physical head distribution for confidence, but
                // choose a label only from classes the model can emit.
                max_v = @max(max_v, v);
                if (v > row[best_c] and (codec.book == null or codec.book.?.used[c])) best_c = @intCast(c);
            }
            ent_sum += (try normalizeFrame(row, exps, max_v, inv_temp)) / max_ent;
            const best_p = exps[best_c];
            if (best_c == prev_lbl) {
                if (best_c != 0 and best_p > span_max_p) span_max_p = best_p;
            } else {
                if (prev_lbl != 0) {
                    try spans.append(allocator, .{ .label = prev_lbl, .start_t = span_start, .end_t = @intCast(t - 1), .prob = span_max_p });
                    try ids.append(allocator, prev_lbl);
                }
                prev_lbl = best_c;
                span_start = @intCast(t);
                span_max_p = best_p;
            }
        }
        if (prev_lbl != 0) {
            try spans.append(allocator, .{ .label = prev_lbl, .start_t = span_start, .end_t = @intCast(seq_len - 1), .prob = span_max_p });
            try ids.append(allocator, prev_lbl);
        }
        const mean_entropy: f32 = @floatCast(std.math.clamp(ent_sum / @as(f64, @floatFromInt(seq_len)), 0.0, 1.0));
        return finish(allocator, codec, ids.items, spans.items, opts.norm_form, mean_entropy);
    }

    return decodePrefixBeam(allocator, logits, num_classes, seq_len, codec, inv_temp, max_ent, opts);
}

// Prefix probability sums paths, but an alignment must follow a single
// path. Keep one predecessor per ending state for each surviving prefix.
const Parent = packed struct(u8) {
    index: u7 = 0,
    blank: bool = false,
};

const Trace = struct {
    blank: Parent = .{},
    label: Parent = .{},
    repeated: bool = false,
    prob: f32 = 0,
};

const Beam = struct {
    ids: []u32,
    best_blank: f32 = -std.math.inf(f32),
    best_label: f32 = -std.math.inf(f32),
    trace: Trace = .{},
    // Unique extensions borrow parent IDs and codec states until pruning.
    pending_id: ?u32 = null,
    p_blank: f32,
    p_non_blank: f32,
    lm_score: f32,
    states: []const u32 = &.{0},

    inline fn totalScore(self: Beam, lm_weight: f32) f32 {
        return logAddExp(self.p_blank, self.p_non_blank) + lm_weight * self.lm_score;
    }
};

const max_beam_width = 32;
const RankedBeam = struct { index: usize, score: f32 };

/// Rank each merged prefix once. Keep only the strongest indices, leaving
/// the candidate histories in place. Equal scores retain insertion order.
fn selectBeams(candidates: []const Beam, lm_weight: f32, buf: []RankedBeam) []const RankedBeam {
    var n: usize = 0;
    for (candidates, 0..) |candidate, index| {
        const score = candidate.totalScore(lm_weight);
        if (n == buf.len and score <= buf[n - 1].score) continue;
        var pos = @min(n, buf.len - 1);
        while (pos > 0 and score > buf[pos - 1].score) : (pos -= 1) {
            buf[pos] = buf[pos - 1];
        }
        buf[pos] = .{ .index = index, .score = score };
        n = @min(n + 1, buf.len);
    }
    return buf[0..n];
}

// An extension P + c is unique among extensions: removing its last
// class recovers P. It can only collide with a blank or repeat from
// an already live prefix P + c. Link these pairs once per frame.
const PrefixIndex = struct {
    first: [max_beam_width]?usize = @splat(null),
    next: [max_beam_width]?usize = @splat(null),
    slots: [max_beam_width]?usize = @splat(null),

    fn init(beams: []const Beam) PrefixIndex {
        var self: PrefixIndex = .{};
        for (beams, 0..) |longer, i| {
            if (longer.ids.len == 0) continue;
            const prefix = longer.ids[0 .. longer.ids.len - 1];
            for (beams, 0..) |parent, j| {
                if (!std.mem.eql(u32, parent.ids, prefix)) continue;
                self.next[i] = self.first[j];
                self.first[j] = i;
                break;
            }
        }
        return self;
    }

    fn child(self: *const PrefixIndex, beams: []const Beam, parent: usize, id: u32) ?usize {
        var cursor = self.first[parent];
        while (cursor) |i| : (cursor = self.next[i]) {
            const ids = beams[i].ids;
            if (ids[ids.len - 1] == id) return i;
        }
        return null;
    }
};

fn decodePrefixBeam(
    allocator: std.mem.Allocator,
    logits: []const f32,
    num_classes: usize,
    seq_len: usize,
    codec: Codec,
    inv_temp: f32,
    max_ent: f32,
    opts: DecodeOptions,
) !DecodedSequence {
    // Retain only the winning prefixes across frame boundaries.
    var live = std.heap.ArenaAllocator.init(allocator);
    defer live.deinit();
    const la = live.allocator();
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const sa = arena.allocator();

    const beam_w: usize = @min(@as(usize, opts.beam_width), max_beam_width);
    const history = try allocator.alloc(Trace, try std.math.mul(usize, seq_len, beam_w));
    defer allocator.free(history);
    const top_k: usize = @min(num_classes, @max(beam_w * 2, 8));

    var beams: std.ArrayList(Beam) = .empty;
    try beams.append(la, .{
        .ids = &.{},
        .best_blank = 0,
        .p_blank = 0.0,
        .p_non_blank = -std.math.inf(f32),
        .lm_score = 0.0,
    });

    const book = if (codec.book != null and codec.book.?.multi) codec.book else null;
    // A space may complete a word before the final frame. Include its
    // last ID even when the acoustic shortlist would omit the token.
    var boundaries: std.ArrayList(u32) = .empty;
    defer boundaries.deinit(allocator);
    if (opts.lexicon != null and top_k < num_classes) {
        if (book) |b| {
            for (b.entries) |entry| {
                if (std.mem.indexOfScalar(u8, entry.text, ' ') == null) continue;
                const id = entry.ids[entry.ids.len - 1];
                if (std.mem.indexOfScalar(u32, boundaries.items, id) == null) try boundaries.append(allocator, id);
            }
        } else {
            for (codec.labels[1..], 1..) |label, id| {
                if (std.mem.eql(u8, label, " ")) try boundaries.append(allocator, @intCast(id));
            }
        }
    }
    const storage = try allocator.alloc(TopEntry, top_k - 1 + beam_w - 1 + @max(1, boundaries.items.len));
    defer allocator.free(storage);
    const top_buf = storage[0 .. top_k - 1];
    const row = try allocator.alloc(f32, num_classes);
    defer allocator.free(row);
    var exp_stack: [256]f32 = undefined;
    const exp_heap = if (num_classes > exp_stack.len) try allocator.alloc(f32, num_classes) else null;
    defer if (exp_heap) |eh| allocator.free(eh);
    const exps = if (exp_heap) |eh| eh else exp_stack[0..num_classes];

    var ent_sum: f64 = 0.0;
    for (0..seq_len) |t| {
        var max_v: f32 = -std.math.inf(f32);
        for (row, 0..) |*value, c| {
            value.* = logits[c * seq_len + t];
            if (!(value.* < std.math.inf(f32))) return error.InvalidLogits;
            max_v = @max(max_v, value.*);
        }
        ent_sum += (try normalizeFrame(row, exps, max_v, inv_temp)) / max_ent;

        // Even mostly blank frames can change the winning collapsed path.
        // Prune by relative rank, keeping blank and repeats separately.
        const remaining = seq_len - t - 1;
        const common = if (book == null) topClasses(row, top_buf, if (codec.book) |b| b.used else null, null, &.{}, remaining, 0, true) else &.{};
        _ = arena.reset(.retain_capacity);
        var index = PrefixIndex.init(beams.items);
        var next_beams: std.ArrayList(Beam) = .empty;

        for (beams.items, 0..) |beam, bi| {
            const parent: Parent = .{ .index = @intCast(bi), .blank = beam.best_blank >= beam.best_label };
            const best_path = @max(beam.best_blank, beam.best_label);
            const p_total = logAddExp(beam.p_blank, beam.p_non_blank);
            const last_id: u32 = if (beam.ids.len > 0) beam.ids[beam.ids.len - 1] else 0;
            if (book == null or book.?.canFinish(beam.states, remaining, true)) {
                var blank = beam;
                blank.trace = .{ .blank = parent };
                blank.best_blank = best_path + row[0];
                blank.best_label = -std.math.inf(f32);
                blank.p_blank = p_total + row[0];
                blank.p_non_blank = -std.math.inf(f32);
                try mergeBeam(sa, &index.slots[bi], &next_beams, blank);
            }
            // Repeating a frame does not advance the code, even when the
            // next component of the token has the same class.
            if (last_id != 0 and beam.p_non_blank > -std.math.inf(f32) and
                (book == null or book.?.canFinish(beam.states, remaining, false)))
            {
                var repeated = beam;
                repeated.trace = .{ .label = .{ .index = parent.index }, .repeated = true, .prob = exps[last_id] };
                repeated.best_blank = -std.math.inf(f32);
                repeated.best_label += row[last_id];
                repeated.p_blank = -std.math.inf(f32);
                repeated.p_non_blank += row[last_id];
                try mergeBeam(sa, &index.slots[bi], &next_beams, repeated);
            }
            // Rank *legal* extensions per prefix. An invalid class must not
            // displace the only possible continuation from the shortlist.
            const candidates = if (book != null) topClasses(row, top_buf, null, book, beam.states, remaining, last_id, beam.p_blank > -std.math.inf(f32)) else common;
            // Prune new prefixes only. Even a low-ranked extension can
            // change the winner by contributing to a live child's mass.
            // Each parent has at most beam_w - 1 other live prefixes.
            var count = candidates.len;
            if (top_k < num_classes and count == top_buf.len) {
                var cursor = index.first[bi];
                while (cursor) |i| : (cursor = index.next[i]) {
                    const child = beams.items[i];
                    const id = child.ids[child.ids.len - 1];
                    if (row[id] == -std.math.inf(f32)) continue;
                    if (book) |b| if (!b.canFinish(child.states, remaining, false)) continue;
                    includeClass(storage, &count, id, row[id]);
                }
                if (opts.lexicon) |lex| {
                    if (remaining == 0) {
                        if (try bestFinalExtension(allocator, codec, lex, opts.lexicon_weight, row, beam, last_id, p_total, storage[0..count])) |extra| {
                            storage[count] = extra;
                            count += 1;
                        }
                    } else {
                        for (boundaries.items) |id| {
                            if (row[id] == -std.math.inf(f32)) continue;
                            if (book) |b| if (!b.canExtend(beam.states, id, remaining)) continue;
                            includeClass(storage, &count, id, row[id]);
                        }
                    }
                }
            }
            for (storage[0..count]) |cand| {
                const source = if (cand.c == last_id) beam.p_blank else p_total;
                if (source == -std.math.inf(f32)) continue;
                const match = index.child(beams.items, bi, cand.c);
                // Only the lexicon needs a new prefix before pruning. A
                // matching prefix already owns the complete class sequence.
                const states = if (match) |i| beams.items[i].states else if (book != null and opts.lexicon != null)
                    try book.?.advance(sa, beam.states, cand.c)
                else
                    beam.states;
                const ext = if (match) |i| beams.items[i].ids else if (opts.lexicon != null)
                    try appendId(sa, beam.ids, cand.c)
                else
                    beam.ids;
                const from_blank = cand.c == last_id;
                var lm = beam.lm_score;
                if (opts.lexicon) |lex| {
                    if (book == null or states[0] == 0) lm = try extensionScore(sa, lex, codec, ext, beam.lm_score);
                }
                const extension: Beam = .{
                    .ids = ext,
                    .best_label = (if (from_blank) beam.best_blank else best_path) + cand.lp,
                    .trace = .{ .label = .{ .index = parent.index, .blank = from_blank or parent.blank }, .prob = exps[cand.c] },
                    .pending_id = if (match == null and opts.lexicon == null) cand.c else null,
                    .p_blank = -std.math.inf(f32),
                    .p_non_blank = source + cand.lp,
                    .lm_score = lm,
                    .states = states,
                };
                if (match) |i| {
                    try mergeBeam(sa, &index.slots[i], &next_beams, extension);
                } else {
                    try next_beams.append(sa, extension);
                }
            }
        }

        // Score completed words while all final extensions are still live.
        // Waiting until after the last prune loses candidates near the cutoff.
        if (remaining == 0) {
            if (opts.lexicon) |lex| {
                for (next_beams.items) |*b| b.lm_score += try scoreFinalWord(sa, lex, codec, b.ids);
            }
        }

        var ranked: [max_beam_width]RankedBeam = undefined;
        const selected = selectBeams(next_beams.items, opts.lexicon_weight, ranked[0..beam_w]);
        if (selected.len == 0 or selected[0].score == -std.math.inf(f32)) return error.InvalidLogits;
        // A blank or repeated symbol can borrow the previous live prefix.
        // Copy survivors before releasing that storage.
        var survivors = std.heap.ArenaAllocator.init(allocator);
        errdefer survivors.deinit();
        const keep = survivors.allocator();
        beams = .empty;
        for (selected, 0..) |item, rank| {
            const candidate = next_beams.items[item.index];
            var b = candidate;
            if (book) |codebook| {
                b.states = if (candidate.pending_id) |id|
                    try codebook.advance(keep, candidate.states, id)
                else
                    try keep.dupe(u32, candidate.states);
            }
            b.ids = if (candidate.pending_id) |id|
                try appendId(keep, candidate.ids, id)
            else
                try keep.dupe(u32, candidate.ids);
            history[t * beam_w + rank] = candidate.trace;
            b.pending_id = null;
            try beams.append(keep, b);
        }
        live.deinit();
        live = survivors;
    }

    const best = beams.items[0];
    const spans = try allocator.alloc(CharSpan, best.ids.len);
    defer allocator.free(spans);
    // Visit the frames backwards. Only a repeat continues the same
    // span into the previous frame. An extension consumes one ID.
    var state: Parent = .{ .blank = best.best_blank >= best.best_label };
    var remaining = best.ids.len;
    var t = seq_len;
    var continuing = false;
    while (t != 0 and remaining != 0) {
        t -= 1;
        const trace = history[t * beam_w + state.index];
        if (state.blank) {
            state = trace.blank;
            continue;
        }
        const span = &spans[remaining - 1];
        if (continuing) {
            span.start_t = @intCast(t);
            span.prob = @max(span.prob, trace.prob);
        } else {
            span.* = .{ .label = best.ids[remaining - 1], .start_t = @intCast(t), .end_t = @intCast(t), .prob = trace.prob };
        }
        continuing = trace.repeated;
        if (!continuing) remaining -= 1;
        state = trace.label;
    }
    std.debug.assert(remaining == 0);
    return finish(allocator, codec, best.ids, spans, opts.norm_form, @floatCast(std.math.clamp(ent_sum / @as(f64, @floatFromInt(seq_len)), 0.0, 1.0)));
}

/// CTC operates on classes. Only after repeat collapse and blank removal
/// can we project token boundaries back to their source timesteps.
fn finish(a: std.mem.Allocator, codec: Codec, ids: []const u32, raw: []const CharSpan, form: unicode.Form, entropy: f32) !DecodedSequence {
    var spans: std.ArrayList(CharSpan) = .empty;
    errdefer spans.deinit(a);
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(a);
    const steps = if (codec.book != null and codec.book.?.multi) try codec.book.?.plan(a, ids) else null;
    defer if (steps) |plan| a.free(plan);
    var i: usize = 0;
    while (i < raw.len) {
        var span = raw[i];
        if (steps) |plan| {
            const start = i;
            i = plan[i].next;
            span.mapping = plan[start].index orelse continue;
            span.end_t = raw[i - 1].end_t;
            var sum: f64 = 0;
            for (raw[start..i]) |part| sum += part.prob;
            span.prob = @floatCast(sum / @as(f64, @floatFromInt(i - start)));
        } else i += 1;
        const token = span.text(codec);
        if (token.len == 0) continue;
        try spans.append(a, span);
    }
    try bidi.reorder(a, CharSpan, spans.items, codec, CharSpan.text);
    for (spans.items) |span| try bytes.appendSlice(a, span.text(codec));
    const text = try unicode.normalize(a, bytes.items, form);
    errdefer a.free(text);
    const confidence = computeConfidence(spans.items);
    return .{ .text = text, .spans = try spans.toOwnedSlice(a), .confidence = confidence, .entropy = entropy };
}

// All collisions with live children are already on the list. Remaining
// extensions are unique and there is no future frame, so only the best
// omitted completion per parent can win. Reuse scratch across classes.
fn bestFinalExtension(allocator: std.mem.Allocator, codec: Codec, lex: *const Lexicon, weight: f32, row: []const f32, beam: Beam, last: u32, total: f32, listed: []const TopEntry) !?TopEntry {
    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const a = scratch.allocator();
    var best: ?TopEntry = null;
    var score = -std.math.inf(f32);
    outer: for (row[1..], 1..) |lp, c| {
        const id: u32 = @intCast(c);
        const source = if (id == last) beam.p_blank else total;
        if (source == -std.math.inf(f32) or lp == -std.math.inf(f32)) continue;
        if (codec.book) |b| {
            if (!b.used[id] or (b.multi and !b.canExtend(beam.states, id, 0))) continue;
        }
        for (listed) |entry| if (entry.c == id) continue :outer;
        _ = scratch.reset(.retain_capacity);
        const ids = try appendId(a, beam.ids, id);
        const lm = try extensionScore(a, lex, codec, ids, beam.lm_score);
        const rank = source + lp + weight * (lm + try scoreFinalWord(a, lex, codec, ids));
        if (rank > score) {
            score = rank;
            best = .{ .c = id, .lp = lp };
        }
    }
    return best;
}

fn appendId(allocator: std.mem.Allocator, ids: []const u32, next_id: u32) ![]u32 {
    const out = try allocator.alloc(u32, ids.len + 1);
    @memcpy(out[0..ids.len], ids);
    out[ids.len] = next_id;
    return out;
}

fn mergeBeam(allocator: std.mem.Allocator, slot: *?usize, list: *std.ArrayList(Beam), incoming: Beam) !void {
    if (slot.*) |i| {
        const existing = &list.items[i];
        existing.p_blank = logAddExp(existing.p_blank, incoming.p_blank);
        existing.p_non_blank = logAddExp(existing.p_non_blank, incoming.p_non_blank);
        if (incoming.best_blank > existing.best_blank) {
            existing.best_blank = incoming.best_blank;
            existing.trace.blank = incoming.trace.blank;
        }
        if (incoming.best_label > existing.best_label) {
            existing.best_label = incoming.best_label;
            existing.trace.label = incoming.trace.label;
            existing.trace.prob = incoming.trace.prob;
            existing.trace.repeated = incoming.trace.repeated;
        }
        return;
    }
    slot.* = list.items.len;
    try list.append(allocator, incoming);
}

const Book = @import("../model/codebook.zig").Book;
const TopEntry = struct { c: u32, lp: f32 };

fn includeClass(storage: []TopEntry, count: *usize, id: u32, lp: f32) void {
    for (storage[0..count.*]) |entry| if (entry.c == id) return;
    storage[count.*] = .{ .c = id, .lp = lp };
    count.* += 1;
}

fn topClasses(row: []const f32, buf: []TopEntry, used: ?[]const bool, book: ?*const Book, states: []const u32, remaining: usize, last_id: u32, can_repeat: bool) []const TopEntry {
    if (buf.len == 0) return buf;
    var n: usize = 0;
    var weakest: usize = 0;
    const edges = if (book != null and states.len == 1) book.?.outgoing(states[0]) else null;
    const count = if (edges) |list| list.len else row.len - 1;
    for (0..count) |i| {
        const c = if (edges) |list| list[i].id else i + 1;
        const lp = row[c];
        if (c == last_id and !can_repeat) continue;
        if (n == buf.len and lp <= buf[weakest].lp) continue;
        if (used) |mapped| if (!mapped[c]) continue;
        if (book) |b| {
            if (edges) |list| {
                if (!b.fits(list[i], remaining)) continue;
            } else if (!b.canExtend(states, @intCast(c), remaining)) continue;
        }
        const entry = TopEntry{ .c = @intCast(c), .lp = lp };
        if (n < buf.len) {
            buf[n] = entry;
            if (lp < buf[weakest].lp) weakest = n;
            n += 1;
        } else {
            buf[weakest] = entry;
            weakest = 0;
            for (1..n) |j| {
                if (buf[j].lp < buf[weakest].lp) weakest = j;
            }
        }
    }
    return buf[0..n];
}

// A longer Tesseract code can replace a previously complete token.
// Recompute the canonical token bonuses at boundaries so a component
// never earns a second bonus for the same character.
fn scoreTokens(a: std.mem.Allocator, lex: *const Lexicon, book: *const Book, ids: []const u32, final_only: bool) !f32 {
    const steps = try book.plan(a, ids);
    defer a.free(steps);
    var word: std.ArrayList([]const u8) = .empty;
    defer word.deinit(a);
    var score: f32 = 0;
    var i: usize = 0;
    while (i < ids.len) : (i = steps[i].next) {
        const text = book.entries[steps[i].index.?].text;
        var parts = std.mem.splitScalar(u8, text, ' ');
        while (parts.next()) |part| {
            if (part.len > 0) try word.append(a, part);
            if (parts.index != null) {
                if (!final_only) score += if (word.items.len == 0) -0.4 else try tokenBonus(a, lex, word.items, true);
                word.clearRetainingCapacity();
            }
        }
        if (!final_only and word.items.len != 0) score += try tokenBonus(a, lex, word.items, false);
    }
    return if (final_only) tokenBonus(a, lex, word.items, true) else score;
}

fn partText(part: []const u8, _: void) []const u8 {
    return part;
}

fn normalizeQuery(a: std.mem.Allocator, word: []const u8) !?[]u8 {
    if (simpleNfc(word)) return null;
    return try unicode.normalize(a, word, .nfc);
}

fn simpleNfc(word: []const u8) bool {
    // Below U+0300 all scalars are NFC starters and none can be
    // the second scalar of a canonical composition. Their UTF-8
    // encodings use lead bytes below 0xCC and need no bidi reordering.
    for (word) |byte| if (byte >= 0xcc) return false;
    return std.unicode.utf8ValidateSlice(word);
}

fn tokenBonus(a: std.mem.Allocator, lex: *const Lexicon, parts: []const []const u8, complete: bool) !f32 {
    if (parts.len == 0) return 0;
    var buf: [128]u8 = undefined;
    var len: usize = 0;
    for (parts) |part| {
        if (part.len > buf.len - len) break;
        @memcpy(buf[len..][0..part.len], part);
        len += part.len;
    } else {
        if (simpleNfc(buf[0..len])) return lex.bonusNfc(buf[0..len], complete);
    }

    var logical: ?[][]const u8 = null;
    defer if (logical) |copy| a.free(copy);
    for (parts) |part| {
        if (!bidi.containsRtl(part)) continue;
        // Prefix expansion still needs the original order on the next frame.
        logical = try a.dupe([]const u8, parts);
        try bidi.reorder(a, []const u8, logical.?, {}, partText);
        break;
    }
    const word = try std.mem.concat(a, u8, logical orelse parts);
    defer a.free(word);
    for (word) |ch| {
        if (ch >= 128) break;
    } else return lex.bonusNfc(word, complete);
    const normalized = try unicode.normalize(a, word, .nfc);
    defer a.free(normalized);
    if (logical != null and !complete) return if (lex.rtl_suffixes.contains(normalized)) 0.08 else 0;
    return lex.bonusNfc(normalized, complete);
}

fn lastWordBonus(a: std.mem.Allocator, lex: *const Lexicon, codec: Codec, ids: []const u32, complete: bool) !f32 {
    var start = ids.len;
    while (start > 0 and !std.mem.eql(u8, codec.labels[ids[start - 1]], " ")) start -= 1;
    var local: [32][]const u8 = undefined;
    const n = ids.len - start;
    const tokens = if (n <= local.len) local[0..n] else try a.alloc([]const u8, n);
    defer if (n > local.len) a.free(tokens);
    for (tokens, ids[start..]) |*token, id| token.* = codec.labels[id];
    return tokenBonus(a, lex, tokens, complete);
}

fn extensionScore(a: std.mem.Allocator, lex: *const Lexicon, codec: Codec, ids: []const u32, previous: f32) !f32 {
    if (codec.book) |b| if (b.multi) return scoreTokens(a, lex, b, ids, false);
    const added_id = ids[ids.len - 1];
    const is_space = added_id < codec.labels.len and std.mem.eql(u8, codec.labels[added_id], " ");
    // Mildly discourage leading or consecutive spaces under beam search.
    if (is_space) {
        if (ids.len <= 1) return previous - 0.4;
        const prev_id = ids[ids.len - 2];
        if (prev_id < codec.labels.len and std.mem.eql(u8, codec.labels[prev_id], " ")) return previous - 0.4;
    }
    return previous + try lastWordBonus(a, lex, codec, if (is_space) ids[0 .. ids.len - 1] else ids, is_space);
}

fn scoreFinalWord(allocator: std.mem.Allocator, lex: *const Lexicon, codec: Codec, ids: []const u32) !f32 {
    if (codec.book) |b| if (b.multi) return scoreTokens(allocator, lex, b, ids, true);
    return lastWordBonus(allocator, lex, codec, ids, true);
}

pub fn computeConfidence(spans: []const CharSpan) u8 {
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

test "OCR confusion-weighted lexicon reranker corrects visual OCR confusions without mangling OOV or numbers" {
    const a = std.testing.allocator;
    var lex = try Lexicon.loadFromText(a, "Zimmer\t100\nHeinrich\t50\nHenriette\t30\nGünther\t30\nFriedrich\t40\nFritz\t40\nHedwig\t30\nFranz\t40\n");
    defer lex.deinit(a);

    const cases = [_][2][]const u8{
        .{ "Zirmer Moinrich", "Zimmer Heinrich" },
        .{ "Zimnmer lenriotte", "Zimmer Henriette" },
        .{ "Zimmer Qüpfher", "Zimmer Günther" },
        .{ "Aimzer 7riedrich", "Zimmer Friedrich" },
        .{ "Zimer Frit®", "Zimmer Fritz" },
        .{ "Zimmer Hodwig", "Zimmer Hedwig" },
        .{ "Zimmer Fraäz", "Zimmer Franz" },
        .{ "1234567", "1234567" }, // numbers never touched
        .{ "AREEEBOSZST", "AREEEBOSZST" }, // unrelated garbage never hallucinated
    };
    for (cases) |tc| {
        const fixed = try lex.correctText(a, tc[0]);
        defer a.free(fixed);
        try std.testing.expectEqualStrings(tc[1], fixed);
    }
}

test "prefix beam keeps the winning class at every position when reserving blank" {
    const a = std.testing.allocator;
    const alphabet = "abcdefgh";
    const codec = try Codec.initFromCorpus(a, &.{alphabet}, .nfc);
    defer codec.deinit(a);
    for (alphabet, 1..) |letter, winner| {
        var logits: [alphabet.len + 1]f32 = @splat(1.0);
        logits[0] = -8.0;
        logits[winner] = 4.0;
        const result = try decode(a, &logits, logits.len, 1, codec, .{ .beam_width = 2 });
        defer result.deinit(a);
        try std.testing.expectEqualStrings(&.{letter}, result.text);
    }
}

test "beam merges low-ranked extensions into live prefixes before pruning" {
    const a = std.testing.allocator;
    const alphabet = "abcdefgh";
    const codec = try Codec.initFromCorpus(a, &.{alphabet}, .nfc);
    defer codec.deinit(a);
    // First frame has only blank and the target. In the second frame
    // seven competitors outrank the target. Each two-letter path has
    // weight 53*13, but the target gets 53*(4+6) + 47*6 across paths.
    for (alphabet, 1..) |letter, target| {
        var logits: [18]f32 = undefined;
        logits[0] = @log(@as(f32, 47));
        logits[1] = @log(@as(f32, 4));
        for (1..9) |c| {
            logits[2 * c] = if (c == target) @log(@as(f32, 53)) else -std.math.inf(f32);
            logits[2 * c + 1] = @log(@as(f32, if (c == target) 6 else 13));
        }
        const dec = try decode(a, &logits, 9, 2, codec, .{ .beam_width = 2 });
        defer dec.deinit(a);
        try std.testing.expectEqualStrings(&.{letter}, dec.text);
        try std.testing.expectEqual(0, dec.spans[0].start_t);
        try std.testing.expectEqual(1, dec.spans[0].end_t);
    }
}

test "beam equals exhaustive three-frame CTC including blank-separated repeats" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromCorpus(a, &.{"a"}, .nfc);
    defer codec.deinit(a);
    for (0..27) |pattern| {
        var logits: [6]f32 = @splat(0);
        var weights: [3]f64 = @splat(0);
        var strongest: [3]f64 = @splat(0);
        for (0..3) |t| logits[3 + t] = @as(f32, @floatFromInt((pattern / std.math.pow(usize, 3, t)) % 3)) * 2.3 - 2.1;
        for (0..8) |path| {
            var last = false;
            var count: usize = 0;
            var score: f64 = 1;
            for (0..3) |t| {
                const label = path & (@as(usize, 1) << @intCast(t)) != 0;
                if (label and !last) count += 1;
                if (label) score *= @exp(logits[3 + t]);
                last = label;
            }
            weights[count] += score;
            strongest[count] = @max(strongest[count], score);
        }
        const dec = try decode(a, &logits, 2, 3, codec, .{ .beam_width = 32 });
        defer dec.deinit(a);
        try std.testing.expectEqual(std.mem.indexOfMax(f64, &weights), dec.text.len);
        var alignment: f64 = 1;
        for (dec.spans, 0..) |span, i| {
            if (i > 0) try std.testing.expect(span.start_t > dec.spans[i - 1].end_t + 1);
            var peak: f32 = 0;
            for (span.start_t..span.end_t + 1) |t| {
                const odds = @exp(logits[3 + t]);
                alignment *= odds;
                peak = @max(peak, odds / (1 + odds));
            }
            try std.testing.expectApproxEqAbs(peak, span.prob, 1e-6);
        }
        try std.testing.expectApproxEqRel(strongest[dec.text.len], alignment, 1e-6);
    }
}

test "length buckets preserve surname ranking and input order" {
    const a = std.testing.allocator;
    var lex = try Lexicon.loadFromText(a, "Meyer\nMeier\nAlexandrovich\nMeijer\n");
    defer lex.deinit(a);
    var it = lex.candidates(5, 5);
    for ([_]usize{ 0, 1, 3 }) |i| try std.testing.expectEqual(i, it.next().?);
    try std.testing.expect(it.next() == null);
    try std.testing.expect((try lex.correctWord(a, "Me?er")) == null);
}

test "streaming beam handles a 1025-label vocabulary and agrees with greedy entropy" {
    const a = std.testing.allocator;
    const labels = try a.alloc([]u8, 1025);
    defer a.free(labels);
    @memset(labels, @constCast("x"));
    labels[0] = @constCast("");
    labels[1024] = @constCast("ü");
    const codec = Codec{ .labels = labels, .norm_form = .nfc };
    const data = try a.alloc(f32, 1025 * 3);
    defer a.free(data);
    @memset(data, -12);
    data[1024 * 3] = 4;
    data[1] = 4;
    data[1024 * 3 + 2] = 4;
    const greedy = try decode(a, data, 1025, 3, codec, .{});
    defer greedy.deinit(a);
    const beam = try decode(a, data, 1025, 3, codec, .{ .beam_width = 5 });
    defer beam.deinit(a);
    try std.testing.expectEqualStrings("üü", beam.text);
    try std.testing.expectApproxEqAbs(greedy.entropy, beam.entropy, 1e-6);
}

test "CTC groups repeated and blank-separated components into one token span" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "ch", .ids = &.{ 1, 1 } },
        .{ .text = "ñ", .ids = &.{ 1, 2 } },
    }, 3, .nfc, .kraken);
    defer codec.deinit(a);
    const path = [_]u32{ 1, 1, 0, 1, 0, 1, 2, 2, 0 };
    var logits: [3 * path.len]f32 = @splat(-6);
    for (path, 0..) |c, t| logits[c * path.len + t] = 6;
    for ([_]u8{ 1, 4 }) |beam| {
        const dec = try decode(a, &logits, 3, path.len, codec, .{ .beam_width = beam });
        defer dec.deinit(a);
        try std.testing.expectEqualStrings("chñ", dec.text);
        try std.testing.expectEqual(2, dec.spans.len);
        try std.testing.expectEqualSlices(u32, &.{ 1, 1 }, dec.spans[0].ids(codec));
        try std.testing.expectEqualStrings("ñ", dec.spans[1].text(codec));
        try std.testing.expectEqual(0, dec.spans[0].start_t);
        try std.testing.expectEqual(3, dec.spans[0].end_t);
        try std.testing.expectEqual(5, dec.spans[1].start_t);
        try std.testing.expectEqual(7, dec.spans[1].end_t);
    }
    const incomplete = try finish(a, codec, &.{ 1, 2, 1 }, &.{
        .{ .label = 1, .start_t = 1, .end_t = 1, .prob = 0.25 },
        .{ .label = 2, .start_t = 2, .end_t = 3, .prob = 0.75 },
        .{ .label = 1, .start_t = 4, .end_t = 4, .prob = 1 },
    }, .nfc, 0);
    defer incomplete.deinit(a);
    try std.testing.expectEqualStrings("ñ", incomplete.text);
    try std.testing.expectEqual(1, incomplete.spans.len);
    try std.testing.expectEqual(50, incomplete.confidence);
}

test "multi-ID beam ranks legal continuations even below the global shortlist" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "x", .ids = &.{ 1, 12 } },
        .{ .text = "y", .ids = &.{ 1, 1 } },
    }, 13, .nfc, .kraken);
    defer codec.deinit(a);
    var logits: [26]f32 = @splat(-20);
    logits[2] = 12;
    for (1..12) |c| logits[c * 2 + 1] = 12;
    logits[25] = 1;
    const dec = try decode(a, &logits, 13, 2, codec, .{ .beam_width = 2 });
    defer dec.deinit(a);
    try std.testing.expectEqualStrings("x", dec.text);
    var one: [13]f32 = @splat(0);
    one[1] = 12;
    const short = try decode(a, &one, 13, 1, codec, .{ .beam_width = 2 });
    defer short.deinit(a);
    try std.testing.expectEqualStrings("", short.text);
    // No code fits a single frame when blank is also masked.
    one[0] = -std.math.inf(f32);
    try std.testing.expectError(error.InvalidLogits, decode(a, &one, 13, 1, codec, .{ .beam_width = 2 }));
}

test "multi-ID beam resolves overlapping Tesseract suffixes and scores completed words" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "a", .ids = &.{1} },
        .{ .text = "z", .ids = &.{ 1, 2 } },
        .{ .text = "b", .ids = &.{ 2, 3 } },
        .{ .text = "c", .ids = &.{ 2, 4 } },
        .{ .text = " ", .ids = &.{ 3, 2 } },
    }, 5, .nfc, .tesseract);
    defer codec.deinit(a);
    var lex = try Lexicon.loadFromText(a, "ac\t500\n");
    defer lex.deinit(a);
    var logits: [15]f32 = @splat(-8);
    logits[3] = 8;
    logits[7] = 8;
    logits[11] = 2;
    logits[14] = 1.9;
    const plain = try decode(a, &logits, 5, 3, codec, .{ .beam_width = 4 });
    defer plain.deinit(a);
    try std.testing.expectEqualStrings("ab", plain.text);
    const ranked = try decode(a, &logits, 5, 3, codec, .{ .beam_width = 4, .lexicon = &lex });
    defer ranked.deinit(a);
    try std.testing.expectEqualStrings("ac", ranked.text);
    try std.testing.expectApproxEqAbs(lex.bonus(a, "ac", false) + lex.bonus(a, "ac", true), try scoreTokens(a, &lex, codec.book.?, &.{ 1, 2, 4, 3, 2 }, false), 1e-5);
}

test "multi-ID beam matches exhaustive CTC probability over complete sequences" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "a", .ids = &.{ 1, 1 } },
        .{ .text = "b", .ids = &.{ 1, 2 } },
    }, 3, .nfc, .kraken);
    defer codec.deinit(a);
    // All complete paths using at most four frames, after CTC collapse.
    const paths = [_][]const u32{ &.{}, &.{ 1, 1 }, &.{ 1, 2 }, &.{ 1, 2, 1, 2 } };
    const readings = [_][]const u8{ "", "a", "b", "bb" };
    var rng = std.Random.DefaultPrng.init(1234);
    for (0..48) |_| {
        var logits: [12]f32 = undefined;
        for (&logits) |*value| value.* = rng.random().float(f32) * 8 - 4;
        var mass: [4]f64 = @splat(0);
        var strongest: [4]f64 = @splat(0);
        var bounds: [4]struct { first: usize, last: usize } = undefined;
        for (0..81) |alignment| {
            var raw = alignment;
            var first: usize = 4;
            var last: usize = 0;
            var prev: usize = 0;
            var collapsed: [4]u32 = undefined;
            var n: usize = 0;
            var score: f64 = 1;
            for (0..4) |t| {
                const id = raw % 3;
                raw /= 3;
                if (id != 0) {
                    first = @min(first, t);
                    last = t;
                }
                if (id != 0 and prev != id) {
                    collapsed[n] = @intCast(id);
                    n += 1;
                }
                prev = id;
                score *= @exp(@as(f64, logits[id * 4 + t]));
            }
            for (paths, 0..) |path, index| {
                if (!std.mem.eql(u32, path, collapsed[0..n])) continue;
                mass[index] += score;
                if (score > strongest[index]) {
                    strongest[index] = score;
                    bounds[index] = .{ .first = first, .last = last };
                }
            }
        }
        const result = try decode(a, &logits, 3, 4, codec, .{ .beam_width = 32 });
        defer result.deinit(a);
        const best = std.mem.indexOfMax(f64, &mass);
        try std.testing.expectEqualStrings(readings[best], result.text);
        if (result.spans.len != 0) {
            try std.testing.expectEqual(bounds[best].first, result.spans[0].start_t);
            try std.testing.expectEqual(bounds[best].last, result.spans[result.spans.len - 1].end_t);
        }
    }
}

test "beam ranks a diffuse large alphabet by relative evidence" {
    const a = std.testing.allocator;
    var labels: [512][]u8 = @splat(@constCast("x"));
    labels[0] = @constCast("");
    labels[511] = @constCast("字");
    var logits: [512]f32 = @splat(0);
    logits[511] = 0.1;
    const result = try decode(a, &logits, 512, 1, .{ .labels = &labels }, .{ .beam_width = 2 });
    defer result.deinit(a);
    try std.testing.expectEqualStrings("字", result.text);
}

test "prefix probability includes weak evidence in a mostly blank frame" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromCorpus(a, &.{"a"}, .nfc);
    defer codec.deinit(a);
    // P(empty) = 0.99 * 0.501 < 0.5. The remaining three paths all emit a.
    const logits = [_]f32{ @log(0.99), @log(0.501), @log(0.01), @log(0.499) };
    const result = try decode(a, &logits, 2, 2, codec, .{ .beam_width = 2 });
    defer result.deinit(a);
    try std.testing.expectEqualStrings("a", result.text);
}

test "complete final word participates in pruning the last frame" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromCorpus(a, &.{"abc"}, .nfc);
    defer codec.deinit(a);
    var lex = try Lexicon.loadFromText(a, "c\n");
    defer lex.deinit(a);
    const result = try decode(a, &.{ -4, 2, 1.9, 1.8 }, 4, 1, codec, .{ .beam_width = 2, .lexicon = &lex });
    defer result.deinit(a);
    try std.testing.expectEqualStrings("c", result.text);
}

test "reserved head rows cannot displace mapped classes or multi-ID components" {
    const a = std.testing.allocator;
    for ([_]bool{ false, true }) |multi| {
        const codec = try Codec.initFromMappings(a, &.{
            .{ .text = "字", .ids = if (multi) &.{ 1, 2 } else &.{1} },
        }, 12, .nfc, if (multi) .tesseract else .kraken);
        defer codec.deinit(a);
        var logits: [24]f32 = @splat(8);
        logits[0] = -5;
        logits[1] = -5;
        logits[2] = 6;
        logits[3] = if (multi) -5 else 6;
        if (multi) {
            logits[4] = -5;
            logits[5] = 6;
        }
        for ([_]u32{ 1, 2 }) |width| {
            const result = try decode(a, &logits, 12, 2, codec, .{ .beam_width = width });
            defer result.deinit(a);
            try std.testing.expectEqualStrings("字", result.text);
            try std.testing.expectEqual(1, result.spans.len);
            try std.testing.expectEqual(1, result.spans[0].end_t);
        }
    }
}

test "implicit RTL order preserves numbers, punctuation and source frames" {
    const a = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ ".םלוע )123( םולש", "שלום (123) עולם." },
        .{ "!ملاعلاب 12.3 ابحرم", "مرحبا 12.3 بالعالم!" },
        .{ "abc םולש 123", "abc 123 שלום" },
        .{ "םלוע abc םולש", "שלום abc עולם" },
        .{ "ܐܠ ܡܕܡ", "ܡܕܡ ܠܐ" },
        .{ "םוֹלשָׁ", "שָׁלוֹם" },
    };
    for (cases) |pair| {
        const codec = try Codec.initFromCorpus(a, &.{pair[0]}, .nfc);
        defer codec.deinit(a);
        const ids = try codec.encode(a, pair[0]);
        defer a.free(ids);
        const raw = try a.alloc(CharSpan, ids.len);
        defer a.free(raw);
        for (raw, ids, 0..) |*span, id, i| span.* = .{ .label = id, .start_t = @intCast(i), .end_t = @intCast(i), .prob = 1 };
        const dec = try finish(a, codec, ids, raw, .nfc, 0);
        defer dec.deinit(a);
        try std.testing.expectEqualStrings(pair[1], dec.text);
        for (dec.spans) |span| try std.testing.expectEqual(ids[span.start_t], span.label);
    }
}

test "beam dictionary scores visual suffixes and logical RTL words" {
    const a = std.testing.allocator;
    var lex = try Lexicon.loadFromText(a, "אבד\n");
    defer lex.deinit(a);
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "א", .ids = &.{1} },
        .{ .text = "ב", .ids = &.{2} },
        .{ .text = "ד", .ids = &.{3} },
        .{ .text = "ג", .ids = &.{4} },
    }, 5, .nfc, .kraken);
    defer codec.deinit(a);
    try std.testing.expect(try lastWordBonus(a, &lex, codec, &.{ 3, 2 }, false) > 0);
    try std.testing.expectEqual(0, try lastWordBonus(a, &lex, codec, &.{ 1, 2 }, false));
    var logits: [15]f32 = @splat(-8);
    logits[9] = 8;
    logits[7] = 8;
    logits[14] = 2;
    logits[5] = 1.9;
    const result = try decode(a, &logits, 5, 3, codec, .{ .beam_width = 2, .lexicon = &lex });
    defer result.deinit(a);
    try std.testing.expectEqualStrings("אבד", result.text);
    const multi = try Codec.initFromMappings(a, &.{
        .{ .text = "אב", .ids = &.{ 1, 2 } },
        .{ .text = "ד", .ids = &.{3} },
    }, 4, .nfc, .kraken);
    defer multi.deinit(a);
    try std.testing.expectEqual(lex.bonus(a, "אבד", true), try scoreFinalWord(a, &lex, multi, &.{ 3, 1, 2 }));
}

test "beam confidence and entropy are invariant to large frame offsets" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromCorpus(a, &.{"ab"}, .nfc);
    defer codec.deinit(a);
    for ([_]f32{ 0, 1e8, -1e8 }) |offset| {
        const logits = [_]f32{ offset - 64, offset, offset };
        const result = try decode(a, &logits, 3, 1, codec, .{ .beam_width = 3 });
        defer result.deinit(a);
        try std.testing.expectEqual(1, result.spans.len);
        try std.testing.expectApproxEqAbs(@as(f32, 0.5), result.spans[0].prob, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, std.math.ln2 / @log(3.0)), result.entropy, 1e-6);
    }
}

test "CTC entropy retains the combined contribution of wide softmax tails" {
    const a = std.testing.allocator;
    const classes = 8193;
    const labels = try a.alloc([]u8, classes);
    defer a.free(labels);
    @memset(labels, @constCast("x"));
    labels[0] = @constCast("");
    const codec = Codec{ .labels = labels };
    const row = try a.alloc(f32, classes);
    defer a.free(row);
    for ([_]f32{ 19, 35 }) |gap| {
        @memset(row, -gap);
        row[1] = 0;
        const tail = (classes - 1) * @exp(-@as(f64, gap));
        const partition = 1 + tail;
        const entropy = (@log(partition) + gap * tail / partition) / @log(@as(f64, classes));
        for ([_]u32{ 1, 2 }) |width| {
            const decoded = try decode(a, row, classes, 1, codec, .{ .beam_width = width });
            defer decoded.deinit(a);
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(1 / partition)), decoded.spans[0].prob, 2e-7);
            try std.testing.expectApproxEqRel(@as(f32, @floatCast(entropy)), decoded.entropy, 0.001);
        }
    }
}

test "beam span history survives pruning, repetition and blank-separated duplicates" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromCorpus(a, &.{"abc"}, .nfc);
    defer codec.deinit(a);
    const pattern = [_]usize{ 1, 1, 0, 1, 0, 2, 2, 3, 0 };
    const T = pattern.len * 8;
    var logits: [4 * T]f32 = @splat(-8);
    for (0..T) |t| logits[pattern[t % pattern.len] * T + t] = if (t % 2 == 0) 5 else 7;
    const greedy = try decode(a, &logits, 4, T, codec, .{});
    defer greedy.deinit(a);
    const beam = try decode(a, &logits, 4, T, codec, .{ .beam_width = 5 });
    defer beam.deinit(a);
    try std.testing.expectEqual(32, beam.text.len);
    for (0..8) |i| try std.testing.expectEqualStrings("aabc", beam.text[i * 4 ..][0..4]);
    try std.testing.expectEqualDeep(greedy.spans, beam.spans);
    try std.testing.expectEqual(greedy.confidence, beam.confidence);
}

test "temperature scaling preserves relative evidence at large offsets" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromCorpus(a, &.{"abcdefgh"}, .nfc);
    defer codec.deinit(a);
    for ([_]u32{ 1, 4 }) |width| {
        for ([_]f32{ 0, 1e8, -1e8 }) |offset| {
            var row: [9]f32 = @splat(offset - 1024);
            row[1] = offset - 8;
            row[8] = offset;
            const result = try decode(a, &row, 9, 1, codec, .{ .beam_width = width, .temperature = 6 });
            defer result.deinit(a);
            try std.testing.expectEqualStrings("h", result.text);
            const p: f32 = 1.0 / (1.0 + @exp(-8.0 / 6.0));
            try std.testing.expectApproxEqAbs(p, result.spans[0].prob, 1e-6);
        }
    }
}

test "CTC rejects truncated or undefined frames but accepts masked classes" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromCorpus(a, &.{"a"}, .nfc);
    defer codec.deinit(a);
    const inf = std.math.inf(f32);
    for ([_]u32{ 1, 4 }) |width| {
        const opts = DecodeOptions{ .beam_width = width };
        try std.testing.expectError(error.InvalidLogits, decode(a, &.{0}, 2, 1, codec, opts));
        try std.testing.expectError(error.InvalidLogits, decode(a, &.{ 0, 1 }, 2, 1, codec, .{ .beam_width = width, .temperature = inf }));
        try std.testing.expectError(error.InvalidLogits, decode(a, &.{ 0, 1 }, 2, std.math.maxInt(usize), codec, opts));
        try std.testing.expectError(error.InvalidLogits, decode(a, &.{ -inf, -inf }, 2, 1, codec, opts));
        try std.testing.expectError(error.InvalidLogits, decode(a, &.{ 0, inf }, 2, 1, codec, opts));
        try std.testing.expectError(error.InvalidLogits, decode(a, &.{ std.math.nan(f32), 0 }, 2, 1, codec, opts));
        const result = try decode(a, &.{ -inf, 0 }, 2, 1, codec, opts);
        defer result.deinit(a);
        try std.testing.expectEqualStrings("a", result.text);
        try std.testing.expectEqual(100, result.confidence);
    }
}

test "sparse beam shortlists preserve dense class order, ties and repeated components" {
    const a = std.testing.allocator;
    // Deliberately out of order. At node 5, class 5 needs a separating
    // blank and class 4 needs another frame for the last component.
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "z", .ids = &.{ 5, 9 } },
        .{ .text = "y", .ids = &.{ 5, 5 } },
        .{ .text = "x", .ids = &.{ 5, 4, 3 } },
        .{ .text = "w", .ids = &.{ 5, 2 } },
        .{ .text = "v", .ids = &.{ 5, 7 } },
        .{ .text = "u", .ids = &.{2} },
    }, 12, .nfc, .tesseract);
    defer codec.deinit(a);
    const book = codec.book.?;
    const row = [_]f32{ 0, 80, 2, 90, 4, 8, 90, 2, 80, 2, 60, 70 };
    const state = book.child(0, 5).?;
    var buf: [2]TopEntry = undefined;
    const tied = topClasses(&row, &buf, null, book, &.{state}, 0, 5, false);
    try std.testing.expectEqualSlices(TopEntry, &.{ .{ .c = 2, .lp = 2 }, .{ .c = 7, .lp = 2 } }, tied);
    const extended = topClasses(&row, &buf, null, book, &.{state}, 1, 5, true);
    try std.testing.expectEqualSlices(TopEntry, &.{ .{ .c = 5, .lp = 8 }, .{ .c = 4, .lp = 4 } }, extended);
}

test "bounded beam selection matches stable ranking across ties and pruning widths" {
    const Reference = struct {
        index: usize,
        score: f32,
        fn greater(_: void, x: @This(), y: @This()) bool {
            return x.score > y.score;
        }
    };
    var candidates: [131]Beam = undefined;
    var reference: [candidates.len]Reference = undefined;
    for (&candidates, &reference, 0..) |*candidate, *ref, i| {
        candidate.* = .{
            .ids = &.{},
            .p_blank = -@as(f32, @floatFromInt(i % 5)),
            .p_non_blank = if (i % 3 == 0) -std.math.inf(f32) else -2,
            .lm_score = @floatFromInt(i % 4),
        };
        ref.* = .{ .index = i, .score = candidate.totalScore(0.35) };
    }
    std.mem.sort(Reference, &reference, {}, Reference.greater);
    var buf: [max_beam_width]RankedBeam = undefined;
    for (1..buf.len + 1) |width| {
        const result = selectBeams(&candidates, 0.35, buf[0..width]);
        try std.testing.expectEqual(width, result.len);
        for (result, reference[0..width]) |actual, expected| {
            try std.testing.expectEqual(expected.index, actual.index);
            try std.testing.expectEqual(expected.score, actual.score);
        }
    }
}

test "live prefix links distinguish equal suffixes and allow children before parents" {
    var ids = [_]u32{ 3, 7, 5, 7, 3, 3, 4, 6 };
    var beams: [7]Beam = undefined;
    for (&beams, [_][]u32{ ids[0..2], ids[2..4], ids[4..6], ids[0..1], ids[2..3], ids[0..0], ids[6..8] }) |*beam, seq| {
        beam.* = .{ .ids = seq, .p_blank = 0, .p_non_blank = 0, .lm_score = 0 };
    }
    const index = PrefixIndex.init(&beams);
    for (beams, 0..) |parent, i| {
        for (1..9) |id| {
            var expected: ?usize = null;
            for (beams, 0..) |other, j| {
                if (other.ids.len == parent.ids.len + 1 and other.ids[parent.ids.len] == id and
                    std.mem.eql(u32, parent.ids, other.ids[0..parent.ids.len])) expected = j;
            }
            try std.testing.expectEqual(expected, index.child(&beams, i, @intCast(id)));
        }
    }
}
test "beam ranks final word bonuses before the acoustic class cutoff" {
    const a = std.testing.allocator;
    const alphabet = "abcdefgh";
    var lex = try Lexicon.loadFromText(a, "h\n");
    defer lex.deinit(a);
    for ([_]bool{ false, true }) |multi| {
        var ids: [8][2]u32 = undefined;
        var entries: [8]@import("../model/codec.zig").Mapping = undefined;
        for (&entries, 0..) |*entry, i| {
            ids[i] = .{ 9, @intCast(i + 1) };
            entry.* = .{ .ids = if (multi) &ids[i] else ids[i][1..], .text = alphabet[i..][0..1] };
        }
        const codec = try Codec.initFromMappings(a, &entries, if (multi) 10 else 9, .nfc, .kraken);
        defer codec.deinit(a);
        const frames: usize = if (multi) 2 else 1;
        var logits: [20]f32 = @splat(-std.math.inf(f32));
        if (multi) logits[18] = 0;
        for (1..9) |id| logits[id * frames + frames - 1] = if (id == 8) -0.5 else 0;
        const dec = try decode(a, &logits, codec.numClasses(), frames, codec, .{ .beam_width = 2, .lexicon = &lex });
        defer dec.deinit(a);
        try std.testing.expectEqualStrings("h", dec.text);
    }
}

test "beam retains a low-ranked word separator before the last frame" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromAlphabet(a, &.{ "a", "b", "c", "d", "e", "f", "g", "h", " " }, .nfc);
    defer codec.deinit(a);
    var lex = try Lexicon.loadFromText(a, "a\n");
    defer lex.deinit(a);
    var logits: [30]f32 = @splat(-std.math.inf(f32));
    logits[3] = 0;
    for (2..9) |id| logits[id * 3 + 1] = 0;
    logits[28] = -0.5;
    logits[5] = 0;
    const dec = try decode(a, &logits, 10, 3, codec, .{ .beam_width = 2, .lexicon = &lex });
    defer dec.deinit(a);
    try std.testing.expectEqualStrings("a a", dec.text);
}

test "beam retains a space completed by the last component of a code" {
    const a = std.testing.allocator;
    const alphabet = "bcdefgh ";
    var ids: [8][2]u32 = undefined;
    var entries: [9]@import("../model/codec.zig").Mapping = undefined;
    entries[0] = .{ .text = "a", .ids = &.{1} };
    for (entries[1..], 0..) |*entry, i| {
        ids[i] = .{ 10, @intCast(i + 2) };
        entry.* = .{ .ids = &ids[i], .text = alphabet[i..][0..1] };
    }
    const codec = try Codec.initFromMappings(a, &entries, 11, .nfc, .tesseract);
    defer codec.deinit(a);
    var lex = try Lexicon.loadFromText(a, "a\n");
    defer lex.deinit(a);
    var logits: [44]f32 = @splat(-std.math.inf(f32));
    logits[4] = 0;
    logits[41] = 0;
    for (2..9) |id| logits[id * 4 + 2] = 0;
    logits[38] = -0.5;
    logits[7] = 0;
    const dec = try decode(a, &logits, 11, 4, codec, .{ .beam_width = 2, .lexicon = &lex });
    defer dec.deinit(a);
    try std.testing.expectEqualStrings("a a", dec.text);
}

test "lexicon fast path preserves NFC boundaries and long words" {
    const a = std.testing.allocator;
    const data = @import("../unicode_data.zig");
    for (&data.compose) |entry| try std.testing.expect(@as(u21, @truncate(entry[0])) >= 0x300);
    for (&data.classes) |entry| try std.testing.expect(entry[0] >= 0x300);
    for (0..0x300) |i| {
        var bytes: [4]u8 = undefined;
        const n = try std.unicode.utf8Encode(@intCast(i), &bytes);
        const normalized = try unicode.normalize(a, bytes[0..n], .nfc);
        defer a.free(normalized);
        try std.testing.expectEqualStrings(bytes[0..n], normalized);
    }
    const long: [129]u8 = @splat(97);
    var lex = try Lexicon.loadFromText(a, "éſ\nà\n" ++ long ++ "\n");
    defer lex.deinit(a);
    try std.testing.expectEqual(@as(f32, 2.5), try tokenBonus(a, &lex, &.{ "é", "ſ" }, true));
    try std.testing.expectEqual(@as(f32, 2.5), try tokenBonus(a, &lex, &.{ "a", "\u{300}" }, true));
    const codec = try Codec.initFromCorpus(a, &.{"a"}, .nfc);
    defer codec.deinit(a);
    const ids: [129]u32 = @splat(1);
    try std.testing.expectEqual(@as(f32, 2.5), try lastWordBonus(a, &lex, codec, &ids, true));
}

test "canonical dictionary spellings share beam scores and candidate frequency" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromAlphabet(a, &.{ "x", "ä" }, .nfc);
    defer codec.deinit(a);
    var single = try Lexicon.loadFromText(a, "a\u{308}");
    defer single.deinit(a);
    const dec = try decode(a, &.{ -20, 2, 1.75 }, 3, 1, codec, .{ .beam_width = 2, .lexicon = &single });
    defer dec.deinit(a);
    try std.testing.expectEqualStrings("ä", dec.text);

    for ([_][]const u8{ "A\u{308}hre\t1\nÄhre\t100", "Ähre\t100\nA\u{308}hre\t1" }) |content| {
        var lex = try Lexicon.loadFromText(a, content);
        defer lex.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), lex.entries.len);
        try std.testing.expectEqualStrings("Ähre", lex.lower_to_canon.get("ähre").?);
        try std.testing.expectEqual(@as(f32, 1.3), lex.entries[0].weight);
        try std.testing.expectEqual(lex.entries[0].weight, lex.words.get("Ähre").?);
        try std.testing.expectEqual(@as(f32, 0.08), try tokenBonus(a, &lex, &.{ "a", "\u{308}", "h" }, false));
    }
}

test "literal lowercase frequencies take precedence over generated aliases in either order" {
    const a = std.testing.allocator;
    for ([_]bool{ false, true }) |upper_wins| {
        const upper = if (upper_wins) "Ähre\t100" else "Ähre\t1";
        const lower = if (upper_wins) "ähre\t1" else "ähre\t100";
        for ([_]bool{ false, true }) |reverse| {
            const text = try std.mem.join(a, "\n", if (reverse) &.{ lower, upper } else &.{ upper, lower });
            defer a.free(text);
            var lex = try Lexicon.loadFromText(a, text);
            defer lex.deinit(a);
            try std.testing.expectEqual(@as(usize, 2), lex.entries.len);
            try std.testing.expectEqual(@as(f32, if (upper_wins) 1.0 else 1.3), lex.words.get("ähre").?);
            for ([_][]const u8{ "ÄHRE", "ähro" }) |input| {
                const fixed = (try lex.correctWord(a, input)).?;
                defer a.free(fixed);
                try std.testing.expectEqualStrings(if (upper_wins) "Ähre" else "ähre", fixed);
            }
            try std.testing.expect((try lex.correctWord(a, "ähre")) == null);
        }
    }
}

test "direct lexicon lookups agree with NFC decoder queries" {
    const a = std.testing.allocator;
    var lex = try Lexicon.loadFromText(a, "A\u{308}hre\n");
    defer lex.deinit(a);
    const nfd = "A\u{308}hre";
    try std.testing.expect(lex.hasExactWord(nfd));
    try std.testing.expect(lex.hasExactWord("a\u{308}HRE"));
    try std.testing.expectEqual(@as(u32, 2), lex.countExactHits(a, nfd ++ ", a\u{308}hre."));
    try std.testing.expectEqual(lex.bonus(a, "Ähre", true), lex.bonus(a, nfd, true));
    try std.testing.expectEqual(lex.bonus(a, "Äh", false), lex.bonus(a, "A\u{308}h", false));
    try std.testing.expect((try lex.correctWord(a, nfd)) == null);
    try std.testing.expect((try lex.matchHybridConsensus(a, "Ähre", nfd)) == null);
    var short = try Lexicon.loadFromText(a, "in\nä");
    defer short.deinit(a);
    try std.testing.expect(short.hasExactWord("in"));
    try std.testing.expect(short.hasExactWord("a\u{308}"));
    const pad: [800]u8 = @splat(122);
    var long = try Lexicon.loadFromText(a, pad ++ "ä");
    defer long.deinit(a);
    try std.testing.expect(long.hasExactWord(pad ++ "a\u{308}"));
}
