//! Unified character codec supporting Kraken `PytorchCodec` (`c2l`/`l2c` JSON),
//! Tesseract `LSTM_UNICHARSET`, NFC/NFD normalization, and `--resize union|both|new`
//! transfer-learning alphabet remapping (CTC blank is always label 0).
const std = @import("std");
const unicode = @import("../unicode.zig");

pub const ResizeMode = enum {
    @"union",
    both,
    new,
};

pub const Codec = struct {
    /// Index 0 is reserved for CTC blank (`""`). Labels `1..labels.len-1` map to UTF-8 graphemes.
    labels: [][]u8,
    norm_form: unicode.Form = .nfc,

    pub fn initFromAlphabet(allocator: std.mem.Allocator, alphabet: []const []const u8, norm_form: unicode.Form) !Codec {
        var list: std.ArrayList([]u8) = .empty;
        errdefer {
            for (list.items) |s| allocator.free(s);
            list.deinit(allocator);
        }
        try list.append(allocator, try allocator.dupe(u8, "")); // label 0 = blank

        for (alphabet) |g| {
            if (g.len == 0) continue;
            var exists = false;
            for (list.items[1..]) |existing| {
                if (std.mem.eql(u8, existing, g)) {
                    exists = true;
                    break;
                }
            }
            if (!exists) try list.append(allocator, try allocator.dupe(u8, g));
        }
        return .{ .labels = try list.toOwnedSlice(allocator), .norm_form = norm_form };
    }

    /// Build a codec from a slice of training transcriptions (extracting every unique UTF-8 codepoint).
    pub fn initFromCorpus(allocator: std.mem.Allocator, texts: []const []const u8, norm_form: unicode.Form) !Codec {
        var unique: std.ArrayList([]u8) = .empty;
        defer {
            for (unique.items) |s| allocator.free(s);
            unique.deinit(allocator);
        }
        var seen = std.StringHashMap(void).init(allocator);
        defer seen.deinit();

        for (texts) |raw| {
            const norm = try unicode.normalize(allocator, raw, norm_form);
            defer allocator.free(norm);
            var i: usize = 0;
            while (i < norm.len) {
                const len = std.unicode.utf8ByteSequenceLength(norm[i]) catch {
                    i += 1;
                    continue;
                };
                if (i + len > norm.len) break;
                const ch = norm[i .. i + len];
                i += len;
                if (!seen.contains(ch)) {
                    const owned = try allocator.dupe(u8, ch);
                    try seen.put(owned, {});
                    try unique.append(allocator, owned);
                }
            }
        }
        std.mem.sort([]u8, unique.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lt);

        var out: std.ArrayList([]u8) = .empty;
        errdefer {
            for (out.items) |s| allocator.free(s);
            out.deinit(allocator);
        }
        try out.append(allocator, try allocator.dupe(u8, ""));
        for (unique.items) |s| try out.append(allocator, try allocator.dupe(u8, s));
        return .{ .labels = try out.toOwnedSlice(allocator), .norm_form = norm_form };
    }

    /// Parse Kraken `codec` JSON (`{"c2l": {"a": [1], ...}}` or `{"a": [1], ...}`).
    pub fn parseKrakenJson(allocator: std.mem.Allocator, json_val: std.json.Value, norm_form: unicode.Form) !Codec {
        if (json_val != .object) return error.InvalidCodec;
        const map_obj = if (json_val.object.get("c2l")) |c2l|
            (if (c2l == .object) c2l.object else return error.InvalidCodec)
        else
            json_val.object;

        var max_id: usize = 0;
        var it = map_obj.iterator();
        while (it.next()) |entry| {
            if (entry.value_ptr.* == .array and entry.value_ptr.array.items.len > 1) return error.UnsupportedCodec;
            const id = extractFirstLabel(entry.value_ptr.*) orelse return error.InvalidCodec;
            if (id > max_id) max_id = id;
        }
        if (max_id > 65_535) return error.InvalidCodec;

        const labels = try allocator.alloc([]u8, max_id + 1);
        errdefer allocator.free(labels);
        for (labels) |*slot| slot.* = try allocator.dupe(u8, "");

        var it2 = map_obj.iterator();
        while (it2.next()) |entry| {
            const id = extractFirstLabel(entry.value_ptr.*) orelse continue;
            if (id > 0 and id <= max_id) {
                allocator.free(labels[id]);
                labels[id] = try allocator.dupe(u8, entry.key_ptr.*);
            }
        }
        return .{ .labels = labels, .norm_form = norm_form };
    }

    /// Parse Tesseract `TESSDATA_LSTM_UNICHARSET` text buffer.
    /// Format: first line = count, then `<grapheme> <props> ...` per line (line 0 = NULL/blank).
    pub fn parseTesseractUnicharset(allocator: std.mem.Allocator, bytes: []const u8) !Codec {
        var lines = std.mem.splitScalar(u8, bytes, '\n');
        const first = std.mem.trim(u8, lines.next() orelse return error.InvalidCodec, " \t\r");
        const count = std.fmt.parseInt(usize, first, 10) catch return error.InvalidCodec;
        if (count == 0 or count > 65_536) return error.InvalidCodec;

        var list: std.ArrayList([]u8) = .empty;
        errdefer {
            for (list.items) |s| allocator.free(s);
            list.deinit(allocator);
        }

        while (lines.next()) |raw| {
            if (list.items.len >= count) break;
            const line = std.mem.trimEnd(u8, raw, "\r");
            if (line.len == 0) continue;
            // First token is the character (or "NULL" for label 0, or a literal space if line starts with "  ").
            if (list.items.len == 0) {
                try list.append(allocator, try allocator.dupe(u8, ""));
                continue;
            }
            if (line[0] == ' ') {
                try list.append(allocator, try allocator.dupe(u8, " "));
                continue;
            }
            const sp = std.mem.indexOfScalar(u8, line, ' ') orelse line.len;
            const tok = line[0..sp];
            if (std.mem.eql(u8, tok, "NULL")) {
                try list.append(allocator, try allocator.dupe(u8, ""));
            } else {
                try list.append(allocator, try allocator.dupe(u8, tok));
            }
        }
        if (list.items.len != count) return error.InvalidCodec;
        return .{ .labels = try list.toOwnedSlice(allocator), .norm_form = .nfc };
    }

    pub fn deinit(self: Codec, allocator: std.mem.Allocator) void {
        for (self.labels) |s| allocator.free(s);
        allocator.free(self.labels);
    }

    pub fn clone(self: Codec, allocator: std.mem.Allocator) !Codec {
        const out = try allocator.alloc([]u8, self.labels.len);
        errdefer allocator.free(out);
        for (self.labels, 0..) |s, i| out[i] = try allocator.dupe(u8, s);
        return .{ .labels = out, .norm_form = self.norm_form };
    }

    pub inline fn numClasses(self: Codec) usize {
        return self.labels.len;
    }

    /// Encode UTF-8 string into 1-based CTC label IDs (skipping unknown characters cleanly).
    pub fn encode(self: Codec, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        const norm = try unicode.normalize(allocator, text, self.norm_form);
        defer allocator.free(norm);

        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);

        var i: usize = 0;
        while (i < norm.len) {
            // Greedy longest match (handles multi-codepoint graphemes as well as single codepoints).
            var matched_len: usize = 0;
            var matched_id: u32 = 0;
            for (self.labels[1..], 1..) |lbl, id| {
                if (lbl.len > matched_len and lbl.len <= norm.len - i and std.mem.eql(u8, norm[i .. i + lbl.len], lbl)) {
                    matched_len = lbl.len;
                    matched_id = @intCast(id);
                }
            }
            if (matched_len > 0) {
                try out.append(allocator, matched_id);
                i += matched_len;
            } else {
                const step = std.unicode.utf8ByteSequenceLength(norm[i]) catch 1;
                i += @min(step, norm.len - i);
            }
        }
        return try out.toOwnedSlice(allocator);
    }

    /// Decode label IDs to UTF-8 string normalized to `out_form`.
    pub fn decode(self: Codec, allocator: std.mem.Allocator, ids: []const u32, out_form: unicode.Form) ![]u8 {
        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(allocator);
        for (ids) |id| {
            if (id > 0 and id < self.labels.len) {
                try raw.appendSlice(allocator, self.labels[id]);
            }
        }
        return unicode.normalize(allocator, raw.items, out_form);
    }

    /// Serialize to Kraken-compatible JSON `{"c2l": {"a": [1], ...}}`.
    pub fn toKrakenJson(self: Codec, allocator: std.mem.Allocator) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        try out.appendSlice(allocator, "{\"c2l\":{");
        var first = true;
        for (self.labels[1..], 1..) |lbl, id| {
            if (lbl.len == 0) continue;
            if (!first) try out.append(allocator, ',');
            first = false;
            try appendJsonString(allocator, &out, lbl);
            try out.print(allocator, ":[{d}]", .{id});
        }
        try out.appendSlice(allocator, "}}");
        return try out.toOwnedSlice(allocator);
    }

    /// Transfer-learning alphabet resize (`--resize union|both|new`).
    /// Returns the new Codec AND a remap table `old_for_new[new_id] = ?old_id` so the
    /// CTC output Linear layer copies pretrained weights for every shared character!
    pub fn resize(self: Codec, allocator: std.mem.Allocator, target: Codec, mode: ResizeMode) !struct { codec: Codec, old_for_new: []?usize } {
        var new_labels: std.ArrayList([]u8) = .empty;
        errdefer {
            for (new_labels.items) |s| allocator.free(s);
            new_labels.deinit(allocator);
        }
        var remap: std.ArrayList(?usize) = .empty;
        errdefer remap.deinit(allocator);

        // Blank (0) always copies from old blank (0).
        try new_labels.append(allocator, try allocator.dupe(u8, ""));
        try remap.append(allocator, 0);

        switch (mode) {
            .@"union" => {
                // Keep all base labels at their original indices, append unseen target labels.
                for (self.labels[1..], 1..) |lbl, old_id| {
                    try new_labels.append(allocator, try allocator.dupe(u8, lbl));
                    try remap.append(allocator, old_id);
                }
                for (target.labels[1..]) |tlbl| {
                    if (findLabel(self.labels, tlbl) == null) {
                        try new_labels.append(allocator, try allocator.dupe(u8, tlbl));
                        try remap.append(allocator, null);
                    }
                }
            },
            .both => {
                for (target.labels[1..]) |tlbl| {
                    try new_labels.append(allocator, try allocator.dupe(u8, tlbl));
                    try remap.append(allocator, findLabel(self.labels, tlbl));
                }
            },
            .new => {
                for (target.labels[1..]) |tlbl| {
                    try new_labels.append(allocator, try allocator.dupe(u8, tlbl));
                    try remap.append(allocator, null);
                }
            },
        }
        return .{
            .codec = .{ .labels = try new_labels.toOwnedSlice(allocator), .norm_form = target.norm_form },
            .old_for_new = try remap.toOwnedSlice(allocator),
        };
    }
};

fn findLabel(labels: []const []u8, needle: []const u8) ?usize {
    for (labels[1..], 1..) |lbl, id| {
        if (std.mem.eql(u8, lbl, needle)) return id;
    }
    return null;
}

fn extractFirstLabel(v: std.json.Value) ?usize {
    return switch (v) {
        .integer => |n| if (n >= 0) @intCast(n) else null,
        .array => |arr| if (arr.items.len > 0 and arr.items[0] == .integer and arr.items[0].integer >= 0) @intCast(arr.items[0].integer) else null,
        else => null,
    };
}

fn appendJsonString(allocator: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            else => if (c < 0x20) try out.print(allocator, "\\u{x:0>4}", .{c}) else try out.append(allocator, c),
        }
    }
    try out.append(allocator, '"');
}

test "Codec encode/decode, Kraken JSON round-trip, and union transfer-learning resize" {
    const a = std.testing.allocator;
    const base = try Codec.initFromCorpus(a, &.{"Abc 123"}, .nfc);
    defer base.deinit(a);
    const target = try Codec.initFromCorpus(a, &.{"Müller Abc"}, .nfc);
    defer target.deinit(a);

    const resized = try base.resize(a, target, .@"union");
    defer resized.codec.deinit(a);
    defer a.free(resized.old_for_new);

    // Every base label kept its exact old index; new German chars got null remap.
    try std.testing.expectEqual(@as(?usize, 0), resized.old_for_new[0]);
    try std.testing.expect(resized.codec.numClasses() > base.numClasses());

    const ids = try resized.codec.encode(a, "Müller Abc");
    defer a.free(ids);
    const dec = try resized.codec.decode(a, ids, .nfc);
    defer a.free(dec);
    try std.testing.expectEqualStrings("Müller Abc", dec);

    const json_str = try resized.codec.toKrakenJson(a);
    defer a.free(json_str);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json_str, .{});
    defer parsed.deinit();
    const reloaded = try Codec.parseKrakenJson(a, parsed.value, .nfc);
    defer reloaded.deinit(a);
    try std.testing.expectEqual(resized.codec.numClasses(), reloaded.numClasses());
}

test "Kraken multi-code mappings cannot silently alias their first label" {
    const a = std.testing.allocator;
    const p = try std.json.parseFromSlice(std.json.Value, a, "{\"a\":[1,2],\"b\":[1,3]}", .{});
    defer p.deinit();
    try std.testing.expectError(error.UnsupportedCodec, Codec.parseKrakenJson(a, p.value, .nfc));
}
