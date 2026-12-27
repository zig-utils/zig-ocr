//! Unified character codec supporting Kraken `PytorchCodec` (`c2l`/`l2c` JSON),
//! Tesseract `LSTM_UNICHARSET`, NFC/NFD normalization, and `--resize union|both|new`
//! transfer-learning alphabet remapping (CTC blank is always label 0).
const std = @import("std");
const unicode = @import("../unicode.zig");

const codebook = @import("codebook.zig");
pub const Mapping = codebook.Mapping;
pub const ResizeMode = enum {
    @"union",
    both,
    new,
};

pub const Codec = struct {
    /// Singleton lookup indexed by network class. Blank and components
    /// without a standalone reading have an empty string.
    labels: [][]u8,
    norm_form: unicode.Form = .nfc,
    book: ?*const codebook.Book = null,

    pub fn initFromMappings(a: std.mem.Allocator, entries: []const Mapping, classes: usize, form: unicode.Form, kind: codebook.Kind) !Codec {
        const book = try codebook.Book.init(a, entries, classes, form, kind);
        return .{ .labels = book.singles, .book = book, .norm_form = form };
    }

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
        const obj = json_val.object;
        const wrapped = if (obj.get("c2l")) |v| v == .object else false;
        const map = if (wrapped) obj.get("c2l").?.object else obj;
        var temp = std.heap.ArenaAllocator.init(allocator);
        defer temp.deinit();
        const a = temp.allocator();
        var entries: std.ArrayList(Mapping) = .empty;
        var classes: usize = 1;
        var it = map.iterator();
        while (it.next()) |entry| {
            const v = entry.value_ptr.*;
            const values: []const std.json.Value = if (v == .array) v.array.items else &.{v};
            if (values.len == 0) return error.InvalidCodec;
            const ids = try a.alloc(u32, values.len);
            for (values, ids) |value, *id| {
                if (value != .integer or value.integer <= 0 or value.integer > 65535) return error.InvalidCodec;
                id.* = @intCast(value.integer);
                classes = @max(classes, id.* + 1);
            }
            try entries.append(a, .{ .text = entry.key_ptr.*, .ids = ids });
        }
        var kind: codebook.Kind = .kraken;
        if (wrapped) {
            if (obj.get("num_classes")) |n| {
                if (n != .integer or n.integer < classes or n.integer > 65536) return error.InvalidCodec;
                classes = @intCast(n.integer);
            }
            if (obj.get("tesseract_recoder")) |flag| {
                if (flag != .bool) return error.InvalidCodec;
                if (flag.bool) kind = .tesseract;
            }
        }
        return initFromMappings(allocator, entries.items, classes, norm_form, kind);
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
        if (self.book) |b| return b.deinit(allocator);
        for (self.labels) |s| allocator.free(s);
        allocator.free(self.labels);
    }

    pub fn clone(self: Codec, allocator: std.mem.Allocator) !Codec {
        if (self.book) |b| return initFromMappings(allocator, b.entries, self.labels.len, self.norm_form, b.kind);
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
            if (self.book) |b| {
                if (b.match(norm[i..])) |m| {
                    try out.appendSlice(allocator, b.entries[m.index].ids);
                    i += m.len;
                    continue;
                }
            } else for (self.labels[1..], 1..) |lbl, id| {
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
        if (self.book) |b| if (b.multi) {
            const steps = try b.plan(allocator, ids);
            defer allocator.free(steps);
            var i: usize = 0;
            while (i < ids.len) : (i = steps[i].next) {
                if (steps[i].index) |idx| try raw.appendSlice(allocator, b.entries[idx].text);
            }
            return unicode.normalize(allocator, raw.items, out_form);
        };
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
        var max_id: u32 = 0;
        if (self.book) |b| {
            for (b.entries, 0..) |entry, i| {
                if (i > 0) try out.append(allocator, ',');
                try appendJsonString(allocator, &out, entry.text);
                try out.appendSlice(allocator, ":[");
                for (entry.ids, 0..) |id, j| {
                    if (j > 0) try out.append(allocator, ',');
                    try out.print(allocator, "{d}", .{id});
                    max_id = @max(max_id, id);
                }
                try out.append(allocator, ']');
            }
        } else {
            for (self.labels[1..], 1..) |lbl, id| {
                if (lbl.len == 0) continue;
                if (max_id > 0) try out.append(allocator, ',');
                try appendJsonString(allocator, &out, lbl);
                try out.print(allocator, ":[{d}]", .{id});
                max_id = @intCast(id);
            }
        }
        try out.append(allocator, '}');
        if (max_id + 1 != self.numClasses()) try out.print(allocator, ",\"num_classes\":{d}", .{self.numClasses()});
        if (self.book) |b| if (b.kind == .tesseract) try out.appendSlice(allocator, ",\"tesseract_recoder\":true");
        try out.append(allocator, '}');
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

test "Kraken shared prefixes, repeated classes, Unicode and sparse JSON round trip" {
    const a = std.testing.allocator;
    const p = try std.json.parseFromSlice(std.json.Value, a,
        \\{"a":[1,2],"ab":[1,12,12],"é":4}
    , .{});
    defer p.deinit();
    const c = try Codec.parseKrakenJson(a, p.value, .nfc);
    defer c.deinit(a);
    const json = try c.toKrakenJson(a);
    defer a.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer parsed.deinit();
    const copy = try Codec.parseKrakenJson(a, parsed.value, .nfc);
    defer copy.deinit(a);
    try std.testing.expectEqual(13, copy.numClasses());
    const ids = try copy.encode(a, "ab?ae\u{301}");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 12, 12, 1, 2, 4 }, ids);
    const text = try copy.decode(a, &.{ 99, 1, 12, 12, 1, 2, 4, 1 }, .nfc);
    defer a.free(text);
    try std.testing.expectEqualStrings("abaé", text);
}

test "Kraken rejects invalid components, duplicate codes and ambiguous boundaries" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "[]", "[1,0]", "[-1]", "[1,65536]", "[2,null]", "[1.2]", "[1]", "[1,2]", "[1,2,3]" }) |value| {
        const json = try std.fmt.allocPrint(a, "{{\"a\":[1,2],\"b\":{s}}}", .{value});
        defer a.free(json);
        const p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer p.deinit();
        try std.testing.expectError(error.InvalidCodec, Codec.parseKrakenJson(a, p.value, .nfc));
    }
}
