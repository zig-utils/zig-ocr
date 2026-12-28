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
        try list.ensureTotalCapacity(allocator, alphabet.len + 1);
        list.appendAssumeCapacity(&.{}); // label 0 = blank

        for (alphabet) |g| {
            if (g.len == 0) continue;
            var exists = false;
            for (list.items[1..]) |existing| {
                if (std.mem.eql(u8, existing, g)) {
                    exists = true;
                    break;
                }
            }
            if (!exists) list.appendAssumeCapacity(try allocator.dupe(u8, g));
        }
        return .{ .labels = try list.toOwnedSlice(allocator), .norm_form = norm_form };
    }

    /// Build a codec from a slice of training transcriptions (extracting every unique UTF-8 codepoint).
    pub fn initFromCorpus(allocator: std.mem.Allocator, texts: []const []const u8, norm_form: unicode.Form) !Codec {
        return initTransferCorpus(allocator, texts, norm_form, null);
    }

    /// Match existing tokens before adding unseen codepoints. In particular
    /// a base token like "ch" must survive a target-only alphabet resize.
    pub fn initTransferCorpus(allocator: std.mem.Allocator, texts: []const []const u8, norm_form: unicode.Form, base: ?Codec) !Codec {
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
                const match = if (base) |b| b.matchText(norm[i..]) else null;
                const len: usize = if (match) |m| m.len else std.unicode.utf8ByteSequenceLength(norm[i]) catch 1;
                if (i + len > norm.len) break;
                const ch = if (match) |m| m.text else norm[i .. i + len];
                i += len;
                if (!seen.contains(ch)) {
                    const owned = try allocator.dupe(u8, ch);
                    errdefer allocator.free(owned);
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

        try unique.insert(allocator, 0, &.{});
        return .{ .labels = try unique.toOwnedSlice(allocator), .norm_form = norm_form };
    }

    /// Training normalization is part of the codec. It is independent
    /// of the reading form requested by an inference client.
    pub fn krakenNormalization(value: ?std.json.Value) !unicode.Form {
        const setting = value orelse return .nfc;
        if (setting == .null) return .none;
        if (setting != .string) return error.InvalidNormalization;
        inline for (std.meta.tags(unicode.Form)) |form| {
            if (std.ascii.eqlIgnoreCase(setting.string, @tagName(form))) return form;
        }
        return error.InvalidNormalization;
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

        try list.ensureTotalCapacity(allocator, count);
        while (lines.next()) |raw| {
            if (list.items.len >= count) break;
            const line = std.mem.trimEnd(u8, raw, "\r");
            if (line.len == 0) continue;
            const end = std.mem.indexOfScalar(u8, line, ' ') orelse line.len;
            const token = line[0..end];
            const label = if (list.items.len == 0 or std.mem.eql(u8, token, "NULL")) "" else if (end == 0) " " else token;
            list.appendAssumeCapacity(try allocator.dupe(u8, label));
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
        var filled: usize = 0;
        errdefer for (out[0..filled]) |label| allocator.free(label);
        for (self.labels, 0..) |label, i| {
            out[i] = try allocator.dupe(u8, label);
            filled += 1;
        }
        return .{ .labels = out, .norm_form = self.norm_form };
    }

    pub inline fn numClasses(self: Codec) usize {
        return self.labels.len;
    }

    const Match = struct {
        text: []const u8,
        len: usize,
        index: u32,

        fn label(self: Match, _: void) []const u8 {
            return self.text;
        }
    };

    fn matchText(self: Codec, remaining: []const u8) ?Match {
        if (self.book) |b| {
            const m = b.match(remaining) orelse return null;
            return .{ .text = b.entries[m.index].text, .len = m.len, .index = m.index };
        }
        var best: Match = .{ .text = "", .len = 0, .index = 0 };
        for (self.labels[1..], 1..) |text, id| {
            if (text.len > best.len and std.mem.startsWith(u8, remaining, text)) best = .{ .text = text, .len = text.len, .index = @intCast(id) };
        }
        return if (best.len == 0) null else best;
    }

    /// Whether the encoder would drop most of this word. Count Unicode
    /// scalars, not bytes or network IDs. A token may span several of either.
    pub fn mostlyUnknown(self: Codec, a: std.mem.Allocator, word: []const u8) !bool {
        const text = try unicode.normalize(a, word, self.norm_form);
        defer a.free(text);
        var missing: usize = 0;
        var known: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            if (self.matchText(text[i..])) |m| {
                known += try std.unicode.utf8CountCodepoints(m.text);
                i += m.len;
            } else {
                missing += 1;
                i += try std.unicode.utf8ByteSequenceLength(text[i]);
            }
        }
        return missing > known;
    }

    /// Encode UTF-8 string into 1-based CTC label IDs (skipping unknown characters cleanly).
    pub fn encode(self: Codec, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        return self.encodeOrdered(allocator, text, false);
    }

    /// CTC training walks the image left to right. Reorder whole tokens
    /// before expanding the ID sequences within them.
    pub fn encodeVisual(self: Codec, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        return self.encodeOrdered(allocator, text, true);
    }

    fn encodeOrdered(self: Codec, allocator: std.mem.Allocator, text: []const u8, comptime visual: bool) ![]u32 {
        const norm = try unicode.normalize(allocator, text, self.norm_form);
        defer allocator.free(norm);

        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);
        var tokens: std.ArrayList(Match) = .empty;
        defer tokens.deinit(allocator);
        var i: usize = 0;
        while (i < norm.len) {
            if (self.matchText(norm[i..])) |m| {
                if (visual) try tokens.append(allocator, m) else try self.appendMatch(allocator, &out, m);
                i += m.len;
            } else {
                const step = std.unicode.utf8ByteSequenceLength(norm[i]) catch 1;
                i += @min(step, norm.len - i);
            }
        }
        if (visual) {
            try @import("../bidi.zig").reorder(allocator, Match, tokens.items, {}, Match.label);
            for (tokens.items) |m| try self.appendMatch(allocator, &out, m);
        }
        return try out.toOwnedSlice(allocator);
    }

    fn appendMatch(self: Codec, a: std.mem.Allocator, out: *std.ArrayList(u32), m: Match) !void {
        if (self.book) |b| try out.appendSlice(a, b.entries[m.index].ids) else try out.append(a, m.index);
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
        try out.appendSlice(allocator, "{\"c2l\":");
        const max_id = try self.appendMap(allocator, &out);
        if (max_id + 1 != self.numClasses()) try out.print(allocator, ",\"num_classes\":{d}", .{self.numClasses()});
        if (self.book) |b| if (b.kind == .tesseract) try out.appendSlice(allocator, ",\"tesseract_recoder\":true");
        try out.append(allocator, '}');
        return try out.toOwnedSlice(allocator);
    }

    /// Kraken passes the metadata value directly to PytorchCodec. Its
    /// keys must all be text tokens, with ID arrays as their values.
    pub fn toKrakenMap(self: Codec, allocator: std.mem.Allocator) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        _ = try self.appendMap(allocator, &out);
        return try out.toOwnedSlice(allocator);
    }

    fn appendMap(self: Codec, allocator: std.mem.Allocator, out: *std.ArrayList(u8)) !u32 {
        try out.append(allocator, '{');
        var max_id: u32 = 0;
        if (self.book) |b| {
            for (b.entries, 0..) |entry, i| {
                if (i > 0) try out.append(allocator, ',');
                try appendJsonString(allocator, out, entry.text);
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
                try appendJsonString(allocator, out, lbl);
                try out.print(allocator, ":[{d}]", .{id});
                max_id = @intCast(id);
            }
        }
        try out.append(allocator, '}');
        return max_id;
    }

    fn mappings(self: Codec, a: std.mem.Allocator) ![]const Mapping {
        if (self.book) |b| return b.entries;
        const ids = try a.alloc(u32, self.labels.len);
        var result: std.ArrayList(Mapping) = .empty;
        for (self.labels[1..], 1..) |text, id| {
            if (text.len == 0) continue;
            ids[id] = @intCast(id);
            try result.append(a, .{ .text = text, .ids = ids[id .. id + 1] });
        }
        return result.items;
    }

    /// Map output rows, not characters. Components shared by several
    /// tokens are copied once. New classes have no pretrained source.
    pub fn resize(self: Codec, allocator: std.mem.Allocator, target: Codec, mode: ResizeMode) !struct { codec: Codec, old_for_new: []?usize } {
        if (mode == .new) {
            const remap = try allocator.alloc(?usize, target.numClasses());
            errdefer allocator.free(remap);
            @memset(remap, null);
            remap[0] = 0;
            return .{ .codec = try target.clone(allocator), .old_for_new = remap };
        }
        var temp = std.heap.ArenaAllocator.init(allocator);
        defer temp.deinit();
        const a = temp.allocator();
        const base = try self.mappings(a);
        var known = std.StringHashMap([]const u32).init(a);
        for (base) |entry| try known.put(entry.text, entry.ids);
        const old_ids = try a.alloc(u32, self.numClasses());
        const new_ids = try a.alloc(u32, target.numClasses());
        @memset(old_ids, 0);
        @memset(new_ids, 0);

        var entries: std.ArrayList(Mapping) = .empty;
        var remap: std.ArrayList(?usize) = .empty;
        try remap.append(a, 0);
        if (mode == .@"union") {
            try entries.appendSlice(a, base);
            for (1..self.numClasses()) |id| try remap.append(a, id);
        }
        for (try target.mappings(a)) |entry| {
            const shared = known.get(entry.text);
            if (shared != null and mode == .@"union") continue;
            const source = shared orelse entry.ids;
            const assigned = if (shared != null) old_ids else new_ids;
            const ids = try a.alloc(u32, source.len);
            for (source, ids) |id, *out| {
                if (assigned[id] == 0) {
                    if (remap.items.len >= 65536) return error.InvalidCodec;
                    assigned[id] = @intCast(remap.items.len);
                    try remap.append(a, if (shared != null) id else null);
                }
                out.* = assigned[id];
            }
            try entries.append(a, .{ .text = entry.text, .ids = ids });
        }
        const tess = (self.book != null and self.book.?.kind == .tesseract) or (target.book != null and target.book.?.kind == .tesseract);
        const result = try initFromMappings(allocator, entries.items, remap.items.len, target.norm_form, if (tess) .tesseract else .kraken);
        errdefer result.deinit(allocator);
        return .{ .codec = result, .old_for_new = try allocator.dupe(?usize, remap.items) };
    }
};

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

test "transfer preserves multi-ID tokens, compacts shared components and initializes new rows" {
    const a = std.testing.allocator;
    const base = try Codec.initFromMappings(a, &.{
        .{ .text = "ch", .ids = &.{ 5, 2 } },
        .{ .text = "x", .ids = &.{ 5, 3, 3 } },
        .{ .text = "y", .ids = &.{4} },
    }, 7, .nfc, .kraken);
    defer base.deinit(a);
    const target = try Codec.initTransferCorpus(a, &.{"chxz"}, .nfc, base);
    defer target.deinit(a);
    const both = try base.resize(a, target, .both);
    defer both.codec.deinit(a);
    defer a.free(both.old_for_new);
    try std.testing.expectEqualSlices(?usize, &.{ 0, 5, 2, 3, null }, both.old_for_new);
    const ids = try both.codec.encode(a, "chxyz");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 1, 3, 3, 4 }, ids);
    const all = try base.resize(a, target, .@"union");
    defer all.codec.deinit(a);
    defer a.free(all.old_for_new);
    try std.testing.expectEqualSlices(?usize, &.{ 0, 1, 2, 3, 4, 5, 6, null }, all.old_for_new);
    const full = try all.codec.encode(a, "chxyz");
    defer a.free(full);
    try std.testing.expectEqualSlices(u32, &.{ 5, 2, 5, 3, 3, 4, 7 }, full);
    const fresh = try target.resize(a, base, .new);
    defer fresh.codec.deinit(a);
    defer a.free(fresh.old_for_new);
    try std.testing.expectEqualSlices(?usize, &.{ 0, null, null, null, null, null, null }, fresh.old_for_new);
    const reset = try fresh.codec.encode(a, "chx");
    defer a.free(reset);
    try std.testing.expectEqualSlices(u32, &.{ 5, 2, 5, 3, 3 }, reset);
}

test "Tesseract aliases, overlaps and unused trailing classes survive export" {
    const a = std.testing.allocator;
    const c = try Codec.initFromMappings(a, &.{
        .{ .text = "é", .ids = &.{1} },
        .{ .text = "a", .ids = &.{ 1, 2 } },
        .{ .text = "b", .ids = &.{ 1, 2 } },
    }, 5, .nfc, .tesseract);
    defer c.deinit(a);
    const bytes = try c.toKrakenJson(a);
    defer a.free(bytes);
    const json = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
    defer json.deinit();
    const copy = try Codec.parseKrakenJson(a, json.value, .nfc);
    defer copy.deinit(a);
    try std.testing.expectEqual(5, copy.numClasses());
    const ids = try copy.encode(a, "éab");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 1, 2, 1, 2 }, ids);
    const text = try copy.decode(a, ids, .nfd);
    defer a.free(text);
    try std.testing.expectEqualStrings("e\u{301}bb", text);
}

test "multi-ID allocation failures release codebooks, clones and remaps" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
        fn exercise(a: std.mem.Allocator) !void {
            const base = try Codec.initFromMappings(a, &.{
                .{ .text = "a", .ids = &.{ 1, 2 } },
                .{ .text = "é", .ids = &.{ 1, 3 } },
            }, 4, .nfc, .kraken);
            defer base.deinit(a);
            const copy = try base.clone(a);
            defer copy.deinit(a);
            const target = try Codec.initTransferCorpus(a, &.{"éax"}, .nfc, copy);
            defer target.deinit(a);
            const res = try copy.resize(a, target, .both);
            defer res.codec.deinit(a);
            defer a.free(res.old_for_new);
            const ids = try res.codec.encode(a, "éax");
            defer a.free(ids);
            const text = try res.codec.decode(a, ids, .nfc);
            defer a.free(text);
        }
    }.exercise, .{});
}

test "a complete Kraken token wins before a malformed suffix" {
    const a = std.testing.allocator;
    const c = try Codec.initFromMappings(a, &.{
        .{ .text = "a", .ids = &.{ 1, 2 } },
        .{ .text = "b", .ids = &.{ 2, 3, 4 } },
    }, 5, .nfc, .kraken);
    defer c.deinit(a);
    const text = try c.decode(a, &.{ 1, 2, 3, 4 }, .nfc);
    defer a.free(text);
    try std.testing.expectEqualStrings("a", text);
    try std.testing.expectError(error.InvalidCodec, Codec.initFromMappings(a, &.{
        .{ .text = "a", .ids = &.{ 1, 2 } },
        .{ .text = "a", .ids = &.{ 2, 3 } },
    }, 4, .nfc, .kraken));
}

test "training orders RTL tokens without reversing digits or component IDs" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "אב", .ids = &.{ 2, 3 } },
        .{ .text = "ג", .ids = &.{4} },
        .{ .text = "1", .ids = &.{5} },
        .{ .text = "2", .ids = &.{6} },
    }, 7, .nfc, .kraken);
    defer codec.deinit(a);
    const logical = try codec.encode(a, "אב12ג");
    defer a.free(logical);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3, 5, 6, 4 }, logical);
    const visual = try codec.encodeVisual(a, "אב12ג");
    defer a.free(visual);
    try std.testing.expectEqualSlices(u32, &.{ 4, 5, 6, 2, 3 }, visual);
}

test "word coverage follows normalized token boundaries, including multi-ID labels" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromMappings(a, &.{
        .{ .text = "ch", .ids = &.{ 1, 2 } },
        .{ .text = "à", .ids = &.{3} },
    }, 4, .nfc, .kraken);
    defer codec.deinit(a);
    try std.testing.expect(!try codec.mostlyUnknown(a, "chαβ"));
    try std.testing.expect(!try codec.mostlyUnknown(a, "a\u{300}β"));
    try std.testing.expect(try codec.mostlyUnknown(a, "chαβγ"));
    try std.testing.expect(try codec.mostlyUnknown(a, "cα"));
}
