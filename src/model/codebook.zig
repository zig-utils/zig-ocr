//! A network emits classes. One text token may consume several of them.
const std = @import("std");
const unicode = @import("../unicode.zig");
const Allocator = std.mem.Allocator;

pub const Mapping = struct {
    text: []const u8,
    ids: []const u32,
};

pub const Kind = enum { kraken, tesseract };

const Node = struct {
    terminal: ?u32 = null,
    first: u32 = 0,
    count: u32 = 0,
    // Minimum remaining frames, accounting for CTC's mandatory blank
    // between consecutive identical components.
    tail: usize = std.math.maxInt(usize),
    after_blank: usize = std.math.maxInt(usize),
};

pub const Book = struct {
    storage: std.heap.ArenaAllocator.State = .{},
    kind: Kind,
    entries: []Mapping,
    singles: [][]u8,
    // Includes blank and every component, even if it has no standalone text.
    used: []bool,
    by_text: std.StringHashMapUnmanaged(u32) = .empty,
    max_bytes: usize = 0,
    nodes: std.ArrayList(Node) = .empty,
    edges: []Edge = &.{},
    multi: bool = false,

    pub const Edge = struct {
        id: u32,
        child: u32,

        fn lessThan(_: void, a: Edge, b: Edge) bool {
            return a.id < b.id;
        }
    };

    pub fn init(allocator: Allocator, entries: []const Mapping, classes: usize, form: unicode.Form, kind: Kind) !*Book {
        if (classes == 0 or classes > 65536) return error.InvalidCodec;
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        const self = try a.create(Book);
        self.* = .{
            .entries = try a.alloc(Mapping, entries.len),
            .singles = try a.alloc([]u8, classes),
            .used = try a.alloc(bool, classes),
            .kind = kind,
        };
        @memset(self.singles, &.{});
        @memset(self.used, false);
        self.used[0] = true;
        // Most tokens contribute one leaf. Reserve the index up front so
        // growing it does not strand earlier buffers in the model arena.
        const size = std.math.cast(u32, entries.len) orelse return error.InvalidCodec;
        try self.by_text.ensureTotalCapacity(a, size);
        try self.nodes.ensureTotalCapacity(a, entries.len + 1);
        try self.nodes.append(a, .{}); // root
        var edges = std.AutoHashMap([2]u32, u32).init(allocator);
        defer edges.deinit();
        var seen = std.StringHashMap(void).init(allocator);
        defer seen.deinit();
        try edges.ensureTotalCapacity(size);
        try seen.ensureTotalCapacity(size);
        var scratch = std.heap.ArenaAllocator.init(allocator);
        defer scratch.deinit();
        for (entries, 0..) |entry, i| {
            if ((try seen.getOrPut(entry.text)).found_existing) return error.InvalidCodec;
            if (entry.ids.len == 0 or entry.text.len == 0 or !std.unicode.utf8ValidateSlice(entry.text)) return error.InvalidCodec;
            const text = try a.dupe(u8, entry.text);
            self.entries[i] = .{ .text = text, .ids = try a.dupe(u32, entry.ids) };
            _ = scratch.reset(.retain_capacity);
            const key = try unicode.normalize(scratch.allocator(), text, form);
            const normalized = if (std.mem.eql(u8, key, text)) text else try a.dupe(u8, key);
            self.max_bytes = @max(self.max_bytes, normalized.len);
            const slot = try self.by_text.getOrPut(a, normalized);
            // Canonically equivalent keys may occur in the same model. Prefer
            // the exact spelling of the normalized input for encoding.
            if (!slot.found_existing or normalized.ptr == text.ptr) slot.value_ptr.* = @intCast(i);

            var node: u32 = 0;
            var remaining = entry.ids.len;
            for (entry.ids[1..], entry.ids[0 .. entry.ids.len - 1]) |id, prev| {
                if (id == prev) remaining += 1;
            }
            for (entry.ids, 0..) |id, j| {
                if (id == 0 or id >= classes) return error.InvalidCodec;
                self.used[id] = true;
                if (kind == .kraken and self.nodes.items[node].terminal != null) return error.InvalidCodec;
                const edge = try edges.getOrPut(.{ node, id });
                if (!edge.found_existing) {
                    self.nodes.items[node].count += 1;
                    edge.value_ptr.* = @intCast(self.nodes.items.len);
                    try self.nodes.append(a, .{});
                }
                node = edge.value_ptr.*;
                remaining -= 1;
                if (j > 0 and entry.ids[j - 1] == id) remaining -= 1;
                const n = &self.nodes.items[node];
                n.tail = @min(n.tail, remaining);
                const repeat = j + 1 < entry.ids.len and entry.ids[j + 1] == id;
                n.after_blank = @min(n.after_blank, remaining - @as(usize, @intFromBool(repeat)));
            }
            const end = &self.nodes.items[node];
            if (kind == .kraken and (end.count != 0 or end.terminal != null)) return error.InvalidCodec;
            // Tesseract's decoder uses the last unichar for identical codes.
            end.terminal = @intCast(i);
            if (entry.ids.len == 1) self.singles[entry.ids[0]] = text else self.multi = true;
        }
        // Freeze the construction map into sorted adjacency lists. Ascending
        // class order preserves the beam's tie handling without probing the
        // entire alphabet for every partial character.
        self.edges = try a.alloc(Edge, edges.count());
        var offset: u32 = 0;
        for (self.nodes.items) |*node| {
            node.first = offset;
            offset += node.count;
            node.count = 0;
        }
        var it = edges.iterator();
        while (it.next()) |edge| {
            const parent, const id = edge.key_ptr.*;
            const node = &self.nodes.items[parent];
            self.edges[node.first + node.count] = .{ .id = id, .child = edge.value_ptr.* };
            node.count += 1;
        }
        for (self.nodes.items) |node| {
            if (node.count > 1) std.mem.sort(Edge, self.edges[node.first..][0..node.count], {}, Edge.lessThan);
        }
        self.storage = arena.state;
        return self;
    }

    pub fn deinit(self: *const Book, allocator: Allocator) void {
        self.storage.promote(allocator).deinit();
    }

    pub fn match(self: *const Book, text: []const u8) ?struct { index: u32, len: usize } {
        var n = @min(text.len, self.max_bytes);
        while (n > 0) : (n -= 1) {
            if (self.by_text.get(text[0..n])) |index| return .{ .index = index, .len = n };
        }
        return null;
    }

    pub fn child(self: *const Book, node: u32, id: u32) ?u32 {
        var edges = self.outgoing(node);
        while (edges.len != 0) {
            const mid = edges.len / 2;
            if (edges[mid].id == id) return edges[mid].child;
            edges = if (edges[mid].id < id) edges[mid + 1 ..] else edges[0..mid];
        }
        return null;
    }

    pub fn outgoing(self: *const Book, node: u32) []const Edge {
        const n = self.nodes.items[node];
        return self.edges[n.first..][0..n.count];
    }

    pub fn fits(self: *const Book, edge: Edge, frames: usize) bool {
        return self.nodes.items[edge.child].tail <= frames;
    }

    pub fn terminal(self: *const Book, node: u32) ?u32 {
        return self.nodes.items[node].terminal;
    }

    pub fn canFinish(self: *const Book, states: []const u32, frames: usize, blank: bool) bool {
        for (states) |state| {
            if (state == 0) return true;
            const n = self.nodes.items[state];
            if ((if (blank) n.after_blank else n.tail) <= frames) return true;
        }
        return false;
    }

    pub fn canExtend(self: *const Book, states: []const u32, id: u32, frames: usize) bool {
        for (states) |state| {
            const node = self.child(state, id) orelse continue;
            if (self.nodes.items[node].tail <= frames) return true;
        }
        return false;
    }

    /// Keep every valid token boundary. Root means the prefix can end here.
    /// An ID sequence uniquely identifies these states even if multiple CTC
    /// alignments contribute probability to the same beam.
    pub fn advance(self: *const Book, a: Allocator, states: []const u32, id: u32) ![]const u32 {
        const result = try a.alloc(u32, states.len + 1);
        result[0] = 0;
        var n: usize = 1;
        var complete = false;
        for (states) |state| {
            const child_node = self.child(state, id) orelse continue;
            if (self.terminal(child_node) != null) complete = true;
            if (self.branches(child_node)) {
                result[n] = child_node;
                n += 1;
            }
        }
        return result[@intFromBool(!complete)..n];
    }

    pub fn branches(self: *const Book, node: u32) bool {
        return self.nodes.items[node].count != 0;
    }

    pub const Step = struct {
        index: ?u32 = null,
        next: usize = 0,
        missed: usize = 0,
        tokens: usize = 0,
    };

    /// Kraken consumes a complete code as soon as it matches, advancing
    /// one class over unrecognized input. Tesseract codes can be prefixes
    /// of each other, so the longest local match can strand a valid suffix.
    /// Cover as many IDs as possible, then minimize token count, breaking
    /// ties in favor of the longest leftmost code.
    pub fn plan(self: *const Book, a: Allocator, ids: []const u32) ![]Step {
        const steps = try a.alloc(Step, ids.len + 1);
        steps[ids.len] = .{};
        var pos = ids.len;
        while (pos > 0) {
            pos -= 1;
            const best = &steps[pos];
            best.* = .{ .next = pos + 1, .missed = steps[pos + 1].missed + 1, .tokens = steps[pos + 1].tokens };
            var node: u32 = 0;
            for (ids[pos..], pos + 1..) |id, next| {
                node = self.child(node, id) orelse break;
                if (self.terminal(node)) |index| {
                    const rest = steps[next];
                    if (self.kind == .kraken or rest.missed < best.missed or (rest.missed == best.missed and rest.tokens + 1 <= best.tokens)) {
                        best.* = .{ .index = index, .next = next, .missed = rest.missed, .tokens = rest.tokens + 1 };
                    }
                }
                if (!self.branches(node)) break;
            }
        }
        return steps;
    }
};
