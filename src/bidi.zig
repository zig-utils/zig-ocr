//! Implicit Unicode bidirectional ordering for a line of OCR tokens.
//! A token can represent several characters or network IDs. Move it as a
//! unit so its training target and measured time interval stay attached.
//! Plain image lines have no explicit embedding levels or style controls.
const std = @import("std");
const data = @import("bidi_data.zig");
const Class = data.Class;
const none = std.math.maxInt(usize);

fn indexBefore(comptime entries: anytype, cp: u21) usize {
    var lo: usize = 0;
    var hi: usize = entries.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        if (entries[mid][0] <= cp) lo = mid + 1 else hi = mid;
    }
    return lo -| 1;
}

fn direction(cp: u21) Class {
    return data.starts[indexBefore(&data.starts, cp)][1];
}

pub fn containsRtl(text: []const u8) bool {
    const view = std.unicode.Utf8View.init(text) catch return false;
    var iter = view.iterator();
    while (iter.nextCodepoint()) |cp| {
        if (cp < 0x590) continue;
        const kind = direction(cp);
        if (kind == .R or kind == .AL) return true;
    }
    return false;
}

fn firstCodepoint(text: []const u8) u21 {
    if (text.len == 0) return 0;
    const n = std.unicode.utf8ByteSequenceLength(text[0]) catch return 0;
    return std.unicode.utf8Decode(text[0..@min(n, text.len)]) catch 0;
}

const Item = struct {
    kind: Class,
    mark: bool,
    pair: usize = none,
    level: u2 = 0,
};

fn strong(kind: Class) Class {
    return switch (kind) {
        .AN, .EN => .R,
        else => kind,
    };
}

// UAX #9 W1-W7. Numeric separators belong to the number only between
// compatible digits. Arabic letters influence numbers before becoming R.
fn weak(items: []Item, base: Class) void {
    var previous = base;
    var last_strong = base;
    for (items) |*it| {
        if (it.kind == .NSM) it.kind = previous;
        previous = it.kind;
        switch (it.kind) {
            .L, .R, .AL => last_strong = it.kind,
            .EN => if (last_strong == .AL) {
                it.kind = .AN;
            },
            else => {},
        }
        if (it.kind == .AL) it.kind = .R;
    }
    for (1..items.len - 1) |i| {
        const left = items[i - 1].kind;
        if (left != items[i + 1].kind) continue;
        if ((items[i].kind == .CS and (left == .AN or left == .EN)) or
            (items[i].kind == .ES and left == .EN)) items[i].kind = left;
    }
    var i: usize = 0;
    while (i < items.len) {
        if (items[i].kind != .ET) {
            i += 1;
            continue;
        }
        const start = i;
        while (i < items.len and items[i].kind == .ET) i += 1;
        if ((start > 0 and items[start - 1].kind == .EN) or (i < items.len and items[i].kind == .EN)) {
            for (items[start..i]) |*it| it.kind = .EN;
        }
    }
    last_strong = base;
    for (items) |*it| switch (it.kind) {
        .L, .R => last_strong = it.kind,
        .EN => if (last_strong == .L) {
            it.kind = .L;
        },
        .ET, .CS, .ES => it.kind = .ON,
        else => {},
    };
}

// Resolve bracket pairs in opening order (N0), then runs of neutrals
// between equal strong directions or against the base direction (N1/N2).
fn neutrals(items: []Item, base: Class) void {
    var before = base;
    for (items, 0..) |*it, i| {
        if (it.pair != none) {
            var inside: Class = .ON;
            for (items[i + 1 .. it.pair]) |part| {
                const kind = strong(part.kind);
                if (kind != .ON) inside = kind;
                if (inside == base) break;
            }
            if (inside != .ON) {
                it.kind = if (inside == base) base else before;
                items[it.pair].kind = it.kind;
            }
        }
        if (it.kind != .ON) before = strong(it.kind);
    }
    before = base;
    var start: usize = 0;
    for (items, 0..) |it, i| {
        if (it.kind == .ON) continue;
        const after = strong(it.kind);
        for (items[start..i]) |*neutral| neutral.kind = if (before == after) before else base;
        before = after;
        start = i + 1;
    }
    for (items[start..]) |*it| it.kind = base;
}

pub fn reorder(a: std.mem.Allocator, comptime T: type, tokens: []T, ctx: anytype, comptime text: fn (T, @TypeOf(ctx)) []const u8) !void {
    if (tokens.len < 2) return;
    var base: Class = .ON;
    for (tokens) |token| {
        const cp = firstCodepoint(text(token, ctx));
        const kind = direction(cp);
        if (kind == .L) base = .L;
        if (kind == .R or kind == .AL) {
            if (base == .ON) base = .R;
            break;
        }
    } else return;

    const items = try a.alloc(Item, tokens.len);
    defer a.free(items);
    var stack: [63]struct { index: usize, close: u21 } = undefined;
    var depth: usize = 0;
    var overflow = false;
    for (tokens, items, 0..) |token, *it, i| {
        const cp = firstCodepoint(text(token, ctx));
        const kind = direction(cp);
        it.* = .{ .kind = kind, .mark = kind == .NSM };
        if (kind != .ON or overflow) continue;
        const b = data.brackets[indexBefore(&data.brackets, cp)];
        if (b[0] != cp) continue;
        if (b[2]) {
            if (depth == stack.len) {
                overflow = true;
                continue;
            }
            stack[depth] = .{ .index = i, .close = b[1] };
            depth += 1;
        } else {
            var j = depth;
            while (j > 0) {
                j -= 1;
                if (stack[j].close == cp) {
                    items[stack[j].index].pair = i;
                    depth = j;
                    break;
                }
            }
        }
    }
    weak(items, base);
    neutrals(items, base);
    // I1/I2. With implicit direction only, levels range from zero to two.
    for (items) |*it| {
        it.level = if (it.kind == .R) 1 else if (it.kind == .L and base == .L) 0 else 2;
    }
    // Keep separately encoded combining marks with their base (L3).
    var end = items.len;
    while (end > 0) {
        var start = end - 1;
        while (start > 0 and items[start].mark) start -= 1;
        if (items[start].level == 1) std.mem.reverse(T, tokens[start..end]);
        end = start;
    }
    // L2. Reversing level two twice preserves the internal order of digits
    // and Latin passages embedded in a right-to-left line.
    for ([_]u2{ 2, 1 }) |level| {
        var i: usize = 0;
        while (i < items.len) {
            if (items[i].level < level) {
                i += 1;
                continue;
            }
            const start = i;
            while (i < items.len and items[i].level >= level) i += 1;
            std.mem.reverse(T, tokens[start..i]);
        }
    }
}
