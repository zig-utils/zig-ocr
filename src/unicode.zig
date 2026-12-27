//! Canonical normalization and simple lowercase mappings for Unicode 17.
const std = @import("std");

pub const Form = enum(u8) {
    nfc = 0,
    nfd = 1,
    none = 2,
};

const data = @import("unicode_data.zig");
fn lookup(table: []const [2]u64, key: u64) ?u64 {
    var lo: usize = 0;
    var hi = table.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (table[mid][0] == key) return table[mid][1];
        if (table[mid][0] < key) lo = mid + 1 else hi = mid;
    }
    return null;
}
fn combiningClass(cp: u21) u8 {
    if (cp < 0x300) return 0;
    return @intCast(lookup(&data.classes, cp) orelse 0);
}
fn decompose(a: std.mem.Allocator, out: *std.ArrayList(u21), cp: u21) std.mem.Allocator.Error!void {
    if (cp >= 0xac00 and cp < 0xac00 + 11172) {
        const idx = cp - 0xac00;
        try out.append(a, 0x1100 + idx / 588);
        try out.append(a, 0x1161 + idx % 588 / 28);
        if (idx % 28 != 0) try out.append(a, 0x11a7 + idx % 28);
        return;
    }
    if (cp >= 128) if (lookup(&data.decompose, cp)) |pair| {
        try decompose(a, out, @intCast(pair >> 21));
        const second: u21 = @truncate(pair);
        if (second != 0) try decompose(a, out, second);
        return;
    };
    try out.append(a, cp);
}
fn lookupCompose(base: u21, comb: u21) ?u21 {
    if (base >= 0x1100 and base < 0x1100 + 19 and comb >= 0x1161 and comb < 0x1161 + 21) return 0xac00 + ((base - 0x1100) * 21 + (comb - 0x1161)) * 28;
    if (base >= 0xac00 and base < 0xac00 + 11172 and (base - 0xac00) % 28 == 0 and comb > 0x11a7 and comb < 0x11a7 + 28) return base + (comb - 0x11a7);
    if (comb < 128) return null;
    return @intCast(lookup(&data.compose, (@as(u64, base) << 21) | comb) orelse return null);
}

pub fn normalize(allocator: std.mem.Allocator, input: []const u8, form: Form) ![]u8 {
    if (form == .none) return allocator.dupe(u8, input);

    // Fast path: pure ASCII is already both NFC and NFD.
    var all_ascii = true;
    for (input) |b| {
        if (b >= 0x80) {
            all_ascii = false;
            break;
        }
    }
    if (all_ascii) return allocator.dupe(u8, input);

    // Step 1: Decompose into codepoints.
    var cps: std.ArrayList(u21) = .empty;
    defer cps.deinit(allocator);

    var i: usize = 0;
    while (i < input.len) {
        const len = std.unicode.utf8ByteSequenceLength(input[i]) catch {
            try cps.append(allocator, 0xFFFD);
            i += 1;
            continue;
        };
        if (i + len > input.len) {
            try cps.append(allocator, 0xFFFD);
            break;
        }
        const cp = std.unicode.utf8Decode(input[i .. i + len]) catch {
            try cps.append(allocator, 0xFFFD);
            i += 1;
            continue;
        };
        i += len;

        try decompose(allocator, &cps, cp);
    }

    // Step 2: Canonical ordering of combining marks.
    var idx: usize = 1;
    while (idx < cps.items.len) : (idx += 1) {
        const cc = combiningClass(cps.items[idx]);
        if (cc == 0) continue;
        var j = idx;
        while (j > 0) {
            const prev_cc = combiningClass(cps.items[j - 1]);
            if (prev_cc == 0 or prev_cc <= cc) break;
            std.mem.swap(u21, &cps.items[j - 1], &cps.items[j]);
            j -= 1;
        }
    }

    // Step 3: Canonical composition for NFC.
    if (form == .nfc and cps.items.len > 1) {
        var write_idx: usize = 0;
        var starter_idx: ?usize = null;
        var last_cc: u8 = 0;

        for (cps.items) |cp| {
            const cc = combiningClass(cp);
            if (starter_idx) |s_idx| {
                const blocked = (last_cc != 0 and last_cc >= cc);
                if (!blocked) {
                    if (lookupCompose(cps.items[s_idx], cp)) |composed| {
                        cps.items[s_idx] = composed;
                        continue;
                    }
                }
            }
            if (cc == 0) {
                starter_idx = write_idx;
                last_cc = 0;
            } else {
                last_cc = cc;
            }
            cps.items[write_idx] = cp;
            write_idx += 1;
        }
        cps.shrinkRetainingCapacity(write_idx);
    }

    // Step 4: Encode back to UTF-8.
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var buf: [4]u8 = undefined;
    for (cps.items) |cp| {
        const n = std.unicode.utf8Encode(cp, &buf) catch continue;
        try out.appendSlice(allocator, buf[0..n]);
    }
    return try out.toOwnedSlice(allocator);
}

pub fn toLowerCodepoint(cp: u21) u21 {
    if (cp < 128) return std.ascii.toLower(@intCast(cp));
    return @intCast(lookup(&data.lower, cp) orelse cp);
}

test "canonical Hangul and recursive compositions" {
    const a = std.testing.allocator;
    const d = try normalize(a, "각Ǻ", .nfd);
    defer a.free(d);
    try std.testing.expectEqualStrings("각A\u{030a}\u{0301}", d);
    const n = try normalize(a, d, .nfc);
    defer a.free(n);
    try std.testing.expectEqualStrings("각Ǻ", n);
}

test "unicode NFC and NFD round-trip German umlauts" {
    const a = std.testing.allocator;
    const nfd = "Abho\u{0308}h Mu\u{0308}ller A\u{0308}rger";
    const nfc = try normalize(a, nfd, .nfc);
    defer a.free(nfc);
    try std.testing.expectEqualStrings("Abhöh Müller Ärger", nfc);

    const back = try normalize(a, nfc, .nfd);
    defer a.free(back);
    try std.testing.expectEqualStrings(nfd, back);
}

test "unicode preserves eszett and ASCII fast path" {
    const a = std.testing.allocator;
    const s = try normalize(a, "Großstraße 12", .nfc);
    defer a.free(s);
    try std.testing.expectEqualStrings("Großstraße 12", s);

    const ascii = try normalize(a, "Zimmer Heinrich", .nfc);
    defer a.free(ascii);
    try std.testing.expectEqualStrings("Zimmer Heinrich", ascii);
}
