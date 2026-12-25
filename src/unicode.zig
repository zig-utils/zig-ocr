//! Pure-Zig UTF-8 NFC & NFD Unicode normalization for Latin, German, and
//! historical European diacritic scripts (zero ICU dependency).
const std = @import("std");

pub const Form = enum(u8) {
    nfc = 0,
    nfd = 1,
    none = 2,
};

const Decomp = struct {
    composed: u21,
    base: u21,
    comb: u21,
};

// Complete canonical composition/decomposition pairs for Latin-1 Supplement &
// Latin Extended-A/B characters common across German, French, Czech, Polish,
// Scandinavian, and historical archival corpora.
const decomp_table = [_]Decomp{
    // Grave (U+0300)
    .{ .composed = 0x00C0, .base = 'A', .comb = 0x0300 },
    .{ .composed = 0x00C8, .base = 'E', .comb = 0x0300 },
    .{ .composed = 0x00CC, .base = 'I', .comb = 0x0300 },
    .{ .composed = 0x00D2, .base = 'O', .comb = 0x0300 },
    .{ .composed = 0x00D9, .base = 'U', .comb = 0x0300 },
    .{ .composed = 0x00E0, .base = 'a', .comb = 0x0300 },
    .{ .composed = 0x00E8, .base = 'e', .comb = 0x0300 },
    .{ .composed = 0x00EC, .base = 'i', .comb = 0x0300 },
    .{ .composed = 0x00F2, .base = 'o', .comb = 0x0300 },
    .{ .composed = 0x00F9, .base = 'u', .comb = 0x0300 },
    // Acute (U+0301)
    .{ .composed = 0x00C1, .base = 'A', .comb = 0x0301 },
    .{ .composed = 0x00C9, .base = 'E', .comb = 0x0301 },
    .{ .composed = 0x00CD, .base = 'I', .comb = 0x0301 },
    .{ .composed = 0x00D3, .base = 'O', .comb = 0x0301 },
    .{ .composed = 0x00DA, .base = 'U', .comb = 0x0301 },
    .{ .composed = 0x00DD, .base = 'Y', .comb = 0x0301 },
    .{ .composed = 0x00E1, .base = 'a', .comb = 0x0301 },
    .{ .composed = 0x00E9, .base = 'e', .comb = 0x0301 },
    .{ .composed = 0x00ED, .base = 'i', .comb = 0x0301 },
    .{ .composed = 0x00F3, .base = 'o', .comb = 0x0301 },
    .{ .composed = 0x00FA, .base = 'u', .comb = 0x0301 },
    .{ .composed = 0x00FD, .base = 'y', .comb = 0x0301 },
    .{ .composed = 0x0106, .base = 'C', .comb = 0x0301 },
    .{ .composed = 0x0107, .base = 'c', .comb = 0x0301 },
    .{ .composed = 0x0143, .base = 'N', .comb = 0x0301 },
    .{ .composed = 0x0144, .base = 'n', .comb = 0x0301 },
    .{ .composed = 0x015A, .base = 'S', .comb = 0x0301 },
    .{ .composed = 0x015B, .base = 's', .comb = 0x0301 },
    .{ .composed = 0x0179, .base = 'Z', .comb = 0x0301 },
    .{ .composed = 0x017A, .base = 'z', .comb = 0x0301 },
    // Circumflex (U+0302)
    .{ .composed = 0x00C2, .base = 'A', .comb = 0x0302 },
    .{ .composed = 0x00CA, .base = 'E', .comb = 0x0302 },
    .{ .composed = 0x00CE, .base = 'I', .comb = 0x0302 },
    .{ .composed = 0x00D4, .base = 'O', .comb = 0x0302 },
    .{ .composed = 0x00DB, .base = 'U', .comb = 0x0302 },
    .{ .composed = 0x00E2, .base = 'a', .comb = 0x0302 },
    .{ .composed = 0x00EA, .base = 'e', .comb = 0x0302 },
    .{ .composed = 0x00EE, .base = 'i', .comb = 0x0302 },
    .{ .composed = 0x00F4, .base = 'o', .comb = 0x0302 },
    .{ .composed = 0x00FB, .base = 'u', .comb = 0x0302 },
    // Tilde (U+0303)
    .{ .composed = 0x00C3, .base = 'A', .comb = 0x0303 },
    .{ .composed = 0x00D1, .base = 'N', .comb = 0x0303 },
    .{ .composed = 0x00D5, .base = 'O', .comb = 0x0303 },
    .{ .composed = 0x00E3, .base = 'a', .comb = 0x0303 },
    .{ .composed = 0x00F1, .base = 'n', .comb = 0x0303 },
    .{ .composed = 0x00F5, .base = 'o', .comb = 0x0303 },
    // Macron (U+0304)
    .{ .composed = 0x0100, .base = 'A', .comb = 0x0304 },
    .{ .composed = 0x0101, .base = 'a', .comb = 0x0304 },
    .{ .composed = 0x0112, .base = 'E', .comb = 0x0304 },
    .{ .composed = 0x0113, .base = 'e', .comb = 0x0304 },
    .{ .composed = 0x012A, .base = 'I', .comb = 0x0304 },
    .{ .composed = 0x012B, .base = 'i', .comb = 0x0304 },
    .{ .composed = 0x014C, .base = 'O', .comb = 0x0304 },
    .{ .composed = 0x014D, .base = 'o', .comb = 0x0304 },
    .{ .composed = 0x016A, .base = 'U', .comb = 0x0304 },
    .{ .composed = 0x016B, .base = 'u', .comb = 0x0304 },
    // Diaeresis / Umlaut (U+0308) — critical for German ÄÖÜäöü
    .{ .composed = 0x00C4, .base = 'A', .comb = 0x0308 },
    .{ .composed = 0x00CB, .base = 'E', .comb = 0x0308 },
    .{ .composed = 0x00CF, .base = 'I', .comb = 0x0308 },
    .{ .composed = 0x00D6, .base = 'O', .comb = 0x0308 },
    .{ .composed = 0x00DC, .base = 'U', .comb = 0x0308 },
    .{ .composed = 0x0178, .base = 'Y', .comb = 0x0308 },
    .{ .composed = 0x00E4, .base = 'a', .comb = 0x0308 },
    .{ .composed = 0x00EB, .base = 'e', .comb = 0x0308 },
    .{ .composed = 0x00EF, .base = 'i', .comb = 0x0308 },
    .{ .composed = 0x00F6, .base = 'o', .comb = 0x0308 },
    .{ .composed = 0x00FC, .base = 'u', .comb = 0x0308 },
    .{ .composed = 0x00FF, .base = 'y', .comb = 0x0308 },
    // Ring above (U+030A)
    .{ .composed = 0x00C5, .base = 'A', .comb = 0x030A },
    .{ .composed = 0x00E5, .base = 'a', .comb = 0x030A },
    .{ .composed = 0x016E, .base = 'U', .comb = 0x030A },
    .{ .composed = 0x016F, .base = 'u', .comb = 0x030A },
    // Caron (U+030C)
    .{ .composed = 0x010C, .base = 'C', .comb = 0x030C },
    .{ .composed = 0x010D, .base = 'c', .comb = 0x030C },
    .{ .composed = 0x010E, .base = 'D', .comb = 0x030C },
    .{ .composed = 0x010F, .base = 'd', .comb = 0x030C },
    .{ .composed = 0x011A, .base = 'E', .comb = 0x030C },
    .{ .composed = 0x011B, .base = 'e', .comb = 0x030C },
    .{ .composed = 0x0147, .base = 'N', .comb = 0x030C },
    .{ .composed = 0x0148, .base = 'n', .comb = 0x030C },
    .{ .composed = 0x0158, .base = 'R', .comb = 0x030C },
    .{ .composed = 0x0159, .base = 'r', .comb = 0x030C },
    .{ .composed = 0x0160, .base = 'S', .comb = 0x030C },
    .{ .composed = 0x0161, .base = 's', .comb = 0x030C },
    .{ .composed = 0x0164, .base = 'T', .comb = 0x030C },
    .{ .composed = 0x0165, .base = 't', .comb = 0x030C },
    .{ .composed = 0x017D, .base = 'Z', .comb = 0x030C },
    .{ .composed = 0x017E, .base = 'z', .comb = 0x030C },
    // Cedilla (U+0327) & Ogonek (U+0328)
    .{ .composed = 0x00C7, .base = 'C', .comb = 0x0327 },
    .{ .composed = 0x00E7, .base = 'c', .comb = 0x0327 },
    .{ .composed = 0x0104, .base = 'A', .comb = 0x0328 },
    .{ .composed = 0x0105, .base = 'a', .comb = 0x0328 },
    .{ .composed = 0x0118, .base = 'E', .comb = 0x0328 },
    .{ .composed = 0x0119, .base = 'e', .comb = 0x0328 },
    // Dot above (U+0307)
    .{ .composed = 0x017B, .base = 'Z', .comb = 0x0307 },
    .{ .composed = 0x017C, .base = 'z', .comb = 0x0307 },
};

fn combiningClass(cp: u21) u8 {
    return switch (cp) {
        0x0300...0x0314, 0x033E, 0x0342...0x0344 => 230, // Above
        0x0316...0x0320, 0x0323...0x0326, 0x0329...0x0333 => 220, // Below
        0x0327, 0x0328 => 202, // Attached below
        else => 0,
    };
}

fn lookupDecomp(cp: u21) ?Decomp {
    for (decomp_table) |entry| {
        if (entry.composed == cp) return entry;
    }
    return null;
}

fn lookupCompose(base: u21, comb: u21) ?u21 {
    for (decomp_table) |entry| {
        if (entry.base == base and entry.comb == comb) return entry.composed;
    }
    return null;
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

        if (lookupDecomp(cp)) |d| {
            try cps.append(allocator, d.base);
            try cps.append(allocator, d.comb);
        } else {
            try cps.append(allocator, cp);
        }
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

/// Lowercase ASCII + common Latin-1/German uppercase letters for case-insensitive metrics.
pub fn toLowerCodepoint(cp: u21) u21 {
    if (cp >= 'A' and cp <= 'Z') return cp + 32;
    if (cp >= 0x00C0 and cp <= 0x00D6) return cp + 32; // À..Ö -> à..ö
    if (cp >= 0x00D8 and cp <= 0x00DE) return cp + 32; // Ø..Þ -> ø..þ
    return switch (cp) {
        0x0178 => 0x00FF,
        0x010C => 0x010D,
        0x0160 => 0x0161,
        0x017D => 0x017E,
        0x1E9E => 0x00DF, // ẞ -> ß
        else => cp,
    };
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
