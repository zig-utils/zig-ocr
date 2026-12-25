//! Post-processing utilities: NFC/NFD normalization, whitespace collapse,
//! and archival NSDAP card form-furniture stripping (exact port of `cleanHtrNameReading`).
const std = @import("std");
const unicode = @import("../unicode.zig");

/// Collapse repeated whitespace into single spaces and trim leading/trailing whitespace.
pub fn normalizeWhitespace(allocator: std.mem.Allocator, input: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var prev_space = true;
    for (input) |c| {
        const ws = (c == ' ' or c == '\t' or c == '\n' or c == '\r');
        if (ws) {
            if (!prev_space) {
                try out.append(allocator, ' ');
                prev_space = true;
            }
        } else {
            try out.append(allocator, c);
            prev_space = false;
        }
    }
    if (out.items.len > 0 and out.items[out.items.len - 1] == ' ') _ = out.pop();
    return try out.toOwnedSlice(allocator);
}

/// Strip printed NSDAP form furniture (`Name:`, `me:`, `e:`, inline `Vorname:` /
/// `First name`, trailing `Wohnung:` / `Wohnu` / `Ortsgr.` / `Wo`) while preserving
/// German umlauts, `ß`, and nobiliary particles (`von`, `zu`).
pub fn cleanFormNameReading(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    const nfc = try unicode.normalize(allocator, raw, .nfc);
    defer allocator.free(nfc);
    const collapsed = try normalizeWhitespace(allocator, nfc);
    defer allocator.free(collapsed);

    var s: []const u8 = collapsed;

    // 1. Strip leading form label prefix: `^(?:(?:na|a)?me|[a-zäöü]{1,2})\s*[:;,]+\s*`
    if (stripLeadingLabelPrefix(s)) |after| s = after;

    // 2. Remove inline `Vorname[:.;,]?`, `First name[:.;,]?`, and isolated punctuation debris tokens.
    const mid = try stripInlineFormTokens(allocator, s);
    defer allocator.free(mid);
    s = mid;

    // 3. Strip trailing adjacent-column bleed (`Wohnung`, `Wohnu`, `Wohn`, `Woh`, `Wohr`, `Ortsgr`, `Wo`)
    //    repeatedly in case trailing debris sat after it.
    var prev_len: usize = s.len + 1;
    while (s.len < prev_len) {
        prev_len = s.len;
        s = stripTrailingColumnToken(s);
    }

    // 4. Trim edge punctuation & normalize spaces one final time.
    s = std.mem.trim(u8, s, " .,:;-/|=&_~'\"");
    return normalizeWhitespace(allocator, s);
}

fn isLetterOrUmlautByte(c: u8) bool {
    return std.ascii.isAlphabetic(c) or c >= 0x80;
}

fn hasAnyLetter(tok: []const u8) bool {
    var i: usize = 0;
    while (i < tok.len) {
        const b = tok[i];
        if (std.ascii.isAlphabetic(b)) return true;
        if (b >= 0xC0) {
            const step = std.unicode.utf8ByteSequenceLength(b) catch 1;
            const end = @min(tok.len, i + step);
            const cp = std.unicode.utf8Decode(tok[i..end]) catch 0;
            // Latin-1 Supplement / Latin Extended letters (ÄÖÜäöüß etc.), NOT quotes/dashes (0x2013..0x2022)
            if ((cp >= 0x00C0 and cp <= 0x024F) and cp != 0x00D7 and cp != 0x00F7) return true;
            i = end;
        } else {
            i += 1;
        }
    }
    return false;
}

fn stripLeadingLabelPrefix(s: []const u8) ?[]const u8 {
    // Look for first `:` `;` `,` within first 10 bytes.
    const max_scan = @min(s.len, 10);
    var punct_idx: ?usize = null;
    for (0..max_scan) |i| {
        if (s[i] == ':' or s[i] == ';' or s[i] == ',') {
            punct_idx = i;
            break;
        }
    }
    const pi = punct_idx orelse return null;
    const punct = s[pi];
    const head = std.mem.trim(u8, s[0..pi], " ");
    if (head.len == 0) return null;

    var match = std.ascii.eqlIgnoreCase(head, "name") or
        std.ascii.eqlIgnoreCase(head, "ame") or
        std.ascii.eqlIgnoreCase(head, "me");
    if (!match and (punct == ':' or punct == ';')) {
        // 1-2 UTF-8 letters followed by `:` or `;` (e.g. `e:`, `Ae:`, `ä:`), NEVER stripping `Dr,` / `v,`!
        var cp_count: usize = 0;
        var all_alpha = true;
        var i: usize = 0;
        while (i < head.len) {
            const step = std.unicode.utf8ByteSequenceLength(head[i]) catch {
                all_alpha = false;
                break;
            };
            if (!isLetterOrUmlautByte(head[i])) all_alpha = false;
            cp_count += 1;
            i += @min(step, head.len - i);
        }
        if (all_alpha and cp_count >= 1 and cp_count <= 2) match = true;
    }
    if (!match) return null;

    var rest = pi;
    while (rest < s.len and (s[rest] == ':' or s[rest] == ';' or s[rest] == ',' or s[rest] == ' ')) rest += 1;
    return s[rest..];
}

fn stripInlineFormTokens(allocator: std.mem.Allocator, s: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var tokens: std.ArrayList([]const u8) = .empty;
    defer tokens.deinit(allocator);
    var it = std.mem.tokenizeScalar(u8, s, ' ');
    while (it.next()) |tok| try tokens.append(allocator, tok);

    var i: usize = 0;
    while (i < tokens.items.len) {
        const t = tokens.items[i];
        const bare = std.mem.trimEnd(u8, t, ".:;,");
        if (std.ascii.eqlIgnoreCase(bare, "vorname")) {
            i += 1;
            continue;
        }
        if (std.ascii.eqlIgnoreCase(bare, "first") and i + 1 < tokens.items.len) {
            const next_bare = std.mem.trimEnd(u8, tokens.items[i + 1], ".:;,");
            if (std.ascii.eqlIgnoreCase(next_bare, "name")) {
                i += 2;
                continue;
            }
        }
        // Drop standalone OCR punctuation/dash/quote debris tokens containing zero letters (`=&`, `‘—`, `2——`, `/`, `‚`)
        if (!hasAnyLetter(t)) {
            i += 1;
            continue;
        }
        // Strip leading stray comma/quote debris glued directly onto a name token (e.g. `,‚Fraäz` -> `Fraäz`)
        var clean_tok = t;
        while (clean_tok.len > 0) {
            if (clean_tok[0] == ',' or clean_tok[0] == '.' or clean_tok[0] == ';' or clean_tok[0] == '=' or clean_tok[0] == '\'') {
                clean_tok = clean_tok[1..];
            } else if (std.mem.startsWith(u8, clean_tok, "‚") or std.mem.startsWith(u8, clean_tok, "„") or std.mem.startsWith(u8, clean_tok, "‘")) {
                clean_tok = clean_tok[3..];
            } else break;
        }
        if (clean_tok.len == 0 or !hasAnyLetter(clean_tok)) {
            i += 1;
            continue;
        }
        // Split glued honorifics like `Dr.Helmut` / `Dr,Helmut` -> `Dr. Helmut` / `Dr, Helmut`
        if (clean_tok.len >= 5 and
            (std.ascii.startsWithIgnoreCase(clean_tok, "dr.") or std.ascii.startsWithIgnoreCase(clean_tok, "dr,")) and
            isLetterOrUmlautByte(clean_tok[3]))
        {
            if (out.items.len > 0) try out.append(allocator, ' ');
            try out.appendSlice(allocator, clean_tok[0..3]);
            try out.append(allocator, ' ');
            try out.appendSlice(allocator, clean_tok[3..]);
            i += 1;
            continue;
        }
        // Split comma-joined `Surname,GivenName` tokens (e.g. `Zimmer,Franz` -> `Zimmer Franz`)
        // while keeping honorifics like `Dr,` intact.
        if (std.mem.indexOfScalar(u8, clean_tok, ',')) |comma_i| {
            if (comma_i >= 3 and comma_i + 1 < clean_tok.len) {
                const left = std.mem.trimEnd(u8, clean_tok[0..comma_i], ",.;:");
                const right = std.mem.trimStart(u8, clean_tok[comma_i + 1 ..], ",.;: ");
                if (left.len > 0 and hasAnyLetter(left)) {
                    if (out.items.len > 0) try out.append(allocator, ' ');
                    try out.appendSlice(allocator, left);
                }
                if (right.len > 0 and hasAnyLetter(right)) {
                    if (out.items.len > 0) try out.append(allocator, ' ');
                    try out.appendSlice(allocator, right);
                }
                i += 1;
                continue;
            }
        }
        if (out.items.len > 0) try out.append(allocator, ' ');
        try out.appendSlice(allocator, clean_tok);
        i += 1;
    }
    return try out.toOwnedSlice(allocator);
}

fn stripTrailingColumnToken(s: []const u8) []const u8 {
    const trimmed = std.mem.trimEnd(u8, s, " ");
    const last_sp = std.mem.lastIndexOfScalar(u8, trimmed, ' ') orelse return trimmed;
    const prefix = std.mem.trimEnd(u8, trimmed[0..last_sp], " ");
    const tail = std.mem.trimEnd(u8, trimmed[last_sp + 1 ..], ".:;,/-");
    const drop = std.ascii.eqlIgnoreCase(tail, "wohnung") or
        std.ascii.eqlIgnoreCase(tail, "wohnun") or
        std.ascii.eqlIgnoreCase(tail, "wohnu") or
        std.ascii.eqlIgnoreCase(tail, "wohn") or
        std.ascii.eqlIgnoreCase(tail, "wohr") or
        std.ascii.eqlIgnoreCase(tail, "wohm") or
        std.ascii.eqlIgnoreCase(tail, "woh") or
        std.ascii.eqlIgnoreCase(tail, "wol") or
        std.ascii.eqlIgnoreCase(tail, "wwol") or
        std.ascii.eqlIgnoreCase(tail, "wom") or
        std.ascii.eqlIgnoreCase(tail, "qom") or
        std.ascii.eqlIgnoreCase(tail, "ortsgr") or
        std.ascii.eqlIgnoreCase(tail, "ortser") or
        std.ascii.eqlIgnoreCase(tail, "ortzer") or
        std.ascii.eqlIgnoreCase(tail, "orts") or
        std.ascii.eqlIgnoreCase(tail, "wo") or
        // Isolated trailing vertical-rule slash misread (`ı`, `i`, `l`, `I`) after at least 2 real words
        (std.mem.indexOfScalar(u8, prefix, ' ') != null and
            (std.mem.eql(u8, tail, "ı") or std.mem.eql(u8, tail, "i") or std.mem.eql(u8, tail, "l") or std.mem.eql(u8, tail, "I")));
    return if (drop) prefix else trimmed;
}

test "cleanFormNameReading matches nsdap-registry test suite and archival edge cases" {
    const a = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "me: Abbing Vorname: Elisabeth", "Abbing Elisabeth" },
        .{ "Ae: Arend Hermann", "Arend Hermann" },
        .{ "Achatz First name", "Achatz" },
        .{ "Alscher Ernst Wohnu", "Alscher Ernst" },
        .{ "Abhöh Paul Wo", "Abhöh Paul" },
        .{ "Akerman Barbara von", "Akerman Barbara von" },
        .{ "Dr, Helmut Zimmer", "Dr, Helmut Zimmer" },
        .{ "Dr.Helmut Zimmer", "Dr. Helmut Zimmer" },
        .{ "Dr,Helmut Zimmer", "Dr, Helmut Zimmer" },
        .{ "=& Zimmer Henriette ‘—", "Zimmer Henriette" },
        .{ "Zimmer Erhard 2—— Woh", "Zimmer Erhard" },
        .{ "Zimmer,Franz", "Zimmer Franz" },
        .{ "Zimmer Erich wom", "Zimmer Erich" },
        .{ "Zimmer Fritz ı", "Zimmer Fritz" },
    };
    for (cases) |tc| {
        const cleaned = try cleanFormNameReading(a, tc[0]);
        defer a.free(cleaned);
        try std.testing.expectEqualStrings(tc[1], cleaned);
    }
}
