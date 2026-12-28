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

    separateDottedNames(collapsed);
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

    // 4. Keep one printed period on a final initial, title or abbreviated name.
    const debris = " .,:;-/|=&_~'\"";
    s = std.mem.trimStart(u8, s, debris);
    const trimmed = std.mem.trimEnd(u8, s, debris);
    const tail = if (std.mem.lastIndexOfScalar(u8, trimmed, ' ')) |i| trimmed[i + 1 ..] else trimmed;
    const keep_dot = trimmed.len < s.len and s[trimmed.len] == '.' and isNameAbbreviation(tail);
    s = if (keep_dot) s[0 .. trimmed.len + 1] else trimmed;
    return normalizeWhitespace(allocator, s);
}

// Typewritten names on a dotted rule can decode as a single token.
// Require a full word before the rule and a capital starting the next
// word. Keep initials, short gaps and missing letters within a word.
fn separateDottedNames(line: []u8) void {
    var i: usize = 0;
    while (std.mem.indexOfPos(u8, line, i, "...")) |start| {
        i = start + 3;
        while (i < line.len and line[i] == '.') i += 1;
        if (start < 3 or i == line.len) continue;
        var left = start;
        while (left > 0 and isLetterOrUmlautByte(line[left - 1])) left -= 1;
        if ((std.unicode.utf8CountCodepoints(line[left..start]) catch continue) < 3) continue;
        const width = std.unicode.utf8ByteSequenceLength(line[i]) catch continue;
        if (i + width >= line.len or !isLetterOrUmlautByte(line[i + width])) continue;
        const first = std.unicode.utf8Decode(line[i..][0..width]) catch continue;
        if (unicode.toLowerCodepoint(first) != first) @memset(line[start..i], ' ');
    }
}

fn isNameAbbreviation(word: []const u8) bool {
    if (isSingleLetterToken(word) and (std.ascii.isUpper(word[0]) or word[0] >= 0xC0)) return true;
    for ([_][]const u8{ "v", "j", "jun", "jr", "sen", "sr", "Dr", "Prof", "Dipl.Ing", "Dipl.-Ing", "Ing", "jur", "med", "phil", "Fr", "Heinr" }) |abbr| {
        if (std.mem.eql(u8, word, abbr)) return true;
    }
    return false;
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
    // Look for first `:` `;` `,` within first 16 bytes.
    const max_scan = @min(s.len, 16);
    var punct_idx: ?usize = null;
    for (0..max_scan) |i| {
        if (s[i] == ':' or s[i] == ';' or s[i] == ',') {
            punct_idx = i;
            break;
        }
    }
    const pi = punct_idx orelse return null;
    const punct = s[pi];
    const head = std.mem.trim(u8, s[0..pi], " .-");
    if (head.len == 0) return null;

    var match = std.ascii.eqlIgnoreCase(head, "name") or
        std.ascii.eqlIgnoreCase(head, "ame") or
        std.ascii.eqlIgnoreCase(head, "me") or
        std.ascii.eqlIgnoreCase(head, "geborene") or
        std.ascii.eqlIgnoreCase(head, "geboren") or
        std.ascii.eqlIgnoreCase(head, "geb") or
        std.ascii.eqlIgnoreCase(head, "verehelichte") or
        std.ascii.eqlIgnoreCase(head, "verehlichte") or
        std.ascii.eqlIgnoreCase(head, "verehl") or
        std.ascii.eqlIgnoreCase(head, "geb.-ort") or
        std.ascii.eqlIgnoreCase(head, "geb.ort") or
        std.ascii.eqlIgnoreCase(head, "geb-ort") or
        std.ascii.eqlIgnoreCase(head, "ort") or
        std.ascii.eqlIgnoreCase(head, "chte") or
        std.ascii.eqlIgnoreCase(head, "hte") or
        std.ascii.eqlIgnoreCase(head, "te") or
        std.ascii.eqlIgnoreCase(head, "ne");
    // A clipped left edge of "Name:" can leave a vertical stroke before
    // "me" or "ame". Require the printed colon and a lowercase fragment
    // so surnames like "Lame, Anna" survive.
    if (!match and punct == ':') {
        match = std.mem.eql(u8, head, "ıme") or std.mem.eql(u8, head, "ime") or
            std.mem.eql(u8, head, "iame") or std.mem.eql(u8, head, "lame") or
            std.mem.eql(u8, head, "rame");
    }
    // The wide card prints "Zuname:" against a dotted rule. Its initial
    // can fall outside the line. Preserve comma-separated surnames.
    if (!match and punct == ':') {
        match = std.ascii.eqlIgnoreCase(head, "zuname") or
            std.ascii.eqlIgnoreCase(head, "uname") or
            std.ascii.eqlIgnoreCase(head, "vame");
    }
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

fn startsAddressColumn(token: []const u8) bool {
    const colon = std.mem.indexOfScalar(u8, token, ':');
    const label = token[0 .. colon orelse token.len];
    if (std.ascii.eqlIgnoreCase(label, "wohnung") or std.ascii.eqlIgnoreCase(label, "vohnung")) return true;
    // On degraded scans require the printed colon for weaker matches.
    return colon != null and (std.ascii.eqlIgnoreCase(label, "wohnune") or
        std.ascii.eqlIgnoreCase(label, "wohnme") or std.ascii.eqlIgnoreCase(label, "mopnung"));
}

fn isNameWord(token: []const u8) bool {
    if (startsAddressColumn(token) or std.ascii.eqlIgnoreCase(token, "Vorname")) return false;
    const view = std.unicode.Utf8View.init(token) catch return false;
    var it = view.iterator();
    const first = it.nextCodepoint() orelse return false;
    if (unicode.toLowerCodepoint(first) == first) return false;
    var letters: usize = 1;
    while (it.nextCodepointSlice()) |letter| {
        if (!hasAnyLetter(letter)) return false;
        letters += 1;
    }
    return letters >= 3;
}

// A typed comma can separate two complete words without a space.
fn isCommaPair(token: []const u8, comma: usize) bool {
    const right = std.mem.trimEnd(u8, token[comma + 1 ..], ".:;,");
    if (isColumnLabel(right)) return false;
    for ([_][]const u8{ token[0..comma], right }) |word| {
        var parts = std.mem.splitScalar(u8, word, '-');
        while (parts.next()) |part| {
            if (!isNameWord(part)) return false;
        }
    }
    return true;
}

fn hasNamePair(text: []const u8) bool {
    if (std.mem.indexOfScalar(u8, text, ' ') != null) return true;
    return isCommaPair(text, std.mem.indexOfScalar(u8, text, ',') orelse return false);
}

// Preserve an isolated hyphen only in a compound surname followed by
// a given name. A stroke before a label or a lone given name can be
// the printed rule between fields.
fn hasSurnameHyphen(first: []const u8, rest: []const []const u8) bool {
    return rest.len >= 3 and std.mem.eql(u8, rest[0], "-") and
        isNameWord(first) and isNameWord(rest[1]) and isNameWord(rest[2]);
}

// In German letter spacing (Sperrschrift), ch can stay together.
// A comma ends the run even when the decoder attaches the next word.
// Leave its punctuation and suffix for the ordinary token cleanup.
fn spacedWordLength(tokens: []const []const u8) usize {
    if (!isSingleLetterToken(tokens[0])) return 0;
    var singles: usize = 0;
    var count: usize = 0;
    var has_lower = false;
    for (tokens[0..@min(12, tokens.len)]) |token| {
        const end = std.mem.indexOfScalar(u8, token, ',') orelse token.len;
        const unit = token[0..end];
        if (isSingleLetterToken(unit)) {
            const cp = std.unicode.utf8Decode(unit) catch break;
            if (unicode.toLowerCodepoint(cp) == cp) {
                has_lower = true;
            } else if (has_lower) break;
            singles += 1;
        } else if (std.mem.eql(u8, unit, "ch")) {
            has_lower = true;
        } else break;
        count += 1;
        if (end < token.len) break;
    }
    return if (count >= 3 and singles >= 2) count else 0;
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
        var t = tokens.items[i];
        const run = spacedWordLength(tokens.items[i..]);
        const joined = if (run > 0) try std.mem.concat(allocator, u8, tokens.items[i..][0..run]) else null;
        defer if (joined) |word| allocator.free(word);
        if (joined) |word| {
            t = word;
            i += run - 1;
            // When the entire surname is spaced the comma can occupy
            // its own cell. Loose punctuation elsewhere is often noise.
            if (out.items.len == 0 and i + 2 < tokens.items.len and
                std.mem.eql(u8, tokens.items[i + 1], ",") and isNameWord(word) and
                isNameWord(tokens.items[i + 2]) and !isColumnLabel(tokens.items[i + 2]))
            {
                try out.appendSlice(allocator, word);
                try out.append(allocator, ',');
                i += 2;
                continue;
            }
        }
        // Discard the address before the lexicon can turn the heading
        // or a street into an extra given name.
        if (startsAddressColumn(t) and hasNamePair(out.items)) break;
        const bare = std.mem.trimEnd(u8, t, ".:;,");
        // Strip leading left-margin form-label stub tokens (`e`, `me`, `ne`, `ae`, `ai`, `ei`, `aei`, `aer`)
        // or short occupation abbreviations (`Kfm.`, `Ang.`, `Arb.`, `Ing.`) when >= 2 full name tokens follow.
        if (out.items.len == 0 and i + 2 < tokens.items.len and
            !(t.len == 2 and std.ascii.isUpper(t[0]) and t[1] == '.') and
            tokens.items[i + 1].len >= 3 and
            (tokens.items[i + 2].len >= 3 or hasSurnameHyphen(tokens.items[i + 1], tokens.items[i + 2 ..])) and
            (std.ascii.eqlIgnoreCase(bare, "kfm") or std.ascii.eqlIgnoreCase(bare, "ang") or
                std.ascii.eqlIgnoreCase(bare, "arb") or std.ascii.eqlIgnoreCase(bare, "ing") or
                std.ascii.eqlIgnoreCase(bare, "e") or std.ascii.eqlIgnoreCase(bare, "me") or
                // A clipped Name: may lose the upper dot of its colon or
                // run into the printed rule. Require a detached lowercase
                // fragment so Ime. and hyphenated surnames survive.
                std.mem.eql(u8, t, "ıme.") or std.mem.eql(u8, t, "ime.") or
                // A faint crossbar on the final e also reads as c.
                std.mem.eql(u8, t, "ame.") or std.mem.eql(u8, t, "amc.") or
                std.mem.eql(u8, t, "ıme?") or std.mem.eql(u8, t, "ıme*") or
                std.mem.eql(u8, t, "ıme-") or std.mem.eql(u8, t, "ımc-") or
                std.mem.eql(u8, t, "me-") or std.mem.eql(u8, t, "ame-") or
                std.ascii.eqlIgnoreCase(bare, "m") or std.ascii.eqlIgnoreCase(bare, "n") or
                std.ascii.eqlIgnoreCase(bare, "ne") or std.ascii.eqlIgnoreCase(bare, "ae") or
                std.ascii.eqlIgnoreCase(bare, "ai") or std.ascii.eqlIgnoreCase(bare, "ei") or
                std.ascii.eqlIgnoreCase(bare, "aei") or std.ascii.eqlIgnoreCase(bare, "aer") or
                std.ascii.eqlIgnoreCase(bare, "name") or std.ascii.eqlIgnoreCase(bare, "aame")))
        {
            i += 1;
            continue;
        }
        if (std.ascii.eqlIgnoreCase(bare, "vorname") or
            std.ascii.eqlIgnoreCase(bare, "vormname") or
            std.ascii.eqlIgnoreCase(bare, "vormame") or
            std.ascii.eqlIgnoreCase(bare, "vorame") or
            std.ascii.eqlIgnoreCase(bare, "vornam") or
            std.ascii.eqlIgnoreCase(bare, "vornarne") or
            std.ascii.eqlIgnoreCase(bare, "vornme") or
            std.ascii.eqlIgnoreCase(bare, "vornmae") or
            std.ascii.eqlIgnoreCase(bare, "firstname") or
            std.ascii.eqlIgnoreCase(bare, "birstname") or
            std.ascii.eqlIgnoreCase(bare, "birstna") or
            std.ascii.eqlIgnoreCase(bare, "firstna") or
            std.ascii.eqlIgnoreCase(bare, "nrst"))
        {
            i += 1;
            continue;
        }
        if (std.ascii.eqlIgnoreCase(bare, "first") and (i > 0 or i + 1 < tokens.items.len)) {
            if (i + 1 < tokens.items.len) {
                const next_bare = std.mem.trimEnd(u8, tokens.items[i + 1], ".:;,");
                if (std.ascii.eqlIgnoreCase(next_bare, "name") or std.ascii.eqlIgnoreCase(next_bare, "nam")) {
                    i += 2;
                    continue;
                }
            }
            if (i > 0) {
                i += 1;
                continue;
            }
        }
        // Drop standalone OCR punctuation/dash/quote debris tokens containing zero letters (`=&`, `‘—`, `2——`, `/`, `‚`)
        if (!hasAnyLetter(t)) {
            if (hasSurnameHyphen(out.items, tokens.items[i..])) {
                try out.appendSlice(allocator, " -");
            }
            i += 1;
            continue;
        }
        // Strip leading stray comma/quote/slash debris glued directly onto a name token (e.g. `,‚Fraäz` -> `Fraäz`)
        var clean_tok = t;
        while (clean_tok.len > 0) {
            if (clean_tok[0] == ',' or clean_tok[0] == '.' or clean_tok[0] == ';' or clean_tok[0] == '=' or clean_tok[0] == '\'' or clean_tok[0] == '\\' or clean_tok[0] == '/' or clean_tok[0] == '|') {
                clean_tok = clean_tok[1..];
            } else if (std.mem.startsWith(u8, clean_tok, "‚") or std.mem.startsWith(u8, clean_tok, "„") or std.mem.startsWith(u8, clean_tok, "‘")) {
                clean_tok = clean_tok[3..];
            } else break;
        }
        // Strip stray registered-trademark / copyright symbol OCR noise inside words (`Augus®t` -> `August`)
        var tok_buf: [128]u8 = undefined;
        if (std.mem.indexOf(u8, clean_tok, "®") != null and clean_tok.len <= tok_buf.len) {
            var n: usize = 0;
            var p: usize = 0;
            while (p < clean_tok.len) {
                if (p + 2 <= clean_tok.len and clean_tok[p] == 0xC2 and clean_tok[p + 1] == 0xAE) {
                    p += 2;
                } else {
                    tok_buf[n] = clean_tok[p];
                    n += 1;
                    p += 1;
                }
            }
            clean_tok = tok_buf[0..n];
        }
        if (clean_tok.len == 0 or !hasAnyLetter(clean_tok)) {
            i += 1;
            continue;
        }
        // Strip glued trailing `oh` from right-column `Woh` bleed (`Elfriedeoh` -> `Elfriede`).
        if (clean_tok.len >= 7 and std.mem.endsWith(u8, clean_tok, "eoh")) {
            clean_tok = clean_tok[0 .. clean_tok.len - 2];
        }
        // Collapse doubled identical leading capital ASCII letter (`AAdams` -> `Adams`, `AAlschner` -> `Alschner`)
        // caused by a left-margin `e:` / border fragment fusing into the initial letter.
        if (clean_tok.len >= 4 and
            std.ascii.isUpper(clean_tok[0]) and
            clean_tok[0] == clean_tok[1] and
            std.ascii.isLower(clean_tok[2]))
        {
            clean_tok = clean_tok[1..];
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
        // Preserve a single separator between names. Split noisy runs as before.
        if (std.mem.indexOfScalar(u8, clean_tok, ',')) |comma_i| {
            if (comma_i >= 3 and comma_i + 1 < clean_tok.len and !isCommaPair(clean_tok, comma_i)) {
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
        // Split glued CamelCase `SurnameGivenName` tokens (e.g. `AbelAlbert` -> `Abel Albert`)
        // when at least 3 chars precede an interior ASCII capital followed by >= 2 lowercase letters.
        var camel_split: ?usize = null;
        if (clean_tok.len >= 6 and !std.mem.startsWith(u8, clean_tok, "Mc") and !std.mem.startsWith(u8, clean_tok, "Mac")) {
            for (3..clean_tok.len - 2) |ci| {
                if (std.ascii.isUpper(clean_tok[ci]) and std.ascii.isLower(clean_tok[ci - 1]) and
                    std.ascii.isLower(clean_tok[ci + 1]) and std.ascii.isLower(clean_tok[ci + 2]))
                {
                    camel_split = ci;
                    break;
                }
            }
        }
        if (camel_split) |ci| {
            if (out.items.len > 0) try out.append(allocator, ' ');
            try out.appendSlice(allocator, clean_tok[0..ci]);
            try out.append(allocator, ' ');
            try out.appendSlice(allocator, clean_tok[ci..]);
            i += 1;
            continue;
        }
        if (out.items.len > 0) try out.append(allocator, ' ');
        try out.appendSlice(allocator, clean_tok);
        i += 1;
    }
    return try out.toOwnedSlice(allocator);
}

fn isSingleLetterToken(tok: []const u8) bool {
    if (tok.len == 1) return std.ascii.isAlphabetic(tok[0]);
    if (tok.len == 2 and tok[0] >= 0xC0) {
        const cp = std.unicode.utf8Decode(tok) catch return false;
        return (cp >= 0x00C0 and cp <= 0x024F) and cp != 0x00D7 and cp != 0x00F7;
    }
    return false;
}

fn isColumnLabel(tail: []const u8) bool {
    return std.ascii.eqlIgnoreCase(tail, "wohnung") or
        std.ascii.eqlIgnoreCase(tail, "wohnun") or
        std.ascii.eqlIgnoreCase(tail, "wohnur") or
        std.ascii.eqlIgnoreCase(tail, "wohne") or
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
        std.ascii.eqlIgnoreCase(tail, "first") or
        std.ascii.eqlIgnoreCase(tail, "wo");
}

fn stripTrailingColumnToken(s: []const u8) []const u8 {
    const trimmed = std.mem.trimEnd(u8, s, " ");
    const last_sp = std.mem.lastIndexOfScalar(u8, trimmed, ' ') orelse return trimmed;
    const prefix = std.mem.trimEnd(u8, trimmed[0..last_sp], " ");
    const tail = std.mem.trimEnd(u8, trimmed[last_sp + 1 ..], ".:;,/-");
    const drop = isColumnLabel(tail) or
        // Keep capital I (a generation suffix), drop common vertical-rule artifacts.
        (hasNamePair(prefix) and
            (std.mem.eql(u8, tail, "ı") or std.mem.eql(u8, tail, "i") or std.mem.eql(u8, tail, "l") or
                std.ascii.eqlIgnoreCase(tail, "oh") or std.ascii.eqlIgnoreCase(tail, "ohn")));
    return if (drop) prefix else trimmed;
}

test "cleanFormNameReading matches nsdap-registry test suite and archival edge cases" {
    const a = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "me: Abbing Vorname: Elisabeth", "Abbing Elisabeth" },
        .{ "me: ‚Müller - Weiß Paul ", "Müller - Weiß Paul" },
        .{ "Öster - Adler Änne", "Öster - Adler Änne" },
        .{ "Meyer - Paul", "Meyer Paul" },
        .{ "Meyer - Paul Wohnung: Berlin", "Meyer Paul" },
        .{ "Meyer - Vorname Paul", "Meyer Paul" },
        .{ "Meyer -- Weiß Paul", "Meyer Weiß Paul" },
        .{ "Meyer - A. Paul", "Meyer A. Paul" },
        .{ "Meyer Paul - Berlin", "Meyer Paul Berlin" },
        .{ "Schmidt Paul Dipl.Ing.", "Schmidt Paul Dipl.Ing." },
        .{ "Schmidt Paul Dipl.-Ing.", "Schmidt Paul Dipl.-Ing." },
        .{ "Schmidt Paul Dipl. Ing.", "Schmidt Paul Dipl. Ing." },
        .{ "Schmidt Paul Dipl.Ing", "Schmidt Paul Dipl.Ing" },
        .{ "ıme- Meier - Wolf Betty", "Meier - Wolf Betty" },
        .{ "ıme- Meier - Wolf", "ıme- Meier Wolf" },
        .{ "ıme* Bauer Franz", "Bauer Franz" },
        .{ "ıme? Bauer Franz", "Bauer Franz" },
        .{ "ıme? Bauer", "ıme? Bauer" },
        .{ "ıme- Bauer Franz", "Bauer Franz" },
        .{ "ımc- Bauer Franz", "Bauer Franz" },
        .{ "ıme-Bauer Franz", "ıme-Bauer Franz" },
        .{ "Ime- Bauer Franz", "Ime- Bauer Franz" },
        .{ "ımc- Bauer", "ımc- Bauer" },
        .{ "ame. Berger Heinrich", "Berger Heinrich" },
        .{ "amc. Berger Heinrich", "Berger Heinrich" },
        .{ "amc. ‚ohilles Anneliese", "ohilles Anneliese" },
        .{ "Amc. Berger Heinrich", "Amc. Berger Heinrich" },
        .{ "amc, Berger Heinrich", "amc, Berger Heinrich" },
        .{ "amc. Berger", "amc. Berger" },
        .{ "amc. B. Heinrich", "amc. B. Heinrich" },
        .{ "Berger amc. Heinrich", "Berger amc. Heinrich" },
        .{ "ıme. Bauer Heinrich", "Bauer Heinrich" },
        .{ "ime. Berger Elke", "Berger Elke" },
        .{ "Ime. Berger Elke", "Ime. Berger Elke" },
        .{ "ime, Berger Elke", "ime, Berger Elke" },
        .{ "ıme. Berger", "ıme. Berger" },
        .{ "ıme. B. Heinrich", "ıme. B. Heinrich" },
        .{ "Berger ıme. Elke", "Berger ıme. Elke" },
        .{ "ıme: Alberty Anneliese", "Alberty Anneliese" },
        .{ "ime:  Alberts Luise", "Alberts Luise" },
        .{ "iame: Albert Reta", "Albert Reta" },
        .{ "lame: Albertsen Ernst", "Albertsen Ernst" },
        .{ "rame: Alberts Anna", "Alberts Anna" },
        .{ "ıme:Becker Käthe", "Becker Käthe" },
        .{ "Ime Albert", "Ime Albert" },
        .{ "Lame, Anna", "Lame, Anna" },
        .{ "Lame: Anna", "Lame: Anna" },
        .{ "lame, Anna", "lame, Anna" },
        .{ "Becker ime: Paul", "Becker ime: Paul" },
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
        .{ "Zimmer,Franz", "Zimmer,Franz" },
        .{ "Name: Adomeit,Johannes", "Adomeit,Johannes" },
        .{ "Albers,Heinrich Wohnung: Berlin", "Albers,Heinrich" },
        .{ "Becker,Änne ı", "Becker,Änne" },
        .{ "Müller,Anna Maria", "Müller,Anna Maria" },
        .{ "Albers, Heinrich", "Albers, Heinrich" },
        .{ "Zeller,,Kurt", "Zeller Kurt" },
        .{ "Zeller,Wohnung", "Zeller" },
        .{ "Zeller,Wohn", "Zeller" },
        .{ "Zeller,Ortsgr.", "Zeller" },
        .{ "Zeller,Fritz.", "Zeller,Fritz" },
        .{ "Becker,Karl-Heinz", "Becker,Karl-Heinz" },
        .{ "Müller.......Bruno......", "Müller Bruno" },
        .{ "Huber....Änne..... Wohnung:", "Huber Änne" },
        .{ "Huber....Otto....Paul", "Huber Otto Paul" },
        .{ "Huber..Otto", "Huber..Otto" },
        .{ "Hub....er Ernst", "Hub....er Ernst" },
        .{ "M....Walter", "M....Walter" },
        .{ "Müller Hans | Wohnung: Berlin", "Müller Hans" },
        .{ "Müller Hans Paul Wohnung:Berlin", "Müller Hans Paul" },
        .{ "Huber....Ernst..... Wohnune: C", "Huber Ernst" },
        .{ "Huber Ernst Wohnme: Be", "Huber Ernst" },
        .{ "Huber Ernst Vohnung", "Huber Ernst" },
        .{ "Wohnung Karl", "Wohnung Karl" },
        .{ "Huber Ernst Wohnunger", "Huber Ernst Wohnunger" },
        .{ "Huber Ernst Wehner", "Huber Ernst Wehner" },
        .{ "Huber Ernst | Hans", "Huber Ernst Hans" },
        .{ "Zimmer Erich wom", "Zimmer Erich" },
        .{ "Zimmer Fritz ı", "Zimmer Fritz" },
        .{ "AbelAlbert", "Abel Albert" },
        .{ "Abel Augus®t Wohne", "Abel August" },
        .{ "Abbing Vormname: Elisabeth", "Abbing Elisabeth" },
        .{ "Adam Vormame Emma", "Adam Emma" },
        .{ "Abel Elfriede oh", "Abel Elfriede" },
        .{ "uname:......Betty Adam", "Betty Adam" },
        .{ "Zuname:....Erika Meyer", "Erika Meyer" },
        .{ "Vame: Müller Franz", "Müller Franz" },
        .{ "Uname, Paul", "Uname, Paul" },
        .{ "Vame, Max", "Vame, Max" },
        .{ "me- Berger Armin", "Berger Armin" },
        .{ "ame- Berger Elke", "Berger Elke" },
        .{ "Me- Berger Elke", "Me- Berger Elke" },
        .{ "me-Berger Elke", "me-Berger Elke" },
        .{ "me- Berger", "me- Berger" },
        .{ "Berger me- Elke", "Berger me- Elke" },
        .{ "Egon A c h", "Egon Ach" },
        .{ "A d a m i Paul", "Adami Paul" },
        .{ "Name: A p p e l, Maria", "Appel, Maria" },
        .{ "B ä r, Änne Wohnung: Berlin", "Bär, Änne" },
        .{ "A p p e l,Maria Wohnung: Berlin", "Appel,Maria" },
        .{ "A p p e l , Maria", "Appel, Maria" },
        .{ "Müller , Ernst", "Müller Ernst" },
        .{ "M ü l l e r , Vorname: Ernst", "Müller Ernst" },
        .{ "A b , Paul", "A b Paul" },
        .{ "Müller Paul , Berlin", "Müller Paul Berlin" },
        .{ "A l b r e ch t Otto", "Albrecht Otto" },
        .{ "B u ch, Emma", "Buch, Emma" },
        .{ "A ch Peter", "A ch Peter" },
        .{ "A l b e r t I", "Albert I" },
        .{ "A d a m K a r l", "Adam Karl" },
        .{ "Aame Albert Walter", "Albert Walter" },
        .{ "Name Albert Walter", "Albert Walter" },
        .{ "Aame Walter", "Aame Walter" },
        .{ "Albert Aame Walter", "Albert Aame Walter" },
        .{ "Kfm. Abel Edmund", "Abel Edmund" },
        .{ "Abe First", "Abe" },
        .{ "Name: Zimmer Vorname: Fritz Dr. Wohnung:", "Zimmer Fritz Dr." },
        .{ "Zimmer R.", "Zimmer R." },
        .{ "M. Walter Zimmer", "M. Walter Zimmer" },
        .{ "Zimmer, Paul I.", "Zimmer, Paul I." },
        .{ "Zimmer Max I", "Zimmer Max I" },
        .{ "Zimmer Franz v.", "Zimmer Franz v." },
        .{ "Zimmer Hans jun.", "Zimmer Hans jun." },
        .{ "Zimmer Hans Dr. jur.", "Zimmer Hans Dr. jur." },
        .{ "Zimmer Johann..", "Zimmer Johann" },
        .{ "Zimmer Hans l", "Zimmer Hans" },
        .{ "Zimmer Hans i", "Zimmer Hans" },
        .{ "Zimmer Hans Dr", "Zimmer Hans Dr" },
    };
    for (cases) |tc| {
        const cleaned = try cleanFormNameReading(a, tc[0]);
        defer a.free(cleaned);
        try std.testing.expectEqualStrings(tc[1], cleaned);
    }
}
