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

    // 2. Remove inline `Vorname[:.;,]?` and `First name[:.;,]?`
    const mid = try stripInlineFormTokens(allocator, s);
    defer allocator.free(mid);
    s = mid;

    // 3. Strip trailing adjacent-column bleed (`Wohnung`, `Wohnun`, `Wohnu`, `Wohn`, `Ortsgr`, `Wo`)
    s = stripTrailingColumnToken(s);

    // 4. Trim edge punctuation & normalize spaces one final time.
    s = std.mem.trim(u8, s, " .,:;-");
    return normalizeWhitespace(allocator, s);
}

fn isLetterOrUmlautByte(c: u8) bool {
    return std.ascii.isAlphabetic(c) or c >= 0x80;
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
    const head = std.mem.trim(u8, s[0..pi], " ");
    if (head.len == 0) return null;

    var match = std.ascii.eqlIgnoreCase(head, "name") or
        std.ascii.eqlIgnoreCase(head, "ame") or
        std.ascii.eqlIgnoreCase(head, "me");
    if (!match) {
        // 1-2 UTF-8 letters (e.g. `e:`, `Ae:`, `ä:`)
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
        if (out.items.len > 0) try out.append(allocator, ' ');
        try out.appendSlice(allocator, t);
        i += 1;
    }
    return try out.toOwnedSlice(allocator);
}

fn stripTrailingColumnToken(s: []const u8) []const u8 {
    const trimmed = std.mem.trimEnd(u8, s, " ");
    const last_sp = std.mem.lastIndexOfScalar(u8, trimmed, ' ') orelse return trimmed;
    const tail = std.mem.trimEnd(u8, trimmed[last_sp + 1 ..], ".:;,");
    const drop = std.ascii.eqlIgnoreCase(tail, "wohnung") or
        std.ascii.eqlIgnoreCase(tail, "wohnun") or
        std.ascii.eqlIgnoreCase(tail, "wohnu") or
        std.ascii.eqlIgnoreCase(tail, "wohn") or
        std.ascii.eqlIgnoreCase(tail, "ortsgr") or
        std.ascii.eqlIgnoreCase(tail, "wo");
    return if (drop) std.mem.trimEnd(u8, trimmed[0..last_sp], " ") else trimmed;
}

test "cleanFormNameReading matches nsdap-registry test suite exactly" {
    const a = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "me: Abbing Vorname: Elisabeth", "Abbing Elisabeth" },
        .{ "Ae: Arend Hermann", "Arend Hermann" },
        .{ "Achatz First name", "Achatz" },
        .{ "Alscher Ernst Wohnu", "Alscher Ernst" },
        .{ "Abhöh Paul Wo", "Abhöh Paul" },
        .{ "Akerman Barbara von", "Akerman Barbara von" },
    };
    for (cases) |tc| {
        const cleaned = try cleanFormNameReading(a, tc[0]);
        defer a.free(cleaned);
        try std.testing.expectEqualStrings(tc[1], cleaned);
    }
}
