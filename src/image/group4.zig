//! CCITT Group 4 two-dimensional coding for bilevel TIFF strips.
//! ITU-T T.6 (1988), section 2.2 and tables 1–3.
const std = @import("std");

const Bits = struct {
    bytes: []const u8,
    reverse: bool,
    pos: usize = 0,

    fn bit(self: *Bits) !u1 {
        const index = self.pos / 8;
        if (index >= self.bytes.len) return error.InvalidImage;
        const offset: u3 = @truncate(self.pos);
        self.pos += 1;
        return @truncate(self.bytes[index] >> (if (self.reverse) offset else ~offset));
    }

    const Mode = union(enum) { pass, horizontal, vertical: i32 };

    fn mode(self: *Bits) !Mode {
        var zeros: u3 = 0;
        while (try self.bit() == 0) {
            if (zeros == 6) return error.InvalidImage;
            zeros += 1;
        }
        return switch (zeros) {
            0 => .{ .vertical = 0 },
            2 => .horizontal,
            3 => .pass,
            1, 4, 5 => blk: {
                const distance: i32 = if (zeros == 1) 1 else @as(i32, zeros) - 2;
                break :blk .{ .vertical = if (try self.bit() == 1) distance else -distance };
            },
            else => error.UnsupportedFormat, // optional extension
        };
    }

    fn run(self: *Bits, black: bool, remaining: usize) !usize {
        const tree = if (black) &black_tree else &white_tree;
        var total: usize = 0;
        while (true) {
            var index: u16 = 0;
            while (tree[index].length == null) {
                index = tree[index].children[try self.bit()];
                if (index == 0) return error.InvalidImage;
            }
            const n = tree[index].length.?;
            total += n;
            if (total > remaining) return error.InvalidImage;
            if (n < 64) return total;
        }
    }
};

/// Each strip begins with an imaginary all-white reference line. In TIFF
/// the coding colors denote sample bits 0 and 1 regardless of polarity.
pub fn decode(allocator: std.mem.Allocator, bytes: []const u8, dst: []u8, width: usize, white_is_zero: bool, reverse: bool) !void {
    var bits = Bits{ .bytes = bytes, .reverse = reverse };
    const storage = try allocator.alloc(u32, 2 * (width + 3));
    defer allocator.free(storage);
    var reference = storage[0 .. width + 3];
    var current = storage[width + 3 ..];
    const end: u32 = @intCast(width);
    @memset(reference[0..3], end);
    const zero: u8 = if (white_is_zero) 255 else 0;

    var offset: usize = 0;
    while (offset < dst.len) : (offset += width) {
        const row = dst[offset..][0..width];
        var x: usize = 0;
        var cursor: usize = 0;
        var changes: usize = 0;
        var first = true;
        while (x < width) {
            // b1 is the first transition strictly to the right of a0
            // into the opposite color. Only the initial a0 precedes x=0.
            if (!first) {
                while (reference[cursor] <= x) cursor += 1;
            }
            const b1 = cursor + ((cursor ^ changes) & 1);
            const black = changes & 1 != 0;
            const color = if (black) ~zero else zero;
            switch (try bits.mode()) {
                .pass => {
                    const next = reference[b1 + 1];
                    @memset(row[x..next], color);
                    x = next;
                },
                .vertical => |delta| {
                    const pos = @as(i32, @intCast(reference[b1])) + delta;
                    if (pos < 0 or pos > width or pos < x or (pos == x and !first)) return error.InvalidImage;
                    const next: u32 = @intCast(pos);
                    @memset(row[x..next], color);
                    x = next;
                    if (x < width) {
                        current[changes] = next;
                        changes += 1;
                    }
                },
                .horizontal => {
                    const mid = x + try bits.run(black, width - x);
                    const next = mid + try bits.run(!black, width - mid);
                    if ((mid == x and !first) or (next == mid and mid != width)) return error.InvalidImage;
                    @memset(row[x..mid], color);
                    @memset(row[mid..next], ~color);
                    if (mid < width) {
                        current[changes] = @intCast(mid);
                        changes += 1;
                    }
                    if (next < width) {
                        current[changes] = @intCast(next);
                        changes += 1;
                    }
                    x = next;
                },
            }
            first = false;
        }
        // The parity adjustment and pass mode may look two entries ahead.
        @memset(current[changes..][0..3], end);
        std.mem.swap([]u32, &reference, &current);
    }
}

const Node = struct {
    children: [2]u16 = .{ 0, 0 },
    length: ?u16 = null,
};

fn makeTree(comptime codes: []const []const u8) [2 * 104 + 16]Node {
    @setEvalBranchQuota(20000);
    var tree: [2 * 104 + 16]Node = @splat(.{});
    var used = 1;
    for (codes, 0..) |code, i| {
        var index: usize = 0;
        for (code) |digit| {
            const child = &tree[index].children[digit - '0'];
            if (child.* == 0) {
                child.* = @intCast(used);
                used += 1;
            }
            index = child.*;
        }
        tree[index].length = @intCast(if (i < 64) i else (i - 63) * 64);
    }
    return tree;
}

// Terminating codes for 0…63, then make-up codes in increments of 64.
const white_tree = makeTree(&.{
    "00110101",     "000111",       "0111",         "1000",         "1011",         "1100",         "1110",         "1111",
    "10011",        "10100",        "00111",        "01000",        "001000",       "000011",       "110100",       "110101",
    "101010",       "101011",       "0100111",      "0001100",      "0001000",      "0010111",      "0000011",      "0000100",
    "0101000",      "0101011",      "0010011",      "0100100",      "0011000",      "00000010",     "00000011",     "00011010",
    "00011011",     "00010010",     "00010011",     "00010100",     "00010101",     "00010110",     "00010111",     "00101000",
    "00101001",     "00101010",     "00101011",     "00101100",     "00101101",     "00000100",     "00000101",     "00001010",
    "00001011",     "01010010",     "01010011",     "01010100",     "01010101",     "00100100",     "00100101",     "01011000",
    "01011001",     "01011010",     "01011011",     "01001010",     "01001011",     "00110010",     "00110011",     "00110100",
    "11011",        "10010",        "010111",       "0110111",      "00110110",     "00110111",     "01100100",     "01100101",
    "01101000",     "01100111",     "011001100",    "011001101",    "011010010",    "011010011",    "011010100",    "011010101",
    "011010110",    "011010111",    "011011000",    "011011001",    "011011010",    "011011011",    "010011000",    "010011001",
    "010011010",    "011000",       "010011011",    "00000001000",  "00000001100",  "00000001101",  "000000010010", "000000010011",
    "000000010100", "000000010101", "000000010110", "000000010111", "000000011100", "000000011101", "000000011110", "000000011111",
});
const black_tree = makeTree(&.{
    "0000110111",    "010",           "11",            "10",            "011",           "0011",          "0010",          "00011",
    "000101",        "000100",        "0000100",       "0000101",       "0000111",       "00000100",      "00000111",      "000011000",
    "0000010111",    "0000011000",    "0000001000",    "00001100111",   "00001101000",   "00001101100",   "00000110111",   "00000101000",
    "00000010111",   "00000011000",   "000011001010",  "000011001011",  "000011001100",  "000011001101",  "000001101000",  "000001101001",
    "000001101010",  "000001101011",  "000011010010",  "000011010011",  "000011010100",  "000011010101",  "000011010110",  "000011010111",
    "000001101100",  "000001101101",  "000011011010",  "000011011011",  "000001010100",  "000001010101",  "000001010110",  "000001010111",
    "000001100100",  "000001100101",  "000001010010",  "000001010011",  "000000100100",  "000000110111",  "000000111000",  "000000100111",
    "000000101000",  "000001011000",  "000001011001",  "000000101011",  "000000101100",  "000001011010",  "000001100110",  "000001100111",
    "0000001111",    "000011001000",  "000011001001",  "000001011011",  "000000110011",  "000000110100",  "000000110101",  "0000001101100",
    "0000001101101", "0000001001010", "0000001001011", "0000001001100", "0000001001101", "0000001110010", "0000001110011", "0000001110100",
    "0000001110101", "0000001110110", "0000001110111", "0000001010010", "0000001010011", "0000001010100", "0000001010101", "0000001011010",
    "0000001011011", "0000001100100", "0000001100101", "00000001000",   "00000001100",   "00000001101",   "000000010010",  "000000010011",
    "000000010100",  "000000010101",  "000000010110",  "000000010111",  "000000011100",  "000000011101",  "000000011110",  "000000011111",
});

test "Group 4 horizontal, vertical and pass codes with opposite polarities and fill orders" {
    // H(white 2, black 3) V0 | V0 V0 V0 | P V0 | H(white 0, black 4) V0
    const bytes = [_]u8{ 0x2f, 0x78, 0xc9, 0xab, 0x80 };
    var reversed: [bytes.len]u8 = undefined;
    for (bytes, &reversed) |v, *b| b.* = @bitReverse(v);
    var pixels: [32]u8 = undefined;
    const expected = "00111000" ++ "00111000" ++ "00000000" ++ "11110000";
    for ([_]bool{ false, true }) |lsb| {
        for ([_]bool{ false, true }) |white_is_zero| {
            try decode(std.testing.allocator, if (lsb) &reversed else &bytes, &pixels, 8, white_is_zero, lsb);
            for (expected, pixels) |bit, pixel| {
                try std.testing.expectEqual(@as(u8, if ((bit == '0') == white_is_zero) 255 else 0), pixel);
            }
        }
    }
}

test "Group 4 long make-up code and invalid crossing of a row boundary" {
    const a = std.testing.allocator;
    // H(white 2560 + 0, black 1)
    const bytes = [_]u8{ 0x20, 0x3e, 0x6a, 0x80 };
    var pixels: [2561]u8 = undefined;
    try decode(a, &bytes, &pixels, pixels.len, true, false);
    for (pixels[0..2560]) |v| try std.testing.expectEqual(255, v);
    try std.testing.expectEqual(0, pixels[2560]);
    try std.testing.expectError(error.InvalidImage, decode(a, &bytes, pixels[0..2560], 2560, true, false));
    try std.testing.expectError(error.InvalidImage, decode(a, bytes[0..3], &pixels, pixels.len, true, false));
    try std.testing.expectError(error.InvalidImage, decode(a, &.{0x60}, &pixels, pixels.len, true, false)); // VR1 past edge
    try std.testing.expectError(error.InvalidImage, decode(a, &.{ 0x26, 0xa1, 0xb8 }, &pixels, pixels.len, true, false)); // H(0,0)
}
