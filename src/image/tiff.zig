//! Pure-Zig multi-page TIFF decoder for raw, Group 4, PackBits, LZW and Deflate strips.
const std = @import("std");
const luma = @import("luma.zig");
const Image = @import("Image.zig");

/// Each directory offset is validated and followed once, including for multipage OCR.
pub const PageIterator = struct {
    bytes: []const u8,
    endian: std.builtin.Endian,
    next_offset: usize,
    visited: std.AutoHashMap(usize, void),

    pub fn init(a: std.mem.Allocator, bytes: []const u8) !PageIterator {
        if (bytes.len < 8) return error.InvalidImage;
        const e: std.builtin.Endian = if (std.mem.eql(u8, bytes[0..2], "II")) .little else if (std.mem.eql(u8, bytes[0..2], "MM")) .big else return error.InvalidImage;
        const first = readU32(bytes[4..8], e);
        if (first == 0 or readU16(bytes[2..4], e) != 42) return error.InvalidImage;
        return .{ .bytes = bytes, .endian = e, .next_offset = first, .visited = std.AutoHashMap(usize, void).init(a) };
    }
    pub fn deinit(self: *PageIterator) void {
        self.visited.deinit();
    }
    fn advance(self: *PageIterator) !?usize {
        const off = self.next_offset;
        if (off == 0) return null;
        if (self.visited.count() >= 100000) return error.PageLimitExceeded;
        if (off + 2 > self.bytes.len or (try self.visited.getOrPut(off)).found_existing) return error.InvalidImage;
        const pos = off + 2 + @as(usize, readU16(self.bytes[off..], self.endian)) * 12;
        if (pos + 4 > self.bytes.len) return error.InvalidImage;
        self.next_offset = readU32(self.bytes[pos..], self.endian);
        return off;
    }
    pub fn next(self: *PageIterator, a: std.mem.Allocator) !?Image.GrayImage {
        const off = try self.advance() orelse return null;
        return try decodeAt(a, self.bytes, self.endian, off);
    }
};
pub fn pageCount(bytes: []const u8) !usize {
    var it = try PageIterator.init(std.heap.page_allocator, bytes);
    defer it.deinit();
    while (try it.advance() != null) {}
    return it.visited.count();
}
pub fn decodeGrayPage(a: std.mem.Allocator, bytes: []const u8, page_index: usize) !Image.GrayImage {
    var it = try PageIterator.init(a, bytes);
    defer it.deinit();
    for (0..page_index) |_| _ = try it.advance() orelse return error.InvalidImage;
    return try it.next(a) orelse error.InvalidImage;
}
const ExtraSample = enum {
    unspecified,
    associated,
    unassociated,

    // Flatten onto white paper, as for PNG. Associated samples already
    // include the opacity factor, so only add the background contribution.
    fn onWhite(self: ExtraSample, gray: u8, alpha: u8, white_is_zero: bool) u8 {
        const ink: u16 = if (white_is_zero) gray else switch (self) {
            .associated => alpha -| gray,
            else => 255 - gray,
        };
        return switch (self) {
            .unspecified => @intCast(255 - ink),
            .associated => @intCast(255 - @min(ink, alpha)),
            .unassociated => @intCast(255 - (ink * alpha + 127) / 255),
        };
    }
};

fn decodeAt(allocator: std.mem.Allocator, bytes: []const u8, endian: std.builtin.Endian, ifd_off: usize) !Image.GrayImage {
    const num_entries = readU16(bytes[ifd_off..][0..2], endian);
    if (ifd_off + 2 + @as(usize, num_entries) * 12 > bytes.len) return error.InvalidImage;

    var width: u32 = 0;
    var height: u32 = 0;
    var depths: std.ArrayList(u32) = .empty;
    defer depths.deinit(allocator);
    var formats: std.ArrayList(u32) = .empty;
    defer formats.deinit(allocator);
    var planar: u32 = 1;
    var compression: u32 = 1;
    var fill_order: u32 = 1;
    var group4_options: u32 = 0;
    var jpeg_tables: ?[]const u8 = null;
    var photometric: u32 = 1; // 0=WhiteIsZero, 1=BlackIsZero, 2=RGB
    var spp: u32 = 1;
    var extra: ?ExtraSample = null;
    var predictor: u32 = 1; // 1=None, 2=Horizontal differencing
    var rows_per_strip: u32 = 0;
    var strip_offsets: std.ArrayList(u32) = .empty;
    defer strip_offsets.deinit(allocator);
    var strip_counts: std.ArrayList(u32) = .empty;
    defer strip_counts.deinit(allocator);

    for (0..num_entries) |e| {
        const entry = bytes[ifd_off + 2 + e * 12 ..][0..12];
        const tag = readU16(entry[0..2], endian);
        const ftype = readU16(entry[2..4], endian);
        const fcount = readU32(entry[4..8], endian);
        const val = readTagScalar(entry, ftype, endian);

        switch (tag) {
            256 => width = val,
            257 => height = val,
            258 => try readTagArray(allocator, bytes, entry, ftype, fcount, endian, &depths),
            284 => planar = val,
            259 => compression = val,
            262 => photometric = val,
            266 => fill_order = val,
            293 => group4_options = val,
            347 => {
                if (ftype != 7 or jpeg_tables != null or fcount <= 4) return error.InvalidImage;
                const offset: usize = val;
                if (offset > bytes.len or fcount > bytes.len - offset) return error.InvalidImage;
                jpeg_tables = bytes[offset..][0..fcount];
            },
            273 => try readTagArray(allocator, bytes, entry, ftype, fcount, endian, &strip_offsets),
            277 => spp = val,
            278 => rows_per_strip = val,
            279 => try readTagArray(allocator, bytes, entry, ftype, fcount, endian, &strip_counts),
            317 => predictor = val,
            339 => try readTagArray(allocator, bytes, entry, ftype, fcount, endian, &formats),
            338 => {
                if (extra != null or ftype != 3 or fcount != 1) return error.UnsupportedFormat;
                extra = switch (val) {
                    0 => .unspecified,
                    1 => .associated,
                    2 => .unassociated,
                    else => return error.UnsupportedFormat,
                };
            },
            else => {},
        }
    }

    _ = try Image.validateDimensions(width, height);
    if (rows_per_strip == 0) rows_per_strip = height;
    if (strip_offsets.items.len == 0 or strip_offsets.items.len != strip_counts.items.len) return error.InvalidImage;
    if (planar != 1 or (predictor != 1 and predictor != 2)) return error.UnsupportedFormat;
    const channels: u32 = switch (photometric) {
        0, 1 => 1,
        2 => if (compression == 7) return error.UnsupportedFormat else 3,
        6 => if (compression == 7) 3 else return error.UnsupportedFormat,
        else => return error.UnsupportedFormat,
    };
    if (spp == channels) {
        if (extra != null) return error.InvalidImage;
    } else if (spp != channels + 1 or (channels == 1 and extra == null)) return error.UnsupportedFormat;
    const bps = if (depths.items.len == 0) 1 else depths.items[0];
    if (depths.items.len != 0 and depths.items.len != spp) return error.InvalidImage;
    for (depths.items) |bits| if (bits != bps) return error.UnsupportedFormat;
    if (bps == 1 and (spp != 1 or predictor != 1)) return error.UnsupportedFormat;
    if (strip_offsets.items.len != 1 + (height - 1) / rows_per_strip) return error.InvalidImage;
    if (bps != 1 and bps != 8 and bps != 16) return error.UnsupportedFormat;
    if (formats.items.len != 0 and formats.items.len != spp) return error.InvalidImage;
    for (formats.items) |format| if (format != 1) return error.UnsupportedFormat;

    if (compression == 7 and (bps != 8 or predictor != 1 or spp != channels or fill_order != 1)) return error.UnsupportedFormat;
    if (compression == 4 and (bps != 1 or group4_options != 0 or (fill_order != 1 and fill_order != 2))) return error.UnsupportedFormat;

    // Strip count and dimensions guarantee full coverage on success.
    var out = try Image.GrayImage.init(allocator, width, height);
    errdefer out.deinit(allocator);

    const samples: usize = @as(usize, width) * spp;
    const row_bytes = (samples * bps + 7) / 8;
    const scratch = try allocator.alloc(u8, if (predictor == 2 or bps == 16) samples else 0);
    defer allocator.free(scratch);
    var y_cursor: u32 = 0;

    for (strip_offsets.items, strip_counts.items) |off, cnt| {
        if (@as(usize, off) + @as(usize, cnt) > bytes.len) return error.InvalidImage;
        const compressed = bytes[off .. off + cnt];
        const rows_in_strip = @min(rows_per_strip, height - y_cursor);
        const needed = @as(usize, rows_in_strip) * row_bytes;

        const decoded: []const u8 = switch (compression) {
            1 => if (compressed.len >= needed) compressed[0..needed] else return error.InvalidImage,
            4 => {
                const start = @as(usize, y_cursor) * width;
                try @import("group4.zig").decode(allocator, compressed, out.pixels[start..][0 .. rows_in_strip * width], width, photometric == 0, fill_order == 2);
                y_cursor += rows_in_strip;
                continue;
            },
            7 => {
                const start = @as(usize, y_cursor) * width;
                const pixels = out.pixels[start..][0 .. rows_in_strip * width];
                try @import("jpeg.zig").decodeStrip(.{ .pixels = pixels, .width = width, .height = rows_in_strip }, channels, compressed, jpeg_tables);
                if (photometric == 0) for (pixels) |*v| {
                    v.* = 255 - v.*;
                };
                y_cursor += rows_in_strip;
                continue;
            },
            32773 => try decodePackBits(allocator, compressed, needed),
            5 => try decodeLzw(allocator, compressed, needed),
            8, 32946 => blk: {
                const buffer = try allocator.alloc(u8, needed);
                errdefer allocator.free(buffer);
                var input: std.Io.Reader = .fixed(compressed);
                var window: [std.compress.flate.max_window_len]u8 = undefined;
                var decomp: std.compress.flate.Decompress = .init(&input, .zlib, &window);
                decomp.reader.readSliceAll(buffer) catch return error.InvalidImage;
                break :blk buffer;
            },
            else => return error.UnsupportedFormat,
        };
        defer if (compression != 1) allocator.free(decoded);

        for (0..rows_in_strip) |ry| {
            const raw = decoded[ry * row_bytes ..][0..row_bytes];
            const srow = if (bps == 16) blk: {
                reduce16(raw, scratch, spp, endian, predictor == 2);
                break :blk scratch;
            } else if (predictor == 2) blk: {
                // Restore horizontal differences per channel without modifying
                // the caller's input or copying an entire uncompressed strip.
                @memcpy(scratch[0..spp], raw[0..spp]);
                for (spp..row_bytes) |x| scratch[x] = raw[x] +% scratch[x - spp];
                break :blk scratch;
            } else raw;
            const drow = out.rowMut(y_cursor + @as(u32, @intCast(ry)));
            if (bps == 1) {
                for (0..width) |x| {
                    const bit = (srow[x >> 3] >> @intCast(7 - (x & 7))) & 1;
                    const white_is_zero = photometric == 0;
                    drow[x] = if ((bit != 0) == white_is_zero) 0 else 255;
                }
            } else if (spp == 1) {
                for (0..width) |x| {
                    drow[x] = if (photometric == 0) 255 - srow[x] else srow[x];
                }
            } else if (spp == 3) {
                luma.rgbRow(srow, drow);
            } else {
                for (0..width) |x| {
                    const pixel = srow[x * spp ..][0..spp];
                    const gray = if (channels == 1) pixel[0] else luma.rgb(pixel[0], pixel[1], pixel[2]);
                    const kind = extra orelse ExtraSample.unspecified;
                    drow[x] = kind.onWhite(gray, pixel[channels], photometric == 0);
                }
            }
        }
        y_cursor += rows_in_strip;
        if (y_cursor >= height) break;
    }

    if (y_cursor != height) return error.InvalidImage;
    return out;
}

// Keep the high byte as for 16-bit PNG. Differences must be accumulated
// at full precision first because the low byte can carry into the high byte.
fn reduce16(raw: []const u8, dst: []u8, spp: usize, endian: std.builtin.Endian, predict: bool) void {
    if (!predict) {
        const high: usize = if (endian == .little) 1 else 0;
        for (dst, 0..) |*value, i| value.* = raw[2 * i + high];
        return;
    }
    var previous: [4]u16 = @splat(0);
    var i: usize = 0;
    while (i < dst.len) : (i += spp) {
        for (0..spp) |channel| {
            const index = i + channel;
            previous[channel] +%= readU16(raw[2 * index ..][0..2], endian);
            dst[index] = @truncate(previous[channel] >> 8);
        }
    }
}

fn decodePackBits(allocator: std.mem.Allocator, src: []const u8, expected: usize) ![]u8 {
    var out = try allocator.alloc(u8, expected);
    errdefer allocator.free(out);
    var si: usize = 0;
    var di: usize = 0;
    while (si < src.len and di < expected) {
        const n: i8 = @bitCast(src[si]);
        si += 1;
        if (n >= 0) {
            const count: usize = @as(usize, @intCast(n)) + 1;
            if (si + count > src.len) return error.InvalidImage;
            const take = @min(count, expected - di);
            @memcpy(out[di .. di + take], src[si .. si + take]);
            si += count;
            di += take;
        } else if (n != -128) {
            const count: usize = @as(usize, @intCast(-@as(i16, n))) + 1;
            if (si >= src.len) return error.InvalidImage;
            const val = src[si];
            si += 1;
            const take = @min(count, expected - di);
            @memset(out[di .. di + take], val);
            di += take;
        }
    }
    if (di < expected) @memset(out[di..], 255);
    return out;
}

/// Pure-Zig TIFF 6.0 LZW decoder (MSB-first bit stream, Clear=256, EOI=257, early-change 9..12-bit).
fn decodeLzw(allocator: std.mem.Allocator, src: []const u8, expected: usize) ![]u8 {
    var out = try allocator.alloc(u8, expected);
    errdefer allocator.free(out);
    var di: usize = 0;

    var prefix: [4096]u16 = undefined;
    var suffix: [4096]u8 = undefined;
    var stack: [4096]u8 = undefined;
    for (0..256) |i| {
        prefix[i] = 0xFFFF;
        suffix[i] = @intCast(i);
    }

    var bit_pos: usize = 0;
    const total_bits = src.len * 8;
    var code_size: u5 = 9;
    var next_code: u16 = 258;
    var old_code: u16 = 0xFFFF;
    var first_char: u8 = 0;

    while (bit_pos + code_size <= total_bits and di < expected) {
        var code: u16 = 0;
        for (0..code_size) |_| {
            const byte_i = bit_pos >> 3;
            const bit_i: u3 = @intCast(7 - (bit_pos & 7));
            code = (code << 1) | @as(u16, (src[byte_i] >> bit_i) & 1);
            bit_pos += 1;
        }
        if (code == 257) break; // EOI
        if (code == 256) { // Clear
            code_size = 9;
            next_code = 258;
            old_code = 0xFFFF;
            continue;
        }
        if (old_code == 0xFFFF) {
            if (code >= 256) return error.InvalidImage;
            const ch: u8 = @intCast(code);
            if (di < expected) {
                out[di] = ch;
                di += 1;
            }
            old_code = code;
            first_char = ch;
            continue;
        }

        var in_code = code;
        var sp: usize = 0;
        if (code >= next_code) {
            if (code > next_code) return error.InvalidImage;
            stack[sp] = first_char;
            sp += 1;
            in_code = old_code;
        }
        while (in_code >= 256) {
            if (sp >= stack.len) return error.InvalidImage;
            stack[sp] = suffix[in_code];
            sp += 1;
            in_code = prefix[in_code];
            if (in_code == 0xFFFF) return error.InvalidImage;
        }
        first_char = @intCast(in_code);
        if (sp >= stack.len) return error.InvalidImage;
        stack[sp] = first_char;
        sp += 1;

        while (sp > 0 and di < expected) {
            sp -= 1;
            out[di] = stack[sp];
            di += 1;
        }

        if (next_code < 4096) {
            prefix[next_code] = old_code;
            suffix[next_code] = first_char;
            next_code += 1;
            // TIFF LZW uses "early change" (bump bit width one code earlier than GIF).
            if (next_code == 511 and code_size == 9) code_size = 10 else if (next_code == 1023 and code_size == 10) code_size = 11 else if (next_code == 2047 and code_size == 11) code_size = 12;
        }
        old_code = code;
    }

    if (di < expected) @memset(out[di..], 255);
    return out;
}

fn readU16(b: []const u8, e: std.builtin.Endian) u16 {
    return std.mem.readInt(u16, b[0..2], e);
}

fn readU32(b: []const u8, e: std.builtin.Endian) u32 {
    return std.mem.readInt(u32, b[0..4], e);
}

fn readTagScalar(entry: []const u8, ftype: u16, e: std.builtin.Endian) u32 {
    return switch (ftype) {
        3 => readU16(entry[8..10], e),
        4 => readU32(entry[8..12], e),
        else => readU32(entry[8..12], e),
    };
}

fn readTagArray(allocator: std.mem.Allocator, bytes: []const u8, entry: []const u8, ftype: u16, count: u32, e: std.builtin.Endian, out: *std.ArrayList(u32)) !void {
    const elem_size: usize = switch (ftype) {
        3 => 2,
        4 => 4,
        else => return error.UnsupportedFormat,
    };
    const total = @as(usize, count) * elem_size;
    if (total <= 4) {
        for (0..count) |i| {
            const v: u32 = if (ftype == 3) readU16(entry[8 + i * 2 ..][0..2], e) else readU32(entry[8..12], e);
            try out.append(allocator, v);
        }
    } else {
        const off: usize = readU32(entry[8..12], e);
        if (off + total > bytes.len) return error.InvalidImage;
        for (0..count) |i| {
            const v: u32 = if (ftype == 3) readU16(bytes[off + i * 2 ..][0..2], e) else readU32(bytes[off + i * 4 ..][0..4], e);
            try out.append(allocator, v);
        }
    }
}

test "TIFF decoder handles synthetic uncompressed grayscale TIFF" {
    const a = std.testing.allocator;
    // Build a minimal valid little-endian 4x2 uncompressed grayscale TIFF.
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.appendSlice(a, &.{ 'I', 'I', 42, 0, 8, 0, 0, 0 }); // Header -> IFD at 8
    const num_tags: u16 = 8;
    var u16b: [2]u8 = undefined;
    std.mem.writeInt(u16, &u16b, num_tags, .little);
    try buf.appendSlice(a, &u16b);
    const data_offset: u32 = 8 + 2 + num_tags * 12 + 4;
    const tags = [_][3]u32{
        .{ 256, 4, 4 }, // width=4
        .{ 257, 4, 2 }, // height=2
        .{ 258, 3, 8 }, // bps=8
        .{ 259, 3, 1 }, // uncompressed
        .{ 262, 3, 1 }, // BlackIsZero
        .{ 273, 4, data_offset }, // strip offset
        .{ 278, 4, 2 }, // rows per strip
        .{ 279, 4, 8 }, // strip byte count
    };
    for (tags) |t| {
        var e: [12]u8 = @splat(0);
        std.mem.writeInt(u16, e[0..2], @intCast(t[0]), .little);
        std.mem.writeInt(u16, e[2..4], @intCast(t[1]), .little);
        std.mem.writeInt(u32, e[4..8], 1, .little);
        if (t[1] == 3) std.mem.writeInt(u16, e[8..10], @intCast(t[2]), .little) else std.mem.writeInt(u32, e[8..12], t[2], .little);
        try buf.appendSlice(a, &e);
    }
    try buf.appendSlice(a, &.{ 0, 0, 0, 0 }); // next IFD = 0
    try buf.appendSlice(a, &.{ 10, 20, 30, 40, 50, 60, 70, 80 });

    try std.testing.expectEqual(@as(usize, 1), try pageCount(buf.items));
    const img = try decodeGrayPage(a, buf.items, 0);
    defer img.deinit(a);
    try std.testing.expectEqual(@as(u32, 4), img.width);
    try std.testing.expectEqual(@as(u32, 2), img.height);
    try std.testing.expectEqual(@as(u8, 80), img.at(3, 1));

    // Reinterpret the same eight bytes as a single 16-bit grayscale row.
    buf.items[10 + 12 + 8] = 1;
    buf.items[10 + 2 * 12 + 8] = 16;
    const high = try decodeGrayPage(a, buf.items, 0);
    defer high.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 20, 40, 60, 80 }, high.pixels);
    buf.items[10 + 12 + 8] = 2;
    try std.testing.expectError(error.InvalidImage, decodeGrayPage(a, buf.items, 0));
}

test "TIFF RGB depths, planar layout and missing strips" {
    const a = std.testing.allocator;
    inline for (.{ "rgb-le", "rgb-be", "rgba-le", "rgba-be" }) |name| {
        const im = try decodeGrayPage(a, @embedFile("fixtures/" ++ name ++ ".tif"), 0);
        defer im.deinit(a);
        try std.testing.expectEqualSlices(u8, &.{ 76, 150 }, im.pixels);
    }
    var file = @embedFile("fixtures/rgb-le.tif").*;
    file[10 + 12 + 8] = 2;
    try std.testing.expectError(error.InvalidImage, decodeGrayPage(a, &file, 0));
    file[10 + 12 + 8] = 1;
    file[10 + 4 * 12 + 8] = 3;
    try std.testing.expectError(error.UnsupportedFormat, decodeGrayPage(a, &file, 0));
    file[118] = 8;
    try std.testing.expectError(error.InvalidImage, pageCount(&file));
}
test "TIFF directory iterator visits a thousand offsets exactly once" {
    var bytes: [6008]u8 = @splat(0);
    @memcpy(bytes[0..8], "II\x2a\x00\x08\x00\x00\x00");
    for (0..999) |i| std.mem.writeInt(u32, bytes[10 + i * 6 ..][0..4], @intCast(14 + i * 6), .little);
    try std.testing.expectEqual(@as(usize, 1000), try pageCount(&bytes));
}

test "TIFF composites declared alpha over paper and preserves unspecified extra data" {
    const a = std.testing.allocator;
    var file = @embedFile("fixtures/rgba-le.tif").*;
    // Replace the optional Compression=1 entry with one SHORT ExtraSamples.
    const tag = 10 + 3 * 12;
    std.mem.writeInt(u16, file[tag..][0..2], 338, .little);
    @memcpy(file[130..], &[_]u8{ 0, 0, 0, 0, 64, 64, 64, 128 });
    for ([_][2]u8{ .{ 0, 64 }, .{ 255, 191 }, .{ 255, 159 } }, 0..) |expected, mode| {
        file[tag + 8] = @intCast(mode);
        const image = try decodeGrayPage(a, &file, 0);
        defer image.deinit(a);
        try std.testing.expectEqualSlices(u8, &expected, image.pixels);
    }

    // Switch to two inline 8-bit samples, gray and straight alpha.
    const bits = 10 + 2 * 12;
    file[bits + 4] = 2;
    @memcpy(file[bits + 8 ..][0..4], &[_]u8{ 8, 0, 8, 0 });
    file[10 + 4 * 12 + 8] = 1;
    file[10 + 6 * 12 + 8] = 2;
    file[10 + 8 * 12 + 8] = 4;
    @memcpy(file[130..134], &[_]u8{ 0, 0, 64, 128 });
    const gray = try decodeGrayPage(a, &file, 0);
    defer gray.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 255, 159 }, gray.pixels);
    file[10 + 4 * 12 + 8] = 0;
    const inverted = try decodeGrayPage(a, &file, 0);
    defer inverted.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 255, 223 }, inverted.pixels);
}

test "Group 4 TIFF resets reference line at each strip and honors FillOrder" {
    // Two single-row strips in one IFD. SHORT pairs fit inside the entry.
    const tags = [_][3]u16{
        .{ 256, 8, 0 }, .{ 257, 2, 0 }, .{ 258, 1, 0 },     .{ 259, 4, 0 },
        .{ 262, 0, 0 }, .{ 266, 2, 0 }, .{ 273, 122, 124 }, .{ 278, 1, 0 },
        .{ 279, 2, 1 },
    };
    var bytes: [125]u8 = @splat(0);
    @memcpy(bytes[0..10], &[_]u8{ 'I', 'I', 42, 0, 8, 0, 0, 0, tags.len, 0 });
    for (tags, 0..) |tag, i| {
        const entry = bytes[10 + i * 12 ..][0..12];
        std.mem.writeInt(u16, entry[0..2], tag[0], .little);
        entry[2] = 3;
        entry[4] = if (tag[2] == 0) 1 else 2;
        std.mem.writeInt(u16, entry[8..10], tag[1], .little);
        std.mem.writeInt(u16, entry[10..12], tag[2], .little);
    }
    // H(white 2, black 3) V0, then V0 against a fresh all-white line.
    @memcpy(bytes[122..], &[_]u8{ 0xf4, 0x02, 0x01 });
    const a = std.testing.allocator;
    const im = try decodeGrayPage(a, &bytes, 0);
    defer im.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 255, 255, 0, 0, 0, 255, 255, 255 }, im.row(0));
    for (im.row(1)) |pixel| try std.testing.expectEqual(255, pixel);
    bytes[124] = 0;
    try std.testing.expectError(error.InvalidImage, decodeGrayPage(a, &bytes, 0));
}

test "TIFF horizontal predictor restores each RGB row without copying the strip" {
    const height = 256;
    const header = 128;
    var bytes: [header + 6 * height]u8 = undefined;
    @memcpy(bytes[0..header], @embedFile("fixtures/rgb-le.tif")[0..header]);
    const tags = 10;
    inline for (.{ 1, 7 }) |i| std.mem.writeInt(u32, bytes[tags + i * 12 + 8 ..][0..4], height, .little);
    std.mem.writeInt(u32, bytes[tags + 8 * 12 + 8 ..][0..4], height * 6, .little);
    // Replace the optional default compression field with Predictor=2.
    std.mem.writeInt(u16, bytes[tags + 3 * 12 ..][0..2], 317, .little);
    bytes[tags + 3 * 12 + 8] = 2;
    for (0..height) |y| {
        @memcpy(bytes[header + 6 * y ..][0..6], &[_]u8{ 255, 0, 0, 1, 255, 0 });
    }
    var storage: [1024]u8 = undefined;
    var fixed = std.heap.FixedBufferAllocator.init(&storage);
    const img = try decodeGrayPage(fixed.allocator(), &bytes, 0);
    defer img.deinit(fixed.allocator());
    for (0..height) |y| {
        try std.testing.expectEqualSlices(u8, &.{ 76, 150 }, img.row(@intCast(y)));
        try std.testing.expectEqual(1, bytes[header + 6 * y + 3]);
    }
}

test "16-bit TIFF horizontal prediction carries low bytes independently per sample" {
    // Two RGB pixels. The second pixel wraps red and carries into green.
    const samples = [_]u16{ 0xffff, 0x12ff, 0x80aa, 1, 2, 0xff00 };
    for ([_]std.builtin.Endian{ .little, .big }) |endian| {
        var raw: [12]u8 = undefined;
        for (samples, 0..) |sample, i| std.mem.writeInt(u16, raw[2 * i ..][0..2], sample, endian);
        var dst: [6]u8 = undefined;
        reduce16(&raw, &dst, 3, endian, false);
        try std.testing.expectEqualSlices(u8, &.{ 255, 18, 128, 0, 0, 255 }, &dst);
        reduce16(&raw, &dst, 3, endian, true);
        try std.testing.expectEqualSlices(u8, &.{ 255, 18, 128, 0, 19, 127 }, &dst);
    }
}

test "JPEG TIFF accepts full and abbreviated strips only at the declared dimensions" {
    const a = std.testing.allocator;
    const jpeg = @import("jpeg.zig");
    const source = @embedFile("fixtures/baseline.jpg");
    const expected = try jpeg.decodeGray(a, source);
    defer expected.deinit(a);

    // Split the fixture's quantization and Huffman segments into JPEGTables.
    const tables = source[0..2].* ++ source[20..89].* ++ source[102..318].* ++ [_]u8{ 0xff, 0xd9 };
    const strip = source[0..2].* ++ source[89..102].* ++ source[318..source.len].*;
    const head = 8 + 2 + 8 * 12 + 4;
    var bytes: [head + tables.len + source.len]u8 = @splat(0);
    @memcpy(bytes[0..10], &[_]u8{ 'I', 'I', 42, 0, 8, 0, 0, 0, 8, 0 });
    const tags = [_][4]u32{
        .{ 256, 4, 1, 64 }, .{ 257, 4, 1, 16 },                .{ 258, 3, 1, 8 },         .{ 259, 3, 1, 7 },
        .{ 262, 3, 1, 1 },  .{ 273, 4, 1, head + tables.len }, .{ 279, 4, 1, strip.len }, .{ 347, 7, tables.len, head },
    };
    for (tags, 0..) |t, i| {
        const entry = bytes[10 + 12 * i ..][0..12];
        std.mem.writeInt(u16, entry[0..2], @intCast(t[0]), .little);
        std.mem.writeInt(u16, entry[2..4], @intCast(t[1]), .little);
        std.mem.writeInt(u32, entry[4..8], t[2], .little);
        std.mem.writeInt(u32, entry[8..12], t[3], .little);
    }
    @memcpy(bytes[head..][0..tables.len], &tables);
    @memcpy(bytes[head + tables.len ..][0..strip.len], &strip);
    const abbreviated = try decodeGrayPage(a, &bytes, 0);
    defer abbreviated.deinit(a);
    try std.testing.expectEqualSlices(u8, expected.pixels, abbreviated.pixels);
    bytes[head + tables.len - 1] = 0;
    try std.testing.expectError(error.InvalidImage, decodeGrayPage(a, &bytes, 0));

    // Omit the table tag and supply a complete JPEG stream instead.
    @memset(bytes[10 + 7 * 12 .. head], 0);
    bytes[8] = 7;
    std.mem.writeInt(u32, bytes[10 + 6 * 12 + 8 ..][0..4], source.len, .little);
    @memcpy(bytes[head + tables.len ..], source);
    const full = try decodeGrayPage(a, &bytes, 0);
    defer full.deinit(a);
    try std.testing.expectEqualSlices(u8, expected.pixels, full.pixels);
    bytes[18] = 63;
    try std.testing.expectError(error.InvalidImage, decodeGrayPage(a, &bytes, 0));
}
