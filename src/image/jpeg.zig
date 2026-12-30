//! Pure-Zig Baseline DCT JPEG decoder (SOF0, grayscale & YCbCr 4:4:4/4:2:2/4:2:0).
//! Decodes directly to luminance (Y channel) for OCR without wasted chroma work!
const std = @import("std");
const Image = @import("Image.zig");

const zigzag = [64]u8{
    0,  1,  8,  16, 9,  2,  3,  10,
    17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
};

const HuffTable = struct {
    defined: bool = false,
    counts: [16]u8 = @splat(0),
    symbols: [256]u8 = @splat(0),
    max_code: [17]i32 = @splat(-1),
    val_offset: [17]i32 = @splat(0),

    fn build(self: *HuffTable) !void {
        var code: i32 = 0;
        var k: i32 = 0;
        for (1..17) |bits| {
            const c: i32 = self.counts[bits - 1];
            if (c == 0) {
                self.max_code[bits] = -1;
            } else {
                // JPEG reserves the all-ones prefix for padding before a marker.
                if (code + c >= @as(i32, 1) << @intCast(bits)) return error.InvalidImage;
                self.val_offset[bits] = k - code;
                code += c;
                self.max_code[bits] = code - 1;
                k += c;
            }
            code <<= 1;
        }
        self.defined = true;
    }
};

const Component = struct {
    id: u8 = 0,
    h_samp: u8 = 1,
    v_samp: u8 = 1,
    qt_id: u8 = 0,
    dc_id: u8 = 0,
    ac_id: u8 = 0,
    dc_pred: i32 = 0,
};

const BitReader = struct {
    data: []const u8,
    pos: usize,
    buf: u32 = 0,
    bits: u5 = 0,

    fn ensure(self: *BitReader, n: u5) !void {
        while (self.bits < n) {
            if (self.pos >= self.data.len) return error.InvalidImage;
            const b = self.data[self.pos];
            self.pos += 1;
            if (b == 0xFF) {
                if (self.pos < self.data.len and self.data[self.pos] == 0x00) {
                    self.pos += 1; // stuffed zero byte
                } else return error.InvalidImage;
            }
            self.buf = (self.buf << 8) | b;
            self.bits += 8;
        }
    }

    fn readBits(self: *BitReader, n: u5) !u16 {
        if (n == 0) return 0;
        try self.ensure(n);
        const shift: u5 = self.bits - n;
        const mask: u32 = (@as(u32, 1) << n) - 1;
        const val: u16 = @intCast((self.buf >> shift) & mask);
        self.bits -= n;
        return val;
    }

    fn decodeHuff(self: *BitReader, tbl: *const HuffTable) !u8 {
        if (!tbl.defined) return error.InvalidImage;
        var code: i32 = 0;
        for (1..17) |len| {
            const bit = try self.readBits(1);
            code = (code << 1) | bit;
            if (code <= tbl.max_code[len]) {
                const idx = code + tbl.val_offset[len];
                if (idx < 0 or idx >= 256) return error.InvalidImage;
                return tbl.symbols[@intCast(idx)];
            }
        }
        return error.InvalidImage;
    }

    fn marker(self: *BitReader, expected: u8) !void {
        self.alignByte();
        if (self.pos >= self.data.len or self.data[self.pos] != 0xff) return error.InvalidImage;
        while (self.pos < self.data.len and self.data[self.pos] == 0xff) self.pos += 1;
        if (self.pos >= self.data.len or self.data[self.pos] != expected) return error.InvalidImage;
        self.pos += 1;
    }
    fn alignByte(self: *BitReader) void {
        self.bits = 0;
        self.buf = 0;
    }
};

fn extend(v: u16, bits: u5) i32 {
    if (bits == 0) return 0;
    const half: i32 = @as(i32, 1) << (bits - 1);
    const iv: i32 = v;
    if (iv < half) {
        return iv - ((@as(i32, 1) << bits) - 1);
    }
    return iv;
}

/// Loeffler 1-D inverse transform, with 13 fractional bits in the
/// rotation constants. Keep wide intermediates for large quantizers.
fn inverse1d(comptime T: type, x: [8]@Vector(8, T), comptime shift: comptime_int) [8]@Vector(8, T) {
    const Lane = @Vector(8, T);
    const rounding: Lane = @splat(@as(T, 1) << (shift - 1));
    const dc = (x[0] << @splat(13)) + rounding;
    if (@reduce(.Or, x[1] | x[2] | x[3] | x[4] | x[5] | x[6] | x[7]) == 0)
        return @splat(dc >> @splat(shift));

    const a = dc + (x[4] << @splat(13));
    const b = dc - (x[4] << @splat(13));
    const rotation = (x[2] + x[6]) * @as(Lane, @splat(4433));
    const c = rotation + x[2] * @as(Lane, @splat(6270));
    const d = rotation - x[6] * @as(Lane, @splat(15137));
    const even = [4]Lane{ a + c, b + d, b - d, a - c };

    const p = (x[1] + x[7]) * @as(Lane, @splat(7373));
    const q = (x[3] + x[5]) * @as(Lane, @splat(20995));
    const sum = (x[1] + x[3] + x[5] + x[7]) * @as(Lane, @splat(9633));
    const r = sum - (x[3] + x[7]) * @as(Lane, @splat(16069));
    const s = sum - (x[1] + x[5]) * @as(Lane, @splat(3196));
    const odd = [4]Lane{
        @as(Lane, @splat(12299)) * x[1] - p + s,
        @as(Lane, @splat(25172)) * x[3] - q + r,
        @as(Lane, @splat(16819)) * x[5] - q + s,
        @as(Lane, @splat(2446)) * x[7] - p + r,
    };
    var result: [8]Lane = undefined;
    inline for (0..4) |i| {
        result[i] = (even[i] + odd[i]) >> @splat(shift);
        result[7 - i] = (even[i] - odd[i]) >> @splat(shift);
    }
    return result;
}

fn idct8x8(block: *const [64]i32, out: *[64]u8) void {
    // Each intermediate in inverse1d has absolute coefficient sum below
    // 63,488. With inputs up to 1,024, the rounded column pass produces
    // at most 31,744, leaving room for the row pass and its rounding bias.
    var largest: @Vector(8, u32) = @splat(0);
    inline for (0..8) |i| largest = @max(largest, @abs(@as(@Vector(8, i32), block[i * 8 ..][0..8].*)));
    if (@reduce(.Max, largest) <= 1024) {
        transform(i32, block, out);
    } else {
        transform(i64, block, out);
    }
}

fn transform(comptime T: type, block: *const [64]i32, out: *[64]u8) void {
    const Lane = @Vector(8, T);
    // The first pass rounds columns with two fractional bits. Transpose
    // so the same eight-lane kernel can remove the factor of eight on rows.
    var rows: [8]Lane = undefined;
    inline for (0..8) |i| rows[i] = @intCast(@as(@Vector(8, i32), block[i * 8 ..][0..8].*));
    const first = inverse1d(T, rows, 13 - 2);
    var cols: [8]Lane = undefined;
    inline for (0..8) |i| {
        inline for (0..8) |j| cols[i][j] = first[j][i];
    }
    const second = inverse1d(T, cols, 13 + 2 + 3);
    inline for (0..8) |i| {
        inline for (0..8) |j| out[i * 8 + j] = @intCast(std.math.clamp(second[j][i] + 128, 0, 255));
    }
}

pub fn decodeGray(allocator: std.mem.Allocator, bytes: []const u8) !Image.GrayImage {
    return decode(.{ .owned = allocator }, bytes, null);
}

/// TIFF strips may omit tables held in a separate tables-only JPEG stream.
/// Write into the caller's page after checking the strip frame dimensions.
pub fn decodeStrip(dst: Image.GrayImage, components: u32, data: []const u8, tables: ?[]const u8) !void {
    if (dst.pixels.len != try Image.validateDimensions(dst.width, dst.height)) return error.InvalidDimensions;
    _ = try decode(.{ .strip = .{ .image = dst, .components = components } }, data, tables);
}

const Destination = union(enum) {
    owned: std.mem.Allocator,
    strip: struct { image: Image.GrayImage, components: u32 },
};

fn decode(dst: Destination, data: []const u8, tables: ?[]const u8) !Image.GrayImage {
    const soi = &[_]u8{ 0xff, 0xd8 };
    if (!std.mem.startsWith(u8, data, soi)) return error.InvalidImage;
    var in_tables = tables != null;
    var bytes = tables orelse data;
    if (!std.mem.startsWith(u8, bytes, soi)) return error.InvalidImage;

    var qtables: [4][64]u16 = @splat(@splat(1));
    var qdefined: [4]bool = @splat(false);
    var dc_tables: [4]HuffTable = @splat(.{});
    var ac_tables: [4]HuffTable = @splat(.{});
    var comps: [4]Component = @splat(.{});
    var num_comps: usize = 0;
    var width: u32 = 0;
    var height: u32 = 0;
    var restart_interval: u16 = 0;

    var pos: usize = 2;
    while (pos + 2 <= bytes.len) {
        if (bytes[pos] != 0xFF) {
            pos += 1;
            continue;
        }
        while (pos < bytes.len and bytes[pos] == 0xFF) pos += 1;
        if (pos >= bytes.len) break;
        const marker = bytes[pos];
        pos += 1;

        if (marker == 0xD9) {
            if (!in_tables or pos != bytes.len) return error.InvalidImage;
            in_tables = false;
            bytes = data;
            pos = 2;
            continue;
        }
        if (in_tables and marker != 0xdb and marker != 0xc4 and marker != 0xfe and
            !(marker >= 0xe0 and marker <= 0xef)) return error.InvalidImage;
        if (marker == 0x01 or (marker >= 0xD0 and marker <= 0xD7)) continue;
        if (pos + 2 > bytes.len) return error.InvalidImage;
        const seg_len = std.mem.readInt(u16, bytes[pos..][0..2], .big);
        if (seg_len < 2 or pos + seg_len > bytes.len) return error.InvalidImage;
        const seg = bytes[pos + 2 .. pos + seg_len];
        pos += seg_len;

        switch (marker) {
            0xDB => { // DQT
                var s: usize = 0;
                while (s < seg.len) {
                    const pq = seg[s] >> 4;
                    const tq = seg[s] & 0x0F;
                    s += 1;
                    if (tq >= 4) return error.InvalidImage;
                    if (pq == 0) {
                        if (s + 64 > seg.len) return error.InvalidImage;
                        for (0..64) |i| qtables[tq][zigzag[i]] = seg[s + i];
                        s += 64;
                    } else if (pq == 1) {
                        if (s + 128 > seg.len) return error.InvalidImage;
                        for (0..64) |i| qtables[tq][zigzag[i]] = std.mem.readInt(u16, seg[s + i * 2 ..][0..2], .big);
                        s += 128;
                    } else return error.InvalidImage;
                    qdefined[tq] = true;
                }
            },
            0xC0 => { // SOF0 Baseline DCT
                if (seg.len < 6) return error.InvalidImage;
                const prec = seg[0];
                if (prec != 8) return error.UnsupportedFormat;
                height = std.mem.readInt(u16, seg[1..3], .big);
                width = std.mem.readInt(u16, seg[3..5], .big);
                _ = try Image.validateDimensions(width, height);
                num_comps = seg[5];
                if (num_comps == 0 or num_comps > 4 or seg.len < 6 + num_comps * 3) return error.InvalidImage;
                for (0..num_comps) |c| {
                    comps[c].id = seg[6 + c * 3];
                    comps[c].h_samp = seg[6 + c * 3 + 1] >> 4;
                    comps[c].v_samp = seg[6 + c * 3 + 1] & 0x0F;
                    comps[c].qt_id = seg[6 + c * 3 + 2];
                    if (comps[c].h_samp == 0 or comps[c].v_samp == 0 or comps[c].h_samp > 4 or comps[c].v_samp > 4 or comps[c].qt_id >= 4) {
                        return error.InvalidImage;
                    }
                }
            },
            0xC2 => return error.UnsupportedFormat, // Progressive JPEG
            0xC4 => { // DHT
                var s: usize = 0;
                while (s < seg.len) {
                    if (s + 17 > seg.len) return error.InvalidImage;
                    const tc = seg[s] >> 4;
                    const th = seg[s] & 0x0F;
                    s += 1;
                    if (tc > 1 or th >= 4) return error.InvalidImage;
                    var tbl: *HuffTable = if (tc == 0) &dc_tables[th] else &ac_tables[th];
                    tbl.* = .{};
                    var total: usize = 0;
                    for (0..16) |i| {
                        tbl.counts[i] = seg[s + i];
                        total += seg[s + i];
                    }
                    s += 16;
                    if (total > 256 or s + total > seg.len) return error.InvalidImage;
                    @memcpy(tbl.symbols[0..total], seg[s .. s + total]);
                    s += total;
                    try tbl.build();
                }
            },
            0xDD => { // DRI
                if (seg.len != 2) return error.InvalidImage;
                restart_interval = std.mem.readInt(u16, seg[0..2], .big);
            },
            0xDA => { // SOS — decode scan directly into GrayImage (Y channel)
                if (width == 0 or height == 0 or num_comps == 0) return error.InvalidImage;
                if (seg.len < 1) return error.InvalidImage;
                const ns = seg[0];
                if (ns != num_comps) return error.UnsupportedFormat;
                if (ns == 0 or seg.len < 1 + @as(usize, ns) * 2 + 3) return error.InvalidImage;
                var scan_map: [4]usize = @splat(0);
                for (0..ns) |si| {
                    const cid = seg[1 + si * 2];
                    const td_ta = seg[1 + si * 2 + 1];
                    var found = false;
                    for (0..num_comps) |c| {
                        if (comps[c].id == cid) {
                            comps[c].dc_id = td_ta >> 4;
                            comps[c].ac_id = td_ta & 0x0F;
                            if (comps[c].dc_id >= 4 or comps[c].ac_id >= 4) return error.InvalidImage;
                            if (std.mem.indexOfScalar(usize, scan_map[0..si], c) != null) return error.InvalidImage;
                            scan_map[si] = c;
                            found = true;
                            break;
                        }
                    }
                    if (!found) return error.InvalidImage;
                }

                var max_h: u32 = 1;
                var max_v: u32 = 1;
                for (0..num_comps) |c| {
                    max_h = @max(max_h, comps[c].h_samp);
                    max_v = @max(max_v, comps[c].v_samp);
                }
                const mcu_w = max_h * 8;
                const mcu_h = max_v * 8;
                const mcus_x = (width + mcu_w - 1) / mcu_w;
                const mcus_y = (height + mcu_h - 1) / mcu_h;

                if (comps[0].h_samp != max_h or comps[0].v_samp != max_v) return error.UnsupportedFormat;
                var out = switch (dst) {
                    .owned => |allocator| try Image.GrayImage.init(allocator, width, height),
                    .strip => |strip| blk: {
                        if (strip.image.width != width or strip.image.height != height or strip.components != num_comps)
                            return error.InvalidImage;
                        break :blk strip.image;
                    },
                };
                errdefer if (dst == .owned) out.deinit(dst.owned);

                var br = BitReader{ .data = bytes, .pos = pos };
                var mcu_idx: u32 = 0;

                for (0..mcus_y) |my| {
                    for (0..mcus_x) |mx| {
                        if (restart_interval > 0 and mcu_idx > 0 and (mcu_idx % restart_interval) == 0) {
                            try br.marker(@intCast(0xd0 + (mcu_idx / restart_interval - 1) % 8));
                            for (0..num_comps) |c| comps[c].dc_pred = 0;
                        }
                        mcu_idx += 1;

                        for (0..ns) |si| {
                            const cidx = scan_map[si];
                            const comp = &comps[cidx];
                            if (!qdefined[comp.qt_id]) return error.InvalidImage;
                            const qt = &qtables[comp.qt_id];
                            const dct = &dc_tables[comp.dc_id];
                            const act = &ac_tables[comp.ac_id];

                            for (0..comp.v_samp) |bv| {
                                for (0..comp.h_samp) |bh| {
                                    var coeffs: [64]i32 = @splat(0);
                                    const s_dc = try br.decodeHuff(dct);
                                    if (s_dc > 11) return error.InvalidImage;
                                    const diff = extend(try br.readBits(@intCast(s_dc)), @intCast(s_dc));
                                    // Baseline DC uses signed 11-bit precision before differencing.
                                    comp.dc_pred += diff;
                                    if (comp.dc_pred < -1024 or comp.dc_pred > 1023) return error.InvalidImage;
                                    coeffs[0] = comp.dc_pred * @as(i32, qt[0]);

                                    var k: usize = 1;
                                    while (k < 64) {
                                        const rs = try br.decodeHuff(act);
                                        if (rs == 0x00) break; // EOB
                                        const run = rs >> 4;
                                        const size = rs & 0x0F;
                                        if (size == 0) {
                                            // Only ZRL can encode a nonempty run without a value.
                                            if (run != 15 or k + 16 > 64) return error.InvalidImage;
                                            k += 16;
                                            continue;
                                        }
                                        k += run;
                                        if (size > 10 or k >= 64) return error.InvalidImage;
                                        const val = extend(try br.readBits(@intCast(size)), @intCast(size));
                                        const zz = zigzag[k];
                                        coeffs[zz] = val * @as(i32, qt[zz]);
                                        k += 1;
                                    }

                                    // Component 0 is luminance (Y) in both grayscale and YCbCr JPEGs!
                                    if (cidx == 0) {
                                        var px8: [64]u8 = undefined;
                                        if (k == 1) {
                                            // EOB immediately after DC means a constant block.
                                            const dc = (@as(i64, coeffs[0]) + 4) >> 3;
                                            @memset(&px8, @intCast(std.math.clamp(dc + 128, 0, 255)));
                                        } else {
                                            idct8x8(&coeffs, &px8);
                                        }
                                        const bx = @as(u32, @intCast(mx)) * mcu_w + @as(u32, @intCast(bh)) * 8;
                                        const by = @as(u32, @intCast(my)) * mcu_h + @as(u32, @intCast(bv)) * 8;
                                        for (0..8) |py| {
                                            const dy = by + @as(u32, @intCast(py));
                                            if (dy >= height) break;
                                            for (0..8) |px| {
                                                const dx = bx + @as(u32, @intCast(px));
                                                if (dx >= width) break;
                                                out.set(dx, dy, px8[py * 8 + px]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                try br.marker(0xd9);
                return out;
            },
            else => {},
        }
    }
    return error.InvalidImage;
}

test "JPEG decoder rejects invalid and truncated buffers safely" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidImage, decodeGray(a, "not a jpeg"));
    try std.testing.expectError(error.InvalidImage, decodeGray(a, &.{ 0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x02 }));
}

test "JPEG baseline and restart scans require complete entropy and ordered markers" {
    const a = std.testing.allocator;
    const basic = @embedFile("fixtures/baseline.jpg");
    var restarted = @embedFile("fixtures/restart.jpg").*;
    const img = try decodeGray(a, basic);
    defer img.deinit(a);
    const img2 = try decodeGray(a, &restarted);
    defer img2.deinit(a);
    try std.testing.expectEqualSlices(u8, img.pixels, img2.pixels);
    try std.testing.expectError(error.InvalidImage, decodeGray(a, basic[0 .. basic.len - 10]));
    restarted[std.mem.indexOf(u8, &restarted, &.{ 255, 208 }).? + 1] = 209;
    try std.testing.expectError(error.InvalidImage, decodeGray(a, &restarted));
}

test "JPEG luminance matches integer reference rounding on both transform passes" {
    const a = std.testing.allocator;
    const image = try decodeGray(a, @embedFile("fixtures/baseline.jpg"));
    defer image.deinit(a);
    // libjpeg grayscale output, including eight samples where rounding
    // only at the end of the full two-dimensional transform differs.
    try std.testing.expectEqual(@as(u32, 0x0c6703a2), std.hash.Crc32.hash(image.pixels));

    // A half step rounds toward positive infinity even for negative DC.
    var block: [64]i32 = @splat(0);
    var pixels: [64]u8 = undefined;
    for ([_]i32{ -1024, -12, -4, 4, 12, 1023 }, [_]u8{ 0, 127, 128, 129, 130, 255 }) |dc, expected| {
        block[0] = dc;
        idct8x8(&block, &pixels);
        for (pixels) |pixel| try std.testing.expectEqual(expected, pixel);
    }
}

test "JPEG narrow and wide inverse transforms agree at the coefficient bound" {
    var rng = std.Random.DefaultPrng.init(7419);
    var block: [64]i32 = undefined;
    var pixels: [64]u8 = undefined;
    var wide: [64]u8 = undefined;
    for (0..64) |i| {
        for (&block) |*v| v.* = if (i < 32) (if (rng.random().boolean()) 1024 else -1024) else rng.random().intRangeAtMost(i32, -1024, 1024);
        idct8x8(&block, &pixels);
        transform(i64, &block, &wide);
        try std.testing.expectEqualSlices(u8, &wide, &pixels);
    }
    @memset(&block, 0);
    block[1] = std.math.maxInt(i32);
    idct8x8(&block, &pixels);
    for (pixels, 0..) |value, i| try std.testing.expectEqual(@as(u8, if (i % 8 < 4) 255 else 0), value);
}

test "baseline JPEG bounds difference categories, absolute DC and AC runs" {
    // One 8x8 component, a unit quantizer, and one one-bit code per table.
    const header = [_]u8{ 0xff, 0xd8, 0xff, 0xdb, 0, 67, 0 } ++ @as([64]u8, @splat(1)) ++
        [_]u8{ 0xff, 0xc0, 0, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0, 0xff, 0xc4, 0, 38 };
    const counts = [_]u8{1} ++ @as([15]u8, @splat(0));
    const scan = [_]u8{ 0xff, 0xda, 0, 8, 1, 1, 0, 0, 63, 0 };
    const a = std.testing.allocator;
    var bytes = header ++ [_]u8{0} ++ counts ++ [_]u8{ 0, 0x10 } ++ counts ++ [_]u8{0} ++ scan ++ [_]u8{ 0x3f, 0xff, 0xd9 };
    const flat = try decodeGray(a, &bytes);
    defer flat.deinit(a);
    for (flat.pixels) |pixel| try std.testing.expectEqual(128, pixel);
    const ac = header.len + 35;
    for ([_]u8{ 0x10, 0x0b, 0xf0, 0xf1 }) |invalid| {
        bytes[ac] = invalid;
        bytes[bytes.len - 3] = 0;
        try std.testing.expectError(error.InvalidImage, decodeGray(a, &bytes));
    }
    bytes[ac] = 0;
    // Positive 1024 cannot be the first DC predictor, even though a
    // difference of that size is allowed between two valid predictors.
    var large = bytes[0 .. bytes.len - 3].* ++ [_]u8{ 0x40, 0x07, 0xff, 0xd9 };
    large[header.len + 17] = 11;
    try std.testing.expectError(error.InvalidImage, decodeGray(a, &large));
    // The most negative absolute DC value is valid.
    large[large.len - 4] = 0x3f;
    large[large.len - 3] = 0xf7;
    const black = try decodeGray(a, &large);
    defer black.deinit(a);
    for (black.pixels) |pixel| try std.testing.expectEqual(0, pixel);
    large[header.len + 17] = 12;
    try std.testing.expectError(error.InvalidImage, decodeGray(a, &large));
    var table: HuffTable = .{};
    table.counts[0] = 2;
    try std.testing.expectError(error.InvalidImage, table.build());
}
