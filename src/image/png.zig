//! Pure-Zig PNG decoder & encoder supporting grayscale, RGB, RGBA, palette,
//! grayscale+alpha, 1/2/4/8/16-bit depths, all 5 scanline filters, and Adam7.
const std = @import("std");
const Image = @import("Image.zig");

const png_sig = [8]u8{ 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A };

pub const Header = struct {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    interlace: u8,
};

pub fn readHeader(bytes: []const u8) !Header {
    if (bytes.len < 33 or !std.mem.eql(u8, bytes[0..8], &png_sig)) return error.InvalidImage;
    const chunk_len = std.mem.readInt(u32, bytes[8..12], .big);
    if (chunk_len != 13 or !std.mem.eql(u8, bytes[12..16], "IHDR")) return error.InvalidImage;
    const width = std.mem.readInt(u32, bytes[16..20], .big);
    const height = std.mem.readInt(u32, bytes[20..24], .big);
    _ = try Image.validateDimensions(width, height);
    const bit_depth = bytes[24];
    const color_type = bytes[25];
    const compression = bytes[26];
    const filter = bytes[27];
    const interlace = bytes[28];
    if (compression != 0 or filter != 0 or interlace > 1) return error.InvalidImage;

    const valid_depth = switch (color_type) {
        0 => bit_depth == 1 or bit_depth == 2 or bit_depth == 4 or bit_depth == 8 or bit_depth == 16,
        2, 4, 6 => bit_depth == 8 or bit_depth == 16,
        3 => bit_depth == 1 or bit_depth == 2 or bit_depth == 4 or bit_depth == 8,
        else => false,
    };
    if (!valid_depth) return error.InvalidImage;

    return .{
        .width = width,
        .height = height,
        .bit_depth = bit_depth,
        .color_type = color_type,
        .interlace = interlace,
    };
}

pub fn decodeGray(allocator: std.mem.Allocator, bytes: []const u8) !Image.GrayImage {
    const hdr = try readHeader(bytes);

    var idat: std.ArrayList(u8) = .empty;
    defer idat.deinit(allocator);
    var first_idat: []const u8 = &.{};
    var idat_count: usize = 0;
    var palette: []const u8 = &.{};
    var trns: []const u8 = &.{};
    var saw_iend = false;

    var pos: usize = 8;
    while (pos + 12 <= bytes.len) {
        const len = std.mem.readInt(u32, bytes[pos..][0..4], .big);
        const ctype = bytes[pos + 4 ..][0..4];
        const data_start = pos + 8;
        if (data_start + @as(usize, len) + 4 > bytes.len) return error.InvalidImage;
        const data = bytes[data_start .. data_start + len];
        if (std.hash.Crc32.hash(bytes[pos + 4 .. data_start + len]) != std.mem.readInt(u32, bytes[data_start + len ..][0..4], .big)) return error.InvalidPngCrc;
        pos = data_start + len + 4;
        if (std.mem.eql(u8, ctype, "tRNS")) {
            if (trns.len != 0 or idat_count != 0 or len == 0) return error.InvalidImage;
            if (switch (hdr.color_type) {
                0 => len != 2,
                2 => len != 6,
                3 => len > palette.len / 3,
                else => true,
            }) return error.InvalidImage;
            trns = data;
        }

        if (std.mem.eql(u8, ctype, "PLTE")) {
            if (len % 3 != 0 or len == 0 or len > 768) return error.InvalidImage;
            palette = data;
        } else if (std.mem.eql(u8, ctype, "IDAT")) {
            if (idat_count == 0) {
                if (data.len > 128 * 1024 * 1024) return error.ImageTooLarge;
                first_idat = data;
            } else {
                if (idat_count == 1) {
                    if (first_idat.len + data.len > 128 * 1024 * 1024) return error.ImageTooLarge;
                    try idat.ensureTotalCapacity(allocator, first_idat.len + data.len);
                    try idat.appendSlice(allocator, first_idat);
                }
                if (idat.items.len + data.len > 128 * 1024 * 1024) return error.ImageTooLarge;
                try idat.appendSlice(allocator, data);
            }
            idat_count += 1;
        } else if (std.mem.eql(u8, ctype, "IEND")) {
            saw_iend = true;
            break;
        }
    }
    const idat_slice = if (idat_count == 1) first_idat else idat.items;
    if (!saw_iend or idat_slice.len == 0) return error.InvalidImage;
    if (hdr.color_type == 3 and palette.len == 0) return error.InvalidImage;

    const channels: usize = switch (hdr.color_type) {
        0, 3 => 1,
        4 => 2,
        2 => 3,
        6 => 4,
        else => unreachable,
    };
    const bpp: usize = @max(1, (channels * hdr.bit_depth + 7) / 8);

    // Enforce max decompressed size before streaming inflate.
    const expected_raw = expectedRawSize(hdr, channels);
    if (expected_raw > 256 * 1024 * 1024) return error.ImageTooLarge;

    // Stream zlib inflation scanline-by-scanline into an L1-hot row buffer (e.g. 12 KB
    // instead of a 9.4 MB full-image buffer — zero mmap/page-fault/TLB-shootdown overhead!).
    var input: std.Io.Reader = .fixed(idat_slice);
    var window: [std.compress.flate.max_window_len]u8 = undefined;
    var decomp: std.compress.flate.Decompress = .init(&input, .zlib, &window);

    var out = try Image.GrayImage.init(allocator, hdr.width, hdr.height);
    errdefer out.deinit(allocator);

    if (hdr.interlace == 0) {
        const stride = rowBytes(hdr.width, channels, hdr.bit_depth);
        const scanline = try allocator.alloc(u8, 1 + stride);
        defer allocator.free(scanline);
        var prev = try allocator.alloc(u8, stride);
        defer allocator.free(prev);
        @memset(prev, 0);
        var curr = try allocator.alloc(u8, stride);
        defer allocator.free(curr);

        for (0..hdr.height) |y| {
            decomp.reader.readSliceAll(scanline) catch return error.InvalidImage;
            try unfilterRow(scanline[0], scanline[1..], prev, curr, bpp);
            try decodeScanlineToGray(curr, hdr.width, hdr.color_type, hdr.bit_depth, palette, trns, out.rowMut(@intCast(y)));
            std.mem.swap([]u8, &prev, &curr);
        }
    } else {
        // Adam7 interlacing (7 passes), also streamed scanline-by-scanline.
        const start_x = [7]u32{ 0, 4, 0, 2, 0, 1, 0 };
        const start_y = [7]u32{ 0, 0, 4, 0, 2, 0, 1 };
        const step_x = [7]u32{ 8, 8, 4, 4, 2, 2, 1 };
        const step_y = [7]u32{ 8, 8, 8, 4, 4, 2, 2 };

        const max_stride = rowBytes(hdr.width, channels, hdr.bit_depth);
        const scanline = try allocator.alloc(u8, 1 + max_stride);
        defer allocator.free(scanline);
        var prev = try allocator.alloc(u8, max_stride);
        defer allocator.free(prev);
        var curr = try allocator.alloc(u8, max_stride);
        defer allocator.free(curr);
        const pass_gray = try allocator.alloc(u8, hdr.width);
        defer allocator.free(pass_gray);

        for (0..7) |p| {
            if (hdr.width <= start_x[p] or hdr.height <= start_y[p]) continue;
            const pw = (hdr.width - start_x[p] + step_x[p] - 1) / step_x[p];
            const ph = (hdr.height - start_y[p] + step_y[p] - 1) / step_y[p];
            const stride = rowBytes(pw, channels, hdr.bit_depth);
            @memset(prev[0..stride], 0);
            for (0..ph) |py| {
                decomp.reader.readSliceAll(scanline[0 .. 1 + stride]) catch return error.InvalidImage;
                try unfilterRow(scanline[0], scanline[1 .. 1 + stride], prev[0..stride], curr[0..stride], bpp);
                try decodeScanlineToGray(curr[0..stride], pw, hdr.color_type, hdr.bit_depth, palette, trns, pass_gray[0..pw]);
                const dst_y = start_y[p] + @as(u32, @intCast(py)) * step_y[p];
                const drow = out.rowMut(dst_y);
                for (0..pw) |px| {
                    drow[start_x[p] + @as(u32, @intCast(px)) * step_x[p]] = pass_gray[px];
                }
                std.mem.swap([]u8, &prev, &curr);
            }
        }
    }

    return out;
}

pub fn encodeGray(allocator: std.mem.Allocator, img: Image.GrayImage) ![]u8 {
    // Build raw filtered scanlines (using Sub filter on rows > 0? Filter 0/1 adaptive is super fast and compresses well).
    const stride: usize = img.width;
    const raw = try allocator.alloc(u8, @as(usize, img.height) * (1 + stride));
    defer allocator.free(raw);

    for (0..img.height) |y| {
        const srow = img.row(@intCast(y));
        const dbase = y * (1 + stride);
        raw[dbase] = 1; // Sub filter: simple, fast, great compression for grayscale text
        var prev: u8 = 0;
        for (0..stride) |x| {
            raw[dbase + 1 + x] = srow[x] -% prev;
            prev = srow[x];
        }
    }

    // Compress scanlines with zlib via std.compress.flate.
    var zout = try std.Io.Writer.Allocating.initCapacity(allocator, @max(@as(usize, 4096), raw.len / 4));
    defer zout.deinit();
    const window = try allocator.alloc(u8, std.compress.flate.max_window_len);
    defer allocator.free(window);
    const comp = try allocator.create(std.compress.flate.Compress);
    defer allocator.destroy(comp);
    comp.* = try .init(&zout.writer, window, .zlib, .level_6);
    try comp.writer.writeAll(raw);
    try comp.finish();
    const idat = zout.written();

    // Assemble PNG file: signature + IHDR + IDAT + IEND.
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, &png_sig);

    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], img.width, .big);
    std.mem.writeInt(u32, ihdr[4..8], img.height, .big);
    ihdr[8] = 8; // 8-bit
    ihdr[9] = 0; // grayscale
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    try appendChunk(allocator, &out, "IHDR", &ihdr);
    try appendChunk(allocator, &out, "IDAT", idat);
    try appendChunk(allocator, &out, "IEND", &.{});
    return try out.toOwnedSlice(allocator);
}

fn appendChunk(allocator: std.mem.Allocator, out: *std.ArrayList(u8), ctype: *const [4]u8, data: []const u8) !void {
    var len_buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &len_buf, @intCast(data.len), .big);
    try out.appendSlice(allocator, &len_buf);
    try out.appendSlice(allocator, ctype);
    try out.appendSlice(allocator, data);

    var hasher = std.hash.Crc32.init();
    hasher.update(ctype);
    hasher.update(data);
    var crc_buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &crc_buf, hasher.final(), .big);
    try out.appendSlice(allocator, &crc_buf);
}

fn rowBytes(width: u32, channels: usize, bit_depth: u8) usize {
    return (@as(usize, width) * channels * bit_depth + 7) / 8;
}

fn expectedRawSize(hdr: Header, channels: usize) usize {
    if (hdr.interlace == 0) {
        return @as(usize, hdr.height) * (1 + rowBytes(hdr.width, channels, hdr.bit_depth));
    }
    const start_x = [7]u32{ 0, 4, 0, 2, 0, 1, 0 };
    const start_y = [7]u32{ 0, 0, 4, 0, 2, 0, 1 };
    const step_x = [7]u32{ 8, 8, 4, 4, 2, 2, 1 };
    const step_y = [7]u32{ 8, 8, 8, 4, 4, 2, 2 };
    var total: usize = 0;
    for (0..7) |p| {
        if (hdr.width <= start_x[p] or hdr.height <= start_y[p]) continue;
        const pw = (hdr.width - start_x[p] + step_x[p] - 1) / step_x[p];
        const ph = (hdr.height - start_y[p] + step_y[p] - 1) / step_y[p];
        total += @as(usize, ph) * (1 + rowBytes(pw, channels, hdr.bit_depth));
    }
    return total;
}

inline fn paeth(a: u8, b: u8, c: u8) u8 {
    const ia: i32 = a;
    const ib: i32 = b;
    const ic: i32 = c;
    const pa = @abs(ib - ic);
    const pb = @abs(ia - ic);
    const pc = @abs(ia + ib - (ic << 1));
    const ab_sel = if (pa <= pb) a else b;
    const ab_min = @min(pa, pb);
    return if (ab_min <= pc) ab_sel else c;
}

fn unfilterPaethBpp3(src: []const u8, prev: []const u8, dst: []u8) void {
    const n = src.len;
    if (n < 3) {
        for (0..n) |i| dst[i] = src[i] +% prev[i];
        return;
    }
    const mask: @Vector(4, i16) = @splat(0xFF);
    const sh1: @Vector(4, u4) = @splat(1);
    var a_v: @Vector(4, i16) = .{
        @as(i16, src[0] +% prev[0]),
        @as(i16, src[1] +% prev[1]),
        @as(i16, src[2] +% prev[2]),
        0,
    };
    dst[0] = @intCast(a_v[0]);
    dst[1] = @intCast(a_v[1]);
    dst[2] = @intCast(a_v[2]);
    var c_v: @Vector(4, i16) = .{ prev[0], prev[1], prev[2], 0 };

    var i: usize = 3;
    while (i + 4 <= n) : (i += 3) {
        const b_u8: @Vector(4, u8) = prev[i..][0..4].*;
        const s_u8: @Vector(4, u8) = src[i..][0..4].*;
        const b_v: @Vector(4, i16) = b_u8;
        const s_v: @Vector(4, i16) = s_u8;

        const pa: @Vector(4, u16) = @abs(b_v - c_v);
        const pb: @Vector(4, u16) = @abs(a_v - c_v);
        const pc: @Vector(4, u16) = @abs(a_v + b_v - (c_v << sh1));
        const ab_sel = @select(i16, pa <= pb, a_v, b_v);
        const ab_min = @min(pa, pb);
        const pred = @select(i16, ab_min <= pc, ab_sel, c_v);
        const res = (s_v + pred) & mask;
        const out_u8: @Vector(4, u8) = @truncate(@as(@Vector(4, u16), @bitCast(res)));
        dst[i..][0..4].* = out_u8;
        a_v = res;
        c_v = b_v;
    }
    while (i < n) : (i += 1) {
        dst[i] = src[i] +% paeth(dst[i - 3], prev[i], prev[i - 3]);
    }
}

fn unfilterPaethBpp4(src: []const u8, prev: []const u8, dst: []u8) void {
    const n = src.len;
    if (n < 4) {
        for (0..n) |i| dst[i] = src[i] +% prev[i];
        return;
    }
    const mask: @Vector(4, i16) = @splat(0xFF);
    const sh1: @Vector(4, u4) = @splat(1);
    const s0: @Vector(4, u8) = src[0..4].*;
    const p0: @Vector(4, u8) = prev[0..4].*;
    const d0: @Vector(4, u8) = s0 +% p0;
    dst[0..4].* = d0;
    var a_v: @Vector(4, i16) = d0;
    var c_v: @Vector(4, i16) = p0;

    var i: usize = 4;
    while (i + 4 <= n) : (i += 4) {
        const b_u8: @Vector(4, u8) = prev[i..][0..4].*;
        const s_u8: @Vector(4, u8) = src[i..][0..4].*;
        const b_v: @Vector(4, i16) = b_u8;
        const s_v: @Vector(4, i16) = s_u8;

        const pa: @Vector(4, u16) = @abs(b_v - c_v);
        const pb: @Vector(4, u16) = @abs(a_v - c_v);
        const pc: @Vector(4, u16) = @abs(a_v + b_v - (c_v << sh1));
        const ab_sel = @select(i16, pa <= pb, a_v, b_v);
        const ab_min = @min(pa, pb);
        const pred = @select(i16, ab_min <= pc, ab_sel, c_v);
        const res = (s_v + pred) & mask;
        const out_u8: @Vector(4, u8) = @truncate(@as(@Vector(4, u16), @bitCast(res)));
        dst[i..][0..4].* = out_u8;
        a_v = res;
        c_v = b_v;
    }
    while (i < n) : (i += 1) {
        dst[i] = src[i] +% paeth(dst[i - 4], prev[i], prev[i - 4]);
    }
}

fn unfilterRow(filter: u8, src: []const u8, prev: []const u8, dst: []u8, bpp: usize) !void {
    const n = src.len;
    const prefix = @min(bpp, n);
    switch (filter) {
        0 => @memcpy(dst, src),
        1 => {
            @memcpy(dst[0..prefix], src[0..prefix]);
            if (bpp == 3 and n >= 6) {
                var a0: u8 = dst[0];
                var a1: u8 = dst[1];
                var a2: u8 = dst[2];
                var i: usize = 3;
                while (i + 3 <= n) : (i += 3) {
                    a0 +%= src[i];
                    a1 +%= src[i + 1];
                    a2 +%= src[i + 2];
                    dst[i] = a0;
                    dst[i + 1] = a1;
                    dst[i + 2] = a2;
                }
                while (i < n) : (i += 1) dst[i] = src[i] +% dst[i - 3];
            } else if (bpp == 4 and n >= 8) {
                var a_v: @Vector(4, u8) = dst[0..4].*;
                var i: usize = 4;
                while (i + 4 <= n) : (i += 4) {
                    const sv: @Vector(4, u8) = src[i..][0..4].*;
                    a_v +%= sv;
                    dst[i..][0..4].* = a_v;
                }
                while (i < n) : (i += 1) dst[i] = src[i] +% dst[i - 4];
            } else {
                for (prefix..n) |i| dst[i] = src[i] +% dst[i - bpp];
            }
        },
        2 => {
            var i: usize = 0;
            while (i + 32 <= n) : (i += 32) {
                const sv: @Vector(32, u8) = src[i..][0..32].*;
                const pv: @Vector(32, u8) = prev[i..][0..32].*;
                dst[i..][0..32].* = sv +% pv;
            }
            while (i + 16 <= n) : (i += 16) {
                const sv: @Vector(16, u8) = src[i..][0..16].*;
                const pv: @Vector(16, u8) = prev[i..][0..16].*;
                dst[i..][0..16].* = sv +% pv;
            }
            while (i < n) : (i += 1) dst[i] = src[i] +% prev[i];
        },
        3 => {
            for (0..prefix) |i| dst[i] = src[i] +% (prev[i] >> 1);
            for (prefix..n) |i| {
                const avg: u8 = @intCast((@as(u16, dst[i - bpp]) + @as(u16, prev[i])) >> 1);
                dst[i] = src[i] +% avg;
            }
        },
        4 => {
            if (bpp == 3) {
                unfilterPaethBpp3(src, prev, dst);
            } else if (bpp == 4) {
                unfilterPaethBpp4(src, prev, dst);
            } else if (bpp == 1 and n >= 1) {
                var a: u8 = src[0] +% prev[0];
                dst[0] = a;
                var c: u8 = prev[0];
                for (1..n) |i| {
                    const b = prev[i];
                    a = src[i] +% paeth(a, b, c);
                    dst[i] = a;
                    c = b;
                }
            } else {
                for (0..prefix) |i| dst[i] = src[i] +% prev[i];
                for (prefix..n) |i| {
                    dst[i] = src[i] +% paeth(dst[i - bpp], prev[i], prev[i - bpp]);
                }
            }
        },
        else => return error.InvalidImage,
    }
}

fn rgbToGray(r: u8, g: u8, b: u8) u8 {
    return @intCast((@as(u32, r) * 299 + @as(u32, g) * 587 + @as(u32, b) * 114 + 500) / 1000);
}

fn decodeScanlineToGray(src: []const u8, width: u32, color_type: u8, bit_depth: u8, palette: []const u8, trns: []const u8, dst: []u8) !void {
    switch (color_type) {
        0 => { // Grayscale
            switch (bit_depth) {
                8 => @memcpy(dst[0..width], src[0..width]),
                16 => {
                    for (0..width) |x| dst[x] = src[x * 2];
                },
                1 => {
                    for (0..width) |x| {
                        const bit: u8 = (src[x >> 3] >> @intCast(7 - (x & 7))) & 1;
                        dst[x] = if (bit != 0) 255 else 0;
                    }
                },
                2 => {
                    for (0..width) |x| {
                        const shift: u3 = @intCast(6 - 2 * (x & 3));
                        const v: u8 = (src[x >> 2] >> shift) & 3;
                        dst[x] = v * 85;
                    }
                },
                4 => {
                    for (0..width) |x| {
                        const shift: u3 = if ((x & 1) == 0) 4 else 0;
                        const v: u8 = (src[x >> 1] >> shift) & 0x0F;
                        dst[x] = v * 17;
                    }
                },
                else => unreachable,
            }
        },
        2 => { // RGB
            if (bit_depth == 8) {
                const w: usize = width;
                var x: usize = 0;
                const wr: @Vector(8, u32) = @splat(299);
                const wg: @Vector(8, u32) = @splat(587);
                const wb: @Vector(8, u32) = @splat(114);
                const w500: @Vector(8, u32) = @splat(500);
                const w1000: @Vector(8, u32) = @splat(1000);
                while (x + 8 <= w) : (x += 8) {
                    const p = src[x * 3 ..][0..24];
                    const rv: @Vector(8, u32) = .{ p[0], p[3], p[6], p[9], p[12], p[15], p[18], p[21] };
                    const gv: @Vector(8, u32) = .{ p[1], p[4], p[7], p[10], p[13], p[16], p[19], p[22] };
                    const bv: @Vector(8, u32) = .{ p[2], p[5], p[8], p[11], p[14], p[17], p[20], p[23] };
                    const num = rv * wr + gv * wg + bv * wb + w500;
                    const out_u8: @Vector(8, u8) = @truncate(num / w1000);
                    dst[x..][0..8].* = out_u8;
                }
                while (x < w) : (x += 1) {
                    const i = x * 3;
                    dst[x] = rgbToGray(src[i], src[i + 1], src[i + 2]);
                }
            } else {
                for (0..width) |x| {
                    const i = x * 6;
                    dst[x] = rgbToGray(src[i], src[i + 2], src[i + 4]);
                }
            }
        },
        3 => { // Palette
            const num_colors = palette.len / 3;
            for (0..width) |x| {
                const idx: usize = switch (bit_depth) {
                    8 => src[x],
                    4 => (src[x >> 1] >> @as(u3, if ((x & 1) == 0) 4 else 0)) & 0x0F,
                    2 => (src[x >> 2] >> @as(u3, @intCast(6 - 2 * (x & 3)))) & 3,
                    1 => (src[x >> 3] >> @as(u3, @intCast(7 - (x & 7)))) & 1,
                    else => 0,
                };
                if (idx < num_colors) {
                    const g: u32 = rgbToGray(palette[idx * 3], palette[idx * 3 + 1], palette[idx * 3 + 2]);
                    const alpha: u32 = if (idx < trns.len) trns[idx] else 255;
                    dst[x] = @intCast((g * alpha + 255 * (255 - alpha) + 127) / 255);
                } else {
                    return error.InvalidPaletteIndex;
                }
            }
        },
        4 => { // Gray + Alpha (composite over white paper)
            const step: usize = if (bit_depth == 16) 4 else 2;
            const a_off: usize = if (bit_depth == 16) 2 else 1;
            for (0..width) |x| {
                const g: u32 = src[x * step];
                const a: u32 = src[x * step + a_off];
                dst[x] = @intCast((g * a + 255 * (255 - a) + 127) / 255);
            }
        },
        6 => { // RGBA (composite over white paper)
            const step: usize = if (bit_depth == 16) 8 else 4;
            const c_off: usize = if (bit_depth == 16) 2 else 1;
            for (0..width) |x| {
                const i = x * step;
                const g: u32 = rgbToGray(src[i], src[i + c_off], src[i + c_off * 2]);
                const a: u32 = src[i + c_off * 3];
                dst[x] = @intCast((g * a + 255 * (255 - a) + 127) / 255);
            }
        },
        else => unreachable,
    }
    if (trns.len != 0 and color_type != 3) {
        const channels: usize = if (color_type == 0) 1 else 3;
        for (0..width) |x| {
            for (0..channels) |c| {
                const i = x * channels + c;
                const sample: u16 = if (bit_depth == 16) std.mem.readInt(u16, src[2 * i ..][0..2], .big) else if (bit_depth == 8) src[i] else (src[i * bit_depth / 8] >> @intCast(8 - bit_depth - (i * bit_depth) % 8)) & ((@as(u16, 1) << @intCast(bit_depth)) - 1);
                if (sample != std.mem.readInt(u16, trns[2 * c ..][0..2], .big)) break;
            } else dst[x] = 255;
        }
    }
}

test "PNG SIMD Paeth unfilter matches scalar reference for bpp=3 and bpp=4" {
    const a = std.testing.allocator;
    inline for ([_]usize{ 3, 4 }) |bpp| {
        const n = 37 * bpp;
        const src = try a.alloc(u8, n);
        defer a.free(src);
        const prev = try a.alloc(u8, n);
        defer a.free(prev);
        const dst_simd = try a.alloc(u8, n);
        defer a.free(dst_simd);
        const dst_ref = try a.alloc(u8, n);
        defer a.free(dst_ref);

        for (0..n) |i| {
            src[i] = @truncate(i * 37 +% 11);
            prev[i] = @truncate(i * 53 +% 7);
        }
        for (0..bpp) |i| dst_ref[i] = src[i] +% prev[i];
        for (bpp..n) |i| dst_ref[i] = src[i] +% paeth(dst_ref[i - bpp], prev[i], prev[i - bpp]);

        try unfilterRow(4, src, prev, dst_simd, bpp);
        try std.testing.expectEqualSlices(u8, dst_ref, dst_simd);
    }
}

test "PNG encode and decode round-trip lossless" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.init(a, 47, 29);
    defer img.deinit(a);
    for (0..img.height) |y| {
        for (0..img.width) |x| {
            img.set(@intCast(x), @intCast(y), @intCast((x * 7 + y * 13) & 0xFF));
        }
    }

    const encoded = try encodeGray(a, img);
    defer a.free(encoded);

    const decoded = try decodeGray(a, encoded);
    defer decoded.deinit(a);

    try std.testing.expectEqual(img.width, decoded.width);
    try std.testing.expectEqual(img.height, decoded.height);
    try std.testing.expectEqualSlices(u8, img.pixels, decoded.pixels);
}

test "PNG checks integrity and composites transparency in all color modes" {
    const a = std.testing.allocator;
    inline for (.{ "grey", "rgb", "indexed", "rgba" }) |name| {
        const img = try decodeGray(a, @embedFile("fixtures/" ++ name ++ ".png"));
        defer img.deinit(a);
        try std.testing.expectEqualSlices(u8, &.{ 255, 255 }, img.pixels);
    }
    var bytes = @embedFile("fixtures/grey.png").*;
    bytes[30] ^= 1;
    try std.testing.expectError(error.InvalidPngCrc, decodeGray(a, &bytes));
    var out: [1]u8 = undefined;
    try std.testing.expectError(error.InvalidPaletteIndex, decodeScanlineToGray(&.{1}, 1, 3, 8, &.{ 0, 0, 0 }, &.{}, &out));
}
