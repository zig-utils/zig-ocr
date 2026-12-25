//! Pure-Zig BMP and Netpbm (PBM/PGM/PPM: P1-P6) decoders & PGM encoder.
const std = @import("std");
const Image = @import("Image.zig");

pub fn decodePnmGray(allocator: std.mem.Allocator, bytes: []const u8) !Image.GrayImage {
    if (bytes.len < 7 or bytes[0] != 'P') return error.InvalidImage;
    const magic = bytes[1];
    if (magic < '1' or magic > '6') return error.InvalidImage;

    var cursor: usize = 2;
    const w = try readPnmInt(bytes, &cursor);
    const h = try readPnmInt(bytes, &cursor);
    const maxval: u32 = if (magic == '1' or magic == '4') 1 else try readPnmInt(bytes, &cursor);
    if (maxval == 0 or maxval > 65535) return error.InvalidImage;
    _ = try Image.validateDimensions(w, h);

    var out = try Image.GrayImage.init(allocator, w, h);
    errdefer out.deinit(allocator);

    switch (magic) {
        '5' => { // Binary PGM
            if (cursor >= bytes.len) return error.InvalidImage;
            cursor += 1; // single whitespace separator
            const data = bytes[cursor..];
            if (maxval <= 255) {
                if (data.len < out.pixels.len) return error.InvalidImage;
                if (maxval == 255) {
                    @memcpy(out.pixels, data[0..out.pixels.len]);
                } else {
                    for (0..out.pixels.len) |i| {
                        out.pixels[i] = @intCast((@as(u32, data[i]) * 255 + maxval / 2) / maxval);
                    }
                }
            } else {
                if (data.len < out.pixels.len * 2) return error.InvalidImage;
                for (0..out.pixels.len) |i| {
                    const v = std.mem.readInt(u16, data[i * 2 ..][0..2], .big);
                    out.pixels[i] = @intCast((@as(u32, v) * 255 + maxval / 2) / maxval);
                }
            }
        },
        '6' => { // Binary PPM
            if (cursor >= bytes.len) return error.InvalidImage;
            cursor += 1;
            const data = bytes[cursor..];
            const stride: usize = if (maxval > 255) 6 else 3;
            if (data.len < out.pixels.len * stride) return error.InvalidImage;
            for (0..out.pixels.len) |i| {
                const r: u32 = data[i * stride];
                const g: u32 = data[i * stride + (stride / 3)];
                const b: u32 = data[i * stride + 2 * (stride / 3)];
                out.pixels[i] = @intCast((r * 299 + g * 587 + b * 114 + 500) / 1000);
            }
        },
        '4' => { // Binary PBM
            if (cursor >= bytes.len) return error.InvalidImage;
            cursor += 1;
            const row_bytes = (@as(usize, w) + 7) / 8;
            if (bytes.len - cursor < @as(usize, h) * row_bytes) return error.InvalidImage;
            for (0..h) |y| {
                const srow = bytes[cursor + y * row_bytes ..][0..row_bytes];
                const drow = out.rowMut(@intCast(y));
                for (0..w) |x| {
                    const bit = (srow[x >> 3] >> @intCast(7 - (x & 7))) & 1;
                    // In PBM, 1 = black ink, 0 = white paper.
                    drow[x] = if (bit != 0) 0 else 255;
                }
            }
        },
        '2' => { // ASCII PGM
            for (0..out.pixels.len) |i| {
                const v = try readPnmInt(bytes, &cursor);
                out.pixels[i] = @intCast(@min(255, (v * 255 + maxval / 2) / maxval));
            }
        },
        '3' => { // ASCII PPM
            for (0..out.pixels.len) |i| {
                const r = (try readPnmInt(bytes, &cursor)) * 255 / maxval;
                const g = (try readPnmInt(bytes, &cursor)) * 255 / maxval;
                const b = (try readPnmInt(bytes, &cursor)) * 255 / maxval;
                out.pixels[i] = @intCast(@min(255, (r * 299 + g * 587 + b * 114 + 500) / 1000));
            }
        },
        '1' => { // ASCII PBM
            for (0..out.pixels.len) |i| {
                const v = try readPnmInt(bytes, &cursor);
                out.pixels[i] = if (v != 0) 0 else 255;
            }
        },
        else => return error.InvalidImage,
    }
    return out;
}

pub fn encodePgm(allocator: std.mem.Allocator, img: Image.GrayImage) ![]u8 {
    const header = try std.fmt.allocPrint(allocator, "P5\n{d} {d}\n255\n", .{ img.width, img.height });
    defer allocator.free(header);
    const out = try allocator.alloc(u8, header.len + img.pixels.len);
    @memcpy(out[0..header.len], header);
    @memcpy(out[header.len..], img.pixels);
    return out;
}

fn readPnmInt(bytes: []const u8, cursor: *usize) !u32 {
    while (cursor.* < bytes.len) {
        const c = bytes[cursor.*];
        if (c == '#') {
            while (cursor.* < bytes.len and bytes[cursor.*] != '\n') cursor.* += 1;
        } else if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
            cursor.* += 1;
        } else break;
    }
    const start = cursor.*;
    while (cursor.* < bytes.len and bytes[cursor.*] >= '0' and bytes[cursor.*] <= '9') cursor.* += 1;
    if (cursor.* == start) return error.InvalidImage;
    return std.fmt.parseInt(u32, bytes[start..cursor.*], 10) catch return error.InvalidImage;
}

pub fn decodeBmpGray(allocator: std.mem.Allocator, bytes: []const u8) !Image.GrayImage {
    if (bytes.len < 54 or bytes[0] != 'B' or bytes[1] != 'M') return error.InvalidImage;
    const pixel_offset = std.mem.readInt(u32, bytes[10..14], .little);
    const dib_size = std.mem.readInt(u32, bytes[14..18], .little);
    if (dib_size < 40 or pixel_offset >= bytes.len) return error.InvalidImage;

    const raw_w = std.mem.readInt(i32, bytes[18..22], .little);
    const raw_h = std.mem.readInt(i32, bytes[22..26], .little);
    if (raw_w <= 0 or raw_h == 0) return error.InvalidDimensions;
    const top_down = raw_h < 0;
    const w: u32 = @intCast(raw_w);
    const h: u32 = @intCast(if (top_down) -raw_h else raw_h);
    _ = try Image.validateDimensions(w, h);

    const bpp = std.mem.readInt(u16, bytes[28..30], .little);
    const compression = std.mem.readInt(u32, bytes[30..34], .little);
    if (compression != 0) return error.UnsupportedFormat;
    if (bpp != 8 and bpp != 24 and bpp != 32) return error.UnsupportedFormat;

    const bytes_per_pixel: usize = bpp / 8;
    const row_stride = ((@as(usize, w) * bytes_per_pixel + 3) / 4) * 4;
    if (pixel_offset + row_stride * h > bytes.len) return error.InvalidImage;

    const palette_start: usize = 14 + dib_size;
    var out = try Image.GrayImage.init(allocator, w, h);
    errdefer out.deinit(allocator);

    for (0..h) |y| {
        const src_y = if (top_down) y else (h - 1 - y);
        const srow = bytes[pixel_offset + src_y * row_stride ..][0..row_stride];
        const drow = out.rowMut(@intCast(y));
        switch (bpp) {
            8 => {
                for (0..w) |x| {
                    const idx: usize = srow[x];
                    if (palette_start + (idx + 1) * 4 <= pixel_offset) {
                        const b: u32 = bytes[palette_start + idx * 4];
                        const g: u32 = bytes[palette_start + idx * 4 + 1];
                        const r: u32 = bytes[palette_start + idx * 4 + 2];
                        drow[x] = @intCast((r * 299 + g * 587 + b * 114 + 500) / 1000);
                    } else {
                        drow[x] = srow[x];
                    }
                }
            },
            24, 32 => {
                for (0..w) |x| {
                    const b: u32 = srow[x * bytes_per_pixel];
                    const g: u32 = srow[x * bytes_per_pixel + 1];
                    const r: u32 = srow[x * bytes_per_pixel + 2];
                    drow[x] = @intCast((r * 299 + g * 587 + b * 114 + 500) / 1000);
                }
            },
            else => unreachable,
        }
    }
    return out;
}

test "PGM encode and decode round-trip" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.init(a, 13, 7);
    defer img.deinit(a);
    for (img.pixels, 0..) |*p, i| p.* = @intCast((i * 19) & 0xFF);
    const pgm = try encodePgm(a, img);
    defer a.free(pgm);
    const dec = try decodePnmGray(a, pgm);
    defer dec.deinit(a);
    try std.testing.expectEqualSlices(u8, img.pixels, dec.pixels);
}
