//! Magic-byte image format sniffer and unified file/memory load & save API.
const std = @import("std");
const Image = @import("Image.zig");
const png = @import("png.zig");
const jpeg = @import("jpeg.zig");
const tiff = @import("tiff.zig");
const bmp_pnm = @import("bmp_pnm.zig");

pub const Format = enum {
    png,
    jpeg,
    tiff,
    bmp,
    pnm,
    unknown,
};

pub fn detectFormat(bytes: []const u8) Format {
    if (bytes.len >= 8 and std.mem.eql(u8, bytes[0..8], &.{ 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A })) return .png;
    if (bytes.len >= 3 and bytes[0] == 0xFF and bytes[1] == 0xD8 and bytes[2] == 0xFF) return .jpeg;
    if (bytes.len >= 4 and ((bytes[0] == 'I' and bytes[1] == 'I' and bytes[2] == 42 and bytes[3] == 0) or
        (bytes[0] == 'M' and bytes[1] == 'M' and bytes[2] == 0 and bytes[3] == 42))) return .tiff;
    if (bytes.len >= 2 and bytes[0] == 'B' and bytes[1] == 'M') return .bmp;
    if (bytes.len >= 2 and bytes[0] == 'P' and bytes[1] >= '1' and bytes[1] <= '6') return .pnm;
    return .unknown;
}

pub fn loadGrayFromBytes(allocator: std.mem.Allocator, bytes: []const u8) !Image.GrayImage {
    return switch (detectFormat(bytes)) {
        .png => png.decodeGray(allocator, bytes),
        .jpeg => jpeg.decodeGray(allocator, bytes),
        .tiff => tiff.decodeGrayPage(allocator, bytes, 0),
        .bmp => bmp_pnm.decodeBmpGray(allocator, bytes),
        .pnm => bmp_pnm.decodePnmGray(allocator, bytes),
        .unknown => error.UnsupportedFormat,
    };
}

pub fn loadGrayFromFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Image.GrayImage {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(128 * 1024 * 1024));
    defer allocator.free(bytes);
    return loadGrayFromBytes(allocator, bytes);
}

/// Create parent directories for `path`, safely handling existing symlinked directories
/// (e.g. macOS `/tmp -> private/tmp`, where `createDirPath("/tmp")` returns `error.NotDir`).
pub fn ensureParentDir(io: std.Io, path: []const u8) !void {
    const dir = std.fs.path.dirname(path) orelse return;
    if (dir.len == 0) return;
    if (std.Io.Dir.cwd().openDir(io, dir, .{})) |d| {
        d.close(io);
        return;
    } else |_| {}

    // Walk upwards to find the deepest existing ancestor (following symlinks via `openDir`),
    // then create only the missing relative tail beneath it.
    var cur: []const u8 = dir;
    while (std.fs.path.dirname(cur)) |parent| {
        if (parent.len == 0 or std.mem.eql(u8, parent, cur)) break;
        if (std.Io.Dir.cwd().openDir(io, parent, .{})) |d| {
            defer d.close(io);
            const rel = std.mem.trimStart(u8, dir[parent.len..], "/\\");
            if (rel.len > 0) try d.createDirPath(io, rel);
            return;
        } else |_| {}
        cur = parent;
    }
    try std.Io.Dir.cwd().createDirPath(io, dir);
}

pub fn savePngToFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, img: Image.GrayImage) !void {
    try ensureParentDir(io, path);
    const encoded = try png.encodeGray(allocator, img);
    defer allocator.free(encoded);
    try atomicWrite(io, path, encoded);
}

pub fn atomicWrite(io: std.Io, path: []const u8, data: []const u8) !void {
    try replaceFrom(std.Io.Dir.cwd(), io, path, data, writeBytes);
}
fn writeBytes(file: std.Io.File, io: std.Io, data: []const u8) !void {
    try file.writeStreamingAll(io, data);
}
fn replaceFrom(dir: std.Io.Dir, io: std.Io, path: []const u8, data: []const u8, comptime write: anytype) !void {
    var tmp = try dir.createFileAtomic(io, path, .{ .replace = true });
    defer tmp.deinit(io);
    try write(tmp.file, io, data);
    try tmp.file.sync(io);
    try tmp.replace(io);
}

test "interrupted replacement leaves previous file intact" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "checkpoint", .data = "previous" });
    try std.testing.expectError(error.NoSpaceLeft, replaceFrom(tmp.dir, io, "checkpoint", "new", struct {
        fn fail(file: std.Io.File, i: std.Io, data: []const u8) !void {
            try file.writeStreamingAll(i, data[0..1]);
            return error.NoSpaceLeft;
        }
    }.fail));
    const bytes = try tmp.dir.readFileAlloc(io, "checkpoint", std.testing.allocator, .limited(16));
    defer std.testing.allocator.free(bytes);
    try std.testing.expectEqualStrings("previous", bytes);
}

test "detectFormat identifies PNG, JPEG, TIFF, BMP, PNM" {
    try std.testing.expectEqual(Format.png, detectFormat(&.{ 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A }));
    try std.testing.expectEqual(Format.jpeg, detectFormat(&.{ 0xFF, 0xD8, 0xFF, 0xE0 }));
    try std.testing.expectEqual(Format.tiff, detectFormat(&.{ 'I', 'I', 42, 0 }));
    try std.testing.expectEqual(Format.bmp, detectFormat("BM...."));
    try std.testing.expectEqual(Format.pnm, detectFormat("P5\n1 1\n255\n"));
    try std.testing.expectEqual(Format.unknown, detectFormat("hello"));
}
