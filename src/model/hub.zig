//! Unified model loader (auto-detecting `.safetensors`, `.mlmodel`, `.traineddata`),
//! inspector, converter, quantizer, and HTTPS model fetcher (tessdata_best & Zenodo).
const std = @import("std");
const Network = @import("Network.zig").Network;
const safetensors = @import("safetensors.zig");
const mlmodel = @import("mlmodel.zig");
const traineddata = @import("traineddata.zig");

pub const ModelFormat = enum {
    safetensors,
    mlmodel,
    traineddata,
    unknown,
};

pub fn detectFormat(bytes: []const u8, path_hint: []const u8) ModelFormat {
    if (std.mem.endsWith(u8, path_hint, ".safetensors")) return .safetensors;
    if (std.mem.endsWith(u8, path_hint, ".mlmodel")) return .mlmodel;
    if (std.mem.endsWith(u8, path_hint, ".traineddata")) return .traineddata;

    // Magic-byte sniffing for in-memory buffers.
    if (bytes.len >= 10) {
        const hdr_len = std.mem.readInt(u64, bytes[0..8], .little);
        if (hdr_len > 2 and hdr_len < 16 * 1024 * 1024 and 8 + hdr_len <= bytes.len and bytes[8] == '{') {
            return .safetensors;
        }
        const tess_count = std.mem.readInt(i32, bytes[0..4], .little);
        if (tess_count >= 18 and tess_count <= 32) return .traineddata;
    }
    return .mlmodel;
}

pub fn loadFromBytes(allocator: std.mem.Allocator, bytes: []const u8, path_hint: []const u8) !Network {
    return switch (detectFormat(bytes, path_hint)) {
        .safetensors => safetensors.loadFromBytes(allocator, bytes),
        .mlmodel => mlmodel.loadFromBytes(allocator, bytes),
        .traineddata => traineddata.loadFromBytes(allocator, bytes),
        .unknown => error.InvalidModel,
    };
}

pub fn loadFromFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Network {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(safetensors.max_model_bytes));
    defer allocator.free(bytes);
    return loadFromBytes(allocator, bytes, path);
}

pub fn saveSafetensorsToFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, net: Network, fp16: bool) !void {
    return saveSafetensorsWithDtypeToFile(allocator, io, path, net, if (fp16) .fp16 else .fp32);
}

pub fn saveSafetensorsWithDtypeToFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, net: Network, dtype: safetensors.SaveDtype) !void {
    if (std.fs.path.dirname(path)) |dir| {
        if (dir.len > 0) try std.Io.Dir.cwd().createDirPath(io, dir);
    }
    const bytes = try safetensors.saveToBytesWithDtype(allocator, net, dtype);
    defer allocator.free(bytes);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
}

/// Resolve shorthand model aliases (`deu`, `deu_latf`, `eng`, `frk`) to official
/// `tesseract-ocr/tessdata_best` URLs, or pass through direct HTTPS URLs.
pub fn resolveModelUrl(allocator: std.mem.Allocator, spec: []const u8) !struct { url: []u8, filename: []u8 } {
    if (std.mem.startsWith(u8, spec, "https://") or std.mem.startsWith(u8, spec, "http://")) {
        const base = std.fs.path.basename(spec);
        return .{
            .url = try allocator.dupe(u8, spec),
            .filename = try allocator.dupe(u8, if (base.len > 0) base else "model.safetensors"),
        };
    }
    // Strip optional .traineddata suffix for shorthand names.
    const lang = if (std.mem.endsWith(u8, spec, ".traineddata")) spec[0 .. spec.len - 12] else spec;
    return .{
        .url = try std.fmt.allocPrint(allocator, "https://github.com/tesseract-ocr/tessdata_best/raw/main/{s}.traineddata", .{lang}),
        .filename = try std.fmt.allocPrint(allocator, "{s}.traineddata", .{lang}),
    };
}

/// Download a model over HTTPS into `dest_dir`, computing and returning its SHA-256 hex digest.
pub fn downloadModel(allocator: std.mem.Allocator, io: std.Io, spec: []const u8, dest_dir: []const u8) !struct { path: []u8, sha256: [64]u8, bytes: usize } {
    const resolved = try resolveModelUrl(allocator, spec);
    defer allocator.free(resolved.url);
    defer allocator.free(resolved.filename);

    try std.Io.Dir.cwd().createDirPath(io, dest_dir);
    const out_path = try std.fs.path.join(allocator, &.{ dest_dir, resolved.filename });
    errdefer allocator.free(out_path);

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    var body = std.Io.Writer.Allocating.init(allocator);
    defer body.deinit();
    var redirect_buf: [8192]u8 = undefined;
    const res = try client.fetch(.{
        .location = .{ .url = resolved.url },
        .method = .GET,
        .response_writer = &body.writer,
        .redirect_buffer = &redirect_buf,
    });
    if (@backingInt(res.status) >= 400) return error.DownloadFailed;

    const payload = body.written();
    if (payload.len == 0) return error.DownloadFailed;

    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &digest, .{});
    const sha_hex = std.fmt.bytesToHex(digest, .lower);

    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = payload });

    return .{ .path = out_path, .sha256 = sha_hex, .bytes = payload.len };
}
