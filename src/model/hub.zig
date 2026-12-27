//! Unified model loader (auto-detecting `.safetensors`, `.mlmodel`, `.traineddata`),
//! inspector, converter, quantizer, and HTTPS model fetcher (tessdata_best & Zenodo).
const std = @import("std");
const Network = @import("Network.zig").Network;
const safetensors = @import("safetensors.zig");
const mlmodel = @import("mlmodel.zig");
const traineddata = @import("traineddata.zig");
const detect_img = @import("../image/detect.zig");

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
    try detect_img.ensureParentDir(io, path);
    const bytes = try safetensors.saveToBytesWithDtype(allocator, net, dtype);
    defer allocator.free(bytes);
    try detect_img.atomicWrite(io, path, bytes);
}

/// Resolve shorthand model aliases (`deu`, `deu_latf`, `eng`, `frk`) to official
/// `tesseract-ocr/tessdata_best` URLs, or pass through direct HTTPS URLs.
pub fn resolveModelUrl(allocator: std.mem.Allocator, spec: []const u8) !struct { url: []u8, filename: []u8 } {
    if (std.mem.startsWith(u8, spec, "https://") or std.mem.startsWith(u8, spec, "http://")) {
        const uri = try std.Uri.parse(spec);
        const path = uri.path.percent_encoded;
        if (path.len == 0 or path[path.len - 1] == '/') return error.MissingFilename;
        const base = std.fs.path.basename(path);
        if (std.mem.eql(u8, base, ".") or std.mem.eql(u8, base, "..") or std.mem.indexOfAny(u8, base, "\\:\x00") != null) return error.InvalidFilename;
        const url = try allocator.dupe(u8, spec);
        errdefer allocator.free(url);
        return .{ .url = url, .filename = try allocator.dupe(u8, base) };
    }
    // Strip optional .traineddata suffix for shorthand names.
    const lang = if (std.mem.endsWith(u8, spec, ".traineddata")) spec[0 .. spec.len - 12] else spec;
    if (lang.len == 0) return error.InvalidModelName;
    for (lang) |ch| if (!std.ascii.isAlphanumeric(ch) and ch != '_' and ch != '-') return error.InvalidModelName;
    const url = try std.fmt.allocPrint(allocator, "https://github.com/tesseract-ocr/tessdata_best/raw/main/{s}.traineddata", .{lang});
    errdefer allocator.free(url);
    return .{
        .url = url,
        .filename = try std.fmt.allocPrint(allocator, "{s}.traineddata", .{lang}),
    };
}

/// Download a model over HTTPS into `dest_dir`, computing and returning its SHA-256 hex digest.
pub const Download = struct { path: []u8, sha256: [64]u8, bytes: usize };
pub fn downloadModel(allocator: std.mem.Allocator, io: std.Io, spec: []const u8, dest_dir: []const u8) !Download {
    return downloadVerified(allocator, io, spec, dest_dir, null);
}
pub fn downloadVerified(allocator: std.mem.Allocator, io: std.Io, spec: []const u8, dest_dir: []const u8, expected: ?[]const u8) !Download {
    if (expected) |hex| {
        if (hex.len != 64) return error.InvalidDigest;
        for (hex) |c| if (!std.ascii.isHex(c)) return error.InvalidDigest;
    }
    const resolved = try resolveModelUrl(allocator, spec);
    defer allocator.free(resolved.url);
    defer allocator.free(resolved.filename);

    const out_path = try std.fs.path.join(allocator, &.{ dest_dir, resolved.filename });
    errdefer allocator.free(out_path);
    try detect_img.ensureParentDir(io, out_path);

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    var request = try client.request(.GET, try std.Uri.parse(resolved.url), .{ .headers = .{ .accept_encoding = .{ .override = "identity" } } });
    defer request.deinit();
    try request.sendBodiless();
    var redirect_buf: [8192]u8 = undefined;
    var response = try request.receiveHead(&redirect_buf);
    if (response.head.status != .ok or response.head.content_encoding != .identity) return error.DownloadFailed;
    const declared = response.head.content_length;
    if (declared) |len| if (len > safetensors.max_model_bytes) return error.ModelTooLarge;
    var buffer: [16384]u8 = undefined;
    const reader = response.reader(&buffer);
    const payload = try reader.allocRemaining(allocator, .limited(safetensors.max_model_bytes));
    defer allocator.free(payload);
    const sha_hex = try verifyPayload(allocator, payload, resolved.filename, declared, expected);
    try detect_img.atomicWrite(io, out_path, payload);
    return .{ .path = out_path, .sha256 = sha_hex, .bytes = payload.len };
}

fn verifyPayload(a: std.mem.Allocator, payload: []const u8, name: []const u8, declared: ?u64, expected: ?[]const u8) ![64]u8 {
    if (payload.len == 0 or (declared != null and payload.len != declared.?)) return error.TruncatedDownload;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &digest, .{});
    const sha_hex = std.fmt.bytesToHex(digest, .lower);

    if (expected) |hex| if (!std.ascii.eqlIgnoreCase(hex, &sha_hex)) return error.DigestMismatch;
    var net = try loadFromBytes(a, payload, name);
    defer net.deinit(a);
    return sha_hex;
}

test "validate response size, digest and network before installing" {
    const a = std.testing.allocator;
    const url = try resolveModelUrl(a, "https://example.com/data/demo.safetensors?key=foo/bar#hash");
    defer a.free(url.url);
    defer a.free(url.filename);
    try std.testing.expectEqualStrings("demo.safetensors", url.filename);
    const data = @embedFile("fixtures/letter.safetensors");
    const digest = try verifyPayload(a, data, url.filename, data.len, null);
    _ = try verifyPayload(a, data, url.filename, null, &digest);
    try std.testing.expectError(error.TruncatedDownload, verifyPayload(a, data, url.filename, data.len + 1, null));
    try std.testing.expectError(error.DigestMismatch, verifyPayload(a, data, url.filename, null, "bad"));
    try std.testing.expectError(error.InvalidModel, verifyPayload(a, "<html>ok</html>", url.filename, null, null));
}
