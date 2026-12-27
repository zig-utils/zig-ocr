//! Kraken 7 `.safetensors` reader & writer (with full `kraken_meta` UUID-prefixed
//! JSON metadata & tensor key compatibility, plus FP32/FP16 tensor decoding).
const std = @import("std");
const Network = @import("Network.zig").Network;
const SegType = @import("Network.zig").SegType;
const Codec = @import("codec.zig").Codec;
const unicode = @import("../unicode.zig");

pub const max_model_bytes: usize = 512 * 1024 * 1024;
pub const max_header_bytes: usize = 16 * 1024 * 1024;

pub const TensorEntry = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []usize,
    data_start: usize,
    data_end: usize,
};

pub const ParsedHeader = struct {
    header_len: usize,
    data_base: usize,
    kraken_meta_json: ?[]const u8,
    vgsl: ?[]const u8,
    codec_json: ?[]const u8,
    entries: std.StringHashMap(TensorEntry),
    parsed_doc: std.json.Parsed(std.json.Value),

    pub fn deinit(self: *ParsedHeader, allocator: std.mem.Allocator) void {
        var it = self.entries.valueIterator();
        while (it.next()) |e| allocator.free(e.shape);
        self.entries.deinit();
        self.parsed_doc.deinit();
    }
};

pub fn parseHeader(allocator: std.mem.Allocator, bytes: []const u8) !ParsedHeader {
    if (bytes.len < 10 or bytes.len > max_model_bytes) return error.InvalidModel;
    const hdr_len_u64 = std.mem.readInt(u64, bytes[0..8], .little);
    if (hdr_len_u64 == 0 or hdr_len_u64 > max_header_bytes) return error.InvalidModel;
    const hdr_len: usize = @intCast(hdr_len_u64);
    if (8 + hdr_len > bytes.len) return error.InvalidModel;

    const json_slice = bytes[8 .. 8 + hdr_len];
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, json_slice, .{}) catch return error.InvalidModel;
    errdefer parsed.deinit();
    if (parsed.value != .object) return error.InvalidModel;

    const data_base = 8 + hdr_len;
    const payload_len = bytes.len - data_base;

    var kraken_meta: ?[]const u8 = null;
    var vgsl_str: ?[]const u8 = null;
    var codec_str: ?[]const u8 = null;
    var entries = std.StringHashMap(TensorEntry).init(allocator);
    errdefer {
        var vit = entries.valueIterator();
        while (vit.next()) |e| allocator.free(e.shape);
        entries.deinit();
    }

    var it = parsed.value.object.iterator();
    while (it.next()) |kv| {
        if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) {
            if (kv.value_ptr.* == .object) {
                if (kv.value_ptr.object.get("kraken_meta")) |km| {
                    if (km == .string) kraken_meta = km.string;
                }
                if (kv.value_ptr.object.get("vgsl")) |v| {
                    if (v == .string) vgsl_str = v.string;
                }
                if (kv.value_ptr.object.get("codec")) |c| {
                    if (c == .string) codec_str = c.string;
                }
            }
            continue;
        }
        if (kv.value_ptr.* != .object) continue;
        const obj = kv.value_ptr.object;
        const dtype_v = obj.get("dtype") orelse continue;
        const shape_v = obj.get("shape") orelse continue;
        const off_v = obj.get("data_offsets") orelse continue;
        if (dtype_v != .string or shape_v != .array or off_v != .array or off_v.array.items.len != 2) return error.InvalidModel;
        if (off_v.array.items[0] != .integer or off_v.array.items[1] != .integer) return error.InvalidModel;
        const s_off_i = off_v.array.items[0].integer;
        const e_off_i = off_v.array.items[1].integer;
        if (s_off_i < 0 or e_off_i < s_off_i) return error.InvalidModel;
        const s_off: usize = @intCast(s_off_i);
        const e_off: usize = @intCast(e_off_i);
        if (e_off > payload_len) return error.InvalidModel;

        const shape = try allocator.alloc(usize, shape_v.array.items.len);
        errdefer allocator.free(shape);
        for (shape_v.array.items, 0..) |dim, di| {
            if (dim != .integer or dim.integer < 0) return error.InvalidModel;
            shape[di] = @intCast(dim.integer);
        }
        try entries.put(kv.key_ptr.*, .{
            .name = kv.key_ptr.*,
            .dtype = dtype_v.string,
            .shape = shape,
            .data_start = data_base + s_off,
            .data_end = data_base + e_off,
        });
    }

    return .{
        .header_len = hdr_len,
        .data_base = data_base,
        .kraken_meta_json = kraken_meta,
        .vgsl = vgsl_str,
        .codec_json = codec_str,
        .entries = entries,
        .parsed_doc = parsed,
    };
}

/// Load a Kraken 7 / zig-ocr `.safetensors` model from memory bytes.
pub fn loadFromBytes(allocator: std.mem.Allocator, bytes: []const u8) !Network {
    var hdr = try parseHeader(allocator, bytes);
    defer hdr.deinit(allocator);

    var prefix: []const u8 = "";
    var vgsl_spec: ?[]const u8 = hdr.vgsl;
    var seg_type: SegType = .bbox;
    var norm_mode: @import("Network.zig").InputNormMode = .kraken_invert;
    var int_input = false;
    var one_channel_mode: u8 = 'L';
    var pad: usize = 16;
    var form: unicode.Form = .nfc;
    var codec: ?Codec = null;
    errdefer if (codec) |c| c.deinit(allocator);

    var km_parsed: ?std.json.Parsed(std.json.Value) = null;
    defer if (km_parsed) |*p| p.deinit();

    if (hdr.kraken_meta_json) |km_str| {
        km_parsed = std.json.parseFromSlice(std.json.Value, allocator, km_str, .{}) catch return error.InvalidModel;
        if (km_parsed.?.value != .object) return error.InvalidModel;
        // Pick first model entry (preferring recognition task).
        var it = km_parsed.?.value.object.iterator();
        while (it.next()) |kv| {
            if (kv.value_ptr.* != .object) continue;
            const mobj = kv.value_ptr.object;
            prefix = kv.key_ptr.*;
            if (mobj.get("vgsl")) |v| if (v == .string) {
                vgsl_spec = v.string;
            };
            if (mobj.get("seg_type")) |st| if (st == .string and std.mem.eql(u8, st.string, "baselines")) {
                seg_type = .baselines;
            };
            if (mobj.get("norm_mode")) |nm| if (nm == .string and std.mem.eql(u8, nm.string, "tesseract_signed")) {
                norm_mode = .tesseract_signed;
                if (mobj.get("tesseract_int_input")) |value| int_input = value == .bool and value.bool;
            };
            if (mobj.get("one_channel_mode")) |ocm| if (ocm == .string and ocm.string.len > 0) {
                one_channel_mode = ocm.string[0];
            };
            if (mobj.get("hyper_params")) |hp| if (hp == .object) {
                form = try Codec.krakenNormalization(hp.object.get("normalization"));
                if (hp.object.get("pad")) |pv| if (pv == .integer and pv.integer >= 0) {
                    pad = @intCast(pv.integer);
                };
            };
            if (mobj.get("codec")) |cv| {
                if (codec) |old| old.deinit(allocator);
                codec = try Codec.parseKrakenJson(allocator, cv, form);
            }
            break;
        }
    }

    if (codec == null and hdr.codec_json != null) {
        const cp = std.json.parseFromSlice(std.json.Value, allocator, hdr.codec_json.?, .{}) catch return error.InvalidModel;
        defer cp.deinit();
        codec = try Codec.parseKrakenJson(allocator, cp.value, form);
    }

    const spec = vgsl_spec orelse return error.InvalidModel;
    const final_codec = codec orelse try Codec.initFromAlphabet(allocator, &.{}, form);
    codec = null;

    var net = Network.initFromVgsl(allocator, spec, final_codec, 1) catch |err| {
        final_codec.deinit(allocator);
        return err;
    };
    errdefer net.deinit(allocator);
    try net.bindImportedCodec(allocator);
    net.seg_type = seg_type;
    net.tesseract_int_input = int_input;
    net.one_channel_mode = one_channel_mode;
    // hyper_params.pad describes Kraken inputs. Older Tesseract conversions
    // inherited that default even though their line transform has no margin.
    switch (norm_mode) {
        .kraken_invert => net.pad = pad,
        .tesseract_signed => net.setTesseractInput(),
    }

    // Populate tensor weights by matching Kraken `<prefix>.nn.<layer>.<param>` (or `nn.<layer>.<param>`).
    // Automatically loads native per-row INT8 quantized weights (`I8` + `.scale`) when present!
    for (net.layers) |*layer| {
        switch (layer.*) {
            .conv2d => |*c| {
                const weights = try requireTensor(&hdr.entries, prefix, c.name, "co.weight", &.{ if (c.transposed) c.spec.in_c else c.spec.out_c, if (c.transposed) c.spec.out_c else c.spec.in_c, c.spec.kh, c.spec.kw });
                try copyTensorData(bytes, weights, c.weight);
                try loadTensorMatch(bytes, &hdr.entries, prefix, c.name, "co.bias", c.bias);
            },
            .groupnorm => |*g| {
                try loadTensorMatch(bytes, &hdr.entries, prefix, g.name, "layer.weight", g.gamma);
                try loadTensorMatch(bytes, &hdr.entries, prefix, g.name, "layer.bias", g.beta);
            },
            .lstm => |*r| {
                try loadMatrixOrInt8(allocator, bytes, &hdr.entries, prefix, r.name, "layer.weight_ih_l0", 4 * r.fwd.hidden_size, r.fwd.input_size, &r.fwd.w_ih, &r.fwd.w_ih_q8);
                try loadMatrixOrInt8(allocator, bytes, &hdr.entries, prefix, r.name, "layer.weight_hh_l0", 4 * r.fwd.hidden_size, r.fwd.hidden_size, &r.fwd.w_hh, &r.fwd.w_hh_q8);
                try loadTensorMatch(bytes, &hdr.entries, prefix, r.name, "layer.bias_ih_l0", r.fwd.b_ih);
                try loadTensorMatch(bytes, &hdr.entries, prefix, r.name, "layer.bias_hh_l0", r.fwd.b_hh);
                if (r.bwd) |*b| {
                    try loadMatrixOrInt8(allocator, bytes, &hdr.entries, prefix, r.name, "layer.weight_ih_l0_reverse", 4 * b.hidden_size, b.input_size, &b.w_ih, &b.w_ih_q8);
                    try loadMatrixOrInt8(allocator, bytes, &hdr.entries, prefix, r.name, "layer.weight_hh_l0_reverse", 4 * b.hidden_size, b.hidden_size, &b.w_hh, &b.w_hh_q8);
                    try loadTensorMatch(bytes, &hdr.entries, prefix, r.name, "layer.bias_ih_l0_reverse", b.b_ih);
                    try loadTensorMatch(bytes, &hdr.entries, prefix, r.name, "layer.bias_hh_l0_reverse", b.b_hh);
                }
            },
            .linear => |*lin| {
                try loadMatrixOrInt8(allocator, bytes, &hdr.entries, prefix, lin.name, "lin.weight", lin.out_c, lin.in_c, &lin.weight, &lin.weight_q8);
                try loadTensorMatch(bytes, &hdr.entries, prefix, lin.name, "lin.bias", lin.bias);
            },
            else => {},
        }
    }

    return net;
}

threadlocal var missing_key: [1024]u8 = undefined;
threadlocal var missing_len: usize = 0;

pub fn missingTensorName() []const u8 {
    return missing_key[0..missing_len];
}

fn requireTensor(entries: *const std.StringHashMap(TensorEntry), prefix: []const u8, layer: []const u8, suffix: []const u8, shape: []const usize) !TensorEntry {
    var buf: [1024]u8 = undefined;
    const key = std.fmt.bufPrint(&buf, "{s}{s}nn.{s}.{s}", .{ prefix, if (prefix.len == 0) "" else ".", layer, suffix }) catch return error.InvalidModel;
    var found = entries.get(key);
    if (found == null and prefix.len == 0) {
        // Older exports omit the UUID in metadata. Only a unique namespace is safe.
        var it = entries.iterator();
        while (it.next()) |kv| {
            const name = kv.key_ptr.*;
            if (name.len > key.len and name[name.len - key.len - 1] == '.' and std.mem.endsWith(u8, name, key)) {
                if (found != null) return error.AmbiguousTensor;
                found = kv.value_ptr.*;
            }
        }
    }
    const entry = found orelse {
        @memcpy(missing_key[0..key.len], key);
        missing_len = key.len;
        return error.MissingTensor;
    };
    if (!std.mem.eql(usize, entry.shape, shape)) return error.InvalidTensorShape;
    return entry;
}

fn loadMatrixOrInt8(
    allocator: std.mem.Allocator,
    bytes: []const u8,
    entries: *const std.StringHashMap(TensorEntry),
    prefix: []const u8,
    layer_name: []const u8,
    param_suffix: []const u8,
    rows: usize,
    cols: usize,
    dst_f32: *[]f32,
    dst_q8: *?@import("../tensor/Tensor.zig").QuantInt8Matrix,
) !void {
    const entry = try requireTensor(entries, prefix, layer_name, param_suffix, &.{ rows, cols });
    if (std.mem.eql(u8, entry.dtype, "I8")) {
        const raw = bytes[entry.data_start..entry.data_end];
        if (raw.len != rows * cols) return error.InvalidModel;
        var scale_suffix_buf: [128]u8 = undefined;
        const scale_suffix = std.fmt.bufPrint(&scale_suffix_buf, "{s}.scale", .{param_suffix}) catch return error.InvalidModel;
        const scale_entry = try requireTensor(entries, prefix, layer_name, scale_suffix, &.{rows});

        const q_data = try allocator.alloc(i8, rows * cols);
        errdefer allocator.free(q_data);
        @memcpy(std.mem.sliceAsBytes(q_data), raw);

        const scales = try allocator.alloc(f32, rows);
        errdefer allocator.free(scales);
        try copyTensorData(bytes, scale_entry, scales);

        // Keep INT8 models compact in memory: release redundant FP32 matrix immediately
        // (lazy `Network.ensureFp32Weights` reconstructs it if fine-tuning or FP32 export is requested).
        if (dst_f32.*.len > 0) {
            allocator.free(dst_f32.*);
            dst_f32.* = &.{};
        }
        if (dst_q8.*) |old| old.deinit(allocator);
        dst_q8.* = .{ .rows = rows, .cols = cols, .weights = q_data, .scales = scales };
        return;
    }
    try copyTensorData(bytes, entry, dst_f32.*);
}

fn loadTensorMatch(
    bytes: []const u8,
    entries: *const std.StringHashMap(TensorEntry),
    prefix: []const u8,
    layer_name: []const u8,
    param_suffix: []const u8,
    dst: []f32,
) !void {
    try copyTensorData(bytes, try requireTensor(entries, prefix, layer_name, param_suffix, &.{dst.len}), dst);
}

fn copyTensorData(bytes: []const u8, entry: TensorEntry, dst: []f32) !void {
    const raw = bytes[entry.data_start..entry.data_end];
    if (std.mem.eql(u8, entry.dtype, "F32")) {
        if (raw.len != dst.len * 4) return error.InvalidModel;
        for (0..dst.len) |i| {
            const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
            dst[i] = @bitCast(bits);
        }
    } else if (std.mem.eql(u8, entry.dtype, "F16")) {
        if (raw.len != dst.len * 2) return error.InvalidModel;
        for (0..dst.len) |i| {
            const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
            const h: f16 = @bitCast(bits);
            dst[i] = @floatCast(h);
        }
    } else if (std.mem.eql(u8, entry.dtype, "BF16")) {
        if (raw.len != dst.len * 2) return error.InvalidModel;
        for (0..dst.len) |i| {
            const bits: u32 = @as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)) << 16;
            dst[i] = @bitCast(bits);
        }
    } else if (std.mem.eql(u8, entry.dtype, "F64")) {
        if (raw.len != dst.len * 8) return error.InvalidModel;
        for (0..dst.len) |i| {
            const bits = std.mem.readInt(u64, raw[i * 8 ..][0..8], .little);
            const d: f64 = @bitCast(bits);
            dst[i] = @floatCast(d);
        }
    } else return error.UnsupportedDtype;
}

pub const SaveDtype = enum {
    fp32,
    fp16,
    int8,
};

/// Save a `Network` in Kraken 7-compatible `.safetensors` format (FP32 or FP16).
pub fn saveToBytes(allocator: std.mem.Allocator, net: Network, fp16: bool) ![]u8 {
    return saveToBytesWithDtype(allocator, net, if (fp16) .fp16 else .fp32);
}

/// Save a `Network` in `.safetensors` format with FP32, FP16, or per-row symmetric INT8 quantization!
pub fn saveToBytesWithDtype(allocator: std.mem.Allocator, net: Network, dtype: SaveDtype) ![]u8 {
    const Q = @import("../tensor/Tensor.zig").QuantInt8Matrix;
    const SavedTensor = struct {
        key: []u8,
        shape: [4]usize,
        ndims: usize,
        dtype: SaveDtype,
        data_f32: []const f32 = &.{},
        data_i8: ?[]i8 = null,
        owned_f32: ?[]f32 = null,
    };

    const uuid = "00000000-0000-4000-8000-000000000001";
    var tensors: std.ArrayList(SavedTensor) = .empty;
    defer {
        for (tensors.items) |t| {
            allocator.free(t.key);
            if (t.data_i8) |q| allocator.free(q);
            if (t.owned_f32) |f| allocator.free(f);
        }
        tensors.deinit(allocator);
    }

    const appendMat = struct {
        fn run(a: std.mem.Allocator, list: *std.ArrayList(SavedTensor), key: []u8, rows: usize, cols: usize, data: []const f32, existing_q8: ?Q, dt: SaveDtype) !void {
            if (dt == .int8) {
                if (existing_q8) |q| {
                    const q_copy = try a.dupe(i8, q.weights);
                    errdefer a.free(q_copy);
                    const s_copy = try a.dupe(f32, q.scales);
                    const scale_key = try std.fmt.allocPrint(a, "{s}.scale", .{key});
                    try list.append(a, .{ .key = key, .shape = .{ rows, cols, 0, 0 }, .ndims = 2, .dtype = .int8, .data_i8 = q_copy });
                    try list.append(a, .{ .key = scale_key, .shape = .{ rows, 0, 0, 0 }, .ndims = 1, .dtype = .fp32, .data_f32 = s_copy, .owned_f32 = s_copy });
                    return;
                }
                const q = try Q.quantizeFromF32(a, data, rows, cols);
                const scale_key = try std.fmt.allocPrint(a, "{s}.scale", .{key});
                try list.append(a, .{ .key = key, .shape = .{ rows, cols, 0, 0 }, .ndims = 2, .dtype = .int8, .data_i8 = q.weights });
                try list.append(a, .{ .key = scale_key, .shape = .{ rows, 0, 0, 0 }, .ndims = 1, .dtype = .fp32, .data_f32 = q.scales, .owned_f32 = q.scales });
            } else if (data.len == 0 and existing_q8 != null) {
                const q = existing_q8.?;
                const deq = try a.alloc(f32, rows * cols);
                for (0..rows) |r| {
                    const s = q.scales[r];
                    for (0..cols) |c| deq[r * cols + c] = @as(f32, @floatFromInt(q.weights[r * cols + c])) * s;
                }
                try list.append(a, .{ .key = key, .shape = .{ rows, cols, 0, 0 }, .ndims = 2, .dtype = dt, .data_f32 = deq, .owned_f32 = deq });
            } else {
                try list.append(a, .{ .key = key, .shape = .{ rows, cols, 0, 0 }, .ndims = 2, .dtype = dt, .data_f32 = data });
            }
        }
    }.run;

    const scalar_dt: SaveDtype = if (dtype == .fp16) .fp16 else .fp32;

    for (net.layers) |layer| {
        switch (layer) {
            .conv2d => |c| {
                try tensors.append(allocator, .{
                    .key = try std.fmt.allocPrint(allocator, "{s}.nn.{s}.co.weight", .{ uuid, c.name }),
                    .shape = .{ if (c.transposed) c.spec.in_c else c.spec.out_c, if (c.transposed) c.spec.out_c else c.spec.in_c, c.spec.kh, c.spec.kw },
                    .ndims = 4,
                    .dtype = scalar_dt,
                    .data_f32 = c.weight,
                });
                try tensors.append(allocator, .{
                    .key = try std.fmt.allocPrint(allocator, "{s}.nn.{s}.co.bias", .{ uuid, c.name }),
                    .shape = .{ c.spec.out_c, 0, 0, 0 },
                    .ndims = 1,
                    .dtype = scalar_dt,
                    .data_f32 = c.bias,
                });
            },
            .groupnorm => |g| {
                try tensors.append(allocator, .{
                    .key = try std.fmt.allocPrint(allocator, "{s}.nn.{s}.layer.weight", .{ uuid, g.name }),
                    .shape = .{ g.gamma.len, 0, 0, 0 },
                    .ndims = 1,
                    .dtype = scalar_dt,
                    .data_f32 = g.gamma,
                });
                try tensors.append(allocator, .{
                    .key = try std.fmt.allocPrint(allocator, "{s}.nn.{s}.layer.bias", .{ uuid, g.name }),
                    .shape = .{ g.beta.len, 0, 0, 0 },
                    .ndims = 1,
                    .dtype = scalar_dt,
                    .data_f32 = g.beta,
                });
            },
            .lstm => |r| {
                const g4 = 4 * r.fwd.hidden_size;
                try appendMat(allocator, &tensors, try std.fmt.allocPrint(allocator, "{s}.nn.{s}.layer.weight_ih_l0", .{ uuid, r.name }), g4, r.fwd.input_size, r.fwd.w_ih, r.fwd.w_ih_q8, dtype);
                try appendMat(allocator, &tensors, try std.fmt.allocPrint(allocator, "{s}.nn.{s}.layer.weight_hh_l0", .{ uuid, r.name }), g4, r.fwd.hidden_size, r.fwd.w_hh, r.fwd.w_hh_q8, dtype);
                try tensors.append(allocator, .{
                    .key = try std.fmt.allocPrint(allocator, "{s}.nn.{s}.layer.bias_ih_l0", .{ uuid, r.name }),
                    .shape = .{ g4, 0, 0, 0 },
                    .ndims = 1,
                    .dtype = scalar_dt,
                    .data_f32 = r.fwd.b_ih,
                });
                try tensors.append(allocator, .{
                    .key = try std.fmt.allocPrint(allocator, "{s}.nn.{s}.layer.bias_hh_l0", .{ uuid, r.name }),
                    .shape = .{ g4, 0, 0, 0 },
                    .ndims = 1,
                    .dtype = scalar_dt,
                    .data_f32 = r.fwd.b_hh,
                });
                if (r.bwd) |b| {
                    try appendMat(allocator, &tensors, try std.fmt.allocPrint(allocator, "{s}.nn.{s}.layer.weight_ih_l0_reverse", .{ uuid, r.name }), g4, b.input_size, b.w_ih, b.w_ih_q8, dtype);
                    try appendMat(allocator, &tensors, try std.fmt.allocPrint(allocator, "{s}.nn.{s}.layer.weight_hh_l0_reverse", .{ uuid, r.name }), g4, b.hidden_size, b.w_hh, b.w_hh_q8, dtype);
                    try tensors.append(allocator, .{
                        .key = try std.fmt.allocPrint(allocator, "{s}.nn.{s}.layer.bias_ih_l0_reverse", .{ uuid, r.name }),
                        .shape = .{ g4, 0, 0, 0 },
                        .ndims = 1,
                        .dtype = scalar_dt,
                        .data_f32 = b.b_ih,
                    });
                    try tensors.append(allocator, .{
                        .key = try std.fmt.allocPrint(allocator, "{s}.nn.{s}.layer.bias_hh_l0_reverse", .{ uuid, r.name }),
                        .shape = .{ g4, 0, 0, 0 },
                        .ndims = 1,
                        .dtype = scalar_dt,
                        .data_f32 = b.b_hh,
                    });
                }
            },
            .linear => |lin| {
                try appendMat(allocator, &tensors, try std.fmt.allocPrint(allocator, "{s}.nn.{s}.lin.weight", .{ uuid, lin.name }), lin.out_c, lin.in_c, lin.weight, lin.weight_q8, dtype);
                try tensors.append(allocator, .{
                    .key = try std.fmt.allocPrint(allocator, "{s}.nn.{s}.lin.bias", .{ uuid, lin.name }),
                    .shape = .{ lin.out_c, 0, 0, 0 },
                    .ndims = 1,
                    .dtype = scalar_dt,
                    .data_f32 = lin.bias,
                });
            },
            else => {},
        }
    }

    // Native Kraken infers spare rows from the physical output head.
    // Tesseract needs the extended wrapper to preserve recoder semantics.
    const codec_json = if (net.codec.book != null and net.codec.book.?.kind == .tesseract)
        try net.codec.toKrakenJson(allocator)
    else
        try net.codec.toKrakenMap(allocator);
    defer allocator.free(codec_json);
    const seg_str: []const u8 = if (net.seg_type == .baselines) "baselines" else "bbox";
    const norm_str: []const u8 = if (net.norm_mode == .tesseract_signed) "tesseract_signed" else "kraken_invert";

    const normalization: []const u8 = switch (net.codec.norm_form) {
        .nfc => "\"NFC\"",
        .nfd => "\"NFD\"",
        .none => "null",
    };
    const named = if (net.norm_mode == .kraken_invert)
        try @import("vgsl.zig").namedSpec(allocator, net.vgsl_spec)
    else
        null;
    defer if (named) |spec| allocator.free(spec);
    const kraken_meta = try std.fmt.allocPrint(
        allocator,
        "{{\"{s}\":{{\"_kraken_min_version\":\"5.0.0\",\"_tasks\":[\"recognition\"],\"_model\":\"TorchVGSLModel\",\"vgsl\":\"{s}\",\"seg_type\":\"{s}\",\"norm_mode\":\"{s}\",\"tesseract_int_input\":{},\"one_channel_mode\":\"{c}\",\"hyper_params\":{{\"pad\":{d},\"normalization\":{s}}},\"codec\":{s}}}}}",
        .{ uuid, named orelse net.vgsl_spec, seg_str, norm_str, net.tesseract_int_input, net.one_channel_mode, net.pad, normalization, codec_json },
    );
    defer allocator.free(kraken_meta);

    var hdr_buf: std.ArrayList(u8) = .empty;
    defer hdr_buf.deinit(allocator);
    try hdr_buf.appendSlice(allocator, "{\"__metadata__\":{\"kraken_meta\":");
    try appendEscapedJsonString(allocator, &hdr_buf, kraken_meta);
    try hdr_buf.appendSlice(allocator, "}");

    var offset: usize = 0;
    for (tensors.items) |t| {
        const elem_bytes: usize = switch (t.dtype) {
            .int8 => 1,
            .fp16 => 2,
            .fp32 => 4,
        };
        const count = if (t.data_i8) |q| q.len else t.data_f32.len;
        const byte_len = count * elem_bytes;
        const dtype_str: []const u8 = switch (t.dtype) {
            .int8 => "I8",
            .fp16 => "F16",
            .fp32 => "F32",
        };
        try hdr_buf.appendSlice(allocator, ",\"");
        try hdr_buf.appendSlice(allocator, t.key);
        try hdr_buf.print(allocator, "\":{{\"dtype\":\"{s}\",\"shape\":[", .{dtype_str});
        for (0..t.ndims) |d| {
            if (d > 0) try hdr_buf.append(allocator, ',');
            try hdr_buf.print(allocator, "{d}", .{t.shape[d]});
        }
        try hdr_buf.print(allocator, "],\"data_offsets\":[{d},{d}]}}", .{ offset, offset + byte_len });
        offset += byte_len;
    }
    try hdr_buf.append(allocator, '}');

    while ((hdr_buf.items.len % 8) != 0) try hdr_buf.append(allocator, ' ');

    const total_len = 8 + hdr_buf.items.len + offset;
    const out = try allocator.alloc(u8, total_len);
    std.mem.writeInt(u64, out[0..8], hdr_buf.items.len, .little);
    @memcpy(out[8 .. 8 + hdr_buf.items.len], hdr_buf.items);

    var write_pos = 8 + hdr_buf.items.len;
    for (tensors.items) |t| {
        switch (t.dtype) {
            .int8 => {
                for (t.data_i8.?) |v| {
                    out[write_pos] = @bitCast(v);
                    write_pos += 1;
                }
            },
            .fp16 => {
                for (t.data_f32) |v| {
                    const h: f16 = @floatCast(v);
                    std.mem.writeInt(u16, out[write_pos..][0..2], @bitCast(h), .little);
                    write_pos += 2;
                }
            },
            .fp32 => {
                for (t.data_f32) |v| {
                    std.mem.writeInt(u32, out[write_pos..][0..4], @bitCast(v), .little);
                    write_pos += 4;
                }
            },
        }
    }
    return out;
}

fn appendEscapedJsonString(allocator: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            else => try out.append(allocator, c),
        }
    }
    try out.append(allocator, '"');
}

test "safetensors save and reload preserves weights, VGSL, and German codec" {
    const a = std.testing.allocator;
    const codec = try Codec.initFromCorpus(a, &.{"Müller ß"}, .nfc);
    var net = try Network.initFromVgsl(a, "[1,16,0,1 Cr3,3,8 Mp2,2 S1(1x0)1,3 Lbx8 O1c9]", codec, 7);
    defer net.deinit(a);

    const bytes = try saveToBytes(a, net, false);
    defer a.free(bytes);

    var loaded = try loadFromBytes(a, bytes);
    defer loaded.deinit(a);

    const index = std.mem.indexOf(u8, bytes, "weight_hh_l0").?;
    bytes[index] = 'X';
    try std.testing.expectError(error.MissingTensor, loadFromBytes(a, bytes));
    try std.testing.expectEqual(net.layers.len, loaded.layers.len);
    // This fixture deliberately has one more output row than mapped classes.
    try std.testing.expectEqual(net.layers[4].linear.out_c, loaded.codec.numClasses());
    for (net.codec.labels, 0..) |label, id| try std.testing.expectEqualStrings(label, loaded.codec.labels[id]);
    try std.testing.expectEqualStrings("", loaded.codec.labels[8]);
    try std.testing.expectEqualSlices(f32, net.layers[0].conv2d.weight, loaded.layers[0].conv2d.weight);
    try std.testing.expectEqualSlices(f32, net.layers[3].lstm.fwd.w_hh, loaded.layers[3].lstm.fwd.w_hh);
    try std.testing.expectEqualSlices(f32, net.layers[4].linear.weight, loaded.layers[4].linear.weight);
}

test "require a complete unambiguous model with matching tensor axes" {
    const a = std.testing.allocator;
    const header =
        \\{"__metadata__":{"vgsl":"[1,1,0,1 O1c2]"}}
    ;
    var bytes: [header.len + 8]u8 = undefined;
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..], header);
    try std.testing.expectError(error.MissingTensor, loadFromBytes(a, &bytes));
    try std.testing.expectEqualStrings("nn.O1c_0.lin.weight", missingTensorName());
    var map = std.StringHashMap(TensorEntry).init(a);
    defer map.deinit();
    var shape = [_]usize{ 2, 3 };
    const e = TensorEntry{ .name = "w", .dtype = "F32", .shape = &shape, .data_start = 0, .data_end = 24 };
    try map.put("x.nn.head.w", e);
    try std.testing.expectError(error.InvalidTensorShape, requireTensor(&map, "x", "head", "w", &.{ 3, 2 }));
    try map.put("y.nn.head.w", e);
    try std.testing.expectError(error.AmbiguousTensor, requireTensor(&map, "", "head", "w", &shape));
    _ = try requireTensor(&map, "y", "head", "w", &shape);
}

test "resized named heads and mutable quantized models reload" {
    const a = std.testing.allocator;
    const alphabet = try Codec.initFromCorpus(a, &.{"abcdefgh"}, .nfc);
    defer alphabet.deinit(a);
    for ([_][]const u8{ "O{head}1c3", "O1c{head}3", "O1c3" }) |token| {
        const spec = try std.fmt.allocPrint(a, "[1,1,0,1 Lfx4 {s}]", .{token});
        defer a.free(spec);
        var net = try Network.initFromVgsl(a, spec, try Codec.initFromCorpus(a, &.{"ab"}, .nfc), 1);
        defer net.deinit(a);
        try net.quantizeInt8(a);
        net.dropRedundantFp32Weights(a);
        try net.resizeOutputHead(a, alphabet, .@"union", 1);
        try net.ensureGradBuffers(a);
        @memset(net.layers[0].lstm.fwd.w_ih, 0);
        const bytes = try saveToBytes(a, net, false);
        defer a.free(bytes);
        var reloaded = try loadFromBytes(a, bytes);
        defer reloaded.deinit(a);
        try std.testing.expectEqual(@as(usize, 9), reloaded.layers[1].linear.out_c);
        try std.testing.expectEqualStrings(net.layers[1].linear.name, reloaded.layers[1].linear.name);
        try std.testing.expect(!net.isQuantized());
    }
}

test "Kraken validates every ID against the CTC head and retains spare classes" {
    const a = std.testing.allocator;
    for ([_]u32{ 2, 4 }) |id| {
        const codec = try Codec.initFromMappings(a, &.{.{ .text = "ch", .ids = &.{ 1, id } }}, id + 1, .nfc, .kraken);
        var net = try Network.initFromVgsl(a, "[1,1,0,1 O1c4]", codec, 1);
        defer net.deinit(a);
        const bytes = try saveToBytes(a, net, false);
        defer a.free(bytes);
        if (id == 4) {
            try std.testing.expectError(error.InvalidCodec, loadFromBytes(a, bytes));
        } else {
            var loaded = try loadFromBytes(a, bytes);
            defer loaded.deinit(a);
            try std.testing.expectEqual(4, loaded.codec.numClasses());
            const ids = try loaded.codec.encode(a, "ch");
            defer a.free(ids);
            try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, ids);
        }
    }
}

test "Tesseract uses the scaled line width even in older safetensors with Kraken padding" {
    const a = std.testing.allocator;
    const Recognizer = @import("../recognize/Recognizer.zig");
    const img = try @import("../image/Image.zig").GrayImage.initFill(a, 19, 1, 255);
    defer img.deinit(a);
    var tess = try @import("traineddata.zig").loadFromBytes(a, @embedFile("fixtures/letter.traineddata"));
    defer tess.deinit(a);
    try std.testing.expectEqual(0, tess.pad);

    // Earlier exports wrote the default Kraken margin into hyper_params.
    tess.pad = 16;
    const bytes = try saveToBytes(a, tess, false);
    defer a.free(bytes);
    var imported = try loadFromBytes(a, bytes);
    defer imported.deinit(a);
    try std.testing.expectEqual(0, imported.pad);
    const signed = try Recognizer.lineToInputTensorDetailed(a, &imported, img);
    defer signed.tensor.deinit(a);
    try std.testing.expectEqual(0, signed.pad_px);
    try std.testing.expectEqual(19, signed.tensor.shape.w);

    var kraken = try loadFromBytes(a, @embedFile("fixtures/letter.safetensors"));
    defer kraken.deinit(a);
    try std.testing.expectEqual(16, kraken.pad);
    kraken.pad = 7;
    const custom = try saveToBytes(a, kraken, false);
    defer a.free(custom);
    var reloaded = try loadFromBytes(a, custom);
    defer reloaded.deinit(a);
    const padded = try Recognizer.lineToInputTensorDetailed(a, &reloaded, img);
    defer padded.tensor.deinit(a);
    try std.testing.expectEqual(7, padded.pad_px);
    try std.testing.expectEqual(33, padded.tensor.shape.w);
}

test "Kraken preserves training normalization across safetensors conversion" {
    const a = std.testing.allocator;
    for ([_]unicode.Form{ .nfd, .none, .nfc }) |form| {
        const codec = try Codec.initFromAlphabet(a, if (form == .nfd) &.{ "e", "\u{301}", "f" } else &.{ "e", "\u{301}", "é" }, form);
        var net = try Network.initFromVgsl(a, "[1,1,0,1 O1c4]", codec, 1);
        defer net.deinit(a);
        const bytes = try saveToBytes(a, net, false);
        defer a.free(bytes);
        var copy = try loadFromBytes(a, bytes);
        defer copy.deinit(a);
        try std.testing.expectEqual(form, copy.codec.norm_form);
        const composed = try copy.codec.encode(a, "é");
        defer a.free(composed);
        const decomposed = try copy.codec.encode(a, "e\u{301}");
        defer a.free(decomposed);
        try std.testing.expectEqualSlices(u32, if (form == .nfd) &.{ 1, 2 } else &.{3}, composed);
        try std.testing.expectEqualSlices(u32, if (form == .nfc) &.{3} else &.{ 1, 2 }, decomposed);
    }
}
