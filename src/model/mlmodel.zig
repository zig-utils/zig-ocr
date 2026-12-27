//! Pure-Zig CoreML `.mlmodel` Protobuf v3 wire decoder for legacy Kraken models.
//!
//! Directly parses Apple `CoreML.Specification.Model` without `coremltools` or `libprotobuf`:
//! - `Model.description` (field 2) -> `ModelDescription.metadata` (field 100) -> `Metadata.userDefined` (field 100)
//! - `Model.neuralNetwork` (field 500) -> `NeuralNetwork.layers` (field 1):
//!   - `convolution` (field 100): `weights` (field 11), `bias` (field 12)
//!   - `innerProduct` (field 140): `weights` (field 10), `bias` (field 11)
//!   - `uniDirectionalLSTM` (field 400): `weightParams` (field 10)
//!   - `biDirectionalLSTM` (field 410): `weightParams` (field 10, repeated [0]=fwd [1]=bwd)
//!   - `custom` (field 500): `className` (field 10 == "groupnorm"), `weights` (field 20)
const std = @import("std");
const Network = @import("Network.zig").Network;
const SegType = @import("Network.zig").SegType;
const Codec = @import("codec.zig").Codec;

const ProtoReader = struct {
    buf: []const u8,
    pos: usize = 0,

    fn eof(self: ProtoReader) bool {
        return self.pos >= self.buf.len;
    }

    fn readVarint(self: *ProtoReader) !u64 {
        var result: u64 = 0;
        var shift: u6 = 0;
        while (self.pos < self.buf.len) {
            const b = self.buf[self.pos];
            self.pos += 1;
            result |= @as(u64, b & 0x7F) << shift;
            if ((b & 0x80) == 0) return result;
            if (shift >= 63) return error.InvalidModel;
            shift += 7;
        }
        return error.InvalidModel;
    }

    fn readTag(self: *ProtoReader) !struct { field: u32, wire: u3 } {
        const tag = try self.readVarint();
        const field_u64 = tag >> 3;
        if (field_u64 == 0 or field_u64 > 0x1FFFFFFF) return error.InvalidModel;
        return .{ .field = @intCast(field_u64), .wire = @intCast(tag & 7) };
    }

    fn readBytes(self: *ProtoReader) ![]const u8 {
        const len_u64 = try self.readVarint();
        if (len_u64 > self.buf.len - self.pos) return error.InvalidModel;
        const len: usize = @intCast(len_u64);
        const slice = self.buf[self.pos .. self.pos + len];
        self.pos += len;
        return slice;
    }

    fn readF32(self: *ProtoReader) !f32 {
        if (self.pos + 4 > self.buf.len) return error.InvalidModel;
        const bits = std.mem.readInt(u32, self.buf[self.pos..][0..4], .little);
        self.pos += 4;
        return @bitCast(bits);
    }

    fn skip(self: *ProtoReader, wire: u3) !void {
        switch (wire) {
            0 => _ = try self.readVarint(),
            1 => {
                if (self.pos + 8 > self.buf.len) return error.InvalidModel;
                self.pos += 8;
            },
            2 => _ = try self.readBytes(),
            5 => {
                if (self.pos + 4 > self.buf.len) return error.InvalidModel;
                self.pos += 4;
            },
            else => return error.InvalidModel,
        }
    }
};

/// Parse `WeightParams` (`floatValue` field 1, packed or repeated fixed32; `float16Value` field 2).
fn parseWeightParams(allocator: std.mem.Allocator, data: []const u8) ![]f32 {
    var r = ProtoReader{ .buf = data };
    var out: std.ArrayList(f32) = .empty;
    errdefer out.deinit(allocator);

    while (!r.eof()) {
        const t = try r.readTag();
        if (t.field == 1 and t.wire == 2) { // packed repeated float
            const raw = try r.readBytes();
            if ((raw.len % 4) != 0) return error.InvalidModel;
            const n = raw.len / 4;
            try out.ensureUnusedCapacity(allocator, n);
            for (0..n) |i| {
                const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                out.appendAssumeCapacity(@bitCast(bits));
            }
        } else if (t.field == 1 and t.wire == 5) { // unpacked float
            try out.append(allocator, try r.readF32());
        } else if (t.field == 2 and t.wire == 2) { // float16Value bytes
            const raw = try r.readBytes();
            if ((raw.len % 2) != 0) return error.InvalidModel;
            const n = raw.len / 2;
            try out.ensureUnusedCapacity(allocator, n);
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                const h: f16 = @bitCast(bits);
                out.appendAssumeCapacity(@floatCast(h));
            }
        } else {
            try r.skip(t.wire);
        }
    }
    return try out.toOwnedSlice(allocator);
}

fn parseMapEntry(data: []const u8) !struct { key: []const u8, val: []const u8 } {
    var r = ProtoReader{ .buf = data };
    var key: []const u8 = "";
    var val: []const u8 = "";
    while (!r.eof()) {
        const t = try r.readTag();
        if (t.field == 1 and t.wire == 2) key = try r.readBytes() else if (t.field == 2 and t.wire == 2) val = try r.readBytes() else try r.skip(t.wire);
    }
    return .{ .key = key, .val = val };
}

fn parseMetadataUserDefined(allocator: std.mem.Allocator, desc_bytes: []const u8, map: *std.StringHashMap([]const u8)) !void {
    var r = ProtoReader{ .buf = desc_bytes };
    while (!r.eof()) {
        const t = try r.readTag();
        if (t.field == 100 and t.wire == 2) { // Metadata
            var mr = ProtoReader{ .buf = try r.readBytes() };
            while (!mr.eof()) {
                const mt = try mr.readTag();
                if (mt.field == 100 and mt.wire == 2) { // userDefined map<string,string>
                    const entry = try parseMapEntry(try mr.readBytes());
                    try map.put(entry.key, entry.val);
                } else {
                    try mr.skip(mt.wire);
                }
            }
        } else {
            try r.skip(t.wire);
        }
    }
    _ = allocator;
}

const ExtractedLstmDir = struct {
    w_i: []f32 = &.{},
    w_f: []f32 = &.{},
    w_g: []f32 = &.{},
    w_o: []f32 = &.{},
    r_i: []f32 = &.{},
    r_f: []f32 = &.{},
    r_g: []f32 = &.{},
    r_o: []f32 = &.{},
    b_i: []f32 = &.{},
    b_f: []f32 = &.{},
    b_g: []f32 = &.{},
    b_o: []f32 = &.{},

    fn deinit(self: ExtractedLstmDir, a: std.mem.Allocator) void {
        inline for (.{ self.w_i, self.w_f, self.w_g, self.w_o, self.r_i, self.r_f, self.r_g, self.r_o, self.b_i, self.b_f, self.b_g, self.b_o }) |s| {
            if (s.len > 0) a.free(s);
        }
    }
};

fn parseLstmWeightParams(a: std.mem.Allocator, data: []const u8) !ExtractedLstmDir {
    var r = ProtoReader{ .buf = data };
    var out = ExtractedLstmDir{};
    errdefer out.deinit(a);
    // CoreML LSTMWeightParams field numbers:
    // 1=inputGateW, 2=forgetGateW, 3=blockInputW, 4=outputGateW,
    // 5=inputGateR, 6=forgetGateR, 7=blockInputR, 8=outputGateR,
    // 9=inputGateB, 10=forgetGateB, 11=blockInputB, 12=outputGateB
    var seen: [13]bool = @splat(false);
    while (!r.eof()) {
        const t = try r.readTag();
        if (t.wire != 2) {
            try r.skip(t.wire);
            continue;
        }
        const sub = try r.readBytes();
        if (t.field < seen.len) {
            if (seen[t.field]) return error.InvalidModel;
            seen[t.field] = true;
        }
        switch (t.field) {
            1 => out.w_i = try parseWeightParams(a, sub),
            2 => out.w_f = try parseWeightParams(a, sub),
            3 => out.w_g = try parseWeightParams(a, sub),
            4 => out.w_o = try parseWeightParams(a, sub),
            5 => out.r_i = try parseWeightParams(a, sub),
            6 => out.r_f = try parseWeightParams(a, sub),
            7 => out.r_g = try parseWeightParams(a, sub),
            8 => out.r_o = try parseWeightParams(a, sub),
            9 => out.b_i = try parseWeightParams(a, sub),
            10 => out.b_f = try parseWeightParams(a, sub),
            11 => out.b_g = try parseWeightParams(a, sub),
            12 => out.b_o = try parseWeightParams(a, sub),
            else => {},
        }
    }
    return out;
}

fn copy4(dst: []f32, a: []const f32, b: []const f32, c: []const f32, d: []const f32) !void {
    if (a.len * 4 != dst.len or b.len != a.len or c.len != a.len or d.len != a.len) return error.InvalidModel;
    var off: usize = 0;
    inline for (.{ a, b, c, d }) |part| {
        @memcpy(dst[off .. off + part.len], part);
        off += part.len;
    }
}

/// Load a legacy Kraken CoreML `.mlmodel` from raw Protobuf bytes.
pub fn loadFromBytes(allocator: std.mem.Allocator, bytes: []const u8) !Network {
    if (bytes.len < 16 or bytes.len > 512 * 1024 * 1024) return error.InvalidModel;

    var user_meta = std.StringHashMap([]const u8).init(allocator);
    defer user_meta.deinit();
    var nn_bytes: ?[]const u8 = null;

    var r = ProtoReader{ .buf = bytes };
    while (!r.eof()) {
        const t = try r.readTag();
        if (t.field == 2 and t.wire == 2) {
            try parseMetadataUserDefined(allocator, try r.readBytes(), &user_meta);
        } else if (t.field == 500 and t.wire == 2) {
            nn_bytes = try r.readBytes();
        } else {
            try r.skip(t.wire);
        }
    }

    var vgsl_spec: ?[]const u8 = user_meta.get("vgsl");
    var seg_type: SegType = .bbox;
    var one_channel_mode: u8 = 'L';
    var pad: usize = 16;

    var km_parsed: ?std.json.Parsed(std.json.Value) = null;
    defer if (km_parsed) |*p| p.deinit();
    if (user_meta.get("kraken_meta")) |km_str| {
        km_parsed = std.json.parseFromSlice(std.json.Value, allocator, km_str, .{}) catch null;
        if (km_parsed) |kp| if (kp.value == .object) {
            if (vgsl_spec == null) {
                if (kp.value.object.get("vgsl")) |v| if (v == .string) {
                    vgsl_spec = v.string;
                };
            }
            if (kp.value.object.get("seg_type")) |st| if (st == .string and std.mem.eql(u8, st.string, "baselines")) {
                seg_type = .baselines;
            };
            if (kp.value.object.get("one_channel_mode")) |ocm| if (ocm == .string and ocm.string.len > 0) {
                one_channel_mode = ocm.string[0];
            };
            if (kp.value.object.get("hyper_params")) |hp| if (hp == .object) {
                if (hp.object.get("pad")) |pv| if (pv == .integer and pv.integer >= 0) {
                    pad = @intCast(pv.integer);
                };
            };
        };
    }

    const spec = vgsl_spec orelse return error.InvalidModel;
    var codec: Codec = undefined;
    if (user_meta.get("codec")) |c_str| {
        const cp = std.json.parseFromSlice(std.json.Value, allocator, c_str, .{}) catch return error.InvalidModel;
        defer cp.deinit();
        codec = try Codec.parseKrakenJson(allocator, cp.value, .nfc);
    } else {
        codec = try Codec.initFromAlphabet(allocator, &.{}, .nfc);
    }

    var net = Network.initFromVgsl(allocator, spec, codec, 1) catch |err| {
        codec.deinit(allocator);
        return err;
    };
    errdefer net.deinit(allocator);
    try net.bindImportedCodec(allocator);
    net.seg_type = seg_type;
    net.one_channel_mode = one_channel_mode;
    net.pad = pad;

    // Populate layer weights from CoreML NeuralNetwork layers.
    var loaded = std.AutoHashMap(*@import("Network.zig").Layer, void).init(allocator);
    defer loaded.deinit();
    if (nn_bytes) |nnb| {
        var nr = ProtoReader{ .buf = nnb };
        while (!nr.eof()) {
            const nt = try nr.readTag();
            if (nt.field == 1 and nt.wire == 2) {
                if (try applyCoremlLayer(allocator, try nr.readBytes(), &net)) |layer| {
                    if ((try loaded.getOrPut(layer)).found_existing) return error.InvalidModel;
                }
            } else {
                try nr.skip(nt.wire);
            }
        }
    }

    for (net.layers) |*layer| switch (layer.*) {
        .conv2d, .lstm, .linear, .groupnorm => if (!loaded.contains(layer)) return error.InvalidModel,
        else => {},
    };
    return net;
}

fn findLayer(net: *Network, name: []const u8) ?*(@import("Network.zig").Layer) {
    for (net.layers) |*l| {
        if (std.mem.eql(u8, l.name(), name)) return l;
    }
    return null;
}

fn applyCoremlLayer(allocator: std.mem.Allocator, layer_bytes: []const u8, net: *Network) !?*@import("Network.zig").Layer {
    var r = ProtoReader{ .buf = layer_bytes };
    var name: []const u8 = "";
    var payload_field: u32 = 0;
    var payload: []const u8 = "";

    while (!r.eof()) {
        const t = try r.readTag();
        if (t.field == 1 and t.wire == 2) {
            name = try r.readBytes();
        } else if (t.wire == 2 and (t.field == 100 or t.field == 140 or t.field == 400 or t.field == 410 or t.field == 500)) {
            payload_field = t.field;
            payload = try r.readBytes();
        } else {
            try r.skip(t.wire);
        }
    }
    if (payload_field == 0) return null;
    if (name.len == 0) return error.InvalidModel;

    switch (payload_field) {
        100 => { // convolution (*_conv)
            const base = if (std.mem.endsWith(u8, name, "_conv")) name[0 .. name.len - 5] else name;
            const target = findLayer(net, base) orelse return error.InvalidModel;
            if (target.* != .conv2d) return error.InvalidModel;
            var has_w = false;
            var has_b = false;
            var pr = ProtoReader{ .buf = payload };
            while (!pr.eof()) {
                const pt = try pr.readTag();
                if (pt.field == 11 and pt.wire == 2) {
                    const w = try parseWeightParams(allocator, try pr.readBytes());
                    defer allocator.free(w);
                    if (has_w or w.len != target.conv2d.weight.len) return error.InvalidModel;
                    @memcpy(target.conv2d.weight, w);
                    has_w = true;
                } else if (pt.field == 12 and pt.wire == 2) {
                    const b = try parseWeightParams(allocator, try pr.readBytes());
                    defer allocator.free(b);
                    if (has_b or b.len != target.conv2d.bias.len) return error.InvalidModel;
                    @memcpy(target.conv2d.bias, b);
                    has_b = true;
                } else try pr.skip(pt.wire);
            }
            if (!has_w or !has_b) return error.InvalidModel;
            return target;
        },
        140 => { // innerProduct (*_lin)
            if (!std.mem.endsWith(u8, name, "_lin")) return error.InvalidModel;
            const base = name[0 .. name.len - 4];
            const target = findLayer(net, base) orelse return error.InvalidModel;
            if (target.* != .linear) return error.InvalidModel;
            var has_w = false;
            var has_b = false;
            var pr = ProtoReader{ .buf = payload };
            while (!pr.eof()) {
                const pt = try pr.readTag();
                if (pt.field == 10 and pt.wire == 2) {
                    const w = try parseWeightParams(allocator, try pr.readBytes());
                    defer allocator.free(w);
                    if (has_w or w.len != target.linear.weight.len) return error.InvalidModel;
                    @memcpy(target.linear.weight, w);
                    has_w = true;
                } else if (pt.field == 11 and pt.wire == 2) {
                    const b = try parseWeightParams(allocator, try pr.readBytes());
                    defer allocator.free(b);
                    if (has_b or b.len != target.linear.bias.len) return error.InvalidModel;
                    @memcpy(target.linear.bias, b);
                    has_b = true;
                } else try pr.skip(pt.wire);
            }
            if (!has_w or !has_b) return error.InvalidModel;
            return target;
        },
        400, 410 => { // uniDirectionalLSTM / biDirectionalLSTM
            const base = if (std.mem.endsWith(u8, name, "_transposed")) name[0 .. name.len - 11] else name;
            const target = findLayer(net, base) orelse return error.InvalidModel;
            if (target.* != .lstm) return error.InvalidModel;
            var pr = ProtoReader{ .buf = payload };
            var dir_idx: usize = 0;
            while (!pr.eof()) {
                const pt = try pr.readTag();
                if (pt.field == 10 and pt.wire == 2) {
                    const ex = try parseLstmWeightParams(allocator, try pr.readBytes());
                    defer ex.deinit(allocator);
                    if (dir_idx == 0) {
                        try copy4(target.lstm.fwd.w_ih, ex.w_i, ex.w_f, ex.w_g, ex.w_o);
                        try copy4(target.lstm.fwd.w_hh, ex.r_i, ex.r_f, ex.r_g, ex.r_o);
                        @memset(target.lstm.fwd.b_ih, 0.0);
                        try copy4(target.lstm.fwd.b_hh, ex.b_i, ex.b_f, ex.b_g, ex.b_o);
                    } else if (dir_idx == 1 and target.lstm.bwd != null) {
                        try copy4(target.lstm.bwd.?.w_ih, ex.w_i, ex.w_f, ex.w_g, ex.w_o);
                        try copy4(target.lstm.bwd.?.w_hh, ex.r_i, ex.r_f, ex.r_g, ex.r_o);
                        @memset(target.lstm.bwd.?.b_ih, 0.0);
                        try copy4(target.lstm.bwd.?.b_hh, ex.b_i, ex.b_f, ex.b_g, ex.b_o);
                    }
                    dir_idx += 1;
                } else try pr.skip(pt.wire);
            }
            if (dir_idx != @as(usize, if (target.lstm.bwd != null) 2 else 1)) return error.InvalidModel;
            return target;
        },
        500 => { // custom layer (`className == "groupnorm"`)
            const target = findLayer(net, name) orelse return error.InvalidModel;
            if (target.* != .groupnorm) return error.InvalidModel;
            var pr = ProtoReader{ .buf = payload };
            var is_gn = false;
            var w_idx: usize = 0;
            while (!pr.eof()) {
                const pt = try pr.readTag();
                if (pt.field == 10 and pt.wire == 2) {
                    is_gn = std.mem.eql(u8, try pr.readBytes(), "groupnorm");
                } else if (pt.field == 20 and pt.wire == 2) {
                    const w = try parseWeightParams(allocator, try pr.readBytes());
                    defer allocator.free(w);
                    if (is_gn) {
                        if (w.len != target.groupnorm.gamma.len) return error.InvalidModel;
                        if (w_idx == 0) @memcpy(target.groupnorm.gamma, w);
                        if (w_idx == 1 and w.len == target.groupnorm.beta.len) @memcpy(target.groupnorm.beta, w);
                    }
                    w_idx += 1;
                } else try pr.skip(pt.wire);
            }
            if (!is_gn or w_idx != 2) return error.InvalidModel;
            return target;
        },
        else => return error.InvalidModel,
    }
}

test "mlmodel decoder rejects corrupt protobuf safely" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidModel, loadFromBytes(a, "short"));
    const bad_bytes: [32]u8 = @splat(0xFF);
    try std.testing.expectError(error.InvalidModel, loadFromBytes(a, &bad_bytes));
}

test "CoreML rejects incorrect gate partitions even when total size matches" {
    var dst: [4]f32 = undefined;
    try copy4(&dst, &.{1}, &.{2}, &.{3}, &.{4});
    try std.testing.expectError(error.InvalidModel, copy4(&dst, &.{ 1, 2 }, &.{}, &.{3}, &.{4}));
}

test "CoreML named linear and recurrent parameters must be complete" {
    const a = std.testing.allocator;
    const bytes = @embedFile("fixtures/letter.mlmodel");
    var net = try loadFromBytes(a, bytes);
    defer net.deinit(a);
    try std.testing.expectEqual(10, net.layers[1].linear.bias[1]);
    const wrong = try a.dupe(u8, bytes);
    defer a.free(wrong);
    wrong[std.mem.indexOf(u8, wrong, "head_lin").?] = 'X';
    try std.testing.expectError(error.InvalidModel, loadFromBytes(a, wrong));
    try std.testing.expectError(error.InvalidModel, loadFromBytes(a, @embedFile("fixtures/gate-mismatch.mlmodel")));
}
