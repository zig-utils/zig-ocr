//! Pure-Zig Tesseract 4/5 `.traineddata` container & LSTM neural network loader.
//!
//! Directly reads `TessdataManager` archives (24-entry `i64` offset table):
//! - `TESSDATA_LSTM = 17`: `LSTMRecognizer::DeSerialize` + recursive `Network::CreateFromFile`
//!   supporting BOTH `tessdata_best` (FP64/FP32 `WeightMatrix`) AND `tessdata_fast` (INT8 + scales),
//!   with exact `GENERIC_2D_ARRAY` `empty_` element, `Plumbing` layer-specific learning rates,
//!   4-gate `[CI, GI, GF, GO]` -> `[i, f, g, o]` unpacking, and `null_char_` <-> `0` blank normalization!
//! - `TESSDATA_LSTM_UNICHARSET = 21`: UTF-8 unicharset table
//! - `TESSDATA_LSTM_RECODER = 22`: `UnicharCompress` class-ID recoder
//! - `TESSDATA_VERSION = 23`: model version string
//!
//! Zero `libtesseract`, zero `libleptonica`!
const std = @import("std");
const Network = @import("Network.zig").Network;
const Layer = @import("Network.zig").Layer;
const Codec = @import("codec.zig").Codec;
const ops = @import("../tensor/ops.zig");
const rnn = @import("../tensor/rnn.zig");

pub const TessdataType = enum(usize) {
    lang_config = 0,
    unicharset = 1,
    lstm = 17,
    lstm_punc_dawg = 18,
    lstm_system_dawg = 19,
    lstm_number_dawg = 20,
    lstm_unicharset = 21,
    lstm_recoder = 22,
    version = 23,
};

pub const Archive = struct {
    bytes: []const u8,
    offsets: [32]i64,
    num_entries: usize,

    pub fn parse(bytes: []const u8) !Archive {
        if (bytes.len < 12 or bytes.len > 512 * 1024 * 1024) return error.InvalidModel;
        const raw_count = std.mem.readInt(i32, bytes[0..4], .little);
        const swapped_count = @byteSwap(raw_count);
        const endian: std.builtin.Endian = if (raw_count > 0 and raw_count <= 32)
            .little
        else if (swapped_count > 0 and swapped_count <= 32)
            .big
        else
            return error.InvalidModel;

        const num_entries: usize = @intCast(if (endian == .little) raw_count else swapped_count);
        if (4 + num_entries * 8 > bytes.len) return error.InvalidModel;

        var offsets: [32]i64 = @splat(-1);
        for (0..num_entries) |i| {
            offsets[i] = std.mem.readInt(i64, bytes[4 + i * 8 ..][0..8], endian);
        }
        return .{ .bytes = bytes, .offsets = offsets, .num_entries = num_entries };
    }

    pub fn getComponent(self: Archive, kind: TessdataType) ?[]const u8 {
        const idx = @backingInt(kind);
        if (idx >= self.num_entries) return null;
        const start_i = self.offsets[idx];
        if (start_i < 0) return null;
        const start: usize = @intCast(start_i);
        if (start >= self.bytes.len) return null;

        var end: usize = self.bytes.len;
        for (0..self.num_entries) |j| {
            const o = self.offsets[j];
            if (o > start_i) {
                const ou: usize = @intCast(o);
                if (ou < end) end = ou;
            }
        }
        return self.bytes[start..end];
    }
};

const TFile = struct {
    buf: []const u8,
    pos: usize = 0,

    fn readU8(self: *TFile) !u8 {
        if (self.pos + 1 > self.buf.len) return error.InvalidModel;
        const v = self.buf[self.pos];
        self.pos += 1;
        return v;
    }

    fn readI32(self: *TFile) !i32 {
        if (self.pos + 4 > self.buf.len) return error.InvalidModel;
        const v = std.mem.readInt(i32, self.buf[self.pos..][0..4], .little);
        self.pos += 4;
        return v;
    }

    fn readU32(self: *TFile) !u32 {
        if (self.pos + 4 > self.buf.len) return error.InvalidModel;
        const v = std.mem.readInt(u32, self.buf[self.pos..][0..4], .little);
        self.pos += 4;
        return v;
    }

    fn readF32(self: *TFile) !f32 {
        if (self.pos + 4 > self.buf.len) return error.InvalidModel;
        const bits = std.mem.readInt(u32, self.buf[self.pos..][0..4], .little);
        self.pos += 4;
        return @bitCast(bits);
    }

    fn readF64(self: *TFile) !f64 {
        if (self.pos + 8 > self.buf.len) return error.InvalidModel;
        const bits = std.mem.readInt(u64, self.buf[self.pos..][0..8], .little);
        self.pos += 8;
        return @bitCast(bits);
    }

    fn readString(self: *TFile, allocator: std.mem.Allocator) ![]u8 {
        const len = try self.readU32();
        if (len > 1024 * 1024 or self.pos + len > self.buf.len) return error.InvalidModel;
        const out = try allocator.dupe(u8, self.buf[self.pos .. self.pos + len]);
        self.pos += len;
        return out;
    }

    fn skip(self: *TFile, n: usize) !void {
        if (n > self.buf.len - self.pos) return error.InvalidModel;
        self.pos += n;
    }
};

const TessWeightMatrix = struct {
    int_mode: bool = false,
    rows: usize,
    cols: usize, // includes bias column at `cols - 1`
    data: []f32, // unpacked row-major [rows, cols]

    fn deinit(self: TessWeightMatrix, a: std.mem.Allocator) void {
        a.free(self.data);
    }
};

/// WeightMatrix::Serialize sets kDoubleFlag independently of kAdamFlag.
/// Legacy matrices store floats and carry a second training array (errors).
fn deserializeWeightMatrix(allocator: std.mem.Allocator, fp: *TFile, is_training_ckpt: bool) !TessWeightMatrix {
    const mode = try fp.readU8();
    const int_mode = (mode & 0x01) != 0;
    const use_adam = (mode & 0x04) != 0;
    const double = (mode & 0x80) != 0;
    const es: usize = if (double) 8 else 4;
    const rows = try fp.readU32();
    const cols = try fp.readU32();
    const count64 = @as(u64, rows) * cols;
    if (count64 == 0 or count64 > 64_000_000) return error.InvalidModel;
    const count: usize = @intCast(count64);
    try fp.skip(if (int_mode) 1 else es); // GENERIC_2D_ARRAY::empty_

    const start = fp.pos;
    var num_scales: usize = 0;
    if (int_mode) {
        try fp.skip(count);
        num_scales = try fp.readU32();
        if (num_scales < rows or num_scales > (fp.buf.len - fp.pos) / es) return error.InvalidModel;
    } else if (count > (fp.buf.len - fp.pos) / es) return error.InvalidModel;

    const out = try allocator.alloc(f32, count);
    errdefer allocator.free(out);
    if (int_mode) {
        for (0..rows) |r| {
            // Old scales already include 1/127 for integer inputs. Our
            // normalized input tensor has that divisor applied to pixels.
            const scale: f32 = if (double) @floatCast(try fp.readF64()) else (try fp.readF32()) * 127;
            const off = r * cols;
            for (out[off..][0..cols], fp.buf[start + off ..][0..cols]) |*v, byte| {
                const q: i8 = @bitCast(byte);
                v.* = @as(f32, @floatFromInt(q)) * scale;
            }
        }
        try fp.skip((num_scales - rows) * es);
    } else {
        for (out) |*v| v.* = if (double) @floatCast(try fp.readF64()) else try fp.readF32();
    }

    if (is_training_ckpt and (!int_mode or !double)) {
        const arrays: usize = if (!double or use_adam) 2 else 1;
        for (0..arrays) |_| {
            const h = try fp.readU32();
            const w = try fp.readU32();
            try fp.skip(es);
            const elements = @as(u64, h) * w;
            if (elements > (fp.buf.len - fp.pos) / es) return error.InvalidModel;
            try fp.skip(@as(usize, @intCast(elements)) * es);
        }
    }
    return .{ .int_mode = int_mode, .rows = rows, .cols = cols, .data = out };
}

/// Split Tesseract `[no, ni + 1]` weight matrix into contiguous `W[no, ni]` and `b[no]`.
fn splitWeightAndBias(mat: TessWeightMatrix, dst_w: []f32, dst_b: []f32) !void {
    if (mat.cols < 1) return error.InvalidModel;
    const no = mat.rows;
    const ni = mat.cols - 1;
    if (dst_w.len != no * ni or dst_b.len != no) return error.InvalidModel;
    for (0..no) |r| {
        @memcpy(dst_w[r * ni .. (r + 1) * ni], mat.data[r * mat.cols .. r * mat.cols + ni]);
        dst_b[r] = mat.data[r * mat.cols + ni];
    }
}

const TessInfo = struct {
    int_input: ?bool = null,
    input_height: usize = 48,
    input_channels: usize = 1,
    layers: std.ArrayList(Layer) = .empty,
    pending_conv_kh: usize = 0,
    pending_conv_kw: usize = 0,
    layer_idx: usize = 0,

    fn deinit(self: *TessInfo, a: std.mem.Allocator) void {
        for (self.layers.items) |*l| l.deinit(a);
        self.layers.deinit(a);
    }
};

fn readTypeName(allocator: std.mem.Allocator, fp: *TFile) ![]u8 {
    const t_byte = try fp.readU8();
    if (t_byte == 0) {
        return fp.readString(allocator);
    }
    const legacy: []const u8 = switch (t_byte) {
        1 => "Input",
        2 => "Convolve",
        3 => "Maxpool",
        4 => "Parallel",
        5 => "Replicated",
        6 => "ParRLLSTM",
        7 => "ParUDLSTM",
        8 => "Par2DLSTM",
        9 => "Series",
        10 => "Reconfig",
        11 => "RTLReversed",
        12 => "TTBReversed",
        13 => "XYTranspose",
        14 => "LSTM",
        15 => "SummLSTM",
        16 => "Logistic",
        17 => "PosClip",
        18 => "SymClip",
        19 => "Tanh",
        20 => "Relu",
        21 => "Linear",
        22 => "Softmax",
        23 => "SoftmaxNoCTC",
        27 => "Dropout",
        else => return error.UnsupportedLayer,
    };
    return allocator.dupe(u8, legacy);
}

fn deserializeTessNetwork(allocator: std.mem.Allocator, fp: *TFile, info: *TessInfo) anyerror!void {
    const type_name = try readTypeName(allocator, fp);
    defer allocator.free(type_name);

    const training = try fp.readU8();
    const is_training_ckpt = training == 1; // TS_ENABLED = 1 has serialized optimizer updates; TS_RE_ENABLE = 2 does not!
    _ = try fp.readU8(); // needs_to_backprop_
    const network_flags = try fp.readI32();
    const ni = try fp.readI32();
    const no = try fp.readI32();
    _ = try fp.readI32(); // num_weights_
    const name = try fp.readString(allocator);
    defer allocator.free(name);

    _ = info.layer_idx;
    info.layer_idx += 1;

    if (std.mem.eql(u8, type_name, "Input")) {
        _ = try fp.readI32(); // batch
        const h = try fp.readI32();
        _ = try fp.readI32(); // width
        const d = try fp.readI32();
        _ = try fp.readI32(); // loss_type
        if (h > 0) info.input_height = @intCast(h);
        if (d > 0) info.input_channels = @intCast(d);
    } else if (std.mem.eql(u8, type_name, "Convolve")) {
        const half_x = try fp.readI32();
        const half_y = try fp.readI32();
        if (half_x < 0 or half_y < 0 or half_x > 16 or half_y > 16) return error.InvalidModel;
        info.pending_conv_kw = @intCast(2 * half_x + 1);
        info.pending_conv_kh = @intCast(2 * half_y + 1);
    } else if (std.mem.eql(u8, type_name, "Maxpool")) {
        const xs = try fp.readI32();
        const ys = try fp.readI32();
        try info.layers.ensureUnusedCapacity(allocator, 1);
        info.layers.appendAssumeCapacity(.{ .maxpool = .{
            .name = try std.fmt.allocPrint(allocator, "Mp_{d}", .{info.layers.items.len}),
            .kh = @intCast(@max(1, ys)),
            .kw = @intCast(@max(1, xs)),
            .sy = @intCast(@max(1, ys)),
            .sx = @intCast(@max(1, xs)),
        } });
    } else if (std.mem.eql(u8, type_name, "Reconfig")) {
        _ = try fp.readI32();
        _ = try fp.readI32();
        try info.layers.ensureUnusedCapacity(allocator, 1);
        info.layers.appendAssumeCapacity(.{ .reshape = .{
            .name = try std.fmt.allocPrint(allocator, "S_{d}", .{info.layers.items.len}),
            .collapse_height_to_channels = true,
        } });
    } else if (std.mem.eql(u8, type_name, "Series") or
        std.mem.eql(u8, type_name, "Parallel") or
        std.mem.eql(u8, type_name, "Replicated") or
        std.mem.eql(u8, type_name, "ParRLLSTM") or
        std.mem.eql(u8, type_name, "ParUDLSTM") or
        std.mem.eql(u8, type_name, "Par2DLSTM") or
        std.mem.eql(u8, type_name, "XYTranspose") or
        std.mem.eql(u8, type_name, "RTLReversed") or
        std.mem.eql(u8, type_name, "TTBReversed") or
        std.mem.eql(u8, type_name, "XReversed") or
        std.mem.eql(u8, type_name, "YReversed"))
    {
        const count = try fp.readU32();
        if (count > 128) return error.InvalidModel;
        const before_len = info.layers.items.len;

        for (0..count) |_| try deserializeTessNetwork(allocator, fp, info);

        if ((network_flags & 0x40) != 0) {
            // NF_LAYER_SPECIFIC_LR: trailing std::vector<float> learning_rates_
            const lr_count = try fp.readU32();
            if (lr_count > 1024) return error.InvalidModel;
            try fp.skip(@as(usize, lr_count) * 4);
        }

        if (std.mem.eql(u8, type_name, "ParRLLSTM") and
            info.layers.items.len == before_len + 2 and
            info.layers.items[before_len] == .lstm and
            info.layers.items[before_len + 1] == .lstm)
        {
            const rev = info.layers.pop().?;
            var fwd_l = &info.layers.items[before_len].lstm;
            fwd_l.dir = .bidirectional;
            fwd_l.bwd = rev.lstm.fwd;
            fwd_l.dbwd = rev.lstm.dfwd;
            allocator.free(rev.lstm.name);
        } else if (std.mem.eql(u8, type_name, "XYTranspose")) {
            for (info.layers.items[before_len..]) |*l| {
                if (l.* == .lstm) l.lstm.axis = .y;
            }
        } else if (std.mem.eql(u8, type_name, "RTLReversed") or std.mem.eql(u8, type_name, "XReversed")) {
            for (info.layers.items[before_len..]) |*l| {
                if (l.* == .lstm) l.lstm.dir = .reverse;
            }
        }
    } else if (std.mem.eql(u8, type_name, "LSTM") or
        std.mem.eql(u8, type_name, "SummLSTM") or
        std.mem.eql(u8, type_name, "LSTMP") or
        std.mem.eql(u8, type_name, "SummLSTMP"))
    {
        const summarize = std.mem.startsWith(u8, type_name, "Summ");
        const is_2d = (network_flags & 0x01) != 0; // NF_IS_2D (unused in standard 1D tessdata)
        const na = try fp.readI32();
        _ = na;
        if (no <= 0 or ni <= 0) return error.InvalidModel;
        const hid: usize = @intCast(no);
        const in_dim: usize = @intCast(ni);

        const num_gates: usize = if (is_2d) 5 else 4;
        // Tesseract 1D LSTM stores 4 separate WeightMatrix objects in order:
        // [0] CI (cell input g), [1] GI (input gate i), [2] GF (forget gate f), [3] GO (output gate o)
        // Each matrix is [H, in_dim + H + 1] where last column is bias.
        var gates: [5]?TessWeightMatrix = .{ null, null, null, null, null };
        defer for (&gates) |*g| if (g.*) |m| m.deinit(allocator);
        for (0..num_gates) |gi| {
            gates[gi] = try deserializeWeightMatrix(allocator, fp, is_training_ckpt);
            // Validate against the payload before trusting header sizes for allocation.
            const mat = gates[gi].?;
            if (mat.rows != hid or mat.cols != in_dim + hid + 1) return error.InvalidModel;
            if (info.int_input == null) info.int_input = mat.int_mode;
        }

        var lw = try rnn.LstmWeights.init(allocator, in_dim, hid);
        errdefer lw.deinit(allocator);
        @memset(lw.b_ih, 0.0);

        // Map Tesseract gate order [CI(0), GI(1), GF(2), GO(3)] -> PyTorch [i(0), f(1), g(2), o(3)]
        const src_for_dst = [4]usize{ 1, 2, 0, 3 };
        for (0..4) |dst_g| {
            const mat = gates[src_for_dst[dst_g]].?;
            for (0..hid) |h| {
                const dr = dst_g * hid + h;
                @memcpy(lw.w_ih[dr * in_dim .. (dr + 1) * in_dim], mat.data[h * mat.cols .. h * mat.cols + in_dim]);
                @memcpy(lw.w_hh[dr * hid .. (dr + 1) * hid], mat.data[h * mat.cols + in_dim .. h * mat.cols + in_dim + hid]);
                lw.b_hh[dr] = mat.data[h * mat.cols + in_dim + hid];
            }
        }

        try info.layers.ensureUnusedCapacity(allocator, 1);
        info.layers.appendAssumeCapacity(.{ .lstm = .{
            .name = try std.fmt.allocPrint(allocator, "L_{d}", .{info.layers.items.len}),
            .dir = .forward,
            .axis = .x,
            .summarize = summarize,
            .fwd = lw,
            .bwd = null,
            .dfwd = null,
            .dbwd = null,
        } });
    } else if (std.mem.eql(u8, type_name, "Tanh") or
        std.mem.eql(u8, type_name, "Logistic") or
        std.mem.eql(u8, type_name, "Relu") or
        std.mem.eql(u8, type_name, "Linear") or
        std.mem.eql(u8, type_name, "Softmax") or
        std.mem.eql(u8, type_name, "SoftmaxNoCTC"))
    {
        const mat = try deserializeWeightMatrix(allocator, fp, is_training_ckpt);
        if (info.int_input == null) info.int_input = mat.int_mode;
        defer mat.deinit(allocator);
        const out_c: usize = mat.rows;
        if (mat.cols < 2) return error.InvalidModel;
        const in_c = mat.cols - 1;

        if (info.pending_conv_kh > 0 and info.pending_conv_kw > 0) {
            const kh = info.pending_conv_kh;
            const kw = info.pending_conv_kw;
            info.pending_conv_kh = 0;
            info.pending_conv_kw = 0;
            if (in_c % (kh * kw) != 0) return error.InvalidModel;
            const conv_in_c = in_c / (kh * kw);
            const act: ops.Activation = if (std.mem.eql(u8, type_name, "Tanh"))
                .tanh
            else if (std.mem.eql(u8, type_name, "Relu"))
                .relu
            else if (std.mem.eql(u8, type_name, "Logistic"))
                .sigmoid
            else
                .linear;

            const weight = try allocator.alloc(f32, out_c * in_c);
            errdefer allocator.free(weight);
            const bias = try allocator.alloc(f32, out_c);
            errdefer allocator.free(bias);
            // Remap Tesseract Convolve patch order (dx outer, dy middle, ic inner) -> NCHW [oc, ic, dy, dx]
            for (0..out_c) |oc| {
                bias[oc] = mat.data[oc * mat.cols + in_c];
                for (0..kw) |dx| {
                    for (0..kh) |dy| {
                        for (0..conv_in_c) |ic| {
                            const tess_col = (dx * kh + dy) * conv_in_c + ic;
                            const dst_idx = ((oc * conv_in_c + ic) * kh + dy) * kw + dx;
                            weight[dst_idx] = mat.data[oc * mat.cols + tess_col];
                        }
                    }
                }
            }
            try info.layers.ensureUnusedCapacity(allocator, 1);
            info.layers.appendAssumeCapacity(.{ .conv2d = .{
                .name = try std.fmt.allocPrint(allocator, "C_{d}", .{info.layers.items.len}),
                .spec = .{ .in_c = conv_in_c, .out_c = out_c, .kh = kh, .kw = kw, .act = act },
                .transposed = false,
                .weight = weight,
                .bias = bias,
                .dweight = &.{},
                .dbias = &.{},
            } });
        } else {
            const weight = try allocator.alloc(f32, out_c * in_c);
            errdefer allocator.free(weight);
            const bias = try allocator.alloc(f32, out_c);
            errdefer allocator.free(bias);
            try splitWeightAndBias(mat, weight, bias);
            try info.layers.ensureUnusedCapacity(allocator, 1);
            info.layers.appendAssumeCapacity(.{ .linear = .{
                .name = try std.fmt.allocPrint(allocator, "O1c_{d}", .{info.layers.items.len}),
                .in_c = in_c,
                .out_c = out_c,
                .weight = weight,
                .bias = bias,
                .dweight = &.{},
                .dbias = &.{},
                .is_ctc_head = std.mem.startsWith(u8, type_name, "Softmax"),
            } });
        }
    } else if (std.mem.eql(u8, type_name, "Dropout")) {
        _ = try fp.readF32();
    } else {
        return error.UnsupportedLayer;
    }
}

const Mapping = @import("codec.zig").Mapping;

const hangul_base = 0xac00;
const hangul_count = 19 * 21 * 28;

fn hangulIndex(text: []const u8) ?u21 {
    if (text.len != 3 or text[0] & 0xf0 != 0xe0) return null;
    const cp = std.unicode.utf8Decode(text) catch return null;
    return if (cp >= hangul_base and cp < hangul_base + hangul_count) cp - hangul_base else null;
}

// Tesseract UnicharCompress encodes a Hangul syllable as independent
// leading, vowel and trailing classes. DefragmentCodeValues removes
// unused classes, so a constant offset cannot recover the trailing jamo.
// Infer each component from the model and verify the ordered, disjoint
// class ranges before allowing new combinations of observed components.
fn completeHangul(a: std.mem.Allocator, entries: *std.ArrayList(Mapping)) !void {
    var seen: std.StaticBitSet(hangul_count) = .empty;
    var leading: [19]u32 = @splat(0);
    var vowels: [21]u32 = @splat(0);
    var trailing: [28]u32 = @splat(0);
    for (entries.items) |entry| {
        const index = hangulIndex(entry.text) orelse continue;
        if (entry.ids.len != 3) return;
        seen.set(index);
        const slots = [_]*u32{ &leading[index / 588], &vowels[index / 28 % 21], &trailing[index % 28] };
        for (slots, entry.ids) |slot, id| {
            if (slot.* != 0 and slot.* != id) return;
            slot.* = id;
        }
    }
    if (seen.count() == 0) return;
    var first: u32 = 0;
    var last: u32 = 0;
    for (leading ++ vowels ++ trailing) |id| {
        if (id == 0) continue;
        if (first == 0) first = id else if (id != last + 1) return;
        last = id;
    }
    for (entries.items) |entry| {
        if (hangulIndex(entry.text) != null) continue;
        for (entry.ids) |id| if (id >= first and id <= last) return;
    }
    for (leading, 0..) |l, li| {
        if (l == 0) continue;
        for (vowels, 0..) |v, vi| {
            if (v == 0) continue;
            for (trailing, 0..) |t, ti| {
                const index = (li * 21 + vi) * 28 + ti;
                if (t == 0 or seen.isSet(index)) continue;
                const text = try a.alloc(u8, 3);
                _ = try std.unicode.utf8Encode(@intCast(hangul_base + index), text);
                try entries.append(a, .{ .text = text, .ids = try a.dupe(u32, &.{ l, v, t }) });
            }
        }
    }
}

/// Build an output-class Codec using `TESSDATA_LSTM_UNICHARSET` + optional `TESSDATA_LSTM_RECODER`
/// and normalize `null_char_` to class index `0` (swapping row `0` and row `null_char_` in the
/// output linear layer so CTC blank is universally index `0`!).
fn buildRecodedCodecAndSwapBlank(
    allocator: std.mem.Allocator,
    unichar_blob: []const u8,
    recoder_blob: ?[]const u8,
    num_outputs: usize,
    null_char: usize,
    last_linear: *Layer,
) !Codec {
    // Parse raw unicharset strings (entry 0 is NULL/space in Tesseract).
    var raw_uc = try Codec.parseTesseractUnicharset(allocator, unichar_blob);
    defer raw_uc.deinit(allocator);

    if (num_outputs == 0 or num_outputs > 65536 or null_char >= num_outputs) return error.InvalidCodec;
    var temp = std.heap.ArenaAllocator.init(allocator);
    defer temp.deinit();
    const a = temp.allocator();
    var entries: std.ArrayList(Mapping) = .empty;
    var reader = TFile{ .buf = recoder_blob orelse &.{} };
    const count = if (recoder_blob != null) try reader.readU32() else raw_uc.labels.len;
    // Older unicharsets can have one extra encoder entry for the null.
    if (count < raw_uc.labels.len or count > raw_uc.labels.len + 1) return error.InvalidCodec;
    for (0..count) |u| {
        const len = if (recoder_blob != null) blk: {
            _ = try reader.readU8(); // self_normalized
            break :blk try reader.readU32();
        } else 1;
        if (len == 0 or len > 9) return error.InvalidCodec;
        const ids = try a.alloc(u32, len);
        for (ids) |*id| {
            const code = if (recoder_blob != null) try reader.readI32() else @as(i32, @intCast(u));
            if (code < 0 or code >= num_outputs) return error.InvalidCodec;
            // Apply the same row permutation to every component, including
            // occurrences of Tesseract's class zero inside a longer token.
            id.* = if (code == null_char) 0 else if (code == 0) @intCast(null_char) else @intCast(code);
            if (id.* == 0 and len != 1) return error.InvalidCodec;
        }
        if (ids[0] == 0) continue;
        if (u >= raw_uc.labels.len) return error.InvalidCodec;
        const text: []const u8 = if (u == 0) " " else raw_uc.labels[u];
        if (text.len > 0) try entries.append(a, .{ .text = text, .ids = ids });
    }
    if (reader.pos != reader.buf.len) return error.InvalidCodec;
    if (recoder_blob != null) try completeHangul(a, &entries);
    const codec = try Codec.initFromMappings(allocator, entries.items, num_outputs, .nfc, .tesseract);
    errdefer codec.deinit(allocator);
    if (null_char != 0) {
        if (last_linear.* != .linear or last_linear.linear.out_c != num_outputs) return error.InvalidModel;
        const lin = &last_linear.linear;
        for (0..lin.in_c) |k| std.mem.swap(f32, &lin.weight[k], &lin.weight[null_char * lin.in_c + k]);
        std.mem.swap(f32, &lin.bias[0], &lin.bias[null_char]);
    }
    return codec;
}

/// Load a Tesseract 4/5 `.traineddata` model directly into a `zig-ocr` `Network`!
pub fn loadFromBytes(allocator: std.mem.Allocator, bytes: []const u8) !Network {
    const archive = try Archive.parse(bytes);
    const lstm_blob = archive.getComponent(.lstm) orelse return error.InvalidModel;
    const unichar_blob = archive.getComponent(.lstm_unicharset) orelse archive.getComponent(.unicharset) orelse return error.InvalidModel;

    var info = TessInfo{};
    errdefer info.deinit(allocator);
    var fp = TFile{ .buf = lstm_blob };
    try deserializeTessNetwork(allocator, &fp, &info);

    // Read trailing LSTMRecognizer metadata:
    // network_str_, training_flags_, training_iteration_, sample_iteration_, null_char_, ...
    const raw_spec = try fp.readString(allocator);
    defer allocator.free(raw_spec);

    _ = try fp.readI32(); // training_flags_
    _ = try fp.readI32(); // training_iteration_
    _ = try fp.readI32(); // sample_iteration_
    const null_char_i32 = try fp.readI32();

    var num_outputs: usize = 0;
    if (info.layers.items.len > 0 and info.layers.items[info.layers.items.len - 1] == .linear) {
        num_outputs = info.layers.items[info.layers.items.len - 1].linear.out_c;
    }
    const vgsl_spec = if (num_outputs > 0) blk: {
        if (std.mem.lastIndexOf(u8, raw_spec, "O1c")) |pos| {
            break :blk try std.fmt.allocPrint(allocator, "{s}O1c{d}]", .{ raw_spec[0..pos], num_outputs });
        }
        break :blk try allocator.dupe(u8, raw_spec);
    } else try allocator.dupe(u8, raw_spec);
    errdefer allocator.free(vgsl_spec);
    if (null_char_i32 < 0 or null_char_i32 >= num_outputs) return error.InvalidCodec;
    const null_char: usize = @intCast(null_char_i32);
    const last_ptr = &info.layers.items[info.layers.items.len - 1];
    const codec = try buildRecodedCodecAndSwapBlank(
        allocator,
        unichar_blob,
        archive.getComponent(.lstm_recoder),
        num_outputs,
        null_char,
        last_ptr,
    );

    errdefer codec.deinit(allocator);
    const layers_slice = try info.layers.toOwnedSlice(allocator);
    // Sync layer names with vgsl.parse() so `ocr models convert` -> `.safetensors` reloads every tensor identically!
    if (@import("vgsl.zig").parse(allocator, vgsl_spec)) |parsed_vgsl| {
        defer parsed_vgsl.deinit(allocator);
        if (parsed_vgsl.layers.len == layers_slice.len) {
            for (layers_slice, parsed_vgsl.layers) |*l, spec_l| {
                const new_name: []const u8 = switch (spec_l) {
                    .conv2d => |v| v.name,
                    .maxpool => |v| v.name,
                    .groupnorm => |v| v.name,
                    .dropout => |v| v.name,
                    .reshape => |v| v.name,
                    .lstm => |v| v.name,
                    .output => |v| v.name,
                };
                const dup = allocator.dupe(u8, new_name) catch continue;
                switch (l.*) {
                    .conv2d => |*v| {
                        allocator.free(v.name);
                        v.name = dup;
                    },
                    .maxpool => |*v| {
                        allocator.free(v.name);
                        v.name = dup;
                    },
                    .groupnorm => |*v| {
                        allocator.free(v.name);
                        v.name = dup;
                    },
                    .dropout => |*v| {
                        allocator.free(v.name);
                        v.name = dup;
                    },
                    .reshape => |*v| {
                        allocator.free(v.name);
                        v.name = dup;
                    },
                    .lstm => |*v| {
                        allocator.free(v.name);
                        v.name = dup;
                    },
                    .linear => |*v| {
                        allocator.free(v.name);
                        v.name = dup;
                    },
                }
            }
        }
    } else |_| {}

    var net = Network{
        .vgsl_spec = vgsl_spec,
        .input_height = info.input_height,
        .input_width = 0,
        .input_channels = info.input_channels,
        .seg_type = .bbox,
        .one_channel_mode = 'L',
        .codec = codec,
        .layers = layers_slice,
    };
    net.setTesseractInput();
    net.tesseract_int_input = info.int_input orelse false;
    return net;
}

test "traineddata Archive parser extracts TESSDATA_LSTM and TESSDATA_LSTM_UNICHARSET cleanly" {
    const a = std.testing.allocator;
    // Build a synthetic 24-entry TessdataManager archive with unicharset + version.
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    const header_size: usize = 4 + 24 * 8;
    const unichar = "3\nNULL 0 Common 0\nA 1 Latin 1\nB 1 Latin 2\n";
    const ver = "5.5.0";

    var tmp4: [4]u8 = undefined;
    std.mem.writeInt(i32, &tmp4, 24, .little);
    try buf.appendSlice(a, &tmp4);
    for (0..24) |i| {
        var off: i64 = -1;
        if (i == 21) off = @intCast(header_size);
        if (i == 23) off = @intCast(header_size + unichar.len);
        var tmp8: [8]u8 = undefined;
        std.mem.writeInt(i64, &tmp8, off, .little);
        try buf.appendSlice(a, &tmp8);
    }
    try buf.appendSlice(a, unichar);
    try buf.appendSlice(a, ver);

    const arch = try Archive.parse(buf.items);
    try std.testing.expectEqualStrings(ver, arch.getComponent(.version).?);
    const uc = try Codec.parseTesseractUnicharset(a, arch.getComponent(.lstm_unicharset).?);
    defer uc.deinit(a);
    try std.testing.expectEqual(@as(usize, 3), uc.numClasses());
    try std.testing.expectEqualStrings("A", uc.labels[1]);
    try std.testing.expectEqualStrings("B", uc.labels[2]);
}

test "Tesseract permutes class zero throughout codes and swaps the entire blank row" {
    const a = std.testing.allocator;
    var w = [_]f32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    var bias = [_]f32{ 10, 11, 12, 13 };
    var layer: Layer = .{ .linear = .{ .name = &.{}, .in_c = 2, .out_c = 4, .weight = &w, .bias = &bias, .dweight = &.{}, .dbias = &.{}, .is_ctc_head = true } };
    const c = try buildRecodedCodecAndSwapBlank(a, "4\nNULL 0\nA 1\nB 1\nC 1\n", &.{
        4, 0, 0, 0,
        1, 1, 0, 0,
        0, 0, 0, 0,
        0, 1, 1, 0,
        0, 0, 1, 0,
        0, 0, 1, 2,
        0, 0, 0, 1,
        0, 0, 0, 0,
        0, 0, 0, 1,
        2, 0, 0, 0,
        0, 0, 0, 0,
        2, 0, 0, 0,
    }, 4, 3, &layer);
    defer c.deinit(a);
    try std.testing.expectEqualSlices(f32, &.{ 6, 7, 2, 3, 4, 5, 0, 1 }, &w);
    try std.testing.expectEqualSlices(f32, &.{ 13, 11, 12, 10 }, &bias);
    const ids = try c.encode(a, " BAC");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 3, 1, 3, 1, 3, 2 }, ids);
    // Taking the longer local match B would strand class 2.
    const text = try c.decode(a, ids, .nfc);
    defer a.free(text);
    try std.testing.expectEqualStrings(" BAC", text);
}

test "Tesseract recoder rejects incomplete, invalid, oversized and blank-containing codes" {
    const a = std.testing.allocator;
    var layer: Layer = undefined;
    const uc = "1\nNULL 0\n";
    try std.testing.expectError(error.InvalidModel, buildRecodedCodecAndSwapBlank(a, uc, &.{ 1, 0, 0, 0, 1, 2, 0, 0, 0, 1, 0, 0, 0 }, 3, 0, &layer));
    for ([_]u8{ 0, 3, 255 }) |bad| {
        try std.testing.expectError(error.InvalidCodec, buildRecodedCodecAndSwapBlank(a, uc, &.{ 1, 0, 0, 0, 1, 2, 0, 0, 0, 1, 0, 0, 0, bad, 0, 0, 0 }, 3, 0, &layer));
    }
    for ([_]u8{ 0, 10 }) |bad| try std.testing.expectError(error.InvalidCodec, buildRecodedCodecAndSwapBlank(a, uc, &.{ 1, 0, 0, 0, 1, bad, 0, 0, 0 }, 3, 0, &layer));
}

test "weight precision and optimizer flags preserve the next matrix boundary" {
    const a = std.testing.allocator;
    const shape = "\x01\x00\x00\x00\x01\x00\x00\x00";
    const single = shape ++ "\x00\x00\x00\x00\x00\x00\x80\x3f";
    const double = shape ++ "\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xf0\x3f";
    var fp = TFile{ .buf = "\x80" ++ double ++ double ++
        "\x84" ++ double ++ double ++ double ++
        "\x00" ++ single ++ single ++ single ++ "\xaa" };
    for (0..3) |_| {
        const mat = try deserializeWeightMatrix(a, &fp, true);
        defer mat.deinit(a);
        try std.testing.expectEqualSlices(f32, &.{1}, mat.data);
    }
    try std.testing.expectEqual(@as(u8, 0xaa), try fp.readU8());
}

test "integer weight scales distinguish legacy normalized floats from serialized doubles" {
    const a = std.testing.allocator;
    const matrix = "\x01\x00\x00\x00\x02\x00\x00\x00\x00\xff\x02";
    const modern = "\x81" ++ matrix ++ "\x02\x00\x00\x00" ++
        "\x00\x00\x00\x00\x00\x00\xe0\x3f\x00\x00\x00\x00\x00\x00\x00\x00";
    const legacy = "\x01" ++ matrix ++ "\x01\x00\x00\x00\x00\x00\x00\x3f";
    var fp = TFile{ .buf = modern ++ legacy };
    for ([_]f32{ 0.5, 63.5 }) |scale| {
        const mat = try deserializeWeightMatrix(a, &fp, false);
        defer mat.deinit(a);
        try std.testing.expectEqualSlices(f32, &.{ -scale, 2 * scale }, mat.data);
    }
    try std.testing.expectEqual(fp.buf.len, fp.pos);
}

test "truncated matrices and scale vectors fail before allocation" {
    const shape = "\x01\x00\x00\x00\x01\x00\x00\x00";
    const empty = "\x00\x00\x00\x00\x00\x00\x00\x00";
    const a = std.testing.failing_allocator;
    var fp = TFile{ .buf = "\x80" ++ shape ++ empty };
    try std.testing.expectError(error.InvalidModel, deserializeWeightMatrix(a, &fp, false));
    fp = .{ .buf = "\x81" ++ shape ++ "\x00\x01\x01\x00\x00\x00" };
    try std.testing.expectError(error.InvalidModel, deserializeWeightMatrix(a, &fp, false));
}

const TestLayer = struct {
    const zero = "\x00\x00\x00\x00";
    const one = "\x01\x00\x00\x00";
    const header = "\x00\x00" ++ zero ++ one ++ one ++ zero ++ zero;
    // One LSTM unit, one input, one recurrent weight and one bias per gate.
    const gate = "\x00" ++ one ++ "\x03\x00\x00\x00" ++ zero ++ zero ++ zero ++ zero;
    const lstm = "\x0e" ++ header ++ zero ++ gate ++ gate ++ gate ++ gate;
    const head = "\x16" ++ header ++ "\x00" ++ one ++ "\x02\x00\x00\x00" ++ zero ++ zero ++ zero;
};

test "Tesseract validates recurrent and convolution dimensions before allocating output weights" {
    var storage: [1024]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&storage);
    const a = fba.allocator();
    var info: TessInfo = .{};
    defer info.deinit(a);
    var blob = TestLayer.lstm.*;
    std.mem.writeInt(i32, blob[11..15], 1024, .little);
    var fp = TFile{ .buf = &blob };
    try std.testing.expectError(error.InvalidModel, deserializeTessNetwork(a, &fp, &info));
    info.pending_conv_kh = 3;
    info.pending_conv_kw = 3;
    fp = .{ .buf = TestLayer.head };
    try std.testing.expectError(error.InvalidModel, deserializeTessNetwork(a, &fp, &info));
}

test "Tesseract layer import releases partial weight and name allocations" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
        fn run(a: std.mem.Allocator) !void {
            var info: TessInfo = .{};
            defer info.deinit(a);
            var fp = TFile{ .buf = TestLayer.lstm ++ TestLayer.head ++ TestLayer.head };
            try deserializeTessNetwork(a, &fp, &info);
            info.pending_conv_kh = 1;
            info.pending_conv_kw = 1;
            try deserializeTessNetwork(a, &fp, &info);
            try deserializeTessNetwork(a, &fp, &info);
            try std.testing.expectEqual(fp.buf.len, fp.pos);
        }
    }.run, .{});
}

test "compressed Hangul recombines only components present in the recoder" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const tmp = arena.allocator();
    var entries: std.ArrayList(Mapping) = .empty;
    // Two initials, two vowels, and the nonadjacent finals empty and rieul.
    try entries.appendSlice(tmp, &.{
        .{ .text = "가", .ids = &.{ 1, 3, 5 } },
        .{ .text = "널", .ids = &.{ 2, 4, 6 } },
        .{ .text = "abc", .ids = &.{7} },
    });
    try completeHangul(tmp, &entries);
    try std.testing.expectEqual(9, entries.items.len);
    const codec = try Codec.initFromMappings(a, entries.items, 8, .nfc, .tesseract);
    defer codec.deinit(a);
    const ids = try codec.encode(a, "걸나각");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 4, 6, 2, 3, 5 }, ids);
    const text = try codec.decode(a, ids, .nfc);
    defer a.free(text);
    try std.testing.expectEqualStrings("걸나", text);
}

test "shared or inconsistent Hangul classes leave the explicit vocabulary intact" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const tmp = arena.allocator();
    for ([_]Mapping{
        .{ .text = "가", .ids = &.{ 1, 3, 7 } },
        .{ .text = "x", .ids = &.{5} },
        .{ .text = "거", .ids = &.{ 2, 4, 5 } },
        .{ .text = "나", .ids = &.{7} },
    }) |extra| {
        var entries: std.ArrayList(Mapping) = .empty;
        try entries.appendSlice(tmp, &.{
            .{ .text = "가", .ids = &.{ 1, 3, 5 } },
            .{ .text = "널", .ids = &.{ 2, 4, 6 } },
            extra,
        });
        try completeHangul(tmp, &entries);
        try std.testing.expectEqual(3, entries.items.len);
    }
}
