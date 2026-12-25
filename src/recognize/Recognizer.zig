//! Unified thread-safe OCR & HTR Recognizer supporting:
//! - Single-line HTR (`mode = .line`) & full-page multi-mode OCR (`column`/`block`/`sparse`/`auto`/`multi`)
//! - Multi-model recognition (e.g. German + Fraktur `deu.traineddata` + `deu_latf.traineddata`)
//! - Exact word bounding-box projection from CTC character spans onto page pixel coordinates
//! - Kraken (`CenterNormalizer` + `Pad(16)` + `max - x` invert) AND Tesseract (`[-1, +1]`) input transforms
const std = @import("std");
const Image = @import("../image/Image.zig");
const Tensor = @import("../tensor/Tensor.zig").Tensor;
const binarize = @import("../preprocess/binarize.zig");
const dewarp = @import("../preprocess/dewarp.zig");
const card_strip = @import("../preprocess/card_strip.zig");
const seg_types = @import("../segment/types.zig");
const pageseg = @import("../segment/pageseg.zig");
const blla = @import("../segment/blla.zig");
const Network = @import("../model/Network.zig").Network;
const ctc = @import("ctc.zig");
const postprocess = @import("postprocess.zig");
const unicode = @import("../unicode.zig");

pub const PreprocessPreset = enum(u8) {
    none = 0,
    card_strip = 1,
    nlbin = 2,
    sauvola = 3,
};

pub const ReadOptions = struct {
    mode: seg_types.PageSegMode = .line,
    preprocess: PreprocessPreset = .none,
    target_height: u32 = 120,
    clean_form_name: bool = false,
    beam_width: u32 = 1,
    lexicon: ?*const ctc.Lexicon = null,
    norm_form: unicode.Form = .nfc,
    seg_model: ?*const Network = null,
};

pub const LineReading = struct {
    line_idx: u32,
    bbox: seg_types.BBox,
    text: []u8,
    raw_text: []u8,
    confidence: u8,
    entropy: f32,
    words: []seg_types.WordBox,

    pub fn deinit(self: LineReading, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        allocator.free(self.raw_text);
        for (self.words) |w| w.deinit(allocator);
        allocator.free(self.words);
    }
};

pub const PageReading = struct {
    width: u32,
    height: u32,
    text: []u8,
    raw_text: []u8,
    confidence: u8,
    entropy: f32,
    lines: []LineReading,
    rejected_sliver: bool = false,

    pub fn deinit(self: PageReading, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        allocator.free(self.raw_text);
        for (self.lines) |l| l.deinit(allocator);
        allocator.free(self.lines);
    }
};

/// Prepare a cropped line image as a `[1, C, H, W]` tensor matching the network's exact training transform.
pub fn lineToInputTensor(allocator: std.mem.Allocator, net: *const Network, line_img: Image.GrayImage) !Tensor {
    var work = if (net.one_channel_mode == '1')
        try binarize.nlbin(allocator, line_img, .{})
    else
        try line_img.clone(allocator);
    defer work.deinit(allocator);

    const legacy_1d = (net.input_height == 1 and net.input_channels > 3);
    const target_h: u32 = @intCast(if (legacy_1d) net.input_channels else if (net.input_height > 0) net.input_height else 48);

    // Resize / CenterNormalizer
    var scaled = if (net.seg_type == .bbox and net.norm_mode == .kraken_invert and work.height != target_h)
        try dewarp.centerNormalize(allocator, work, target_h)
    else blk: {
        const ratio = @as(f64, @floatFromInt(target_h)) / @as(f64, @floatFromInt(@max(1, work.height)));
        const new_w: u32 = @max(8, @as(u32, @intFromFloat(@round(@as(f64, @floatFromInt(work.width)) * ratio))));
        break :blk try work.resizeLanczos3(allocator, new_w, target_h);
    };
    defer scaled.deinit(allocator);

    // Horizontal padding (Kraken default 16px white fill=255)
    const pad_px: u32 = @intCast(net.pad);
    const padded = if (pad_px > 0)
        try scaled.pad(allocator, pad_px, 0, pad_px, 0, 255)
    else
        try scaled.clone(allocator);
    defer padded.deinit(allocator);

    const w: usize = padded.width;
    const h: usize = padded.height;

    if (legacy_1d) {
        // Legacy Kraken [1, C=H, H=1, W] format: channel axis carries vertical pixel rows!
        const t = try Tensor.init(allocator, .{ .n = 1, .c = h, .h = 1, .w = w });
        const norm = try padded.toFloatNormalized(allocator, net.norm_mode == .kraken_invert);
        defer allocator.free(norm);
        @memcpy(t.data, norm);
        return t;
    }

    var t = try Tensor.init(allocator, .{ .n = 1, .c = 1, .h = h, .w = w });
    switch (net.norm_mode) {
        .kraken_invert => {
            const norm = try padded.toFloatNormalized(allocator, true);
            defer allocator.free(norm);
            @memcpy(t.data, norm);
        },
        .tesseract_signed => {
            for (padded.pixels, 0..) |px, i| {
                // Tesseract NetworkIO::FromPix: white=255 -> +1.0, black=0 -> -1.0 (or inverted).
                t.data[i] = (@as(f32, @floatFromInt(px)) / 127.5) - 1.0;
            }
        },
    }
    return t;
}

/// Recognize one cropped text line with one or more models (picking the highest-confidence
/// reading when multiple models such as German + Fraktur are supplied!).
pub fn recognizeLine(
    allocator: std.mem.Allocator,
    models: []const *const Network,
    line_img: Image.GrayImage,
    bbox: seg_types.BBox,
    line_idx: u32,
    opts: ReadOptions,
) !LineReading {
    if (models.len == 0) return error.InvalidArgument;

    var best_dec: ?ctc.DecodedSequence = null;
    var best_seq_len: usize = 1;
    var best_codec_idx: usize = 0;
    errdefer if (best_dec) |d| d.deinit(allocator);

    for (models, 0..) |net, mi| {
        const input = try lineToInputTensor(allocator, net, line_img);
        defer input.deinit(allocator);

        const fwd = try net.forward(allocator, input, null);
        defer fwd.logits.deinit(allocator);

        const C = fwd.logits.shape.c;
        const T = fwd.logits.shape.w;
        const dec = try ctc.decode(allocator, fwd.logits.data, C, T, net.codec, .{
            .beam_width = opts.beam_width,
            .lexicon = opts.lexicon,
            .norm_form = opts.norm_form,
        });

        if (best_dec == null or dec.confidence > best_dec.?.confidence or
            (dec.confidence == best_dec.?.confidence and dec.entropy < best_dec.?.entropy))
        {
            if (best_dec) |old| old.deinit(allocator);
            best_dec = dec;
            best_seq_len = T;
            best_codec_idx = mi;
        } else {
            dec.deinit(allocator);
        }
    }

    const dec = best_dec.?;
    defer dec.deinit(allocator);

    const raw_text = try allocator.dupe(u8, dec.text);
    errdefer allocator.free(raw_text);
    const clean_text = if (opts.clean_form_name)
        try postprocess.cleanFormNameReading(allocator, raw_text)
    else
        try postprocess.normalizeWhitespace(allocator, raw_text);
    errdefer allocator.free(clean_text);

    // Project CTC character cut spans back into exact page WordBox pixel rectangles!
    const words = try projectWordBoxes(allocator, dec.spans, best_seq_len, models[best_codec_idx].codec, bbox, line_idx);

    return .{
        .line_idx = line_idx,
        .bbox = bbox,
        .text = clean_text,
        .raw_text = raw_text,
        .confidence = dec.confidence,
        .entropy = dec.entropy,
        .words = words,
    };
}

/// Project CTC character timestep spans `[start_t, end_t]` onto pixel bounding boxes
/// grouped by whitespace into Tesseract-compatible `WordBox` entries!
fn projectWordBoxes(
    allocator: std.mem.Allocator,
    spans: []const ctc.CharSpan,
    seq_len: usize,
    codec: @import("../model/codec.zig").Codec,
    line_bbox: seg_types.BBox,
    line_idx: u32,
) ![]seg_types.WordBox {
    var words: std.ArrayList(seg_types.WordBox) = .empty;
    errdefer {
        for (words.items) |w| w.deinit(allocator);
        words.deinit(allocator);
    }
    if (spans.len == 0 or seq_len == 0) return try words.toOwnedSlice(allocator);

    var cur_text: std.ArrayList(u8) = .empty;
    defer cur_text.deinit(allocator);
    var w_start_t: u32 = 0;
    var w_end_t: u32 = 0;
    var p_sum: f64 = 0.0;
    var p_cnt: usize = 0;

    const flush = struct {
        fn run(
            a: std.mem.Allocator,
            out: *std.ArrayList(seg_types.WordBox),
            buf: *std.ArrayList(u8),
            st: u32,
            et: u32,
            ps: f64,
            pc: usize,
            total_t: usize,
            lb: seg_types.BBox,
            lidx: u32,
        ) !void {
            if (buf.items.len == 0 or pc == 0) return;
            const norm = try unicode.normalize(a, buf.items, .nfc);
            const sx: u32 = lb.x + @as(u32, @intFromFloat(@as(f64, @floatFromInt(st)) / @as(f64, @floatFromInt(total_t)) * @as(f64, @floatFromInt(lb.w))));
            const ex: u32 = lb.x + @as(u32, @intFromFloat(@as(f64, @floatFromInt(et + 1)) / @as(f64, @floatFromInt(total_t)) * @as(f64, @floatFromInt(lb.w))));
            const conf: u8 = @intFromFloat(std.math.clamp(@round((ps / @as(f64, @floatFromInt(pc))) * 100.0), 0.0, 100.0));
            try out.append(a, .{
                .text = norm,
                .conf = conf,
                .bbox = .{ .x = sx, .y = lb.y, .w = @max(1, if (ex > sx) ex - sx else 1), .h = lb.h },
                .line_idx = lidx,
            });
            buf.clearRetainingCapacity();
        }
    }.run;

    for (spans) |sp| {
        const lbl = if (sp.label < codec.labels.len) codec.labels[sp.label] else "";
        const is_ws = lbl.len == 0 or std.mem.eql(u8, lbl, " ") or std.mem.eql(u8, lbl, "\t");
        if (is_ws) {
            try flush(allocator, &words, &cur_text, w_start_t, w_end_t, p_sum, p_cnt, seq_len, line_bbox, line_idx);
            p_sum = 0.0;
            p_cnt = 0;
            continue;
        }
        if (cur_text.items.len == 0) w_start_t = sp.start_t;
        w_end_t = sp.end_t;
        try cur_text.appendSlice(allocator, lbl);
        p_sum += sp.prob;
        p_cnt += 1;
    }
    try flush(allocator, &words, &cur_text, w_start_t, w_end_t, p_sum, p_cnt, seq_len, line_bbox, line_idx);

    return try words.toOwnedSlice(allocator);
}

/// Full end-to-end recognition of a single strip or full page image.
pub fn recognizeImage(
    allocator: std.mem.Allocator,
    models: []const *const Network,
    src_img: Image.GrayImage,
    opts: ReadOptions,
) !PageReading {
    // 1. Optional preprocessing stage.
    var work: Image.GrayImage = undefined;
    switch (opts.preprocess) {
        .none => work = try src_img.clone(allocator),
        .card_strip => {
            const cleaned = try card_strip.cleanCardStrip(allocator, src_img, .{ .target_height = opts.target_height });
            if (!cleaned.ok or cleaned.image == null) {
                return .{
                    .width = src_img.width,
                    .height = src_img.height,
                    .text = try allocator.dupe(u8, ""),
                    .raw_text = try allocator.dupe(u8, ""),
                    .confidence = 0,
                    .entropy = 1.0,
                    .lines = try allocator.alloc(LineReading, 0),
                    .rejected_sliver = cleaned.reason == .sliver,
                };
            }
            work = cleaned.image.?;
        },
        .nlbin => work = try binarize.nlbin(allocator, src_img, .{}),
        .sauvola => work = try binarize.sauvola(allocator, src_img, .{}),
    }
    defer work.deinit(allocator);

    // 2. Segment page into ordered text lines (or single-line direct pass).
    const seg = if (opts.seg_model) |smod|
        try blla.segmentWithModel(allocator, smod, work, 0.3)
    else
        try pageseg.segment(allocator, work, .{ .mode = opts.mode });
    defer seg.deinit(allocator);

    var line_readings: std.ArrayList(LineReading) = .empty;
    errdefer {
        for (line_readings.items) |l| l.deinit(allocator);
        line_readings.deinit(allocator);
    }

    var full_text: std.ArrayList(u8) = .empty;
    defer full_text.deinit(allocator);
    var full_raw: std.ArrayList(u8) = .empty;
    defer full_raw.deinit(allocator);

    var conf_sum: f64 = 0.0;
    var ent_sum: f64 = 0.0;
    var non_empty: usize = 0;

    for (seg.lines, 0..) |line, idx| {
        var cropped = if (line.baseline) |bl|
            try dewarp.dewarpBaseline(allocator, work, bl, @as(f32, @floatFromInt(line.bbox.h)) * 0.72, @as(f32, @floatFromInt(line.bbox.h)) * 0.28, opts.target_height)
        else
            try work.crop(allocator, line.bbox.x, line.bbox.y, line.bbox.w, line.bbox.h);
        defer cropped.deinit(allocator);

        const lr = try recognizeLine(allocator, models, cropped, line.bbox, @intCast(idx), opts);
        if (lr.text.len > 0) {
            if (full_text.items.len > 0) try full_text.append(allocator, '\n');
            try full_text.appendSlice(allocator, lr.text);
            if (full_raw.items.len > 0) try full_raw.append(allocator, '\n');
            try full_raw.appendSlice(allocator, lr.raw_text);
            conf_sum += @floatFromInt(lr.confidence);
            ent_sum += lr.entropy;
            non_empty += 1;
        }
        try line_readings.append(allocator, lr);
    }

    const avg_conf: u8 = if (non_empty > 0)
        @intFromFloat(std.math.clamp(@round(conf_sum / @as(f64, @floatFromInt(non_empty))), 0.0, 100.0))
    else
        0;
    const avg_ent: f32 = if (non_empty > 0) @floatCast(ent_sum / @as(f64, @floatFromInt(non_empty))) else 1.0;

    return .{
        .width = work.width,
        .height = work.height,
        .text = try full_text.toOwnedSlice(allocator),
        .raw_text = try full_raw.toOwnedSlice(allocator),
        .confidence = avg_conf,
        .entropy = avg_ent,
        .lines = try line_readings.toOwnedSlice(allocator),
    };
}
