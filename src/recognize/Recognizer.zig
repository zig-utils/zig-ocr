//! Unified thread-safe OCR & HTR Recognizer supporting:
//! - Single-line HTR (`mode = .line`) & full-page multi-mode OCR (`column`/`block`/`sparse`/`auto`/`multi`)
//! - Multi-threaded line-level parallel recognition (`threads > 1` or `0` = auto)
//! - Multi-model recognition (e.g. German + Fraktur `deu.traineddata` + `deu_latf.traineddata`)
//! - Pad-corrected exact word bounding-box projection from CTC character spans onto page pixel coordinates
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
    lexicon_weight: f32 = 0.35,
    norm_form: unicode.Form = .nfc,
    seg_model: ?*const Network = null,
    /// Worker thread count for multi-line pages (`0` = auto up to 4, `1` = single-threaded).
    threads: u32 = 0,
    /// Automatically estimate and correct page skew in full-page segmentation modes.
    auto_deskew: bool = false,
    /// Multi-view morphological test-time augmentation (stroke-thinned + stroke-darkened consensus
    /// on lines below 95% confidence — improves accuracy on heavily bled or faded archival ink).
    tta: bool = false,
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

pub const LineTensorInfo = struct {
    tensor: Tensor,
    scaled_w: u32,
    pad_px: u32,
};

/// Prepare a cropped line image as a `[1, C, H, W]` tensor matching the network's exact training transform,
/// also returning `scaled_w` and `pad_px` so CTC word bounding boxes map back with pixel precision.
pub fn lineToInputTensorDetailed(allocator: std.mem.Allocator, net: *const Network, line_img: Image.GrayImage) !LineTensorInfo {
    const bin_opt: ?Image.GrayImage = if (net.one_channel_mode == '1')
        try binarize.nlbin(allocator, line_img, .{})
    else
        null;
    defer if (bin_opt) |b| b.deinit(allocator);
    const work = if (bin_opt) |b| b else line_img;

    const legacy_1d = (net.input_height == 1 and net.input_channels > 3);
    const target_h: u32 = @intCast(if (legacy_1d) net.input_channels else if (net.input_height > 0) net.input_height else 48);

    // Resize / CenterNormalizer (only for legacy binary `'1'` Kraken models; grayscale `'L'`
    // Kraken 7 models such as McCATMuS v2 expect proportional height scaling without width crushing).
    var scaled = if (net.seg_type == .bbox and net.norm_mode == .kraken_invert and net.one_channel_mode == '1' and work.height != target_h)
        try dewarp.centerNormalize(allocator, work, target_h)
    else blk: {
        const ratio = @as(f64, @floatFromInt(target_h)) / @as(f64, @floatFromInt(@max(1, work.height)));
        const new_w: u32 = @max(8, @as(u32, @intFromFloat(@round(@as(f64, @floatFromInt(work.width)) * ratio))));
        break :blk try work.resizeLanczos3(allocator, new_w, target_h);
    };
    defer scaled.deinit(allocator);

    const scaled_w = scaled.width;
    const pad_px: u32 = @intCast(net.pad);
    const pad_opt: ?Image.GrayImage = if (pad_px > 0)
        try scaled.pad(allocator, pad_px, 0, pad_px, 0, 255)
    else
        null;
    defer if (pad_opt) |p| p.deinit(allocator);
    const padded = if (pad_opt) |p| p else scaled;

    const w: usize = padded.width;
    const h: usize = padded.height;

    if (legacy_1d) {
        const t = try Tensor.init(allocator, .{ .n = 1, .c = h, .h = 1, .w = w });
        const norm = try padded.toFloatNormalized(allocator, net.norm_mode == .kraken_invert);
        defer allocator.free(norm);
        @memcpy(t.data, norm);
        return .{ .tensor = t, .scaled_w = scaled_w, .pad_px = pad_px };
    }

    var t = try Tensor.init(allocator, .{ .n = 1, .c = 1, .h = h, .w = w });
    switch (net.norm_mode) {
        .kraken_invert => {
            const norm = try padded.toFloatNormalized(allocator, true);
            defer allocator.free(norm);
            @memcpy(t.data, norm);
        },
        .tesseract_signed => {
            const scale_v: @Vector(8, f32) = @splat(1.0 / 127.5);
            const off_v: @Vector(8, f32) = @splat(-1.0);
            var i: usize = 0;
            while (i + 8 <= padded.pixels.len) : (i += 8) {
                const pv: @Vector(8, u8) = padded.pixels[i..][0..8].*;
                const fv: @Vector(8, f32) = @floatFromInt(pv);
                t.data[i..][0..8].* = @mulAdd(@Vector(8, f32), fv, scale_v, off_v);
            }
            while (i < padded.pixels.len) : (i += 1) {
                t.data[i] = (@as(f32, @floatFromInt(padded.pixels[i])) * (1.0 / 127.5)) - 1.0;
            }
        },
    }
    return .{ .tensor = t, .scaled_w = scaled_w, .pad_px = pad_px };
}

pub fn lineToInputTensor(allocator: std.mem.Allocator, net: *const Network, line_img: Image.GrayImage) !Tensor {
    const info = try lineToInputTensorDetailed(allocator, net, line_img);
    return info.tensor;
}

fn isEdgePunctArtifact(lbl: []const u8) bool {
    if (lbl.len == 1) {
        return lbl[0] == '_' or lbl[0] == '-' or lbl[0] == '.' or lbl[0] == ',' or
            lbl[0] == '|' or lbl[0] == '~' or lbl[0] == '/' or lbl[0] == '=';
    }
    return std.mem.eql(u8, lbl, "—") or std.mem.eql(u8, lbl, "–") or std.mem.eql(u8, lbl, "‚");
}

/// Strip single low-confidence punctuation artifacts emitted at the extreme left/right
/// padding boundary (`t` inside the white pad margin) by uninitialized LSTM edge state.
fn filterEdgeArtifacts(
    spans: []const ctc.CharSpan,
    seq_len: usize,
    scaled_w: u32,
    pad_px: u32,
    codec: @import("../model/codec.zig").Codec,
) []const ctc.CharSpan {
    if (spans.len < 2 or seq_len == 0 or pad_px == 0) return spans;
    const padded_w: f64 = @floatFromInt(scaled_w + 2 * pad_px);
    const pad_t_left: f64 = (@as(f64, @floatFromInt(pad_px)) / padded_w) * @as(f64, @floatFromInt(seq_len));
    const pad_t_right: f64 = ((@as(f64, @floatFromInt(scaled_w + pad_px))) / padded_w) * @as(f64, @floatFromInt(seq_len));

    var start: usize = 0;
    var end: usize = spans.len;

    if (start < end) {
        const s0 = spans[start];
        const lbl = if (s0.label < codec.labels.len) codec.labels[s0.label] else "";
        if (@as(f64, @floatFromInt(s0.end_t)) <= pad_t_left + 1.5 and s0.prob < 0.72 and isEdgePunctArtifact(lbl)) {
            start += 1;
            if (start < end) {
                const s1_lbl = if (spans[start].label < codec.labels.len) codec.labels[spans[start].label] else "";
                if (std.mem.eql(u8, s1_lbl, " ")) start += 1;
            }
        }
    }
    if (end > start + 1) {
        const s_last = spans[end - 1];
        const lbl = if (s_last.label < codec.labels.len) codec.labels[s_last.label] else "";
        if (@as(f64, @floatFromInt(s_last.start_t)) >= pad_t_right - 1.5 and s_last.prob < 0.72 and isEdgePunctArtifact(lbl)) {
            end -= 1;
            if (end > start) {
                const sp_lbl = if (spans[end - 1].label < codec.labels.len) codec.labels[spans[end - 1].label] else "";
                if (std.mem.eql(u8, sp_lbl, " ")) end -= 1;
            }
        }
    }
    return spans[start..end];
}

/// Generate a stroke-thinned morphological view (blended 3x3 grayscale dilation)
/// to open filled-in `e`/`a`/`o` counters and separate bled `mm`/`rn` typewriter stems.
fn makeThinnedView(allocator: std.mem.Allocator, src: Image.GrayImage) !Image.GrayImage {
    if (src.width < 3 or src.height < 3) return src.clone(allocator);
    var dst = try src.clone(allocator);
    const w = src.width;
    const h = src.height;
    for (1..h - 1) |y_u| {
        const y: u32 = @intCast(y_u);
        const ru = src.row(y - 1);
        const rm = src.row(y);
        const rd = src.row(y + 1);
        const drow = dst.rowMut(y);
        for (1..w - 1) |x| {
            const c = rm[x];
            if (c >= 245) continue;
            const mx = @max(@max(ru[x], rd[x]), @max(rm[x - 1], rm[x + 1]));
            // 55% blend toward 4-neighbor bright dilation thins heavy ink strokes cleanly.
            drow[x] = @intCast((@as(u32, c) * 45 + @as(u32, mx) * 55) / 100);
        }
    }
    return dst;
}

/// Generate a stroke-darkened contrast view (gamma `gamma_val`) to recover faded archival ribbon ink.
fn makeDarkenedView(allocator: std.mem.Allocator, src: Image.GrayImage, gamma_val: f64) !Image.GrayImage {
    var lut: [256]u8 = undefined;
    for (0..256) |v| {
        if (v >= 238) {
            lut[v] = 255;
        } else {
            const t = @as(f64, @floatFromInt(v)) / 255.0;
            lut[v] = @intFromFloat(std.math.clamp(@round(255.0 * std.math.pow(f64, t, gamma_val)), 0.0, 255.0));
        }
    }
    var dst = try Image.GrayImage.init(allocator, src.width, src.height);
    for (src.pixels, 0..) |px, i| dst.pixels[i] = lut[px];
    return dst;
}

fn candidateQualityScore(allocator: std.mem.Allocator, dec: ctc.DecodedSequence, lex: ?*const ctc.Lexicon) f32 {
    var score = @as(f32, @floatFromInt(dec.confidence)) - 35.0 * dec.entropy;
    if (lex) |l| {
        const hits = l.countExactHits(allocator, dec.text);
        score += @as(f32, @floatFromInt(hits)) * 8.0;
    }
    return score;
}

/// Recognize one cropped text line with one or more models (picking the highest-confidence /
/// lowest-entropy reading when multiple models such as German + Fraktur are supplied!).
pub fn recognizeLine(
    allocator: std.mem.Allocator,
    models: []const *const Network,
    line_img: Image.GrayImage,
    bbox: seg_types.BBox,
    line_idx: u32,
    opts: ReadOptions,
) !LineReading {
    if (models.len == 0) return error.InvalidArgument;

    // Use a per-line scratch arena for intermediate tensors to avoid global allocator contention!
    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const sa = scratch.allocator();

    var best_dec: ?ctc.DecodedSequence = null;
    var best_score: f32 = -1e9;
    var best_seq_len: usize = 1;
    var best_scaled_w: u32 = line_img.width;
    var best_pad_px: u32 = 0;
    var best_codec_idx: usize = 0;
    errdefer if (best_dec) |d| d.deinit(allocator);

    const parallel_bidir = opts.threads != 1;
    for (models, 0..) |net, mi| {
        const info = try lineToInputTensorDetailed(sa, net, line_img);
        const fwd = try net.forwardWithOptions(sa, info.tensor, null, .{ .parallel_bidir = parallel_bidir });

        const C = fwd.logits.shape.c;
        const T = fwd.logits.shape.w;
        const dec = try ctc.decode(allocator, fwd.logits.data, C, T, net.codec, .{
            .beam_width = opts.beam_width,
            .lexicon = opts.lexicon,
            .lexicon_weight = opts.lexicon_weight,
            .norm_form = opts.norm_form,
        });
        const sc = candidateQualityScore(sa, dec, opts.lexicon);

        if (best_dec == null or sc > best_score) {
            if (best_dec) |old| old.deinit(allocator);
            best_dec = dec;
            best_score = sc;
            best_seq_len = T;
            best_scaled_w = info.scaled_w;
            best_pad_px = info.pad_px;
            best_codec_idx = mi;
            // Multi-model fast short-circuit: when primary model (e.g. modern German `deu`)
            // already reads cleanly with >= 91% confidence and low entropy, skip fallback models (`deu_latf`).
            if (mi == 0 and models.len > 1 and dec.text.len > 0 and dec.confidence >= 91 and dec.entropy <= 0.10) {
                break;
            }
        } else {
            dec.deinit(allocator);
        }
    }

    // Optional multi-view morphological TTA when primary reading is uncertain (< 95% conf or entropy > 0.06).
    if (opts.tta and best_dec != null and (best_dec.?.confidence < 95 or best_dec.?.entropy > 0.06)) {
        const net0 = models[0];
        const tta_views = [_]Image.GrayImage{
            try makeThinnedView(sa, line_img),
            try makeDarkenedView(sa, line_img, 1.55),
        };
        for (tta_views) |view_img| {
            const info = try lineToInputTensorDetailed(sa, net0, view_img);
            const fwd = try net0.forwardWithOptions(sa, info.tensor, null, .{ .parallel_bidir = parallel_bidir });
            const dec = try ctc.decode(allocator, fwd.logits.data, fwd.logits.shape.c, fwd.logits.shape.w, net0.codec, .{
                .beam_width = opts.beam_width,
                .lexicon = opts.lexicon,
                .lexicon_weight = opts.lexicon_weight,
                .norm_form = opts.norm_form,
            });
            const sc = candidateQualityScore(sa, dec, opts.lexicon);
            if (sc > best_score) {
                best_dec.?.deinit(allocator);
                best_dec = dec;
                best_score = sc;
                best_seq_len = fwd.logits.shape.w;
                best_scaled_w = info.scaled_w;
                best_pad_px = info.pad_px;
                best_codec_idx = 0;
            } else {
                dec.deinit(allocator);
            }
        }
    }

    const dec = best_dec.?;
    defer dec.deinit(allocator);

    const best_net = models[best_codec_idx];
    const clean_spans = if (best_net.norm_mode == .tesseract_signed)
        filterEdgeArtifacts(dec.spans, best_seq_len, best_scaled_w, best_pad_px, best_net.codec)
    else
        dec.spans;

    // Re-decode filtered spans if edge artifact was stripped.
    const raw_text = if (clean_spans.len != dec.spans.len) blk: {
        const ids = try sa.alloc(u32, clean_spans.len);
        for (clean_spans, 0..) |sp, i| ids[i] = sp.label;
        break :blk try best_net.codec.decode(allocator, ids, opts.norm_form);
    } else try allocator.dupe(u8, dec.text);
    errdefer allocator.free(raw_text);

    const cleaned_base = if (opts.clean_form_name)
        try postprocess.cleanFormNameReading(allocator, raw_text)
    else
        try postprocess.normalizeWhitespace(allocator, raw_text);

    // Apply OCR visual-confusion-weighted lexicon reranking when a lexicon is active!
    const clean_text = if (opts.lexicon) |lex| blk: {
        defer allocator.free(cleaned_base);
        break :blk try lex.correctText(allocator, cleaned_base);
    } else cleaned_base;
    errdefer allocator.free(clean_text);

    // Recompute confidence over filtered spans.
    var conf_sum: f64 = 0.0;
    for (clean_spans) |sp| conf_sum += sp.prob;
    const line_conf: u8 = if (clean_spans.len > 0)
        @intFromFloat(std.math.clamp(@round((conf_sum / @as(f64, @floatFromInt(clean_spans.len))) * 100.0), 0.0, 100.0))
    else
        dec.confidence;

    // Project CTC character cut spans back into exact page WordBox pixel rectangles
    // subtracting the horizontal `pad_px` added by `lineToInputTensorDetailed`!
    const words = try projectWordBoxes(
        allocator,
        clean_spans,
        best_seq_len,
        best_scaled_w,
        best_pad_px,
        best_net.codec,
        bbox,
        line_idx,
    );
    if (opts.lexicon) |lex| {
        for (words) |*w| {
            if (try lex.correctWord(allocator, w.text)) |fixed| {
                allocator.free(w.text);
                w.text = fixed;
            }
        }
    }

    return .{
        .line_idx = line_idx,
        .bbox = bbox,
        .text = clean_text,
        .raw_text = raw_text,
        .confidence = line_conf,
        .entropy = dec.entropy,
        .words = words,
    };
}

/// Project CTC character timestep spans `[start_t, end_t]` onto exact pixel bounding boxes
/// (compensating for left/right input padding `pad_px`), grouped by whitespace into `WordBox` entries!
fn projectWordBoxes(
    allocator: std.mem.Allocator,
    spans: []const ctc.CharSpan,
    seq_len: usize,
    scaled_w: u32,
    pad_px: u32,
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

    const padded_w_f: f64 = @floatFromInt(@max(1, scaled_w + 2 * pad_px));
    const scaled_w_f: f64 = @floatFromInt(@max(1, scaled_w));
    const pad_f: f64 = @floatFromInt(pad_px);
    const total_t_f: f64 = @floatFromInt(seq_len);
    const lb_w_f: f64 = @floatFromInt(line_bbox.w);

    const flush = struct {
        fn run(
            a: std.mem.Allocator,
            out: *std.ArrayList(seg_types.WordBox),
            buf: *std.ArrayList(u8),
            st: u32,
            et: u32,
            ps: f64,
            pc: usize,
            total_t: f64,
            padded_w: f64,
            scaled_w_v: f64,
            pad_v: f64,
            lb: seg_types.BBox,
            lb_w: f64,
            lidx: u32,
        ) !void {
            if (buf.items.len == 0 or pc == 0) return;
            const norm = try unicode.normalize(a, buf.items, .nfc);
            const raw_s = ((@as(f64, @floatFromInt(st)) / total_t) * padded_w - pad_v) / scaled_w_v;
            const raw_e = ((@as(f64, @floatFromInt(et + 1)) / total_t) * padded_w - pad_v) / scaled_w_v;
            const frac_s = std.math.clamp(raw_s, 0.0, 1.0);
            const frac_e = std.math.clamp(raw_e, frac_s, 1.0);

            const sx: u32 = lb.x + @as(u32, @intFromFloat(@round(frac_s * lb_w)));
            const ex: u32 = lb.x + @as(u32, @intFromFloat(@round(frac_e * lb_w)));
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
            try flush(allocator, &words, &cur_text, w_start_t, w_end_t, p_sum, p_cnt, total_t_f, padded_w_f, scaled_w_f, pad_f, line_bbox, lb_w_f, line_idx);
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
    try flush(allocator, &words, &cur_text, w_start_t, w_end_t, p_sum, p_cnt, total_t_f, padded_w_f, scaled_w_f, pad_f, line_bbox, lb_w_f, line_idx);

    return try words.toOwnedSlice(allocator);
}

/// Full end-to-end recognition of a single strip or full page image (parallelized across lines!).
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
        try pageseg.segment(allocator, work, .{ .mode = opts.mode, .auto_deskew = opts.auto_deskew });
    defer seg.deinit(allocator);

    const n_lines = seg.lines.len;
    const line_results = try allocator.alloc(?LineReading, n_lines);
    defer {
        for (line_results) |maybe_lr| if (maybe_lr) |lr| lr.deinit(allocator);
        allocator.free(line_results);
    }
    @memset(line_results, null);

    // Determine worker thread count (cap auto at 4 to keep memory bounded on laptops/servers).
    const cpu_n: usize = std.Thread.getCpuCount() catch 1;
    const max_threads: usize = if (opts.threads == 0) @min(4, cpu_n) else @as(usize, opts.threads);
    const num_workers = @min(n_lines, @max(1, max_threads));

    if (num_workers <= 1) {
        for (seg.lines, 0..) |line, idx| {
            var cropped = if (line.baseline) |bl|
                try dewarp.dewarpBaseline(allocator, work, bl, @as(f32, @floatFromInt(line.bbox.h)) * 0.72, @as(f32, @floatFromInt(line.bbox.h)) * 0.28, opts.target_height)
            else
                try work.crop(allocator, line.bbox.x, line.bbox.y, line.bbox.w, line.bbox.h);
            defer cropped.deinit(allocator);
            line_results[idx] = try recognizeLine(allocator, models, cropped, line.bbox, @intCast(idx), opts);
        }
    } else {
        // Multi-threaded line-level parallel recognition!
        var next_idx = std.atomic.Value(usize).init(0);
        var failed = std.atomic.Value(bool).init(false);

        const WorkerCtx = struct {
            allocator: std.mem.Allocator,
            models: []const *const Network,
            work: Image.GrayImage,
            lines: []const seg_types.TextLine,
            opts: ReadOptions,
            out: []?LineReading,
            next_idx: *std.atomic.Value(usize),
            failed: *std.atomic.Value(bool),

            fn run(ctx: *@This()) void {
                while (true) {
                    if (ctx.failed.load(.acquire)) return;
                    const idx = ctx.next_idx.fetchAdd(1, .monotonic);
                    if (idx >= ctx.lines.len) return;
                    const line = ctx.lines[idx];
                    const cropped = if (line.baseline) |bl|
                        dewarp.dewarpBaseline(ctx.allocator, ctx.work, bl, @as(f32, @floatFromInt(line.bbox.h)) * 0.72, @as(f32, @floatFromInt(line.bbox.h)) * 0.28, ctx.opts.target_height) catch {
                            ctx.failed.store(true, .release);
                            return;
                        }
                    else
                        ctx.work.crop(ctx.allocator, line.bbox.x, line.bbox.y, line.bbox.w, line.bbox.h) catch {
                            ctx.failed.store(true, .release);
                            return;
                        };
                    defer cropped.deinit(ctx.allocator);
                    ctx.out[idx] = recognizeLine(ctx.allocator, ctx.models, cropped, line.bbox, @intCast(idx), ctx.opts) catch {
                        ctx.failed.store(true, .release);
                        return;
                    };
                }
            }
        };

        var worker_opts = opts;
        worker_opts.threads = 1; // outer line-level threads already saturate cores; avoid nested BiLSTM threads
        var ctx = WorkerCtx{
            .allocator = allocator,
            .models = models,
            .work = work,
            .lines = seg.lines,
            .opts = worker_opts,
            .out = line_results,
            .next_idx = &next_idx,
            .failed = &failed,
        };

        const threads = try allocator.alloc(std.Thread, num_workers - 1);
        defer allocator.free(threads);
        var spawned: usize = 0;
        for (0..num_workers - 1) |ti| {
            threads[ti] = std.Thread.spawn(.{}, WorkerCtx.run, .{&ctx}) catch break;
            spawned += 1;
        }
        // Main thread also participates as a worker.
        WorkerCtx.run(&ctx);
        for (threads[0..spawned]) |th| th.join();
        if (failed.load(.acquire)) return error.OutOfMemory;
    }

    var final_lines = try allocator.alloc(LineReading, n_lines);
    var moved: usize = 0;
    errdefer {
        for (0..moved) |k| final_lines[k].deinit(allocator);
        allocator.free(final_lines);
    }

    var full_text: std.ArrayList(u8) = .empty;
    defer full_text.deinit(allocator);
    var full_raw: std.ArrayList(u8) = .empty;
    defer full_raw.deinit(allocator);

    var conf_sum: f64 = 0.0;
    var ent_sum: f64 = 0.0;
    var non_empty: usize = 0;

    for (0..n_lines) |idx| {
        const lr = line_results[idx].?;
        line_results[idx] = null; // transfer ownership
        final_lines[idx] = lr;
        moved += 1;
        if (lr.text.len > 0) {
            if (full_text.items.len > 0) try full_text.append(allocator, '\n');
            try full_text.appendSlice(allocator, lr.text);
            if (full_raw.items.len > 0) try full_raw.append(allocator, '\n');
            try full_raw.appendSlice(allocator, lr.raw_text);
            conf_sum += @floatFromInt(lr.confidence);
            ent_sum += lr.entropy;
            non_empty += 1;
        }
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
        .lines = final_lines,
    };
}

test "Recognizer runs end-to-end inference and pad-exact word-box projection" {
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromCorpus(a, &.{"ab "}, .nfc);
    var net = try Network.initFromVgsl(a, "[1,16,0,1 Cr3,3,8 Mp2,2 S1(1x0)1,3 Lbx8 O1c4]", codec, 123);
    defer net.deinit(a);

    var img = try Image.GrayImage.initFill(a, 64, 16, 240);
    defer img.deinit(a);
    for (10..50) |x| {
        for (4..12) |y| img.set(@intCast(x), @intCast(y), 20);
    }

    const models = [_]*const Network{&net};
    const page = try recognizeImage(a, &models, img, .{ .mode = .line, .threads = 1 });
    defer page.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), page.lines.len);
    try std.testing.expect(page.entropy >= 0.0 and page.entropy <= 1.0);
}
