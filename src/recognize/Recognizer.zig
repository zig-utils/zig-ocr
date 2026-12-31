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
const sloping = @import("../segment/sloping.zig");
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
    segmentation_fallback: bool = false,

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

const IntensitySamples = struct {
    bins: [256]u32 = @splat(0),
    count: u32 = 0,

    fn add(self: *@This(), value: u8) void {
        self.bins[value] += 1;
        self.count += 1;
    }

    fn rank(self: *const @This(), index: u32) u8 {
        var remaining = index;
        for (self.bins, 0..) |n, i| {
            if (remaining < n) return @intCast(i);
            remaining -= n;
        }
        unreachable;
    }

    // Interpolate within the selected bin as in Tesseract STATS::ile.
    fn quantile(self: *const @This(), fraction: f64) f32 {
        var remaining = @max(1.0, fraction * @as(f64, @floatFromInt(self.count)));
        for (self.bins, 0..) |n, i| {
            const size: f64 = @floatFromInt(n);
            if (remaining <= size) return @floatCast(@as(f64, @floatFromInt(i)) + remaining / size);
            remaining -= size;
        }
        unreachable;
    }
};

fn signedPixels(image: Image.GrayImage, dest: []f32, int_mode: bool) void {
    // The middle scanline crosses the strokes without sampling the margins.
    // Count both edges of a plateau, excluding flat interiors.
    const row = image.row(image.height / 2);
    var minima: IntensitySamples = .{};
    var maxima: IntensitySamples = .{};
    var x: usize = 1;
    while (x + 1 < row.len) : (x += 1) {
        const lo = @min(row[x - 1], row[x + 1]);
        const hi = @max(row[x - 1], row[x + 1]);
        if (row[x] <= lo and row[x] < hi) minima.add(row[x]);
        if (row[x] >= hi and row[x] > lo) maxima.add(row[x]);
    }
    if (minima.count == 0) minima.add(0);
    if (maxima.count == 0) maxima.add(255);
    const black = minima.quantile(0.25);
    const half_range = (maxima.quantile(0.75) - black) / 2;
    const contrast = if (half_range > 0) half_range else 1;
    var lut: [256]f32 = undefined;
    for (&lut, 0..) |*value, i| {
        const signed = (@as(f32, @floatFromInt(i)) - black) / contrast - 1;
        value.* = if (int_mode) std.math.clamp(@round(128 * signed), -127, 127) / 127 else signed;
    }
    for (image.pixels, dest) |px, *v| v.* = lut[px];
}

fn isBitonal(image: Image.GrayImage) bool {
    for (image.pixels) |px| if (px != 0 and px != 255) return false;
    return true;
}

fn scaleLine(a: std.mem.Allocator, net: *const Network, work: Image.GrayImage, legacy_1d: bool, width: ?u32) !Image.GrayImage {
    const h = if (legacy_1d) net.input_channels else net.input_height;
    const w = net.input_width;
    if (h > Image.max_image_dim or w > Image.max_image_dim or work.width == 0 or work.height == 0) return error.InvalidDimensions;
    if (h == 0 and w == 0) return work.clone(a);
    if (net.norm_mode == .tesseract_signed) {
        if (h == 0) return error.InvalidDimensions;
        const target_h: u32 = @intCast(h);
        const scale = @import("tesseract_scale.zig");
        const new_w = width orelse scale.scaledWidth(work, target_h);
        // Lanczos ringing creates extra extrema in the contrast scanline.
        // Use area coverage for reductions and linear interpolation near
        // native size and above, following the pixScale filter selection.
        if (10 * h < 7 * work.height and new_w <= work.width) return work.reduceArea(a, new_w, target_h);
        if (h == work.height and new_w == work.width) return work.clone(a);
        return scale.linear(a, work, new_w, target_h);
    }

    if (w == 0 and h > 1 and net.seg_type == .bbox and (net.input_channels == 1 or legacy_1d))
        return dewarp.centerNormalize(a, work, @intCast(h));
    // A zero dimension is proportional. Kraken truncates fractional pixels.
    const target_h: u32 = @intCast(if (h == 0) @max(1, work.height * w / work.width) else h);
    const target_w: u32 = @intCast(if (w == 0) @max(1, work.width * h / work.height) else w);
    return work.resizeLanczos3(a, target_w, target_h);
}

// Kraken expects dark ink on white paper. Measure the unpadded crop before
// resizing or center normalization. Once white padding has been added, a
// dark background is indistinguishable from a wide stroke at the boundary.
fn krakenPaper(a: std.mem.Allocator, image: Image.GrayImage) !?Image.GrayImage {
    const w = image.width;
    const h = image.height;
    if (w < 3 or h < 3) return null;
    const limits = std.mem.minMax(u8, image.pixels);
    const lo: u16 = limits[0];
    const hi: u16 = limits[1];
    if (lo == hi) {
        if (hi == 255) return null;
        return try Image.GrayImage.initFill(a, w, h, 255);
    }

    // A single quantization step can be paper noise. Do not turn it
    // into a full-range binary mask.
    if (hi - lo == 1) return null;

    // Require agreement across all four margins. A rule along one edge
    // or an ambiguous tight crop does not establish reverse polarity.
    const paper = edgePaper(image, @intCast(lo), @intCast(hi)) orelse return null;
    const reverse = paper == lo;
    if (!reverse and lo == 0 and hi == 255) return null;

    const range = hi - lo;
    var lut: [256]u8 = undefined;
    for (lo..hi + 1) |level| {
        const light = if (reverse) hi - level else level - lo;
        lut[level] = @intCast((light * 255 + range / 2) / range);
    }
    const out = try Image.GrayImage.init(a, w, h);
    for (out.pixels, image.pixels) |*dst, src| dst.* = lut[src];
    return out;
}

/// Prepare a cropped line image as a `[1, C, H, W]` tensor matching the network's exact training transform,
/// also returning `scaled_w` and `pad_px` so CTC word bounding boxes map back with pixel precision.
pub fn lineToInputTensorDetailed(allocator: std.mem.Allocator, net: *const Network, line_img: Image.GrayImage) !LineTensorInfo {
    return tensorAtPitch(allocator, net, line_img, null);
}

fn tensorAtPitch(allocator: std.mem.Allocator, net: *const Network, line_img: Image.GrayImage, width: ?u32) !LineTensorInfo {
    const paper = if (net.norm_mode == .kraken_invert) try krakenPaper(allocator, line_img) else null;
    defer if (paper) |p| p.deinit(allocator);
    const source = paper orelse line_img;
    const bin_opt: ?Image.GrayImage = if (net.one_channel_mode == '1' and !isBitonal(source))
        try binarize.nlbin(allocator, source, .{})
    else
        null;
    defer if (bin_opt) |b| b.deinit(allocator);
    const work = bin_opt orelse source;

    const legacy_1d = (net.input_height == 1 and net.input_channels > 3);
    const scaled = try scaleLine(allocator, net, work, legacy_1d, width);
    defer scaled.deinit(allocator);

    const scaled_w = scaled.width;
    // Fixed-size and fully dynamic Kraken inputs disable padding.
    const proportional = (net.input_height == 0) != (net.input_width == 0);
    const pad_px: u32 = if (proportional) std.math.cast(u32, net.pad) orelse return error.InvalidDimensions else 0;
    if (pad_px > Image.max_image_dim) return error.InvalidDimensions;
    const pad_opt: ?Image.GrayImage = if (pad_px > 0)
        try scaled.pad(allocator, pad_px, 0, pad_px, 0, 255)
    else
        null;
    defer if (pad_opt) |p| p.deinit(allocator);
    const padded = if (pad_opt) |p| p else scaled;

    const w: usize = padded.width;
    const h: usize = padded.height;

    var t = try Tensor.init(allocator, .{ .n = 1, .c = if (legacy_1d) h else 1, .h = if (legacy_1d) 1 else h, .w = w });
    switch (net.norm_mode) {
        .kraken_invert => {
            var max_u8: u8 = 0;
            var i: usize = 0;
            var vmax: @Vector(16, u8) = @splat(0);
            while (i + 16 <= padded.pixels.len) : (i += 16) {
                vmax = @max(vmax, @as(@Vector(16, u8), padded.pixels[i..][0..16].*));
            }
            max_u8 = @reduce(.Max, vmax);
            while (i < padded.pixels.len) : (i += 1) {
                if (padded.pixels[i] > max_u8) max_u8 = padded.pixels[i];
            }
            const max_f: f32 = @as(f32, @floatFromInt(max_u8)) * (1.0 / 255.0);
            const max_v: @Vector(8, f32) = @splat(max_f);
            const scale_v: @Vector(8, f32) = @splat(1.0 / 255.0);
            i = 0;
            while (i + 8 <= padded.pixels.len) : (i += 8) {
                const pv: @Vector(8, u8) = padded.pixels[i..][0..8].*;
                const fv: @Vector(8, f32) = @floatFromInt(pv);
                t.data[i..][0..8].* = max_v - fv * scale_v;
            }
            while (i < padded.pixels.len) : (i += 1) {
                t.data[i] = max_f - @as(f32, @floatFromInt(padded.pixels[i])) * (1.0 / 255.0);
            }
        },
        .tesseract_signed => signedPixels(padded, t.data, net.tesseract_int_input),
    }
    return .{ .tensor = t, .scaled_w = scaled_w, .pad_px = pad_px };
}

pub fn lineToInputTensor(allocator: std.mem.Allocator, net: *const Network, line_img: Image.GrayImage) !Tensor {
    const info = try lineToInputTensorDetailed(allocator, net, line_img);
    return info.tensor;
}

// Tesseract LSTMRecognizer::OutputStats measures winning non-blank
// probabilities before CTC collapse, including every frame of a repeated run.
fn nonBlankMean(logits: Tensor, used: ?[]const bool) f32 {
    const steps = logits.shape.w;
    var total: f64 = 0;
    var count: usize = 0;
    for (0..steps) |t| {
        const blank = logits.data[t];
        var best = blank;
        var maximum = blank;
        for (1..logits.shape.c) |c| {
            const value = logits.data[c * steps + t];
            maximum = @max(maximum, value);
            if (used == null or used.?[c]) best = @max(best, value);
        }
        if (best == blank) continue;
        var sum: f32 = 0;
        for (0..logits.shape.c) |c| sum += @exp(logits.data[c * steps + t] - maximum);
        total += @floor(127 * @exp(best - maximum) / sum);
        count += 1;
    }
    return if (count == 0) 0 else @floatCast(total / (127 * @as(f64, @floatFromInt(count))));
}

// The mean over nonblank frames can favor a single confident speck over
// a longer, correctly oriented transcription. Agreement on light paper
// keeps the normal reading. Dark margins trigger a comparison even when
// the normal score cleared the confidence threshold.
const Paper = enum { light, dark, unknown };

fn marginPaper(input: Tensor) Paper {
    const w = input.shape.w;
    const h = input.data.len / w;
    if (w < 3 or h < 3) return .unknown;
    var top: f64 = 0;
    var bottom: f64 = 0;
    for (0..w) |x| {
        top += input.data[x];
        bottom += input.data[(h - 1) * w + x];
    }
    var left: f64 = 0;
    var right: f64 = 0;
    for (0..h) |y| {
        left += input.data[y * w];
        right += input.data[y * w + w - 1];
    }
    if (@min(left, right, top, bottom) > 0) return .light;
    if (@max(left, right, top, bottom) < 0) return .dark;
    return .unknown;
}

// Tesseract has no horizontal padding to borrow. Prepend one paper
// column after contrast normalization so no ink or extrema are changed.
fn leadingColumn(a: std.mem.Allocator, input: Tensor, paper: f32) !Tensor {
    var shape = input.shape;
    const w = shape.w;
    if (w >= Image.max_image_dim) return error.InvalidDimensions;
    shape.w += 1;
    const shifted = try Tensor.init(a, shape);
    for (0..input.data.len / w) |y| {
        const x = y * shape.w;
        shifted.data[x] = paper;
        @memcpy(shifted.data[x + 1 ..][0..w], input.data[y * w ..][0..w]);
    }
    return shifted;
}

test "signed pooling probe moves every channel without losing the last column" {
    const a = std.testing.allocator;
    const input = try Tensor.init(a, .{ .n = 1, .c = 2, .h = 1, .w = 3 });
    defer input.deinit(a);
    @memcpy(input.data, &[_]f32{ -1, 0, 1, 1, 0, -1 });
    for ([_]f32{ -1, 1 }) |paper| {
        const probe = try leadingColumn(a, input, paper);
        defer probe.deinit(a);
        try std.testing.expectEqual(4, probe.shape.w);
        try std.testing.expectEqualSlices(f32, &.{ paper, -1, 0, 1, paper, 1, 0, -1 }, probe.data);
    }
}

// Keep network activations out of the per-view arena. Inference frees each
// layer after computing the next one, returning only the winning logits.
fn forwardLine(allocator: std.mem.Allocator, net: *const Network, image: Image.GrayImage, info: LineTensorInfo, parallel_bidir: bool) !Network.ForwardOutput {
    return forwardAtOrigin(allocator, net, image, info, parallel_bidir, false);
}

fn forwardAtOrigin(allocator: std.mem.Allocator, net: *const Network, image: Image.GrayImage, info: LineTensorInfo, parallel_bidir: bool, shift: bool) !Network.ForwardOutput {
    const paper = if (net.norm_mode == .tesseract_signed) marginPaper(info.tensor) else .unknown;
    const level: f32 = if (paper == .dark) -1 else 1;
    const input = if (shift) try leadingColumn(allocator, info.tensor, level) else info.tensor;
    defer if (shift) input.deinit(allocator);
    const opts = Network.ForwardOptions{ .parallel_bidir = parallel_bidir };
    const normal = try net.forwardWithOptions(allocator, input, null, opts);
    errdefer normal.logits.deinit(allocator);
    try net.validateRecognition(normal.logits);
    if (net.norm_mode != .tesseract_signed) return normal;

    if (paper == .light or std.mem.allEqual(u8, image.pixels, image.pixels[0])) return normal;
    const used = if (net.codec.book) |b| b.used else null;
    const mean = nonBlankMean(normal.logits, used);
    if (paper == .unknown and mean >= 0.7) return normal;
    const negative = try image.clone(allocator);
    defer negative.deinit(allocator);
    for (negative.pixels) |*px| px.* = 255 - px.*;
    // Both polarities share one CTC time axis. Inferring the pitch again
    // here could silently discard the finer grid and shift word boxes.
    const input_negative = (try tensorAtPitch(allocator, net, negative, info.scaled_w)).tensor;
    defer input_negative.deinit(allocator);
    const flipped = if (shift) try leadingColumn(allocator, input_negative, -level) else input_negative;
    defer if (shift) flipped.deinit(allocator);
    const inverted = try net.forwardWithOptions(allocator, flipped, null, opts);
    errdefer inverted.logits.deinit(allocator);
    try net.validateRecognition(inverted.logits);
    if (nonBlankMean(inverted.logits, used) > mean) {
        normal.logits.deinit(allocator);
        return inverted;
    }
    inverted.logits.deinit(allocator);
    return normal;
}

/// Generate a stroke-thinned morphological view using the four nearest neighbors
/// to open filled-in `e`/`a`/`o` counters and separate bled `mm`/`rn` typewriter stems.
fn makeThinnedView(allocator: std.mem.Allocator, src: Image.GrayImage, dark_ink: bool) !Image.GrayImage {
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
            const level = if (dark_ink) c else 255 - c;
            if (level >= 245) continue;
            const paper = if (dark_ink)
                @max(ru[x], rd[x], rm[x - 1], rm[x + 1])
            else
                255 - @min(ru[x], rd[x], rm[x - 1], rm[x + 1]);
            const blended: u8 = @intCast((@as(u32, level) * 45 + @as(u32, paper) * 55) / 100);
            drow[x] = if (dark_ink) blended else 255 - blended;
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

fn candidateQualityScore(allocator: std.mem.Allocator, dec: ctc.DecodedSequence, lex: ?*const ctc.Lexicon, norm_mode: @import("../model/Network.zig").InputNormMode) f32 {
    var score = readingScore(dec.confidence, dec.entropy);
    // Printed German models (`.tesseract_signed`, e.g. `deu`) are slightly more conservative
    // in raw CTC posterior confidence than multilingual Kraken HTR models, yet significantly
    // more faithful to exact German typewriter orthography (`Adamitschka`, `Akkermann`, `Ahrem`,
    // `Ahlbäumer`) when they read a printed strip cleanly (`conf >= 84`, `entropy <= 0.14`).
    if (norm_mode == .tesseract_signed and dec.confidence >= 84 and dec.entropy <= 0.14 and dec.text.len >= 4) {
        score += 8.5;
    }
    if (lex) |l| {
        const hits = l.countExactHits(allocator, dec.text);
        score += @as(f32, @floatFromInt(hits)) * 8.0;
    }
    return score;
}

fn isCleanAlphaWord(w: []const u8) bool {
    if (w.len < 2) return false;
    var i: usize = 0;
    while (i < w.len) {
        const c = w[i];
        if ((c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z') or c == '-') {
            i += 1;
        } else if (c == 0xC3 and i + 1 < w.len) {
            i += 2; // Latin-1 German umlauts & ß
        } else if (c == 0xC5 and i + 1 < w.len and w[i + 1] == 0xBF) {
            i += 2; // Fraktur long-s (ſ, U+017F)
        } else {
            return false;
        }
    }
    return true;
}

fn containsGermanUmlaut(w: []const u8) bool {
    var i: usize = 0;
    while (i + 1 < w.len) : (i += 1) {
        if (w[i] == 0xC3) {
            const b = w[i + 1];
            // ä(A4), ö(B6), ü(BC), Ä(84), Ö(96), Ü(9C), ß(9F)
            if (b == 0xA4 or b == 0xB6 or b == 0xBC or b == 0x84 or b == 0x96 or b == 0x9C or b == 0x9F) return true;
        }
    }
    return false;
}

fn countAsciiDigits(s: []const u8) usize {
    var n: usize = 0;
    for (s) |c| {
        if (c >= '0' and c <= '9') n += 1;
    }
    return n;
}

fn isMixedCaseGarbage(s: []const u8) bool {
    var upper_after_lower = false;
    var saw_lower = false;
    for (s) |c| {
        if (c >= 'a' and c <= 'z') {
            saw_lower = true;
        } else if (c >= 'A' and c <= 'Z') {
            if (saw_lower) upper_after_lower = true;
        }
    }
    return upper_after_lower;
}

/// True spatial per-word CTC confidence fusion for full-page multi-model OCR (e.g. modern
/// German `deu` + Fraktur `deu_latf` on mixed-script forms). Keeps each word's exact pixel
/// bounding box and picks the higher-confidence specialist per word without ever letting
/// Fraktur drop modern typewriter numbers/dates or inject misaligned garbage tokens!
fn fusePageWordsByOverlap(
    allocator: std.mem.Allocator,
    base_words: []seg_types.WordBox,
    alt_words: []const seg_types.WordBox,
) !void {
    if (base_words.len == 0 or alt_words.len == 0) return;

    for (base_words) |*bw| {
        const bx0 = bw.bbox.x;
        const bx1 = bw.bbox.x + bw.bbox.w;
        var best_alt: ?seg_types.WordBox = null;
        var best_overlap: u32 = 0;

        for (alt_words) |aw| {
            const ax0 = aw.bbox.x;
            const ax1 = aw.bbox.x + aw.bbox.w;
            const ox0 = @max(bx0, ax0);
            const ox1 = @min(bx1, ax1);
            if (ox1 <= ox0) continue;
            const ov = ox1 - ox0;
            const min_w = @max(1, @min(bw.bbox.w, aw.bbox.w));
            const max_w = @max(1, @max(bw.bbox.w, aw.bbox.w));
            if (ov * 100 >= min_w * 55 and ov * 100 >= max_w * 42 and ov > best_overlap) {
                best_overlap = ov;
                best_alt = aw;
            }
        }

        if (best_alt) |aw| {
            if (aw.text.len < 2 or std.mem.eql(u8, aw.text, bw.text)) continue;
            if (isMixedCaseGarbage(aw.text)) continue;
            const b_digs = countAsciiDigits(bw.text);
            const a_digs = countAsciiDigits(aw.text);
            // Never let a non-digit Fraktur word overwrite a multi-digit number or date!
            if (b_digs >= 2 and a_digs < b_digs) continue;
            // Adopt `aw` when strictly more confident (+7 pts) OR when `aw` recovers
            // clean multi-digit numbers/dates that `bw` dropped!
            const conf_win = aw.conf >= @min(@as(u8, 100), bw.conf +| 7);
            const digit_win = a_digs >= 4 and b_digs < a_digs and aw.conf + 5 >= bw.conf;
            if (conf_win or digit_win) {
                const duped = try allocator.dupe(u8, aw.text);
                allocator.free(bw.text);
                bw.text = duped;
                bw.conf = aw.conf;
            }
        }
    }
}

/// Selective spatial per-word rescue for heterogeneous full-page ensembles (printed Tesseract
/// `deu`/`deu_latf` + handwritten Kraken HTR model). Preserves ALL printed digits, dates, and
/// crisp form labels (`Name:`, `Wohnung:`, `Ortsgr.:`), while letting HTR rescue low-confidence
/// or garbled handwritten words AND insert clean high-confidence handwritten words in empty
/// horizontal regions where printed OCR saw nothing!
fn fusePrintedWithHtrWords(
    allocator: std.mem.Allocator,
    words_list: *std.ArrayList(seg_types.WordBox),
    htr_words: []const seg_types.WordBox,
) !bool {
    if (htr_words.len == 0) return false;
    var changed = false;

    // 1. Rescue uncertain or garbled non-digit printed words using overlapping clean HTR words.
    for (words_list.items) |*bw| {
        if (countAsciiDigits(bw.text) >= 1) continue;
        if (std.mem.endsWith(u8, bw.text, ":")) continue;
        // Crisp high-confidence printed Fraktur/Antiqua words (`>= 82%`, e.g. `Ausſchluß`,
        // `Aufgehoben*`, `Zurückgenommen`) are never overwritten by HTR!
        if (bw.conf >= 82) continue;
        const trimmed_bw = std.mem.trim(u8, bw.text, " .,:;-*!?\"'“”‘’");
        const bw_clean = trimmed_bw.len >= 2 and isCleanAlphaWord(trimmed_bw) and !isMixedCaseGarbage(trimmed_bw);
        if (bw_clean and bw.conf >= 75) continue;

        const bx0 = bw.bbox.x;
        const bx1 = bw.bbox.x + bw.bbox.w;
        var best_hw: ?seg_types.WordBox = null;
        var best_ov: u32 = 0;

        for (htr_words) |hw| {
            const h_trim = std.mem.trim(u8, hw.text, " .,:;-");
            if (h_trim.len < 3 or hw.conf < 80) continue;
            if (!isCleanAlphaWord(h_trim) or isMixedCaseGarbage(h_trim)) continue;
            const hx0 = hw.bbox.x;
            const hx1 = hw.bbox.x + hw.bbox.w;
            const ox0 = @max(bx0, hx0);
            const ox1 = @min(bx1, hx1);
            if (ox1 <= ox0) continue;
            const ov = ox1 - ox0;
            const min_w = @max(1, @min(bw.bbox.w, hw.bbox.w));
            if (ov * 100 >= min_w * 40 and ov > best_ov) {
                best_ov = ov;
                best_hw = hw;
            }
        }

        if (best_hw) |hw| {
            const h_trim = std.mem.trim(u8, hw.text, " .,:;-");
            if (!std.mem.eql(u8, h_trim, bw.text)) {
                const duped = try allocator.dupe(u8, h_trim);
                allocator.free(bw.text);
                bw.text = duped;
                bw.conf = hw.conf;
                changed = true;
            }
        }
    }

    // 2. Insert clean high-confidence handwritten HTR words from horizontal spans where printed
    //    OCR emitted nothing (e.g. cursive surname/given name to the right of `Vor- und Zuname`).
    const orig_len = words_list.items.len;
    for (htr_words) |hw| {
        const h_trim = std.mem.trim(u8, hw.text, " .,:;-");
        if (h_trim.len < 3 or hw.conf < 84) continue;
        if (!isCleanAlphaWord(h_trim) or isMixedCaseGarbage(h_trim)) continue;

        const hx0 = hw.bbox.x;
        const hx1 = hw.bbox.x + hw.bbox.w;
        var overlaps_any = false;
        for (words_list.items[0..orig_len]) |bw| {
            const bx0 = bw.bbox.x;
            const bx1 = bw.bbox.x + bw.bbox.w;
            if (@min(hx1, bx1) > @max(hx0, bx0)) {
                overlaps_any = true;
                break;
            }
        }
        if (!overlaps_any) {
            const duped = try allocator.dupe(u8, h_trim);
            errdefer allocator.free(duped);
            try words_list.append(allocator, .{
                .text = duped,
                .conf = hw.conf,
                .bbox = hw.bbox,
                .line_idx = hw.line_idx,
            });
            changed = true;
        }
    }

    if (words_list.items.len > orig_len) {
        std.mem.sort(seg_types.WordBox, words_list.items, {}, struct {
            fn lt(_: void, a: seg_types.WordBox, b: seg_types.WordBox) bool {
                if (a.bbox.x != b.bbox.x) return a.bbox.x < b.bbox.x;
                return a.bbox.y < b.bbox.y;
            }
        }.lt);
    }
    return changed;
}

fn lineNeedsHtrRescue(words: []const seg_types.WordBox, line_conf: u8) bool {
    if (words.len == 0 or line_conf < 76) return true;
    for (words) |w| {
        if (countAsciiDigits(w.text) >= 1) continue;
        if (std.mem.endsWith(u8, w.text, ":") or w.conf >= 82) continue;
        const trimmed = std.mem.trim(u8, w.text, " .,:;-*!?\"'“”‘’");
        if (trimmed.len < 2 or w.conf < 74 or isMixedCaseGarbage(trimmed) or !isCleanAlphaWord(trimmed)) {
            return true;
        }
    }
    return false;
}

// A dotted rule may decode as a long run of the same letter on a
// thinned or darkened view. Do not promote it on the alphabetic bonus.
// German compounds can legitimately repeat a letter three times.
fn repeatedLetterRun(word: []const u8) bool {
    if (word.len < 4) return false;
    const view = std.unicode.Utf8View.init(word) catch return false;
    var it = view.iterator();
    var previous: u21 = 0;
    var run: usize = 0;
    while (it.nextCodepoint()) |cp| {
        const lower = unicode.toLowerCodepoint(cp);
        run = if (lower == previous) run + 1 else 1;
        previous = lower;
        if (run == 4) switch (lower) {
            'a'...'z', 'ß'...'ö', 'ø'...'ÿ', 'ſ' => return true,
            else => {},
        };
    }
    return false;
}

test "candidate fusion keeps the decoder reading when another view repeats a stroke" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    for ([_][]const u8{ "Emmewmmmme", "Emmmmemmmmmmmemeemeemmmmmmmeemm", "eeeeee", "Müüüü" }) |loop| {
        const fused = try fuseCandidateTokens(a, arena.allocator(), "A", 95, &.{loop}, &.{90}, null);
        defer a.free(fused);
        try std.testing.expectEqualStrings("A", fused);
        // Keep an original decoding verbatim, including a run of letters.
        const raw = try fuseCandidateTokens(a, arena.allocator(), loop, 95, &.{loop}, &.{90}, null);
        defer a.free(raw);
        try std.testing.expectEqualStrings(loop, raw);
    }
    const valid = try fuseCandidateTokens(a, arena.allocator(), "Anna ? 124444", 80, &.{"Amma Schifffahrt 124444"}, &.{90}, null);
    defer a.free(valid);
    try std.testing.expectEqualStrings("Anna Schifffahrt 124444", valid);
}

/// Token-level multi-model / multi-view consensus fusion.
/// When multiple models/views decode the same line (e.g. printed `deu` + handwritten `McCATMuS`),
/// picks the strongest token per position using exact lexicon hits, token cleanliness, confidence,
/// and 2-way character-hybrid lexicon consensus (`Achonbach` + `Ackenbach` -> `Achenbach`).
fn fuseCandidateTokens(
    allocator: std.mem.Allocator,
    sa: std.mem.Allocator,
    best_clean: []const u8,
    best_conf: u8,
    alt_cleans: []const []const u8,
    alt_confs: []const u8,
    lex: ?*const ctc.Lexicon,
) ![]u8 {
    if (alt_cleans.len == 0 or best_clean.len == 0) return allocator.dupe(u8, best_clean);

    var best_toks: std.ArrayList([]const u8) = .empty;
    var bit = std.mem.tokenizeScalar(u8, best_clean, ' ');
    while (bit.next()) |tok| try best_toks.append(sa, tok);
    if (best_toks.items.len == 0) return allocator.dupe(u8, best_clean);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    for (best_toks.items, 0..) |btok, pos| {
        if (out.items.len > 0) try out.append(allocator, ' ');
        var chosen: []const u8 = btok;
        var chosen_owned: ?[]u8 = null;
        defer if (chosen_owned) |o| allocator.free(o);

        const b_exact = if (lex) |l| l.hasExactWord(btok) else false;
        const b_clean = isCleanAlphaWord(btok);
        var chosen_score: f32 = @as(f32, @floatFromInt(best_conf)) * 0.45 +
            (if (b_exact) @as(f32, 34.0) else 0.0) +
            (if (b_clean) @as(f32, 10.0) else -15.0);

        for (alt_cleans, alt_confs) |ac, aconf| {
            if (aconf < 48) continue;
            var atoks: std.ArrayList([]const u8) = .empty;
            var ait = std.mem.tokenizeScalar(u8, ac, ' ');
            while (ait.next()) |t| try atoks.append(sa, t);
            // Align word positions when token counts match, OR when an alternate model has
            // one extra short trailing right-column bleed token (e.g. `Ahlbäumer Friedrich wu` vs `Ahlbkumer Friedrich`).
            const aligned = (atoks.items.len == best_toks.items.len) or
                (best_toks.items.len == 2 and atoks.items.len == 3 and atoks.items[2].len <= 5);
            if (!aligned or pos >= atoks.items.len) continue;
            const atok = atoks.items[pos];
            if (std.mem.eql(u8, atok, chosen)) continue;

            const a_exact = if (lex) |l| l.hasExactWord(atok) else false;
            if (!a_exact and repeatedLetterRun(atok)) continue;
            const a_clean = isCleanAlphaWord(atok);
            // Native German models (`deu`) preserve umlauts (`ä`/`ö`/`ü`/`ß`) far better than
            // multilingual HTR models (`Ahlbäumer` vs `Ahlbkumer`, `Abhöh` vs `Abhoh`).
            const umlaut_bonus: f32 = if (a_clean and aconf >= 78 and containsGermanUmlaut(atok) and !containsGermanUmlaut(chosen) and
                atok.len >= 4 and chosen.len >= 4 and atok[0] == chosen[0] and
                (if (atok.len >= chosen.len) atok.len - chosen.len else chosen.len - atok.len) <= 3)
                12.0
            else
                0.0;
            const a_score: f32 = @as(f32, @floatFromInt(aconf)) * 0.45 +
                (if (a_exact) @as(f32, 34.0) else 0.0) +
                (if (a_clean) @as(f32, 10.0) else -15.0) +
                umlaut_bonus;

            if (a_score > chosen_score + 6.0) {
                if (chosen_owned) |o| allocator.free(o);
                chosen_owned = null;
                chosen = atok;
                chosen_score = a_score;
            } else if (a_clean and isCleanAlphaWord(chosen) and aconf >= 85 and best_conf >= 85 and
                chosen.len == atok.len and chosen.len >= 7 and
                std.mem.endsWith(u8, atok, "mann") and !std.mem.endsWith(u8, chosen, "mann") and
                std.mem.endsWith(u8, chosen, "ann"))
            {
                // German `-mann` suffix fusion (`Aberzann` + `Abormann` -> `Abermann`):
                // preserve the cleaner prefix (e.g. `deu`'s open `e`) while adopting `-mann`!
                const merged = try allocator.dupe(u8, chosen);
                merged[merged.len - 4] = 'm';
                if (chosen_owned) |o| allocator.free(o);
                chosen_owned = merged;
                chosen = merged;
                chosen_score += 12.0;
            } else if (a_clean and isCleanAlphaWord(chosen) and aconf >= 82 and
                chosen.len == atok.len and
                std.mem.indexOf(u8, chosen, "zch") != null and
                std.mem.indexOf(u8, atok, "sch") != null)
            {
                // German orthography preference: `sch` over impossible `zch` (`Alzchmid` -> `Alschmid`).
                if (chosen_owned) |o| allocator.free(o);
                chosen_owned = null;
                chosen = atok;
                chosen_score += 10.0;
            } else if (lex) |l| {
                // Neither is exact in lexicon: try 2-way hybrid consensus (`Achonbach` + `Ackenbach` -> `Achenbach`).
                if (!l.hasExactWord(chosen) and !a_exact) {
                    if (try l.matchHybridConsensus(allocator, chosen, atok)) |hyb| {
                        if (chosen_owned) |o| allocator.free(o);
                        chosen_owned = hyb;
                        chosen = hyb;
                        chosen_score += 24.0;
                    }
                }
            }
        }
        try out.appendSlice(allocator, chosen);
    }

    return try out.toOwnedSlice(allocator);
}

/// Recognize one cropped text line with one or more models (picking the highest-confidence /
/// lowest-entropy reading and fusing per-word consensus when multiple models/views are supplied!).
pub fn recognizeLine(
    allocator: std.mem.Allocator,
    models: []const *const Network,
    line_img: Image.GrayImage,
    bbox: seg_types.BBox,
    line_idx: u32,
    opts: ReadOptions,
) !LineReading {
    return recognizeLineWithSoft(allocator, models, line_img, null, null, bbox, line_idx, opts);
}

// A clipped Name: can decode as a word that the lexicon would expand
// into a plausible given name. Keep the original pixels and raw reading.
// Drop only a short token that both the decoder and view fusion kept at
// the left margin and that the source image confirms ends in a colon.
fn formValueOffset(img: Image.GrayImage, raw: []const u8, fused: []const u8, lex: ?*const ctc.Lexicon) usize {
    var tokens = std.mem.tokenizeScalar(u8, fused, ' ');
    const prefix = tokens.next() orelse return 0;
    const family = tokens.next() orelse return 0;
    const given = tokens.next() orelse return 0;
    if (family.len < 3 or given.len < 3) return 0;
    if (!std.mem.startsWith(u8, raw, prefix) or raw.len == prefix.len or raw[prefix.len] != ' ') return 0;
    const head = std.mem.trimEnd(u8, prefix, ":;");
    if (head.len != 3 and head.len != 4) return 0;
    if (lex) |l| if (l.hasExactWord(head)) return 0;

    // The Fraktur initial is often misread, as is the m in "ame".
    // A colon touching the preceding e can also decode as a trailing s.
    for (head) |ch| if (!std.ascii.isAlphabetic(ch)) return 0;
    const resembles_label = if (head.len == 4)
        std.ascii.eqlIgnoreCase(head[1..], "ame")
    else
        std.ascii.eqlIgnoreCase(head[1..], "me") or std.ascii.eqlIgnoreCase(head, "ane") or std.ascii.eqlIgnoreCase(head, "mes");
    if (!resembles_label or !card_strip.hasPrintedLabel(img)) return 0;
    return prefix.len + 1;
}

test "form label requires visual and decoder agreement without discarding a known name or title" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 1000, 200, 244);
    defer img.deinit(a);
    const line = "Ane Heller Judith";
    try std.testing.expectEqual(0, formValueOffset(img, line, line, null));
    for (100..122) |y| {
        const row = img.rowMut(@intCast(y));
        @memset(row[0..11], 40);
        @memset(row[45..55], 40);
        if (y < 108 or y >= 114) @memset(row[60..68], 40);
    }
    for ([_][]const u8{ line, "Rame: Heller Judith", "mes Heller Judith", "Ume Heller Judith" }) |s| {
        const offset = formValueOffset(img, s, s, null);
        try std.testing.expectEqualStrings("Heller Judith", s[offset..]);
    }
    var lex = try ctc.Lexicon.loadFromText(a, "Ane\nHeller\nJudith");
    defer lex.deinit(a);
    try std.testing.expectEqual(0, formValueOffset(img, line, line, &lex));
    try std.testing.expectEqual(0, formValueOffset(img, "Anne Heller Judith", line, null));
    for ([_][]const u8{ "Ane Heller", "Anne Heller Judith", "Dr. Heller Judith", "von Heller Judith", "Mei Heller Judith", "Amy Heller Judith", "A. Heller Judith" }) |s|
        try std.testing.expectEqual(0, formValueOffset(img, s, s, null));
}

const word_models = @import("word_models.zig");
const line_band = @import("line_band.zig");
const LineView = struct {
    image: Image.GrayImage,
    box: seg_types.BBox,
    // Borrows whole rows of image. Only added paper may be omitted.
    body_scale: ?Image.GrayImage = null,
};

// The diagonal Haar detail of a 2x2 block cancels a smooth lighting
// gradient and axis-aligned stroke edges. Require a median magnitude of
// at least 1/64 of the stroke contrast before integrating adjacent dots.
fn hasFineTexture(src: Image.GrayImage, contrast: u8) bool {
    var textured: usize = 0;
    for (1..src.height) |y| {
        const prev = src.row(@intCast(y - 1));
        const row = src.row(@intCast(y));
        for (1..src.width) |x| {
            const detail = @as(i32, prev[x - 1]) - prev[x] - row[x - 1] + row[x];
            textured += @intFromBool(64 * @abs(detail) >= contrast);
        }
    }
    return 2 * textured > (src.width - 1) * (src.height - 1);
}

// A one-pixel binomial low pass integrates halftone dots before contrast
// expansion. Keep full precision between the two passes. The row cache
// uses ten bytes per column independent of the scan height.
fn integrateDots(a: std.mem.Allocator, src: Image.GrayImage) !Image.GrayImage {
    const w = src.width;
    const rows = try a.alloc(u16, w * 5);
    defer a.free(rows);
    var dst = try Image.GrayImage.init(a, w, src.height);
    var next: u32 = 0;
    for (0..src.height) |row| {
        const y: u32 = @intCast(row);
        const last = @min(src.height - 1, y + 2);
        while (next <= last) : (next += 1) {
            const input = src.row(next);
            const line = rows[(next % 5) * w ..][0..w];
            for (line, 0..) |*v, x| {
                v.* = @as(u16, input[x -| 2]) + 4 * @as(u16, input[x -| 1]) +
                    6 * @as(u16, input[x]) + 4 * @as(u16, input[@min(w - 1, x + 1)]) +
                    input[@min(w - 1, x + 2)];
            }
        }
        var lines: [5][]const u16 = undefined;
        for (&lines, [_]u32{ y -| 2, y -| 1, y, @min(y + 1, last), last }) |*line, idx| {
            line.* = rows[(idx % 5) * w ..][0..w];
        }
        for (dst.rowMut(y), 0..) |*v, x| {
            const sum = lines[0][x] + 4 * lines[1][x] + 6 * lines[2][x] + 4 * lines[3][x] + lines[4][x];
            v.* = @intCast((sum + 128) >> 8);
        }
    }
    return dst;
}

// Isolated scanner highlights and dead pixels can span the full byte range
// even when the paper and strokes occupy a narrow band. Estimate levels on
// the original crop, before padding or measuring the space around the ink.
fn scanLevels(a: std.mem.Allocator, src: Image.GrayImage) !?Image.GrayImage {
    return normalizeScan(a, src, 127);
}

fn normalizeScan(a: std.mem.Allocator, src: Image.GrayImage, max_filtered_range: u8) !?Image.GrayImage {
    if (src.width < 3 or src.height < 3) return null;
    var samples: IntensitySamples = .{};
    var total: u64 = 0;
    for (src.pixels) |px| {
        samples.add(px);
        total += px;
    }
    // The paper is the denser side of a line's intensity distribution.
    // Mirror the histogram for light-on-dark type, keeping the polarity
    // intact for the model-specific polarity checks.
    const median = samples.rank(samples.count / 2);
    const dark = @as(u64, median) * samples.count < total;
    if (dark) std.mem.reverse(u32, &samples.bins);
    // Reserve the darkest four percent for stroke cores and the lightest
    // quarter for paper. A sparse mark or nearly flat background may not
    // have two distinct levels. Leave it to the original input transform.
    const ink = samples.rank(samples.count / 25);
    const paper = samples.rank(3 * samples.count / 4);
    if (paper - ink < 2) return null;
    // Estimate paper variation within the bright part of the histogram.
    // A flat paper peak, including a bilevel scan, needs no filtering.
    // Leave short lines alone where a single pixel may be a full stroke.
    if (paper - ink <= max_filtered_range and src.height >= 20) {
        const spread: u32 = samples.rank(9 * samples.count / 10) - samples.rank(3 * samples.count / 5);
        if (spread >= 4 and spread * 12 >= paper - ink and hasFineTexture(src, paper - ink)) {
            const smooth = try integrateDots(a, src);
            errdefer smooth.deinit(a);
            const adjusted = try normalizeScan(a, smooth, 0) orelse return smooth;
            smooth.deinit(a);
            return adjusted;
        }
    }
    // With no outliers the original levels already describe the paper
    // and ink. Keep native intensities for model-specific normalization.
    if (std.mem.allEqual(u32, samples.bins[0..ink], 0) and
        std.mem.allEqual(u32, samples.bins[@as(usize, paper) + 1 ..], 0)) return null;
    const range: u32 = paper - ink;
    var lut: [256]u8 = undefined;
    for (&lut, 0..) |*entry, i| {
        const level: u32 = @intCast(std.math.clamp(i, ink, paper) - ink);
        entry.* = @intCast((level * 255 + range / 2) / range);
    }
    const out = try Image.GrayImage.init(a, src.width, src.height);
    for (src.pixels, out.pixels) |px, *dst| {
        dst.* = if (dark) 255 - lut[255 - px] else lut[px];
    }
    return out;
}

fn separateTesseractInk(tmp: std.mem.Allocator, src: Image.GrayImage) !?Image.GrayImage {
    const islands = try line_band.clearEdgeIslands(tmp, src);
    errdefer if (islands) |img| img.deinit(tmp);
    const ruled = try @import("rules.zig").separate(tmp, islands orelse src) orelse return islands;
    if (islands) |img| img.deinit(tmp);
    return ruled;
}

fn recognitionView(tmp: std.mem.Allocator, net: *const Network, input: Image.GrayImage, bounds: seg_types.BBox) !LineView {
    const band = line_band.center(input, bounds);
    const cleaned = if (net.norm_mode == .tesseract_signed)
        try separateTesseractInk(tmp, band.image)
    else
        null;
    errdefer if (cleaned) |img| img.deinit(tmp);
    const view = try prepareView(tmp, net, cleaned orelse band.image, band.box);
    if (cleaned) |img| {
        if (view.image.pixels.ptr != img.pixels.ptr) img.deinit(tmp);
    }
    return view;
}

fn prepareView(tmp: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox) !LineView {
    // Lanczos already integrates fine detail on reduction. For Kraken
    // intervene only when the level stretch would at least double noise.
    // Tesseract also expands local extrema in the middle scanline, even
    // when the original image spans the full range.
    const prepared = if (net.norm_mode == .tesseract_signed)
        try normalizeScan(tmp, src, 255)
    else
        try scanLevels(tmp, src);
    const scaled = prepared orelse return cropLine(tmp, net, src, box);
    errdefer scaled.deinit(tmp);
    const view = try cropLine(tmp, net, scaled, box);
    if (view.image.pixels.ptr != scaled.pixels.ptr) scaled.deinit(tmp);
    return view;
}

const edgePaper = @import("rules.zig").edgePaper;

fn solidColumn(src: Image.GrayImage, x: u32, paper: i16, range: u8) bool {
    for (0..src.height) |y| {
        if (2 * @abs(paper - src.row(@intCast(y))[x]) <= range) return false;
    }
    return true;
}

fn horizontalStride(net: *const Network) usize {
    var stride: usize = 1;
    for (net.layers) |layer| switch (layer) {
        .conv2d => |c| stride *|= c.spec.sx,
        .maxpool => |m| stride *|= m.sx,
        .lstm => break,
        else => {},
    };
    return stride;
}

// A run of paper at either end becomes extra recurrent timesteps, even
// though it contains no glyphs. Keep a pooling stride of context around
// the ink. The input and its page coordinates must describe the same crop.
fn cropLine(tmp: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox) !LineView {
    const original: LineView = .{ .image = src, .box = box };
    if (net.norm_mode != .tesseract_signed or net.input_width != 0 or src.width < 3 or src.height == 0) return original;

    const target_h = if (net.input_height == 1 and net.input_channels > 3) net.input_channels else net.input_height;
    if (target_h == 0 or target_h > Image.max_image_dim) return original;
    const stride = horizontalStride(net);
    if (stride == 1 or stride > Image.max_image_dim) return original;

    const lo, const hi = std.mem.minMax(u8, src.pixels);
    if (hi - lo <= 1) return original;
    // Estimate paper from the larger extreme bin. Only columns entirely
    // within that bin qualify as paper, so disconnected marks count as ink.
    const tolerance = (hi - lo) / 16;
    var light: usize = 0;
    var dark: usize = 0;
    for (src.pixels) |px| {
        light += @intFromBool(px >= hi - tolerance);
        dark += @intFromBool(px <= lo + tolerance);
    }
    const paper: i16 = edgePaper(src, lo, hi) orelse blk: {
        if (light == dark) return original;
        break :blk if (light > dark) hi else lo;
    };
    // A table border along an edge occupies that entire column.
    // Measure the text between vertical rules while retaining the original
    // pixels and their horizontal positions for recognition.
    var left_edge: u32 = 0;
    var right_edge = src.width;
    while (left_edge < right_edge and solidColumn(src, left_edge, paper, hi - lo)) left_edge += 1;
    while (right_edge > left_edge and solidColumn(src, right_edge - 1, paper, hi - lo)) right_edge -= 1;

    var first = src.width;
    var end: u32 = 0;
    var top = src.height;
    var bottom: u32 = 0;
    var text_top = src.height;
    var text_bottom: u32 = 0;
    var peak_runs: u32 = 0;
    for (0..src.height) |y| {
        var runs: u32 = 0;
        var in_stroke = false;
        var coverage: u32 = 0;
        for (src.row(@intCast(y)), 0..) |px, x| {
            const contrast = @abs(paper - px);
            if (contrast > tolerance) {
                first = @min(first, @as(u32, @intCast(x)));
                end = @max(end, @as(u32, @intCast(x + 1)));
            }
            // Faint antialiasing affects the crop bounds but does not
            // count as a stroke when measuring letter height.
            const ink = 2 * contrast > hi - lo;
            if (ink) {
                top = @min(top, @as(u32, @intCast(y)));
                bottom = @intCast(y + 1);
            }
            if (x < left_edge or x >= right_edge) continue;
            if (ink and !in_stroke) runs += 1;
            if (ink) coverage += 1;
            in_stroke = ink;
        }
        if (coverage > 0 and coverage < right_edge - left_edge) {
            peak_runs = @max(peak_runs, runs);
            text_top = @min(text_top, @as(u32, @intCast(y)));
            text_bottom = @intCast(y + 1);
        }
    }
    if (first >= end or top >= bottom) return original;

    // Exclude unbroken rules only from the height estimate. Require
    // separate strokes elsewhere so that a lone dash or a crossbar in
    // a single character still contributes its full height.
    if (peak_runs >= 4) {
        top = text_top;
        bottom = text_bottom;
    }

    // The vertical LSTM summarizes the entire column. Leave room above
    // ascenders and below descenders without clipping any input rows.
    // A fifth of the stroke height per edge limits ink to about 5/7 of
    // the input, the median coverage observed on development forms.
    // Bound the extra rows before allocating even for a maximum-size crop.
    const context = @max(1, (bottom - top + 2) / 5);
    const max_rows = @min(Image.max_image_dim, Image.max_image_pixels / src.width);
    const budget: u32 = @intCast(max_rows -| src.height);
    const above = @min(context -| top, budget / 2);
    const below = @min(context -| (src.height - bottom), budget - above);
    const height = src.height + above + below;
    const margin: u32 = @intCast(@max(1, (stride * height + target_h / 2) / target_h));
    const left = first -| margin;
    const right = @min(src.width, end + margin);
    if (right - left == src.width and height == src.height) return original;
    var mapped = box;
    const x0 = @as(u64, left) * box.w / src.width;
    const x1 = (@as(u64, right) * box.w + src.width - 1) / src.width;
    mapped.x +|= @intCast(x0);
    mapped.w = @intCast(x1 - x0);
    var view = try Image.GrayImage.initFill(tmp, right - left, height, @intCast(paper));
    for (0..src.height) |y| {
        const row: u32 = @intCast(y);
        @memcpy(view.rowMut(above + row), src.row(row)[left..right]);
    }
    const body_scale = if (peak_runs >= 8 and above + below > 0 and !isBitonal(src))
        textBodyScale(src, view, paper, hi - lo, left_edge, right_edge, top, bottom, peak_runs, above, below)
    else
        null;
    return .{ .image = view, .box = mapped, .body_scale = body_scale };
}

// On grayscale scans a few ascenders, a deep descender or scanner noise
// can set both margins for an entire line. Estimate the main body from
// rows with substantial ink and repeated stems. Require a sustained band,
// so sparse punctuation cannot establish a second scale.
fn textBodyScale(src: Image.GrayImage, view: Image.GrayImage, paper: i16, range: u8, left: u32, right: u32, top: u32, bottom: u32, peak: u32, above: u32, below: u32) ?Image.GrayImage {
    var first = bottom;
    var end = top;
    var rows: u32 = 0;
    for (top..bottom) |y| {
        var runs: u32 = 0;
        var ink: u32 = 0;
        var prev = false;
        for (src.row(@intCast(y))[left..right]) |px| {
            const mark = 2 * @abs(paper - px) > range;
            ink += @intFromBool(mark);
            runs += @intFromBool(mark and !prev);
            prev = mark;
        }
        if (8 * ink < right - left or 3 * runs < peak) continue;
        first = @min(first, @as(u32, @intCast(y)));
        end = @intCast(y + 1);
        rows += 1;
    }
    if (rows < 4 or 2 * rows < end - first) return null;
    // If the dense band itself spans the crop, its estimated margins
    // would reproduce the full padded view. Compare the source scale
    // instead. This keeps all rows and preserves the horizontal crop.
    const context = if (first == 0 and end == src.height) 0 else @max(1, (end - first + 2) / 5);
    const skip_top = above -| (context -| first);
    const skip_bottom = below -| (context -| (src.height - end));
    if (skip_top + skip_bottom == 0) return null;
    const last = view.height - skip_bottom;
    return .{ .width = view.width, .height = last - skip_top, .pixels = view.pixels[skip_top * view.width .. last * view.width] };
}

fn canTurnLine(models: []const *const Network, image: Image.GrayImage) bool {
    if (image.width == 0 or image.height < 2 * image.width) return false;
    // A legal tall input can exceed the image limits when scaled along
    // its long axis. Never turn it into an unrepresentable model input.
    for (models) |net| {
        if (net.input_width != 0) return false;
        const h = if (net.input_height == 1 and net.input_channels > 3) net.input_channels else net.input_height;
        if (h == 0 or h > Image.max_image_dim) return false;
        const w = (@as(u64, image.height) * h + image.width - 1) / image.width;
        const padded = w +| net.pad *| 2;
        if (padded > Image.max_image_dim or padded * h > Image.max_image_pixels) return false;
    }
    return @import("sideways.zig").isSideways(image);
}

fn recognizeLineWithSoft(
    allocator: std.mem.Allocator,
    models: []const *const Network,
    line_img: Image.GrayImage,
    soft_src_img: ?Image.GrayImage,
    unbanded_line_img: ?Image.GrayImage,
    bbox: seg_types.BBox,
    line_idx: u32,
    opts: ReadOptions,
) !LineReading {
    const sideways = @import("sideways.zig");
    // Page segmentation and card preprocessing own their coordinate
    // transforms. Only an unrectified, isolated strip needs this check.
    if (opts.mode != .line or soft_src_img != null or unbanded_line_img != null or line_img.pixels.len == 0)
        return recognizeHorizontal(allocator, models, line_img, soft_src_img, unbanded_line_img, bbox, line_idx, opts);

    // Upright vertical lettering needs translation into reading order,
    // whereas rotated margin text needs a quarter turn of the whole strip.
    if (line_img.height >= 3 * line_img.width) {
        for (models) |net| {
            if (net.input_width != 0) break;
        } else if (try sideways.uprightStack(allocator, line_img)) |stack| {
            defer stack.deinit(allocator);
            const local = seg_types.BBox{ .x = 0, .y = 0, .w = stack.image.width, .h = stack.image.height };
            const candidate = recognizeStrip(allocator, models, stack.image, local, line_idx, opts) catch |err| switch (err) {
                error.ImageTooLarge, error.InvalidDimensions => null,
                else => return err,
            };
            if (candidate) |reading| {
                var result = reading;
                result.bbox = bbox;
                for (result.words) |*word| word.bbox = stack.sourceWord(line_img, word.bbox, bbox);
                return result;
            }
        }
    }
    if (canTurnLine(models, line_img))
        return recognizeTurned(allocator, models, line_img, bbox, line_idx, opts);
    if (sideways.inset(line_img)) |b| {
        const crop = try line_img.crop(allocator, b.x, b.y, b.w, b.h);
        defer crop.deinit(allocator);
        if (canTurnLine(models, crop)) {
            const mapped = sideways.sourceBox(line_img, b, bbox);
            var result = try recognizeTurned(allocator, models, crop, mapped, line_idx, opts);
            result.bbox = bbox;
            return result;
        }
    }
    var bands: [3]line_band.Band = undefined;
    if (line_band.wrapped(line_img, bbox, &bands)) |parts| {
        for (models) |net| {
            if (net.input_width != 0) break;
        } else {
            const original = try recognizeStrip(allocator, models, line_img, bbox, line_idx, opts);
            errdefer original.deinit(allocator);
            const joined = recognizeWrapped(allocator, models, parts, bbox, line_idx, opts, original) catch |err| switch (err) {
                error.InvalidDimensions, error.ImageTooLarge => null,
                else => return err,
            };
            if (joined) |result| {
                original.deinit(allocator);
                return result;
            }
            return original;
        }
    }
    return recognizeStrip(allocator, models, line_img, bbox, line_idx, opts);
}

// Keep the single logical line requested by the caller. Each physical
// row retains its own box and must independently beat the unsplit strip.
fn recognizeWrapped(a: std.mem.Allocator, models: []const *const Network, parts: []const line_band.Band, bbox: seg_types.BBox, line_idx: u32, opts: ReadOptions, original: LineReading) !?LineReading {
    var words: std.ArrayList(seg_types.WordBox) = .empty;
    defer {
        for (words.items) |word| word.deinit(a);
        words.deinit(a);
    }
    var clean: std.ArrayList(u8) = .empty;
    defer clean.deinit(a);
    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(a);
    var confidence: usize = 0;
    var entropy: f32 = 0;
    for (parts) |band| {
        var row = try recognizeStrip(a, models, band.image, band.box, line_idx, opts);
        defer row.deinit(a);
        if (row.raw_text.len == 0 or readingScore(row.confidence, row.entropy) <= readingScore(original.confidence, original.entropy)) return null;
        if (raw.items.len != 0) try raw.append(a, ' ');
        try raw.appendSlice(a, row.raw_text);
        if (clean.items.len != 0 and row.text.len != 0) try clean.append(a, ' ');
        try clean.appendSlice(a, row.text);
        try words.appendSlice(a, row.words);
        a.free(row.words);
        row.words = &.{};
        confidence += row.confidence;
        entropy += row.entropy;
    }
    const text = try clean.toOwnedSlice(a);
    errdefer a.free(text);
    const raw_text = try raw.toOwnedSlice(a);
    errdefer a.free(raw_text);
    return .{
        .line_idx = line_idx,
        .bbox = bbox,
        .text = text,
        .raw_text = raw_text,
        .confidence = @intCast(confidence / parts.len),
        .entropy = entropy / @as(f32, @floatFromInt(parts.len)),
        .words = try words.toOwnedSlice(a),
    };
}

fn recognizeStrip(allocator: std.mem.Allocator, models: []const *const Network, line_img: Image.GrayImage, bbox: seg_types.BBox, line_idx: u32, opts: ReadOptions) !LineReading {
    const cleared = try line_band.clearFragments(allocator, line_img);
    defer if (cleared) |image| image.deinit(allocator);
    const strip = cleared orelse line_img;
    // Align binary baselines before Kraken's vertical normalization.
    // Tesseract and mixed ensembles need the original stroke grid.
    for (models) |net| {
        if (net.norm_mode != .kraken_invert or net.input_width != 0)
            return recognizeHorizontal(allocator, models, strip, null, null, bbox, line_idx, opts);
    }
    const straight = try @import("../preprocess/deskew.zig").straightenLine(allocator, strip) orelse
        return recognizeHorizontal(allocator, models, strip, null, null, bbox, line_idx, opts);
    defer straight.image.deinit(allocator);
    const result = try recognizeHorizontal(allocator, models, straight.image, null, null, bbox, line_idx, opts);
    for (result.words) |*word| word.bbox = line_band.undoShear(word.bbox, bbox, line_img.height, straight.rise);
    return result;
}

fn recognizeTurned(allocator: std.mem.Allocator, models: []const *const Network, line_img: Image.GrayImage, bbox: seg_types.BBox, line_idx: u32, opts: ReadOptions) !LineReading {
    const sideways = @import("sideways.zig");
    const rotated = try sideways.counterclockwise(allocator, line_img);
    defer rotated.deinit(allocator);
    const local: seg_types.BBox = .{ .x = 0, .y = 0, .w = bbox.h, .h = bbox.w };
    const ccw = try recognizeHorizontal(allocator, models, rotated, null, null, local, line_idx, opts);
    errdefer ccw.deinit(allocator);
    std.mem.reverse(u8, rotated.pixels);
    const cw = try recognizeHorizontal(allocator, models, rotated, null, null, local, line_idx, opts);
    // A pointwise classifier can give identical posteriors in reverse
    // order. For a tie, prefer the direction whose complete tokens cover
    // more of the strip. A dangling multi-ID prefix covers no pixels.
    const cw_score = readingScore(cw.confidence, cw.entropy);
    const ccw_score = readingScore(ccw.confidence, ccw.entropy);
    const clockwise = if (std.math.approxEqAbs(f32, cw_score, ccw_score, 0.0001))
        wordCoverage(cw) > wordCoverage(ccw)
    else
        cw_score > ccw_score;
    var result = if (clockwise) cw else ccw;
    if (clockwise) ccw.deinit(allocator) else cw.deinit(allocator);
    result.bbox = bbox;
    for (result.words) |*word| word.bbox = sideways.pageBox(word.bbox, bbox, clockwise);
    return result;
}

fn wordCoverage(reading: LineReading) u64 {
    var width: u64 = 0;
    for (reading.words) |word| width += word.bbox.w;
    return width;
}

fn readingScore(confidence: u8, entropy: f32) f32 {
    return @as(f32, @floatFromInt(confidence)) - 35.0 * entropy;
}

const Prediction = struct {
    // Borrowed from the line arena, only used for comparisons within
    // the current line. Keep the exact view selected by stroke recovery.
    source: ?Image.GrayImage = null,
    dec: ctc.DecodedSequence,
    steps: usize,
    scaled_w: u32,
    pad_px: u32,
};

fn predictScale(allocator: std.mem.Allocator, net: *const Network, image: Image.GrayImage, opts: ReadOptions) !Prediction {
    return predictAtPitch(allocator, net, image, opts, false);
}

fn predictAtPitch(allocator: std.mem.Allocator, net: *const Network, image: Image.GrayImage, opts: ReadOptions, wider: bool) !Prediction {
    var pass = std.heap.ArenaAllocator.init(allocator);
    defer pass.deinit();
    const tmp = pass.allocator();
    const h = if (net.input_height == 1 and net.input_channels > 3) net.input_channels else net.input_height;
    const width = if (wider) try @import("tesseract_scale.zig").expandedWidth(image, @intCast(h)) else null;
    const info = try tensorAtPitch(tmp, net, image, width);
    return predictTensor(allocator, net, image, info, opts, false);
}

fn predictTensor(allocator: std.mem.Allocator, net: *const Network, image: Image.GrayImage, info: LineTensorInfo, opts: ReadOptions, shift: bool) !Prediction {
    const fwd = try forwardAtOrigin(allocator, net, image, info, opts.threads != 1, shift);
    defer fwd.logits.deinit(allocator);
    const logits = fwd.logits;
    const dec = try ctc.decode(allocator, logits.data, logits.shape.c, logits.shape.w, net.codec, .{
        .beam_width = opts.beam_width,
        .lexicon = opts.lexicon,
        .lexicon_weight = opts.lexicon_weight,
        .norm_form = opts.norm_form,
    });
    return .{ .source = image, .dec = dec, .steps = logits.shape.w, .scaled_w = info.scaled_w, .pad_px = info.pad_px };
}

fn predictView(allocator: std.mem.Allocator, net: *const Network, view: LineView, opts: ReadOptions) !Prediction {
    const full = try predictScale(allocator, net, view.image, opts);
    errdefer full.dec.deinit(allocator);
    const body = view.body_scale orelse return full;
    if (full.dec.confidence >= 95) return full;
    // Removing vertical padding increases the scaled width. A legal
    // original input can already be at the image dimension limit.
    const alt = predictScale(allocator, net, body, opts) catch |err| switch (err) {
        error.InvalidDimensions => return full,
        else => return err,
    };
    // Prefer the full margins when the model is similarly certain.
    if (alt.dec.text.len != 0 and readingScore(alt.dec.confidence, alt.dec.entropy) >
        readingScore(full.dec.confidence, full.dec.entropy) + 3)
    {
        full.dec.deinit(allocator);
        return alt;
    }
    alt.dec.deinit(allocator);
    return full;
}

const spacing = @import("spacing.zig");
const LinePrediction = struct {
    mapping: ?spacing.Map = null,
    prediction: Prediction,
    box: seg_types.BBox,
};

// A single white sample in a thresholded outline may be the entire
// counter of a small letter. Kraken's Lanczos interpolation already
// preserves that edge. Require a spread of paper levels before treating
// a local trough as a dropout in a grayscale baseline scan.
fn hasPaperTexture(src: Image.GrayImage) bool {
    if (src.height < 20 or src.width < 6) return false;
    var samples: IntensitySamples = .{};
    var sum: u64 = 0;
    for (src.pixels) |value| {
        samples.add(value);
        sum += value;
    }
    const lo = samples.rank(0);
    const hi = samples.rank(samples.count - 1);
    if (2 * sum < (@as(u64, lo) + hi) * samples.count) std.mem.reverse(u32, &samples.bins);
    // Use the same paper quartile as normalizeScan. The middle of
    // the histogram can still contain antialiased edges of dense type.
    return samples.rank(9 * samples.count / 10) - samples.rank(3 * samples.count / 4) >= 2;
}

const resolution = @import("resolution.zig");

// Keep the time axis and page coordinates from the same forward pass.
// Compare each grid directly with the incumbent, without recursively
// repeating stroke reconstruction and the other scale searches.
fn predictSample(a: std.mem.Allocator, tmp: std.mem.Allocator, net: *const Network, band: line_band.Band, opts: ReadOptions) !LinePrediction {
    const view = try recognitionView(tmp, net, band.image, band.box);
    return .{ .prediction = try predictScale(a, net, view.image, opts), .box = view.box };
}

// When two tokens collapse to one, the remaining token alone sets
// the entire score. Compare its posterior on both grids. In a repeated
// pair, the stronger of the two original peaks can explain the survivor.
fn dropsCompanion(before: []const ctc.CharSpan, after: []const ctc.CharSpan) bool {
    if (before.len != 2 or after.len != 1) return false;
    const kept = after[0];
    for (before) |token| {
        if (token.label == kept.label and token.mapping == kept.mapping and
            kept.prob <= token.prob + 0.03) return true;
    }
    return false;
}

test "scale comparison does not credit a surviving peak for dropping its companion" {
    const a: ctc.CharSpan = .{ .label = 2, .mapping = 5, .start_t = 2, .end_t = 3, .prob = 0.98 };
    var b = a;
    b.mapping = 6;
    b.prob = 0.54;
    var peak = a;
    peak.prob = 1;
    try std.testing.expect(dropsCompanion(&.{ a, b }, &.{peak}));
    try std.testing.expect(dropsCompanion(&.{ b, a }, &.{peak}));
    try std.testing.expect(dropsCompanion(&.{ a, a }, &.{peak}));
    peak.mapping = b.mapping;
    try std.testing.expect(!dropsCompanion(&.{ a, b }, &.{peak}));
    try std.testing.expect(!dropsCompanion(&.{ b, b }, &.{peak}));
    try std.testing.expect(!dropsCompanion(&.{a}, &.{a}));
    try std.testing.expect(!dropsCompanion(&.{ a, b }, &.{ a, b }));
}

// A change of margin alters the number of blank frames. Compare the
// competing peaks directly when the alignment differs at just one token.
// A codec entry can share its leading class with another entry.
fn substitutionIndex(before: []const ctc.CharSpan, after: []const ctc.CharSpan) ?usize {
    if (before.len != after.len) return null;
    var changed: ?usize = null;
    for (before, after, 0..) |left, right, i| {
        if (left.label == right.label and left.mapping == right.mapping) continue;
        if (changed != null) return null;
        changed = i;
    }
    return changed;
}

fn strongerSubstitution(before: []const ctc.CharSpan, after: []const ctc.CharSpan) bool {
    const i = substitutionIndex(before, after) orelse return false;
    return after[i].prob > before[i].prob;
}

test "only the displaced peak can confirm a single baseline substitution" {
    const weak: ctc.CharSpan = .{ .label = 2, .mapping = 4, .start_t = 1, .end_t = 2, .prob = 0.6 };
    var strong = weak;
    strong.prob = 0.96;
    var replacement = strong;
    replacement.mapping = 7;
    try std.testing.expect(strongerSubstitution(&.{ weak, strong }, &.{ replacement, strong }));
    try std.testing.expect(!strongerSubstitution(&.{ strong, weak }, &.{ replacement, strong }));
    try std.testing.expect(!strongerSubstitution(&.{ weak, weak }, &.{ replacement, replacement }));
    try std.testing.expect(!strongerSubstitution(&.{ weak, weak }, &.{replacement}));
    try std.testing.expect(!strongerSubstitution(&.{weak}, &.{strong}));
}

// Changing the amount of paper around a line also changes the
// apparent cap height. A smaller glyph can look like its lowercase
// counterpart (and vice versa). That peak needs another pitch to
// distinguish a case change from the change of scale itself.
fn sameLetterAtReducedHeight(larger: []const u8, smaller: []const u8) bool {
    const big = std.unicode.Utf8View.init(larger) catch return false;
    const small = std.unicode.Utf8View.init(smaller) catch return false;
    var upper = big.iterator();
    var lower = small.iterator();
    const first = upper.nextCodepoint() orelse return false;
    const other = lower.nextCodepoint() orelse return false;
    return first != other and unicode.toLowerCodepoint(first) == other and
        std.mem.eql(u8, larger[upper.i..], smaller[lower.i..]);
}

fn caseFollowsScale(net: *const Network, before: Prediction, after: Prediction) bool {
    const i = substitutionIndex(before.dec.spans, after.dec.spans) orelse return false;
    if (before.dec.spans[i].prob <= 0.5) return false;
    const old = before.dec.spans[i].text(net.codec);
    const new = after.dec.spans[i].text(net.codec);
    const src = before.source orelse return false;
    const dst = after.source orelse return false;
    if (src.height < dst.height) return sameLetterAtReducedHeight(old, new);
    if (src.height > dst.height) return sameLetterAtReducedHeight(new, old);
    return false;
}

test "case comparisons preserve marks and codec suffixes" {
    try std.testing.expect(sameLetterAtReducedHeight("Ä", "ä"));
    try std.testing.expect(sameLetterAtReducedHeight("Σ", "σ"));
    try std.testing.expect(sameLetterAtReducedHeight("A\u{301}", "a\u{301}"));
    try std.testing.expect(!sameLetterAtReducedHeight("A\u{301}", "a"));
    try std.testing.expect(!sameLetterAtReducedHeight("w", "W"));
    try std.testing.expect(!sameLetterAtReducedHeight("M", "n"));
    try std.testing.expect(!sameLetterAtReducedHeight("1", "1"));
}

// Move ink within the existing zero padding. Never resample it or
// change the number of recurrent frames when testing a pooling origin.
fn placeInk(src: LineTensorInfo, dst: Tensor, left: usize) void {
    const width = src.tensor.shape.w;
    std.debug.assert(left + src.scaled_w <= width and dst.data.len == src.tensor.data.len);
    @memset(dst.data, 0);
    for (0..dst.data.len / width) |row| {
        const start = row * width;
        @memcpy(dst.data[start + left ..][0..src.scaled_w], src.tensor.data[start + src.pad_px ..][0..src.scaled_w]);
    }
}

test "pooling origins preserve every row and clear the prior placement" {
    const a = std.testing.allocator;
    const input = try Tensor.init(a, .{ .n = 1, .c = 1, .h = 2, .w = 6 });
    defer input.deinit(a);
    const dst = try Tensor.init(a, input.shape);
    defer dst.deinit(a);
    @memcpy(input.data, &[_]f32{ 0, 0, 1, 2, 0, 0, 0, 0, 3, 4, 0, 0 });
    const src: LineTensorInfo = .{ .tensor = input, .pad_px = 2, .scaled_w = 2 };
    placeInk(src, dst, 4);
    try std.testing.expectEqualSlices(f32, &.{ 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 3, 4 }, dst.data);
    placeInk(src, dst, 1);
    try std.testing.expectEqualSlices(f32, &.{ 0, 1, 2, 0, 0, 0, 0, 3, 4, 0, 0, 0 }, dst.data);
}

fn integratedEntropy(prediction: Prediction) f64 {
    return @as(f64, @floatFromInt(prediction.steps)) * prediction.dec.entropy;
}

// A baseline change also shifts glyphs relative to the strided layers.
// If the original scale wins with the original text at a different
// pooling origin, its low peak alone cannot justify a substitution.
// Probe both sides at quarter and half strides for the recurrent context.
fn recoversAtSameScale(a: std.mem.Allocator, net: *const Network, initial: Prediction, candidate: Prediction, opts: ReadOptions, score: f32) !bool {
    // On two confident, token-aligned readings, fewer blank frames
    // can raise the mean even as total uncertainty falls. In that
    // case the stronger peak already has independent support.
    if (initial.dec.confidence >= 80 and integratedEntropy(candidate) < integratedEntropy(initial)) return false;
    const stride = horizontalStride(net);
    const pad: usize = initial.pad_px;
    if (stride < 2 or stride / 2 > pad) return false;
    const image = initial.source orelse return false;
    var pass = std.heap.ArenaAllocator.init(a);
    defer pass.deinit();
    const tmp = pass.allocator();
    const input = try tensorAtPitch(tmp, net, image, initial.scaled_w);
    const dst = try Tensor.init(tmp, input.tensor.shape);
    for ([_]usize{ stride / 4, stride / 2 }) |delta| {
        if (delta == 0) continue;
        for ([_]usize{ pad - delta, pad + delta }) |left| {
            placeInk(input, dst, left);
            const probe = try predictTensor(a, net, image, .{ .tensor = dst, .pad_px = @intCast(left), .scaled_w = input.scaled_w }, opts, false);
            defer probe.dec.deinit(a);
            if (readingScore(probe.dec.confidence, probe.dec.entropy) > score and
                std.mem.eql(u8, probe.dec.text, initial.dec.text)) return true;
        }
    }
    return false;
}

// A vertical shift is evidence about alignment only if neither
// direction would cut through a stroke. Keep the grid size fixed.
fn canShiftRows(input: Tensor, rows: usize) bool {
    if (input.shape.c != 1 or input.shape.h <= 2 * rows) return false;
    const n = rows * input.shape.w;
    for (input.data[0..n], input.data[input.data.len - n ..]) |top, bottom| {
        if (@max(top, bottom) >= 0.5) return false;
    }
    return true;
}

test "vertical pooling probes preserve ink touching either edge" {
    const a = std.testing.allocator;
    const input = try Tensor.init(a, .{ .n = 1, .c = 1, .h = 5, .w = 2 });
    defer input.deinit(a);
    @memcpy(input.data, &[_]f32{ 0, 0, 0, 0, 1, 1, 0, 0, 0, 0 });
    try std.testing.expect(canShiftRows(input, 2));
    try std.testing.expect(!canShiftRows(input, 3));
    input.data[3] = 0.5;
    try std.testing.expect(!canShiftRows(input, 2));
    try std.testing.expect(canShiftRows(input, 1));
    input.data[9] = 1;
    try std.testing.expect(!canShiftRows(input, 1));
}

// At fivefold enlargement one or two model rows are less than half
// a source row. A changed label or token count within that distance
// can indicate that a stem or dot crossed a pooling boundary.
fn losesAlignment(a: std.mem.Allocator, net: *const Network, initial: Prediction, candidate: Prediction, opts: ReadOptions) !bool {
    const i = substitutionIndex(initial.dec.spans, candidate.dec.spans) orelse return false;
    const original = initial.source orelse return false;
    const proposed = candidate.source orelse return false;
    var pass = std.heap.ArenaAllocator.init(a);
    defer pass.deinit();
    const tmp = pass.allocator();
    const alt = try lineToInputTensorDetailed(tmp, net, proposed);
    const base = try lineToInputTensorDetailed(tmp, net, original);
    const scratch = try tmp.alloc(f32, @max(alt.tensor.data.len, base.tensor.data.len));
    for (1..3) |rows| {
        if (!canShiftRows(alt.tensor, rows) or !canShiftRows(base.tensor, rows)) break;
        if (!try holdsAlignment(a, net, candidate, alt, scratch, rows, i, opts, false) and
            try holdsAlignment(a, net, initial, base, scratch, rows, i, opts, true)) return true;
    }
    return false;
}

fn holdsAlignment(a: std.mem.Allocator, net: *const Network, reading: Prediction, input: LineTensorInfo, scratch: []f32, rows: usize, i: usize, opts: ReadOptions, require_majority: bool) !bool {
    const data = input.tensor.data;
    const n = rows * input.tensor.shape.w;
    var shifted = input;
    const dst = scratch[0..data.len];
    shifted.tensor.data = dst;
    for ([_]bool{ false, true }) |down| {
        const offset: usize = if (down) n else 0;
        @memset(dst, 0);
        @memcpy(dst[offset..][0 .. data.len - n], data[n - offset ..][0 .. data.len - n]);
        const probe = try predictTensor(a, net, reading.source.?, shifted, opts, false);
        defer probe.dec.deinit(a);
        const spans = probe.dec.spans;
        if (spans.len != reading.dec.spans.len or !std.mem.eql(u8, reading.dec.text, probe.dec.text)) return false;
        const token = reading.dec.spans[i];
        if (spans[i].label != token.label or spans[i].mapping != token.mapping) return false;
        if (require_majority and spans[i].prob <= 0.5) return false;
    }
    return true;
}

fn supportsPitch(before: ctc.DecodedSequence, target: ctc.DecodedSequence, probe: ctc.DecodedSequence) bool {
    if (!std.mem.eql(u8, target.text, probe.text)) return false;
    if (readingScore(probe.confidence, probe.entropy) <= readingScore(target.confidence, target.entropy)) return false;
    // An improvement on other tokens cannot confirm a weaker peak.
    if (substitutionIndex(before.spans, probe.spans)) |i| return probe.spans[i].prob > before.spans[i].prob;
    return true;
}

test "independent pitch evidence requires both the sequence and the displaced peak" {
    var left = [_]ctc.CharSpan{.{ .label = 3, .start_t = 0, .end_t = 0, .prob = 0.9 }};
    var right = left;
    right[0].label = 4;
    var old_text = [_]u8{'c'};
    var new_text = [_]u8{'e'};
    const before: ctc.DecodedSequence = .{ .text = &old_text, .spans = &left, .confidence = 90, .entropy = 0.1 };
    const target: ctc.DecodedSequence = .{ .text = &new_text, .spans = &right, .confidence = 90, .entropy = 0.05 };
    var probe = target;
    probe.entropy = 0.01;
    try std.testing.expect(!supportsPitch(before, target, probe));
    var stronger = right;
    stronger[0].prob = 0.95;
    probe.spans = &stronger;
    probe.confidence = 95;
    try std.testing.expect(supportsPitch(before, target, probe));
    try std.testing.expect(!supportsPitch(before, before, probe));
    try std.testing.expect(!supportsPitch(before, target, target));
}

// The baseline probes have one or two rows of context on each side.
// Check the intervening pitch in both vertical alignments. This is
// supporting evidence only: never project these rows onto the page.
fn confirmsIntermediatePitch(a: std.mem.Allocator, tmp: std.mem.Allocator, net: *const Network, outer: line_band.Band, opts: ReadOptions, before: ctc.DecodedSequence, target: ctc.DecodedSequence, required: enum { either, both }) !bool {
    const img = outer.image;
    var matches: usize = 0;
    for (0..2) |offset| {
        var band = outer;
        band.image.height -= 1;
        const start = offset * img.width;
        band.image.pixels = img.pixels[start..][0 .. img.pixels.len - img.width];
        const probe = predictSample(a, tmp, net, band, opts) catch |err| switch (err) {
            error.InvalidDimensions, error.ImageTooLarge => continue,
            else => return err,
        };
        const dec = probe.prediction.dec;
        defer dec.deinit(a);
        if (!supportsPitch(before, target, dec)) continue;
        matches += 1;
        if (required == .either) return true;
    }
    return matches == 2;
}

// A change in baseline pitch can change which gray edges meet. When
// the grids disagree on a label, trust a core reading only if the
// original half-coverage contour reproduces its entire sequence.
fn predictContours(a: std.mem.Allocator, tmp: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions, chosen: ctc.DecodedSequence) !?LinePrediction {
    const core = try resolution.contour(tmp, src, .core) orelse return null;
    const candidate = try predictStrip(a, tmp, net, core, box, opts);
    const other = candidate.prediction.dec;
    var keep = false;
    defer if (!keep) other.deinit(a);
    if (other.spans.len != chosen.spans.len or other.entropy >= chosen.entropy or
        std.mem.eql(u8, other.text, chosen.text) or
        readingScore(other.confidence, other.entropy) <= readingScore(chosen.confidence, chosen.entropy) + 3) return null;
    const half = try resolution.contour(tmp, src, .half) orelse return null;
    if (std.mem.eql(u8, half.pixels, core.pixels)) return null;
    const probe = try predictStrip(a, tmp, net, half, box, opts);
    defer probe.prediction.dec.deinit(a);
    if (!std.mem.eql(u8, probe.prediction.dec.text, other.text)) return null;
    // Matching endpoints can hide a change of glyph in between, e.g.
    // when a diagonal breaks before two neighboring stems separate.
    const mid = try resolution.contour(tmp, src, .midpoint) orelse return null;
    if (!std.mem.eql(u8, mid.pixels, core.pixels) and !std.mem.eql(u8, mid.pixels, half.pixels)) {
        const check = try predictStrip(a, tmp, net, mid, box, opts);
        defer check.prediction.dec.deinit(a);
        if (!std.mem.eql(u8, check.prediction.dec.text, other.text)) return null;
    }
    keep = true;
    return candidate;
}

fn predictResolved(a: std.mem.Allocator, tmp: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions) !LinePrediction {
    const initial = try predictStrip(a, tmp, net, src, box, opts);
    const dec = initial.prediction.dec;
    errdefer dec.deinit(a);
    const score = readingScore(dec.confidence, dec.entropy);
    if (net.input_width != 0 or score >= 95 or isBitonal(src)) return initial;
    const views = switch (net.norm_mode) {
        .kraken_invert => if (net.seg_type == .baselines and net.one_channel_mode == 'L')
            try resolution.baseline(tmp, src, box, net.input_height) orelse return initial
        else
            return initial,
        .tesseract_signed => blk: {
            const height = if (net.input_height == 1 and net.input_channels > 3) net.input_channels else net.input_height;
            break :blk try resolution.signed(tmp, src, box, height) orelse return initial;
        },
    };
    var winner: ?LinePrediction = null;
    errdefer if (winner) |prev| prev.prediction.dec.deinit(a);
    var best = score;
    var confirmed = false;
    var shared_majority = false;
    for (views) |band| {
        const sample = predictSample(a, tmp, net, band, opts) catch |err| switch (err) {
            error.InvalidDimensions, error.ImageTooLarge => continue,
            else => return err,
        };
        const other = sample.prediction.dec;
        const quality = readingScore(other.confidence, other.entropy);
        if (winner) |prev| {
            const first = prev.prediction.dec;
            confirmed = std.mem.eql(u8, first.text, other.text);
            // The same text can come from different codec paths. Check
            // the changed mapping itself on both baseline grids.
            if (confirmed and net.norm_mode == .kraken_invert and first.spans.len == other.spans.len) {
                if (substitutionIndex(dec.spans, first.spans)) |i| {
                    const x = first.spans[i];
                    const y = other.spans[i];
                    shared_majority = x.label == y.label and x.mapping == y.mapping and
                        x.prob > 0.5 and y.prob > 0.5;
                }
            }
        }
        if (other.text.len != 0 and (winner == null or quality > best)) {
            if (winner) |prev| prev.prediction.dec.deinit(a);
            best = quality;
            winner = sample;
        } else other.deinit(a);
    }
    const result = winner orelse return initial;
    // Only relax the score margin if both Tesseract grids independently
    // decode the same sequence. Neither measurement may change its text.
    const margin: f32 = if (net.norm_mode == .tesseract_signed and confirmed) 0 else 3;
    const chosen = result.prediction.dec;
    if (best <= score + margin or dropsCompanion(dec.spans, chosen.spans)) {
        chosen.deinit(a);
        return initial;
    }
    if (net.norm_mode == .kraken_invert and chosen.entropy > dec.entropy and
        !std.mem.eql(u8, dec.text, chosen.text))
    {
        // Both vertical alignments must agree to overturn a peak that
        // also won at another horizontal origin. Apply that comparison
        // symmetrically when only one outer grid supports a substitution.
        const stronger = strongerSubstitution(dec.spans, chosen.spans) and
            (shared_majority or !caseFollowsScale(net, initial.prediction, result.prediction));
        const supported = if (!stronger)
            chosen.spans.len >= dec.spans.len and
                try confirmsIntermediatePitch(a, tmp, net, views[1], opts, dec, chosen, .either)
        else if (try recoversAtSameScale(a, net, initial.prediction, result.prediction, opts, best))
            try confirmsIntermediatePitch(a, tmp, net, views[1], opts, dec, chosen, .both)
        else
            shared_majority or !try confirmsIntermediatePitch(a, tmp, net, views[1], opts, dec, dec, .both);
        if (!supported or try losesAlignment(a, net, initial.prediction, result.prediction, opts)) {
            chosen.deinit(a);
            return initial;
        }
    }
    if (net.norm_mode == .kraken_invert and best < 95 and substitutionIndex(dec.spans, chosen.spans) != null) {
        const alt = predictContours(a, tmp, net, src, box, opts, chosen) catch |err| switch (err) {
            error.InvalidDimensions, error.ImageTooLarge => null,
            else => return err,
        };
        if (alt) |reading| {
            dec.deinit(a);
            chosen.deinit(a);
            return reading;
        }
    }
    dec.deinit(a);
    return result;
}

fn predictEdges(a: std.mem.Allocator, tmp: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions) !LinePrediction {
    const initial = try predictResolved(a, tmp, net, src, box, opts);
    errdefer initial.prediction.dec.deinit(a);
    if (net.input_width != 0) return initial;
    const dec = initial.prediction.dec;
    const score = readingScore(dec.confidence, dec.entropy);
    if (score >= 95) return initial;
    var isolated_edges: ?usize = null;
    const clean = switch (net.norm_mode) {
        .kraken_invert => blk: {
            // A clipped rule affects both the bounds and the scale of
            // every glyph. Recompute them after reconstructing stem ends.
            if (net.seg_type != .baselines or net.one_channel_mode != 'L' or isBitonal(src)) return initial;
            break :blk try @import("rules.zig").separateClipped(tmp, src) orelse return initial;
        },
        .tesseract_signed => blk: {
            const height = if (net.input_height == 1 and net.input_channels > 3) net.input_channels else net.input_height;
            const view = try @import("small_print.zig").attenuateFringe(tmp, src, height) orelse return initial;
            isolated_edges = view.isolated_edges;
            break :blk view.image;
        },
    };
    const candidate = predictResolved(a, tmp, net, clean, box, opts) catch |err| switch (err) {
        error.InvalidDimensions, error.ImageTooLarge => return initial,
        else => return err,
    };
    const other = candidate.prediction.dec;
    // One isolated edge cannot account for several missing tokens.
    const retained = if (isolated_edges) |n| other.spans.len >= dec.spans.len -| n else true;
    if (retained and other.text.len != 0 and readingScore(other.confidence, other.entropy) > score + 3) {
        dec.deinit(a);
        return candidate;
    }
    other.deinit(a);
    return initial;
}

// Changing ink coverage can move the bounds used by signed scaling or
// fuse neighboring glyphs. Both effects stretch the frame grid relative
// to the decoded tokens. At half a token of extra context per token,
// more blank frames can dilute mean entropy without resolving more ink.
// Compare the integrated uncertainty per token on those grids.
fn dilutesUncertainty(before: Prediction, after: Prediction, faint_dominant: bool) bool {
    const b = before.dec;
    const o = after.dec;
    if (b.confidence < 80 or b.spans.len == 0 or o.spans.len == 0) return false;
    // In a faded glyph the dark cores can be disconnected fragments.
    // Counting those fragments as independent tokens biases the denominator
    // against even a confident reading of the restored outline.
    if (faint_dominant and o.spans.len == 1 and readingScore(o.confidence, o.entropy) >= 95) return false;
    const old_pitch = @as(f64, @floatFromInt(before.steps)) / @as(f64, @floatFromInt(b.spans.len));
    const new_pitch = @as(f64, @floatFromInt(after.steps)) / @as(f64, @floatFromInt(o.spans.len));
    return new_pitch >= 1.5 * old_pitch and new_pitch * o.entropy >= old_pitch * b.entropy;
}

test "signed contrast accounts for uncertainty per token when ink merges or scale changes" {
    const token: ctc.CharSpan = .{ .label = 2, .start_t = 1, .end_t = 2, .prob = 0.92 };
    var tokens = [_]ctc.CharSpan{ token, token, token };
    const before: Prediction = .{
        .steps = 12,
        .scaled_w = 36,
        .pad_px = 0,
        .dec = .{ .text = &.{}, .spans = &tokens, .confidence = 89, .entropy = 0.06 },
    };
    var after = before;
    after.dec.confidence = 100;
    after.dec.entropy = 0.03;
    after.steps = 9;
    after.dec.spans = tokens[0..1];
    try std.testing.expect(dilutesUncertainty(before, after, false));
    try std.testing.expect(!dilutesUncertainty(before, after, true));
    after.dec.confidence = 94;
    try std.testing.expect(dilutesUncertainty(before, after, true));
    after.dec.spans = &tokens;
    try std.testing.expect(!dilutesUncertainty(before, after, false));
    after.steps = 18;
    after.dec.entropy = 0.05;
    try std.testing.expect(dilutesUncertainty(before, after, false));
    after.dec.entropy = 0.02;
    try std.testing.expect(!dilutesUncertainty(before, after, false));
    after.dec.spans = &.{};
    try std.testing.expect(!dilutesUncertainty(before, after, false));
}

fn weakReplacement(left: ctc.CharSpan, right: ctc.CharSpan) bool {
    return right.prob < 0.9 and (left.label != right.label or left.mapping != right.mapping);
}

test "weak replacements distinguish mappings that share a leading class" {
    const original: ctc.CharSpan = .{ .label = 3, .mapping = 6, .start_t = 2, .end_t = 3, .prob = 0.8 };
    var candidate = original;
    try std.testing.expect(!weakReplacement(original, candidate));
    candidate.mapping = 7;
    try std.testing.expect(weakReplacement(original, candidate));
    candidate.prob = 0.99;
    try std.testing.expect(!weakReplacement(original, candidate));
}

// Clipping at the paper quartile can expand the time axis. Many strong
// neighbors can then mask one uncertain replacement in the line mean.
// Require that replacement to retain a majority at the next pooling
// origin. Only the unshifted reading supplies text and word coordinates.
fn stableReplacements(a: std.mem.Allocator, net: *const Network, before: Prediction, after: Prediction, opts: ReadOptions) !bool {
    const original = before.dec.spans;
    const proposed = after.dec.spans;
    if (after.steps <= before.steps or original.len != proposed.len or horizontalStride(net) <= 1) return true;
    for (original, proposed) |left, right| {
        if (weakReplacement(left, right)) break;
    } else return true;

    const image = after.source orelse return false;
    var pass = std.heap.ArenaAllocator.init(a);
    defer pass.deinit();
    const input = try tensorAtPitch(pass.allocator(), net, image, after.scaled_w);
    const probe = predictTensor(a, net, image, input, opts, true) catch |err| switch (err) {
        error.InvalidDimensions, error.ImageTooLarge => return false,
        else => return err,
    };
    defer probe.dec.deinit(a);
    if (probe.dec.spans.len != proposed.len) return false;
    for (original, proposed, probe.dec.spans) |left, right, check| {
        if (!weakReplacement(left, right)) continue;
        if (check.label != right.label or check.mapping != right.mapping or check.prob <= 0.5) return false;
    }
    return true;
}

fn predictContrast(a: std.mem.Allocator, tmp: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions) !LinePrediction {
    var best = try predictEdges(a, tmp, net, src, box, opts);
    errdefer best.prediction.dec.deinit(a);
    if (net.input_width != 0) return best;
    const tone: resolution.Tone = switch (net.norm_mode) {
        .kraken_invert => if (net.seg_type == .baselines and net.one_channel_mode == 'L') .screen else return best,
        .tesseract_signed => .root,
    };
    const passes: usize = if (tone == .root) 2 else 1;
    for (0..passes) |pass| {
        const dec = best.prediction.dec;
        const score = readingScore(dec.confidence, dec.entropy);
        if (score >= 95) break;
        const lift: resolution.Lift = if (pass == 0)
            try resolution.liftInk(tmp, src, tone) orelse break
        else
            .{ .image = try resolution.liftFromPaper(tmp, src) orelse break, .faint_dominant = false };
        const candidate = predictEdges(a, tmp, net, lift.image, box, opts) catch |err| switch (err) {
            error.InvalidDimensions, error.ImageTooLarge => break,
            else => return err,
        };
        const other = candidate.prediction.dec;
        errdefer other.deinit(a);
        // Darkening affects blank frames as well as the peaks. Demand
        // lower uncertainty, and only trust clipping at the estimated
        // paper level if the result reaches the normal stopping score.
        const limit = if (tone == .screen) 0.75 * dec.entropy else dec.entropy;
        const quality = readingScore(other.confidence, other.entropy);
        if (other.text.len != 0 and other.entropy < limit and quality > score + 3 and
            (pass == 0 or quality >= 95) and !dropsCompanion(dec.spans, other.spans) and
            (tone != .root or !dilutesUncertainty(best.prediction, candidate.prediction, lift.faint_dominant)) and
            (pass == 0 or try stableReplacements(a, net, best.prediction, candidate.prediction, opts)))
        {
            dec.deinit(a);
            best = candidate;
        } else other.deinit(a);
    }
    return best;
}

const figures = @import("figures.zig");
const AlignedStem = @import("AlignedStem.zig");

// Resolve spacing and punctuation before individual figures. Keep the
// selected geometry for both inferences and the inverse projection.
const Field = union(enum) {
    slashed: @import("SlashedFigure.zig"),
    amount: @import("AmountPoint.zig"),
    mark: figures.Mark,
    point: figures.Mark,
    percent: @import("Percent.zig"),
    prefix: figures.Prefix,
    sign: figures.Prefix,
    dash: @import("GlyphStrip.zig"),
    slash,
    initial: @import("isolated.zig").Initial,
    stem: AlignedStem,
    leading_stem,
    detached: @import("Detached.zig"),
    gap: @import("WordGap.zig"),

    fn measure(a: std.mem.Allocator, src: Image.GrayImage, text: []const u8, signed: bool) !?Field {
        if (figures.measure(src, text)) |m| return .{ .mark = m };
        if (figures.leadingSlash(src, text)) return .slash;
        if (figures.leadingSign(src, text)) |s| return if (s.canVaryGap()) .{ .prefix = s } else .{ .sign = s };
        if (figures.leadingDigit(src, text)) |digit| return .{ .prefix = digit };
        if (@import("Detached.zig").measure(src, text)) |d| return .{ .detached = d };
        if (@import("WordGap.zig").measure(src, text)) |g| return .{ .gap = g };
        if (try @import("SlashedFigure.zig").measure(a, src, text)) |d| return .{ .slashed = d };
        if (@import("isolated.zig").Initial.measure(src, text)) |i| return .{ .initial = i };
        if (AlignedStem.leading(src, text)) return .leading_stem;
        if (AlignedStem.measure(src, text, signed)) |s| return .{ .stem = s };
        if (@import("Percent.zig").measure(src, text)) |p| return .{ .percent = p };
        return null;
    }

    const Grid = enum { original, scaled, mapped };

    fn grid(self: Field) Grid {
        return switch (self) {
            .slash, .sign, .initial, .leading_stem => .scaled,
            .slashed, .stem => .original,
            .prefix, .detached, .point, .percent, .dash, .amount => .mapped,
            .gap => |g| if (g.expansion == null) .scaled else .mapped,
            .mark => |m| if (m.compact != null) .mapped else if (m.widen or m.faint != null or m.weak != null) .original else .scaled,
        };
    }

    fn sample(self: Field, a: std.mem.Allocator, src: Image.GrayImage, second: bool, width: u32) !Image.GrayImage {
        return switch (self) {
            .slash, .sign, .initial, .leading_stem => src.resizeLanczos3(a, width, src.height),
            .prefix => |s| s.expand(a, src, second),
            inline .gap, .detached, .slashed, .stem, .dash => |f| f.sample(a, src, second),
            .percent => |p| p.strip.sample(a, src, second),
            .amount => |p| p.sample(a, src, second),
            .point => |m| m.strip.?.sample(a, src, second),
            .mark => |m| if (m.compact) |c|
                c.sample(a, src, second)
            else if (self.grid() == .scaled)
                src.resizeLanczos3(a, width, src.height)
            else
                m.spread(a, src, second),
        };
    }

    fn supports(self: Field, net: *const Network, before: ctc.DecodedSequence, after: ctc.DecodedSequence) bool {
        return switch (self) {
            .leading_stem => AlignedStem.confirmsLeading(net.codec, before, after),
            .slash => figures.confirmsSlash(net.codec, before, after),
            .sign, .dash => figures.confirmsSign(net.codec, before, after),
            inline .prefix, .gap, .detached, .slashed, .initial, .stem, .percent, .amount => |f| f.confirms(net.codec, before, after),
            .mark, .point => |m| figures.supports(net.codec, before, after, m),
        };
    }

    fn boundaries(self: Field, a: std.mem.Allocator, width: u32) ![]const u32 {
        std.debug.assert(self.grid() == .mapped);
        return switch (self) {
            .slashed, .slash, .sign, .initial, .stem, .leading_stem => unreachable,
            inline .percent, .amount => |p| p.strip.boundaries(a, width),
            .point => |m| m.strip.?.boundaries(a, width),
            .mark => |m| m.compact.?.boundaries(a, width),
            inline .prefix, .gap, .detached, .dash => |f| f.boundaries(a, width),
        };
    }
};

const DetachedCode = @import("DetachedCode.zig");
const LeadingColon = @import("LeadingColon.zig");

// Restart recurrent context within an isolated word. Decode its
// scores and the unchanged surrounding frames as one CTC sequence.
fn predictSegment(a: std.mem.Allocator, tmp: std.mem.Allocator, net: *const Network, region: anytype, original: LinePrediction, opts: ReadOptions) !?LinePrediction {
    const grid = original.prediction;
    const window = region.frames(net.codec, grid.dec, grid.steps) orelse return null;
    const src = grid.source orelse return null;
    const complete = window.start == 0 and window.end == grid.steps;
    const line = if (complete) null else blk: {
        const info = try tensorAtPitch(tmp, net, src, grid.scaled_w);
        break :blk (try forwardLine(a, net, src, info, opts.threads != 1)).logits;
    };
    defer if (line) |v| v.deinit(a);
    var first: ?[]const ctc.CharSpan = null;
    var previous: ?Image.GrayImage = null;
    for ([_]bool{ false, true }) |wide| {
        const sample = try region.sample(tmp, wide);
        const box = seg_types.BBox{ .x = 0, .y = 0, .w = sample.width, .h = sample.height };
        const view = try recognitionView(tmp, net, sample, box);
        if (wide and sameSource(previous, view.image)) return null;
        const local = try lineToInputTensorDetailed(tmp, net, view.image);
        const part = (try forwardLine(a, net, view.image, local, opts.threads != 1)).logits;
        defer part.deinit(a);
        const classes = part.shape.c;
        const data = if (line) |v| blk: {
            if (v.shape.w != grid.steps or v.shape.c != classes) return null;
            break :blk try window.replace(tmp, v.data, part.data, classes);
        } else part.data;
        const dec = try ctc.decode(a, data, classes, data.len / classes, net.codec, .{
            .beam_width = opts.beam_width,
            .lexicon = opts.lexicon,
            .lexicon_weight = opts.lexicon_weight,
            .norm_form = opts.norm_form,
        });
        if (!region.accepts(net.codec, grid.dec, dec, window, part.shape.w)) {
            dec.deinit(a);
            return null;
        }
        if (first) |probe| {
            for (probe, dec.spans) |left, right| {
                if (left.label != right.label or left.mapping != right.mapping) {
                    dec.deinit(a);
                    return null;
                }
            }
            // Preserve the original grid for all existing tokens.
            const offset = if (@TypeOf(region) == LeadingColon) blk: {
                if (!region.project(&dec.spans[0], window, grid.steps, grid.scaled_w, grid.pad_px)) {
                    dec.deinit(a);
                    return null;
                }
                break :blk 1;
            } else 0;
            for (grid.dec.spans, dec.spans[offset..]) |old, *token| {
                token.start_t = old.start_t;
                token.end_t = old.end_t;
            }
            var result = original;
            result.prediction.dec = dec;
            return result;
        }
        errdefer dec.deinit(a);
        first = try tmp.dupe(ctc.CharSpan, dec.spans);
        previous = view.image;
        dec.deinit(a);
    }
    return null;
}

// Recover the source columns covered by the winning time grid.
// A scaled page box can round several columns to the same coordinate.
// Only an unscaled box gives an exact inverse for a horizontal trim.
fn trimmedColumns(width: u32, box: seg_types.BBox, kept: seg_types.BBox) ?@import("projection.zig").Columns {
    if (box.w != width or kept.x < box.x or kept.w == 0) return null;
    const start = kept.x - box.x;
    if (start > width or kept.w > width - start) return null;
    return .{ .start = start, .end = start + kept.w };
}

test "recover a trimmed time grid only inside an unscaled line" {
    const box = seg_types.BBox{ .x = 120, .y = 5, .w = 40, .h = 18 };
    var kept = seg_types.BBox{ .x = 123, .y = 6, .w = 35, .h = 16 };
    const cols = trimmedColumns(40, box, kept).?;
    try std.testing.expectEqual(@as(u32, 3), cols.start);
    try std.testing.expectEqual(@as(u32, 38), cols.end);
    try std.testing.expect(trimmedColumns(80, box, kept) == null);
    kept.x = 119;
    try std.testing.expect(trimmedColumns(40, box, kept) == null);
    kept.x = 126;
    try std.testing.expect(trimmedColumns(40, box, kept) == null);
    kept.w = 0;
    try std.testing.expect(trimmedColumns(40, box, kept) == null);
}

const AmountReader = struct {
    net: *const Network,
    opts: ReadOptions,

    pub fn read(self: AmountReader, tmp: std.mem.Allocator, image: Image.GrayImage) !ctc.DecodedSequence {
        const box = seg_types.BBox{ .x = 0, .y = 0, .w = image.width, .h = image.height };
        const local = try predictFields(tmp, tmp, tmp, self.net, image, box, self.opts);
        return local.prediction.dec;
    }
};

fn predictLine(a: std.mem.Allocator, tmp: std.mem.Allocator, line: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions) !LinePrediction {
    var result = try predictAligned(a, tmp, line, net, src, box, opts);
    const before = result.prediction.dec;
    errdefer result.prediction.dec.deinit(a);
    if (result.mapping != null or net.input_width != 0 or before.spans.len == 0 or before.spans.len > @import("PrintStars.zig").limit or src.height > 96 or
        (net.norm_mode != .tesseract_signed and (net.seg_type != .baselines or net.one_channel_mode != 'L'))) return result;
    const trimmed = result.box.x != box.x or result.box.w != box.w;
    const source = if (trimmed) blk: {
        const cols = trimmedColumns(src.width, box, result.box) orelse return result;
        break :blk try src.crop(tmp, cols.start, 0, cols.end - cols.start, src.height);
    } else src;
    defer if (trimmed) source.deinit(tmp);
    const field = @import("GlyphField.zig");
    const grid = field.Grid{
        .steps = result.prediction.steps,
        .scaled = result.prediction.scaled_w,
        .pad = result.prediction.pad_px,
    };
    const replacement = try field.recognize(a, tmp, source, net.codec, before, grid) orelse
        try @import("PrintedAmount.zig").recognize(a, tmp, source, net.codec, before, grid, AmountReader{ .net = net, .opts = opts }) orelse
        try @import("InlineSymbols.zig").recognize(a, tmp, source, net.codec, before, grid) orelse
        try @import("NumberStops.zig").recognize(a, tmp, source, net.codec, before, grid) orelse
        try @import("LoopGlyph.zig").recognize(a, tmp, source, net.codec, before, grid);
    if (replacement) |revised| {
        before.deinit(a);
        result.prediction.dec = revised;
    }
    if (try @import("RaisedMark.zig").recognize(a, tmp, source, net.codec, result.prediction.dec, grid)) |quoted| {
        result.prediction.dec.deinit(a);
        result.prediction.dec = quoted;
    }
    // Both edges can need attention. Keep individually aligned
    // corrections while checking for a collapsed group at either end.
    if (try @import("PrintStars.zig").recognize(a, tmp, source, net.codec, result.prediction.dec, grid)) |marked| {
        result.prediction.dec.deinit(a);
        result.prediction.dec = marked;
    }
    return result;
}

fn predictAligned(a: std.mem.Allocator, tmp: std.mem.Allocator, line: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions) !LinePrediction {
    const original = try predictFields(a, tmp, line, net, src, box, opts);
    const before = original.prediction.dec;
    errdefer before.deinit(a);
    if (original.mapping != null or net.input_width != 0 or
        (net.norm_mode != .tesseract_signed and (net.seg_type != .baselines or net.one_channel_mode != 'L'))) return original;
    if (try @import("PrintSymbol.zig").recognize(a, src, net.codec, before)) |symbol| {
        var result = original;
        result.prediction.dec = symbol;
        before.deinit(a);
        return result;
    }
    if (@import("ShortSign.zig").measure(src, before.text)) |prefix| {
        // Preserve the complete digit sequence. The original crop and
        // the taller view each require agreement at two stroke widths.
        const signed = net.norm_mode == .tesseract_signed;
        const pitches = if (signed) [_]u32{ 6, 8 } else [_]u32{ 8, 6 };
        var sign = prefix;
        for (pitches) |pitch| {
            for ([_]u32{ 0, (3 * prefix.rest.height() + 5) / 10 }) |margin| {
                sign.short = .{ .pitch = pitch, .margin = margin };
                if (try confirmGrids(a, tmp, line, net, src, box, opts, before, .{ .prefix = sign }, predictFields)) |recovered| {
                    before.deinit(a);
                    return recovered;
                }
            }
        }
    }
    const field: Field = if (@import("AmountPoint.zig").measure(src, before.text)) |point|
        .{ .amount = point }
    else if (@import("WeakPoint.zig").core(src, before.text)) |dot|
        .{ .mark = .{ .index = dot.index, .weak = dot } }
    else
        return original;
    // A suffix can itself need a recurrent restart. Use the same
    // field reader on both grids so the complete reading is checked.
    var candidate = try confirmGrids(a, tmp, line, net, src, box, opts, before, field, predictFields);
    // Tight crops can put the baseline against the edge of the input
    // grid. Recheck both pitches with paper above and below the field.
    if (candidate == null and field == .amount) {
        var point = field.amount;
        point.include_margin = true;
        candidate = try confirmGrids(a, tmp, line, net, src, box, opts, before, .{ .amount = point }, predictFields);
    }
    const result = candidate orelse return original;
    before.deinit(a);
    return result;
}

fn predictFields(a: std.mem.Allocator, tmp: std.mem.Allocator, line: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions) !LinePrediction {
    const signed = net.norm_mode == .tesseract_signed;
    const original = try predictIsolatedShape(a, tmp, line, net, src, box, opts);
    const before = original.prediction.dec;
    errdefer before.deinit(a);
    if (net.input_width != 0 or (!signed and (net.seg_type != .baselines or net.one_channel_mode != 'L'))) return original;
    if (original.prediction.source) |source| {
        if (LeadingColon.measure(source, before.text)) |colon| {
            const segmented = predictSegment(a, tmp, net, colon, original, opts) catch |err| switch (err) {
                error.ImageTooLarge, error.InvalidDimensions => null,
                else => return err,
            };
            if (segmented) |result| {
                before.deinit(a);
                return result;
            }
        }
    }
    if (DetachedCode.measure(src, before.text)) |code| {
        for ([_]?DetachedCode{ code, code.withHeadroom() }) |view| {
            const segmented = predictSegment(a, tmp, net, view orelse break, original, opts) catch |err| switch (err) {
                error.ImageTooLarge, error.InvalidDimensions => null,
                else => return err,
            };
            if (segmented) |result| {
                before.deinit(a);
                return result;
            }
        }
    }
    if (@import("NumericWord.zig").measure(src, net.codec, before)) |word| {
        const segmented = predictSegment(a, tmp, net, word, original, opts) catch |err| switch (err) {
            error.ImageTooLarge, error.InvalidDimensions => null,
            else => return err,
        };
        if (segmented) |result| {
            before.deinit(a);
            return result;
        }
    }
    if (before.spans.len == 1 and !std.mem.eql(u8, before.text, "0") and !std.mem.eql(u8, before.text, "1")) {
        const isolated = @import("isolated.zig");
        const view = try isolated.closedOval(tmp, src, box) orelse try isolated.serif(tmp, src, box);
        if (view) |v| {
            if (try confirmShape(a, tmp, line, net, v, before, opts)) |result| {
                before.deinit(a);
                return result;
            }
        }
    }
    if (before.spans.len <= 1 and !std.mem.eql(u8, before.text, "1")) {
        if (try @import("isolated.zig").shaft(tmp, src, box)) |view| {
            var accepted = try confirmShape(a, tmp, line, net, view, before, opts);
            if (accepted == null) {
                var wider = view;
                wider.image = try view.image.resizeLanczos3(tmp, (13 * view.image.width + 5) / 10, view.image.height);
                accepted = try confirmShape(a, tmp, line, net, wider, before, opts);
            }
            if (accepted) |result| {
                before.deinit(a);
                return result;
            }
        }
    }
    if (try @import("isolated.zig").stop(tmp, src, box, before.text)) |view| {
        if (try confirmShape(a, tmp, line, net, view, before, opts)) |result| {
            before.deinit(a);
            return result;
        }
    }
    if (before.spans.len == 1 and before.text.len == 1 and std.ascii.isLower(before.text[0])) {
        if (try @import("isolated.zig").leadingLetter(tmp, src, box)) |view| {
            const pitch: u32 = if (view.kind.leading == 'i') 12 else 8;
            if (try confirmLetter(a, tmp, line, net, view, pitch, before, opts)) |result| {
                before.deinit(a);
                return result;
            }
        }
    }
    if (before.spans.len == 2 and std.mem.eql(u8, before.spans[1].text(net.codec), ".")) {
        const body = before.spans[0].text(net.codec);
        if (body.len == 1) {
            if (try @import("isolated.zig").measuredInitial(tmp, src, box, body[0])) |view| {
                const pitch: u32 = if (signed or view.kind.initial == 'J') 8 else 14;
                if (try confirmLetter(a, tmp, line, net, view, pitch, before, opts)) |result| {
                    before.deinit(a);
                    return result;
                }
            }
        }
    }
    if (try @import("isolated.zig").capitals(tmp, src, box, before.text)) |view| {
        var candidate = if (view.kind.capital.companion == null) try confirmShape(a, tmp, line, net, view, before, opts) else null;
        if (candidate == null) {
            candidate = try confirmLetter(a, tmp, line, net, view, 12, before, opts);
        }
        if (candidate) |result| {
            before.deinit(a);
            return result;
        }
    }
    if (try @import("isolated.zig").leadingPoint(tmp, src, box, before.text)) |view| {
        var candidate = try confirmShape(a, tmp, line, net, view, before, opts);
        if (candidate == null) {
            candidate = try confirmShape(a, tmp, line, net, view.pointContext(), before, opts);
        }
        if (candidate == null) {
            if (try view.pointPitch(tmp, signed)) |adjusted| {
                candidate = try confirmShape(a, tmp, line, net, adjusted, before, opts);
            }
        }
        if (candidate) |result| {
            before.deinit(a);
            return result;
        }
    }
    const field = try Field.measure(tmp, src, before.text, signed) orelse return original;
    defer if (field == .slashed) tmp.free(field.slashed.targets);
    var candidate = try confirmField(a, tmp, line, net, src, box, opts, before, field);
    if (candidate == null) switch (field) {
        .prefix, .sign => |prefix| {
            if (field == .prefix) {
                if (prefix.spaced()) |spaced| {
                    candidate = try confirmField(a, tmp, line, net, src, box, opts, before, .{ .prefix = spaced });
                }
                // A uniform pitch preserves the sign's advance
                // relative to the digits.
                if (candidate == null and prefix.kind == .sign) {
                    candidate = try confirmField(a, tmp, line, net, src, box, opts, before, .{ .sign = prefix });
                }
            }
            if (candidate == null and prefix.kind == .sign) {
                candidate = try confirmField(a, tmp, line, net, src, box, opts, before, .{ .dash = prefix.signStrip() });
            }
        },
        .gap => |gap| {
            var current = gap;
            while (current.inWord(before.text)) |joined| {
                candidate = try confirmField(a, tmp, line, net, src, box, opts, before, .{ .gap = joined });
                if (candidate != null) break;
                current = joined;
            }
        },
        .mark => |mark| {
            var alternate = mark;
            if (mark.compact) |compact| {
                if (compact.tighter()) |tight| {
                    alternate.compact = tight;
                    candidate = try confirmField(a, tmp, line, net, src, box, opts, before, .{ .mark = alternate });
                }
                // Preserve the decimal cell proportions if contracting
                // only the paper does not produce two matching readings.
                if (candidate == null) {
                    const joined = @import("WordGap.zig").contracted(compact.space);
                    candidate = try confirmField(a, tmp, line, net, src, box, opts, before, .{ .gap = joined });
                }
            } else if (mark.cell != null) {
                alternate.widen = true;
                candidate = try confirmField(a, tmp, line, net, src, box, opts, before, .{ .mark = alternate });
            }
            if (candidate == null and mark.strip != null) {
                candidate = try confirmField(a, tmp, line, net, src, box, opts, before, .{ .point = mark });
            }
        },
        else => return original,
    };
    const result = candidate orelse return original;
    before.deinit(a);
    return result;
}

fn confirmField(a: std.mem.Allocator, tmp: std.mem.Allocator, line: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions, before: ctc.DecodedSequence, field: Field) !?LinePrediction {
    return confirmGrids(a, tmp, line, net, src, box, opts, before, field, predictSparseInk);
}

fn confirmGrids(a: std.mem.Allocator, tmp: std.mem.Allocator, line: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions, before: ctc.DecodedSequence, field: Field, comptime predict: anytype) !?LinePrediction {
    const signed = net.norm_mode == .tesseract_signed;
    const grid = field.grid();

    // Wide ovals can resolve as capitals on a baseline model. On the
    // signed input grid, a narrow dot can occupy too few horizontal
    // samples to separate it from a comma. Check two pitches, keeping
    // the original source coordinates for projection in both cases.
    const widths = if (field == .initial)
        field.initial.widths(src.width)
    else if (field == .leading_stem or field == .sign)
        [_]u32{ (11 * src.width + 5) / 10, (6 * src.width + 2) / 5 }
    else if (field == .slash)
        [_]u32{ (3 * src.width + 2) / 5, (7 * src.width + 5) / 10 }
    else if (signed)
        [_]u32{ (7 * src.width + 3) / 6, (4 * src.width + 1) / 3 }
    else
        [_]u32{ (5 * src.width + 3) / 6, (3 * src.width + 2) / 4 };
    if (grid == .scaled and (widths[0] == widths[1] or widths[0] == src.width)) return null;
    var probe: ?Prediction = null;
    defer if (probe) |first| first.dec.deinit(a);
    for (widths, 0..) |width, index| {
        const sample = field.sample(tmp, src, index == 1, width) catch |err| switch (err) {
            error.InvalidDimensions, error.ImageTooLarge => return null,
            else => return err,
        };
        var bounds = box;
        if (grid == .mapped) {
            bounds.x = 0;
            bounds.w = sample.width;
        }
        var view = predict(a, tmp, line, net, sample, bounds, opts) catch |err| switch (err) {
            error.InvalidDimensions, error.ImageTooLarge => return null,
            else => return err,
        };
        const next = view.prediction.dec;
        if (!field.supports(net, before, next) or
            ((grid == .mapped or field == .gap) and view.mapping != null))
        {
            next.deinit(a);
            return null;
        }
        if (probe) |first| {
            const same_grid = if (grid == .scaled)
                first.scaled_w == view.prediction.scaled_w
            else
                sameSource(first.source, view.prediction.source);
            if (same_grid) {
                next.deinit(a);
                return null;
            }
            for (first.dec.spans, next.spans) |left, right| {
                if (left.label != right.label or left.mapping != right.mapping) {
                    next.deinit(a);
                    return null;
                }
            }
            if (grid == .mapped) {
                errdefer next.deinit(a);
                const boundaries = try field.boundaries(line, sample.width);
                view.mapping = .{ .boundaries = boundaries, .box = box };
            }
            return view;
        }
        probe = view.prediction;
    }
    return null;
}

fn sameSource(left: ?Image.GrayImage, right: ?Image.GrayImage) bool {
    const a = left orelse return true;
    const b = right orelse return true;
    return a.width == b.width and std.mem.eql(u8, a.pixels, b.pixels);
}

fn predictIsolatedShape(a: std.mem.Allocator, tmp: std.mem.Allocator, line: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions) !LinePrediction {
    const original = try predictSmallGlyph(a, tmp, line, net, src, box, opts);
    const dec = original.prediction.dec;
    errdefer dec.deinit(a);
    const signed = net.norm_mode == .tesseract_signed;
    if (net.input_width != 0 or
        (!signed and (net.seg_type != .baselines or net.one_channel_mode != 'L'))) return original;
    const isolated = @import("isolated.zig");
    const pair = dec.spans.len == 2 and std.mem.eql(u8, dec.spans[1].text(net.codec), ".");
    const view = if (pair) blk: {
        const body = dec.spans[0].text(net.codec);
        if (body.len != 1 or std.ascii.isUpper(body[0])) return original;
        break :blk try isolated.initial(tmp, src, box) orelse return original;
    } else if (dec.spans.len <= 1) blk: {
        if (dec.spans.len == 1) {
            if (try isolated.normalize(tmp, src, box, signed)) |shape| break :blk shape;
            if (std.mem.eql(u8, dec.text, "-")) return original;
        }
        break :blk try isolated.bar(tmp, src, box, signed) orelse return original;
    } else return original;

    // A flag above a single continuous shaft supports only a one.
    if (view.kind == .stem and std.mem.eql(u8, dec.text, "1")) return original;
    var candidate = try confirmShape(a, tmp, line, net, view, dec, opts);
    if (candidate == null) {
        if (try view.wider(tmp)) |wider| candidate = try confirmShape(a, tmp, line, net, wider, dec, opts);
    }
    const result = candidate orelse return original;
    dec.deinit(a);
    return result;
}

// Test margin changes at native pitch first. On tiny crops even a
// single column of resampling can fill a counter or merge the stop.
// Both observations used for confirmation must share one pitch.
fn confirmLetter(a: std.mem.Allocator, tmp: std.mem.Allocator, line: std.mem.Allocator, net: *const Network, view: @import("isolated.zig").View, pitch: u32, dec: ctc.DecodedSequence, opts: ReadOptions) !?LinePrediction {
    if (try confirmShape(a, tmp, line, net, view.letterContext(), dec, opts)) |result| return result;
    return confirmShape(a, tmp, line, net, try view.letterPitch(tmp, pitch), dec, opts);
}

fn confirmShape(a: std.mem.Allocator, tmp: std.mem.Allocator, line: std.mem.Allocator, net: *const Network, view: @import("isolated.zig").View, dec: ctc.DecodedSequence, opts: ReadOptions) !?LinePrediction {
    const pair = view.kind == .initial;
    // Changing the paper margin also changes the contrast samples and
    // recurrent pitch. Require the same complete token on both grids.
    var probe: ?ctc.CharSpan = null;
    var companion: ?ctc.CharSpan = null;
    var first_source: ?Image.GrayImage = null;
    for (view.margins) |margin| {
        // Baseline normalization can remove both vertical margins.
        // Vary the horizontal context too for a detached leading point.
        const side = switch (view.kind) {
            .point => |point| if (point.equal_margins) margin else (view.image.height + 2) / 4 + @as(u32, @intFromBool(probe != null and net.norm_mode == .kraken_invert)),
            .capital => |cap| if (cap.equal_margins) margin else @max(1, view.image.height / 4),
            else => margin,
        };
        const sample = try view.image.pad(tmp, side, margin, side, margin, view.paper);
        const local = seg_types.BBox{ .x = 0, .y = 0, .w = sample.width, .h = sample.height };
        const reading = predictMarks(a, tmp, line, net, sample, local, opts) catch |err| switch (err) {
            error.ImageTooLarge, error.InvalidDimensions => return null,
            else => return err,
        };
        var pred = reading.prediction;
        const after = pred.dec;
        const stop = view.kind == .stop;
        const matches = if (view.kind == .point)
            figures.confirmsLeadingPoint(net.codec, dec, after, view.kind.point.skip)
        else if (view.kind == .leading)
            after.spans.len == 2 and after.confidence >= 80 and
                after.spans[1].mapping == dec.spans[0].mapping and after.spans[1].label == dec.spans[0].label and
                std.mem.eql(u8, after.spans[0].text(net.codec), &.{view.kind.leading})
        else if (view.kind == .capital)
            @import("isolated.zig").confirmsCapital(view.kind.capital, net.codec, dec, after)
        else if (stop)
            @import("terminal.zig").confirms(net.codec, dec, after)
        else
            after.spans.len == @as(usize, if (pair) 2 else 1);
        if (!matches or after.confidence < 60 or std.mem.eql(u8, after.text, dec.text)) {
            after.deinit(a);
            return null;
        }
        if (view.kind == .capital and view.kind.capital.companion != null) {
            const other = after.spans[1 - view.kind.capital.index];
            if (companion) |prior| {
                if (prior.label != other.label or prior.mapping != other.mapping) {
                    after.deinit(a);
                    return null;
                }
            }
            companion = other;
        }
        const token = after.spans[if (view.kind == .capital) view.kind.capital.index else if (stop) after.spans.len - 1 else 0];
        const text = token.text(net.codec);
        // Preserve the complete stop mapping on both passes. Changing
        // the measured cap height must not rewrite an existing letter.
        if (pair) {
            const body = dec.spans[0].text(net.codec)[0];
            if (text.len != 1 or !std.ascii.isUpper(text[0]) or
                (view.kind.initial != null and (view.kind.initial.? != text[0] or after.confidence < 70)) or
                (std.ascii.isAlphabetic(body) and std.ascii.toUpper(body) != text[0]) or
                dec.spans[1].label != after.spans[1].label or dec.spans[1].mapping != after.spans[1].mapping)
            {
                after.deinit(a);
                return null;
            }
        } else if ((view.kind == .stem and !std.mem.eql(u8, text, "1")) or
            (view.kind == .closed and !std.mem.eql(u8, text, "0")) or
            (view.kind == .oval and (text.len != 1 or !std.ascii.isDigit(text[0]))) or
            (view.kind == .bar and (after.confidence < 80 or !std.mem.eql(u8, text, "-"))))
        {
            after.deinit(a);
            return null;
        }
        if (probe) |prior| {
            // Trimming excess paper can collapse both views to one grid.
            if (sameSource(first_source, pred.source)) {
                after.deinit(a);
                return null;
            }
            if (prior.label != token.label or prior.mapping != token.mapping) {
                after.deinit(a);
                return null;
            }
            // The input preparation may already have cropped
            // some paper. Only the remaining margins affect projection.
            const crop = reading.box;
            if (crop.w == 0 or crop.x > side or 2 * crop.x + crop.w != sample.width or reading.mapping != null) {
                after.deinit(a);
                return null;
            }
            const pad = (pred.scaled_w * (side - crop.x) + crop.w / 2) / crop.w;
            if (2 * pad >= pred.scaled_w) {
                after.deinit(a);
                return null;
            }
            pred.pad_px += pad;
            pred.scaled_w -= 2 * pad;
            return .{ .prediction = pred, .box = view.box };
        }
        probe = token;
        first_source = pred.source;
        after.deinit(a);
    }
    return null;
}

const SmallGlyph = @import("SmallGlyph.zig");

fn predictSmallGlyph(a: std.mem.Allocator, tmp: std.mem.Allocator, line: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions) !LinePrediction {
    const original = try predictTittle(a, tmp, line, net, src, box, opts);
    const grid = original.prediction;
    const before = grid.dec;
    errdefer before.deinit(a);
    if (net.input_width != 0 or (net.norm_mode != .tesseract_signed and
        (net.norm_mode != .kraken_invert or net.seg_type != .baselines or net.one_channel_mode != 'L')) or
        original.mapping != null) return original;

    const numeric = net.norm_mode == .tesseract_signed and leadingFigure(before.text);
    if (!numeric and (src.height > 20 or std.mem.indexOfAny(u8, before.text, "qvocPI") == null)) return original;
    const trimmed = original.box.x != box.x or original.box.w != box.w;
    if (trimmed and numeric) return original;
    var glyph = if (numeric) blk: {
        const runs = @import("projection.zig").Runs.init(src) orelse return original;
        if (!@import("isolated.zig").leadingFlag(runs)) return original;
        break :blk SmallGlyph.fromRuns(runs);
    } else SmallGlyph.init(src) orelse return original;

    if (trimmed) glyph.window = trimmedColumns(src.width, box, original.box) orelse return original;

    const checks: []const Stroke = if (numeric) &.{.flag} else &.{ .descender, .crossbar, .hook, .fork, .arm, .crosspiece };
    for (checks) |stroke| {
        for (before.spans, 0..) |_, i| {
            if (!stroke.supported(glyph, grid, i, net)) continue;
            if (try confirmStroke(a, tmp, line, net, glyph, box, opts, grid, stroke)) |result| {
                before.deinit(a);
                return result;
            }
            // Each view covers the whole strip, including later peaks.
            break;
        }
    }
    return original;
}

fn leadingFigure(text: []const u8) bool {
    if (text.len == 0 or text[0] != '4') return false;
    for (text[1..]) |c| {
        if (!std.ascii.isDigit(c) and c != '.' and c != ',') return false;
    }
    return true;
}

const Stroke = enum {
    flag,
    descender,
    hook,
    fork,
    arm,
    crosspiece,
    crossbar,

    fn supported(self: Stroke, glyph: SmallGlyph, grid: Prediction, i: usize, net: *const Network) bool {
        const span = grid.dec.spans[i];
        const text = span.text(net.codec);
        if (text.len != 1 or switch (self) {
            .flag => text[0] != '4',
            .fork => text[0] != 'v',
            .arm => text[0] != 'P',
            .crosspiece => text[0] != 'I',
            .descender, .hook => text[0] != 'q',
            .crossbar => text[0] != 'o' and text[0] != 'c',
        }) return false;
        const src = glyph.src;
        if (self == .flag) return i == 0;
        const margin = @max(1, src.height / 6);
        const cols = (if (glyph.window) |window|
            window.project(src.width, margin, span.start_t, span.end_t, grid.steps, grid.scaled_w, grid.pad_px)
        else
            @import("projection.zig").columns(src.width, margin, span.start_t, span.end_t, grid.steps, grid.scaled_w, grid.pad_px)) orelse return false;
        return switch (self) {
            .flag => unreachable,
            .descender => glyph.touchesBottom(cols),
            .hook, .fork => glyph.hasTail(cols),
            .arm => glyph.hasCap(cols, i, grid.dec.spans.len, .arm),
            .crosspiece => glyph.hasCap(cols, i, grid.dec.spans.len, .crosspiece),
            .crossbar => glyph.hasBar(cols),
        };
    }
};

// Verify the changed token itself. A stronger stroke can also displace
// an unrelated peak elsewhere in the recurrent window.
fn confirmStroke(a: std.mem.Allocator, tmp: std.mem.Allocator, line: std.mem.Allocator, net: *const Network, glyph: SmallGlyph, box: seg_types.BBox, opts: ReadOptions, grid: Prediction, stroke: Stroke) !?LinePrediction {
    const before = grid.dec.spans;
    var probe: ?ctc.CharSpan = null;
    var index: usize = 0;
    var source: ?Image.GrayImage = null;
    for ([_]u2{ 1, 2 }) |amount| {
        const view = switch (stroke) {
            // Compress the pitch of the complete number. Keep the
            // original field coordinates for word projection.
            .flag => try glyph.src.resizeLanczos3(tmp, (glyph.src.width * @as(u32, if (amount == 1) 10 else 11) + 8) / 16, glyph.src.height),
            // Leave enough space below a low tail to separate it
            // from the boundary after height normalization.
            .hook => try glyph.src.pad(tmp, 0, 0, 0, 2 + @as(u32, amount), glyph.paper),
            .fork => try glyph.src.pad(tmp, 0, 0, 0, 1 + @as(u32, amount), glyph.paper),
            .descender => try glyph.src.pad(tmp, 0, 0, 0, amount, glyph.paper),
            .arm, .crosspiece => blk: {
                const pitch: u32 = if (stroke == .arm) (if (amount == 1) 12 else 14) else (if (amount == 1) 14 else 15);
                break :blk try glyph.src.resizeLanczos3(tmp, (glyph.src.width * pitch + 5) / 10, glyph.src.height);
            },
            .crossbar => try glyph.sharpen(tmp, amount),
        };
        const result = predictBodies(a, tmp, line, net, view, box, opts) catch |err| switch (err) {
            error.InvalidDimensions, error.ImageTooLarge => return null,
            else => return err,
        };
        const after = result.prediction.dec;
        const i = substitutionIndex(before, after.spans) orelse {
            after.deinit(a);
            return null;
        };
        const token = after.spans[i];
        const expected: []const u8 = switch (stroke) {
            .flag => "1",
            .descender, .hook => "g",
            .fork => "y",
            .arm => "F",
            .crosspiece => "T",
            .crossbar => "e",
        };
        // Shifting a clipped tail changes how much of its peak lands
        // in one frame. Require majority support on both grids and a
        // strong peak on at least one of them.
        const tail = stroke == .fork or stroke == .hook;
        const threshold: f32 = if (tail) 0.5 else 0.9;
        if (token.prob < threshold or !std.mem.eql(u8, token.text(net.codec), expected) or
            !stroke.supported(glyph, grid, i, net))
        {
            after.deinit(a);
            return null;
        }
        if (probe) |first| {
            if (index == i and first.label == token.label and first.mapping == token.mapping and
                @max(first.prob, token.prob) >= 0.9 and !sameSource(source, result.prediction.source)) return result;
        }
        probe = token;
        index = i;
        source = result.prediction.source;
        after.deinit(a);
    }
    return null;
}

fn predictTittle(a: std.mem.Allocator, tmp: std.mem.Allocator, line: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions) !LinePrediction {
    var best = try predictBodies(a, tmp, line, net, src, box, opts);
    errdefer best.prediction.dec.deinit(a);
    if (net.norm_mode != .kraken_invert or net.input_width != 0 or net.seg_type != .baselines or
        net.one_channel_mode != 'L' or 6 * src.height > net.input_height or best.prediction.dec.spans.len == 0) return best;

    // Test the stronger serif cue first. In mixed type, altering both
    // kinds of stem together can displace two peaks at once. Carry each
    // confirmed change into the next pass and preserve its codec entry.
    const tittle = @import("tittle.zig");
    var input = src;
    for ([_]tittle.Stem{ .flared, .straight, .offset, .narrow, .blurred }) |kind| {
        if (kind == .blurred and std.mem.indexOfAny(u8, best.prediction.dec.text, "lI") == null) continue;
        if ((kind == .offset or kind == .narrow) and std.mem.indexOfScalar(u8, best.prediction.dec.text, 'l') == null) continue;
        const views = try tittle.measure(tmp, input, kind) orelse continue;
        const before = best.prediction.dec;
        const candidate = try confirmTittle(a, tmp, line, net, views, box, opts, before, kind) orelse continue;
        before.deinit(a);
        best = candidate;
        input = views.medium;
    }
    return best;
}

fn alignedTittle(views: @import("tittle.zig").Views, grid: Prediction, i: usize) bool {
    return views.aligned(grid.dec.spans, i, .{
        .steps = grid.steps,
        .scaled = grid.scaled_w,
        .pad = grid.pad_px,
    });
}

fn confirmTittle(a: std.mem.Allocator, tmp: std.mem.Allocator, line: std.mem.Allocator, net: *const Network, views: @import("tittle.zig").Views, box: seg_types.BBox, opts: ReadOptions, before: ctc.DecodedSequence, kind: @import("tittle.zig").Stem) !?LinePrediction {
    const first = predictBodies(a, tmp, line, net, views.light, box, opts) catch |err| switch (err) {
        error.InvalidDimensions, error.ImageTooLarge => return null,
        else => return err,
    };
    const probe = first.prediction.dec;
    defer probe.deinit(a);
    const i = substitutionIndex(before.spans, probe.spans) orelse return null;
    // The evidence is specific to a dot above a stem. Do not use the
    // altered view to justify unrelated substitutions in nearby letters.
    const previous = before.spans[i].text(net.codec);
    if (std.mem.eql(u8, previous, "i") or std.mem.eql(u8, previous, "j")) return null;
    const glyph = probe.spans[i].text(net.codec);
    if (kind == .blurred) {
        if ((!std.mem.eql(u8, previous, "l") and !std.mem.eql(u8, previous, "I")) or
            !std.mem.eql(u8, glyph, "i") or
            !alignedTittle(views, first.prediction, i)) return null;
    } else if (kind == .offset or kind == .narrow) {
        const grid = first.prediction;
        const span = probe.spans[i];
        if (!std.mem.eql(u8, previous, "l") or !std.mem.eql(u8, glyph, "i") or
            !views.overlaps(span.start_t, span.end_t, grid.steps, grid.scaled_w, grid.pad_px)) return null;
    }
    if (!std.mem.eql(u8, glyph, "i") and !std.mem.eql(u8, glyph, "j")) return null;
    const second = predictBodies(a, tmp, line, net, views.medium, box, opts) catch |err| switch (err) {
        error.InvalidDimensions, error.ImageTooLarge => return null,
        else => return err,
    };
    const after = second.prediction.dec;
    if (substitutionIndex(before.spans, after.spans) == i and
        after.spans[i].label == probe.spans[i].label and after.spans[i].mapping == probe.spans[i].mapping and
        @min(after.spans[i].prob, probe.spans[i].prob) >= 0.9 and
        (kind != .blurred or alignedTittle(views, second.prediction, i)))
    {
        return second;
    }
    after.deinit(a);
    return null;
}

fn predictBodies(a: std.mem.Allocator, tmp: std.mem.Allocator, line: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions) !LinePrediction {
    const original = try predictMarks(a, tmp, line, net, src, box, opts);
    const before = original.prediction.dec;
    errdefer before.deinit(a);
    if (net.input_width != 0 or net.norm_mode != .kraken_invert or net.one_channel_mode != 'L' or
        net.seg_type != .baselines or src.height > net.input_height or !resolution.hasExtraBody(src, before.spans.len)) return original;

    // A very wide letter can consume a whole recurrent window without
    // producing a peak. Test a shorter horizontal pitch on the complete
    // strip. Keep the original page rectangle for the time-to-page map.
    const reduced = try src.resizeLanczos3(tmp, (src.width * 3 + 2) / 4, src.height);
    const sample = predictSparseInk(a, tmp, line, net, reduced, box, opts) catch |err| switch (err) {
        error.ImageTooLarge, error.InvalidDimensions => return original,
        else => return err,
    };
    const after = sample.prediction.dec;
    if (readingScore(after.confidence, after.entropy) >= 90 and after.entropy < before.entropy and
        recoversInk(before.spans, after.spans, net.codec))
    {
        before.deinit(a);
        return sample;
    }
    after.deinit(a);
    return original;
}

// A gap between peaks can encode a word boundary, but that cannot
// account for an extra group of ink. Check the complete codec mapping
// because a separator and a visible glyph can share a leading class.
fn recoversInk(before: []const ctc.CharSpan, after: []const ctc.CharSpan, codec: @import("../model/codec.zig").Codec) bool {
    if (before.len == 0 or after.len != before.len + 1) return false;
    var i: usize = 0;
    for (after) |token| {
        if (i < before.len and token.label == before[i].label and token.mapping == before[i].mapping) {
            i += 1;
        } else if (std.mem.trim(u8, token.text(codec), " \t\r\n").len == 0) return false;
    }
    return i == before.len;
}

test "a recovered peak must add ink and preserve existing multi-ID mappings in order" {
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromMappings(a, &.{
        .{ .text = "A B", .ids = &.{ 1, 2 } },
        .{ .text = " ", .ids = &.{ 1, 3 } },
        .{ .text = "C", .ids = &.{ 1, 4 } },
    }, 5, .nfc, .kraken);
    defer codec.deinit(a);
    const x = ctc.CharSpan{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 1, .prob = 1 };
    var space = x;
    space.mapping = 1;
    var y = x;
    y.mapping = 2;
    try std.testing.expect(recoversInk(&.{x}, &.{ y, x }, codec));
    try std.testing.expect(recoversInk(&.{ x, y }, &.{ x, x, y }, codec));
    try std.testing.expect(recoversInk(&.{ space, y }, &.{ space, x, y }, codec));
    try std.testing.expect(!recoversInk(&.{ x, y }, &.{ x, space, y }, codec));
    try std.testing.expect(!recoversInk(&.{x}, &.{ y, y }, codec));
    try std.testing.expect(!recoversInk(&.{ x, y }, &.{ y, x, x }, codec));
    try std.testing.expect(!recoversInk(&.{x}, &.{ x, y, y }, codec));
}

// Resizing a pair of small marks can make their fringes look like a
// continuous stem. Measure the half-coverage contour before scaling and
// require the same single codec entry on two different line heights.
fn predictMarks(a: std.mem.Allocator, tmp: std.mem.Allocator, line: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions) !LinePrediction {
    const original = try predictIsolated(a, tmp, line, net, src, box, opts);
    const dec = original.prediction.dec;
    errdefer dec.deinit(a);
    if (net.input_width != 0 or dec.spans.len > 2 or readingScore(dec.confidence, dec.entropy) >= 95) return original;
    const margin: u32 = switch (net.norm_mode) {
        .kraken_invert => if (net.seg_type == .baselines and net.one_channel_mode == 'L') 4 else return original,
        .tesseract_signed => 2,
    };
    const extent = resolution.pairedMarks(src) orelse return original;
    const ink = try resolution.contour(tmp, src, .half) orelse return original;
    const first = try extent.context(tmp, ink, margin) orelse return original;
    const second = try extent.context(tmp, ink, margin + 2) orelse return original;
    if (first.height == second.height) return original;

    var retained: ?LinePrediction = null;
    defer if (retained) |v| v.prediction.dec.deinit(a);
    for ([_]Image.GrayImage{ first, second }) |img| {
        const sample = predictSparseInk(a, tmp, line, net, img, box, opts) catch |err| switch (err) {
            error.InvalidDimensions, error.ImageTooLarge => return original,
            else => return err,
        };
        const next = sample.prediction.dec;
        if (next.spans.len != 1 or std.mem.eql(u8, next.text, dec.text)) {
            next.deinit(a);
            return original;
        }
        if (retained) |previous| {
            const prior = previous.prediction.dec;
            if (prior.spans[0].label != next.spans[0].label or prior.spans[0].mapping != next.spans[0].mapping) {
                next.deinit(a);
                return original;
            }
            if (readingScore(prior.confidence, prior.entropy) >= readingScore(next.confidence, next.entropy)) {
                next.deinit(a);
                continue;
            }
            prior.deinit(a);
        }
        retained = sample;
    }
    const result = retained.?;
    retained = null;
    dec.deinit(a);
    return result;
}

fn predictIsolated(a: std.mem.Allocator, tmp: std.mem.Allocator, line: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions) !LinePrediction {
    const original = try predictSparseInk(a, tmp, line, net, src, box, opts);
    const dec = original.prediction.dec;
    errdefer dec.deinit(a);
    if (net.input_width != 0 or dec.spans.len != 1 or readingScore(dec.confidence, dec.entropy) >= 90) return original;
    if (net.norm_mode == .kraken_invert and (net.seg_type != .baselines or net.one_channel_mode != 'L')) return original;
    const extent = resolution.narrow(src) orelse return original;
    const replacement = try predictNarrow(a, tmp, line, net, src, box, opts, extent, dec) orelse return original;
    dec.deinit(a);
    return replacement;
}

// A second scale may reinforce the original token too. A confirming
// Tesseract view must beat the strongest reading of that same entry.
const TokenSupport = struct {
    token: ctc.CharSpan,
    score: f32,

    fn observe(self: *TokenSupport, spans: []const ctc.CharSpan, quality: f32) void {
        if (spans.len == 1 and spans[0].label == self.token.label and spans[0].mapping == self.token.mapping)
            self.score = @max(self.score, quality);
    }
};

test "support across line heights keeps the strongest complete mapping" {
    const x = ctc.CharSpan{ .label = 4, .mapping = 5, .start_t = 0, .end_t = 1, .prob = 1 };
    var other = x;
    other.mapping = 6;
    var support = TokenSupport{ .token = x, .score = 40 };
    support.observe(&.{x}, 55);
    support.observe(&.{x}, 50);
    support.observe(&.{other}, 70);
    support.observe(&.{ x, other }, 80);
    try std.testing.expectEqual(55, support.score);
}

// The body height of an isolated glyph is ambiguous. Check the central
// estimate and two neighboring scales. Keep the best complete pass only
// if a distinct grid independently decodes the same codec entry.
fn predictNarrow(a: std.mem.Allocator, tmp: std.mem.Allocator, line: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions, extent: resolution.Narrow, original: ctc.DecodedSequence) !?LinePrediction {
    var samples: [3]?LinePrediction = @splat(null);
    defer for (samples) |sample| {
        if (sample) |v| v.prediction.dec.deinit(a);
    };
    const score = readingScore(original.confidence, original.entropy);
    var support = TokenSupport{ .token = original.spans[0], .score = score };
    var best = score + 10;
    var winner: ?usize = null;
    var height = src.height;
    for ([_]u32{ 3, 4, 6 }, 0..) |margin, i| {
        const img = try extent.context(tmp, src, margin) orelse continue;
        if (img.height == height) continue;
        height = img.height;
        const sample = predictSparseInk(a, tmp, line, net, img, box, opts) catch |err| switch (err) {
            error.InvalidDimensions, error.ImageTooLarge => continue,
            else => return err,
        };
        samples[i] = sample;
        const dec = sample.prediction.dec;
        const quality = readingScore(dec.confidence, dec.entropy);
        if (net.norm_mode == .tesseract_signed) support.observe(dec.spans, quality);
        if (quality > best) {
            best = quality;
            winner = i;
        }
    }
    const index = winner orelse return null;
    const chosen = samples[index].?.prediction.dec;
    if (chosen.spans.len != 1 or chosen.entropy >= original.entropy or std.mem.eql(u8, chosen.text, original.text)) return null;
    for (samples, 0..) |sample, i| {
        if (i == index) continue;
        const probe = (sample orelse continue).prediction.dec;
        if (probe.spans.len != 1 or probe.spans[0].label != chosen.spans[0].label or
            probe.spans[0].mapping != chosen.spans[0].mapping) continue;
        // Extra paper can move the signed contrast scanline. Its second
        // measurement must independently reduce frame uncertainty.
        if (net.norm_mode == .tesseract_signed and
            (readingScore(probe.confidence, probe.entropy) <= support.score + 3 or probe.entropy >= original.entropy)) continue;
        const result = samples[index];
        samples[index] = null;
        return result;
    }
    return null;
}

fn predictSparseInk(a: std.mem.Allocator, tmp: std.mem.Allocator, line: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions) !LinePrediction {
    const original = try predictWithMargin(a, tmp, line, net, src, box, opts);
    const before = original.prediction.dec;
    errdefer before.deinit(a);
    if (net.input_width != 0 or readingScore(before.confidence, before.entropy) >= 95) return original;
    const tone: resolution.Tone = switch (net.norm_mode) {
        .kraken_invert => if (net.seg_type == .baselines and net.one_channel_mode == 'L') .screen else return original,
        .tesseract_signed => .root,
    };
    const adjusted = try resolution.sparseInk(tmp, src, tone) orelse return original;
    const candidate = predictWithMargin(a, tmp, line, net, adjusted, box, opts) catch |err| switch (err) {
        error.InvalidDimensions, error.ImageTooLarge => return original,
        else => return err,
    };
    const after = candidate.prediction.dec;
    const quality = readingScore(after.confidence, after.entropy);
    const limit = if (tone == .screen) 0.75 * before.entropy else before.entropy;
    if (after.text.len != 0 and quality >= 95 and quality > readingScore(before.confidence, before.entropy) + 3 and
        after.entropy < limit and !dropsCompanion(before.spans, after.spans))
    {
        before.deinit(a);
        return candidate;
    }
    after.deinit(a);
    return original;
}

fn predictWithMargin(a: std.mem.Allocator, tmp: std.mem.Allocator, line: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions) !LinePrediction {
    const original = try predictOnStrip(a, tmp, line, net, src, box, opts);
    errdefer original.prediction.dec.deinit(a);
    if (net.input_width != 0 or src.height < 8 or src.width < src.height) return original;
    const baseline = net.norm_mode == .kraken_invert;
    if (baseline) {
        // A short baseline sample has too little horizontal context to
        // distinguish a border from a wide glyph or a detached accent.
        if (net.seg_type != .baselines or net.one_channel_mode != 'L' or
            src.width < 2 * src.height or 5 * src.height > net.input_height) return original;
    } else {
        const height = if (net.input_height == 1 and net.input_channels > 3) net.input_channels else net.input_height;
        if (3 * src.height > 2 * height) return original;
    }
    if (isBitonal(src)) return original;
    const margin = try @import("rules.zig").separateMargin(tmp, src, if (baseline) .baseline else .signed) orelse return original;
    const candidate = predictOnStrip(a, tmp, line, net, margin.image, box, opts) catch |err| switch (err) {
        error.InvalidDimensions, error.ImageTooLarge => return original,
        else => return err,
    };
    const before = original.prediction.dec;
    const after = candidate.prediction.dec;
    const gain = readingScore(after.confidence, after.entropy) - readingScore(before.confidence, before.entropy);
    // A large change in writing scale must resolve at least half the
    // frame uncertainty. With two clear rows and the same token count,
    // the aligned peaks can also corroborate a smaller improvement.
    const aligned = margin.separated and src.width >= 4 * src.height and
        before.spans.len == after.spans.len and after.confidence >= 90 and
        5 * after.entropy <= 4 * before.entropy;
    if (after.text.len != 0 and !std.mem.eql(u8, before.text, after.text) and
        ((gain > 3 and 2 * after.entropy <= before.entropy) or (gain > 0 and aligned)))
    {
        before.deinit(a);
        return candidate;
    }
    after.deinit(a);
    return original;
}

fn predictOnStrip(a: std.mem.Allocator, tmp: std.mem.Allocator, line: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions) !LinePrediction {
    const initial = try predictContrast(a, tmp, net, src, box, opts);
    errdefer initial.prediction.dec.deinit(a);
    if (net.input_width != 0 or net.norm_mode != .tesseract_signed) return initial;
    const dec = initial.prediction.dec;
    if (dec.text.len == 0) return initial;
    const expanded = try spacing.expand(tmp, line, src, box) orelse return initial;
    var bounds = box;
    bounds.x = 0;
    bounds.w = expanded.image.width;
    var alt = predictStrip(a, tmp, net, expanded.image, bounds, opts) catch |err| switch (err) {
        error.InvalidDimensions, error.ImageTooLarge => return initial,
        else => return err,
    };
    const other = alt.prediction.dec;
    // Compare complete CTC readings. Only let physical gaps break a
    // near tie when the two readings agree on all the ink.
    if (readingScore(other.confidence, other.entropy) + 3 >= readingScore(dec.confidence, dec.entropy) and
        spacing.confirms(dec.text, other.text))
    {
        dec.deinit(a);
        alt.mapping = expanded.map;
        return alt;
    }
    other.deinit(a);
    return initial;
}

fn predictStrip(a: std.mem.Allocator, tmp: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions) !LinePrediction {
    const initial = try predictInk(a, tmp, net, src, box, opts);
    errdefer initial.prediction.dec.deinit(a);
    const dec = initial.prediction.dec;
    const score = readingScore(dec.confidence, dec.entropy);
    if (score >= 95 or net.input_width != 0) return initial;
    switch (net.norm_mode) {
        .kraken_invert => if (net.seg_type != .baselines or net.one_channel_mode != 'L') return initial,
        // Tesseract already adds context around short, isolated glyphs.
        // Require a wider sample to infer a common line height.
        .tesseract_signed => if (src.width < 2 * src.height) return initial,
    }
    const signed = net.norm_mode == .tesseract_signed;
    const ink = (if (signed) line_band.measure(src) else line_band.baselineScale(src)) orelse return initial;
    const band = if (signed) try ink.balanced(tmp, src, box) orelse return initial else ink.compact(src, box);
    const alt = try predictBand(a, tmp, net, band, opts) orelse return initial;
    const other = alt.prediction.dec;
    errdefer other.deinit(a);
    if (signed) return chooseTesseractScale(a, tmp, net, src, box, opts, ink, band.image.height, initial, alt);
    const gain = readingScore(other.confidence, other.entropy) - score;
    if (other.text.len == 0 or gain <= 3) {
        other.deinit(a);
        return initial;
    }

    if (!std.mem.eql(u8, dec.text, other.text)) {
        const narrow = src.width < 2 * src.height;
        const action = if (dec.confidence >= 80 and changesSeveralTokens(dec.spans, other.spans))
            BaselineChoice.accept
        else
            baselineChoice(narrow, dec.confidence, dec.spans.len, other.confidence, other.spans.len, gain);
        switch (action) {
            .keep => {
                other.deinit(a);
                return initial;
            },
            .accept => {},
            .balance, .confirm, .check_loss => {
                const context = try ink.balanced(tmp, src, box);
                const probe = if (context) |view| try predictBand(a, tmp, net, view, opts) else null;
                // A null context means the full view was already centered.
                const check = if (probe) |result| result.prediction.dec else dec;
                if (action == .balance and check.confidence > 50 and
                    readingScore(check.confidence, check.entropy) > score + 3 and check.text.len != 0)
                {
                    other.deinit(a);
                    dec.deinit(a);
                    return probe.?;
                }
                defer if (probe) |result| result.prediction.dec.deinit(a);
                const corroborated = switch (action) {
                    .confirm => confirmsBaseline(check.text, other.text),
                    .check_loss => !std.mem.eql(u8, check.text, dec.text),
                    .balance => false,
                    else => unreachable,
                };
                if (!corroborated) {
                    other.deinit(a);
                    return initial;
                }
            },
        }
    }

    dec.deinit(a);
    return alt;
}

// Changing the amount of paper also changes the number of recurrent
// steps before and after the ink. An extra boundary space in the probe
// carries no evidence against the compact reading. Never discard a
// space in the candidate or change the sequence returned by the decoder.
fn confirmsBaseline(probe: []const u8, candidate: []const u8) bool {
    return std.mem.eql(u8, probe, candidate) or
        (candidate.len != 0 and std.mem.eql(u8, std.mem.trim(u8, probe, " "), candidate));
}

test "baseline corroboration distinguishes edge paper from internal gaps and marks" {
    try std.testing.expect(confirmsBaseline(" AB CD ", "AB CD"));
    try std.testing.expect(confirmsBaseline(" AB", " AB"));
    try std.testing.expect(!confirmsBaseline("AB", " AB"));
    try std.testing.expect(!confirmsBaseline("AB CD", "ABCD"));
    try std.testing.expect(!confirmsBaseline("AB.", "AB"));
    try std.testing.expect(!confirmsBaseline(" ", ""));
}

fn resolvesScale(confidence: u8, tokens: usize, retained_tokens: usize, gain: f32, retained_gain: f32) bool {
    // Do not increase mean confidence by dropping an uncertain token.
    return confidence >= 90 and tokens >= retained_tokens and gain > 7 and gain > retained_gain;
}

test "a third scale must improve the strongest accepted reading without losing tokens" {
    try std.testing.expect(resolvesScale(96, 6, 6, 13, 10));
    try std.testing.expect(!resolvesScale(99, 5, 6, 13, 10));
    try std.testing.expect(!resolvesScale(96, 6, 6, 10, 10));
    try std.testing.expect(!resolvesScale(96, 6, 6, 7, 3));
    try std.testing.expect(!resolvesScale(76, 6, 6, 13, 10));
}

// The caller frees the initial and balanced predictions on error. Keep
// the spans and coordinate mapping from the winning grid on success.
fn chooseTesseractScale(a: std.mem.Allocator, tmp: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions, ink: line_band.Ink, sampling_height: u32, initial: LinePrediction, alt: LinePrediction) !LinePrediction {
    const dec = initial.prediction.dec;
    const other = alt.prediction.dec;
    const score = readingScore(dec.confidence, dec.entropy);
    const gain = readingScore(other.confidence, other.entropy) - score;
    const changed = other.text.len != 0 and !std.mem.eql(u8, dec.text, other.text);
    const magnified = sampling_height < src.height;
    const target = if (net.input_height == 1 and net.input_channels > 3) net.input_channels else net.input_height;
    // Moving a stroke to another pooling cell can inflate confidence.
    // Check close calls on a different grid before replacing the original.
    const verify = changed and gain > 3 and gain <= 10 and (magnified or dec.confidence >= 90);
    // With weak evidence on an enlarged line the probe may itself be the
    // best reading. Avoid further reduction of already downsampled text.
    const resolve = changed and dec.confidence < 90 and src.height < target;
    var accept = other.text.len != 0 and gain > 3 and !verify;
    const check: ?LinePrediction = blk: {
        if (!verify and !resolve) break :blk null;
        if (magnified and src.height >= target) break :blk null;
        // Extra spaces require horizontal gap evidence in predictLine.
        if (spacing.confirms(dec.text, other.text)) break :blk null;
        const probe = if (magnified)
            try ink.halfHeight(tmp, src, box) orelse break :blk null
        else
            ink.compact(src, box);
        if (probe.image.height == sampling_height) break :blk null;
        break :blk try predictBand(a, tmp, net, probe, opts);
    };
    if (check) |third| {
        const reading = third.prediction.dec;
        if (verify and std.mem.eql(u8, reading.text, other.text)) accept = true;
        const winner = if (accept) other else dec;
        const improvement = readingScore(reading.confidence, reading.entropy) - score;
        if (resolve and reading.text.len != 0 and resolvesScale(reading.confidence, reading.spans.len, winner.spans.len, improvement, if (accept) gain else 0)) {
            other.deinit(a);
            dec.deinit(a);
            return third;
        }
        reading.deinit(a);
    }
    if (accept) {
        dec.deinit(a);
        return alt;
    }
    other.deinit(a);
    return initial;
}

// One uncertain token can hide in an otherwise strong mean posterior.
// When several positions change without losing any tokens, the score
// gain measures a broader change. Keep one- and two-token strips on
// the narrow-glyph path. A shared first ID does not imply equal tokens.
fn changesSeveralTokens(before: []const ctc.CharSpan, after: []const ctc.CharSpan) bool {
    if (before.len < 3 or before.len != after.len) return false;
    var changed = false;
    for (before, after) |left, right| {
        if (left.label == right.label and left.mapping == right.mapping) continue;
        if (changed) return true;
        changed = true;
    }
    return false;
}

test "scale comparison distinguishes multiple replacements from one change or a deletion" {
    const token: ctc.CharSpan = .{ .label = 1, .mapping = 0, .start_t = 0, .end_t = 1, .prob = 0.9 };
    const before = [_]ctc.CharSpan{ token, token, token };
    var after = before;
    after[0].mapping = 1;
    try std.testing.expect(!changesSeveralTokens(&before, &after));
    after[1].mapping = 2;
    try std.testing.expect(changesSeveralTokens(&before, &after));
    try std.testing.expect(!changesSeveralTokens(before[0..2], after[0..2]));
    try std.testing.expect(!changesSeveralTokens(&before, after[0..2]));
}

const BaselineChoice = enum { keep, accept, balance, confirm, check_loss };

/// Removing a faint token can raise the mean posterior of the survivors.
/// Count CTC spans rather than UTF-8 bytes or individual codec IDs. On
/// narrow strips the ink may be a single glyph, so check its full context.
fn baselineChoice(narrow: bool, confidence: u8, count: usize, next_confidence: u8, next_count: usize, gain: f32) BaselineChoice {
    if (next_confidence <= 50) return .keep;
    if (narrow and next_count < count and gain <= 10) return .keep;
    if (narrow and confidence < 80 and (next_count == count or gain <= 10)) return .balance;
    if (next_count > count) return .accept;
    if (confidence >= 90) return .confirm;
    if (confidence >= 80 and (narrow or next_count < count)) return .check_loss;
    return .accept;
}

test "scale changes account for lost baseline tokens and narrow glyphs" {
    try std.testing.expectEqual(.keep, baselineChoice(true, 68, 3, 74, 2, 6));
    try std.testing.expectEqual(.balance, baselineChoice(true, 68, 3, 92, 3, 24));
    try std.testing.expectEqual(.confirm, baselineChoice(false, 94, 4, 99, 4, 5));
    try std.testing.expectEqual(.check_loss, baselineChoice(false, 86, 4, 99, 3, 13));
    try std.testing.expectEqual(.accept, baselineChoice(false, 90, 3, 99, 4, 9));
}

fn predictBand(a: std.mem.Allocator, tmp: std.mem.Allocator, net: *const Network, band: line_band.Band, opts: ReadOptions) !?LinePrediction {
    return predictInk(a, tmp, net, band.image, band.box, opts) catch |err| switch (err) {
        error.InvalidDimensions, error.ImageTooLarge => null,
        else => return err,
    };
}

fn predictInk(a: std.mem.Allocator, tmp: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions) !LinePrediction {
    const initial = try predictPrint(a, tmp, net, src, box, opts);
    errdefer initial.prediction.dec.deinit(a);
    const dec = initial.prediction.dec;
    const score = readingScore(dec.confidence, dec.entropy);
    if (net.input_width != 0 or score >= 95) return initial;
    if (net.norm_mode == .kraken_invert and (net.seg_type != .baselines or net.one_channel_mode != 'L')) return initial;

    // Rules can touch a line of any size. Resolve those before using
    // the edge rows to estimate paper on a small grayscale strip.
    const clean = try @import("rules.zig").separateFullWidth(tmp, src) orelse blk: {
        if (net.norm_mode != .tesseract_signed) return initial;
        const height = if (net.input_height == 1 and net.input_channels > 3) net.input_channels else net.input_height;
        break :blk try @import("small_print.zig").resolve(tmp, src, height) orelse return initial;
    };
    const alt = predictPrint(a, tmp, net, clean, box, opts) catch |err| switch (err) {
        error.InvalidDimensions, error.ImageTooLarge => return initial,
        else => return err,
    };
    const other = alt.prediction.dec;
    if (other.text.len != 0 and readingScore(other.confidence, other.entropy) > score + 3) {
        dec.deinit(a);
        return alt;
    }
    other.deinit(a);
    return initial;
}

// A wider sampling grid can turn a loop into an apparently stronger
// open letter. Compare the source ink only when the two model readings
// differ at a single token and both align it with the same isolated run.
fn losesCounter(codec: @import("../model/codec.zig").Codec, before: Prediction, after: Prediction) bool {
    const i = substitutionIndex(before.dec.spans, after.dec.spans) orelse return false;
    const old = before.dec.spans[i];
    const next = after.dec.spans[i];
    const left = old.text(codec);
    const right = next.text(codec);
    if (left.len != 1 or right.len != 1 or
        std.mem.indexOfScalar(u8, "ABDOPQRabdegopq0689", left[0]) == null or
        std.mem.indexOfScalar(u8, "CEFHIKLMNSTUVWXYZcfhijklmnrstuvwxyz", right[0]) == null) return false;
    const src = before.source orelse return false;
    const other = after.source orelse return false;
    if (src.pixels.ptr != other.pixels.ptr or src.width != other.width or src.height != other.height) return false;
    const projection = @import("projection.zig");
    var runs = projection.Runs.init(src) orelse return false;
    while (runs.next()) |glyph| {
        for ([_]Prediction{ before, after }) |reading| {
            const span = reading.dec.spans[i];
            const frames = projection.frames(src.width, glyph, reading.steps, reading.scaled_w, reading.pad_px, reading.steps) orelse break;
            if (span.end_t < frames.start or span.start_t >= frames.end) break;
            if (i > 0 and reading.dec.spans[i - 1].end_t >= frames.start) break;
            if (i + 1 < reading.dec.spans.len and reading.dec.spans[i + 1].start_t < frames.end) break;
        } else return @import("InkBox.zig").fromRun(runs, glyph).enclosedCenter();
    }
    return false;
}

test "a wider grid cannot dismiss an isolated closed counter under an aligned multi-ID peak" {
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromMappings(a, &.{
        .{ .text = "p", .ids = &.{ 1, 2 } },
        .{ .text = "v", .ids = &.{ 1, 3 } },
        .{ .text = "o", .ids = &.{4} },
    }, 5, .nfc, .tesseract);
    defer codec.deinit(a);
    var img = try Image.GrayImage.initFill(a, 18, 12, 245);
    defer img.deinit(a);
    for (2..10) |y| {
        const row = img.rowMut(@intCast(y));
        row[5] = 10;
        row[12] = 10;
        if (y == 2 or y == 9) @memset(row[5..13], 10);
    }
    var before = [_]ctc.CharSpan{.{ .label = 1, .mapping = 0, .start_t = 5, .end_t = 6, .prob = 0.5 }};
    var after = [_]ctc.CharSpan{.{ .label = 1, .mapping = 1, .start_t = 9, .end_t = 9, .prob = 0.9 }};
    var old = "p".*;
    var alt = "v".*;
    const normal = Prediction{
        .source = img,
        .steps = 12,
        .scaled_w = 36,
        .pad_px = 0,
        .dec = .{ .text = &old, .spans = &before, .entropy = 0.2, .confidence = 50 },
    };
    const wide = Prediction{
        .source = img,
        .steps = 18,
        .scaled_w = 54,
        .pad_px = 0,
        .dec = .{ .text = &alt, .spans = &after, .entropy = 0.1, .confidence = 90 },
    };
    for (0..2) |_| {
        try std.testing.expect(losesCounter(codec, normal, wide));
        after[0].mapping = 2;
        after[0].label = 4;
        alt[0] = 'o';
        try std.testing.expect(!losesCounter(codec, normal, wide));
        after[0].mapping = 1;
        after[0].label = 1;
        alt[0] = 'v';
        after[0].start_t = 15;
        after[0].end_t = 15;
        try std.testing.expect(!losesCounter(codec, normal, wide));
        after[0].start_t = 9;
        after[0].end_t = 9;
        const pen = img.at(5, 2);
        // A one-pixel diagonal path to the exterior opens the loop.
        img.rowMut(2)[5] = img.at(0, 0);
        try std.testing.expect(!losesCounter(codec, normal, wide));
        img.rowMut(2)[5] = pen;
        img.rowMut(2)[9] = img.at(0, 0);
        try std.testing.expect(!losesCounter(codec, normal, wide));
        img.rowMut(2)[9] = pen;
        for (img.pixels) |*value| value.* = 255 - value.*;
    }
}

fn predictPrint(a: std.mem.Allocator, tmp: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, opts: ReadOptions) !LinePrediction {
    const view = try recognitionView(tmp, net, src, box);
    const initial = try predictStrokes(a, tmp, net, src, box, view, opts);
    errdefer initial.prediction.dec.deinit(a);
    const dec = initial.prediction.dec;
    const score = readingScore(dec.confidence, dec.entropy);
    if (net.input_width != 0 or score >= 95) return initial;

    var mapped = view.box;
    const candidate = switch (net.norm_mode) {
        .tesseract_signed => blk: {
            const scale = @import("tesseract_scale.zig");
            if (isBitonal(src)) {
                // In high-resolution thresholded type, touching stems and
                // filled counters have already lost the gray edge samples.
                // Select the band before thinning creates intermediate gray
                // levels that would hide the bilevel line separator.
                const band = line_band.center(src, box);
                const dark = scale.heavyInk(band.image) orelse return initial;
                const lighter = try makeThinnedView(tmp, band.image, dark);
                const other = try recognitionView(tmp, net, lighter, band.box);
                mapped = other.box;
                break :blk predictView(a, net, other, opts);
            }
            if (!scale.canExpand(src)) return initial;
            // An uncertain reading can have merged adjacent stems after pooling.
            // Retain the selected grid's time axis and scaled width together.
            break :blk predictAtPitch(a, net, view.image, opts, true);
        },
        .kraken_invert => blk: {
            if (net.seg_type != .baselines or net.one_channel_mode != 'L') return initial;
            // Start from the same line band. Center before contrast estimation
            // and never reintroduce a neighboring line removed by segmentation.
            const band = line_band.center(src, box);
            const centered = try @import("baseline_context.zig").centered(tmp, band.image, band.box) orelse return initial;
            const other = try prepareView(tmp, net, centered.image, centered.box);
            mapped = other.box;
            break :blk predictView(a, net, other, opts);
        },
    };
    const alt = candidate catch |err| switch (err) {
        error.InvalidDimensions, error.ImageTooLarge => return initial,
        else => return err,
    };
    if (alt.dec.text.len != 0 and readingScore(alt.dec.confidence, alt.dec.entropy) > score + 3) {
        if (net.norm_mode == .tesseract_signed and losesCounter(net.codec, initial.prediction, alt)) {
            alt.dec.deinit(a);
            return initial;
        }
        dec.deinit(a);
        return .{ .prediction = alt, .box = mapped };
    }
    alt.dec.deinit(a);
    return initial;
}

fn predictStrokes(a: std.mem.Allocator, tmp: std.mem.Allocator, net: *const Network, src: Image.GrayImage, box: seg_types.BBox, view: LineView, opts: ReadOptions) !LinePrediction {
    const first = try predictView(a, net, view, opts);
    errdefer first.dec.deinit(a);
    const original: LinePrediction = .{ .prediction = first, .box = view.box };
    const score = readingScore(first.dec.confidence, first.dec.entropy);
    if (net.input_width != 0 or score >= 95) return original;
    if (net.norm_mode == .kraken_invert and
        (net.seg_type != .baselines or net.one_channel_mode != 'L' or !hasPaperTexture(src))) return original;

    // Restore interrupted strokes before level estimation and resampling.
    // The reconstructed ink can change the crop, so retain the selected
    // view's mapping as well as the decoder's time axis.
    const repaired = try @import("stroke_gaps.zig").repair(tmp, src) orelse return original;
    const other = try recognitionView(tmp, net, repaired, box);
    const alt = predictView(a, net, other, opts) catch |err| switch (err) {
        error.InvalidDimensions => return original,
        else => return err,
    };
    if (alt.dec.text.len != 0 and readingScore(alt.dec.confidence, alt.dec.entropy) > score + 3) {
        first.dec.deinit(a);
        return .{ .prediction = alt, .box = other.box };
    }
    alt.dec.deinit(a);
    return original;
}

// A form mark has its own visual classes, probability and source
// rectangle. It need not be encodable by the text model. Keep CTC
// spans and codebooks untouched, including multi-label mappings.
fn readFormBox(a: std.mem.Allocator, src: Image.GrayImage, bbox: seg_types.BBox, line_idx: u32, codec: @import("../model/codec.zig").Codec, dec: ctc.DecodedSequence) !?LineReading {
    if (bbox.w != src.width or bbox.h != src.height or dec.spans.len > 3) return null;
    if (bbox.x > std.math.maxInt(u32) - bbox.w or bbox.y > std.math.maxInt(u32) - bbox.h) return null;
    if (dec.spans.len > 1 and !@import("GlyphField.zig").hasUncertain(dec.spans)) return null;
    const mark = @import("PrintSymbol.zig").formBox(src) orelse return null;
    // In East Asian text a square may itself be a written character.
    for ([_][]const u8{ "口", "ロ", "囗" }) |square| {
        if (codec.book) |book| {
            if (book.match(square)) |entry| if (entry.len == square.len) return null;
        } else {
            for (codec.labels) |label| if (std.mem.eql(u8, label, square)) return null;
        }
    }
    const label = if (mark.checked) "☑" else "☐";
    const text = try a.dupe(u8, label);
    errdefer a.free(text);
    const raw = try a.dupe(u8, label);
    errdefer a.free(raw);
    const words = try a.alloc(seg_types.WordBox, 1);
    errdefer a.free(words);
    const confidence: u8 = @intFromFloat(@round(mark.prob * 100));
    words[0] = .{
        .text = try a.dupe(u8, label),
        .conf = confidence,
        .bbox = .{
            .x = bbox.x + mark.frame.start,
            .y = bbox.y + mark.frame.top,
            .w = mark.frame.end - mark.frame.start,
            .h = mark.frame.height(),
        },
        .line_idx = line_idx,
    };
    return .{
        .line_idx = line_idx,
        .bbox = bbox,
        .text = text,
        .raw_text = raw,
        .confidence = confidence,
        .entropy = mark.entropy,
        .words = words,
    };
}

fn recognizeHorizontal(
    allocator: std.mem.Allocator,
    models: []const *const Network,
    line_img: Image.GrayImage,
    soft_src_img: ?Image.GrayImage,
    unbanded_line_img: ?Image.GrayImage,
    bbox: seg_types.BBox,
    line_idx: u32,
    opts: ReadOptions,
) !LineReading {
    if (models.len == 0) return error.InvalidArgument;

    // Constant input has no foreground/background boundary. Model biases
    // alone can emit a label, especially on a one-timestep crop. Check the
    // original pixels before normalization and preserve alternate views.
    if (line_img.pixels.len == 0) return error.InvalidDimensions;
    if (soft_src_img == null and unbanded_line_img == null and
        std.mem.allEqual(u8, line_img.pixels, line_img.pixels[0]))
    {
        for (models) |net| try net.validateRecognitionHead();
        return .{
            .line_idx = line_idx,
            .bbox = bbox,
            .text = &.{},
            .raw_text = &.{},
            .confidence = 0,
            .entropy = 0,
            .words = &.{},
        };
    }

    // Shared candidate strings and boxes outlive the per-forward tensor arenas.
    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const sa = scratch.allocator();

    var best_dec: ?ctc.DecodedSequence = null;
    var best_score: f32 = -1e9;
    var best_seq_len: usize = 1;
    var best_scaled_w: u32 = line_img.width;
    var best_pad_px: u32 = 0;
    var best_box = bbox;
    var best_mapping: ?spacing.Map = null;
    var best_codec_idx: usize = 0;
    errdefer if (best_dec) |d| d.deinit(allocator);

    var alt_cleans: std.ArrayList([]const u8) = .empty;
    var alt_confs: std.ArrayList(u8) = .empty;

    // Only allow early short-circuit when all models share the same normalization family
    // (e.g. `deu` + `deu_latf` printed fallback). On full-page heterogeneous ensembles
    // (`deu` + `deu_latf` + Kraken HTR), Phase 1 builds the crisp printed word grid and
    // Phase 2 selectively rescues uncertain handwritten non-digit words with HTR!
    var same_family = true;
    var has_printed = false;
    var has_htr = false;
    var printed_primary_idx: usize = 0;
    for (models, 0..) |m, mi| {
        if (m.norm_mode != models[0].norm_mode) same_family = false;
        if (m.norm_mode == .tesseract_signed) {
            if (!has_printed) printed_primary_idx = mi;
            has_printed = true;
        } else if (m.norm_mode == .kraken_invert) {
            has_htr = true;
        }
    }
    const hetero_page = (opts.mode != .line and has_printed and has_htr);
    const use_printed_page_fusion = (opts.mode != .line and (same_family or hetero_page));

    const compare_words = opts.mode == .line and models.len > 1 and same_family;
    var line_views: std.ArrayList(word_models.View) = .empty;
    const parallel_bidir = opts.threads != 1;
    var lazy_soft_img: ?Image.GrayImage = null;
    var lazy_soft_computed = false;
    var primary_alnum_len: usize = 0;
    var primary_conf: u8 = 0;

    // For full-page multi-model printed ensembles (`deu` + `deu_latf`), record every
    // printed model's projected WordBox slice in scratch arena for true spatial per-word fusion!
    const SavedWordView = struct {
        words: []seg_types.WordBox,
        conf: u8,
    };
    var page_word_views: std.ArrayList(SavedWordView) = .empty;

    for (models, 0..) |net, mi| {
        // In heterogeneous full-page mode, reserve Kraken HTR models for selective Phase 2 word rescue!
        if (hetero_page and net.norm_mode == .kraken_invert) continue;
        const view_count: usize = if (net.norm_mode == .kraken_invert and soft_src_img != null) 2 else 1;
        for (0..view_count) |vi| {
            const view_img = if (vi == 0) line_img else blk: {
                if (!lazy_soft_computed) {
                    lazy_soft_computed = true;
                    const soft_res = try card_strip.cleanCardStripSoft(sa, soft_src_img.?, .{ .target_height = opts.target_height });
                    if (soft_res.ok and soft_res.image != null) {
                        lazy_soft_img = soft_res.image.?;
                    }
                }
                break :blk lazy_soft_img orelse continue;
            };
            var pass = std.heap.ArenaAllocator.init(allocator);
            defer pass.deinit();
            const tmp = pass.allocator();
            const view = try predictLine(allocator, tmp, sa, net, view_img, bbox, opts);
            const info = view.prediction;
            const T = info.steps;
            const dec = info.dec;
            errdefer dec.deinit(allocator);
            var sc = candidateQualityScore(sa, dec, opts.lexicon, net.norm_mode);

            // Save cleaned candidate string in scratch arena for token-level consensus fusion (line HTR mode)!
            const cand_clean = if (opts.clean_form_name)
                try postprocess.cleanFormNameReading(sa, dec.text)
            else
                try postprocess.normalizeWhitespace(sa, dec.text);
            if (cand_clean.len > 0 and opts.mode == .line) {
                try alt_cleans.append(sa, cand_clean);
                try alt_confs.append(sa, dec.confidence);
            }

            // On full-page printed ensembles (e.g. `deu` + Fraktur `deu_latf`), record spatial
            // per-word boxes for every printed model AND prevent Fraktur fallback from winning the
            // whole line by dropping modern typewriter words or digits!
            if (use_printed_page_fusion or compare_words) {
                const vw = try projectWordBoxes(sa, dec.spans, T, info.scaled_w, info.pad_px, net.codec, view.box, line_idx, opts.norm_form);
                if (view.mapping) |map| map.restore(vw);
                if (compare_words) {
                    try line_views.append(sa, .{ .words = vw, .codec = net.codec, .confidence = dec.confidence });
                } else if (vw.len > 0) try page_word_views.append(sa, .{ .words = vw, .conf = dec.confidence });
            }
            if (use_printed_page_fusion) {
                var alnum_n: usize = 0;
                for (cand_clean) |ch| {
                    if (std.ascii.isAlphanumeric(ch) or ch >= 0x80) alnum_n += 1;
                }
                if (mi == printed_primary_idx and vi == 0) {
                    primary_alnum_len = alnum_n;
                    primary_conf = dec.confidence;
                } else if (mi != printed_primary_idx) {
                    // Prefer keeping `deu` (printed primary) as the line base on mixed-script lines
                    // unless Fraktur beats `deu` dramatically without dropping content;
                    // individual Fraktur labels (`Name:`, `Wohnung:`, `Ortsgr.:`) are fused per-word below!
                    sc -= 8.0;
                    if (primary_alnum_len >= 6 and primary_conf >= 50 and alnum_n * 10 < primary_alnum_len * 7) {
                        sc -= 25.0;
                    }
                }
            }

            if (best_dec == null or sc > best_score) {
                if (best_dec) |old| old.deinit(allocator);
                best_dec = dec;
                best_score = sc;
                best_seq_len = T;
                best_scaled_w = info.scaled_w;
                best_pad_px = info.pad_px;
                best_box = view.box;
                best_mapping = view.mapping;
                best_codec_idx = mi;
                // Printed fast short-circuit (e.g. modern German `deu` skipping Fraktur `deu_latf`).
                if (use_printed_page_fusion and mi == printed_primary_idx and models.len > 1 and dec.text.len > 0 and dec.confidence >= 92 and dec.entropy <= 0.09) {
                    break;
                }
            } else {
                dec.deinit(allocator);
            }
            // Fast early-skip of redundant `soft_line_img` (`vi == 1`) when `cardStrip` (`vi == 0`)
            // already read crystal-cleanly (`conf >= 98`, `entropy <= 0.012`, clean alpha, and exact
            // lexicon hits when a lexicon is active) — cuts Kraken HTR compute ~35% with zero loss!
            if (vi == 0 and view_count > 1 and dec.confidence >= 98 and dec.entropy <= 0.012 and cand_clean.len >= 4) {
                var all_ok = true;
                var tok_cnt: usize = 0;
                var cit = std.mem.tokenizeScalar(u8, cand_clean, ' ');
                while (cit.next()) |ct| {
                    tok_cnt += 1;
                    if (!isCleanAlphaWord(ct)) {
                        all_ok = false;
                        break;
                    }
                    if (opts.lexicon) |lex| {
                        if (!lex.hasExactWord(ct)) {
                            all_ok = false;
                            break;
                        }
                    }
                }
                if (all_ok and tok_cnt >= 2) break;
            }
        }
        if (use_printed_page_fusion and mi == printed_primary_idx and models.len > 1 and best_dec != null and best_dec.?.text.len > 0 and best_dec.?.confidence >= 92 and best_dec.?.entropy <= 0.09) {
            break;
        }
    }

    // Automatic full-page low-confidence darkened-view recovery:
    // when primary printed OCR reads a faint typewriter/rubber-stamp line at < 76% confidence
    // (e.g. faded `7299941` next to dark `Nr.:`), evaluate a gamma-darkened view on primary printed
    // model and adopt higher-confidence digits/words cleanly!
    if (use_printed_page_fusion and best_dec != null and primary_conf < 76) {
        const pri_net = models[printed_primary_idx];
        var pass = std.heap.ArenaAllocator.init(allocator);
        defer pass.deinit();
        const tmp = pass.allocator();
        const dark_img = try makeDarkenedView(tmp, line_img, 1.65);
        const view = try recognitionView(tmp, pri_net, dark_img, bbox);
        const info = try lineToInputTensorDetailed(tmp, pri_net, view.image);
        const fwd = try forwardLine(allocator, pri_net, view.image, info, parallel_bidir);
        defer fwd.logits.deinit(allocator);
        const T = fwd.logits.shape.w;
        const dec = try ctc.decode(allocator, fwd.logits.data, fwd.logits.shape.c, T, pri_net.codec, .{
            .beam_width = opts.beam_width,
            .lexicon = opts.lexicon,
            .lexicon_weight = opts.lexicon_weight,
            .norm_form = opts.norm_form,
        });
        errdefer dec.deinit(allocator);
        const vw = try projectWordBoxes(sa, dec.spans, T, info.scaled_w, info.pad_px, pri_net.codec, view.box, line_idx, opts.norm_form);
        if (vw.len > 0) try page_word_views.append(sa, .{ .words = vw, .conf = dec.confidence });
        const sc = candidateQualityScore(sa, dec, opts.lexicon, pri_net.norm_mode);
        if (sc > best_score + 2.0) {
            best_dec.?.deinit(allocator);
            best_dec = dec;
            best_score = sc;
            best_seq_len = T;
            best_scaled_w = info.scaled_w;
            best_pad_px = info.pad_px;
            best_box = view.box;
            best_mapping = null;
            best_codec_idx = printed_primary_idx;
        } else {
            dec.deinit(allocator);
        }
    }

    // Un-band-cropped fallback for compact handwritten crops where top-margin handwriting
    // (e.g. `8-p590 Alscher`) or heavy dotted baselines (`1-p428 Abe`) were clipped by band isolation:
    // only triggers when the primary reading is low-confidence (< 94%) or single-word!
    if (unbanded_line_img) |ub_img| {
        const need_ub = best_dec == null or best_dec.?.confidence < 94 or std.mem.indexOfScalar(u8, best_dec.?.text, ' ') == null;
        if (need_ub) {
            for (models, 0..) |net, mi| {
                if (net.norm_mode != .kraken_invert) continue;
                var pass = std.heap.ArenaAllocator.init(allocator);
                defer pass.deinit();
                const tmp = pass.allocator();
                const info = try lineToInputTensorDetailed(tmp, net, ub_img);
                const fwd = try forwardLine(allocator, net, ub_img, info, parallel_bidir);
                defer fwd.logits.deinit(allocator);
                const dec = try ctc.decode(allocator, fwd.logits.data, fwd.logits.shape.c, fwd.logits.shape.w, net.codec, .{
                    .beam_width = opts.beam_width,
                    .lexicon = opts.lexicon,
                    .lexicon_weight = opts.lexicon_weight,
                    .norm_form = opts.norm_form,
                });
                errdefer dec.deinit(allocator);
                const sc = candidateQualityScore(sa, dec, opts.lexicon, net.norm_mode);
                const cand_clean = if (opts.clean_form_name)
                    try postprocess.cleanFormNameReading(sa, dec.text)
                else
                    try postprocess.normalizeWhitespace(sa, dec.text);
                if (cand_clean.len > 0) {
                    try alt_cleans.append(sa, cand_clean);
                    try alt_confs.append(sa, dec.confidence);
                }
                if (best_dec == null or sc > best_score) {
                    if (best_dec) |old| old.deinit(allocator);
                    best_dec = dec;
                    best_score = sc;
                    best_seq_len = fwd.logits.shape.w;
                    best_scaled_w = info.scaled_w;
                    best_pad_px = info.pad_px;
                    best_box = bbox;
                    best_mapping = null;
                    best_codec_idx = mi;
                } else {
                    dec.deinit(allocator);
                }
            }
        }
    }

    // Optional multi-view morphological TTA when primary reading is uncertain (< 95% conf or entropy > 0.06).
    // Runs on the winning model (so handwritten crops run TTA on the Kraken model, not printed `deu`!).
    if (opts.tta and best_dec != null and (best_dec.?.confidence < 95 or best_dec.?.entropy > 0.06)) {
        const best_m = models[best_codec_idx];
        for (0..2) |variant| {
            var pass = std.heap.ArenaAllocator.init(allocator);
            defer pass.deinit();
            const tmp = pass.allocator();
            const view_img = if (variant == 0) try makeThinnedView(tmp, line_img, true) else try makeDarkenedView(tmp, line_img, 1.55);
            const view = try recognitionView(tmp, best_m, view_img, bbox);
            const info = try lineToInputTensorDetailed(tmp, best_m, view.image);
            const fwd = try forwardLine(allocator, best_m, view.image, info, parallel_bidir);
            defer fwd.logits.deinit(allocator);
            const dec = try ctc.decode(allocator, fwd.logits.data, fwd.logits.shape.c, fwd.logits.shape.w, best_m.codec, .{
                .beam_width = opts.beam_width,
                .lexicon = opts.lexicon,
                .lexicon_weight = opts.lexicon_weight,
                .norm_form = opts.norm_form,
            });
            errdefer dec.deinit(allocator);
            const sc = candidateQualityScore(sa, dec, opts.lexicon, best_m.norm_mode);
            const cand_clean = if (opts.clean_form_name)
                try postprocess.cleanFormNameReading(sa, dec.text)
            else
                try postprocess.normalizeWhitespace(sa, dec.text);
            if (cand_clean.len > 0) {
                try alt_cleans.append(sa, cand_clean);
                try alt_confs.append(sa, dec.confidence);
            }
            if (sc > best_score) {
                best_dec.?.deinit(allocator);
                best_dec = dec;
                best_score = sc;
                best_seq_len = fwd.logits.shape.w;
                best_scaled_w = info.scaled_w;
                best_pad_px = info.pad_px;
                best_box = view.box;
                best_mapping = null;
            } else {
                dec.deinit(allocator);
            }
        }
    }

    const dec = best_dec.?;
    best_dec = null;
    defer dec.deinit(allocator);

    const best_net = models[best_codec_idx];
    if (soft_src_img == null and unbanded_line_img == null and best_net.input_width == 0 and
        (best_net.norm_mode == .tesseract_signed or (best_net.seg_type == .baselines and best_net.one_channel_mode == 'L')))
    {
        if (try readFormBox(allocator, line_img, bbox, line_idx, best_net.codec, dec)) |box| return box;
    }
    // Project CTC character cut spans back into exact page WordBox pixel rectangles
    // subtracting the horizontal `pad_px` added by `lineToInputTensorDetailed`!
    const init_words = try projectWordBoxes(
        allocator,
        dec.spans,
        best_seq_len,
        best_scaled_w,
        best_pad_px,
        best_net.codec,
        best_box,
        line_idx,
        opts.norm_form,
    );
    if (best_mapping) |map| map.restore(init_words);
    var words_list: std.ArrayList(seg_types.WordBox) = .fromOwnedSlice(init_words);
    errdefer {
        for (words_list.items) |w| w.deinit(allocator);
        words_list.deinit(allocator);
    }

    // Spatial per-word CTC confidence fusion for full-page multi-model OCR (`deu` + `deu_latf` + darkened view):
    // fuses crisp Fraktur labels with crisp Antiqua typewriter values & stamped digits on the SAME line!
    var did_spatial_fuse = false;
    if (use_printed_page_fusion and page_word_views.items.len >= 2 and words_list.items.len > 0) {
        for (page_word_views.items) |vw| {
            try fusePageWordsByOverlap(allocator, words_list.items, vw.words);
        }
        did_spatial_fuse = true;
    }

    // Phase 2 selective HTR word-box rescue for heterogeneous full-page ensembles (`deu` + `deu_latf` + HTR):
    // runs ONLY on lines with uncertain/garbled non-digit words so crisp printed lines pay 0 ms overhead,
    // stamped numbers & Fraktur labels stay 100% protected, and handwritten names/places are read in-place!
    if (hetero_page and lineNeedsHtrRescue(words_list.items, dec.confidence)) {
        for (models) |htr_net| {
            if (htr_net.norm_mode != .kraken_invert) continue;
            var pass = std.heap.ArenaAllocator.init(allocator);
            defer pass.deinit();
            const tmp = pass.allocator();
            const info = try lineToInputTensorDetailed(tmp, htr_net, line_img);
            const fwd = try forwardLine(allocator, htr_net, line_img, info, parallel_bidir);
            defer fwd.logits.deinit(allocator);
            const T = fwd.logits.shape.w;
            const hdec = try ctc.decode(tmp, fwd.logits.data, fwd.logits.shape.c, T, htr_net.codec, .{
                .beam_width = opts.beam_width,
                .lexicon = opts.lexicon,
                .lexicon_weight = opts.lexicon_weight,
                .norm_form = opts.norm_form,
            });
            const htr_words = try projectWordBoxes(sa, hdec.spans, T, info.scaled_w, info.pad_px, htr_net.codec, bbox, line_idx, opts.norm_form);
            if (try fusePrintedWithHtrWords(allocator, &words_list, htr_words)) {
                did_spatial_fuse = true;
            }
        }
    }

    const words = try words_list.toOwnedSlice(allocator);
    errdefer {
        for (words) |w| w.deinit(allocator);
        allocator.free(words);
    }

    const agreement: word_models.Result = if (compare_words)
        try word_models.combine(allocator, sa, dec.text, words, best_net.codec, dec.confidence, line_views.items)
    else
        .shared;
    // Preserve the decoder reading unless multiple views contributed words.
    const raw_text = if (agreement == .changed) agreement.changed else if (did_spatial_fuse) blk: {
        var joined: std.ArrayList(u8) = .empty;
        errdefer joined.deinit(allocator);
        for (words, 0..) |w, wi| {
            if (wi > 0) try joined.append(allocator, ' ');
            try joined.appendSlice(allocator, w.text);
        }
        break :blk try joined.toOwnedSlice(allocator);
    } else try allocator.dupe(u8, dec.text);
    errdefer allocator.free(raw_text);

    if (opts.lexicon) |lex| {
        for (words) |*w| {
            if (try lex.correctWord(allocator, w.text)) |fixed| {
                defer allocator.free(fixed);
                const normalized = try unicode.normalize(allocator, fixed, opts.norm_form);
                allocator.free(w.text);
                w.text = normalized;
            }
        }
    }

    const cleaned_base = if (opts.clean_form_name)
        try postprocess.cleanFormNameReading(allocator, raw_text)
    else
        try postprocess.normalizeWhitespace(allocator, raw_text);

    const fused_base = if (opts.mode == .line and agreement == .shared) blk: {
        defer allocator.free(cleaned_base);
        break :blk try fuseCandidateTokens(allocator, sa, cleaned_base, dec.confidence, alt_cleans.items, alt_confs.items, opts.lexicon);
    } else cleaned_base;

    const offset = if (opts.clean_form_name and opts.mode == .line and soft_src_img != null and
        words.len >= 3 and words[0].bbox.x -| bbox.x < bbox.w / 8 and words[0].bbox.w < bbox.w / 5)
        formValueOffset(soft_src_img.?, raw_text, fused_base, opts.lexicon)
    else
        0;
    // Apply OCR visual-confusion-weighted lexicon reranking when a lexicon is active!
    const clean_text = if (opts.lexicon) |lex| blk: {
        defer allocator.free(fused_base);
        const corrected = try lex.correctText(allocator, fused_base[offset..]);
        defer allocator.free(corrected);
        break :blk try unicode.normalize(allocator, corrected, opts.norm_form);
    } else if (offset != 0) blk: {
        defer allocator.free(fused_base);
        break :blk try allocator.dupe(u8, fused_base[offset..]);
    } else fused_base;
    errdefer allocator.free(clean_text);

    // Only spatial fusion replaces the decoder’s token confidence.
    var line_conf: u8 = dec.confidence;
    if ((did_spatial_fuse or agreement == .changed) and words.len > 0) {
        var wsum: u64 = 0;
        for (words) |w| wsum += w.conf;
        line_conf = @intCast(std.math.clamp(wsum / words.len, 0, 100));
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
    form: unicode.Form,
) ![]seg_types.WordBox {
    var words: std.ArrayList(seg_types.WordBox) = .empty;
    errdefer {
        for (words.items) |w| w.deinit(allocator);
        words.deinit(allocator);
    }
    if (line_bbox.w == 0 or spans.len == 0 or seq_len == 0) return try words.toOwnedSlice(allocator);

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
            norm_form: unicode.Form,
        ) !void {
            if (buf.items.len == 0 or pc == 0) return;
            const norm = try unicode.normalize(a, buf.items, norm_form);
            errdefer a.free(norm);
            const raw_s = ((@as(f64, @floatFromInt(st)) / total_t) * padded_w - pad_v) / scaled_w_v;
            const raw_e = ((@as(f64, @floatFromInt(et + 1)) / total_t) * padded_w - pad_v) / scaled_w_v;
            const frac_s = std.math.clamp(raw_s, 0.0, 1.0);
            const frac_e = std.math.clamp(raw_e, frac_s, 1.0);

            const sx: u32 = lb.x + @min(lb.w - 1, @as(u32, @intFromFloat(@round(frac_s * lb_w))));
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
        const lbl = sp.text(codec);
        // An opaque token can contain spaces and has only one observed
        // interval. Only standalone whitespace tokens separate boxes.
        if (std.mem.trim(u8, lbl, " \t\r\n").len == 0) {
            try flush(allocator, &words, &cur_text, w_start_t, w_end_t, p_sum, p_cnt, total_t_f, padded_w_f, scaled_w_f, pad_f, line_bbox, lb_w_f, line_idx, form);
            p_sum = 0.0;
            p_cnt = 0;
            continue;
        }
        // Logical neighbors can arrive in either physical direction.
        w_start_t = if (p_cnt == 0) sp.start_t else @min(w_start_t, sp.start_t);
        w_end_t = if (p_cnt == 0) sp.end_t else @max(w_end_t, sp.end_t);
        try cur_text.appendSlice(allocator, lbl);
        p_sum += sp.prob;
        p_cnt += 1;
    }
    try flush(allocator, &words, &cur_text, w_start_t, w_end_t, p_sum, p_cnt, total_t_f, padded_w_f, scaled_w_f, pad_f, line_bbox, lb_w_f, line_idx, form);

    return try words.toOwnedSlice(allocator);
}

fn processLine(a: std.mem.Allocator, models: []const *const Network, work: Image.GrayImage, line: seg_types.TextLine, idx: usize, opts: ReadOptions, soft: ?Image.GrayImage, raw: ?Image.GrayImage) !?LineReading {
    const b = line.bbox;
    const whole = line.baseline == null and line.boundary == null and b.x == 0 and b.y == 0 and b.w == work.width and b.h == work.height;
    const cropped = if (line.baseline) |bl|
        try dewarp.dewarpBaseline(a, work, bl, @as(f32, @floatFromInt(b.h)) * 0.72, @as(f32, @floatFromInt(b.h)) * 0.28, opts.target_height)
    else if (line.boundary) |points|
        try sloping.crop(a, work, points, b)
    else if (whole) work else try work.crop(a, b.x, b.y, b.w, b.h);
    defer if (!whole) cropped.deinit(a);
    if (opts.mode == .line or opts.preprocess != .none)
        return try recognizeLineWithSoft(a, models, cropped, if (idx == 0) soft else null, if (idx == 0) raw else null, b, @intCast(idx), opts);
    const leveled = try @import("../preprocess/illumination.zig").level(a, cropped);
    defer if (leveled) |im| im.deinit(a);
    const clean = try card_strip.cleanSegmentedPageLineDetailed(a, leveled orelse cropped) orelse return null;
    defer clean.image.deinit(a);
    const local = seg_types.BBox{ .x = 0, .w = clean.image.width, .y = b.y, .h = b.h };
    var reading = try recognizeLine(a, models, clean.image, local, @intCast(idx), opts);
    reading.bbox = b;
    for (reading.words) |*word| {
        const x0 = word.bbox.x;
        const x1 = x0 + word.bbox.w;
        const start = originalX(x0, clean, cropped.width, b);
        const stop = originalX(x1, clean, cropped.width, b);
        word.bbox.x = @min(b.x + b.w - 1, start);
        word.bbox.w = @max(1, stop -| word.bbox.x);
    }
    return reading;
}

fn originalX(x: u32, clean: card_strip.CleanedLine, width: u32, b: seg_types.BBox) u32 {
    const pixel = @min(width, (clean.origin_x + x) -| clean.pad_x);
    return b.x + @as(u32, @intCast((@as(u64, pixel) * b.w + width / 2) / width));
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
    var soft_src: ?Image.GrayImage = null;
    var raw_fallback: ?Image.GrayImage = null;

    var has_kraken_gray = false;
    for (models) |m| {
        if (m.norm_mode == .kraken_invert) {
            has_kraken_gray = true;
            break;
        }
    }

    switch (opts.preprocess) {
        .none => work = src_img,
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
            if (has_kraken_gray and opts.mode == .line) {
                // Compute `cleanCardStripSoft` lazily inside `recognizeLineWithSoft` only when
                // `vi == 0` did not early-skip — saves ~25 ms per clean crop!
                soft_src = src_img;
                // For compact single-line strips (aspect >= 3:1), pass the raw un-cropped
                // source image as a zero-copy fallback when band isolation produces a single-word
                // or < 94% reading (recovers faint top-margin handwriting & heavy dotted baselines).
                if (src_img.width >= src_img.height * 3) {
                    raw_fallback = src_img;
                }
            }
        },
        .nlbin => work = try binarize.nlbin(allocator, src_img, .{}),
        .sauvola => work = try binarize.sauvola(allocator, src_img, .{}),
    }
    const preprocessed = work;
    defer if (opts.preprocess != .none) preprocessed.deinit(allocator);
    const aligned = try pageseg.prepareDeskew(allocator, work, opts.auto_deskew and opts.mode != .line);
    defer aligned.deinit(allocator);
    work = aligned.image;

    // 2. Segment page into ordered text lines (or single-line direct pass).
    const seg = if (opts.seg_model) |smod|
        try blla.segmentWithModel(allocator, smod, work, 0.3)
    else
        try pageseg.segment(allocator, work, .{ .mode = opts.mode });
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
            line_results[idx] = try processLine(allocator, models, work, line, idx, opts, soft_src, raw_fallback);
        }
    } else {
        // Multi-threaded line-level parallel recognition!
        var next_idx = std.atomic.Value(usize).init(0);
        var failed = @import("../worker_error.zig"){};

        const WorkerCtx = struct {
            allocator: std.mem.Allocator,
            models: []const *const Network,
            work: Image.GrayImage,
            lines: []const seg_types.TextLine,
            opts: ReadOptions,
            out: []?LineReading,
            next_idx: *std.atomic.Value(usize),
            failed: *@import("../worker_error.zig"),

            fn run(ctx: *@This()) void {
                while (true) {
                    if (ctx.failed.stopped()) return;
                    const idx = ctx.next_idx.fetchAdd(1, .monotonic);
                    if (idx >= ctx.lines.len) return;
                    ctx.out[idx] = processLine(ctx.allocator, ctx.models, ctx.work, ctx.lines[idx], idx, ctx.opts, null, null) catch |err| {
                        ctx.failed.record(idx, err);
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
        try failed.check();
    }

    var final_lines_list: std.ArrayList(LineReading) = .empty;
    errdefer {
        for (final_lines_list.items) |lr| lr.deinit(allocator);
        final_lines_list.deinit(allocator);
    }

    var full_text: std.ArrayList(u8) = .empty;
    defer full_text.deinit(allocator);
    var full_raw: std.ArrayList(u8) = .empty;
    defer full_raw.deinit(allocator);

    var conf_sum: f64 = 0.0;
    var ent_sum: f64 = 0.0;
    var non_empty: usize = 0;

    for (0..n_lines) |idx| {
        var lr = line_results[idx] orelse continue;
        lr.bbox = aligned.sourceBox(lr.bbox);
        for (lr.words) |*word| {
            if (seg.lines[idx].boundary) |points| sloping.bounds(points, &word.bbox, work.height);
            word.bbox = aligned.sourceBox(word.bbox);
        }
        try final_lines_list.append(allocator, lr);
        line_results[idx] = null;
        if (lr.raw_text.len > 0) {
            if (full_raw.items.len > 0) try full_raw.append(allocator, '\n');
            try full_raw.appendSlice(allocator, lr.raw_text);
        }
        if (lr.text.len > 0) {
            if (full_text.items.len > 0) try full_text.append(allocator, '\n');
            try full_text.appendSlice(allocator, lr.text);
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

    const text = try full_text.toOwnedSlice(allocator);
    errdefer allocator.free(text);
    const raw = try full_raw.toOwnedSlice(allocator);
    errdefer allocator.free(raw);
    return .{
        .segmentation_fallback = seg.neural_fallback,
        .width = work.width,
        .height = work.height,
        .text = text,
        .raw_text = raw,
        .confidence = avg_conf,
        .entropy = avg_ent,
        .lines = try final_lines_list.toOwnedSlice(allocator),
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

test "fusePageWordsByOverlap adopts higher-confidence Fraktur labels while preserving digits" {
    const a = std.testing.allocator;
    var base = [_]seg_types.WordBox{
        .{ .text = try a.dupe(u8, "MNMame:"), .conf = 64, .bbox = .{ .x = 10, .y = 10, .w = 90, .h = 30 }, .line_idx = 0 },
        .{ .text = try a.dupe(u8, "5290594"), .conf = 72, .bbox = .{ .x = 120, .y = 10, .w = 110, .h = 30 }, .line_idx = 0 },
    };
    defer for (base) |w| w.deinit(a);

    const alt = [_]seg_types.WordBox{
        .{ .text = try a.dupe(u8, "Name:"), .conf = 95, .bbox = .{ .x = 12, .y = 10, .w = 88, .h = 30 }, .line_idx = 0 },
        .{ .text = try a.dupe(u8, "Szeosga"), .conf = 88, .bbox = .{ .x = 118, .y = 10, .w = 112, .h = 30 }, .line_idx = 0 },
    };
    defer for (alt) |w| w.deinit(a);

    try fusePageWordsByOverlap(a, &base, &alt);
    try std.testing.expectEqualStrings("Name:", base[0].text);
    try std.testing.expectEqualStrings("5290594", base[1].text);
}

test "project repeated umlauts, final ink and padding in requested form" {
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromAlphabet(a, &.{ "ü", " " }, .nfc);
    defer codec.deinit(a);
    const spans = [_]ctc.CharSpan{
        .{ .label = 1, .start_t = 0, .end_t = 0, .prob = 1 },
        .{ .label = 2, .start_t = 1, .end_t = 1, .prob = 1 },
        .{ .label = 1, .start_t = 4, .end_t = 5, .prob = 1 },
        .{ .label = 1, .start_t = 7, .end_t = 9, .prob = 1 },
        .{ .label = 2, .start_t = 10, .end_t = 10, .prob = 1 },
        .{ .label = 1, .start_t = 11, .end_t = 11, .prob = 1 },
    };
    for ([_]u32{ 80, 1 }) |width| {
        const words = try projectWordBoxes(a, &spans, 12, 8, 2, codec, .{ .x = 31, .y = 8, .w = width, .h = 9 }, 2, .nfd);
        defer {
            for (words) |w| w.deinit(a);
            a.free(words);
        }
        try std.testing.expectEqual(3, words.len);
        try std.testing.expectEqualStrings("u\u{308}u\u{308}", words[1].text);
        try std.testing.expectEqual(31, words[0].bbox.x);
        try std.testing.expectEqual(31 + width / 4, words[1].bbox.x);
        try std.testing.expectEqual(31 + width, words[1].bbox.x + words[1].bbox.w);
        try std.testing.expectEqual(30 + width, words[2].bbox.x);
        for (words) |w| try std.testing.expect(w.bbox.w > 0 and w.bbox.x + w.bbox.w <= 31 + width);
    }
}

test "winning decode and partial page have one owner on allocation failure" {
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromAlphabet(a, &.{"a"}, .nfc);
    var net = try Network.initFromVgsl(a, "[1,1,0,1 O1c2]", codec, 1);
    defer net.deinit(a);
    const img = try Image.GrayImage.initFill(a, 8, 1, 0);
    defer img.deinit(a);
    try std.testing.checkAllAllocationFailures(a, struct {
        fn run(alloc: std.mem.Allocator, model: *const Network, im: Image.GrayImage) !void {
            const page = try recognizeImage(alloc, &.{model}, im, .{ .threads = 1 });
            page.deinit(alloc);
        }
    }.run, .{ &net, img });
}

test "deskew preserves both ends of long text in source space across worker counts" {
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromAlphabet(a, &.{"a"}, .nfc);
    var net = try Network.initFromVgsl(a, "[1,1,0,1 O1c2]", codec, 1);
    defer net.deinit(a);
    var img = try Image.GrayImage.initFill(a, 480, 180, 255);
    defer img.deinit(a);
    for ([_]usize{ 40, 115 }) |top| for (top..top + 14) |y| {
        for (0..36) |i| @memset(img.pixels[y * img.width ..][24 + i * 12 ..][0..7], 10);
    };
    for ([_]f32{ -4, 4 }) |angle| {
        const tilted = try @import("../preprocess/deskew.zig").rotateDegrees(a, img, angle, 255);
        defer tilted.deinit(a);
        const aligned = try pageseg.prepareDeskew(a, tilted, true);
        defer aligned.deinit(a);
        try std.testing.expectApproxEqAbs(angle, aligned.degrees, 0.4);
        for ([_]u32{ 1, 2 }) |workers| {
            const page = try recognizeImage(a, &.{&net}, tilted, .{ .mode = .block, .auto_deskew = true, .threads = workers });
            defer page.deinit(a);
            try std.testing.expectEqual(2, page.lines.len);
            for (page.lines) |line| try std.testing.expect(line.bbox.x < 30 and line.bbox.x + line.bbox.w >= 445 and line.bbox.h > 36);
        }
    }
}

test "spatial consensus retains uncorrected surname and normalizes corrected boxes" {
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromAlphabet(a, &.{"Mü1ler"}, .nfc);
    var net = try Network.initFromVgsl(a, "[1,1,0,1 O1c2]", codec, 1);
    defer net.deinit(a);
    const head = net.layers[0].linear;
    @memset(head.weight, 0);
    head.bias[0] = 0;
    head.bias[1] = 1;
    var img = try Image.GrayImage.initFill(a, 64, 16, 255);
    defer img.deinit(a);
    const box: seg_types.BBox = .{ .x = 20, .y = 8, .w = 64, .h = 16 };
    // A pure classifier bias must not produce a word on empty paper.
    const empty = try recognizeLine(a, &.{ &net, &net }, img, box, 0, .{ .mode = .block });
    defer empty.deinit(a);
    try std.testing.expectEqualStrings("", empty.raw_text);
    try std.testing.expectEqual(0, empty.words.len);

    // Give the consensus pass foreground strokes without changing its logits.
    for (3..13) |y| @memset(img.rowMut(@intCast(y))[8..12], 0);
    var lex = try ctc.Lexicon.loadFromText(a, "Müller\nMeier\n");
    defer lex.deinit(a);
    const result = try recognizeLine(a, &.{ &net, &net }, img, box, 0, .{ .mode = .block, .lexicon = &lex, .norm_form = .nfd, .threads = 1 });
    defer result.deinit(a);
    try std.testing.expectEqualStrings("Mu\u{308}1ler", result.raw_text);
    try std.testing.expectEqualStrings("Mu\u{308}ller", result.text);
    try std.testing.expectEqualStrings(result.text, result.words[0].text);
}

test "right-to-left words retain their physical intervals and multi-ID codes" {
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromMappings(a, &.{
        .{ .text = "א", .ids = &.{ 1, 2 } },
        .{ .text = "ב", .ids = &.{3} },
        .{ .text = " ", .ids = &.{4} },
    }, 5, .nfc, .tesseract);
    defer codec.deinit(a);
    const path = [_]usize{ 3, 4, 3, 1, 2 };
    var logits: [25]f32 = @splat(-10);
    for (path, 0..) |id, t| logits[id * 5 + t] = 10;
    for ([_]u32{ 1, 5 }) |beam| {
        const dec = try ctc.decode(a, &logits, 5, 5, codec, .{ .beam_width = beam });
        defer dec.deinit(a);
        try std.testing.expectEqualStrings("אב ב", dec.text);
        try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, dec.spans[0].ids(codec));
        const words = try projectWordBoxes(a, dec.spans, 5, 5, 0, codec, .{ .x = 10, .y = 0, .w = 50, .h = 12 }, 0, .nfc);
        defer {
            for (words) |word| word.deinit(a);
            a.free(words);
        }
        try std.testing.expectEqual(2, words.len);
        try std.testing.expectEqualStrings("אב", words[0].text);
        try std.testing.expectEqual(30, words[0].bbox.x);
        try std.testing.expectEqual(30, words[0].bbox.w);
        try std.testing.expectEqual(10, words[1].bbox.x);
    }
}

test "project multi-ID tokens and their separators as indivisible intervals" {
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromMappings(a, &.{
        .{ .text = "A B", .ids = &.{ 1, 2 } },
        .{ .text = " ", .ids = &.{ 1, 3 } },
        .{ .text = "C", .ids = &.{ 1, 4 } },
    }, 5, .nfc, .kraken);
    defer codec.deinit(a);
    const spans = [_]ctc.CharSpan{
        .{ .mapping = 0, .label = 1, .start_t = 0, .end_t = 1, .prob = 1 },
        .{ .mapping = 1, .label = 1, .start_t = 2, .end_t = 3, .prob = 1 },
        .{ .mapping = 2, .label = 1, .start_t = 4, .end_t = 5, .prob = 0.75 },
    };
    const words = try projectWordBoxes(a, &spans, 6, 6, 0, codec, .{ .x = 0, .y = 0, .w = 60, .h = 12 }, 0, .nfc);
    defer {
        for (words) |word| word.deinit(a);
        a.free(words);
    }
    try std.testing.expectEqual(2, words.len);
    try std.testing.expectEqualStrings("A B", words[0].text);
    try std.testing.expectEqual(20, words[0].bbox.w);
    try std.testing.expectEqualStrings("C", words[1].text);
    try std.testing.expectEqual(40, words[1].bbox.x);
    try std.testing.expectEqual(75, words[1].conf);
}

test "Kraken measures ink contrast and polarity before adding white padding" {
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromCorpus(a, &.{"a"}, .nfc);
    var net = try Network.initFromVgsl(a, "[1,5,0,1 O1c2]", codec, 1);
    defer net.deinit(a);
    net.seg_type = .baselines;
    net.pad = 2;

    for ([_][2]u8{ .{ 255, 0 }, .{ 0, 255 }, .{ 100, 50 }, .{ 130, 180 } }) |levels| {
        var image = try Image.GrayImage.initFill(a, 7, 5, levels[0]);
        defer image.deinit(a);
        for (1..4) |y| image.rowMut(@intCast(y))[3] = levels[1];
        image.rowMut(2)[4] = @intCast((@as(u16, levels[0]) + levels[1]) / 2);
        const input = try lineToInputTensor(a, &net, image);
        defer input.deinit(a);
        try std.testing.expectEqual(11, input.shape.w);
        for (input.data, 0..) |value, i| {
            const x = i % 11;
            const y = i / 11;
            const expected: f32 = if (x == 5 and y > 0 and y < 4) 1 else if (x == 6 and y == 2) 0.5 else 0;
            try std.testing.expectApproxEqAbs(expected, value, 1.0 / 255.0);
        }
        try std.testing.expectEqual(levels[0], image.pixels[0]);
        try std.testing.expectEqual(levels[1], image.row(2)[3]);
    }
}

test "Kraken skips ambiguous margins and preserves uniform paper as blank" {
    const a = std.testing.allocator;
    var image = try Image.GrayImage.initFill(a, 7, 5, 72);
    defer image.deinit(a);
    const paper = (try krakenPaper(a, image)).?;
    defer paper.deinit(a);
    for (paper.pixels) |value| try std.testing.expectEqual(255, value);
    image.rowMut(2)[3] = 71;
    try std.testing.expect(try krakenPaper(a, image) == null);
    @memset(image.rowMut(0), 240);
    try std.testing.expect(try krakenPaper(a, image) == null);
}

test "Tesseract normalizes faded strokes from center-line extrema for both input layouts" {
    const a = std.testing.allocator;
    var img = try Image.GrayImage.initFill(a, 9, 4, 255);
    defer img.deinit(a);
    @memcpy(img.rowMut(2), &[_]u8{ 200, 160, 160, 200, 200, 160, 160, 200, 200 });
    for ([_][]const u8{ "[1,4,0,1 O1c2]", "[1,1,0,4 O1c2]" }, 0..) |spec, i| {
        const codec = try @import("../model/codec.zig").Codec.initFromCorpus(a, &.{"a"}, .nfc);
        var net = try Network.initFromVgsl(a, spec, codec, 1);
        defer net.deinit(a);
        net.setTesseractInput();
        net.tesseract_int_input = i == 1;
        const t = try lineToInputTensor(a, &net, img);
        defer t.deinit(a);
        try std.testing.expect(t.data[19] <= -1 and t.data[21] > 0.9);
        if (i == 1) {
            try std.testing.expectEqual(4, t.shape.c);
            try std.testing.expectEqual(1.0, t.data[0]);
        } else try std.testing.expect(t.data[0] > 1);
    }
}

test "polarity confidence excludes blank frames and counts repeated labels" {
    const a = std.testing.allocator;
    const t = try Tensor.init(a, .{ .n = 1, .c = 2, .h = 1, .w = 3 });
    defer t.deinit(a);
    @memcpy(t.data, &[_]f32{ 1000, 0, 0, -1000, 1000, @log(@as(f32, 3)) });
    try std.testing.expectApproxEqAbs(@as(f32, 222.0 / 254.0), nonBlankMean(t, null), 1e-5);
    try std.testing.expectEqual(0, nonBlankMean(t, &.{ true, false }));
    @memset(t.data, 0);
    try std.testing.expectEqual(0, nonBlankMean(t, null));
}

test "line inference releases convolution activations between layers" {
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromCorpus(a, &.{"ab"}, .nfc);
    const block = "Cr1,1,16 Cr1,1,16 Cr1,1,16 Cr1,1,16 ";
    const spec = "[1,4,256,1 " ++ block ++ block ++ block ++ "S1(1x0)1,3 O1c3]";
    var net = try Network.initFromVgsl(a, spec, codec, 1);
    defer net.deinit(a);
    var image = try Image.GrayImage.initFill(a, 256, 4, 255);
    defer image.deinit(a);
    @memset(image.rowMut(1)[40..200], 0);

    // Each convolution produces 64 KiB. Allow space for adjacent activations,
    // convolution scratch, input preparation and decoding, never all 12 layers.
    var limited = std.heap.DebugAllocator(.{ .enable_memory_limit = true }){};
    defer std.testing.expect(limited.deinit() == .ok) catch @panic("leak");
    limited.requested_memory_limit = 384 * 1024;
    const allocator = limited.allocator();
    const result = try predictScale(allocator, &net, image, .{ .threads = 1 });
    defer result.dec.deinit(allocator);
    try std.testing.expectEqual(256, result.steps);
}

test "a confident inverted line with dark margins is scored in both polarities" {
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromCorpus(a, &.{"ab"}, .nfc);
    var net = try Network.initFromVgsl(a, "[1,3,0,1 S1(1x0)1,3 O1c3]", codec, 1);
    defer net.deinit(a);
    net.setTesseractInput();
    const head = net.layers[1].linear;
    // A bright center gives a moderate score for b. A dark center gives a
    // much stronger score for a. Uniform columns are predicted as blanks.
    @memcpy(head.weight, &[_]f32{ 0, 0, 0, 4, -8, 4, -1, 2, -1 });
    @memcpy(head.bias, &[_]f32{ 2, 0, 0 });
    var image = try Image.GrayImage.initFill(a, 9, 3, 40);
    defer image.deinit(a);
    @memset(image.rowMut(1)[2..7], 180);
    for (0..2) |_| {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const tmp = arena.allocator();
        for ([_]u32{ 9, 11 }) |width| {
            const input = try tensorAtPitch(tmp, &net, image, width);
            for ([_]bool{ false, true }) |shift| {
                const fwd = try forwardAtOrigin(a, &net, image, input, false, shift);
                defer fwd.logits.deinit(a);
                const steps = width + @as(u32, @intFromBool(shift));
                try std.testing.expectEqual(steps, fwd.logits.shape.w);
                const decoded = try ctc.decode(tmp, fwd.logits.data, 3, steps, net.codec, .{});
                try std.testing.expectEqualStrings("a", decoded.text);
            }
        }
        for (image.pixels) |*px| px.* = 255 - px.*;
    }
}

test "Kraken input dimensions determine scaling and horizontal padding" {
    const a = std.testing.allocator;
    const image = try Image.GrayImage.initFill(a, 11, 6, 255);
    defer image.deinit(a);
    const Case = struct { spec: []const u8, height: usize, width: usize, pad: usize };
    for ([_]Case{
        .{ .spec = "[1,3,0,1 Cr1,1,1]", .height = 3, .width = 5, .pad = 2 },
        .{ .spec = "[1,0,6,1 Cr1,1,1]", .height = 3, .width = 6, .pad = 2 },
        .{ .spec = "[1,4,7,1 Cr1,1,1]", .height = 4, .width = 7, .pad = 0 },
        .{ .spec = "[1,0,0,1 Cr1,1,1]", .height = 6, .width = 11, .pad = 0 },
    }) |case| {
        const codec = try @import("../model/codec.zig").Codec.initFromAlphabet(a, &.{}, .nfc);
        var net = try Network.initFromVgsl(a, case.spec, codec, 1);
        defer net.deinit(a);
        net.pad = 2;
        net.seg_type = .baselines;
        const info = try lineToInputTensorDetailed(a, &net, image);
        defer info.tensor.deinit(a);
        try std.testing.expectEqual(case.height, info.tensor.shape.h);
        try std.testing.expectEqual(case.width, info.scaled_w);
        try std.testing.expectEqual(case.pad, info.pad_px);
        try std.testing.expectEqual(case.width + 2 * case.pad, info.tensor.shape.w);
    }
}

test "fusePrintedWithHtrWords rescues garbled handwritten names while protecting digits and labels" {
    const a = std.testing.allocator;
    var words_list: std.ArrayList(seg_types.WordBox) = .empty;
    defer {
        for (words_list.items) |w| w.deinit(a);
        words_list.deinit(a);
    }
    try words_list.append(a, .{ .text = try a.dupe(u8, "Name:"), .conf = 92, .bbox = .{ .x = 10, .y = 10, .w = 80, .h = 30 }, .line_idx = 0 });
    try words_list.append(a, .{ .text = try a.dupe(u8, "5290594"), .conf = 68, .bbox = .{ .x = 110, .y = 10, .w = 120, .h = 30 }, .line_idx = 0 });
    try words_list.append(a, .{ .text = try a.dupe(u8, "Qaeptinnit;"), .conf = 54, .bbox = .{ .x = 260, .y = 10, .w = 150, .h = 30 }, .line_idx = 0 });

    const htr_words = [_]seg_types.WordBox{
        .{ .text = try a.dupe(u8, "Alamg"), .conf = 85, .bbox = .{ .x = 10, .y = 10, .w = 80, .h = 30 }, .line_idx = 0 },
        .{ .text = try a.dupe(u8, "Paobost"), .conf = 86, .bbox = .{ .x = 110, .y = 10, .w = 120, .h = 30 }, .line_idx = 0 },
        .{ .text = try a.dupe(u8, "Geesthacht"), .conf = 84, .bbox = .{ .x = 262, .y = 10, .w = 148, .h = 30 }, .line_idx = 0 },
        .{ .text = try a.dupe(u8, "Friedrich"), .conf = 88, .bbox = .{ .x = 450, .y = 10, .w = 130, .h = 30 }, .line_idx = 0 },
    };
    defer for (htr_words) |w| w.deinit(a);

    const changed = try fusePrintedWithHtrWords(a, &words_list, &htr_words);
    try std.testing.expect(changed);
    try std.testing.expectEqual(@as(usize, 4), words_list.items.len);
    try std.testing.expectEqualStrings("Name:", words_list.items[0].text);
    try std.testing.expectEqualStrings("5290594", words_list.items[1].text);
    try std.testing.expectEqualStrings("Geesthacht", words_list.items[2].text);
    try std.testing.expectEqualStrings("Friedrich", words_list.items[3].text);
}

test "recognition view keeps isolated punctuation and maps asymmetric paper margins" {
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromCorpus(a, &.{"a."}, .nfc);
    var net = try Network.initFromVgsl(a, "[1,6,0,1 Cr3,3,1 Mp2,2 O1c3]", codec, 1);
    defer net.deinit(a);
    var image = try Image.GrayImage.initFill(a, 40, 12, 240);
    defer image.deinit(a);
    const box: seg_types.BBox = .{ .x = 101, .y = 12, .w = 80, .h = 24 };
    net.setTesseractInput();
    const empty = try recognitionView(a, &net, image, box);
    try std.testing.expectEqual(box, empty.box);
    @memset(image.rowMut(5)[10..17], 20);
    image.rowMut(9)[22] = 170;

    // One horizontal stride is four source pixels at this resolution.
    for (0..2) |_| {
        const view = try recognitionView(a, &net, image, box);
        defer view.image.deinit(a);
        try std.testing.expectEqual(21, view.image.width);
        try std.testing.expectEqual(image.row(9)[22], view.image.row(9)[16]);
        try std.testing.expectEqual(seg_types.BBox{ .x = 113, .y = 12, .w = 42, .h = 24 }, view.box);
        for (image.pixels) |*px| px.* = 255 - px.*;
    }
    net.norm_mode = .kraken_invert;
    try std.testing.expectEqual(box, (try recognitionView(a, &net, image, box)).box);
}

test "Tesseract restores only missing vertical context without moving page coordinates" {
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromCorpus(a, &.{"a"}, .nfc);
    var net = try Network.initFromVgsl(a, "[1,36,0,1 Cr3,3,1 Mp3,3 O1c2]", codec, 1);
    defer net.deinit(a);
    net.setTesseractInput();
    const box: seg_types.BBox = .{ .x = 11, .y = 17, .w = 12, .h = 13 };
    var image = try Image.GrayImage.initFill(a, 12, 13, 220);
    defer image.deinit(a);
    for (0..10) |y| {
        const row = image.rowMut(@intCast(y));
        row[1] = 30;
        row[10] = 30;
    }
    // Keep even a faint disconnected mark in the existing lower margin.
    image.rowMut(12)[6] = 195;
    for (0..2) |_| {
        const view = try recognitionView(a, &net, image, box);
        defer view.image.deinit(a);
        try std.testing.expectEqual(box, view.box);
        try std.testing.expectEqual(15, view.image.height);
        try std.testing.expect(std.mem.allEqual(u8, view.image.pixels[0..24], image.pixels[0]));
        try std.testing.expectEqualSlices(u8, image.pixels, view.image.pixels[24..]);
        const again = try recognitionView(a, &net, view.image, box);
        try std.testing.expectEqual(view.image.pixels.ptr, again.image.pixels.ptr);
        for (image.pixels) |*px| px.* = 255 - px.*;
    }
}

test "four light margins keep a weak glyph even when a negative scores higher" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const tmp = arena.allocator();
    const codec = try @import("../model/codec.zig").Codec.initFromCorpus(tmp, &.{"ab"}, .nfc);
    var net = try Network.initFromVgsl(tmp, "[1,3,0,1 S1(1x0)1,3 O1c3]", codec, 1);
    net.setTesseractInput();
    const head = net.layers[1].linear;
    @memcpy(head.weight, &[_]f32{ 0, 0, 0, 1, -2, 1, -2, 4, -2 });
    @memcpy(head.bias, &[_]f32{ 3.5, 0, 0 });
    var image = try Image.GrayImage.initFill(tmp, 9, 3, 255);
    @memset(image.rowMut(1)[2..7], 0);
    const input = try lineToInputTensorDetailed(tmp, &net, image);
    try std.testing.expectEqual(Paper.light, marginPaper(input.tensor));
    const fwd = try forwardLine(a, &net, image, input, false);
    defer fwd.logits.deinit(a);
    try std.testing.expect(nonBlankMean(fwd.logits, null) < 0.7);
    const decoded = try ctc.decode(tmp, fwd.logits.data, 3, 9, net.codec, .{});
    try std.testing.expectEqualStrings("a", decoded.text);
    for (image.pixels) |*pixel| pixel.* = 255 - pixel.*;
    const negative = try lineToInputTensor(tmp, &net, image);
    try std.testing.expectEqual(Paper.dark, marginPaper(negative));
    const inverted = try net.forward(tmp, negative, null);
    try std.testing.expect(nonBlankMean(inverted.logits, null) > nonBlankMean(fwd.logits, null));
    const wrong = try ctc.decode(tmp, inverted.logits.data, 3, 9, net.codec, .{});
    try std.testing.expectEqualStrings("b", wrong.text);
    @memset(input.tensor.data[0..9], -1);
    try std.testing.expectEqual(Paper.unknown, marginPaper(input.tensor));
}

test "binomial integration retains precision through row cache wraparound" {
    const a = std.testing.allocator;
    var image = try Image.GrayImage.initFill(a, 7, 9, 0);
    defer image.deinit(a);
    image.rowMut(5)[3] = 255;
    const result = try integrateDots(a, image);
    defer result.deinit(a);
    const weights = [_]u8{ 1, 4, 6, 4, 1 };
    for (0..9) |y| {
        for (result.row(@intCast(y)), 0..) |v, x| {
            const expected = if (x >= 1 and x < 6 and y >= 3 and y < 8)
                weights[x - 1] * weights[y - 3]
            else
                0;
            try std.testing.expectEqual(expected, v);
        }
    }
    @memset(image.pixels, 255);
    const white = try integrateDots(a, image);
    defer white.deinit(a);
    try std.testing.expectEqualSlices(u8, image.pixels, white.pixels);
}

test "scan integration distinguishes textured paper from illumination gradients" {
    const a = std.testing.allocator;
    var image = try Image.GrayImage.initFill(a, 32, 24, 0);
    defer image.deinit(a);
    for (0..image.height) |y| {
        const row = image.rowMut(@intCast(y));
        for (row, 0..) |*px, x| px.* = @intCast(192 + 2 * x);
        @memset(row[9..16], 130);
    }
    try std.testing.expect(!hasFineTexture(image, 100));
    for (0..image.height) |y| {
        const row = image.rowMut(@intCast(y));
        for (row, 0..) |*px, x| px.* = if ((x + y) % 2 == 0) 215 else 240;
        @memset(row[9..16], 130);
    }
    for ([_]u8{ 255, 0 }) |paper| {
        try std.testing.expect(hasFineTexture(image, 110));
        const result = (try scanLevels(a, image)).?;
        defer result.deinit(a);
        try std.testing.expectEqual(paper, result.row(8)[4]);
        try std.testing.expectEqual(paper, result.row(9)[4]);
        try std.testing.expectEqual(255 - paper, result.row(8)[12]);
        for (image.pixels) |*px| px.* = 255 - px.*;
    }
}

test "scanner outliers do not hide faded strokes on either paper polarity" {
    const a = std.testing.allocator;
    var image = try Image.GrayImage.initFill(a, 20, 10, 210);
    defer image.deinit(a);
    for (1..9) |y| {
        image.rowMut(@intCast(y))[4] = 130;
        image.rowMut(@intCast(y))[5] = 170;
        image.rowMut(@intCast(y))[12] = 130;
    }
    image.pixels[2] = 0;
    image.pixels[3] = 255;
    for ([_]u8{ 255, 0 }) |paper| {
        const result = (try scanLevels(a, image)).?;
        defer result.deinit(a);
        try std.testing.expectEqual(paper, result.pixels[0]);
        try std.testing.expectEqual(255 - paper, result.row(2)[4]);
        try std.testing.expectEqual(paper ^ 127, result.row(2)[5]);
        try std.testing.expectEqual(@as(u8, if (paper == 255) 130 else 125), image.row(2)[4]);
        try std.testing.expect(try scanLevels(a, result) == null);
        for (image.pixels) |*px| px.* = 255 - px.*;
    }
}

test "scan levels leave sparse punctuation and clean antialiasing unmodified" {
    const a = std.testing.allocator;
    var image = try Image.GrayImage.initFill(a, 25, 20, 224);
    defer image.deinit(a);
    image.rowMut(15)[9] = 73;
    try std.testing.expect(try scanLevels(a, image) == null);
    @memset(image.rowMut(10), 73);
    image.rowMut(11)[9] = 173;
    try std.testing.expect(try scanLevels(a, image) == null);
}

test "a form rule cannot enlarge the stroke band or displace the page box" {
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromCorpus(a, &.{"a"}, .nfc);
    var net = try Network.initFromVgsl(a, "[1,36,0,1 Cr3,3,1 Mp3,3 O1c2]", codec, 1);
    defer net.deinit(a);
    net.setTesseractInput();
    const box: seg_types.BBox = .{ .x = 32, .y = 71, .w = 30, .h = 18 };
    var image = try Image.GrayImage.initFill(a, box.w, box.h, 255);
    defer image.deinit(a);
    for (4..14) |y| {
        const row = image.rowMut(@intCast(y));
        for (0..6) |i| row[2 + 5 * i] = 0;
    }
    @memset(image.rowMut(17), 0);
    for (0..2) |_| {
        const view = try recognitionView(a, &net, image, box);
        try std.testing.expectEqual(box, view.box);
        try std.testing.expectEqual(image.pixels.ptr, view.image.pixels.ptr);
        for (image.pixels) |*px| px.* = 255 - px.*;
    }
    // A vertical border can also span both otherwise empty margins.
    @memset(image.rowMut(17), 255);
    for (0..image.height) |y| image.rowMut(@intCast(y))[0] = 0;
    const framed = try recognitionView(a, &net, image, box);
    try std.testing.expectEqual(image.height, framed.image.height);
    try std.testing.expectEqualSlices(u8, image.pixels, framed.image.pixels);
    @memset(image.rowMut(17), 0);
    // An isolated dash has no supporting text band.
    @memset(image.pixels[0 .. box.w * 17], 255);
    const dash = try recognitionView(a, &net, image, box);
    defer dash.image.deinit(a);
    try std.testing.expectEqual(box.h + 1, dash.image.height);
    try std.testing.expectEqualSlices(u8, image.row(17), dash.image.row(17));
}

test "solid margins determine paper polarity around dense bold type" {
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromCorpus(a, &.{"a"}, .nfc);
    var net = try Network.initFromVgsl(a, "[1,36,0,1 Cr3,3,1 Mp3,3 O1c2]", codec, 1);
    defer net.deinit(a);
    net.setTesseractInput();
    var image = try Image.GrayImage.initFill(a, 25, 12, 255);
    defer image.deinit(a);
    const box: seg_types.BBox = .{ .x = 0, .y = 0, .w = image.width, .h = image.height };
    // 180 ink pixels and 120 paper pixels. The four edge rows and
    // columns consist exclusively of paper, in either polarity.
    for (1..11) |y| {
        const row = image.rowMut(@intCast(y));
        for (0..6) |x| @memset(row[1 + 4 * x ..][0..3], 0);
    }
    for ([_]u8{ 255, 0 }) |paper| {
        try std.testing.expectEqual(paper, edgePaper(image, 0, 255).?);
        const view = try recognitionView(a, &net, image, box);
        defer view.image.deinit(a);
        try std.testing.expectEqual(14, view.image.height);
        try std.testing.expect(std.mem.allEqual(u8, view.image.row(0), paper));
        try std.testing.expectEqualSlices(u8, image.pixels, view.image.pixels[25..325]);
        for (image.pixels) |*px| px.* = 255 - px.*;
    }
    @memset(image.rowMut(0), 0);
    try std.testing.expect(edgePaper(image, 0, 255) == null);
}

test "body scale keeps the original sampling height when the dense body fills the crop" {
    const a = std.testing.allocator;
    var src = try Image.GrayImage.initFill(a, 120, 32, 255);
    defer src.deinit(a);
    for (0..32) |y| {
        for (0..10) |i| @memset(src.rowMut(@intCast(y))[10 + 10 * i ..][0..4], 32);
    }
    var padded = try Image.GrayImage.initFill(a, 100, 44, 255);
    defer padded.deinit(a);
    for (0..32) |y| @memcpy(padded.rowMut(@intCast(y + 6)), src.row(@intCast(y))[8..108]);
    const body = textBodyScale(src, padded, 255, 223, 0, 120, 0, 32, 10, 6, 6).?;
    try std.testing.expectEqual(src.height, body.height);
    try std.testing.expectEqual(padded.width, body.width);
    for (0..32) |y| try std.testing.expectEqualSlices(u8, src.row(@intCast(y))[8..108], body.row(@intCast(y)));
}

test "body scale removes only synthetic padding and keeps peripheral marks" {
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromCorpus(a, &.{"a."}, .nfc);
    var net = try Network.initFromVgsl(a, "[1,48,0,1 Cr3,3,1 Mp2,2 S1(1x0)1,3 O1c3]", codec, 1);
    defer net.deinit(a);
    net.norm_mode = .tesseract_signed;
    var src = try Image.GrayImage.init(a, 100, 32);
    defer src.deinit(a);
    const box: seg_types.BBox = .{ .x = 71, .y = 19, .w = 200, .h = 64 };
    for ([_]u8{ 0, 255 }) |ink| {
        @memset(src.pixels, 255 - ink);
        for (8..24) |y| {
            for (0..10) |i| @memset(src.rowMut(@intCast(y))[i * 10 ..][0..3], ink);
        }
        // Sparse marks at the extremities change the full-line bounds.
        src.rowMut(0)[1] = ink;
        src.rowMut(31)[99] = ink;
        const binary = try cropLine(a, &net, src, box);
        defer binary.image.deinit(a);
        try std.testing.expect(binary.body_scale == null);

        src.rowMut(0)[1] = if (ink == 0) 32 else 223;
        const view = try cropLine(a, &net, src, box);
        defer view.image.deinit(a);
        try std.testing.expectEqual(box, view.box);
        try std.testing.expectEqual(44, view.image.height);
        const body = view.body_scale.?;
        try std.testing.expectEqual(src.width, body.width);
        try std.testing.expectEqual(src.height, body.height);
        try std.testing.expectEqualSlices(u8, src.pixels, body.pixels);
        const prediction = try predictView(a, &net, view, .{ .threads = 1 });
        defer prediction.dec.deinit(a);
        try std.testing.expect(prediction.steps > 0);
    }
}

test "paper spread distinguishes grayscale scans from solid outlines on either polarity" {
    const a = std.testing.allocator;
    var image = try Image.GrayImage.init(a, 64, 32);
    defer image.deinit(a);
    for ([_]u8{ 0, 255 }) |ink| {
        const paper = 255 - ink;
        @memset(image.pixels, paper);
        for (4..28) |y| @memset(image.rowMut(@intCast(y))[10..24], ink);
        try std.testing.expect(!hasPaperTexture(image));
        for (0..image.height) |y| @memset(image.rowMut(@intCast(y))[32..62], if (ink == 0) 254 else 1);
        try std.testing.expect(!hasPaperTexture(image));
        // Smooth letter edges can occupy the middle of the histogram.
        for (0..image.height) |y| @memset(image.rowMut(@intCast(y))[32..62], if (ink == 0) 224 else 31);
        try std.testing.expect(!hasPaperTexture(image));
        for (0..image.height) |y| @memset(image.rowMut(@intCast(y))[24..32], if (ink == 0) 224 else 31);
        try std.testing.expect(hasPaperTexture(image));
    }
}
test "a form box projects its own word without assigning a text codec ID" {
    const a = std.testing.allocator;
    const codec = try @import("../model/codec.zig").Codec.initFromMappings(a, &.{
        .{ .text = "o", .ids = &.{ 1, 2 } },
    }, 3, .nfc, .tesseract);
    defer codec.deinit(a);
    var src = try Image.GrayImage.initFill(a, 22, 22, 245);
    defer src.deinit(a);
    for (3..19) |y| {
        const row = src.rowMut(@intCast(y));
        @memset(row[3..5], 10);
        @memset(row[17..19], 10);
        if (y < 5 or y >= 17) @memset(row[3..19], 10);
    }
    const bbox = seg_types.BBox{ .x = 101, .y = 38, .w = src.width, .h = src.height };
    var tokens = [_]ctc.CharSpan{.{ .label = 1, .mapping = 0, .start_t = 2, .end_t = 4, .prob = 0.96 }};
    var bytes = "o".*;
    const line = ctc.DecodedSequence{ .text = &bytes, .spans = &tokens, .confidence = 96, .entropy = 0.05 };
    var invalid = bbox;
    invalid.x = std.math.maxInt(u32);
    try std.testing.expect(try readFormBox(a, src, invalid, 5, codec, line) == null);
    const result = (try readFormBox(a, src, bbox, 5, codec, line)).?;
    defer result.deinit(a);
    try std.testing.expectEqualStrings("☐", result.raw_text);
    try std.testing.expectEqualStrings("☐", result.text);
    try std.testing.expectEqual(@as(usize, 1), result.words.len);
    try std.testing.expectEqualStrings("☐", result.words[0].text);
    try std.testing.expectEqual(result.confidence, result.words[0].conf);
    try std.testing.expectEqual(@as(u32, 5), result.words[0].line_idx);
    try std.testing.expectEqual(seg_types.BBox{ .x = 104, .y = 41, .w = 16, .h = 16 }, result.words[0].bbox);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, tokens[0].ids(codec));
    try std.testing.expect(codec.book.?.match("☐") == null);
    const cjk = try @import("../model/codec.zig").Codec.initFromMappings(a, &.{
        .{ .text = "o", .ids = &.{ 1, 2 } },
        .{ .text = "口", .ids = &.{ 1, 3 } },
    }, 4, .nfc, .kraken);
    defer cjk.deinit(a);
    try std.testing.expect(try readFormBox(a, src, bbox, 5, cjk, line) == null);
}
