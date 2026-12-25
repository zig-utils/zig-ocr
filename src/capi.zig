//! Versioned C ABI (`_v1` symbols) with thread-local error messages, zero panics,
//! and explicit memory ownership for C, C++, Rust, Go, and Bun (`bun:ffi`) callers.
const std = @import("std");
const ocr = @import("ocr");

pub const Status = enum(c_int) {
    ok = 0,
    invalid_argument = 1,
    io_error = 2,
    invalid_image = 3,
    invalid_model = 4,
    sliver_rejected = 5,
    out_of_memory = 6,
    unsupported = 7,
};

pub const ReadOptions = extern struct {
    size: u32,
    page_seg_mode: u8,
    preprocess_mode: u8,
    clean_form_name: u8,
    unicode_norm: u8,
    target_height: u32,
    beam_width: u32,
};

pub const Word = extern struct {
    text: [*]const u8,
    text_len: usize,
    left: u32,
    top: u32,
    width: u32,
    height: u32,
    line_idx: u32,
    confidence: u8,
};

pub const Result = extern struct {
    text: [*]const u8,
    text_len: usize,
    raw_text: [*]const u8,
    raw_text_len: usize,
    json: [*]const u8,
    json_len: usize,
    image_width: u32,
    image_height: u32,
    confidence: u8,
    entropy: f32,
    rejected_sliver: u8,
    words: ?[*]const Word,
    word_count: usize,
};

pub const PreprocessInfo = extern struct {
    orig_w: u32,
    orig_h: u32,
    out_w: u32,
    out_h: u32,
    band_y0: u32,
    band_y1: u32,
    quality_score: u8,
};

pub const ModelHandle = struct {
    net: ocr.model.Network.Network,
};

const OwnedResult = struct {
    c_res: Result,
    text_z: [:0]u8,
    raw_z: [:0]u8,
    json_z: [:0]u8,
    words: []Word,
    word_strs: [][:0]u8,
};

threadlocal var last_err_buf: [256]u8 = @splat(0);

fn setLastError(msg: []const u8) void {
    const n = @min(msg.len, last_err_buf.len - 1);
    @memcpy(last_err_buf[0..n], msg[0..n]);
    last_err_buf[n] = 0;
}

fn clearLastError() void {
    last_err_buf[0] = 0;
}

fn capiAllocator() std.mem.Allocator {
    return std.heap.smp_allocator;
}

fn initIo() std.Io.Threaded {
    return std.Io.Threaded.init(capiAllocator(), .{});
}

fn mapError(err: anyerror) Status {
    setLastError(@errorName(err));
    return switch (err) {
        error.OutOfMemory => .out_of_memory,
        error.InvalidImage, error.InvalidDimensions, error.ImageTooLarge => .invalid_image,
        error.InvalidModel, error.InvalidVgsl, error.InvalidCodec => .invalid_model,
        error.UnsupportedFormat, error.UnsupportedLayer, error.UnsupportedDtype => .unsupported,
        error.InvalidArgument => .invalid_argument,
        else => .io_error,
    };
}

export fn ocr_version_v1() u32 {
    const v = ocr.version;
    return @intCast(v.major * 10_000 + v.minor * 100 + v.patch);
}

export fn ocr_last_error_v1() [*:0]const u8 {
    return @ptrCast(&last_err_buf);
}

export fn ocr_model_load_file_v1(path: ?[*]const u8, path_len: usize, out_model: ?*?*ModelHandle) Status {
    clearLastError();
    const out = out_model orelse return .invalid_argument;
    const p = path orelse return .invalid_argument;
    if (path_len == 0) return .invalid_argument;

    const a = capiAllocator();
    var threaded = initIo();
    defer threaded.deinit();

    const net = ocr.model.hub.loadFromFile(a, threaded.io(), p[0..path_len]) catch |err| return mapError(err);
    const handle = a.create(ModelHandle) catch {
        var tmp = net;
        tmp.deinit(a);
        return .out_of_memory;
    };
    handle.* = .{ .net = net };
    out.* = handle;
    return .ok;
}

export fn ocr_model_load_bytes_v1(bytes: ?[*]const u8, len: usize, hint: ?[*]const u8, hint_len: usize, out_model: ?*?*ModelHandle) Status {
    clearLastError();
    const out = out_model orelse return .invalid_argument;
    const b = bytes orelse return .invalid_argument;
    if (len == 0) return .invalid_argument;
    const h = if (hint != null and hint_len > 0) hint.?[0..hint_len] else "";

    const a = capiAllocator();
    const net = ocr.model.hub.loadFromBytes(a, b[0..len], h) catch |err| return mapError(err);
    const handle = a.create(ModelHandle) catch {
        var tmp = net;
        tmp.deinit(a);
        return .out_of_memory;
    };
    handle.* = .{ .net = net };
    out.* = handle;
    return .ok;
}

export fn ocr_model_classes_v1(model: ?*const ModelHandle) u32 {
    const m = model orelse return 0;
    return @intCast(m.net.codec.numClasses());
}

export fn ocr_model_free_v1(model: ?*ModelHandle) void {
    const m = model orelse return;
    const a = capiAllocator();
    m.net.deinit(a);
    a.destroy(m);
}

fn dupeZ(a: std.mem.Allocator, s: []const u8) ![:0]u8 {
    const buf = try a.allocSentinel(u8, s.len, 0);
    @memcpy(buf, s);
    return buf;
}

fn parseReadOptions(options: ?*const ReadOptions) !ocr.recognize.Recognizer.ReadOptions {
    var opts = ocr.recognize.Recognizer.ReadOptions{};
    if (options) |o| {
        if (o.size < @sizeOf(ReadOptions)) return error.InvalidArgument;
        opts.mode = std.enums.fromInt(ocr.segment.types.PageSegMode, o.page_seg_mode) orelse .line;
        opts.preprocess = std.enums.fromInt(ocr.recognize.Recognizer.PreprocessPreset, o.preprocess_mode) orelse .none;
        opts.clean_form_name = o.clean_form_name != 0;
        opts.norm_form = std.enums.fromInt(ocr.unicode.Form, o.unicode_norm) orelse .nfc;
        if (o.target_height > 0) opts.target_height = o.target_height;
        if (o.beam_width > 0) opts.beam_width = o.beam_width;
    }
    return opts;
}

fn buildOwnedResult(a: std.mem.Allocator, page: ocr.recognize.Recognizer.PageReading, img_name: []const u8) !*Result {
    const text_z = try dupeZ(a, page.text);
    errdefer a.free(text_z);
    const raw_z = try dupeZ(a, page.raw_text);
    errdefer a.free(raw_z);
    const json_raw = try ocr.formats.renderJson(a, page, img_name);
    defer a.free(json_raw);
    const json_z = try dupeZ(a, json_raw);
    errdefer a.free(json_z);

    var total_words: usize = 0;
    for (page.lines) |l| total_words += l.words.len;

    const words = try a.alloc(Word, total_words);
    errdefer a.free(words);
    const word_strs = try a.alloc([:0]u8, total_words);
    errdefer a.free(word_strs);

    var wi: usize = 0;
    for (page.lines) |l| {
        for (l.words) |w| {
            const wz = try dupeZ(a, w.text);
            word_strs[wi] = wz;
            words[wi] = .{
                .text = wz.ptr,
                .text_len = wz.len,
                .left = w.bbox.x,
                .top = w.bbox.y,
                .width = w.bbox.w,
                .height = w.bbox.h,
                .line_idx = w.line_idx,
                .confidence = w.conf,
            };
            wi += 1;
        }
    }

    const owned = try a.create(OwnedResult);
    owned.* = .{
        .c_res = .{
            .text = text_z.ptr,
            .text_len = text_z.len,
            .raw_text = raw_z.ptr,
            .raw_text_len = raw_z.len,
            .json = json_z.ptr,
            .json_len = json_z.len,
            .image_width = page.width,
            .image_height = page.height,
            .confidence = page.confidence,
            .entropy = page.entropy,
            .rejected_sliver = if (page.rejected_sliver) 1 else 0,
            .words = if (words.len > 0) words.ptr else null,
            .word_count = words.len,
        },
        .text_z = text_z,
        .raw_z = raw_z,
        .json_z = json_z,
        .words = words,
        .word_strs = word_strs,
    };
    return &owned.c_res;
}

export fn ocr_recognize_file_v1(
    models_ptr: ?[*]const ?*const ModelHandle,
    model_count: usize,
    img_path: ?[*]const u8,
    img_path_len: usize,
    options: ?*const ReadOptions,
    out_result: ?*?*Result,
) Status {
    clearLastError();
    const out = out_result orelse return .invalid_argument;
    const mp = models_ptr orelse return .invalid_argument;
    const ip = img_path orelse return .invalid_argument;
    if (model_count == 0 or img_path_len == 0) return .invalid_argument;

    const a = capiAllocator();
    const opts = parseReadOptions(options) catch |err| return mapError(err);
    var threaded = initIo();
    defer threaded.deinit();

    const nets = a.alloc(*const ocr.model.Network.Network, model_count) catch return .out_of_memory;
    defer a.free(nets);
    for (0..model_count) |i| {
        const m = mp[i] orelse return .invalid_argument;
        nets[i] = &m.net;
    }

    const img = ocr.image.detect.loadGrayFromFile(a, threaded.io(), ip[0..img_path_len]) catch |err| return mapError(err);
    defer img.deinit(a);

    const page = ocr.recognize.Recognizer.recognizeImage(a, nets, img, opts) catch |err| return mapError(err);
    defer page.deinit(a);

    out.* = buildOwnedResult(a, page, ip[0..img_path_len]) catch |err| return mapError(err);
    return if (page.rejected_sliver) .sliver_rejected else .ok;
}

export fn ocr_recognize_bytes_v1(
    models_ptr: ?[*]const ?*const ModelHandle,
    model_count: usize,
    img_bytes: ?[*]const u8,
    img_len: usize,
    options: ?*const ReadOptions,
    out_result: ?*?*Result,
) Status {
    clearLastError();
    const out = out_result orelse return .invalid_argument;
    const mp = models_ptr orelse return .invalid_argument;
    const ib = img_bytes orelse return .invalid_argument;
    if (model_count == 0 or img_len == 0) return .invalid_argument;

    const a = capiAllocator();
    const opts = parseReadOptions(options) catch |err| return mapError(err);

    const nets = a.alloc(*const ocr.model.Network.Network, model_count) catch return .out_of_memory;
    defer a.free(nets);
    for (0..model_count) |i| {
        const m = mp[i] orelse return .invalid_argument;
        nets[i] = &m.net;
    }

    const img = ocr.image.detect.loadGrayFromBytes(a, ib[0..img_len]) catch |err| return mapError(err);
    defer img.deinit(a);

    const page = ocr.recognize.Recognizer.recognizeImage(a, nets, img, opts) catch |err| return mapError(err);
    defer page.deinit(a);

    out.* = buildOwnedResult(a, page, "memory") catch |err| return mapError(err);
    return if (page.rejected_sliver) .sliver_rejected else .ok;
}

export fn ocr_result_free_v1(result: ?*Result) void {
    const r = result orelse return;
    const a = capiAllocator();
    const owned: *OwnedResult = @fieldParentPtr("c_res", r);
    a.free(owned.text_z);
    a.free(owned.raw_z);
    a.free(owned.json_z);
    for (owned.word_strs) |s| a.free(s);
    a.free(owned.word_strs);
    a.free(owned.words);
    a.destroy(owned);
}

export fn ocr_preprocess_file_v1(
    src_path: ?[*]const u8,
    src_len: usize,
    dst_path: ?[*]const u8,
    dst_len: usize,
    target_height: u32,
    out_info: ?*PreprocessInfo,
) Status {
    clearLastError();
    const sp = src_path orelse return .invalid_argument;
    const dp = dst_path orelse return .invalid_argument;
    if (src_len == 0 or dst_len == 0) return .invalid_argument;

    const a = capiAllocator();
    var threaded = initIo();
    defer threaded.deinit();

    const img = ocr.image.detect.loadGrayFromFile(a, threaded.io(), sp[0..src_len]) catch |err| return mapError(err);
    defer img.deinit(a);

    const res = ocr.preprocess.card_strip.cleanCardStrip(a, img, .{
        .target_height = if (target_height > 0) target_height else 120,
    }) catch |err| return mapError(err);
    defer if (res.image) |im| im.deinit(a);

    if (out_info) |info| {
        info.* = .{
            .orig_w = res.orig_w,
            .orig_h = res.orig_h,
            .out_w = res.out_w,
            .out_h = res.out_h,
            .band_y0 = res.band_y0,
            .band_y1 = res.band_y1,
            .quality_score = res.quality_score,
        };
    }
    if (!res.ok) return .sliver_rejected;

    ocr.image.detect.savePngToFile(a, threaded.io(), dp[0..dst_len], res.image.?) catch |err| return mapError(err);
    return .ok;
}

export fn ocr_trim_film_edge_file_v1(
    png_path: ?[*]const u8,
    path_len: usize,
    out_trimmed: ?*u8,
    out_width: ?*u32,
) Status {
    clearLastError();
    const pp = png_path orelse return .invalid_argument;
    if (path_len == 0) return .invalid_argument;

    const a = capiAllocator();
    var threaded = initIo();
    defer threaded.deinit();

    const img = ocr.image.detect.loadGrayFromFile(a, threaded.io(), pp[0..path_len]) catch |err| return mapError(err);
    defer img.deinit(a);

    const trimmed = ocr.preprocess.card_strip.trimFilmEdge(a, img) catch |err| return mapError(err);
    defer trimmed.image.deinit(a);

    if (out_trimmed) |ot| ot.* = if (trimmed.trimmed) 1 else 0;
    if (out_width) |ow| ow.* = trimmed.image.width;
    if (trimmed.trimmed) {
        ocr.image.detect.savePngToFile(a, threaded.io(), pp[0..path_len], trimmed.image) catch |err| return mapError(err);
    }
    return .ok;
}

export fn ocr_clean_form_name_v1(raw: ?[*]const u8, raw_len: usize, out_text: ?*?[*]u8, out_len: ?*usize) Status {
    clearLastError();
    const ot = out_text orelse return .invalid_argument;
    const ol = out_len orelse return .invalid_argument;
    if (raw_len > 0 and raw == null) return .invalid_argument;

    const a = capiAllocator();
    const input = if (raw_len == 0) "" else raw.?[0..raw_len];
    const cleaned = ocr.recognize.postprocess.cleanFormNameReading(a, input) catch |err| return mapError(err);
    const z = dupeZ(a, cleaned) catch {
        a.free(cleaned);
        return .out_of_memory;
    };
    a.free(cleaned);
    ot.* = z.ptr;
    ol.* = z.len;
    return .ok;
}

export fn ocr_string_free_v1(ptr: ?[*]u8, len: usize) void {
    const p = ptr orelse return;
    capiAllocator().free(p[0 .. len + 1]);
}

test "C ABI version and form-name cleaning" {
    const v = ocr.version;
    try std.testing.expectEqual(@as(u32, @intCast(v.major * 10_000 + v.minor * 100 + v.patch)), ocr_version_v1());

    var out_ptr: ?[*]u8 = null;
    var out_len: usize = 0;
    const raw = "me: Abbing Vorname: Elisabeth Wohnu";
    try std.testing.expectEqual(Status.ok, ocr_clean_form_name_v1(raw.ptr, raw.len, &out_ptr, &out_len));
    defer ocr_string_free_v1(out_ptr, out_len);
    try std.testing.expectEqualStrings("Abbing Elisabeth", out_ptr.?[0..out_len]);
}
