//! Versioned C ABI (`_v1` symbols) with thread-local error messages, zero panics,
//! and explicit memory ownership for C, C++, Rust, Go, and Bun (`bun:ffi`) callers.
const std = @import("std");
const builtin = @import("builtin");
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

pub const LexiconHandle = struct {
    lex: ocr.recognize.ctc.Lexicon,
};

pub const ReadOptions = extern struct {
    size: u32,
    page_seg_mode: u8,
    preprocess_mode: u8,
    clean_form_name: u8,
    unicode_norm: u8,
    target_height: u32,
    beam_width: u32,
    threads: u32 = 0,
    lexicon_weight: f32 = 0.0,
    lexicon: ?*const LexiconHandle = null,
    auto_deskew: u8 = 0,
    tta: u8 = 0,
    _reserved: [6]u8 = @splat(0),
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

comptime {
    if (@sizeOf(PreprocessInfo) != 28 or @offsetOf(PreprocessInfo, "quality_score") != 24 or @offsetOf(ReadOptions, "threads") != 16) @compileError("invalid v1 ABI prefix");
    if (@sizeOf(usize) == 8 and (@sizeOf(ReadOptions) != 40 or @offsetOf(ReadOptions, "lexicon") != 24 or @offsetOf(ReadOptions, "auto_deskew") != 32 or @offsetOf(ReadOptions, "tta") != 33 or @offsetOf(Result, "json") != 32 or @sizeOf(Result) != 88 or @sizeOf(Word) != 40)) @compileError("invalid Bun ABI layout");
}

pub const ModelHandle = struct {
    net: ocr.model.Network.Network,

    fn clearCache(m: *ModelHandle) void {
        if (m.net.inference_cache) |cache| cache.destroy();
        m.net.inference_cache = null;
    }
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
    return if (builtin.link_libc) std.heap.c_allocator else std.heap.smp_allocator;
}

fn initIo() std.Io.Threaded {
    return std.Io.Threaded.init(capiAllocator(), .{});
}

fn failure(status: Status) Status {
    setLastError(switch (status) {
        .invalid_argument => "Invalid argument: check pointers, lengths and option values",
        .out_of_memory => "Out of memory",
        .sliver_rejected => "Image rejected as a sliver",
        else => @tagName(status),
    });
    return status;
}

fn mapError(err: anyerror) Status {
    setLastError(if (err == error.MissingTensor) ocr.model.safetensors.missingTensorName() else @errorName(err));
    return switch (err) {
        error.OutOfMemory => .out_of_memory,
        error.InvalidPngCrc, error.InvalidPaletteIndex, error.InvalidImage, error.InvalidDimensions, error.ImageTooLarge => .invalid_image,
        error.MissingTensor, error.InvalidTensorShape, error.AmbiguousTensor, error.InvalidModel, error.InvalidVgsl, error.InvalidCodec => .invalid_model,
        error.UnsupportedFormat, error.UnsupportedLayer, error.UnsupportedDtype => .unsupported,
        error.InvalidArgument => .invalid_argument,
        else => .io_error,
    };
}

fn dupeZ(a: std.mem.Allocator, s: []const u8) ![:0]u8 {
    const buf = try a.allocSentinel(u8, s.len, 0);
    @memcpy(buf, s);
    return buf;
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
    if (out_model) |ptr| ptr.* = null;
    const out = out_model orelse return failure(.invalid_argument);
    const p = path orelse return failure(.invalid_argument);
    if (path_len == 0) return failure(.invalid_argument);

    const a = capiAllocator();
    var threaded = initIo();
    defer threaded.deinit();

    const net = ocr.model.hub.loadFromFile(a, threaded.io(), p[0..path_len]) catch |err| return mapError(err);
    const handle = a.create(ModelHandle) catch {
        var tmp = net;
        tmp.deinit(a);
        return failure(.out_of_memory);
    };
    handle.* = .{ .net = net };
    out.* = handle;
    return .ok;
}

export fn ocr_model_load_bytes_v1(bytes: ?[*]const u8, len: usize, hint: ?[*]const u8, hint_len: usize, out_model: ?*?*ModelHandle) Status {
    clearLastError();
    if (out_model) |ptr| ptr.* = null;
    const out = out_model orelse return failure(.invalid_argument);
    const b = bytes orelse return failure(.invalid_argument);
    if (len == 0) return failure(.invalid_argument);
    const h = if (hint != null and hint_len > 0) hint.?[0..hint_len] else "";

    const a = capiAllocator();
    const net = ocr.model.hub.loadFromBytes(a, b[0..len], h) catch |err| return mapError(err);
    const handle = a.create(ModelHandle) catch {
        var tmp = net;
        tmp.deinit(a);
        return failure(.out_of_memory);
    };
    handle.* = .{ .net = net };
    out.* = handle;
    return .ok;
}

export fn ocr_model_classes_v1(model: ?*const ModelHandle) u32 {
    const m = model orelse return 0;
    return @intCast(m.net.codec.numClasses());
}

export fn ocr_model_cache_v1(model: ?*ModelHandle, bytes: usize) Status {
    clearLastError();
    const m = model orelse return failure(.invalid_argument);
    if (bytes > 64 * 1024 * 1024) return failure(.invalid_argument);
    const next = if (bytes == 0) null else ocr.model.Network.Network.InferenceCache.create(capiAllocator(), &m.net, bytes) catch return failure(.out_of_memory);
    m.clearCache();
    m.net.inference_cache = next;
    return .ok;
}

export fn ocr_model_cache_hits_v1(model: ?*const ModelHandle) u64 {
    const m = model orelse return 0;
    const cache = m.net.inference_cache orelse return 0;
    return cache.hits.load(.monotonic);
}

export fn ocr_model_quantize_int8_v1(model: ?*ModelHandle) Status {
    clearLastError();
    const m = model orelse return failure(.invalid_argument);
    const a = capiAllocator();
    m.clearCache();
    m.net.quantizeInt8(a) catch |err| return mapError(err);
    m.net.dropRedundantFp32Weights(a);
    return .ok;
}

export fn ocr_model_info_v1(model: ?*const ModelHandle, out_json: ?*?[*]u8, out_len: ?*usize) Status {
    clearLastError();
    if (out_json) |ptr| ptr.* = null;
    if (out_len) |ptr| ptr.* = 0;
    const m = model orelse return failure(.invalid_argument);
    const oj = out_json orelse return failure(.invalid_argument);
    const ol = out_len orelse return failure(.invalid_argument);

    const a = capiAllocator();
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    buf.appendSlice(a, "{\"vgsl\":") catch return failure(.out_of_memory);
    ocr.formats.appendJsonStr(a, &buf, m.net.vgsl_spec) catch return failure(.out_of_memory);
    buf.print(a, ",\"layers\":{d},\"params\":{d},\"ram_bytes\":{d},\"classes\":{d},\"quantized\":{s},\"seg_type\":\"{s}\",\"norm_mode\":\"{s}\"}}", .{
        m.net.layers.len,
        m.net.paramCount(),
        m.net.memoryBytes(),
        m.net.codec.numClasses(),
        if (m.net.isQuantized()) "true" else "false",
        @tagName(m.net.seg_type),
        @tagName(m.net.norm_mode),
    }) catch return failure(.out_of_memory);

    const z = dupeZ(a, buf.items) catch return failure(.out_of_memory);
    oj.* = z.ptr;
    ol.* = z.len;
    return .ok;
}

export fn ocr_model_free_v1(model: ?*ModelHandle) void {
    const m = model orelse return;
    const a = capiAllocator();
    m.clearCache();
    m.net.deinit(a);
    a.destroy(m);
}

export fn ocr_lexicon_load_file_v1(path: ?[*]const u8, path_len: usize, out_lex: ?*?*LexiconHandle) Status {
    clearLastError();
    if (out_lex) |ptr| ptr.* = null;
    const out = out_lex orelse return failure(.invalid_argument);
    const p = path orelse return failure(.invalid_argument);
    if (path_len == 0) return failure(.invalid_argument);

    const a = capiAllocator();
    var threaded = initIo();
    defer threaded.deinit();

    const content = std.Io.Dir.cwd().readFileAlloc(threaded.io(), p[0..path_len], a, .limited(32 * 1024 * 1024)) catch |err| return mapError(err);
    defer a.free(content);

    const lex = ocr.recognize.ctc.Lexicon.loadFromText(a, content) catch |err| return mapError(err);
    const handle = a.create(LexiconHandle) catch {
        var tmp = lex;
        tmp.deinit(a);
        return failure(.out_of_memory);
    };
    handle.* = .{ .lex = lex };
    out.* = handle;
    return .ok;
}

export fn ocr_lexicon_load_bytes_v1(bytes: ?[*]const u8, len: usize, out_lex: ?*?*LexiconHandle) Status {
    clearLastError();
    if (out_lex) |ptr| ptr.* = null;
    const out = out_lex orelse return failure(.invalid_argument);
    if (len > 0 and bytes == null) return failure(.invalid_argument);

    const a = capiAllocator();
    const slice = if (len == 0) "" else bytes.?[0..len];
    const lex = ocr.recognize.ctc.Lexicon.loadFromText(a, slice) catch |err| return mapError(err);
    const handle = a.create(LexiconHandle) catch {
        var tmp = lex;
        tmp.deinit(a);
        return failure(.out_of_memory);
    };
    handle.* = .{ .lex = lex };
    out.* = handle;
    return .ok;
}

export fn ocr_lexicon_free_v1(lex: ?*LexiconHandle) void {
    const l = lex orelse return;
    const a = capiAllocator();
    l.lex.deinit(a);
    a.destroy(l);
}

fn parseReadOptions(options: ?*const ReadOptions) !ocr.recognize.Recognizer.ReadOptions {
    var opts = ocr.recognize.Recognizer.ReadOptions{};
    if (options) |o| {
        if (o.size < 16) return error.InvalidArgument;
        opts.mode = std.enums.fromInt(ocr.segment.types.PageSegMode, o.page_seg_mode) orelse return error.InvalidArgument;
        opts.preprocess = std.enums.fromInt(ocr.recognize.Recognizer.PreprocessPreset, o.preprocess_mode) orelse return error.InvalidArgument;
        opts.clean_form_name = o.clean_form_name != 0;
        opts.norm_form = std.enums.fromInt(ocr.unicode.Form, o.unicode_norm) orelse return error.InvalidArgument;
        if (o.target_height > 0) opts.target_height = o.target_height;
        if (o.beam_width > 32) return error.InvalidArgument;
        if (o.beam_width > 0) opts.beam_width = o.beam_width;
        if (o.size >= @offsetOf(ReadOptions, "threads") + @sizeOf(u32)) {
            opts.threads = o.threads;
        }
        if (o.size >= @offsetOf(ReadOptions, "lexicon_weight") + @sizeOf(f32)) {
            if (o.lexicon_weight > 0.0 and std.math.isFinite(o.lexicon_weight)) opts.lexicon_weight = o.lexicon_weight;
        }
        if (o.size >= @offsetOf(ReadOptions, "lexicon") + @sizeOf(?*const LexiconHandle)) {
            if (o.lexicon) |lh| opts.lexicon = &lh.lex;
        }
        if (o.size >= @offsetOf(ReadOptions, "auto_deskew") + 1) {
            opts.auto_deskew = o.auto_deskew != 0;
        }
        if (o.size >= @offsetOf(ReadOptions, "tta") + 1) {
            opts.tta = o.tta != 0;
        }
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
    errdefer for (word_strs[0..wi]) |str| a.free(str);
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
    if (out_result) |ptr| ptr.* = null;
    const out = out_result orelse return failure(.invalid_argument);
    const mp = models_ptr orelse return failure(.invalid_argument);
    const ip = img_path orelse return failure(.invalid_argument);
    if (model_count == 0 or img_path_len == 0) return failure(.invalid_argument);

    const a = capiAllocator();
    const opts = parseReadOptions(options) catch |err| return mapError(err);
    var threaded = initIo();
    defer threaded.deinit();

    const nets = a.alloc(*const ocr.model.Network.Network, model_count) catch return failure(.out_of_memory);
    defer a.free(nets);
    for (0..model_count) |i| {
        const m = mp[i] orelse return failure(.invalid_argument);
        nets[i] = &m.net;
    }

    const img = ocr.image.detect.loadGrayFromFile(a, threaded.io(), ip[0..img_path_len]) catch |err| return mapError(err);
    defer img.deinit(a);

    const page = ocr.recognize.Recognizer.recognizeImage(a, nets, img, opts) catch |err| return mapError(err);
    defer page.deinit(a);

    out.* = buildOwnedResult(a, page, ip[0..img_path_len]) catch |err| return mapError(err);
    return if (page.rejected_sliver) failure(.sliver_rejected) else .ok;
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
    if (out_result) |ptr| ptr.* = null;
    const out = out_result orelse return failure(.invalid_argument);
    const mp = models_ptr orelse return failure(.invalid_argument);
    const ib = img_bytes orelse return failure(.invalid_argument);
    if (model_count == 0 or img_len == 0) return failure(.invalid_argument);

    const a = capiAllocator();
    const opts = parseReadOptions(options) catch |err| return mapError(err);

    const nets = a.alloc(*const ocr.model.Network.Network, model_count) catch return failure(.out_of_memory);
    defer a.free(nets);
    for (0..model_count) |i| {
        const m = mp[i] orelse return failure(.invalid_argument);
        nets[i] = &m.net;
    }

    const img = ocr.image.detect.loadGrayFromBytes(a, ib[0..img_len]) catch |err| return mapError(err);
    defer img.deinit(a);

    const page = ocr.recognize.Recognizer.recognizeImage(a, nets, img, opts) catch |err| return mapError(err);
    defer page.deinit(a);

    out.* = buildOwnedResult(a, page, "memory") catch |err| return mapError(err);
    return if (page.rejected_sliver) failure(.sliver_rejected) else .ok;
}

fn formatBatchItemJson(a: std.mem.Allocator, page: ocr.recognize.Recognizer.PageReading, ms: u64) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(a);
    try buf.appendSlice(a, if (page.rejected_sliver) "{\"ok\":false,\"reason\":\"sliver\",\"rejected_sliver\":" else "{\"ok\":true,\"rejected_sliver\":");
    try buf.appendSlice(a, if (page.rejected_sliver) "true" else "false");
    try buf.print(a, ",\"confidence\":{d},\"entropy\":{d:.4},\"width\":{d},\"height\":{d},\"ms\":{d},\"text\":", .{
        page.confidence, page.entropy, page.width, page.height, ms,
    });
    try ocr.formats.appendJsonStr(a, &buf, page.text);
    try buf.appendSlice(a, ",\"raw_text\":");
    try ocr.formats.appendJsonStr(a, &buf, page.raw_text);
    try buf.append(a, '}');
    return try buf.toOwnedSlice(a);
}

fn formatBatchErrorJson(a: std.mem.Allocator, err_name: []const u8) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(a);
    try buf.appendSlice(a, "{\"ok\":false,\"rejected_sliver\":false,\"confidence\":0,\"entropy\":1.0,\"width\":0,\"height\":0,\"ms\":0,\"text\":\"\",\"raw_text\":\"\",\"error\":");
    try ocr.formats.appendJsonStr(a, &buf, err_name);
    try buf.append(a, '}');
    return try buf.toOwnedSlice(a);
}

export fn ocr_recognize_batch_files_v1(
    models_ptr: ?[*]const ?*const ModelHandle,
    model_count: usize,
    paths_utf8: ?[*]const u8,
    paths_len: usize,
    options: ?*const ReadOptions,
    out_json: ?*?[*]u8,
    out_len: ?*usize,
) Status {
    clearLastError();
    if (out_json) |ptr| ptr.* = null;
    if (out_len) |ptr| ptr.* = 0;
    const mp = models_ptr orelse return failure(.invalid_argument);
    const oj = out_json orelse return failure(.invalid_argument);
    const ol = out_len orelse return failure(.invalid_argument);
    if (model_count == 0) return failure(.invalid_argument);

    const a = capiAllocator();
    if (paths_len > 0 and paths_utf8 == null) return failure(.invalid_argument);
    if (paths_len == 0) {
        const z = dupeZ(a, "[]") catch return failure(.out_of_memory);
        oj.* = z.ptr;
        ol.* = z.len;
        return .ok;
    }

    const opts = parseReadOptions(options) catch |err| return mapError(err);
    const nets = a.alloc(*const ocr.model.Network.Network, model_count) catch return failure(.out_of_memory);
    defer a.free(nets);
    for (0..model_count) |i| {
        const m = mp[i] orelse return failure(.invalid_argument);
        nets[i] = &m.net;
    }

    var paths: std.ArrayList([]const u8) = .empty;
    defer paths.deinit(a);
    var it = std.mem.splitScalar(u8, paths_utf8.?[0..paths_len], '\n');
    while (it.next()) |raw| {
        if (raw.len == 0 or std.mem.indexOfAny(u8, raw, "\r\x00") != null) return failure(.invalid_argument);
        paths.append(a, raw) catch return failure(.out_of_memory);
    }
    const slots = a.alloc(?[]u8, paths.items.len) catch return failure(.out_of_memory);
    defer {
        for (slots) |s| if (s) |buf| a.free(buf);
        a.free(slots);
    }
    @memset(slots, null);

    var threaded = initIo();
    defer threaded.deinit();
    const io = threaded.io();

    const cpu_n: usize = std.Thread.getCpuCount() catch 1;
    const max_t: usize = if (opts.threads == 0) @min(8, cpu_n) else @as(usize, opts.threads);
    const num_workers = @min(paths.items.len, @max(1, max_t));

    var inner_opts = opts;
    inner_opts.threads = 1;

    var next_idx = std.atomic.Value(usize).init(0);
    var oom_flag = std.atomic.Value(bool).init(false);

    const WorkerCtx = struct {
        a: std.mem.Allocator,
        io: std.Io,
        nets: []const *const ocr.model.Network.Network,
        paths: []const []const u8,
        opts: ocr.recognize.Recognizer.ReadOptions,
        slots: []?[]u8,
        next_idx: *std.atomic.Value(usize),
        oom_flag: *std.atomic.Value(bool),

        fn run(ctx: *@This()) void {
            while (true) {
                if (ctx.oom_flag.load(.acquire)) return;
                const idx = ctx.next_idx.fetchAdd(1, .monotonic);
                if (idx >= ctx.paths.len) return;
                const t0 = std.Io.Clock.awake.now(ctx.io);
                const img = ocr.image.detect.loadGrayFromFile(ctx.a, ctx.io, ctx.paths[idx]) catch |err| {
                    ctx.slots[idx] = formatBatchErrorJson(ctx.a, @errorName(err)) catch {
                        ctx.oom_flag.store(true, .release);
                        return;
                    };
                    continue;
                };
                defer img.deinit(ctx.a);
                const page = ocr.recognize.Recognizer.recognizeImage(ctx.a, ctx.nets, img, ctx.opts) catch |err| {
                    ctx.slots[idx] = formatBatchErrorJson(ctx.a, @errorName(err)) catch {
                        ctx.oom_flag.store(true, .release);
                        return;
                    };
                    continue;
                };
                defer page.deinit(ctx.a);
                const ns: u64 = @intCast(@max(0, t0.durationTo(std.Io.Clock.awake.now(ctx.io)).toNanoseconds()));
                ctx.slots[idx] = formatBatchItemJson(ctx.a, page, ns / 1_000_000) catch {
                    ctx.oom_flag.store(true, .release);
                    return;
                };
            }
        }
    };

    var ctx = WorkerCtx{
        .a = a,
        .io = io,
        .nets = nets,
        .paths = paths.items,
        .opts = inner_opts,
        .slots = slots,
        .next_idx = &next_idx,
        .oom_flag = &oom_flag,
    };

    if (num_workers <= 1) {
        WorkerCtx.run(&ctx);
    } else {
        const threads = a.alloc(std.Thread, num_workers - 1) catch return failure(.out_of_memory);
        defer a.free(threads);
        var spawned: usize = 0;
        for (0..num_workers - 1) |ti| {
            threads[ti] = std.Thread.spawn(.{}, WorkerCtx.run, .{&ctx}) catch break;
            spawned += 1;
        }
        WorkerCtx.run(&ctx);
        for (threads[0..spawned]) |th| th.join();
    }

    if (oom_flag.load(.acquire)) return failure(.out_of_memory);

    var joined: std.ArrayList(u8) = .empty;
    defer joined.deinit(a);
    joined.append(a, '[') catch return failure(.out_of_memory);
    for (slots, 0..) |s, idx| {
        if (idx > 0) joined.append(a, ',') catch return failure(.out_of_memory);
        joined.appendSlice(a, s orelse "{\"ok\":false,\"error\":\"internal\"}") catch return failure(.out_of_memory);
    }
    joined.append(a, ']') catch return failure(.out_of_memory);

    const z = dupeZ(a, joined.items) catch return failure(.out_of_memory);
    oj.* = z.ptr;
    ol.* = z.len;
    return .ok;
}

fn formatBatchPageJson(a: std.mem.Allocator, page: ocr.recognize.Recognizer.PageReading, ms: u64) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(a);
    try buf.appendSlice(a, if (page.rejected_sliver) "{\"ok\":false,\"reason\":\"sliver\",\"rejected_sliver\":" else "{\"ok\":true,\"rejected_sliver\":");
    try buf.appendSlice(a, if (page.rejected_sliver) "true" else "false");
    try buf.print(a, ",\"confidence\":{d},\"entropy\":{d:.4},\"width\":{d},\"height\":{d},\"ms\":{d},\"text\":", .{
        page.confidence, page.entropy, page.width, page.height, ms,
    });
    try ocr.formats.appendJsonStr(a, &buf, page.text);
    try buf.appendSlice(a, ",\"raw_text\":");
    try ocr.formats.appendJsonStr(a, &buf, page.raw_text);
    try buf.appendSlice(a, ",\"lines\":[");
    for (page.lines, 0..) |line, li| {
        if (li > 0) try buf.append(a, ',');
        try buf.print(a, "{{\"id\":{d},\"bbox\":[{d},{d},{d},{d}],\"confidence\":{d},\"entropy\":{d:.4},\"text\":", .{
            line.line_idx, line.bbox.x, line.bbox.y, line.bbox.w, line.bbox.h, line.confidence, line.entropy,
        });
        try ocr.formats.appendJsonStr(a, &buf, line.text);
        try buf.appendSlice(a, ",\"words\":[");
        for (line.words, 0..) |w, wi| {
            if (wi > 0) try buf.append(a, ',');
            try buf.appendSlice(a, "{\"text\":");
            try ocr.formats.appendJsonStr(a, &buf, w.text);
            try buf.print(a, ",\"conf\":{d},\"left\":{d},\"top\":{d},\"width\":{d},\"height\":{d}}}", .{
                w.conf, w.bbox.x, w.bbox.y, w.bbox.w, w.bbox.h,
            });
        }
        try buf.appendSlice(a, "]}");
    }
    try buf.appendSlice(a, "]}");
    return try buf.toOwnedSlice(a);
}

export fn ocr_recognize_batch_bytes_v1(
    models_ptr: ?[*]const ?*const ModelHandle,
    model_count: usize,
    blobs: ?[*]const u8,
    blobs_len: usize,
    offsets: ?[*]const u64,
    lengths: ?[*]const u64,
    item_count: usize,
    options: ?*const ReadOptions,
    out_json: ?*?[*]u8,
    out_len: ?*usize,
) Status {
    clearLastError();
    if (out_json) |ptr| ptr.* = null;
    if (out_len) |ptr| ptr.* = 0;
    const mp = models_ptr orelse return failure(.invalid_argument);
    const oj = out_json orelse return failure(.invalid_argument);
    const ol = out_len orelse return failure(.invalid_argument);
    if (model_count == 0) return failure(.invalid_argument);

    const a = capiAllocator();
    if (item_count == 0) {
        const z = dupeZ(a, "[]") catch return failure(.out_of_memory);
        oj.* = z.ptr;
        ol.* = z.len;
        return .ok;
    }
    const bl = blobs orelse return failure(.invalid_argument);
    const offs = offsets orelse return failure(.invalid_argument);
    const lens = lengths orelse return failure(.invalid_argument);

    // Validate all item slices up front before spawning worker threads.
    for (0..item_count) |i| {
        const off: usize = @intCast(offs[i]);
        const ln: usize = @intCast(lens[i]);
        if (off > blobs_len or ln > blobs_len - off) return failure(.invalid_argument);
    }

    const opts = parseReadOptions(options) catch |err| return mapError(err);
    const nets = a.alloc(*const ocr.model.Network.Network, model_count) catch return failure(.out_of_memory);
    defer a.free(nets);
    for (0..model_count) |i| {
        const m = mp[i] orelse return failure(.invalid_argument);
        nets[i] = &m.net;
    }

    const slots = a.alloc(?[]u8, item_count) catch return failure(.out_of_memory);
    defer {
        for (slots) |s| if (s) |buf| a.free(buf);
        a.free(slots);
    }
    @memset(slots, null);

    var threaded = initIo();
    defer threaded.deinit();
    const io = threaded.io();

    const cpu_n: usize = std.Thread.getCpuCount() catch 1;
    const max_t: usize = if (opts.threads == 0) @min(8, cpu_n) else @as(usize, opts.threads);
    const num_workers = @min(item_count, @max(1, max_t));

    var inner_opts = opts;
    inner_opts.threads = 1;

    var next_idx = std.atomic.Value(usize).init(0);
    var oom_flag = std.atomic.Value(bool).init(false);

    const WorkerCtx = struct {
        a: std.mem.Allocator,
        io: std.Io,
        nets: []const *const ocr.model.Network.Network,
        blobs: []const u8,
        offsets: []const u64,
        lengths: []const u64,
        opts: ocr.recognize.Recognizer.ReadOptions,
        slots: []?[]u8,
        next_idx: *std.atomic.Value(usize),
        oom_flag: *std.atomic.Value(bool),

        fn run(ctx: *@This()) void {
            while (true) {
                if (ctx.oom_flag.load(.acquire)) return;
                const idx = ctx.next_idx.fetchAdd(1, .monotonic);
                if (idx >= ctx.offsets.len) return;
                const off: usize = @intCast(ctx.offsets[idx]);
                const ln: usize = @intCast(ctx.lengths[idx]);
                const slice = ctx.blobs[off .. off + ln];

                const t0 = std.Io.Clock.awake.now(ctx.io);
                const img = ocr.image.detect.loadGrayFromBytes(ctx.a, slice) catch |err| {
                    ctx.slots[idx] = formatBatchErrorJson(ctx.a, @errorName(err)) catch {
                        ctx.oom_flag.store(true, .release);
                        return;
                    };
                    continue;
                };
                defer img.deinit(ctx.a);

                const page = ocr.recognize.Recognizer.recognizeImage(ctx.a, ctx.nets, img, ctx.opts) catch |err| {
                    ctx.slots[idx] = formatBatchErrorJson(ctx.a, @errorName(err)) catch {
                        ctx.oom_flag.store(true, .release);
                        return;
                    };
                    continue;
                };
                defer page.deinit(ctx.a);

                const ns: u64 = @intCast(@max(0, t0.durationTo(std.Io.Clock.awake.now(ctx.io)).toNanoseconds()));
                ctx.slots[idx] = formatBatchPageJson(ctx.a, page, ns / 1_000_000) catch {
                    ctx.oom_flag.store(true, .release);
                    return;
                };
            }
        }
    };

    var ctx = WorkerCtx{
        .a = a,
        .io = io,
        .nets = nets,
        .blobs = bl[0..blobs_len],
        .offsets = offs[0..item_count],
        .lengths = lens[0..item_count],
        .opts = inner_opts,
        .slots = slots,
        .next_idx = &next_idx,
        .oom_flag = &oom_flag,
    };

    if (num_workers <= 1) {
        WorkerCtx.run(&ctx);
    } else {
        const threads = a.alloc(std.Thread, num_workers - 1) catch return failure(.out_of_memory);
        defer a.free(threads);
        var spawned: usize = 0;
        for (0..num_workers - 1) |ti| {
            threads[ti] = std.Thread.spawn(.{}, WorkerCtx.run, .{&ctx}) catch break;
            spawned += 1;
        }
        WorkerCtx.run(&ctx);
        for (threads[0..spawned]) |th| th.join();
    }

    if (oom_flag.load(.acquire)) return failure(.out_of_memory);

    var joined: std.ArrayList(u8) = .empty;
    defer joined.deinit(a);
    joined.append(a, '[') catch return failure(.out_of_memory);
    for (slots, 0..) |s, idx| {
        if (idx > 0) joined.append(a, ',') catch return failure(.out_of_memory);
        joined.appendSlice(a, s orelse "{\"ok\":false,\"error\":\"internal\"}") catch return failure(.out_of_memory);
    }
    joined.append(a, ']') catch return failure(.out_of_memory);

    const z = dupeZ(a, joined.items) catch return failure(.out_of_memory);
    oj.* = z.ptr;
    ol.* = z.len;
    return .ok;
}

export fn ocr_result_free_v1(result: ?*Result) void {
    const r = result orelse return;
    freeOwnedResult(capiAllocator(), r);
}
fn freeOwnedResult(a: std.mem.Allocator, r: *Result) void {
    const owned: *OwnedResult = @fieldParentPtr("c_res", r);
    a.free(owned.text_z);
    a.free(owned.raw_z);
    a.free(owned.json_z);
    for (owned.word_strs) |s| a.free(s);
    a.free(owned.word_strs);
    a.free(owned.words);
    a.destroy(owned);
}

fn serializeSegmentation(a: std.mem.Allocator, seg: ocr.segment.types.Segmentation) ![:0]u8 {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.print(a, "{{\"width\":{d},\"height\":{d},\"lines\":[", .{ seg.width, seg.height });
    for (seg.lines, 0..) |l, idx| {
        if (idx > 0) try buf.append(a, ',');
        try buf.print(a, "{{\"id\":{d},\"bbox\":[{d},{d},{d},{d}]}}", .{ l.id, l.bbox.x, l.bbox.y, l.bbox.w, l.bbox.h });
    }
    try buf.appendSlice(a, "]}");
    return dupeZ(a, buf.items);
}

export fn ocr_segment_file_v1(
    img_path: ?[*]const u8,
    img_path_len: usize,
    page_seg_mode: u8,
    auto_deskew: u8,
    out_json: ?*?[*]u8,
    out_len: ?*usize,
) Status {
    clearLastError();
    if (out_json) |ptr| ptr.* = null;
    if (out_len) |ptr| ptr.* = 0;
    const ip = img_path orelse return failure(.invalid_argument);
    const oj = out_json orelse return failure(.invalid_argument);
    const ol = out_len orelse return failure(.invalid_argument);
    if (img_path_len == 0) return failure(.invalid_argument);

    const a = capiAllocator();
    var threaded = initIo();
    defer threaded.deinit();

    const img = ocr.image.detect.loadGrayFromFile(a, threaded.io(), ip[0..img_path_len]) catch |err| return mapError(err);
    defer img.deinit(a);
    const mode = std.enums.fromInt(ocr.segment.types.PageSegMode, page_seg_mode) orelse .auto;
    const seg = ocr.segment.pageseg.segment(a, img, .{ .mode = mode, .auto_deskew = auto_deskew != 0 }) catch |err| return mapError(err);
    defer seg.deinit(a);

    const z = serializeSegmentation(a, seg) catch |err| return mapError(err);
    oj.* = z.ptr;
    ol.* = z.len;
    return .ok;
}

export fn ocr_segment_bytes_v1(
    img_bytes: ?[*]const u8,
    img_len: usize,
    page_seg_mode: u8,
    auto_deskew: u8,
    out_json: ?*?[*]u8,
    out_len: ?*usize,
) Status {
    clearLastError();
    if (out_json) |ptr| ptr.* = null;
    if (out_len) |ptr| ptr.* = 0;
    const ib = img_bytes orelse return failure(.invalid_argument);
    const oj = out_json orelse return failure(.invalid_argument);
    const ol = out_len orelse return failure(.invalid_argument);
    if (img_len == 0) return failure(.invalid_argument);

    const a = capiAllocator();
    const img = ocr.image.detect.loadGrayFromBytes(a, ib[0..img_len]) catch |err| return mapError(err);
    defer img.deinit(a);
    const mode = std.enums.fromInt(ocr.segment.types.PageSegMode, page_seg_mode) orelse .auto;
    const seg = ocr.segment.pageseg.segment(a, img, .{ .mode = mode, .auto_deskew = auto_deskew != 0 }) catch |err| return mapError(err);
    defer seg.deinit(a);

    const z = serializeSegmentation(a, seg) catch |err| return mapError(err);
    oj.* = z.ptr;
    ol.* = z.len;
    return .ok;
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
    if (out_info) |ptr| ptr.* = std.mem.zeroes(PreprocessInfo);
    const sp = src_path orelse return failure(.invalid_argument);
    const dp = dst_path orelse return failure(.invalid_argument);
    if (src_len == 0 or dst_len == 0) return failure(.invalid_argument);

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
    if (!res.ok) return failure(.sliver_rejected);

    ocr.image.detect.savePngToFile(a, threaded.io(), dp[0..dst_len], res.image.?) catch |err| return mapError(err);
    return .ok;
}

export fn ocr_preprocess_bytes_v1(
    src_bytes: ?[*]const u8,
    src_len: usize,
    target_height: u32,
    out_info: ?*PreprocessInfo,
    out_png: ?*?[*]u8,
    out_png_len: ?*usize,
) Status {
    clearLastError();
    if (out_info) |ptr| ptr.* = std.mem.zeroes(PreprocessInfo);
    if (out_png) |ptr| ptr.* = null;
    if (out_png_len) |ptr| ptr.* = 0;
    const sb = src_bytes orelse return failure(.invalid_argument);
    const op = out_png orelse return failure(.invalid_argument);
    const ol = out_png_len orelse return failure(.invalid_argument);
    if (src_len == 0) return failure(.invalid_argument);
    op.* = null;
    ol.* = 0;

    const a = capiAllocator();
    const img = ocr.image.detect.loadGrayFromBytes(a, sb[0..src_len]) catch |err| return mapError(err);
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
    if (!res.ok) return failure(.sliver_rejected);

    const encoded = ocr.image.png.encodeGray(a, res.image.?) catch |err| return mapError(err);
    op.* = encoded.ptr;
    ol.* = encoded.len;
    return .ok;
}

export fn ocr_trim_film_edge_file_v1(
    png_path: ?[*]const u8,
    path_len: usize,
    out_trimmed: ?*u8,
    out_width: ?*u32,
) Status {
    clearLastError();
    if (out_trimmed) |ptr| ptr.* = 0;
    if (out_width) |ptr| ptr.* = 0;
    const pp = png_path orelse return failure(.invalid_argument);
    if (path_len == 0) return failure(.invalid_argument);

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

export fn ocr_trim_film_edge_bytes_v1(
    src_bytes: ?[*]const u8,
    src_len: usize,
    out_trimmed: ?*u8,
    out_width: ?*u32,
    out_png: ?*?[*]u8,
    out_png_len: ?*usize,
) Status {
    clearLastError();
    if (out_trimmed) |ptr| ptr.* = 0;
    if (out_width) |ptr| ptr.* = 0;
    if (out_png) |ptr| ptr.* = null;
    if (out_png_len) |ptr| ptr.* = 0;
    const sb = src_bytes orelse return failure(.invalid_argument);
    const op = out_png orelse return failure(.invalid_argument);
    const ol = out_png_len orelse return failure(.invalid_argument);
    if (src_len == 0) return failure(.invalid_argument);
    op.* = null;
    ol.* = 0;

    const a = capiAllocator();
    const img = ocr.image.detect.loadGrayFromBytes(a, sb[0..src_len]) catch |err| return mapError(err);
    defer img.deinit(a);

    const trimmed = ocr.preprocess.card_strip.trimFilmEdge(a, img) catch |err| return mapError(err);
    defer trimmed.image.deinit(a);

    if (out_trimmed) |ot| ot.* = if (trimmed.trimmed) 1 else 0;
    if (out_width) |ow| ow.* = trimmed.image.width;
    if (trimmed.trimmed) {
        const encoded = ocr.image.png.encodeGray(a, trimmed.image) catch |err| return mapError(err);
        op.* = encoded.ptr;
        ol.* = encoded.len;
    }
    return .ok;
}

export fn ocr_clean_form_name_v1(raw: ?[*]const u8, raw_len: usize, out_text: ?*?[*]u8, out_len: ?*usize) Status {
    clearLastError();
    if (out_text) |ptr| ptr.* = null;
    if (out_len) |ptr| ptr.* = 0;
    const ot = out_text orelse return failure(.invalid_argument);
    const ol = out_len orelse return failure(.invalid_argument);
    if (raw_len > 0 and raw == null) return failure(.invalid_argument);

    const a = capiAllocator();
    const input = if (raw_len == 0) "" else raw.?[0..raw_len];
    const cleaned = ocr.recognize.postprocess.cleanFormNameReading(a, input) catch |err| return mapError(err);
    const z = dupeZ(a, cleaned) catch {
        a.free(cleaned);
        return failure(.out_of_memory);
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

export fn ocr_bytes_free_v1(ptr: ?[*]u8, len: usize) void {
    const p = ptr orelse return;
    capiAllocator().free(p[0..len]);
}

test "C ABI version, lexicon handle, and form-name cleaning" {
    const v = ocr.version;
    try std.testing.expectEqual(@as(u32, @intCast(v.major * 10_000 + v.minor * 100 + v.patch)), ocr_version_v1());

    var lex: ?*LexiconHandle = null;
    const lex_txt = "Zimmer\t100\nHeinrich\t50\n";
    try std.testing.expectEqual(Status.ok, ocr_lexicon_load_bytes_v1(lex_txt.ptr, lex_txt.len, &lex));
    defer ocr_lexicon_free_v1(lex);
    try std.testing.expect(lex != null);

    var out_ptr: ?[*]u8 = null;
    var out_len: usize = 0;
    const raw = "me: Abbing Vorname: Elisabeth Wohnu";
    try std.testing.expectEqual(Status.ok, ocr_clean_form_name_v1(raw.ptr, raw.len, &out_ptr, &out_len));
    defer ocr_string_free_v1(out_ptr, out_len);
    try std.testing.expectEqualStrings("Abbing Elisabeth", out_ptr.?[0..out_len]);
}

test "partial C result releases every initialized word on failure" {
    const box = ocr.segment.types.BBox{ .x = 1, .y = 2, .w = 3, .h = 4 };
    var text = [_]u8{'a'};
    var words: [3]ocr.segment.types.WordBox = @splat(.{ .bbox = box, .text = &text, .conf = 100 });
    var lines = [_]ocr.recognize.Recognizer.LineReading{.{ .line_idx = 0, .text = &text, .raw_text = &text, .confidence = 100, .entropy = 0, .bbox = box, .words = &words }};
    const page = ocr.recognize.Recognizer.PageReading{ .width = 8, .height = 8, .lines = &lines, .text = &text, .raw_text = &text, .confidence = 100, .entropy = 0 };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
        fn run(a: std.mem.Allocator, p: ocr.recognize.Recognizer.PageReading) !void {
            const result = try buildOwnedResult(a, p, "memory");
            freeOwnedResult(a, result);
        }
    }.run, .{page});
}

// A handle owns decoded pixels, never the caller's encoded buffer.
const InkImage = ocr.image.GrayImage;

export fn ocr_ink_decode_v1(img_bytes: ?[*]const u8, img_len: usize, out_image: ?*?*InkImage) Status {
    clearLastError();
    const out = out_image orelse return failure(.invalid_argument);
    out.* = null;
    const bytes = img_bytes orelse return failure(.invalid_argument);
    if (img_len == 0) return failure(.invalid_argument);
    const a = capiAllocator();
    const img = a.create(InkImage) catch return failure(.out_of_memory);
    img.* = ocr.image.detect.loadGrayFromBytes(a, bytes[0..img_len]) catch |err| {
        a.destroy(img);
        return mapError(err);
    };
    out.* = img;
    return .ok;
}

export fn ocr_ink_free_v1(image: ?*InkImage) void {
    const img = image orelse return;
    const a = capiAllocator();
    img.deinit(a);
    a.destroy(img);
}

export fn ocr_ink_columns_v1(image: ?*const InkImage, x: u32, y: u32, height: u32, white: u8, columns: ?[*]u32, width: usize) Status {
    clearLastError();
    const img = image orelse return failure(.invalid_argument);
    const out = columns orelse return failure(.invalid_argument);
    if (width == 0 or width > ocr.image.Image.max_image_dim or height == 0) return failure(.invalid_argument);
    img.projectInk(x, y, height, white, out[0..width]) catch |err| return mapError(err);
    return .ok;
}

export fn ocr_ink_rows_v1(image: ?*const InkImage, x: u32, y: u32, width: u32, white: u8, bands: u32, sums: ?[*]u32, count: usize) Status {
    clearLastError();
    const img = image orelse return failure(.invalid_argument);
    const out = sums orelse return failure(.invalid_argument);
    if (!validRowOutput(width, bands, count)) return failure(.invalid_argument);
    img.projectInkRows(x, y, width, white, bands, out[0..count]) catch |err| return mapError(err);
    return .ok;
}

fn validRowOutput(width: u32, bands: u32, count: usize) bool {
    return bands > 0 and bands <= width and width <= ocr.image.Image.max_image_dim and
        count > 0 and count <= ocr.image.Image.max_image_pixels and count % bands == 0 and
        count / bands <= ocr.image.Image.max_image_dim;
}

export fn ocr_project_ink_bytes_v1(
    img_bytes: ?[*]const u8,
    img_len: usize,
    x: u32,
    y: u32,
    height: u32,
    white: u8,
    columns: ?[*]u32,
    width: usize,
) Status {
    clearLastError();
    const bytes = img_bytes orelse return failure(.invalid_argument);
    const out = columns orelse return failure(.invalid_argument);
    if (img_len == 0 or width == 0 or width > ocr.image.Image.max_image_dim or height == 0)
        return failure(.invalid_argument);
    const a = capiAllocator();
    const img = ocr.image.detect.loadGrayFromBytes(a, bytes[0..img_len]) catch |err| return mapError(err);
    defer img.deinit(a);
    img.projectInk(x, y, height, white, out[0..width]) catch |err| return mapError(err);
    return .ok;
}

export fn ocr_project_ink_rows_bytes_v1(
    img_bytes: ?[*]const u8,
    img_len: usize,
    x: u32,
    y: u32,
    width: u32,
    white: u8,
    bands: u32,
    sums: ?[*]u32,
    count: usize,
) Status {
    clearLastError();
    const bytes = img_bytes orelse return failure(.invalid_argument);
    const out = sums orelse return failure(.invalid_argument);
    if (img_len == 0 or !validRowOutput(width, bands, count)) return failure(.invalid_argument);
    const a = capiAllocator();
    const img = ocr.image.detect.loadGrayFromBytes(a, bytes[0..img_len]) catch |err| return mapError(err);
    defer img.deinit(a);
    img.projectInkRows(x, y, width, white, bands, out[0..count]) catch |err| return mapError(err);
    return .ok;
}

const StampOptions = extern struct {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    pitch: u32,
    min_cells: u32,
    max_cells: u32,
};

fn writeStampCell(a: std.mem.Allocator, buf: *std.ArrayList(u8), cell: *const ocr.segment.stamps.Cell) !void {
    try buf.append(a, '[');
    for (cell, 0..) |v, i| {
        if (i != 0) try buf.append(a, ',');
        try buf.print(a, "{d}", .{v});
    }
    try buf.append(a, ']');
}

fn serializeStamps(a: std.mem.Allocator, runs: []const ocr.segment.stamps.Run) ![:0]u8 {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.append(a, '[');
    for (runs, 0..) |*run, i| {
        if (i != 0) try buf.append(a, ',');
        try buf.print(a, "{{\"x\":{d},\"y\":{d},\"pitch\":{d},\"score\":{d},\"before\":", .{ run.x, run.y, run.pitch, run.score });
        try writeStampCell(a, &buf, &run.before);
        try buf.appendSlice(a, ",\"after\":");
        try writeStampCell(a, &buf, &run.after);
        try buf.appendSlice(a, ",\"cells\":[");
        for (run.cells[0..run.count], 0..) |*cell, j| {
            if (j != 0) try buf.append(a, ',');
            try writeStampCell(a, &buf, cell);
        }
        try buf.appendSlice(a, "]}");
    }
    try buf.append(a, ']');
    return dupeZ(a, buf.items);
}

export fn ocr_segment_stamps_bytes_v1(
    img_bytes: ?[*]const u8,
    img_len: usize,
    options: ?*const StampOptions,
    out_json: ?*?[*]u8,
    out_len: ?*usize,
) Status {
    clearLastError();
    if (out_json) |p| p.* = null;
    if (out_len) |p| p.* = 0;
    const ib = img_bytes orelse return failure(.invalid_argument);
    const opts = options orelse return failure(.invalid_argument);
    const oj = out_json orelse return failure(.invalid_argument);
    const ol = out_len orelse return failure(.invalid_argument);
    if (img_len == 0) return failure(.invalid_argument);
    const a = capiAllocator();
    const img = ocr.image.detect.loadGrayFromBytes(a, ib[0..img_len]) catch |err| return mapError(err);
    defer img.deinit(a);
    const runs = ocr.segment.stamps.detect(a, img, .{
        .region = .{ .x = opts.x, .y = opts.y, .w = opts.width, .h = opts.height },
        .pitch = opts.pitch,
        .min_cells = opts.min_cells,
        .max_cells = opts.max_cells,
    }) catch |err| return mapError(err);
    defer a.free(runs);
    const json = serializeStamps(a, runs) catch |err| return mapError(err);
    oj.* = json.ptr;
    ol.* = json.len;
    return .ok;
}
