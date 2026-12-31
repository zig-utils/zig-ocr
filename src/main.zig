//! `ocr` CLI — standalone zero-dependency OCR & HTR binary replacing Kraken, Ketos, and Tesseract.
const std = @import("std");
const ocr = @import("ocr");

pub fn main(init: std.process.Init) !void {
    runCli(init) catch |err| {
        if (err == error.MissingTensor) std.debug.print("Missing tensor {s}\n", .{ocr.model.safetensors.missingTensorName()});
        return err;
    };
}
fn runCli(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var stdout_buf: [16 * 1024]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writer(io, &stdout_buf);
    const out = &stdout_w.interface;

    if (args.len < 2 or std.mem.eql(u8, args[1], "-h") or std.mem.eql(u8, args[1], "--help") or std.mem.eql(u8, args[1], "help")) {
        try printUsage(out);
        try out.flush();
        return;
    }

    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "version") or std.mem.eql(u8, cmd, "--version") or std.mem.eql(u8, cmd, "-V")) {
        try out.print("ocr (zig-ocr) {f} (detected={s}, kernel={s}, fma={}, accelerate={})\n", .{ ocr.version, @tagName(ocr.cpu.detect()), ocr.cpu.compiled, ocr.cpu.fma, ocr.cpu.accelerate });
        try out.flush();
        return;
    }

    if (std.mem.eql(u8, cmd, "preprocess")) {
        try cmdPreprocess(gpa, io, args[2..], out);
    } else if (std.mem.eql(u8, cmd, "read")) {
        try cmdRead(gpa, io, args[2..], out);
    } else if (std.mem.eql(u8, cmd, "segment")) {
        try cmdSegment(gpa, io, args[2..], out);
    } else if (std.mem.eql(u8, cmd, "train")) {
        try cmdTrain(gpa, io, args[2..], out);
    } else if (std.mem.eql(u8, cmd, "eval")) {
        try cmdEval(gpa, io, args[2..], out);
    } else if (std.mem.eql(u8, cmd, "models")) {
        try cmdModels(gpa, io, args[2..], out);
    } else if (std.mem.eql(u8, cmd, "bench")) {
        try cmdBench(gpa, io, args[2..], out);
    } else {
        std.debug.print("error: unknown command '{s}'\n", .{cmd});
        try printUsage(out);
        try out.flush();
        std.process.exit(2);
    }
    try out.flush();
}

fn printUsage(out: anytype) !void {
    try out.print(
        \\ocr (zig-ocr {f}) — High-performance pure-Zig OCR & HTR engine
        \\
        \\USAGE:
        \\  ocr <command> [options]
        \\
        \\COMMANDS:
        \\  read        Recognize text from an image or --batch JSONL using .safetensors / .mlmodel / .traineddata
        \\              [-o FILE] [--all-pages] [--seg-model PATH] [--format FORMAT] (batch requires JSON)
        \\  preprocess  Clean archival card strips (or nlbin/sauvola) on one image or --batch JSONL
        \\  segment     Segment page layout into text lines (classical pageseg or neural blla with --seg-model PATH)
        \\  train       Train or fine-tune a CRNN+CTC handwriting/print model (replaces ketos train)
        \\  eval        Evaluate CER, WER, and exact match on an evaluation manifest
        \\  models      Inspect, list, convert, quantize (--fp16/--int8), or download models
        \\  bench       Benchmark model inference speed (FP32 vs INT8) on a real image
        \\  version     Print version and detected SIMD CPU variant
        \\
    , .{ocr.version});
}

fn cmdPreprocess(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8, out: anytype) !void {
    var batch_path: ?[]const u8 = null;
    var src_path: ?[]const u8 = null;
    var dst_path: ?[]const u8 = null;
    var target_height: u32 = 120;
    var preset: []const u8 = "card-strip";
    var suppress_dots = true;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--batch") and i + 1 < args.len) {
            if (batch_path != null) return error.MultipleInputs;
            batch_path = try value(args, &i);
        } else if (std.mem.eql(u8, arg, "--height") and i + 1 < args.len) {
            i += 1;
            target_height = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--preset") and i + 1 < args.len) {
            i += 1;
            preset = switch (try parsePreset(args[i])) {
                .none => return error.InvalidPreset,
                .card_strip => "card-strip",
                else => args[i],
            };
        } else if (std.mem.eql(u8, arg, "--no-suppress-dots")) {
            suppress_dots = false;
        } else if (std.mem.startsWith(u8, arg, "-")) return error.InvalidArgument else if (src_path == null) {
            src_path = arg;
        } else if (dst_path == null) {
            dst_path = arg;
        } else return error.MultipleInputs;
    }
    if (target_height == 0 or (batch_path != null and src_path != null)) return error.InvalidArgument;

    if (batch_path) |bp| {
        var batch = Batch{ .a = allocator, .io = io, .preprocess = .{ .height = target_height, .preset = preset, .suppress = suppress_dots } };
        return batch.process(bp, out);
    }

    if (src_path == null or dst_path == null) {
        std.debug.print("Usage: ocr preprocess (<in.png> <out.png> | --batch jobs.jsonl) [--height 120] [--preset card-strip|nlbin|sauvola]\n", .{});
        std.process.exit(2);
    }

    var single_json: std.ArrayList(u8) = .empty;
    defer single_json.deinit(allocator);
    try runPreprocessOneJson(allocator, io, src_path.?, dst_path.?, target_height, preset, suppress_dots, &single_json);
    try out.print("{s}\n", .{single_json.items});
}

fn runPreprocessOneJson(
    allocator: std.mem.Allocator,
    io: std.Io,
    src: []const u8,
    dst: []const u8,
    target_height: u32,
    preset: []const u8,
    suppress_dots: bool,
    out_json: *std.ArrayList(u8),
) !void {
    const img = ocr.image.detect.loadGrayFromFile(allocator, io, src) catch {
        try out_json.appendSlice(allocator, "{\"ok\":false,\"reason\":\"load_failed\",\"src\":");
        try ocr.formats.appendJsonStr(allocator, out_json, src);
        try out_json.append(allocator, '}');
        return;
    };
    defer img.deinit(allocator);

    if (std.mem.eql(u8, preset, "nlbin")) {
        const bin = try ocr.preprocess.binarize.nlbin(allocator, img, .{});
        defer bin.deinit(allocator);
        try ocr.image.detect.savePngToFile(allocator, io, dst, bin);
        try out_json.appendSlice(allocator, "{\"ok\":true,\"src\":");
        try ocr.formats.appendJsonStr(allocator, out_json, src);
        try out_json.appendSlice(allocator, ",\"dst\":");
        try ocr.formats.appendJsonStr(allocator, out_json, dst);
        try out_json.print(allocator, ",\"orig\":[{d},{d}],\"out\":[{d},{d}]}}", .{ img.width, img.height, bin.width, bin.height });
        return;
    }
    if (std.mem.eql(u8, preset, "sauvola")) {
        const bin = try ocr.preprocess.binarize.sauvola(allocator, img, .{});
        defer bin.deinit(allocator);
        try ocr.image.detect.savePngToFile(allocator, io, dst, bin);
        try out_json.appendSlice(allocator, "{\"ok\":true,\"src\":");
        try ocr.formats.appendJsonStr(allocator, out_json, src);
        try out_json.appendSlice(allocator, ",\"dst\":");
        try ocr.formats.appendJsonStr(allocator, out_json, dst);
        try out_json.print(allocator, ",\"orig\":[{d},{d}],\"out\":[{d},{d}]}}", .{ img.width, img.height, bin.width, bin.height });
        return;
    }

    const res = try ocr.preprocess.card_strip.cleanCardStrip(allocator, img, .{
        .target_height = target_height,
        .suppress_dotted_baseline = suppress_dots,
    });
    defer if (res.image) |im| im.deinit(allocator);

    if (!res.ok) {
        try out_json.appendSlice(allocator, "{\"ok\":false,\"reason\":\"sliver\",\"src\":");
        try ocr.formats.appendJsonStr(allocator, out_json, src);
        try out_json.print(allocator, ",\"w\":{d},\"h\":{d}}}", .{ res.orig_w, res.orig_h });
        return;
    }
    try ocr.image.detect.savePngToFile(allocator, io, dst, res.image.?);
    try out_json.appendSlice(allocator, "{\"ok\":true,\"src\":");
    try ocr.formats.appendJsonStr(allocator, out_json, src);
    try out_json.appendSlice(allocator, ",\"dst\":");
    try ocr.formats.appendJsonStr(allocator, out_json, dst);
    try out_json.print(allocator, ",\"orig\":[{d},{d}],\"out\":[{d},{d}],\"band_y\":[{d},{d}],\"quality\":{d}}}", .{
        res.orig_w, res.orig_h, res.out_w, res.out_h, res.band_y0, res.band_y1, res.quality_score,
    });
}

fn readAllStdin(allocator: std.mem.Allocator, io: std.Io) ![]u8 {
    var rbuf: [16 * 1024]u8 = undefined;
    var reader = std.Io.File.stdin().reader(io, &rbuf);
    return try reader.interface.allocRemaining(allocator, .limited(128 * 1024 * 1024));
}

fn loadImagePathOrStdin(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !ocr.image.Image.GrayImage {
    if (std.mem.eql(u8, path, "-")) {
        const bytes = try readAllStdin(allocator, io);
        defer allocator.free(bytes);
        return ocr.image.detect.loadGrayFromBytes(allocator, bytes);
    }
    return ocr.image.detect.loadGrayFromFile(allocator, io, path);
}

fn parseMode(s: []const u8) !ocr.segment.types.PageSegMode {
    if (std.ascii.eqlIgnoreCase(s, "line") or std.mem.eql(u8, s, "7")) return .line;
    if (std.ascii.eqlIgnoreCase(s, "column") or std.mem.eql(u8, s, "4")) return .column;
    if (std.ascii.eqlIgnoreCase(s, "block") or std.mem.eql(u8, s, "6")) return .block;
    if (std.ascii.eqlIgnoreCase(s, "sparse") or std.mem.eql(u8, s, "11")) return .sparse;
    if (std.ascii.eqlIgnoreCase(s, "multi")) return .multi;
    if (std.ascii.eqlIgnoreCase(s, "auto") or equal(s, "3")) return .auto;
    return error.InvalidMode;
}

fn equal(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}
fn parsePreset(s: []const u8) !ocr.recognize.Recognizer.PreprocessPreset {
    if (equal(s, "card-strip") or equal(s, "card_strip") or equal(s, "cardStrip")) return .card_strip;
    if (equal(s, "nlbin")) return .nlbin;
    if (equal(s, "sauvola")) return .sauvola;
    if (equal(s, "none")) return .none;
    return error.InvalidPreset;
}
fn value(args: []const []const u8, i: *usize) ![]const u8 {
    i.* += 1;
    if (i.* >= args.len or args[i.*].len == 0 or std.mem.startsWith(u8, args[i.*], "--")) return error.MissingArgument;
    return args[i.*];
}
const Common = struct {
    opts: ocr.recognize.Recognizer.ReadOptions = .{},
    lexicon: ?[]const u8 = null,
    int8: bool = false,
    beam_explicit: bool = false,

    fn consume(self: *Common, args: []const []const u8, i: *usize) !bool {
        const arg = args[i.*];
        const opts = &self.opts;
        if (equal(arg, "--mode")) {
            opts.mode = try parseMode(try value(args, i));
        } else if (equal(arg, "--preprocess")) {
            opts.preprocess = .card_strip;
            if (i.* + 1 < args.len and !std.mem.startsWith(u8, args[i.* + 1], "-")) {
                // The legacy flag takes no value. Consume only a named preset
                // so that a following positional image remains available.
                if (parsePreset(args[i.* + 1])) |preset| {
                    opts.preprocess = preset;
                    i.* += 1;
                } else |_| {}
            }
        } else if (equal(arg, "--clean-name") or equal(arg, "--clean-form-name")) {
            opts.clean_form_name = true;
        } else if (equal(arg, "--beam-width")) {
            opts.beam_width = try std.fmt.parseInt(u32, try value(args, i), 10);
            if (opts.beam_width == 0 or opts.beam_width > 32) return error.InvalidBeamWidth;
            self.beam_explicit = true;
        } else if (equal(arg, "--lexicon")) {
            self.lexicon = try value(args, i);
            if (!self.beam_explicit) opts.beam_width = 5;
        } else if (equal(arg, "--lexicon-weight")) {
            opts.lexicon_weight = try std.fmt.parseFloat(f32, try value(args, i));
            if (!std.math.isFinite(opts.lexicon_weight)) return error.InvalidWeight;
        } else if (equal(arg, "--height")) {
            opts.target_height = try std.fmt.parseInt(u32, try value(args, i), 10);
            if (opts.target_height == 0) return error.InvalidHeight;
        } else if (equal(arg, "--threads")) {
            opts.threads = try std.fmt.parseInt(u32, try value(args, i), 10);
        } else if (equal(arg, "--int8")) {
            self.int8 = true;
        } else if (equal(arg, "--tta")) {
            opts.tta = true;
        } else if (equal(arg, "--deskew")) {
            opts.auto_deskew = true;
        } else if (equal(arg, "--normalization")) {
            const form = try value(args, i);
            opts.norm_form = std.meta.stringToEnum(ocr.unicode.Form, form) orelse return error.InvalidNormalization;
        } else return false;
        return true;
    }
};

fn distinct(io: std.Io, input: []const u8, output: []const u8) !void {
    if (equal(input, output)) return error.OutputCollision;
    const dest = std.Io.Dir.cwd().statFile(io, output, .{}) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    if (!equal(input, "-") and (try std.Io.Dir.cwd().statFile(io, input, .{})).inode == dest.inode) return error.OutputCollision;
}

fn cmdRead(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8, out: anytype) !void {
    var model_paths: std.ArrayList([]const u8) = .empty;
    defer model_paths.deinit(allocator);
    var batch_path: ?[]const u8 = null;
    var image_path: ?[]const u8 = null;
    var common = Common{};
    var seg_path: ?[]const u8 = null;
    var out_file_path: ?[]const u8 = null;
    var all_pages = false;
    var format: ocr.formats.Format = .json;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if ((std.mem.eql(u8, arg, "-m") or std.mem.eql(u8, arg, "--model")) and i + 1 < args.len) {
            try model_paths.append(allocator, try value(args, &i));
        } else if (std.mem.eql(u8, arg, "--batch") and i + 1 < args.len) {
            if (batch_path != null) return error.MultipleInputs;
            batch_path = try value(args, &i);
        } else if (equal(arg, "-o") or equal(arg, "--output")) {
            if (out_file_path != null) return error.DuplicateOutput;
            out_file_path = try value(args, &i);
        } else if (equal(arg, "--all-pages")) {
            all_pages = true;
        } else if (equal(arg, "--seg-model")) {
            seg_path = try value(args, &i);
        } else if (equal(arg, "-f") or equal(arg, "--format")) {
            format = ocr.formats.Format.parse(try value(args, &i)) orelse return error.InvalidFormat;
        } else if (try common.consume(args, &i)) {
            continue;
        } else if (equal(arg, "-") or !std.mem.startsWith(u8, arg, "-")) {
            if (image_path != null) return error.MultipleInputs;
            image_path = arg;
        } else return error.InvalidArgument;
    }
    var opts = common.opts;
    if (batch_path != null and (image_path != null or all_pages or format != .json)) return error.InvalidBatchOptions;
    if (out_file_path) |dest| {
        if (image_path orelse batch_path) |input| try distinct(io, input, dest);
        for (model_paths.items) |model| try distinct(io, model, dest);
        if (common.lexicon) |lp| try distinct(io, lp, dest);
        if (seg_path) |sp| try distinct(io, sp, dest);
    }
    if (model_paths.items.len == 0 or (image_path == null and batch_path == null)) {
        std.debug.print("Usage: ocr read (<image> | - | --batch jobs.jsonl) -m <model> [--mode line|column|block|sparse|multi] [--preprocess] [--clean-name] [--beam-width N] [--format text|md|csv|json|tsv|hocr|alto|pagexml]\n", .{});
        std.process.exit(2);
    }

    // Load model(s) once into memory.
    var loaded_models = try allocator.alloc(ocr.model.Network.Network, model_paths.items.len);
    var loaded_count: usize = 0;
    defer {
        for (0..loaded_count) |k| loaded_models[k].deinit(allocator);
        allocator.free(loaded_models);
    }
    const model_ptrs = try allocator.alloc(*const ocr.model.Network.Network, model_paths.items.len);
    defer allocator.free(model_ptrs);
    var segmentation = if (seg_path) |path| try ocr.model.hub.loadFromFile(allocator, io, path) else null;
    defer if (segmentation) |*net| net.deinit(allocator);
    if (segmentation) |*net| {
        opts.seg_model = net;
        if (opts.mode == .line) opts.mode = .auto;
    }
    for (model_paths.items, 0..) |mp, idx| {
        loaded_models[idx] = try ocr.model.hub.loadFromFile(allocator, io, mp);
        loaded_count += 1;
        if (common.int8) {
            try loaded_models[idx].quantizeInt8(allocator);
            loaded_models[idx].dropRedundantFp32Weights(allocator);
        }
        model_ptrs[idx] = &loaded_models[idx];
    }

    var lexicon: ?ocr.recognize.ctc.Lexicon = null;
    defer if (lexicon) |*l| l.deinit(allocator);
    if (common.lexicon) |lp| {
        const ltxt = try std.Io.Dir.cwd().readFileAlloc(io, lp, allocator, .limited(32 * 1024 * 1024));
        defer allocator.free(ltxt);
        lexicon = try ocr.recognize.ctc.Lexicon.loadFromText(allocator, ltxt);
        opts.lexicon = &lexicon.?;
    }

    if (all_pages and format == .pagexml and out_file_path != null and std.mem.indexOf(u8, out_file_path.?, "{page}") != null) {
        return readDocument(allocator, io, image_path.?, model_ptrs, opts, all_pages, format, out, out_file_path);
    }
    var tmp: ?std.Io.File.Atomic = null;
    defer if (tmp) |*file| file.deinit(io);
    var storage: [16384]u8 = undefined;
    var writer: std.Io.File.Writer = undefined;
    const dest = if (out_file_path) |path| blk: {
        try ocr.image.detect.ensureParentDir(io, path);
        tmp = try std.Io.Dir.cwd().createFileAtomic(io, path, .{ .replace = true });
        writer = tmp.?.file.writer(io, &storage);
        break :blk &writer.interface;
    } else out;
    if (batch_path) |bp| {
        var batch = Batch{ .a = allocator, .io = io, .nets = model_ptrs, .opts = opts, .model = std.fs.path.basename(model_paths.items[0]), .destination = out_file_path };
        try batch.process(bp, dest);
    } else try readDocument(allocator, io, image_path.?, model_ptrs, opts, all_pages, format, dest, null);
    try dest.flush();
    if (tmp) |*file| {
        try file.file.sync(io);
        try file.replace(io);
    }
}

const ReadOptions = ocr.recognize.Recognizer.ReadOptions;
const Nets = []const *const ocr.model.Network.Network;
const Job = struct {
    line: usize,
    path: ?[]const u8 = null,
    dst: ?[]const u8 = null,
    reason: ?[]const u8 = null,
    result: std.ArrayList(u8) = .empty,
    fn field(obj: std.json.Value, key: []const u8) ![]const u8 {
        if (obj != .object) return error.ExpectedObject;
        const v = obj.object.get(key) orelse return error.MissingPath;
        if (v != .string or v.string.len == 0 or std.mem.indexOfScalar(u8, v.string, 0) != null) return error.InvalidPath;
        return v.string;
    }
    fn parse(job: *Job, a: std.mem.Allocator, line: []const u8, prep: bool) !void {
        const obj = std.json.parseFromSliceLeaky(std.json.Value, a, line, .{ .allocate = .alloc_always }) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return error.InvalidJson,
        };
        job.path = try field(obj, if (prep) "src" else "path");
        if (prep) job.dst = try field(obj, "dst");
    }
};

const Batch = struct {
    a: std.mem.Allocator,
    io: std.Io,
    nets: Nets = &.{},
    opts: ReadOptions = .{},
    model: ?[]const u8 = null,
    destination: ?[]const u8 = null,
    preprocess: ?struct { height: u32, preset: []const u8, suppress: bool } = null,
    jobs: []Job = &.{},
    next: std.atomic.Value(usize) = .init(0),

    fn run(self: *Batch) void {
        while (true) {
            const i = self.next.fetchAdd(1, .monotonic);
            if (i >= self.jobs.len) return;
            const job = &self.jobs[i];
            if (job.reason != null) continue;
            self.execute(job) catch |err| {
                job.reason = @errorName(err);
            };
        }
    }
    fn execute(self: *Batch, job: *Job) !void {
        const path = job.path.?;
        const buf = &job.result;
        const a = self.a;
        if (self.preprocess) |prep| return runPreprocessOneJson(a, self.io, path, job.dst.?, prep.height, prep.preset, prep.suppress, buf);
        const img = try ocr.image.detect.loadGrayFromFile(a, self.io, path);
        defer img.deinit(a);
        const page = try ocr.recognize.Recognizer.recognizeImage(a, self.nets, img, self.opts);
        defer page.deinit(a);
        try buf.print(a, "{{\"ok\":{},\"rejected_sliver\":{},\"segmentation_fallback\":{}", .{ !page.rejected_sliver, page.rejected_sliver, page.segmentation_fallback });
        if (page.rejected_sliver) try buf.appendSlice(a, ",\"reason\":\"sliver\"");
        try buf.appendSlice(a, ",\"path\":");
        try ocr.formats.appendJsonStr(a, buf, path);
        try buf.appendSlice(a, ",\"text\":");
        try ocr.formats.appendJsonStr(a, buf, page.text);
        try buf.appendSlice(a, ",\"raw_text\":");
        try ocr.formats.appendJsonStr(a, buf, page.raw_text);
        try buf.print(a, ",\"confidence\":{d},\"entropy\":{d:.4}}}", .{ page.confidence, page.entropy });
    }
    fn process(self: *Batch, path: []const u8, out: *std.Io.Writer) !void {
        const file = try std.Io.Dir.cwd().openFile(self.io, path, .{});
        defer file.close(self.io);
        const buf = try self.a.alloc(u8, 1024 * 1024);
        defer self.a.free(buf);
        var stream = file.reader(self.io, buf);
        const reader = &stream.interface;
        const workers: usize = if (self.preprocess != null) 1 else if (self.opts.threads == 0) @min(4, std.Thread.getCpuCount() catch 1) else @min(32, self.opts.threads);
        self.opts.threads = 1;
        try out.writeAll("{");
        if (self.model) |name| try out.print("\"model\":{f},", .{std.json.fmt(name, .{})});
        try out.writeAll("\"results\":[");
        try out.flush();
        var line_num: usize = 0;
        var count: usize = 0;
        var pending: [64]Job = undefined;
        while (true) {
            var arena = std.heap.ArenaAllocator.init(self.a);
            defer arena.deinit();
            var n: usize = 0;
            defer for (pending[0..n]) |*job| job.result.deinit(self.a);
            while (n < workers * 2) {
                const raw = reader.takeDelimiter('\n') catch |err| switch (err) {
                    error.ReadFailed => return err,
                    error.StreamTooLong => {
                        _ = reader.discardDelimiterInclusive('\n') catch |e| switch (e) {
                            error.EndOfStream => 0,
                            else => return e,
                        };
                        line_num += 1;
                        pending[n] = .{ .line = line_num, .reason = "RecordTooLong" };
                        n += 1;
                        continue;
                    },
                } orelse break;
                line_num += 1;
                const line = std.mem.trim(u8, raw, " \t\r");
                if (line.len == 0) continue;
                const job = &pending[n];
                job.* = .{ .line = line_num };
                n += 1;
                job.parse(arena.allocator(), line, self.preprocess != null) catch |err| {
                    job.reason = @errorName(err);
                };
                if (self.destination) |dest| if (job.path) |src| {
                    distinct(self.io, src, dest) catch |err| switch (err) {
                        error.FileNotFound => {},
                        else => return err,
                    };
                };
            }
            if (n == 0) break;
            self.jobs = pending[0..n];
            self.next.store(0, .monotonic);
            var threads: [31]std.Thread = undefined;
            var spawned: usize = 0;
            while (spawned + 1 < @min(n, workers)) : (spawned += 1) {
                threads[spawned] = std.Thread.spawn(.{}, run, .{self}) catch break;
            }
            self.run();
            for (threads[0..spawned]) |t| t.join();
            for (self.jobs) |job| {
                if (count > 0) try out.writeAll(",");
                try out.print("{{\"index\":{d},\"line\":{d},", .{ count, job.line });
                if (job.reason) |reason| {
                    if (job.path) |p| try out.print("\"path\":{f},", .{std.json.fmt(p, .{})});
                    try out.print("\"ok\":false,\"reason\":{f}}}", .{std.json.fmt(reason, .{})});
                } else try out.writeAll(job.result.items[1..]);
                count += 1;
            }
            try out.flush();
        }
        try out.print("],\"processed\":{d}}}\n", .{count});
    }
};

fn readDocument(a: std.mem.Allocator, io: std.Io, path: []const u8, nets: Nets, opts: ReadOptions, all_pages: bool, format: ocr.formats.Format, out: *std.Io.Writer, template: ?[]const u8) !void {
    const raw = if (equal(path, "-")) try readAllStdin(a, io) else try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(256 * 1024 * 1024));
    defer a.free(raw);
    const name = if (equal(path, "-")) "stdin" else path;
    if (all_pages and ocr.image.detect.detectFormat(raw) == .tiff) {
        var it = try ocr.image.tiff.PageIterator.init(a, raw);
        defer it.deinit();
        var doc = ocr.formats.DocumentWriter{ .out = out, .format = format, .name = name };
        while (try it.next(a)) |img| {
            defer img.deinit(a);
            const page = try ocr.recognize.Recognizer.recognizeImage(a, nets, img, opts);
            defer page.deinit(a);
            if (template) |tpl| try writePageFile(a, io, tpl, name, page, doc.count + 1) else try doc.append(a, page, it.next_offset == 0);
            if (template != null) doc.count += 1;
        }
        return;
    }
    const img = try ocr.image.detect.loadGrayFromBytes(a, raw);
    defer img.deinit(a);
    const page = try ocr.recognize.Recognizer.recognizeImage(a, nets, img, opts);
    defer page.deinit(a);
    if (template) |tpl| return writePageFile(a, io, tpl, name, page, 1);
    const rendered = try ocr.formats.render(a, page, name, format);
    defer a.free(rendered);
    try out.print("{s}\n", .{rendered});
}

fn writePageFile(a: std.mem.Allocator, io: std.Io, tpl: []const u8, name: []const u8, page: ocr.recognize.Recognizer.PageReading, n: usize) !void {
    var buf: [24]u8 = undefined;
    const path = try std.mem.replaceOwned(u8, a, tpl, "{page}", try std.fmt.bufPrint(&buf, "{d}", .{n}));
    defer a.free(path);
    try distinct(io, name, path);
    const xml = try ocr.formats.renderPageXml(a, page, name);
    defer a.free(xml);
    try ocr.image.detect.ensureParentDir(io, path);
    try ocr.image.detect.atomicWrite(io, path, xml);
}

fn cmdSegment(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8, out: anytype) !void {
    var img_path: ?[]const u8 = null;
    var mode: ocr.segment.types.PageSegMode = .auto;
    var auto_deskew = false;
    var seg_path: ?[]const u8 = null;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--mode") and i + 1 < args.len) {
            i += 1;
            mode = try parseMode(args[i]);
        } else if (equal(args[i], "--seg-model")) {
            seg_path = try value(args, &i);
        } else if (std.mem.eql(u8, args[i], "--deskew")) {
            auto_deskew = true;
        } else if (std.mem.eql(u8, args[i], "-") or !std.mem.startsWith(u8, args[i], "-")) {
            if (img_path != null) return error.MultipleInputs;
            img_path = args[i];
        } else return error.InvalidArgument;
    }
    if (img_path == null) {
        std.debug.print("Usage: ocr segment (<image> | -) [--mode auto|block|column|sparse] [--deskew]\n", .{});
        std.process.exit(2);
    }
    const img = try loadImagePathOrStdin(allocator, io, img_path.?);
    defer img.deinit(allocator);
    const seg = if (seg_path) |path| blk: {
        const aligned = try ocr.segment.pageseg.prepareDeskew(allocator, img, auto_deskew);
        defer aligned.deinit(allocator);
        var net = try ocr.model.hub.loadFromFile(allocator, io, path);
        defer net.deinit(allocator);
        const result = try ocr.segment.blla.segmentWithModel(allocator, &net, aligned.image, 0.3);
        for (result.lines) |*line| line.bbox = aligned.sourceBox(line.bbox);
        break :blk result;
    } else try ocr.segment.pageseg.segment(allocator, img, .{ .mode = mode, .auto_deskew = auto_deskew });
    defer seg.deinit(allocator);
    try out.print("{{\"width\":{d},\"height\":{d},\"segmentation_fallback\":{},\"lines\":[", .{ seg.width, seg.height, seg.neural_fallback });
    for (seg.lines, 0..) |l, idx| {
        if (idx > 0) try out.writeAll(",");
        try out.print("{{\"id\":{d},\"bbox\":[{d},{d},{d},{d}]}}", .{ l.id, l.bbox.x, l.bbox.y, l.bbox.w, l.bbox.h });
    }
    try out.writeAll("]}\n");
}

fn cmdTrain(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8, out: anytype) !void {
    var train_manifest: ?[]const u8 = null;
    var eval_manifest: ?[]const u8 = null;
    var cfg = ocr.train.Trainer.TrainConfig{};
    var manifest_opts = ocr.train.Trainer.ManifestOptions{ .lazy = true };

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if ((std.mem.eql(u8, arg, "-t") or std.mem.eql(u8, arg, "--train")) and i + 1 < args.len) {
            i += 1;
            train_manifest = args[i];
        } else if ((std.mem.eql(u8, arg, "-e") or std.mem.eql(u8, arg, "--eval")) and i + 1 < args.len) {
            i += 1;
            eval_manifest = args[i];
        } else if ((std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) and i + 1 < args.len) {
            i += 1;
            cfg.output_prefix = args[i];
        } else if ((std.mem.eql(u8, arg, "--base") or std.mem.eql(u8, arg, "-i")) and i + 1 < args.len) {
            i += 1;
            cfg.base_model_path = args[i];
        } else if (std.mem.eql(u8, arg, "--resize") and i + 1 < args.len) {
            i += 1;
            if (std.mem.eql(u8, args[i], "both")) cfg.resize_mode = .both else if (std.mem.eql(u8, args[i], "new")) cfg.resize_mode = .new else if (equal(args[i], "union")) cfg.resize_mode = .@"union" else return error.InvalidResize;
        } else if (std.mem.eql(u8, arg, "--freeze-backbone") and i + 1 < args.len) {
            i += 1;
            cfg.freeze_backbone_steps = try std.fmt.parseInt(usize, args[i], 10);
        } else if ((std.mem.eql(u8, arg, "--epochs") or std.mem.eql(u8, arg, "-N")) and i + 1 < args.len) {
            i += 1;
            cfg.epochs = try std.fmt.parseInt(usize, args[i], 10);
        } else if ((std.mem.eql(u8, arg, "--batch-size") or std.mem.eql(u8, arg, "-B")) and i + 1 < args.len) {
            i += 1;
            cfg.batch_size = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--grad-accum") and i + 1 < args.len) {
            i += 1;
            cfg.grad_accum = try std.fmt.parseInt(usize, args[i], 10);
        } else if ((std.mem.eql(u8, arg, "--lrate") or std.mem.eql(u8, arg, "-r")) and i + 1 < args.len) {
            i += 1;
            cfg.lrate = try std.fmt.parseFloat(f32, args[i]);
        } else if ((std.mem.eql(u8, arg, "--weight-decay") or std.mem.eql(u8, arg, "-w")) and i + 1 < args.len) {
            i += 1;
            cfg.weight_decay = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--warmup") and i + 1 < args.len) {
            i += 1;
            cfg.warmup_steps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--schedule") and i + 1 < args.len) {
            i += 1;
            cfg.schedule = if (std.mem.eql(u8, args[i], "constant")) .constant else if (equal(args[i], "cosine")) .cosine else return error.InvalidSchedule;
        } else if (std.mem.eql(u8, arg, "--ema") and i + 1 < args.len) {
            i += 1;
            cfg.ema_decay = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--lag") and i + 1 < args.len) {
            i += 1;
            cfg.lag = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--spec") and i + 1 < args.len) {
            i += 1;
            cfg.vgsl_spec = args[i];
        } else if (std.mem.eql(u8, arg, "--augment")) {
            cfg.augment = true;
        } else if (std.mem.eql(u8, arg, "--threads") and i + 1 < args.len) {
            i += 1;
            cfg.threads = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--manifest-relative")) {
            manifest_opts.relative_to_manifest = true;
        } else return error.InvalidArgument;
    }

    if (train_manifest == null or cfg.output_prefix == null or cfg.output_prefix.?.len == 0) {
        std.debug.print("Usage: ocr train -t <training.lst> [-e <evaluation.lst>] -o <output_prefix> [--base <model>] [--epochs 20] [--augment]\n", .{});
        std.process.exit(2);
    }

    try cfg.validate(io);
    const checkpoint = try std.fmt.allocPrint(allocator, "{s}_best.safetensors", .{cfg.output_prefix.?});
    defer allocator.free(checkpoint);
    try distinct(io, train_manifest.?, checkpoint);
    if (eval_manifest) |path| try distinct(io, path, checkpoint);
    if (cfg.base_model_path) |path| try distinct(io, path, checkpoint);
    try ocr.image.detect.ensureParentDir(io, checkpoint);
    if (std.Io.Dir.cwd().statFile(io, checkpoint, .{})) |stat| {
        if (stat.kind != .file) return error.InvalidCheckpoint;
    } else |err| if (err != error.FileNotFound) return err;
    var probe = try std.Io.Dir.cwd().createFileAtomic(io, checkpoint, .{ .replace = true });
    probe.deinit(io);
    try out.print("Best checkpoint {s}\n", .{checkpoint});
    const train_samples = try ocr.train.Trainer.loadManifest(allocator, io, train_manifest.?, manifest_opts);
    defer {
        for (train_samples) |s| s.deinit(allocator);
        allocator.free(train_samples);
    }
    const val_samples = if (eval_manifest) |em| try ocr.train.Trainer.loadManifest(allocator, io, em, manifest_opts) else try allocator.alloc(ocr.train.Trainer.Sample, 0);
    defer {
        for (val_samples) |s| s.deinit(allocator);
        allocator.free(val_samples);
    }

    try ocr.train.Trainer.checkManifestSplit(allocator, train_samples, val_samples);
    try out.print("zig-ocr train: {d} train pairs, {d} eval pairs, {d} epochs\n", .{ train_samples.len, val_samples.len, cfg.epochs });
    try out.flush();

    var res = try ocr.train.Trainer.train(allocator, io, train_samples, val_samples, cfg);
    defer res.deinit(allocator);

    try out.print("done: best_cer={d:.2}% at epoch {d}", .{ res.best_cer * 100.0, res.best_epoch });
    if (res.best_model_path) |p| try out.print(" ({s})", .{p});
    try out.writeAll("\n");
}

fn cmdEval(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8, out: anytype) !void {
    var model_paths: std.ArrayList([]const u8) = .empty;
    defer model_paths.deinit(allocator);
    var eval_manifest: ?[]const u8 = null;
    var common = Common{};
    var manifest_opts = ocr.train.Trainer.ManifestOptions{ .lazy = true };

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if ((std.mem.eql(u8, arg, "-m") or std.mem.eql(u8, arg, "--model")) and i + 1 < args.len) {
            try model_paths.append(allocator, try value(args, &i));
        } else if ((std.mem.eql(u8, arg, "-e") or std.mem.eql(u8, arg, "--eval")) and i + 1 < args.len) {
            i += 1;
            eval_manifest = args[i];
        } else if (equal(arg, "--manifest-relative")) manifest_opts.relative_to_manifest = true else if (!try common.consume(args, &i)) return error.InvalidArgument;
    }
    var read_opts = common.opts;
    if (model_paths.items.len == 0 or eval_manifest == null) {
        std.debug.print("Usage: ocr eval -m <model> [-m <model2>] -e <evaluation.lst> [--preprocess card-strip] [--clean-form-name] [--lexicon <words.txt>] [--beam-width 5] [--int8]\n", .{});
        std.process.exit(2);
    }

    var nets = try allocator.alloc(ocr.model.Network.Network, model_paths.items.len);
    var loaded: usize = 0;
    defer {
        for (0..loaded) |k| nets[k].deinit(allocator);
        allocator.free(nets);
    }
    for (model_paths.items, 0..) |mp, idx| {
        nets[idx] = try ocr.model.hub.loadFromFile(allocator, io, mp);
        loaded += 1;
        if (common.int8) {
            try nets[idx].quantizeInt8(allocator);
            nets[idx].dropRedundantFp32Weights(allocator);
        }
    }
    const ptrs = try allocator.alloc(*const ocr.model.Network.Network, nets.len);
    defer allocator.free(ptrs);
    for (nets, 0..) |*n, idx| ptrs[idx] = n;

    var lex_opt: ?ocr.recognize.ctc.Lexicon = null;
    defer if (lex_opt) |*l| l.deinit(allocator);
    if (common.lexicon) |lp| {
        const lbytes = try std.Io.Dir.cwd().readFileAlloc(io, lp, allocator, .limited(32 * 1024 * 1024));
        defer allocator.free(lbytes);
        lex_opt = try ocr.recognize.ctc.Lexicon.loadFromText(allocator, lbytes);
        read_opts.lexicon = &lex_opt.?;
    }

    const samples = try ocr.train.Trainer.loadManifest(allocator, io, eval_manifest.?, manifest_opts);
    defer {
        for (samples) |s| s.deinit(allocator);
        allocator.free(samples);
    }

    const t0 = std.Io.Clock.awake.now(io);
    const summary = try ocr.train.Trainer.evaluateModelsWithOptions(allocator, ptrs, samples, read_opts);
    const elapsed_ns: u64 = @intCast(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds());
    const avg_ms = if (samples.len > 0) @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(samples.len)) / 1_000_000.0 else 0.0;

    try out.print("{{\"total\":{d},\"cer\":{d:.4},\"wer\":{d:.4},\"exact\":{d:.4},\"case_insensitive\":{d:.4},\"avg_ms\":{d:.2},\"lines_per_sec\":{d:.1}}}\n", .{
        summary.total,
        summary.cer,
        summary.wer,
        summary.exact_match_rate,
        summary.case_insensitive_rate,
        avg_ms,
        if (avg_ms > 0.001) 1000.0 / avg_ms else 0.0,
    });
}

fn cmdModels(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8, out: anytype) !void {
    if (args.len < 1) {
        std.debug.print("Usage:\n  ocr models list [dir] [--json]\n  ocr models inspect <model>\n  ocr models convert <in> <out.safetensors> [--fp16|--int8|--fp32]\n  ocr models quantize <in> <out.safetensors>\n  ocr models get <deu|deu_latf|url...> [-o <dir>] [--sha256 HEX]\n", .{});
        std.process.exit(2);
    }
    const sub = args[0];
    if (std.mem.eql(u8, sub, "list")) {
        var dir_path: []const u8 = "storage/ocr/models";
        var as_json = false;
        for (args[1..]) |a| {
            if (std.mem.eql(u8, a, "--json")) as_json = true else if (!std.mem.startsWith(u8, a, "-")) dir_path = a;
        }
        var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch |err| {
            std.debug.print("error: cannot open directory '{s}' ({s})\n", .{ dir_path, @errorName(err) });
            std.process.exit(1);
        };
        defer dir.close(io);

        var names: std.ArrayList([]u8) = .empty;
        defer {
            for (names.items) |n| allocator.free(n);
            names.deinit(allocator);
        }
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind != .file) continue;
            if (std.mem.endsWith(u8, entry.name, ".safetensors") or
                std.mem.endsWith(u8, entry.name, ".mlmodel") or
                std.mem.endsWith(u8, entry.name, ".traineddata"))
            {
                try names.append(allocator, try allocator.dupe(u8, entry.name));
            }
        }
        std.mem.sort([]u8, names.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lt);

        if (as_json) {
            try out.writeAll("[");
        } else {
            try out.print("{s:<28} {s:>9} {s:>9} {s:<12} {s:<8} {s:>10} {s:>7}\n", .{ "MODEL", "DISK", "RAM", "FORMAT", "DTYPE", "PARAMS", "CLASSES" });
        }
        var first = true;
        for (names.items) |name| {
            const full = try std.fs.path.join(allocator, &.{ dir_path, name });
            defer allocator.free(full);
            const raw = std.Io.Dir.cwd().readFileAlloc(io, full, allocator, .limited(ocr.model.safetensors.max_model_bytes)) catch continue;
            defer allocator.free(raw);
            const fmt = ocr.model.hub.detectFormat(raw, name);
            var net = ocr.model.hub.loadFromBytes(allocator, raw, name) catch continue;
            defer net.deinit(allocator);
            const dtype_s = if (net.isQuantized()) "int8" else "fp32/16";
            const ram = net.memoryBytes();
            if (as_json) {
                if (!first) try out.writeAll(",");
                first = false;
                var jb: std.ArrayList(u8) = .empty;
                defer jb.deinit(allocator);
                try jb.appendSlice(allocator, "{\"name\":");
                try ocr.formats.appendJsonStr(allocator, &jb, name);
                try jb.appendSlice(allocator, ",\"path\":");
                try ocr.formats.appendJsonStr(allocator, &jb, full);
                try jb.print(allocator, ",\"bytes\":{d},\"ram_bytes\":{d},\"format\":\"{s}\",\"quantized\":{s},\"params\":{d},\"classes\":{d}}}", .{
                    raw.len, ram, @tagName(fmt), if (net.isQuantized()) "true" else "false", net.paramCount(), net.codec.numClasses(),
                });
                try out.writeAll(jb.items);
            } else {
                var disk_buf: [24]u8 = undefined;
                var ram_buf: [24]u8 = undefined;
                const disk_kb = @as(f64, @floatFromInt(raw.len)) / 1024.0;
                const ram_kb = @as(f64, @floatFromInt(ram)) / 1024.0;
                const disk_s = if (disk_kb >= 1024.0)
                    std.fmt.bufPrint(&disk_buf, "{d:.1} MB", .{disk_kb / 1024.0}) catch "?"
                else
                    std.fmt.bufPrint(&disk_buf, "{d:.0} KB", .{disk_kb}) catch "?";
                const ram_s = if (ram_kb >= 1024.0)
                    std.fmt.bufPrint(&ram_buf, "{d:.1} MB", .{ram_kb / 1024.0}) catch "?"
                else
                    std.fmt.bufPrint(&ram_buf, "{d:.0} KB", .{ram_kb}) catch "?";
                try out.print("{s:<28} {s:>9} {s:>9} {s:<12} {s:<8} {d:>10} {d:>7}\n", .{ name, disk_s, ram_s, @tagName(fmt), dtype_s, net.paramCount(), net.codec.numClasses() });
            }
        }
        if (as_json) try out.writeAll("]\n");
    } else if (std.mem.eql(u8, sub, "inspect") and args.len >= 2) {
        var net = try ocr.model.hub.loadFromFile(allocator, io, args[1]);
        defer net.deinit(allocator);
        const ram_mb = @as(f64, @floatFromInt(net.memoryBytes())) / (1024.0 * 1024.0);
        try out.print("file:       {s}\nvgsl:       {s}\nlayers:     {d}\nparams:     {d}\nram:        {d:.2} MB ({d} bytes)\nclasses:    {d}\nquantized:  {s}\nseg_type:   {s}\nnorm_mode:  {s}\n", .{
            args[1],
            net.vgsl_spec,
            net.layers.len,
            net.paramCount(),
            ram_mb,
            net.memoryBytes(),
            net.codec.numClasses(),
            if (net.isQuantized()) "int8" else "fp32/fp16",
            @tagName(net.seg_type),
            @tagName(net.norm_mode),
        });
    } else if ((std.mem.eql(u8, sub, "convert") or std.mem.eql(u8, sub, "quantize")) and args.len >= 3) {
        var dtype: ocr.model.safetensors.SaveDtype = if (std.mem.eql(u8, sub, "quantize")) .int8 else .fp32;
        for (args[3..]) |a| {
            if (std.mem.eql(u8, a, "--fp16")) dtype = .fp16 else if (std.mem.eql(u8, a, "--int8")) dtype = .int8 else if (std.mem.eql(u8, a, "--fp32")) dtype = .fp32;
        }
        var net = try ocr.model.hub.loadFromFile(allocator, io, args[1]);
        defer net.deinit(allocator);
        try ocr.model.hub.saveSafetensorsWithDtypeToFile(allocator, io, args[2], net, dtype);
        try out.print("converted {s} -> {s} ({s}, {d} params)\n", .{ args[1], args[2], @tagName(dtype), net.paramCount() });
    } else if (std.mem.eql(u8, sub, "get")) {
        var digest: ?[]const u8 = null;
        var dest_dir: []const u8 = "storage/ocr/models";
        var specs: std.ArrayList([]const u8) = .empty;
        defer specs.deinit(allocator);
        var i: usize = 1;
        while (i < args.len) : (i += 1) {
            if ((std.mem.eql(u8, args[i], "-o") or std.mem.eql(u8, args[i], "--out")) and i + 1 < args.len) {
                i += 1;
                dest_dir = args[i];
            } else if (equal(args[i], "--sha256")) {
                digest = try value(args, &i);
            } else if (std.mem.startsWith(u8, args[i], "-")) return error.InvalidArgument else {
                try specs.append(allocator, args[i]);
            }
        }
        if (specs.items.len == 0 or (digest != null and specs.items.len != 1)) return error.InvalidArgument;
        for (specs.items) |sp| {
            const dl = try ocr.model.hub.downloadVerified(allocator, io, sp, dest_dir, digest);
            defer allocator.free(dl.path);
            try out.print("downloaded {s} ({d} bytes, sha256 {s})\n", .{ dl.path, dl.bytes, &dl.sha256 });
        }
    } else {
        std.debug.print("error: unknown models subcommand '{s}'\n", .{sub});
        std.process.exit(2);
    }
}

fn cmdBench(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8, out: anytype) !void {
    var model_path: ?[]const u8 = null;
    var image_path: ?[]const u8 = null;
    var iters: usize = 20;
    var use_int8 = false;
    var preprocess: ocr.recognize.Recognizer.PreprocessPreset = .none;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if ((std.mem.eql(u8, args[i], "-m") or std.mem.eql(u8, args[i], "--model")) and i + 1 < args.len) {
            i += 1;
            model_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--iters") and i + 1 < args.len) {
            i += 1;
            iters = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--int8")) {
            use_int8 = true;
        } else if (std.mem.eql(u8, args[i], "--preprocess")) {
            preprocess = .card_strip;
        } else if (!std.mem.startsWith(u8, args[i], "-")) {
            image_path = args[i];
        }
    }
    if (model_path == null or image_path == null) {
        std.debug.print("Usage: ocr bench <image> -m <model> [--iters 20] [--int8] [--preprocess]\n", .{});
        std.process.exit(2);
    }
    var net = try ocr.model.hub.loadFromFile(allocator, io, model_path.?);
    defer net.deinit(allocator);
    if (use_int8) {
        try net.quantizeInt8(allocator);
        net.dropRedundantFp32Weights(allocator);
    }
    const img = try ocr.image.detect.loadGrayFromFile(allocator, io, image_path.?);
    defer img.deinit(allocator);

    const ptrs = [_]*const ocr.model.Network.Network{&net};
    const read_opts = ocr.recognize.Recognizer.ReadOptions{ .mode = .line, .preprocess = preprocess };
    // Warmup
    const warm = try ocr.recognize.Recognizer.recognizeImage(allocator, &ptrs, img, read_opts);
    defer warm.deinit(allocator);

    const n_iters = @max(1, iters);
    const samples_ms = try allocator.alloc(f64, n_iters);
    defer allocator.free(samples_ms);
    var total_ms: f64 = 0.0;
    for (0..n_iters) |k| {
        const t0 = std.Io.Clock.awake.now(io);
        const r = try ocr.recognize.Recognizer.recognizeImage(allocator, &ptrs, img, read_opts);
        r.deinit(allocator);
        const ns: u64 = @intCast(@max(0, t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds()));
        const ms = @as(f64, @floatFromInt(ns)) / 1_000_000.0;
        samples_ms[k] = ms;
        total_ms += ms;
    }
    std.mem.sort(f64, samples_ms, {}, std.sort.asc(f64));
    const avg_ms = total_ms / @as(f64, @floatFromInt(n_iters));
    const p50_ms = samples_ms[n_iters / 2];
    const p95_ms = samples_ms[@min(n_iters - 1, (n_iters * 95) / 100)];
    const ram_mb = @as(f64, @floatFromInt(net.memoryBytes())) / (1024.0 * 1024.0);
    try out.print("bench: {d} iters ({s}, ram={d:.2} MB, detected={s}, kernel={s}, fma={}, accelerate={}) | avg {d:.2} ms (p50 {d:.2} ms, p95 {d:.2} ms | {d:.1} lines/s) | text=\"{s}\" (conf={d})\n", .{
        n_iters,
        if (net.isQuantized()) "int8" else "fp32",
        ram_mb,
        @tagName(ocr.cpu.detect()),
        ocr.cpu.compiled,
        ocr.cpu.fma,
        ocr.cpu.accelerate,
        avg_ms,
        p50_ms,
        p95_ms,
        1000.0 / @max(0.001, avg_ms),
        warm.text,
        warm.confidence,
    });
}

test "parseMode maps Tesseract PSM and named modes" {
    try std.testing.expectEqual(ocr.segment.types.PageSegMode.line, try parseMode("7"));
    try std.testing.expectEqual(ocr.segment.types.PageSegMode.column, try parseMode("4"));
    try std.testing.expectEqual(ocr.segment.types.PageSegMode.block, try parseMode("6"));
    try std.testing.expectEqual(ocr.segment.types.PageSegMode.sparse, try parseMode("11"));
    try std.testing.expectEqual(ocr.segment.types.PageSegMode.multi, try parseMode("multi"));
}

test "common parsing preserves explicit greedy and rejects unknown modes" {
    for ([_][]const []const u8{ &.{ "--beam-width", "1", "--lexicon", "words" }, &.{ "--lexicon", "words", "--beam-width", "1" } }) |args| {
        var opts = Common{};
        var i: usize = 0;
        while (i < args.len) : (i += 1) try std.testing.expect(try opts.consume(args, &i));
        try std.testing.expectEqual(1, opts.opts.beam_width);
    }
    try std.testing.expectError(error.InvalidMode, parseMode("typo"));
}
