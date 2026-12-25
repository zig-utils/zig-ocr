//! `ocr` CLI — standalone zero-dependency OCR & HTR binary replacing Kraken, Ketos, and Tesseract.
const std = @import("std");
const ocr = @import("ocr");

pub fn main(init: std.process.Init) !void {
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
        try out.print("ocr (zig-ocr) {f} (cpu: {s})\n", .{ ocr.version, @tagName(ocr.cpu.detect()) });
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
        \\  preprocess  Clean archival card strips (or nlbin/sauvola) on one image or --batch JSONL
        \\  segment     Segment page layout into text lines (classical pageseg or neural blla)
        \\  train       Train or fine-tune a CRNN+CTC handwriting/print model (replaces ketos train)
        \\  eval        Evaluate CER, WER, and exact match on an evaluation manifest
        \\  models      Inspect, convert, quantize (--fp16/--int8), or download models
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
            i += 1;
            batch_path = args[i];
        } else if (std.mem.eql(u8, arg, "--height") and i + 1 < args.len) {
            i += 1;
            target_height = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--preset") and i + 1 < args.len) {
            i += 1;
            preset = args[i];
        } else if (std.mem.eql(u8, arg, "--no-suppress-dots")) {
            suppress_dots = false;
        } else if (src_path == null) {
            src_path = arg;
        } else if (dst_path == null) {
            dst_path = arg;
        }
    }

    if (batch_path) |bp| {
        const content = try std.Io.Dir.cwd().readFileAlloc(io, bp, allocator, .limited(64 * 1024 * 1024));
        defer allocator.free(content);

        var count: usize = 0;
        var results_json: std.ArrayList(u8) = .empty;
        defer results_json.deinit(allocator);
        try results_json.append(allocator, '[');

        var lines = std.mem.splitScalar(u8, content, '\n');
        while (lines.next()) |raw| {
            const line = std.mem.trim(u8, raw, " \t\r");
            if (line.len == 0) continue;
            const parsed = std.json.parseFromSlice(std.json.Value, allocator, line, .{}) catch continue;
            defer parsed.deinit();
            if (parsed.value != .object) continue;
            const s = (parsed.value.object.get("src") orelse continue).string;
            const d = (parsed.value.object.get("dst") orelse continue).string;

            if (count > 0) try results_json.append(allocator, ',');
            try runPreprocessOneJson(allocator, io, s, d, target_height, preset, suppress_dots, &results_json);
            count += 1;
        }
        try results_json.append(allocator, ']');
        try out.print("{{\"processed\":{d},\"results\":{s}}}\n", .{ count, results_json.items });
        return;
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

fn parseMode(s: []const u8) ocr.segment.types.PageSegMode {
    if (std.ascii.eqlIgnoreCase(s, "line") or std.mem.eql(u8, s, "7")) return .line;
    if (std.ascii.eqlIgnoreCase(s, "column") or std.mem.eql(u8, s, "4")) return .column;
    if (std.ascii.eqlIgnoreCase(s, "block") or std.mem.eql(u8, s, "6")) return .block;
    if (std.ascii.eqlIgnoreCase(s, "sparse") or std.mem.eql(u8, s, "11")) return .sparse;
    if (std.ascii.eqlIgnoreCase(s, "multi")) return .multi;
    return .auto;
}

fn cmdRead(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8, out: anytype) !void {
    var model_paths: std.ArrayList([]const u8) = .empty;
    defer model_paths.deinit(allocator);
    var batch_path: ?[]const u8 = null;
    var image_path: ?[]const u8 = null;
    var lexicon_path: ?[]const u8 = null;
    var format: ocr.formats.Format = .json;
    var opts = ocr.recognize.Recognizer.ReadOptions{ .mode = .line };

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if ((std.mem.eql(u8, arg, "-m") or std.mem.eql(u8, arg, "--model")) and i + 1 < args.len) {
            i += 1;
            try model_paths.append(allocator, args[i]);
        } else if (std.mem.eql(u8, arg, "--batch") and i + 1 < args.len) {
            i += 1;
            batch_path = args[i];
        } else if (std.mem.eql(u8, arg, "--mode") and i + 1 < args.len) {
            i += 1;
            opts.mode = parseMode(args[i]);
        } else if (std.mem.eql(u8, arg, "--preprocess")) {
            if (i + 1 < args.len and !std.mem.startsWith(u8, args[i + 1], "-") and
                (std.mem.eql(u8, args[i + 1], "card-strip") or std.mem.eql(u8, args[i + 1], "nlbin") or std.mem.eql(u8, args[i + 1], "sauvola") or std.mem.eql(u8, args[i + 1], "none")))
            {
                i += 1;
                if (std.mem.eql(u8, args[i], "card-strip")) opts.preprocess = .card_strip else if (std.mem.eql(u8, args[i], "nlbin")) opts.preprocess = .nlbin else if (std.mem.eql(u8, args[i], "sauvola")) opts.preprocess = .sauvola else opts.preprocess = .none;
            } else {
                opts.preprocess = .card_strip;
            }
        } else if (std.mem.eql(u8, arg, "--clean-name")) {
            opts.clean_form_name = true;
        } else if (std.mem.eql(u8, arg, "--beam-width") and i + 1 < args.len) {
            i += 1;
            opts.beam_width = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--height") and i + 1 < args.len) {
            i += 1;
            opts.target_height = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--lexicon") and i + 1 < args.len) {
            i += 1;
            lexicon_path = args[i];
        } else if (std.mem.eql(u8, arg, "--lexicon-weight") and i + 1 < args.len) {
            i += 1;
            opts.lexicon_weight = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--threads") and i + 1 < args.len) {
            i += 1;
            opts.threads = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--deskew")) {
            opts.auto_deskew = true;
        } else if (std.mem.eql(u8, arg, "--tta")) {
            opts.tta = true;
        } else if (std.mem.eql(u8, arg, "--int8")) {
            // Quantize loaded models in-memory to per-row INT8 for faster inference
            opts.target_height = opts.target_height; // marker handled below
        } else if ((std.mem.eql(u8, arg, "-f") or std.mem.eql(u8, arg, "--format")) and i + 1 < args.len) {
            i += 1;
            format = ocr.formats.Format.parse(args[i]) orelse .json;
        } else if (!std.mem.startsWith(u8, arg, "-")) {
            image_path = arg;
        }
    }

    if (model_paths.items.len == 0 or (image_path == null and batch_path == null)) {
        std.debug.print("Usage: ocr read (<image> | --batch jobs.jsonl) -m <model> [--mode line|column|block|sparse|multi] [--preprocess] [--clean-name] [--beam-width N] [--format text|json|tsv|hocr|alto|pagexml]\n", .{});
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
    const quantize_runtime = blk: {
        for (args) |a| if (std.mem.eql(u8, a, "--int8")) break :blk true;
        break :blk false;
    };
    const out_file_path: ?[]const u8 = blk: {
        var ai: usize = 0;
        while (ai + 1 < args.len) : (ai += 1) {
            if (std.mem.eql(u8, args[ai], "-o") or std.mem.eql(u8, args[ai], "--output")) break :blk args[ai + 1];
        }
        break :blk null;
    };
    const all_pages = blk: {
        for (args) |a| if (std.mem.eql(u8, a, "--all-pages")) break :blk true;
        break :blk false;
    };

    for (model_paths.items, 0..) |mp, idx| {
        loaded_models[idx] = try ocr.model.hub.loadFromFile(allocator, io, mp);
        if (quantize_runtime) try loaded_models[idx].quantizeInt8(allocator);
        loaded_count += 1;
        model_ptrs[idx] = &loaded_models[idx];
    }

    var lexicon: ?ocr.recognize.ctc.Lexicon = null;
    defer if (lexicon) |*l| l.deinit(allocator);
    if (lexicon_path) |lp| {
        const ltxt = try std.Io.Dir.cwd().readFileAlloc(io, lp, allocator, .limited(32 * 1024 * 1024));
        defer allocator.free(ltxt);
        lexicon = try ocr.recognize.ctc.Lexicon.loadFromText(allocator, ltxt);
        opts.lexicon = &lexicon.?;
    }

    if (batch_path) |bp| {
        const content = try std.Io.Dir.cwd().readFileAlloc(io, bp, allocator, .limited(64 * 1024 * 1024));
        defer allocator.free(content);

        var results: std.ArrayList(u8) = .empty;
        defer results.deinit(allocator);
        try results.appendSlice(allocator, "{\"model\":");
        try ocr.formats.appendJsonStr(allocator, &results, std.fs.path.basename(model_paths.items[0]));
        try results.appendSlice(allocator, ",\"results\":[");

        var first = true;
        var lines = std.mem.splitScalar(u8, content, '\n');
        while (lines.next()) |raw| {
            const line = std.mem.trim(u8, raw, " \t\r");
            if (line.len == 0) continue;
            const parsed = std.json.parseFromSlice(std.json.Value, allocator, line, .{}) catch continue;
            defer parsed.deinit();
            if (parsed.value != .object) continue;
            const p_val = parsed.value.object.get("path") orelse continue;
            if (p_val != .string) continue;

            if (!first) try results.append(allocator, ',');
            first = false;

            const img = ocr.image.detect.loadGrayFromFile(allocator, io, p_val.string) catch {
                try results.appendSlice(allocator, "{\"ok\":false,\"reason\":\"load_failed\",\"path\":");
                try ocr.formats.appendJsonStr(allocator, &results, p_val.string);
                try results.append(allocator, '}');
                continue;
            };
            defer img.deinit(allocator);

            const page = try ocr.recognize.Recognizer.recognizeImage(allocator, model_ptrs, img, opts);
            defer page.deinit(allocator);

            try results.appendSlice(allocator, "{\"ok\":");
            try results.appendSlice(allocator, if (page.rejected_sliver) "false,\"reason\":\"sliver\"" else "true");
            try results.appendSlice(allocator, ",\"path\":");
            try ocr.formats.appendJsonStr(allocator, &results, p_val.string);
            try results.appendSlice(allocator, ",\"text\":");
            try ocr.formats.appendJsonStr(allocator, &results, page.text);
            try results.appendSlice(allocator, ",\"raw_text\":");
            try ocr.formats.appendJsonStr(allocator, &results, page.raw_text);
            try results.print(allocator, ",\"confidence\":{d},\"entropy\":{d:.4}}}", .{ page.confidence, page.entropy });
        }
        try results.appendSlice(allocator, "]}\n");
        try out.writeAll(results.items);
        return;
    }

    if (all_pages) {
        const raw_bytes = try std.Io.Dir.cwd().readFileAlloc(io, image_path.?, allocator, .limited(256 * 1024 * 1024));
        defer allocator.free(raw_bytes);
        if (ocr.image.detect.detectFormat(raw_bytes) == .tiff) {
            const npages = try ocr.image.tiff.pageCount(raw_bytes);
            var combined: std.ArrayList(u8) = .empty;
            defer combined.deinit(allocator);
            for (0..npages) |pi| {
                const pimg = try ocr.image.tiff.decodeGrayPage(allocator, raw_bytes, pi);
                defer pimg.deinit(allocator);
                const page = try ocr.recognize.Recognizer.recognizeImage(allocator, model_ptrs, pimg, opts);
                defer page.deinit(allocator);
                const rendered = try ocr.formats.render(allocator, page, image_path.?, format);
                defer allocator.free(rendered);
                if (pi > 0) try combined.append(allocator, '\n');
                try combined.appendSlice(allocator, rendered);
            }
            if (out_file_path) |ofp| {
                try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = ofp, .data = combined.items });
            } else {
                try out.print("{s}\n", .{combined.items});
            }
            return;
        }
    }

    const img = try ocr.image.detect.loadGrayFromFile(allocator, io, image_path.?);
    defer img.deinit(allocator);
    const page = try ocr.recognize.Recognizer.recognizeImage(allocator, model_ptrs, img, opts);
    defer page.deinit(allocator);
    const rendered = try ocr.formats.render(allocator, page, image_path.?, format);
    defer allocator.free(rendered);
    if (out_file_path) |ofp| {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = ofp, .data = rendered });
    } else {
        try out.print("{s}\n", .{rendered});
    }
}

fn cmdSegment(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8, out: anytype) !void {
    var img_path: ?[]const u8 = null;
    var mode: ocr.segment.types.PageSegMode = .auto;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--mode") and i + 1 < args.len) {
            i += 1;
            mode = parseMode(args[i]);
        } else if (!std.mem.startsWith(u8, args[i], "-")) {
            img_path = args[i];
        }
    }
    if (img_path == null) {
        std.debug.print("Usage: ocr segment <image> [--mode auto|block|column|sparse]\n", .{});
        std.process.exit(2);
    }
    const img = try ocr.image.detect.loadGrayFromFile(allocator, io, img_path.?);
    defer img.deinit(allocator);
    const seg = try ocr.segment.pageseg.segment(allocator, img, .{ .mode = mode });
    defer seg.deinit(allocator);
    try out.print("{{\"width\":{d},\"height\":{d},\"lines\":[", .{ seg.width, seg.height });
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
            if (std.mem.eql(u8, args[i], "both")) cfg.resize_mode = .both else if (std.mem.eql(u8, args[i], "new")) cfg.resize_mode = .new else cfg.resize_mode = .@"union";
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
            cfg.schedule = if (std.mem.eql(u8, args[i], "constant")) .constant else .cosine;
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
            i += 1; // accepted for CLI compatibility
        }
    }

    if (train_manifest == null) {
        std.debug.print("Usage: ocr train -t <training.lst> [-e <evaluation.lst>] -o <output_prefix> [--base <model>] [--epochs 20] [--augment]\n", .{});
        std.process.exit(2);
    }

    const train_samples = try ocr.train.Trainer.loadManifestPairs(allocator, io, train_manifest.?);
    defer {
        for (train_samples) |s| s.deinit(allocator);
        allocator.free(train_samples);
    }
    const val_samples = if (eval_manifest) |em| try ocr.train.Trainer.loadManifestPairs(allocator, io, em) else try allocator.alloc(ocr.train.Trainer.Sample, 0);
    defer {
        for (val_samples) |s| s.deinit(allocator);
        allocator.free(val_samples);
    }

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
    var lexicon_path: ?[]const u8 = null;
    var use_int8 = false;
    var read_opts = ocr.recognize.Recognizer.ReadOptions{ .mode = .line };

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if ((std.mem.eql(u8, arg, "-m") or std.mem.eql(u8, arg, "--model")) and i + 1 < args.len) {
            i += 1;
            try model_paths.append(allocator, args[i]);
        } else if ((std.mem.eql(u8, arg, "-e") or std.mem.eql(u8, arg, "--eval")) and i + 1 < args.len) {
            i += 1;
            eval_manifest = args[i];
        } else if (std.mem.eql(u8, arg, "--preprocess") and i + 1 < args.len) {
            i += 1;
            if (std.mem.eql(u8, args[i], "card-strip") or std.mem.eql(u8, args[i], "card_strip")) read_opts.preprocess = .card_strip else if (std.mem.eql(u8, args[i], "nlbin")) read_opts.preprocess = .nlbin else if (std.mem.eql(u8, args[i], "sauvola")) read_opts.preprocess = .sauvola else read_opts.preprocess = .none;
        } else if (std.mem.eql(u8, arg, "--clean-form-name")) {
            read_opts.clean_form_name = true;
        } else if (std.mem.eql(u8, arg, "--beam-width") and i + 1 < args.len) {
            i += 1;
            read_opts.beam_width = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--lexicon") and i + 1 < args.len) {
            i += 1;
            lexicon_path = args[i];
            if (read_opts.beam_width <= 1) read_opts.beam_width = 5;
        } else if (std.mem.eql(u8, arg, "--lexicon-weight") and i + 1 < args.len) {
            i += 1;
            read_opts.lexicon_weight = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--int8")) {
            use_int8 = true;
        } else if (std.mem.eql(u8, arg, "--tta")) {
            read_opts.tta = true;
        }
    }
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
        if (use_int8) try nets[idx].quantizeInt8(allocator);
        loaded += 1;
    }
    const ptrs = try allocator.alloc(*const ocr.model.Network.Network, nets.len);
    defer allocator.free(ptrs);
    for (nets, 0..) |*n, idx| ptrs[idx] = n;

    var lex_opt: ?ocr.recognize.ctc.Lexicon = null;
    defer if (lex_opt) |*l| l.deinit(allocator);
    if (lexicon_path) |lp| {
        const lbytes = try std.Io.Dir.cwd().readFileAlloc(io, lp, allocator, .limited(32 * 1024 * 1024));
        defer allocator.free(lbytes);
        lex_opt = try ocr.recognize.ctc.Lexicon.loadFromText(allocator, lbytes);
        read_opts.lexicon = &lex_opt.?;
    }

    const samples = try ocr.train.Trainer.loadManifestPairs(allocator, io, eval_manifest.?);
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
    if (args.len < 2) {
        std.debug.print("Usage:\n  ocr models inspect <model>\n  ocr models convert <in> <out.safetensors> [--fp16]\n  ocr models get <deu|deu_latf|url...> [-o <dir>]\n", .{});
        std.process.exit(2);
    }
    const sub = args[0];
    if (std.mem.eql(u8, sub, "inspect")) {
        var net = try ocr.model.hub.loadFromFile(allocator, io, args[1]);
        defer net.deinit(allocator);
        try out.print("file:       {s}\nvgsl:       {s}\nlayers:     {d}\nparams:     {d}\nclasses:    {d}\nquantized:  {s}\nseg_type:   {s}\nnorm_mode:  {s}\n", .{
            args[1],
            net.vgsl_spec,
            net.layers.len,
            net.paramCount(),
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
        var dest_dir: []const u8 = "storage/ocr/models";
        var specs: std.ArrayList([]const u8) = .empty;
        defer specs.deinit(allocator);
        var i: usize = 1;
        while (i < args.len) : (i += 1) {
            if ((std.mem.eql(u8, args[i], "-o") or std.mem.eql(u8, args[i], "--out")) and i + 1 < args.len) {
                i += 1;
                dest_dir = args[i];
            } else {
                try specs.append(allocator, args[i]);
            }
        }
        for (specs.items) |sp| {
            const dl = try ocr.model.hub.downloadModel(allocator, io, sp, dest_dir);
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
        } else if (!std.mem.startsWith(u8, args[i], "-")) {
            image_path = args[i];
        }
    }
    if (model_path == null or image_path == null) {
        std.debug.print("Usage: ocr bench <image> -m <model> [--iters 20] [--int8]\n", .{});
        std.process.exit(2);
    }
    var net = try ocr.model.hub.loadFromFile(allocator, io, model_path.?);
    defer net.deinit(allocator);
    if (use_int8) try net.quantizeInt8(allocator);
    const img = try ocr.image.detect.loadGrayFromFile(allocator, io, image_path.?);
    defer img.deinit(allocator);

    const ptrs = [_]*const ocr.model.Network.Network{&net};
    // Warmup
    const warm = try ocr.recognize.Recognizer.recognizeImage(allocator, &ptrs, img, .{ .mode = .line });
    defer warm.deinit(allocator);

    const t0 = std.Io.Clock.awake.now(io);
    for (0..iters) |_| {
        const r = try ocr.recognize.Recognizer.recognizeImage(allocator, &ptrs, img, .{ .mode = .line });
        r.deinit(allocator);
    }
    const elapsed_ns: u64 = @intCast(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds());
    const avg_ms = @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(@max(1, iters))) / 1_000_000.0;
    try out.print("bench: {d} iters ({s}, cpu={s}) | avg {d:.2} ms/line ({d:.1} lines/s) | text=\"{s}\" (conf={d})\n", .{
        iters,
        if (net.isQuantized()) "int8" else "fp32",
        @tagName(ocr.cpu.detect()),
        avg_ms,
        1000.0 / @max(0.001, avg_ms),
        warm.text,
        warm.confidence,
    });
}

test "parseMode maps Tesseract PSM and named modes" {
    try std.testing.expectEqual(ocr.segment.types.PageSegMode.line, parseMode("7"));
    try std.testing.expectEqual(ocr.segment.types.PageSegMode.column, parseMode("4"));
    try std.testing.expectEqual(ocr.segment.types.PageSegMode.block, parseMode("6"));
    try std.testing.expectEqual(ocr.segment.types.PageSegMode.sparse, parseMode("11"));
    try std.testing.expectEqual(ocr.segment.types.PageSegMode.multi, parseMode("multi"));
}
