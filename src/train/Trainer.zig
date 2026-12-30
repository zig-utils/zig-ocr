//! Native analytical-backprop CRNN + CTC Trainer (`ocr train`, replacing `ketos train`).
//!
//! Features:
//! - Loads `-t training.lst` & `-e evaluation.lst` (paired `.png` + `.gt.txt`), or memory pairs
//! - Training from scratch (VGSL spec) OR transfer learning (`--base`, `--resize union|both|new`, `--freeze-backbone`)
//! - AdamW + linear warmup + cosine LR + gradient clipping + gradient accumulation + EMA weights
//! - On-the-fly HTR augmentation + SpecAugment
//! - Per-epoch validation CER, WER, and Exact Match with early stopping (`--lag`) & `_best.safetensors` saving
const std = @import("std");
const Image = @import("../image/Image.zig");
const detect = @import("../image/detect.zig");
const Network = @import("../model/Network.zig").Network;
const vgsl = @import("../model/vgsl.zig");
const Codec = @import("../model/codec.zig").Codec;
const ResizeMode = @import("../model/codec.zig").ResizeMode;
const hub = @import("../model/hub.zig");
const Recognizer = @import("../recognize/Recognizer.zig");
const ctc = @import("../recognize/ctc.zig");
const ctc_loss = @import("ctc_loss.zig");
const optim = @import("optim.zig");
const augment = @import("augment.zig");
const eval = @import("../eval.zig");

// Hash the raster the model sees, independent of container and metadata.
fn pixelDigest(image: Image.GrayImage) [32]u8 {
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    var shape: [8]u8 = undefined;
    std.mem.writeInt(u32, shape[0..4], image.width, .little);
    std.mem.writeInt(u32, shape[4..8], image.height, .little);
    hash.update(&shape);
    hash.update(image.pixels);
    return hash.finalResult();
}

pub const Sample = struct {
    image: Image.GrayImage,
    text: []u8,
    file: ?struct { path: []u8, io: std.Io, digest: [32]u8 } = null,

    fn acquire(self: Sample, a: std.mem.Allocator) !Image.GrayImage {
        const f = self.file orelse return self.image;
        const image = try detect.loadGrayFromFile(a, f.io, f.path);
        errdefer image.deinit(a);
        if (!std.mem.eql(u8, &f.digest, &pixelDigest(image))) return error.SampleImageChanged;
        return image;
    }

    pub fn deinit(self: Sample, allocator: std.mem.Allocator) void {
        if (self.file) |f| allocator.free(f.path) else self.image.deinit(allocator);
        allocator.free(self.text);
    }
};

pub const TrainConfig = struct {
    vgsl_spec: []const u8 = vgsl.default_htr_spec,
    base_model_path: ?[]const u8 = null,
    resize_mode: ResizeMode = .@"union",
    freeze_backbone_steps: usize = 0,
    epochs: usize = 20,
    batch_size: usize = 4,
    grad_accum: usize = 1,
    lrate: f32 = 0.0005,
    weight_decay: f32 = 0.0001,
    warmup_steps: usize = 25,
    schedule: optim.Schedule = .cosine,
    ema_decay: f32 = 0.0,
    lag: usize = 6,
    augment: bool = false,
    seed: u64 = 42,
    output_prefix: ?[]const u8 = null,
    quiet: bool = false,
    threads: u32 = 0,

    pub fn validate(self: TrainConfig, io: ?std.Io) !void {
        if ((self.output_prefix != null or self.base_model_path != null) and io == null) return error.MissingIo;
        if (self.epochs == 0 or self.epochs == std.math.maxInt(usize) or self.batch_size == 0 or self.grad_accum == 0 or
            !std.math.isFinite(self.lrate) or self.lrate <= 0 or !std.math.isFinite(self.weight_decay) or self.weight_decay < 0 or
            !std.math.isFinite(self.ema_decay) or self.ema_decay < 0 or self.ema_decay >= 1) return error.InvalidTrainingConfig;
        _ = std.math.mul(usize, self.batch_size, self.grad_accum) catch return error.InvalidTrainingConfig;
    }
};

pub const EpochMetrics = struct {
    epoch: usize,
    train_loss: f32,
    val_cer: f64,
    val_wer: f64,
    val_exact: f64,
    lr: f32,
};

pub const TrainResult = struct {
    model: Network,
    best_cer: f64,
    best_epoch: usize,
    epochs_ran: usize,
    best_model_path: ?[]u8,

    pub fn deinit(self: *TrainResult, allocator: std.mem.Allocator) void {
        self.model.deinit(allocator);
        if (self.best_model_path) |p| allocator.free(p);
    }
};

/// Load image + `.gt.txt` pairs from a newline-delimited manifest file (`training.lst` / `evaluation.lst`).
pub fn loadManifestPairs(allocator: std.mem.Allocator, io: std.Io, manifest_path: []const u8) ![]Sample {
    return loadManifest(allocator, io, manifest_path, .{});
}

pub const ManifestOptions = struct {
    relative_to_manifest: bool = false,
    lazy: bool = false,
};

/// Lazy mode validates every entry, then holds decoded pixels only for active workers.
pub fn loadManifest(allocator: std.mem.Allocator, io: std.Io, manifest_path: []const u8, opts: ManifestOptions) ![]Sample {
    const content = try std.Io.Dir.cwd().readFileAlloc(io, manifest_path, allocator, .limited(64 * 1024 * 1024));
    defer allocator.free(content);

    var samples: std.ArrayList(Sample) = .empty;
    errdefer {
        for (samples.items) |s| s.deinit(allocator);
        samples.deinit(allocator);
    }

    var lines = std.mem.splitScalar(u8, content, '\n');
    var rejected: usize = 0;
    while (lines.next()) |raw| {
        const item = std.mem.trim(u8, raw, " \t\r");
        if (item.len == 0) continue;
        const img_path = if (opts.relative_to_manifest and !std.fs.path.isAbsolute(item))
            try std.fs.path.join(allocator, &.{ std.fs.path.dirname(manifest_path) orelse ".", item })
        else
            try allocator.dupe(u8, item);
        var retained = false;
        defer if (!retained) allocator.free(img_path);
        const ext = std.fs.path.extension(std.fs.path.basename(img_path));
        const gt_path = try std.fmt.allocPrint(allocator, "{s}.gt.txt", .{img_path[0 .. img_path.len - ext.len]});
        defer allocator.free(gt_path);
        const gt_raw = std.Io.Dir.cwd().readFileAlloc(io, gt_path, allocator, .limited(64 * 1024)) catch |err| {
            if (err == error.OutOfMemory) return err;
            rejected += 1;
            continue;
        };
        defer allocator.free(gt_raw);
        const trimmed = std.mem.trim(u8, gt_raw, " \t\r\n");
        if (trimmed.len == 0) {
            rejected += 1;
            continue;
        }
        const img = detect.loadGrayFromFile(allocator, io, img_path) catch |err| {
            if (err == error.OutOfMemory) return err;
            rejected += 1;
            continue;
        };
        errdefer img.deinit(allocator);
        // Keep the source spelling until the base codec is known. A null
        // Kraken normalization setting distinguishes composed and split IDs.
        const transcript = try allocator.dupe(u8, trimmed);
        errdefer allocator.free(transcript);
        if (opts.lazy) {
            try samples.append(allocator, .{ .image = .{ .width = img.width, .height = img.height, .pixels = &.{} }, .text = transcript, .file = .{ .path = img_path, .io = io, .digest = pixelDigest(img) } });
            retained = true;
            img.deinit(allocator);
        } else try samples.append(allocator, .{ .image = img, .text = transcript });
    }
    if (rejected > 0) std.debug.print("{s} — rejected {d} pairs, accepted {d}\n", .{ manifest_path, rejected, samples.items.len });
    if (samples.items.len == 0) return error.EmptyDataset;
    return try samples.toOwnedSlice(allocator);
}

/// The CLI loads lazy manifests. Compare the already decoded samples without
/// reading files again. Repetition within one split is allowed for weighting.
pub fn checkManifestSplit(allocator: std.mem.Allocator, training: []const Sample, validation: []const Sample) !void {
    if (validation.len == 0) return;
    var held: std.AutoHashMapUnmanaged([32]u8, void) = .empty;
    defer held.deinit(allocator);
    for (validation) |sample| {
        const digest = if (sample.file) |f| f.digest else pixelDigest(sample.image);
        try held.put(allocator, digest, {});
    }
    for (training) |sample| {
        const digest = if (sample.file) |f| f.digest else pixelDigest(sample.image);
        if (held.contains(digest)) return error.OverlappingManifestImages;
    }
}

/// Train or fine-tune a CRNN+CTC recognition model on `train_samples` and evaluate
/// each epoch on `val_samples`. Saves `<output_prefix>_best.safetensors` when `output_prefix` is set.
pub fn train(
    allocator: std.mem.Allocator,
    io: ?std.Io,
    train_samples: []const Sample,
    val_samples: []const Sample,
    cfg: TrainConfig,
) !TrainResult {
    try cfg.validate(io);
    if (train_samples.len == 0) return error.EmptyDataset;
    const eff_batch = cfg.batch_size * cfg.grad_accum;
    const steps_per_epoch = 1 + (train_samples.len - 1) / eff_batch;
    const total_steps = std.math.mul(usize, steps_per_epoch, cfg.epochs) catch return error.InvalidTrainingConfig;

    // 1. Collect corpus texts and build target codec.
    const all_texts = try allocator.alloc([]const u8, train_samples.len);
    defer allocator.free(all_texts);
    for (train_samples, 0..) |s, i| all_texts[i] = s.text;

    // 2. Initialize from scratch or load `--base` model and resize CTC head (`--resize union`).
    var net: Network = undefined;
    if (cfg.base_model_path) |bpath| {
        net = try hub.loadFromFile(allocator, io.?, bpath);
        errdefer net.deinit(allocator);
        const corpus_codec = try Codec.initTransferCorpus(allocator, all_texts, net.codec.norm_form, if (cfg.resize_mode == .new) null else net.codec);
        defer corpus_codec.deinit(allocator);
        try net.resizeOutputHead(allocator, corpus_codec, cfg.resize_mode, cfg.seed);
    } else {
        const corpus_codec = try Codec.initFromCorpus(allocator, all_texts, .nfc);
        net = Network.initFromVgsl(allocator, cfg.vgsl_spec, corpus_codec, cfg.seed) catch |err| {
            corpus_codec.deinit(allocator);
            return err;
        };
        errdefer net.deinit(allocator);
        // Ensure output linear head matches corpus codec classes.
        const dummy = try net.codec.clone(allocator);
        defer dummy.deinit(allocator);
        if (net.layers.len > 0 and net.layers[net.layers.len - 1] == .linear and
            net.layers[net.layers.len - 1].linear.out_c != net.codec.numClasses())
        {
            try net.resizeOutputHead(allocator, dummy, .new, cfg.seed);
        }
    }
    errdefer net.deinit(allocator);

    if (val_samples.len > 0) {
        const validation = try allocator.alloc([]const u8, val_samples.len);
        defer allocator.free(validation);
        for (val_samples, 0..) |sample, i| validation[i] = sample.text;
        const val_codec = try Codec.initTransferCorpus(allocator, validation, net.codec.norm_form, net.codec);
        defer val_codec.deinit(allocator);
        for (val_codec.labels[1..]) |label| {
            const ids = try net.codec.encode(allocator, label);
            defer allocator.free(ids);
            if (ids.len == 0 and !cfg.quiet) std.debug.print("Unseen validation label {s}\n", .{label});
        }
    }
    const targets = try allocator.alloc([]u32, train_samples.len);
    var encoded: usize = 0;
    defer {
        for (targets[0..encoded]) |ids| allocator.free(ids);
        allocator.free(targets);
    }
    for (train_samples, 0..) |sample, i| {
        targets[i] = try net.codec.encodeVisual(allocator, sample.text);
        encoded += 1;
    }
    const params = try net.collectParams(allocator);
    var opt = try optim.AdamW.init(allocator, params, .{
        .lr = cfg.lrate,
        .weight_decay = cfg.weight_decay,
        .warmup_steps = cfg.warmup_steps,
        .total_steps = total_steps,
        .schedule = cfg.schedule,
        .ema_decay = cfg.ema_decay,
        .freeze_backbone_steps = cfg.freeze_backbone_steps,
    });
    defer opt.deinit(allocator);

    // Snapshot the parameters that actually achieved the reported validation score, including EMA.
    var count: usize = 0;
    for (params) |p| count += p.data.len;
    const best = try allocator.alloc(f32, count);
    defer allocator.free(best);

    const order = try allocator.alloc(usize, train_samples.len);
    defer allocator.free(order);
    for (0..train_samples.len) |i| order[i] = i;

    var prng = std.Random.DefaultPrng.init(cfg.seed);
    const rng = prng.random();

    var best_cer: f64 = 1e9;
    var best_epoch: usize = 0;
    var stale_epochs: usize = 0;
    var epochs_ran: usize = 0;
    var best_path: ?[]u8 = null;
    errdefer if (best_path) |p| allocator.free(p);

    for (1..cfg.epochs + 1) |epoch| {
        epochs_ran = epoch;
        // Fisher-Yates shuffle training indices each epoch.
        var si: usize = order.len;
        while (si > 1) {
            si -= 1;
            const j = rng.uintLessThan(usize, si + 1);
            std.mem.swap(usize, &order[si], &order[j]);
        }

        var loss_sum: f64 = 0.0;
        var loss_cnt: usize = 0;
        var impossible: usize = 0;
        var nonfinite: usize = 0;
        var accum_count: usize = 0;
        var last_lr: f32 = cfg.lrate;
        net.zeroGrads();

        for (order) |idx| {
            const sample = train_samples[idx];
            const target_ids = targets[idx];
            const image = try sample.acquire(allocator);
            defer if (sample.file != null) image.deinit(allocator);

            var aug_img: ?Image.GrayImage = null;
            defer if (aug_img) |im| im.deinit(allocator);
            const use_img = if (cfg.augment) blk: {
                aug_img = try augment.augmentLine(allocator, image, rng, .{});
                break :blk aug_img.?;
            } else image;

            const input = try Recognizer.lineToInputTensor(allocator, &net, use_img);
            defer input.deinit(allocator);

            const fwd = try net.forwardWithOptions(allocator, input, rng, .{ .parallel_bidir = cfg.threads > 1 });
            defer fwd.logits.deinit(allocator);
            defer fwd.cache.?.deinit(allocator);
            try net.validateRecognition(fwd.logits);

            var dlogits = try @import("../tensor/Tensor.zig").Tensor.initZero(allocator, fwd.logits.shape);
            defer dlogits.deinit(allocator);

            const loss = ctc_loss.ctcLossAndGrad(
                allocator,
                fwd.logits.data,
                fwd.logits.shape.c,
                fwd.logits.shape.w,
                target_ids,
                dlogits.data,
            ) catch |err| switch (err) {
                error.ImpossibleAlignment => {
                    impossible += 1;
                    continue;
                },
                error.NonFiniteLoss => {
                    nonfinite += 1;
                    continue;
                },
                else => return err,
            };
            {
                const dx = try net.backward(allocator, dlogits, fwd.cache.?);
                dx.deinit(allocator);
                loss_sum += loss;
                loss_cnt += 1;
                accum_count += 1;
            }

            if (accum_count >= eff_batch) {
                last_lr = opt.step(1.0 / @as(f32, @floatFromInt(accum_count)));
                net.zeroGrads();
                accum_count = 0;
            }
        }
        if (!cfg.quiet and impossible + nonfinite > 0) std.debug.print("Skipped {d} impossible alignments and {d} nonfinite losses\n", .{ impossible, nonfinite });
        if (loss_cnt == 0) return error.NoUsableUpdates;
        if (accum_count > 0) {
            last_lr = opt.step(1.0 / @as(f32, @floatFromInt(accum_count)));
            net.zeroGrads();
        }

        // Evaluate on validation set (using EMA shadow weights if enabled).
        const eval_set = if (val_samples.len > 0) val_samples else train_samples;
        if (opt.ema != null) opt.swapEma();
        const val_summary = try evaluateModelsWithOptions(allocator, &.{&net}, eval_set, .{ .threads = cfg.threads });

        const improved = val_summary.cer < best_cer - 1e-5;
        if (improved) {
            var offset: usize = 0;
            for (params) |p| {
                @memcpy(best[offset..][0..p.data.len], p.data);
                offset += p.data.len;
            }
            best_cer = val_summary.cer;
            best_epoch = epoch;
            stale_epochs = 0;
            if (cfg.output_prefix) |prefix| {
                if (io) |io_ctx| {
                    if (best_path == null) best_path = try std.fmt.allocPrint(allocator, "{s}_best.safetensors", .{prefix});
                    try hub.saveSafetensorsToFile(allocator, io_ctx, best_path.?, net, false);
                }
            }
        } else {
            stale_epochs += 1;
        }
        if (opt.ema != null) opt.swapEma();

        const avg_loss: f32 = if (loss_cnt > 0) @floatCast(loss_sum / @as(f64, @floatFromInt(loss_cnt))) else 0.0;
        if (!cfg.quiet) {
            std.debug.print("epoch {d: >3}/{d} | loss {d:.4} | val CER {d:.2}% | val WER {d:.2}% | exact {d:.1}% | lr {d:.6}{s}\n", .{
                epoch,
                cfg.epochs,
                avg_loss,
                val_summary.cer * 100.0,
                val_summary.wer * 100.0,
                val_summary.exact_match_rate * 100.0,
                last_lr,
                if (improved) " *" else "",
            });
        }

        if (cfg.lag > 0 and stale_epochs >= cfg.lag and epoch >= 4) break;
    }

    if (best_epoch == 0) return error.NoUsableUpdates;
    var offset: usize = 0;
    for (params) |p| {
        @memcpy(p.data, best[offset..][0..p.data.len]);
        offset += p.data.len;
    }

    return .{
        .model = net,
        .best_cer = best_cer,
        .best_epoch = best_epoch,
        .epochs_ran = epochs_ran,
        .best_model_path = best_path,
    };
}

pub fn evaluateModel(allocator: std.mem.Allocator, net: *const Network, samples: []const Sample) !eval.EvalSummary {
    const models = [_]*const Network{net};
    return evaluateModelsWithOptions(allocator, &models, samples, .{ .mode = .line });
}

pub fn evaluateModelsWithOptions(
    allocator: std.mem.Allocator,
    models: []const *const Network,
    samples: []const Sample,
    read_opts: Recognizer.ReadOptions,
) !eval.EvalSummary {
    if (samples.len == 0) return error.EmptyDataset;
    const pairs = try allocator.alloc(eval.EvalPair, samples.len);
    defer allocator.free(pairs);
    const preds = try allocator.alloc(?[]u8, samples.len);
    defer {
        for (preds) |p| if (p) |s| allocator.free(s);
        allocator.free(preds);
    }
    @memset(preds, null);

    const cpu_n: usize = std.Thread.getCpuCount() catch 1;
    const max_t: usize = if (read_opts.threads == 0) @min(4, cpu_n) else @as(usize, read_opts.threads);
    const num_workers = @min(samples.len, @max(1, max_t));

    if (num_workers <= 1) {
        for (samples, 0..) |s, i| {
            const image = try s.acquire(allocator);
            defer if (s.file != null) image.deinit(allocator);
            const reading = try Recognizer.recognizeImage(allocator, models, image, read_opts);
            defer reading.deinit(allocator);
            preds[i] = try allocator.dupe(u8, reading.text);
        }
    } else {
        var next_idx = std.atomic.Value(usize).init(0);
        var failed = @import("../worker_error.zig"){};
        var inner_opts = read_opts;
        inner_opts.threads = 1; // avoid oversubscription when evaluating samples in parallel

        const Ctx = struct {
            allocator: std.mem.Allocator,
            models: []const *const Network,
            samples: []const Sample,
            opts: Recognizer.ReadOptions,
            preds: []?[]u8,
            next_idx: *std.atomic.Value(usize),
            failed: *@import("../worker_error.zig"),

            fn run(ctx: *@This()) void {
                while (true) {
                    if (ctx.failed.stopped()) return;
                    const idx = ctx.next_idx.fetchAdd(1, .monotonic);
                    if (idx >= ctx.samples.len) return;
                    const sample = ctx.samples[idx];
                    const image = sample.acquire(ctx.allocator) catch |err| {
                        ctx.failed.record(idx, err);
                        return;
                    };
                    defer if (sample.file != null) image.deinit(ctx.allocator);
                    const reading = Recognizer.recognizeImage(ctx.allocator, ctx.models, image, ctx.opts) catch |err| {
                        ctx.failed.record(idx, err);
                        return;
                    };
                    defer reading.deinit(ctx.allocator);
                    ctx.preds[idx] = ctx.allocator.dupe(u8, reading.text) catch |err| {
                        ctx.failed.record(idx, err);
                        return;
                    };
                }
            }
        };

        var ctx = Ctx{
            .allocator = allocator,
            .models = models,
            .samples = samples,
            .opts = inner_opts,
            .preds = preds,
            .next_idx = &next_idx,
            .failed = &failed,
        };
        const threads = try allocator.alloc(std.Thread, num_workers - 1);
        defer allocator.free(threads);
        var spawned: usize = 0;
        for (0..num_workers - 1) |ti| {
            threads[ti] = std.Thread.spawn(.{}, Ctx.run, .{&ctx}) catch break;
            spawned += 1;
        }
        Ctx.run(&ctx);
        for (threads[0..spawned]) |th| th.join();
        try failed.check();
    }

    for (samples, 0..) |s, i| {
        pairs[i] = .{ .expected = s.text, .predicted = preds[i] orelse "" };
    }
    return eval.evaluate(allocator, pairs);
}

/// Synthetic bitmap font renderer for end-to-end training convergence tests!
fn renderSyntheticWord(allocator: std.mem.Allocator, word: []const u8) !Image.GrayImage {
    // Distinct 5x7 glyph bitmaps for 'a', 'b', 'c', 'ä', ' ' so a compact CRNN can learn them reliably!
    const glyph_w: u32 = 8;
    const h: u32 = 16;
    // Count UTF-8 codepoints
    var n_chars: u32 = 0;
    var i: usize = 0;
    while (i < word.len) {
        i += std.unicode.utf8ByteSequenceLength(word[i]) catch 1;
        n_chars += 1;
    }
    var img = try Image.GrayImage.initFill(allocator, @max(16, n_chars * glyph_w + 8), h, 250);
    i = 0;
    var cx: u32 = 4;
    while (i < word.len) {
        const step = std.unicode.utf8ByteSequenceLength(word[i]) catch 1;
        const cp = std.unicode.utf8Decode(word[i .. i + step]) catch ' ';
        i += step;
        const rows: [7]u8 = switch (cp) {
            'a' => .{ 0b00000, 0b01110, 0b00001, 0b01111, 0b10001, 0b10001, 0b01111 },
            'b' => .{ 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b11110 },
            'c' => .{ 0b00000, 0b00000, 0b01110, 0b10000, 0b10000, 0b10000, 0b01110 },
            0x00E4 => .{ 0b01010, 0b00000, 0b01110, 0b00001, 0b01111, 0b10001, 0b01111 }, // ä
            else => .{ 0, 0, 0, 0, 0, 0, 0 },
        };
        for (rows, 0..) |bits, ry| {
            for (0..5) |rx| {
                if (((bits >> @intCast(4 - rx)) & 1) != 0) {
                    img.set(cx + @as(u32, @intCast(rx)), 4 + @as(u32, @intCast(ry)), 15);
                }
            }
        }
        cx += glyph_w;
    }
    return img;
}

test "end-to-end synthetic German HTR training converges and saves/reloads safetensors" {
    const a = std.testing.allocator;
    const words = [_][]const u8{ "ab", "ba", "ca", "äb", "abc", "bä", "cab" };
    var samples = try a.alloc(Sample, words.len);
    defer {
        for (samples) |s| s.deinit(a);
        a.free(samples);
    }
    for (words, 0..) |w, i| {
        samples[i] = .{
            .image = try renderSyntheticWord(a, w),
            .text = try a.dupe(u8, w),
        };
    }

    var res = try train(a, null, samples, samples, .{
        .vgsl_spec = "[1,16,0,1 Cr3,3,8 Gn4 Mp2,2 S1(1x0)1,3 Lbx24 O1c1]",
        .epochs = 40,
        .batch_size = 1,
        .lrate = 0.005,
        .warmup_steps = 5,
        .schedule = .cosine,
        .lag = 0,
        .seed = 42,
        .quiet = true,
    });
    defer res.deinit(a);

    // Verify genuine convergence on synthetic German alphabet (including umlaut `ä`)!
    try std.testing.expect(res.best_cer < 0.25);

    // Save to safetensors, reload, and verify identical prediction!
    const bytes = try @import("../model/safetensors.zig").saveToBytes(a, res.model, false);
    defer a.free(bytes);
    var reloaded = try @import("../model/safetensors.zig").loadFromBytes(a, bytes);
    defer reloaded.deinit(a);

    const s_eval = try evaluateModel(a, &reloaded, samples);
    try std.testing.expect(s_eval.cer < 0.25);
}

test "training rejects invalid configuration before loading a model" {
    try std.testing.expectError(error.MissingIo, (TrainConfig{ .base_model_path = "model" }).validate(null));
    try std.testing.expectError(error.InvalidTrainingConfig, (TrainConfig{ .epochs = 0 }).validate(null));
    try std.testing.expectError(error.InvalidTrainingConfig, (TrainConfig{ .ema_decay = 1 }).validate(null));
    try std.testing.expectError(error.InvalidTrainingConfig, (TrainConfig{ .grad_accum = 2, .batch_size = std.math.maxInt(usize) }).validate(null));
}

test "validation-only symbols cannot resize the head and returned weights match the first best EMA" {
    const a = std.testing.allocator;
    const img = try Image.GrayImage.initFill(a, 16, 4, 100);
    defer img.deinit(a);
    var label = [_]u8{'a'};
    var unknown = [_]u8{'z'};
    const samples = [_]Sample{.{ .image = img, .text = &label }};
    const validation = [_]Sample{.{ .image = img, .text = &unknown }};
    var cfg = TrainConfig{ .vgsl_spec = "[1,1,0,1 O1c2]", .threads = 1, .epochs = 1, .quiet = true, .ema_decay = 0.8, .schedule = .constant, .lag = 0 };
    var first = try train(a, null, &samples, &validation, cfg);
    defer first.deinit(a);
    cfg.epochs = 10;
    var run = try train(a, null, &samples, &validation, cfg);
    defer run.deinit(a);
    try std.testing.expectEqual(2, run.model.codec.numClasses());
    try std.testing.expectEqual(10, run.epochs_ran);
    try std.testing.expectEqual(1, run.best_epoch);
    try std.testing.expectEqualSlices(f32, first.model.layers[0].linear.weight, run.model.layers[0].linear.weight);
    try std.testing.expectEqualSlices(f32, first.model.layers[0].linear.bias, run.model.layers[0].linear.bias);
}

test "lazy manifest keeps labels bound to the original pixels" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "strip.pgm", .data = "P5\n3 1\n255\nabc" });
    try tmp.dir.writeFile(io, .{ .sub_path = "strip.gt.txt", .data = "A" });
    try tmp.dir.writeFile(io, .{ .sub_path = "training.lst", .data = "strip.pgm\n" });
    const path = try tmp.dir.realPathFileAlloc(io, "training.lst", a);
    defer a.free(path);
    const samples = try loadManifest(a, io, path, .{ .lazy = true, .relative_to_manifest = true });
    defer {
        for (samples) |s| s.deinit(a);
        a.free(samples);
    }
    const initial = try samples[0].acquire(a);
    defer initial.deinit(a);
    try std.testing.expectEqualStrings("abc", initial.pixels);
    for ([_][]const u8{ "P5\n3 1\n255\nabd", "P5\n1 3\n255\nabc" }) |replacement| {
        try tmp.dir.writeFile(io, .{ .sub_path = "strip.pgm", .data = replacement });
        if (samples[0].acquire(a)) |image| {
            image.deinit(a);
            return error.AcceptedChangedSample;
        } else |err| try std.testing.expectEqual(error.SampleImageChanged, err);
    }
}
