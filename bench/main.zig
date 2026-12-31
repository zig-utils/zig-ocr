//! `zig build bench -- zig-out/bench.json`: benchmarks SGEMM, card-strip preprocessing,
//! BiLSTM forward, and CTC decoding using zig-bench.
const std = @import("std");
const bench = @import("bench");
const ocr = @import("ocr");

var mat_a: [64 * 64]f32 = undefined;
var mat_b: [64 * 64]f32 = undefined;
var mat_c: [64 * 64]f32 = undefined;
var bench_img: ocr.image.GrayImage = undefined;
var bench_alloc: std.mem.Allocator = undefined;
var sink: f32 = 0;

fn benchSgemm64() void {
    ocr.tensor.gemm.sgemm(false, false, 64, 64, 64, 1.0, &mat_a, 64, &mat_b, 64, 0.0, &mat_c, 64);
    sink += mat_c[0];
}

// Recurrent projection of one time step, and independent input projections
// across a batch of sequences. Exercise the signed dot kernels separately.
var gate_input: [64 * 64]f32 = undefined;
var gate_weights: [1536 * 384]i8 = undefined;
var gate_scales: [1536]f32 = undefined;
var gate_output: [64 * 256]f32 = undefined;

fn recurrentProjection() void {
    ocr.tensor.gemm.matmulInt8NT(1, 1536, 384, gate_input[0..384], &gate_weights, &gate_scales, null, gate_output[0..1536]);
    std.mem.doNotOptimizeAway(&gate_output);
}

fn batchedProjection() void {
    ocr.tensor.gemm.matmulInt8NT(64, 256, 64, &gate_input, gate_weights[0 .. 256 * 64], gate_scales[0..256], null, &gate_output);
    std.mem.doNotOptimizeAway(&gate_output);
}

fn benchSauvola() void {
    const out = ocr.preprocess.binarize.sauvola(bench_alloc, bench_img, .{}) catch unreachable;
    sink += @floatFromInt(out.pixels[0]);
    out.deinit(bench_alloc);
}

fn benchCardStrip() void {
    const res = ocr.preprocess.card_strip.cleanCardStrip(bench_alloc, bench_img, .{ .target_height = 120 }) catch unreachable;
    if (res.image) |im| {
        sink += @floatFromInt(im.pixels[0]);
        im.deinit(bench_alloc);
    }
}

const Memory = @import("Memory.zig");
const Network = ocr.model.Network.Network;
const Tensor = ocr.tensor.Tensor.Tensor;
const Codec = ocr.model.codec.Codec;
const ctc = ocr.recognize.ctc;
const Image = ocr.image.GrayImage;
const Recognizer = ocr.recognize.Recognizer;
var recurrent: ocr.tensor.rnn.LstmWeights = undefined;
var input: Tensor = undefined;
var codec: Codec = undefined;
var scores: [8 * 512]f32 = undefined;
var nets: [3]*const Network = undefined;
var quantized: *const Network = undefined;

fn bilstm() void {
    const r = ocr.tensor.rnn.vgslLstmForward(bench_alloc, input, recurrent, recurrent, .bidirectional, .x, false, false) catch unreachable;
    defer r.out.deinit(bench_alloc);
    sink += r.out.data[0];
}

fn decode(a: std.mem.Allocator, width: u32, n: usize) !ctc.DecodedSequence {
    return ctc.decode(a, scores[0 .. 8 * n], 8, n, codec, .{ .beam_width = width });
}
fn beam() void {
    const dec = decode(bench_alloc, 5, 128) catch unreachable;
    defer dec.deinit(bench_alloc);
    sink += dec.entropy;
}
fn read(a: std.mem.Allocator, models: []const *const Network, img: Image, mode: ocr.segment.types.PageSegMode, tta: bool) !Recognizer.PageReading {
    return Recognizer.recognizeImage(a, models, img, .{ .threads = 1, .mode = mode, .tta = tta });
}
fn timeRead(models: []const *const Network) void {
    const page = read(bench_alloc, models, bench_img, .block, true) catch unreachable;
    defer page.deinit(bench_alloc);
    sink += page.entropy;
}
fn fp32() void {
    timeRead(nets[0..1]);
}
fn int8() void {
    timeRead(&.{quantized});
}
fn ensemble() void {
    timeRead(&nets);
}

fn createModel(seed: u64) !Network {
    const labels = try codec.clone(bench_alloc);
    errdefer labels.deinit(bench_alloc);
    return Network.initFromVgsl(bench_alloc, "[1,16,0,1 S1(1x0)1,3 Lbx24 O1c8]", labels, seed);
}
fn elapsed(io: std.Io, start: std.Io.Timestamp) i96 {
    return start.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
}
fn measurePage(io: std.Io, out: *std.Io.Writer, label: []const u8, models: []const *const Network, img: Image, mode: ocr.segment.types.PageSegMode, tta: bool, reference: []const u8) !void {
    var memory = Memory{ .parent = bench_alloc };
    var weights: usize = 0;
    for (models) |m| weights += m.memoryBytes();
    const a = memory.allocator();
    const start = std.Io.Clock.awake.now(io);
    const page = try read(a, models, img, mode, tta);
    const ns = elapsed(io, start);
    defer page.deinit(a);
    if (page.lines.len == 0) return error.EmptyBenchmarkPage;
    try out.print("{{\"workload\":\"{s}\",\"models\":{d},\"lines\":{d},\"ns\":{d},\"peak_bytes\":{d},\"allocations\":{d},\"model_bytes\":{d},\"text_agrees\":{},\"text\":{f}}}\n", .{ label, models.len, page.lines.len, ns, memory.peak, memory.allocations, weights, std.mem.eql(u8, page.text, reference), std.json.fmt(page.text, .{}) });
}

fn measure(io: std.Io, path: []const u8) !void {
    const dest = try std.fmt.allocPrint(bench_alloc, "{s}.pipeline.jsonl", .{path});
    defer bench_alloc.free(dest);
    const file = try std.Io.Dir.cwd().createFile(io, dest, .{});
    defer file.close(io);
    var buffer: [4096]u8 = undefined;
    var writer = file.writer(io, &buffer);
    const out = &writer.interface;
    try out.print("{{\"detected\":\"{s}\",\"compiled\":\"{s}\",\"accelerate\":{},\"fma\":{}}}\n", .{ @tagName(ocr.cpu.detect()), ocr.cpu.compiled, ocr.cpu.accelerate, ocr.cpu.fma });
    for ([_]u32{ 1, 5, 32 }) |width| {
        for ([_]usize{ 32, 128, 512 }) |n| {
            var mem = Memory{ .parent = bench_alloc };
            const start = std.Io.Clock.awake.now(io);
            const result = try decode(mem.allocator(), width, n);
            const ns = elapsed(io, start);
            result.deinit(mem.allocator());
            if (mem.live != 0) return error.BenchmarkLeak;
            try out.print("{{\"workload\":\"ctc\",\"width\":{d},\"frames\":{d},\"ns\":{d},\"peak_bytes\":{d}}}\n", .{ width, n, ns, mem.peak });
        }
    }
    const ref = try read(bench_alloc, nets[0..1], bench_img, .block, true);
    defer ref.deinit(bench_alloc);
    try measurePage(io, out, "fp32", nets[0..1], bench_img, .block, true, ref.text);
    try measurePage(io, out, "int8", &.{quantized}, bench_img, .block, true, ref.text);
    try measurePage(io, out, "ensemble", &nets, bench_img, .block, true, ref.text);
    const line = try bench_img.crop(bench_alloc, 0, 60, 600, 64);
    defer line.deinit(bench_alloc);
    const line_ref = try read(bench_alloc, nets[0..1], line, .line, false);
    defer line_ref.deinit(bench_alloc);
    try measurePage(io, out, "line", nets[0..1], line, .line, false, line_ref.text);
    const scan = try bench_img.resizeBilinear(bench_alloc, 2480, 3508);
    defer scan.deinit(bench_alloc);
    const scan_ref = try read(bench_alloc, nets[0..1], scan, .block, false);
    defer scan_ref.deinit(bench_alloc);
    try measurePage(io, out, "scan-300dpi", nets[0..1], scan, .block, false, scan_ref.text);

    for ([_]usize{ 10000, 100000 }) |size| {
        var words: std.ArrayList(u8) = .empty;
        defer words.deinit(bench_alloc);
        try words.appendSlice(bench_alloc, "Müller\nMeyer\nMeier\n");
        for (0..size - 3) |i| try words.print(bench_alloc, "{s}{d:0>5}\n", .{ if (i % 20 == 0) "A" else "ArchivalSurname", i });
        var lex = try ctc.Lexicon.loadFromText(bench_alloc, words.items);
        defer lex.deinit(bench_alloc);
        var mem = Memory{ .parent = bench_alloc };
        const start = std.Io.Clock.awake.now(io);
        const choice = try lex.correctWord(mem.allocator(), "Mü1ler");
        defer if (choice) |word| mem.allocator().free(word);
        try out.print("{{\"workload\":\"lexicon\",\"words\":{d},\"ns\":{d},\"peak_bytes\":{d},\"choice\":{f}}}\n", .{ size, elapsed(io, start), mem.peak, std.json.fmt(choice orelse "", .{}) });
    }
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    bench_alloc = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const out_path = if (args.len > 1) args[1] else "zig-out/bench.json";

    if (std.fs.path.dirname(out_path)) |dir| try std.Io.Dir.cwd().createDirPath(init.io, dir);

    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    for (&mat_a) |*v| v.* = rng.float(f32);
    for (&mat_b) |*v| v.* = rng.float(f32);

    bench_img = try ocr.image.GrayImage.initFill(bench_alloc, 600, 200, 240);
    defer bench_img.deinit(bench_alloc);
    for ([_]usize{ 20, 70, 130 }) |top| for (top..top + 25) |y| {
        for (0..32) |i| @memset(bench_img.pixels[y * 600 + 45 + i * 16 ..][0..9], 35);
    };
    codec = try Codec.initFromAlphabet(bench_alloc, &.{ "a", "b", "c", "d", "e", "f", " " }, .nfc);
    defer codec.deinit(bench_alloc);
    for (&scores) |*v| v.* = rng.float(f32) * 5;
    input = try Tensor.init(bench_alloc, .{ .n = 1, .c = 32, .h = 1, .w = 128 });
    defer input.deinit(bench_alloc);
    for (input.data) |*v| v.* = rng.float(f32);
    recurrent = try ocr.tensor.rnn.LstmWeights.init(bench_alloc, 32, 32);
    defer recurrent.deinit(bench_alloc);
    recurrent.zero();
    for (recurrent.w_ih) |*v| v.* = rng.float(f32) - 0.5;
    for (recurrent.w_hh) |*v| v.* = rng.float(f32) - 0.5;
    var models: [3]Network = undefined;
    var loaded: usize = 0;
    defer for (models[0..loaded]) |*net| net.deinit(bench_alloc);
    for (&models, 0..) |*model, i| {
        model.* = try createModel(42 + i);
        loaded += 1;
        nets[i] = model;
    }
    var q = try createModel(42);
    defer q.deinit(bench_alloc);
    try q.quantizeInt8(bench_alloc);
    q.dropRedundantFp32Weights(bench_alloc);
    quantized = &q;
    try measure(init.io, out_path);

    rng.bytes(std.mem.sliceAsBytes(&gate_weights));
    for (&gate_input) |*v| v.* = rng.float(f32) - 0.5;
    for (&gate_scales) |*v| v.* = rng.float(f32) / 127;

    var suite = bench.BenchmarkSuite.init(init.gpa, init.io);
    defer suite.deinit();
    try suite.add("sgemm 64x64x64", benchSgemm64);
    try suite.add("sauvola 600x200", benchSauvola);
    try suite.add("card-strip clean 600x200", benchCardStrip);
    try suite.add("BiLSTM 128x32", bilstm);
    try suite.add("CTC beam 5, 128 frames", beam);
    try suite.add("FP32 page with TTA", fp32);
    try suite.add("INT8 page with TTA", int8);
    try suite.add("three-model page with TTA", ensemble);
    try suite.add("INT8 recurrent gates 1x1536x384", recurrentProjection);
    try suite.add("INT8 batched gates 64x256x64", batchedProjection);
    suite.setBaseline(out_path);
    try suite.run();
    std.mem.doNotOptimizeAway(sink);
}
