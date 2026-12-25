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
    for (70..115) |y| {
        for (80..360) |x| bench_img.set(@intCast(x), @intCast(y), 35);
    }

    var suite = bench.BenchmarkSuite.init(init.gpa, init.io);
    defer suite.deinit();
    try suite.add("sgemm 64x64x64", benchSgemm64);
    try suite.add("sauvola 600x200", benchSauvola);
    try suite.add("card-strip clean 600x200", benchCardStrip);
    suite.setBaseline(out_path);
    try suite.run();
    std.mem.doNotOptimizeAway(sink);
}
