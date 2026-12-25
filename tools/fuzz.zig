//! Deterministic fuzzing across every untrusted parser in zig-ocr:
//! PNG/JPEG/TIFF/BMP/PNM decoders, .safetensors, .mlmodel Protobuf, .traineddata, VGSL, and text cleanup.
const std = @import("std");
const ocr = @import("ocr");

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const iterations = if (args.len > 1) try std.fmt.parseInt(usize, args[1], 10) else 10_000;
    const seed = if (args.len > 2) try std.fmt.parseInt(u64, args[2], 10) else 0x5eed_5eed;

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var buf: [512]u8 = undefined;

    for (0..iterations) |iter| {
        const len = rng.uintLessThan(usize, buf.len + 1);
        rng.bytes(buf[0..len]);
        const slice = buf[0..len];

        switch (iter % 6) {
            0 => {
                if (ocr.image.detect.loadGrayFromBytes(a, slice)) |im| im.deinit(a) else |_| {}
            },
            1 => {
                if (ocr.model.safetensors.loadFromBytes(a, slice)) |*net| {
                    var n = net.*;
                    n.deinit(a);
                } else |_| {}
            },
            2 => {
                if (ocr.model.mlmodel.loadFromBytes(a, slice)) |*net| {
                    var n = net.*;
                    n.deinit(a);
                } else |_| {}
            },
            3 => {
                if (ocr.model.traineddata.loadFromBytes(a, slice)) |*net| {
                    var n = net.*;
                    n.deinit(a);
                } else |_| {}
            },
            4 => {
                if (ocr.model.vgsl.parse(a, slice)) |p| p.deinit(a) else |_| {}
            },
            5 => {
                if (ocr.recognize.postprocess.cleanFormNameReading(a, slice)) |s| a.free(s) else |_| {}
            },
            else => unreachable,
        }
    }
    std.debug.print("fuzz: {d} cases, seed {d}, ok\n", .{ iterations, seed });
}
