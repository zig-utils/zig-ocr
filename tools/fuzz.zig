//! Deterministic fuzzing across every untrusted parser in zig-ocr:
//! PNG/JPEG/TIFF/BMP/PNM decoders, .safetensors, .mlmodel Protobuf, .traineddata, VGSL, and text cleanup.
const std = @import("std");
const ocr = @import("ocr");

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const iterations = if (args.len > 1) try std.fmt.parseInt(usize, args[1], 10) else 10_000;
    const seed = if (args.len > 2) try std.fmt.parseInt(u64, args[2], 10) else 0x5eed_5eed;

    try exerciseFixtures(a);
    var dispatches: [6]usize = @splat(0);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var buf: [512]u8 = undefined;

    for (0..iterations) |iter| {
        const len = rng.uintLessThan(usize, buf.len + 1);
        rng.bytes(buf[0..len]);
        const slice = buf[0..len];

        dispatches[iter % 6] += 1;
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
    std.debug.print("random dispatches [image, safetensors, CoreML, traineddata, VGSL, cleanup] {any}\n", .{dispatches});
    std.debug.print("fuzz: {d} cases, seed {d}, ok\n", .{ iterations, seed });
}

fn exerciseFixtures(a: std.mem.Allocator) !void {
    inline for (.{ "grey.png", "baseline.jpg", "rgb-be.tif", "pair.bmp", "bars.pgm" }) |name| {
        const bytes = @embedFile("image/fixtures/" ++ name);
        const fmt = ocr.image.detect.detectFormat(bytes);
        if (fmt == .unknown) return error.UnknownFixture;
        const original = try ocr.image.detect.loadGrayFromBytes(a, bytes);
        defer original.deinit(a);
        for ([_]bool{ false, true }) |png| {
            const encoded = if (png) try ocr.image.png.encodeGray(a, original) else try ocr.image.bmp_pnm.encodePgm(a, original);
            defer a.free(encoded);
            const restored = try ocr.image.detect.loadGrayFromBytes(a, encoded);
            defer restored.deinit(a);
            if (original.width != restored.width or original.height != restored.height or !std.mem.eql(u8, original.pixels, restored.pixels)) return error.RoundTripMismatch;
        }
        var rejected: usize = 0;
        for ([_]usize{ 8, bytes.len / 2 }) |n| {
            if (ocr.image.detect.loadGrayFromBytes(a, bytes[0..n])) |im| {
                im.deinit(a);
                return error.AcceptedPartialImage;
            } else |_| {
                rejected += 1;
            }
        }
        std.debug.print("{s} valid=1 truncated={d}\n", .{ @tagName(fmt), rejected });
    }
    inline for (.{ "safetensors", "mlmodel", "traineddata" }) |ext| {
        const name = "model/fixtures/letter." ++ ext;
        const bytes = @embedFile(name);
        var net = try ocr.model.hub.loadFromBytes(a, bytes, name);
        defer net.deinit(a);
        const img = try ocr.image.detect.loadGrayFromBytes(a, @embedFile("image/fixtures/bars.pgm"));
        defer img.deinit(a);
        const page = try ocr.recognize.Recognizer.recognizeImage(a, &.{&net}, img, .{ .threads = 1 });
        defer page.deinit(a);
        if (!std.mem.eql(u8, page.text, "a")) return error.InvalidFixture;
        const saved = try ocr.model.safetensors.saveToBytes(a, net, false);
        defer a.free(saved);
        var restored = try ocr.model.safetensors.loadFromBytes(a, saved);
        defer restored.deinit(a);
        const reread = try ocr.recognize.Recognizer.recognizeImage(a, &.{&restored}, img, .{ .threads = 1 });
        defer reread.deinit(a);
        if (!std.mem.eql(u8, page.text, reread.text)) return error.RoundTripMismatch;
        if (ocr.model.hub.loadFromBytes(a, bytes[0 .. bytes.len / 2], name)) |model| {
            var invalid = model;
            invalid.deinit(a);
            return error.AcceptedPartialModel;
        } else |_| {}
        std.debug.print("{s} valid=1 truncated=1 roundtrip=1\n", .{ext});
    }
}
