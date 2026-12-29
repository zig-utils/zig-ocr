//! Emit the prepared input and every layer output for bench/layers.py.
const std = @import("std");
const ocr = @import("ocr");
const Tensor = ocr.tensor.Tensor.Tensor;

fn emit(out: *std.Io.Writer, t: Tensor) !void {
    for ([_]usize{ t.shape.n, t.shape.c, t.shape.h, t.shape.w }) |v| try out.writeInt(u32, @intCast(v), .little);
    try out.writeAll(std.mem.sliceAsBytes(t.data));
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 3) return error.ExpectedModelAndImage;
    var net = try ocr.model.hub.loadFromFile(a, init.io, args[1]);
    defer net.deinit(a);
    const img = try ocr.image.detect.loadGrayFromFile(a, init.io, args[2]);
    defer img.deinit(a);
    var buf: [16384]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &buf);
    const out = &stdout.interface;
    var cur = (try ocr.recognize.Recognizer.lineToInputTensorDetailed(a, &net, img)).tensor;
    defer cur.deinit(a);
    try emit(out, cur);
    var single = net;
    for (0..net.layers.len) |i| {
        single.layers = net.layers[i..][0..1];
        const next = try single.forward(a, cur, null);
        cur.deinit(a);
        cur = next.logits;
        try emit(out, cur);
    }
    try out.flush();
}
