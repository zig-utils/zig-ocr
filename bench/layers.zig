//! Emit the prepared input and every layer output for bench/layers.py.
const std = @import("std");
const ocr = @import("ocr");
const Tensor = ocr.tensor.Tensor.Tensor;

fn emit(out: *std.Io.Writer, t: Tensor) !void {
    for ([_]usize{ t.shape.n, t.shape.c, t.shape.h, t.shape.w }) |v| try out.writeInt(u32, @intCast(v), .little);
    try out.writeAll(std.mem.sliceAsBytes(t.data));
}

// Replay a captured NCHW tensor from any layer boundary. This isolates
// recurrent arithmetic from image normalization and convolution padding.
fn loadTensor(a: std.mem.Allocator, io: std.Io, path: []const u8) !Tensor {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(256 * 1024 * 1024));
    defer a.free(raw);
    if (raw.len < 16) return error.InvalidTensor;
    var dims: [4]usize = undefined;
    var bytes: usize = @sizeOf(f32);
    for (&dims, 0..) |*dim, i| {
        dim.* = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
        if (dim.* == 0) return error.InvalidTensor;
        bytes = try std.math.mul(usize, bytes, dim.*);
    }
    if (bytes != raw.len - 16) return error.InvalidTensor;
    const t = try Tensor.init(a, .{ .n = dims[0], .c = dims[1], .h = dims[2], .w = dims[3] });
    @memcpy(std.mem.sliceAsBytes(t.data), raw[16..]);
    return t;
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len == 0) return error.MissingProgramName;
    const int8 = std.mem.eql(u8, args[args.len - 1], "--int8");
    const count = args.len - @as(usize, @intFromBool(int8));
    if (count != 3 and count != 4) return error.ExpectedModelAndImageOrTensor;
    const start = if (count == 4) try std.fmt.parseInt(usize, args[3], 10) else 0;
    var net = try ocr.model.hub.loadFromFile(a, init.io, args[1]);
    defer net.deinit(a);
    if (int8) {
        try net.quantizeInt8(a);
        net.dropRedundantFp32Weights(a);
    }
    if (start >= net.layers.len) return error.InvalidLayer;
    var buf: [16384]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &buf);
    const out = &stdout.interface;
    var cur = if (count == 4) try loadTensor(a, init.io, args[2]) else blk: {
        const img = try ocr.image.detect.loadGrayFromFile(a, init.io, args[2]);
        defer img.deinit(a);
        break :blk (try ocr.recognize.Recognizer.lineToInputTensorDetailed(a, &net, img)).tensor;
    };
    defer cur.deinit(a);
    try emit(out, cur);
    var single = net;
    for (start..net.layers.len) |i| {
        const channels = switch (net.layers[i]) {
            .conv2d => |c| c.spec.in_c,
            .lstm => |r| r.fwd.input_size,
            .linear => |l| l.in_c,
            .groupnorm => |g| g.gamma.len,
            else => cur.shape.c,
        };
        if (cur.shape.c != channels) return error.InvalidChannelCount;
        single.layers = net.layers[i..][0..1];
        const next = try single.forward(a, cur, null);
        cur.deinit(a);
        cur = next.logits;
        try emit(out, cur);
    }
    try out.flush();
}
