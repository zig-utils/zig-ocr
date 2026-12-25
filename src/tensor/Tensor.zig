//! Contiguous 4D NCHW tensor primitives & FP16 / per-channel INT8 quantized weight storage.
const std = @import("std");

pub const QuantMode = enum(u8) {
    fp32 = 0,
    fp16 = 1,
    int8 = 2,
};

pub const Shape4 = struct {
    n: usize = 1,
    c: usize = 1,
    h: usize = 1,
    w: usize = 1,

    pub inline fn numel(self: Shape4) usize {
        return self.n * self.c * self.h * self.w;
    }
};

pub const Tensor = struct {
    shape: Shape4,
    data: []f32,

    pub fn init(allocator: std.mem.Allocator, shape: Shape4) !Tensor {
        const data = try allocator.alloc(f32, shape.numel());
        return .{ .shape = shape, .data = data };
    }

    pub fn initZero(allocator: std.mem.Allocator, shape: Shape4) !Tensor {
        const t = try init(allocator, shape);
        @memset(t.data, 0.0);
        return t;
    }

    pub fn deinit(self: Tensor, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
    }

    pub fn clone(self: Tensor, allocator: std.mem.Allocator) !Tensor {
        return .{ .shape = self.shape, .data = try allocator.dupe(f32, self.data) };
    }

    pub inline fn idx(self: Tensor, n: usize, c: usize, h: usize, w: usize) usize {
        return ((n * self.shape.c + c) * self.shape.h + h) * self.shape.w + w;
    }

    pub inline fn at(self: Tensor, n: usize, c: usize, h: usize, w: usize) f32 {
        return self.data[self.idx(n, c, h, w)];
    }

    pub inline fn ptr(self: *Tensor, n: usize, c: usize, h: usize, w: usize) *f32 {
        return &self.data[self.idx(n, c, h, w)];
    }
};

/// Per-output-row symmetric INT8 quantized weight matrix `[rows, cols]`.
/// Matches both `zig-ocr` runtime quantization and Tesseract `tessdata_fast` weights!
pub const QuantInt8Matrix = struct {
    rows: usize,
    cols: usize,
    weights: []i8,
    scales: []f32,

    pub fn quantizeFromF32(allocator: std.mem.Allocator, src: []const f32, rows: usize, cols: usize) !QuantInt8Matrix {
        std.debug.assert(src.len == rows * cols);
        const weights = try allocator.alloc(i8, rows * cols);
        errdefer allocator.free(weights);
        const scales = try allocator.alloc(f32, rows);
        errdefer allocator.free(scales);

        for (0..rows) |r| {
            const row = src[r * cols .. (r + 1) * cols];
            var max_abs: f32 = 0.0;
            for (row) |v| {
                const a = @abs(v);
                if (a > max_abs) max_abs = a;
            }
            const scale: f32 = if (max_abs > 1e-12) max_abs / 127.0 else 1.0;
            const inv: f32 = if (max_abs > 1e-12) 127.0 / max_abs else 0.0;
            scales[r] = scale;
            const dst = weights[r * cols .. (r + 1) * cols];
            for (0..cols) |c| {
                const q: i32 = @intFromFloat(std.math.clamp(@round(row[c] * inv), -127.0, 127.0));
                dst[c] = @intCast(q);
            }
        }
        return .{ .rows = rows, .cols = cols, .weights = weights, .scales = scales };
    }

    pub fn dequantizeToF32(self: QuantInt8Matrix, allocator: std.mem.Allocator) ![]f32 {
        const out = try allocator.alloc(f32, self.rows * self.cols);
        for (0..self.rows) |r| {
            const s = self.scales[r];
            const src = self.weights[r * self.cols .. (r + 1) * self.cols];
            const dst = out[r * self.cols .. (r + 1) * self.cols];
            for (0..self.cols) |c| dst[c] = @as(f32, @floatFromInt(src[c])) * s;
        }
        return out;
    }

    pub fn deinit(self: QuantInt8Matrix, allocator: std.mem.Allocator) void {
        allocator.free(self.weights);
        allocator.free(self.scales);
    }
};

/// FP16 compressed weight buffer (halves memory bandwidth & footprint).
pub const QuantFp16Buffer = struct {
    data: []f16,

    pub fn fromF32(allocator: std.mem.Allocator, src: []const f32) !QuantFp16Buffer {
        const dst = try allocator.alloc(f16, src.len);
        for (src, 0..) |v, i| dst[i] = @floatCast(v);
        return .{ .data = dst };
    }

    pub fn toF32(self: QuantFp16Buffer, allocator: std.mem.Allocator) ![]f32 {
        const dst = try allocator.alloc(f32, self.data.len);
        for (self.data, 0..) |v, i| dst[i] = @floatCast(v);
        return dst;
    }

    pub fn deinit(self: QuantFp16Buffer, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
    }
};

/// Xavier / Glorot uniform initialization for reproducible training.
pub fn initXavierUniform(rng: std.Random, data: []f32, fan_in: usize, fan_out: usize) void {
    const limit: f32 = @sqrt(6.0 / @as(f32, @floatFromInt(@max(1, fan_in + fan_out))));
    for (data) |*v| {
        v.* = (rng.float(f32) * 2.0 - 1.0) * limit;
    }
}

test "QuantInt8Matrix and QuantFp16Buffer round-trip accurately" {
    const a = std.testing.allocator;
    const src = [_]f32{ -1.0, -0.5, 0.25, 0.75, 2.0, -0.1, 0.0, 1.5 };
    const q8 = try QuantInt8Matrix.quantizeFromF32(a, &src, 2, 4);
    defer q8.deinit(a);
    const back8 = try q8.dequantizeToF32(a);
    defer a.free(back8);
    for (src, back8) |x, y| try std.testing.expectApproxEqAbs(x, y, 0.02);

    const q16 = try QuantFp16Buffer.fromF32(a, &src);
    defer q16.deinit(a);
    const back16 = try q16.toF32(a);
    defer a.free(back16);
    for (src, back16) |x, y| try std.testing.expectApproxEqAbs(x, y, 1e-3);
}
