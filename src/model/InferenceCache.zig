//! Bounded FIFO for a single immutable, resident C model. The cached value
//! precedes CTC. Lexicons, beam search, alternate views, confidence scoring
//! and all source/position metadata are computed anew on every call.
const std = @import("std");
const Tensor = @import("../tensor/Tensor.zig").Tensor;
const Shape = @import("../tensor/Tensor.zig").Shape4;
const Self = @This();

const Entry = struct {
    key: u64,
    parallel: bool,
    shape: Shape,
    output: Shape,
    // One allocation for the complete input and raw logits.
    data: []f32,
};

owner: *const anyopaque,
allocator: std.mem.Allocator,
limit: usize,
used: usize = 0,
start: usize = 0,
count: usize = 0,
entries: [512]Entry = undefined,
busy: std.atomic.Value(bool) = .init(false),
hits: std.atomic.Value(u64) = .init(0),

pub fn create(a: std.mem.Allocator, model: *const anyopaque, bytes: usize) !*Self {
    const self = try a.create(Self);
    self.* = .{ .owner = model, .allocator = a, .limit = bytes };
    return self;
}

pub fn destroy(self: *Self) void {
    while (self.count > 0) self.evict();
    self.allocator.destroy(self);
}

fn evict(self: *Self) void {
    const data = self.entries[self.start].data;
    self.used -= std.mem.sliceAsBytes(data).len;
    self.allocator.free(data);
    self.start = (self.start + 1) % self.entries.len;
    self.count -= 1;
}

pub fn keyFor(self: *const Self, model: *const anyopaque, input: Tensor) ?u64 {
    if (self.owner != model or input.data.len > self.limit / @sizeOf(f32)) return null;
    return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(input.data));
}

fn find(self: *Self, key: u64, input: Tensor, parallel: bool) ?Tensor {
    for (0..self.count) |i| {
        const e = &self.entries[(self.start + i) % self.entries.len];
        if (e.key != key or e.parallel != parallel or !std.meta.eql(e.shape, input.shape)) continue;
        // A hash match never authorizes reuse. Include signed zeros and
        // NaN payloads in the comparison, and never borrow the caller's data.
        if (input.data.len != e.data.len - e.output.numel()) continue;
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(input.data), std.mem.sliceAsBytes(e.data[0..input.data.len]))) continue;
        return .{ .shape = e.output, .data = e.data[input.data.len..] };
    }
    return null;
}

// Contention costs a cache miss. Never block inference behind another
// worker or hold this flag across a forward pass.
pub fn lookup(self: *Self, a: std.mem.Allocator, key: u64, input: Tensor, parallel: bool) ?Tensor {
    if (self.busy.swap(true, .acquire)) return null;
    defer self.busy.store(false, .release);
    const stored = self.find(key, input, parallel) orelse return null;
    const copy = stored.clone(a) catch return null;
    _ = self.hits.fetchAdd(1, .monotonic);
    return copy;
}

pub fn insert(self: *Self, key: u64, input: Tensor, parallel: bool, output: Tensor) void {
    const capacity = self.limit / @sizeOf(f32);
    if (input.data.len > capacity or output.data.len > capacity - input.data.len) return;
    if (self.busy.swap(true, .acquire)) return;
    defer self.busy.store(false, .release);
    if (self.find(key, input, parallel) != null) return;
    const size = input.data.len + output.data.len;
    const bytes = size * @sizeOf(f32);
    while (self.count == self.entries.len or self.used > self.limit - bytes) self.evict();
    const data = self.allocator.alloc(f32, size) catch return;
    @memcpy(data[0..input.data.len], input.data);
    @memcpy(data[input.data.len..], output.data);
    self.entries[(self.start + self.count) % self.entries.len] = .{
        .key = key,
        .shape = input.shape,
        .parallel = parallel,
        .output = output.shape,
        .data = data,
    };
    self.used += bytes;
    self.count += 1;
}

test "same hash still requires the complete tensor, execution mode and shape" {
    const a = std.testing.allocator;
    var first: u8 = 0;
    var second: u8 = 0;
    const c = try Self.create(a, &first, 36);
    defer c.destroy();
    const x = try Tensor.initZero(a, .{ .w = 2 });
    defer x.deinit(a);
    const y = try Tensor.initZero(a, .{});
    defer y.deinit(a);
    y.data[0] = 11;
    const k = c.keyFor(&first, x).?;
    try std.testing.expect(c.keyFor(&second, x) == null);
    c.insert(k, x, false, y);
    y.data[0] = 42;
    x.data[0] = -0.0;
    try std.testing.expect(c.lookup(a, k, x, false) == null);
    x.data[0] = 0;
    try std.testing.expect(c.lookup(a, k, x, true) == null);
    try std.testing.expect(c.lookup(a, k, .{ .shape = .{ .c = 2 }, .data = x.data }, false) == null);
    c.busy.store(true, .release);
    try std.testing.expect(c.lookup(a, k, x, false) == null);
    c.insert(k, x, true, y);
    c.busy.store(false, .release);
    for (0..2) |_| {
        const copy = c.lookup(a, k, x, false).?;
        defer copy.deinit(a);
        try std.testing.expectEqual(@as(f32, 11), copy.data[0]);
        copy.data[0] = -1;
    }
    try std.testing.expectEqual(1, c.count);
    try std.testing.expectEqual(2, c.hits.load(.monotonic));
}

test "bounded FIFO wraps repeatedly and rejects oversize frames" {
    const a = std.testing.allocator;
    var owner: u8 = 0;
    const c = try Self.create(a, &owner, 25);
    defer c.destroy();
    const x = try Tensor.initZero(a, .{ .h = 2 });
    defer x.deinit(a);
    const y = try Tensor.initZero(a, .{});
    defer y.deinit(a);
    for (0..1100) |i| {
        x.data[0] = @floatFromInt(i);
        const k = c.keyFor(&owner, x).?;
        c.insert(k, x, false, y);
        c.insert(k, x, false, y);
        try std.testing.expect(c.used <= c.limit);
    }
    try std.testing.expectEqual(2, c.count);
    x.data[0] = 1097;
    try std.testing.expect(c.lookup(a, c.keyFor(&owner, x).?, x, false) == null);
    x.data[0] = 1098;
    const result = c.lookup(a, c.keyFor(&owner, x).?, x, false).?;
    defer result.deinit(a);
    const huge = try Tensor.initZero(a, .{ .w = 7 });
    defer huge.deinit(a);
    try std.testing.expect(c.keyFor(&owner, huge) == null);
    c.insert(1, x, true, huge);
    try std.testing.expectEqual(2, c.count);
    try std.testing.expectEqual(24, c.used);
}
