//! High-water mark of requested heap bytes for a single-threaded workload.
const std = @import("std");
const Self = @This();
const Alignment = std.mem.Alignment;
parent: std.mem.Allocator,
live: usize = 0,
peak: usize = 0,
allocations: usize = 0,

pub fn allocator(self: *Self) std.mem.Allocator {
    return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .free = free, .resize = resize, .remap = remap } };
}
fn account(self: *Self, old: usize, new: usize) void {
    self.live = self.live - old + new;
    self.peak = @max(self.peak, self.live);
}
fn alloc(ctx: *anyopaque, n: usize, alignment: Alignment, ra: usize) ?[*]u8 {
    const self: *Self = @ptrCast(@alignCast(ctx));
    const p = self.parent.rawAlloc(n, alignment, ra) orelse return null;
    self.account(0, n);
    self.allocations += 1;
    return p;
}
fn free(ctx: *anyopaque, b: []u8, alignment: Alignment, ra: usize) void {
    const self: *Self = @ptrCast(@alignCast(ctx));
    self.parent.rawFree(b, alignment, ra);
    self.account(b.len, 0);
}
fn resize(ctx: *anyopaque, b: []u8, alignment: Alignment, n: usize, ra: usize) bool {
    const self: *Self = @ptrCast(@alignCast(ctx));
    if (!self.parent.rawResize(b, alignment, n, ra)) return false;
    self.account(b.len, n);
    return true;
}
fn remap(ctx: *anyopaque, b: []u8, alignment: Alignment, n: usize, ra: usize) ?[*]u8 {
    const self: *Self = @ptrCast(@alignCast(ctx));
    const p = self.parent.rawRemap(b, alignment, n, ra) orelse return null;
    self.account(b.len, n);
    return p;
}
