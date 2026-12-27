//! Workers publish one failure. Only the claiming thread writes the payload.
//! The caller joins all workers before reading it.
const std = @import("std");
const Failure = @This();
claimed: std.atomic.Value(bool) = .init(false),
index: usize = 0,
err: anyerror = error.Unexpected,

pub fn record(self: *Failure, index: usize, err: anyerror) void {
    if (!self.claimed.swap(true, .monotonic)) {
        self.index = index;
        self.err = err;
    }
}
pub fn stopped(self: *const Failure) bool {
    return self.claimed.load(.monotonic);
}
pub fn check(self: *const Failure) !void {
    if (self.stopped()) {
        std.log.debug("worker item {d} failed with {s}", .{ self.index, @errorName(self.err) });
        return self.err;
    }
}
