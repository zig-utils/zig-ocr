//! Half-open time interval in the channel-major CTC score matrix.
const std = @import("std");
const Range = @This();

start: usize,
end: usize,

// Replace only this interval, preserving both neighbors in every
// channel, including blank. A new pitch can change the frame count.
pub fn replace(self: Range, a: std.mem.Allocator, line: []const f32, region: []const f32, classes: usize) ![]f32 {
    if (classes == 0 or line.len % classes != 0 or region.len % classes != 0 or region.len == 0) return error.InvalidDimensions;
    const steps = line.len / classes;
    if (self.start >= self.end or self.end > steps) return error.InvalidDimensions;
    const block = region.len / classes;
    const width = steps - (self.end - self.start) + block;
    const out = try a.alloc(f32, classes * width);
    for (0..classes) |c| {
        const from = line[c * steps ..][0..steps];
        const row = out[c * width ..][0..width];
        @memcpy(row[0..self.start], from[0..self.start]);
        @memcpy(row[self.start..][0..block], region[c * block ..][0..block]);
        @memcpy(row[self.start + block ..], from[self.end..]);
    }
    return out;
}

test "an interior word can change pitch without moving scores between classes" {
    const a = std.testing.allocator;
    const field = Range{ .start = 1, .end = 3 };
    const line = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const data = try field.replace(a, &line, &.{ 10, 11 }, 2);
    defer a.free(data);
    try std.testing.expectEqualSlices(f32, &.{ 1, 10, 4, 5, 11, 8 }, data);
    try std.testing.expectError(error.InvalidDimensions, field.replace(a, &line, &.{10}, 2));
    try std.testing.expectError(error.InvalidDimensions, field.replace(a, &line, &.{ 1, 2, 3, 4 }, 4));
}

test "the isolated frames follow the separator in every CTC channel" {
    const a = std.testing.allocator;
    const field = Range{ .start = 2, .end = 3 };
    const data = try field.replace(a, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, &.{ 10, 11, 12, 13, 14, 15 }, 3);
    defer a.free(data);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 10, 11, 4, 5, 12, 13, 7, 8, 14, 15 }, data);
}
