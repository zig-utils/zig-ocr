//! Estimate the paper above and below a baseline line independently.
//! A tight box can put the capitals against the network's top row,
//! while a large one-sided margin can shrink and displace the entire line.
const std = @import("std");
const Image = @import("../image/Image.zig");
const GrayImage = Image.GrayImage;

const Band = @import("line_band.zig").Band;
const BBox = @import("../segment/types.zig").BBox;

// Never crop a detached mark to center the line. On large scans, allow
// isolated dust up to two pixels across, separated by blank rows.
fn hasMarks(rows: []const u32, height: u32) bool {
    var connected: u32 = 0;
    for (rows) |count| {
        connected = if (count == 0) 0 else connected + count;
        if (connected > @min(2, height / 20)) return true;
    }
    return false;
}

// At low resolution a single faint pixel can be a stroke. Preserve
// the whole strip and complete the three rows of paper needed for the
// support of the Lanczos-3 kernel on each side of the ink.
fn smallContext(a: std.mem.Allocator, src: GrayImage, box: BBox) !?Band {
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    if (hi - lo < 32) return null;
    var edges: u64 = 0;
    for (src.row(0), src.row(src.height - 1)) |top, bottom| edges += @as(u16, top) + bottom;
    const mid = (@as(u64, lo) + hi) * src.width;
    if (edges == mid) return null;
    const paper = if (edges > mid) hi else lo;
    const tolerance = (hi - lo) / 16;
    var first = src.height;
    var end: u32 = 0;
    for (0..src.height) |y| {
        const row: u32 = @intCast(y);
        for (src.row(row)) |px| {
            if (@abs(@as(i16, paper) - px) <= tolerance) continue;
            first = @min(first, row);
            end = row + 1;
            break;
        }
    }
    if (end -| first < 3) return null;
    const above = 3 -| first;
    const below = 3 -| (src.height - end);
    if (above + below == 0) return null;
    _ = Image.validateDimensions(src.width, src.height + above + below) catch return null;
    return .{ .image = try src.pad(a, 0, above, 0, below, paper), .box = box };
}

pub fn centered(a: std.mem.Allocator, src: GrayImage, box: BBox) !?Band {
    if (src.height < 4 or src.width < src.height) return null;
    if (src.height < 16) return smallContext(a, src, box);
    const lo, const hi = std.mem.minMax(u8, src.pixels);
    if (hi - lo < 32) return null;
    const sum = @as(u16, lo) + hi;
    var total: u64 = 0;
    for (src.pixels) |v| total += v;
    const dark = 2 * total >= @as(u64, sum) * src.pixels.len;
    const rows = try a.alloc(u32, src.height);
    defer a.free(rows);
    var first = src.height;
    var end: u32 = 0;
    for (rows, 0..) |*count, y| {
        const row: u32 = @intCast(y);
        count.* = 0;
        for (src.row(row)) |v| count.* += @intFromBool((v <= sum / 2) == dark);
        if (count.* <= @max(1, src.width / 500)) continue;
        first = @min(first, row);
        end = row + 1;
    }
    const height = end -| first;
    if (height < 12) return null;
    // A second line or detached heading can leave a valley in the middle.
    // Require substantial ink throughout the middle half of the type.
    for (rows[first + height / 4 .. end - height / 4]) |count| {
        if (16 * count < src.width or 4 * count >= 3 * src.width) return null;
    }
    // Keep the ink band at about three quarters of the normalized height.
    const margin = (height + 3) / 6;
    const top = first -| margin;
    const bottom = @min(end + margin, src.height);
    const above = margin -| first;
    const out_h = height + 2 * margin;
    if (top == 0 and above == 0 and out_h == src.height) return null;
    if (hasMarks(rows[0..top], height) or hasMarks(rows[bottom..], height)) return null;
    _ = Image.validateDimensions(src.width, out_h) catch return null;
    const result = try GrayImage.initFill(a, src.width, out_h, if (dark) hi else lo);
    @memcpy(result.pixels[above * src.width ..][0 .. (bottom - top) * src.width], src.pixels[top * src.width .. bottom * src.width]);
    // Synthetic paper has no page coordinates. Project only the retained
    // source rows, rounding the upper and lower boundaries outwards.
    const y0 = @as(u64, top) * box.h / src.height;
    const y1 = (@as(u64, bottom) * box.h + src.height - 1) / src.height;
    var mapped = box;
    mapped.y +|= @intCast(y0);
    mapped.h = @intCast(y1 - y0);
    return .{ .image = result, .box = mapped };
}

test "baseline context balances tight and asymmetric margins on either polarity" {
    const a = std.testing.allocator;
    var src = try GrayImage.init(a, 80, 36);
    defer src.deinit(a);
    const box: BBox = .{ .x = 11, .y = 8, .w = 160, .h = 73 };
    for ([_]u8{ 0, 255 }) |ink| {
        const paper = 255 - ink;
        @memset(src.pixels, paper);
        for (12..36) |y| {
            for (0..8) |i| @memset(src.rowMut(@intCast(y))[i * 10 ..][0..4], ink);
        }
        const line = (try centered(a, src, box)).?;
        defer line.image.deinit(a);
        try std.testing.expectEqual(32, line.image.height);
        try std.testing.expectEqual(24, line.box.y);
        try std.testing.expectEqual(57, line.box.h);
        try std.testing.expectEqual(box.x, line.box.x);
        try std.testing.expectEqual(box.w, line.box.w);
        try std.testing.expectEqualSlices(u8, src.pixels[12 * 80 ..], line.image.pixels[4 * 80 .. 28 * 80]);
        try std.testing.expect(std.mem.allEqual(u8, line.image.row(31), paper));
        try std.testing.expect(try centered(a, line.image, box) == null);
    }
}

test "baseline context rejects a second band and protects sparse edge marks" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 128, 40, 255);
    defer src.deinit(a);
    const box: BBox = .{ .x = 0, .y = 0, .w = 128, .h = 40 };
    for (14..40) |y| @memset(src.rowMut(@intCast(y))[50..90], 0);
    try std.testing.expect(!hasMarks(&.{ 0, 1, 1, 0, 2 }, 48));
    try std.testing.expect(hasMarks(&.{ 1, 1, 1 }, 48));
    for (1..5) |y| src.rowMut(@intCast(y))[50] = 0;
    try std.testing.expect(try centered(a, src, box) == null);
    @memset(src.pixels[0 .. 14 * 128], 255);
    @memset(src.rowMut(26), 255);
    try std.testing.expect(try centered(a, src, box) == null);
}

test "small baseline strips complete the filter support around faint ink without moving the box" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 24, 9, 240);
    defer src.deinit(a);
    const box: BBox = .{ .x = 7, .y = 21, .w = 96, .h = 36 };
    for (2..8) |y| @memset(src.rowMut(@intCast(y))[5..15], 20);
    src.rowMut(0)[3] = 220;
    for (0..2) |_| {
        const band = (try centered(a, src, box)).?;
        defer band.image.deinit(a);
        try std.testing.expectEqual(box, band.box);
        try std.testing.expectEqual(14, band.image.height);
        try std.testing.expectEqualSlices(u8, src.pixels, band.image.pixels[3 * 24 ..][0..src.pixels.len]);
        try std.testing.expect(std.mem.allEqual(u8, band.image.row(0), src.pixels[0]));
        try std.testing.expect(std.mem.allEqual(u8, band.image.row(13), src.pixels[0]));
        try std.testing.expect(try centered(a, band.image, box) == null);
        for (src.pixels) |*px| px.* = 255 - px.*;
    }
}

test "small baseline strips need an unambiguous margin and a body of ink" {
    const a = std.testing.allocator;
    var src = try GrayImage.initFill(a, 32, 8, 255);
    defer src.deinit(a);
    const box: BBox = .{ .x = 0, .y = 0, .w = 32, .h = 8 };
    @memset(src.rowMut(0), 0);
    @memset(src.rowMut(4), 0);
    try std.testing.expect(try centered(a, src, box) == null);
    @memset(src.rowMut(0), 255);
    try std.testing.expect(try centered(a, src, box) == null);
}
