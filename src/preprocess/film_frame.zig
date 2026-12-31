//! Detect white canvas surrounding an embedded microfilm exposure.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const BBox = @import("../segment/types.zig").BBox;

// A film strip can be surrounded by a white PDF canvas. Counting the
// canvas in dark-bar projections turns an entire frame into one text line.
// Keep every non-white pixel and let the normal border mask handle the film.
pub fn bounds(img: GrayImage) ?BBox {
    if (img.width < 160 or img.height < 160) return null;
    var top: u32 = 0;
    while (top < img.height and std.mem.allEqual(u8, img.row(top), 255)) top += 1;
    if (top == 0 or img.height - top < 160) return null;
    var bottom = img.height;
    while (std.mem.allEqual(u8, img.row(bottom - 1), 255)) bottom -= 1;
    const height = bottom - top;
    if (bottom == img.height or height < 160) return null;

    var left = img.width;
    var right: u32 = 0;
    for (top..bottom) |y| {
        const row = img.row(@intCast(y));
        var x: u32 = 0;
        while (x < left and row[x] == 255) x += 1;
        left = x;
        x = img.width;
        while (x > right and row[x - 1] == 255) x -= 1;
        right = x;
        if (left == 0 or right == img.width) return null;
    }
    return exposure(img, left, right, top, bottom);
}

fn exposure(img: GrayImage, left: u32, right: u32, top: u32, bottom: u32) ?BBox {
    const height = bottom - top;
    const width = right - left;
    if (width < 160) return null;

    // Allow white counter digits and sprocket holes in the horizontal
    // bars. Require wide side bars as well, so a heading or a table alone
    // cannot change the input scale or the line padding.
    const depth = @max(12, height / 45);
    for ([_]u32{ top + depth / 2, top + depth - 1, bottom - depth, bottom - depth / 2 }) |y| {
        var dark: usize = 0;
        for (img.row(y)[left..right]) |v| dark += @intFromBool(v < 145);
        if (dark < width - width / 3) return null;
    }
    for ([_]u32{ top + height / 3, bottom - height / 3 }) |y| {
        const row = img.row(y)[left..right];
        const bar = @max(12, width / 45);
        if (!hasBar(row[0 .. width / 3], bar) or !hasBar(row[width - width / 3 ..], bar)) return null;
    }
    return .{ .x = left, .y = top, .w = width, .h = height };
}

/// Identify the gap between stacked cards before column detection
/// erases their dividers. Never cut or rescale the image here.
pub fn compactCardGap(gray: GrayImage, mask: GrayImage) ?u32 {
    const h = gray.height;
    const w = gray.width;
    // Taller pages already have a separate projection pass in XY cut.
    if (mask.width != w or mask.height != h) return null;
    if (h >= 1200 or h < 480 or w < 320 or w >= h) return null;
    if (exposure(gray, 0, w, 0, h) == null) return null;

    const specks = @max(2, w / 160);
    var first: u32 = h;
    var end: u32 = 0;
    var best: u32 = 0;
    var split: u32 = 0;
    var above: u64 = 0;
    var total: u64 = 0;
    for (0..h) |i| {
        const y: u32 = @intCast(i);
        const count = std.mem.countScalar(u8, mask.row(y), 0);
        if (count <= specks) continue;
        first = @min(first, y);
        const gap = y - end;
        const mid = end + gap / 2;
        // Require a substantial whitespace band near the physical
        // midpoint. Ignore the outer margins and sparse blank backs.
        if (gap > best and gap >= h / 20 and end >= h / 3 and y <= h - h / 3 and
            mid >= h / 2 - h / 12 and mid <= h / 2 + h / 12)
        {
            best = gap;
            split = mid;
            above = total;
        }
        total += count;
        end = y + 1;
    }
    if (split == 0 or first > h / 4 or end < h - h / 4) return null;
    if (@min(above, total - above) * 5 < total) return null;
    return split;
}

fn hasBar(row: []const u8, minimum: u32) bool {
    var run: u32 = 0;
    for (row) |v| {
        run = if (v < 145) run + 1 else 0;
        if (run >= minimum) return true;
    }
    return false;
}

test "film frame: white canvas preserves both columns and page coordinates" {
    const segment = @import("../segment/pageseg.zig").segment;
    const a = std.testing.allocator;
    var scan = try GrayImage.initFill(a, 480, 320, 10);
    defer scan.deinit(a);
    for (36..284) |y| @memset(scan.rowMut(@intCast(y))[38..442], 245);
    for (12..26) |y| @memset(scan.rowMut(@intCast(y))[180..236], 255);
    for ([_]u32{ 68, 140 }) |x| {
        for (x..x + 14) |y| {
            @memset(scan.rowMut(@intCast(y))[74..188], 20);
            @memset(scan.rowMut(@intCast(y))[300..390], 20);
        }
    }
    const control = try segment(a, scan, .{});
    defer control.deinit(a);
    try std.testing.expectEqual(4, control.lines.len);
    var sheet = try GrayImage.initFill(a, 720, 540, 255);
    defer sheet.deinit(a);
    for (0..scan.height) |y| @memcpy(sheet.rowMut(@intCast(y + 90))[110..590], scan.row(@intCast(y)));
    const result = try segment(a, sheet, .{});
    defer result.deinit(a);
    try std.testing.expectEqual(sheet.width, result.width);
    try std.testing.expectEqual(sheet.height, result.height);
    try std.testing.expectEqual(control.lines.len, result.lines.len);
    for (control.lines, result.lines) |original, padded| {
        var box = original.bbox;
        box.x += 110;
        box.y += 90;
        try std.testing.expectEqual(box, padded.bbox);
    }
}

test "film frame: preserve marginal ink, blank pages and ordinary table headings" {
    const a = std.testing.allocator;
    var page = try GrayImage.initFill(a, 440, 350, 255);
    defer page.deinit(a);
    try std.testing.expect(bounds(page) == null);
    for (40..66) |y| @memset(page.rowMut(@intCast(y))[50..390], 10);
    for (275..300) |y| @memset(page.rowMut(@intCast(y))[50..390], 10);
    // An ordinary table with thin side rules and dark headers.
    for (66..275) |y| {
        page.set(50, @intCast(y), 0);
        page.set(389, @intCast(y), 0);
    }
    try std.testing.expect(bounds(page) == null);
    for (66..275) |y| {
        @memset(page.rowMut(@intCast(y))[50..81], 10);
        @memset(page.rowMut(@intCast(y))[359..390], 10);
    }
    try std.testing.expectEqual(BBox{ .x = 50, .y = 40, .w = 340, .h = 260 }, bounds(page).?);
    page.set(56, 6, 240);
    try std.testing.expect(bounds(page) == null);
    page.set(56, 6, 255);
    page.set(0, 225, 251);
    try std.testing.expect(bounds(page) == null);
}

test "film frame: finish the upper card before reading a second two-column card" {
    const segment = @import("../segment/pageseg.zig").segment;
    const a = std.testing.allocator;
    var scan = try GrayImage.initFill(a, 640, 840, 18);
    defer scan.deinit(a);
    for (48..792) |y| @memset(scan.rowMut(@intCast(y))[60..580], 244);
    for ([_]usize{ 94, 462 }) |top| {
        for (0..7) |i| {
            const y = top + 44 * i;
            for (y..y + 16) |r| {
                @memset(scan.rowMut(@intCast(r))[100..255], 14);
                @memset(scan.rowMut(@intCast(r))[368..508], 14);
            }
        }
    }
    for ([_]bool{ false, true }) |rtl| {
        const result = try segment(a, scan, .{ .direction = if (rtl) .horizontal_rl else .horizontal_lr });
        defer result.deinit(a);
        try std.testing.expectEqual(28, result.lines.len);
        for (result.lines, 0..) |line, i| {
            try std.testing.expectEqual(i >= 14, line.bbox.y > 420);
            try std.testing.expectEqual((i % 14 >= 7) != rtl, line.bbox.x > 320);
        }
    }
}

test "film frame: require the film surround and substantial ink on both cards" {
    const a = std.testing.allocator;
    var gray = try GrayImage.initFill(a, 400, 600, 240);
    defer gray.deinit(a);
    var mask = try GrayImage.initFill(a, 400, 600, 255);
    defer mask.deinit(a);
    for ([_]usize{ 100, 350 }) |top| {
        for (top..top + 150) |y| @memset(mask.rowMut(@intCast(y))[80..320], 0);
    }
    try std.testing.expect(compactCardGap(gray, mask) == null);
    for (0..600) |y| {
        const row = gray.rowMut(@intCast(y));
        @memset(row[0..30], 20);
        @memset(row[370..], 20);
        if (y < 30 or y >= 570) @memset(row, 20);
    }
    try std.testing.expectEqual(300, compactCardGap(gray, mask).?);
    // A counter or a stray line at the bottom is not a second card.
    for (350..490) |y| @memset(mask.rowMut(@intCast(y)), 255);
    try std.testing.expect(compactCardGap(gray, mask) == null);
}
