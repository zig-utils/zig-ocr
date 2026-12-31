//! Detect white canvas surrounding an embedded microfilm exposure.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const BBox = @import("../segment/types.zig").BBox;

// A white canvas resampled into 8-bit grayscale may vary by one
// quantization step. Use the same cutoff for all four projections.
pub const canvas_white = std.math.maxInt(u8) - 1;

// A film strip can be surrounded by a white PDF canvas. Counting the
// canvas in dark-bar projections turns an entire frame into one text line.
// Only remove the canvas after confirming the film geometry.
pub fn bounds(img: GrayImage) ?BBox {
    return (detect(img) orelse return null).box;
}

pub const Frame = struct { box: BBox, tilted: bool = false };

pub fn detect(img: GrayImage) ?Frame {
    if (img.width < 160 or img.height < 160) return null;
    var top: u32 = 0;
    while (top < img.height and std.mem.min(u8, img.row(top)) >= canvas_white) top += 1;
    if (top == 0 or img.height - top < 160) return null;
    var bottom = img.height;
    while (std.mem.min(u8, img.row(bottom - 1)) >= canvas_white) bottom -= 1;
    const height = bottom - top;
    if (bottom == img.height or height < 160) return null;

    var left = img.width;
    var right: u32 = 0;
    for (top..bottom) |y| {
        const row = img.row(@intCast(y));
        var x: u32 = 0;
        while (x < left and row[x] >= canvas_white) x += 1;
        left = x;
        x = img.width;
        while (x > right and row[x - 1] >= canvas_white) x -= 1;
        right = x;
        if (left == 0 or right == img.width) return null;
    }
    if (exposure(img, left, right, top, bottom)) |frame| return .{ .box = frame };
    const width = right - left;
    if (width < 160) return null;
    // A scan can be cropped through one or two sides of the film.
    // Without a complete surround, require uninterrupted dark bars
    // on adjacent sides. Test inside the antialiased canvas transition.
    const dx = @max(12, width / 45);
    const dy = @max(12, height / 45);
    const x0 = left + dx / 2;
    const x1 = right - dx / 2;
    const y0 = top + dy / 2;
    const y1 = bottom - dy / 2;
    const frame = BBox{ .x = left, .y = top, .w = width, .h = height };
    if ((solid(img, x0, x1, y0, top + dy) or solid(img, x0, x1, bottom - dy, y1)) and
        (solid(img, x0, left + dx, y0, y1) or solid(img, right - dx, x1, y0, y1))) return .{ .box = frame };

    // Rotated film has white wedges inside its axis-aligned bounds.
    // Two adjoining bars must follow perpendicular straight edges.
    const sides = [_]?Edge{ traceBar(img, frame, false, false), traceBar(img, frame, false, true) };
    const caps = [_]?Edge{ traceBar(img, frame, true, false), traceBar(img, frame, true, true) };
    for (sides) |s| {
        const side = s orelse continue;
        for (caps) |c| {
            const cap = c orelse continue;
            // Each displacement is the difference of two rounded samples.
            if (@abs(side.slope + cap.slope) > side.error_bound + cap.error_bound) continue;
            if (side.slope != 0 and cap.slope != 0 and !side.broken and !cap.broken) return .{ .box = frame, .tilted = true };
            // A short interruption is ambiguous unless two unbroken
            // parallel edges corroborate the perpendicular bar.
            if (parallel(sides) or parallel(caps)) return .{ .box = frame, .tilted = cap.slope != 0 and side.slope != 0 };
        }
    }
    return null;
}

const Edge = struct { slope: f64, error_bound: f64, broken: bool };

fn parallel(pair: [2]?Edge) bool {
    const a = pair[0] orelse return false;
    const b = pair[1] orelse return false;
    return !a.broken and !b.broken and @abs(a.slope - b.slope) <= a.error_bound + b.error_bound;
}

fn edgePixel(img: GrayImage, box: BBox, comptime horizontal: bool, i: u32, j: u32) u8 {
    return if (horizontal) img.at(box.x + i, box.y + j) else img.at(box.x + j, box.y + i);
}

// Measure the middle half of an edge to avoid the adjoining corners.
// Interpolate between its endpoints. Quantizing each intersection to
// a pixel can move the measured edge by one pixel from that line.
fn traceBar(img: GrayImage, box: BBox, comptime horizontal: bool, far: bool) ?Edge {
    const length = if (horizontal) box.w else box.h;
    const span = if (horizontal) box.h else box.w;
    // The inner half of a film bar must still be thicker than a form
    // rule on small scans. Keep the existing 12-pixel minimum.
    const depth = @max(12, span / 90);
    const start = length / 4;
    const end = length - start;
    var first: u32 = 0;
    var last: u32 = 0;
    for ([_]u32{ start, end }) |i| {
        var inset: u32 = 0;
        while (inset < span / 3 and edgePixel(img, box, horizontal, i, if (far) span - 1 - inset else inset) >= canvas_white) inset += 1;
        if (inset == span / 3) return null;
        if (i == start) first = inset else last = inset;
    }
    if (first == last) {
        // A straight edge must reach the bounds at both ends. A
        // marginal mark can otherwise enlarge the apparent canvas.
        if (first != 0) return null;
        const inset = @max(12, length / 45) / 2;
        for ([_]u32{ inset, length - inset - 1 }) |i| {
            if (edgePixel(img, box, horizontal, i, if (far) span - depth else depth - 1) >= canvas_white) return null;
        }
    } else {
        // Extrapolate to the nearer corner. Rounding at both sample
        // points permits at most two pixels of positive intercept.
        if (@min(first, last) > 2 + @max(first, last) / 3) return null;
    }
    var breaks: u32 = 0;
    const distance: f64 = @floatFromInt(end - start);
    const slope = (@as(f64, @floatFromInt(last)) - @as(f64, @floatFromInt(first))) / distance;
    for (start..end + 1) |i| {
        const pos = @as(f64, @floatFromInt(first)) + slope * @as(f64, @floatFromInt(i - start));
        const predicted: u32 = @intFromFloat(@round(pos));
        const along: u32 = @intCast(i);
        // Bracket the transition rather than scanning the white
        // triangle on every row.
        if (predicted >= 2) {
            const outer = predicted - 2;
            if (edgePixel(img, box, horizontal, along, if (far) span - 1 - outer else outer) < canvas_white) return null;
        }
        for (predicted + 2..predicted + depth) |j| {
            const offset: u32 = @intCast(j);
            if (edgePixel(img, box, horizontal, along, if (far) span - 1 - offset else offset) >= 145) {
                breaks += 1;
                if (breaks >= depth) return null;
                break;
            }
        }
    }
    return .{ .slope = if (far) -slope else slope, .error_bound = 1 / distance, .broken = breaks != 0 };
}

fn solid(img: GrayImage, x0: u32, x1: u32, y0: u32, y1: u32) bool {
    for (y0..y1) |y| for (img.row(@intCast(y))[x0..x1]) |px| {
        if (px >= 145) return false;
    };
    return true;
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
        @memset(page.rowMut(@intCast(y))[50..56], 10);
        @memset(page.rowMut(@intCast(y))[384..390], 10);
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

test "partial film on resampled canvas needs adjoining solid bars" {
    const a = std.testing.allocator;
    var sheet = try GrayImage.initFill(a, 480, 380, 255);
    defer sheet.deinit(a);
    const frame = BBox{ .x = 50, .y = 40, .w = 380, .h = 300 };
    for ([_]bool{ false, true }) |top| for ([_]bool{ false, true }) |left| {
        for (40..340) |y| @memset(sheet.rowMut(@intCast(y))[50..430], 230);
        // A row of interpolation rounding error reaches the canvas edge.
        @memset(sheet.rowMut(40)[0..50], 254);
        const y0: usize = if (top) 40 else 310;
        for (y0..y0 + 30) |y| @memset(sheet.rowMut(@intCast(y))[50..430], 15);
        try std.testing.expect(bounds(sheet) == null);
        const x: usize = if (left) 50 else 400;
        for (40..340) |y| @memset(sheet.rowMut(@intCast(y))[x..][0..30], 15);
        try std.testing.expectEqual(frame, bounds(sheet).?);
        // A gap in the side bar makes a table or heading ambiguous.
        @memset(sheet.rowMut(150)[x..][0..30], 230);
        try std.testing.expect(bounds(sheet) == null);
        const opposite: usize = if (top) 310 else 40;
        for (opposite..opposite + 30) |y| @memset(sheet.rowMut(@intCast(y))[50..430], 15);
        try std.testing.expectEqual(frame, bounds(sheet).?);
        for (150..165) |y| @memset(sheet.rowMut(@intCast(y))[x..][0..30], 230);
        try std.testing.expect(bounds(sheet) == null);
    };
}

test "a padded cropped film keeps the unpadded line boxes in source coordinates" {
    const segment = @import("../segment/pageseg.zig").segment;
    const a = std.testing.allocator;
    var scan = try GrayImage.initFill(a, 380, 300, 230);
    defer scan.deinit(a);
    for (0..300) |y| @memset(scan.rowMut(@intCast(y))[0..if (y < 35) @as(usize, 380) else 36], 15);
    for ([_]usize{ 84, 162 }) |top| for (top..top + 16) |y| {
        @memset(scan.rowMut(@intCast(y))[82..240], 20);
    };
    const reference = try segment(a, scan, .{});
    defer reference.deinit(a);
    try std.testing.expectEqual(2, reference.lines.len);
    var sheet = try GrayImage.initFill(a, 460, 360, 255);
    defer sheet.deinit(a);
    for (0..300) |y| @memcpy(sheet.rowMut(@intCast(y + 30))[40..420], scan.row(@intCast(y)));
    @memset(sheet.rowMut(30)[0..40], 254);
    const result = try segment(a, sheet, .{});
    defer result.deinit(a);
    try std.testing.expectEqual(reference.lines.len, result.lines.len);
    for (reference.lines, result.lines) |before, after| {
        var b = before.bbox;
        b.x += 40;
        b.y += 30;
        try std.testing.expectEqual(b, after.bbox);
    }
}

test "tilted film inside white canvas has no rectangular dark projection" {
    const a = std.testing.allocator;
    var sheet = try GrayImage.initFill(a, 640, 500, 255);
    defer sheet.deinit(a);
    for (70..430) |y| {
        @memset(sheet.rowMut(@intCast(y))[80..560], 230);
        @memset(sheet.rowMut(@intCast(y))[80..108], 15);
    }
    for (70..96) |y| @memset(sheet.rowMut(@intCast(y))[80..560], 15);
    for ([_]usize{ 170, 300 }) |y0| for (y0..y0 + 14) |y| {
        @memset(sheet.rowMut(@intCast(y))[170..260], 15);
        @memset(sheet.rowMut(@intCast(y))[275..375], 15);
    };
    for ([_]f32{ -4, 4 }) |angle| {
        const rotated = try @import("deskew.zig").rotateDegrees(a, sheet, angle, 255);
        defer rotated.deinit(a);
        try std.testing.expect(bounds(rotated) != null);
        const result = try @import("../segment/pageseg.zig").segment(a, rotated, .{ .mode = .column });
        defer result.deinit(a);
        try std.testing.expectEqual(2, result.lines.len);
        for (result.lines, [_]u32{ 177, 307 }) |line, y| {
            const b = line.bbox;
            try std.testing.expect(b.y <= y and b.y + b.h > y);
            try std.testing.expect(b.x > 120 and b.x + b.w < 420);
            const points = line.boundary orelse return error.MissingBoundary;
            try std.testing.expect((points[1].y - points[0].y) * angle > 0);
            try std.testing.expectEqual(@as(f32, @floatFromInt(b.x)), points[0].x);
            try std.testing.expectEqual(@as(f32, @floatFromInt(b.x + b.w)), points[1].x);
        }
    }
}

test "oblique strokes must belong to perpendicular film edges" {
    const a = std.testing.allocator;
    var sheet = try GrayImage.initFill(a, 480, 380, 255);
    defer sheet.deinit(a);
    // Both edges drift in the same direction, as on a skewed table.
    for (40..340) |y| for (50..430) |x| {
        const left = 50 + (y - 40) / 16;
        const top = 40 + (x - 50) / 16;
        if (x >= left and y >= top) sheet.set(@intCast(x), @intCast(y), if (x < left + 24 or y < top + 24) 10 else 230);
    };
    try std.testing.expect(bounds(sheet) == null);
}
