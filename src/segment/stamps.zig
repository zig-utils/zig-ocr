//! Locate fixed-pitch runs on forms (serial numbers, dates, machine stamps).
//! A run is only a segmentation hypothesis. Letterpress labels can also be
//! periodic. The caller must classify the cells and check the two margins.
const std = @import("std");
const GrayImage = @import("../image/Image.zig").GrayImage;
const BBox = @import("types.zig").BBox;

pub const Options = struct {
    region: BBox,
    /// Estimated horizontal distance between consecutive glyph centres.
    pitch: u32,
    min_cells: u32 = 5,
    max_cells: u32 = 8,
};

pub const Cell = [140]u8;
pub const Run = struct {
    x: u32,
    y: u32,
    pitch: f32,
    score: f32,
    count: u32,
    cells: [12]Cell,
    before: Cell,
    after: Cell,
};

const Peak = struct {
    x: u32 = 0,
    y: u32 = 0,
    step: u32 = 0, // half pixels
    score: f32 = 0,
    count: u32 = 0,
    faded: bool = false,

    fn stronger(_: void, a: Peak, b: Peak) bool {
        if (a.faded != b.faded) return !a.faded;
        return a.score > b.score;
    }
};

// The working scale has a nominal pitch of 16 and a cap height of 20.
// Reward ink in both halves of the line, discount rules running past it.
fn project(img: GrayImage, y: u32, sums: []f32, comptime cap: i32) void {
    sums[0] = 0;
    for (0..img.width) |x| {
        var upper: i32 = 0;
        var lower: i32 = 0;
        var outside: i32 = 0;
        for (0..32) |j| {
            const v: i32 = @min(cap, 225 -| img.pixels[(y + j - 16) * img.width + x]);
            if (j < 6 or j >= 26) outside += v else if (j < 16) upper += v else lower += v;
        }
        sums[x + 1] = sums[x] + @as(f32, @floatFromInt(upper + lower + @min(upper, lower) - outside)) / cap;
    }
}

fn findPeak(sums: []const f32, y: u32, opts: Options) Peak {
    var best = Peak{};
    var step: u32 = 24;
    while (step <= 36) : (step += 1) {
        var offsets: [13]u32 = undefined;
        var factors: [12]f32 = undefined;
        offsets[0] = 0;
        for (1..opts.max_cells + 1) |i| {
            offsets[i] = (@as(u32, @intCast(i)) * step + 1) / 2;
            factors[i - 1] = 1 / @as(f32, @floatFromInt(offsets[i] - offsets[i - 1] - 3));
        }
        var x: u32 = 0;
        while (x + offsets[opts.min_cells] < sums.len) : (x += 1) {
            var score: f32 = 0;
            for (1..opts.max_cells + 1) |i| {
                const a = x + offsets[i - 1];
                const b = x + offsets[i];
                if (b >= sums.len) break;
                const ink = (sums[b - 1] - sums[a + 2]) * factors[i - 1];
                // A complete cell can touch the region boundary. Average the
                // visible edge samples only, without borrowing neighboring ink.
                const edge = if (a > 0 and b + 2 < sums.len)
                    (sums[b + 2] - sums[b - 1] + sums[a + 2] - sums[a - 1]) / 6
                else blk: {
                    const left = a -| 1;
                    const right = @min(b + 2, sums.len - 1);
                    const n = right - b + 1 + (a + 2 - left);
                    break :blk (sums[right] - sums[b - 1] + sums[a + 2] - sums[left]) / @as(f32, @floatFromInt(n));
                };
                const value = @min(7.5, ink) - 1.9 * @max(0, edge);
                if (value < 1.15) break;
                score += value;
                if (i >= opts.min_cells and score > best.score) {
                    best = .{ .x = x, .y = y, .count = @intCast(i), .step = step, .score = score };
                }
            }
        }
    }
    return best;
}

// 10x14 row-major ink samples, with 2x2 supersampling in each bin.
// Include context outside the run so a damaged end digit can be detected.
fn sample(img: GrayImage, peak: Peak, index: i32) Cell {
    var out: Cell = undefined;
    const step: i32 = @intCast(peak.step);
    const x0 = @as(i32, @intCast(peak.x)) * 80 + 40 * step * index;
    for (&out, 0..) |*dst, i| {
        var sum: u32 = 0;
        const col: i32 = @intCast(i % 10);
        const row: i32 = @intCast(i / 10);
        for ([_]i32{ 1, 3 }) |q| {
            const x = @divFloor(x0 + step * (4 * col + q) + 40, 80);
            if (x < 0 or x >= img.width) continue;
            for ([_]i32{ 1, 3 }) |r| {
                const y = @as(i32, @intCast(peak.y)) + @divFloor(step * (4 * row + r - 28) + 32, 64);
                sum += 227 -| img.at(@intCast(x), @intCast(y));
            }
        }
        dst.* = @intCast((sum + 2) / 4);
    }
    return out;
}

/// Return up to 16 distinct bands ranked by contrast class and score. Coordinates
/// refer to the input image (left edge and vertical centre). Caller owns slice.
pub fn detect(a: std.mem.Allocator, img: GrayImage, opts: Options) ![]Run {
    const box = opts.region;
    if (opts.min_cells < 3 or opts.max_cells > 12 or opts.min_cells > opts.max_cells or
        opts.pitch < 4 or opts.pitch > 1024 or box.x >= img.width or box.y >= img.height or
        box.w == 0 or box.h == 0 or box.w > img.width - box.x or box.h > img.height - box.y)
        return error.InvalidArgument;
    const w = (box.w * 16 + opts.pitch / 2) / opts.pitch;
    const h = (box.h * 16 + opts.pitch / 2) / opts.pitch;
    if (w < opts.min_cells * 12 or h < 32) return a.alloc(Run, 0);
    if (w > 4096 or h > 8192 or w * h > 4_000_000) return error.ImageTooLarge;
    const crop = try img.crop(a, box.x, box.y, box.w, box.h);
    defer crop.deinit(a);
    const working = if (opts.pitch == 16) crop else try crop.resizeBilinear(a, w, h);
    defer if (opts.pitch != 16) working.deinit(a);

    const sums = try a.alloc(f32, w + 1);
    defer a.free(sums);
    var peaks: std.ArrayList(Peak) = .empty;
    defer peaks.deinit(a);
    var y: u32 = 16;
    while (y + 16 <= h) : (y += 4) {
        project(working, y, sums, 225);
        const peak = findPeak(sums, y, opts);
        const span: f32 = @floatFromInt(opts.min_cells);
        if (peak.score > 2.8 * span) {
            try peaks.append(a, peak);
        } else {
            // Faded ink loses contrast unevenly. Limit the contribution of
            // dark pixels to distinguish it from the surrounding printed form.
            project(working, y, sums, 105);
            var faded = findPeak(sums, y, opts);
            if (faded.score > 2.5 * span) {
                // A contrast-enhanced grid may add a band, but it must
                // never suppress a stronger one on the same baseline.
                faded.faded = true;
                faded.score *= 105.0 / 225.0;
                try peaks.append(a, faded);
            }
        }
    }
    std.mem.sort(Peak, peaks.items, {}, Peak.stronger);
    var runs: std.ArrayList(Run) = .empty;
    errdefer runs.deinit(a);
    var centers: [16]u32 = undefined;
    outer: for (peaks.items) |p| {
        for (centers[0..runs.items.len]) |cy| {
            if (@max(cy, p.y) - @min(cy, p.y) < 17) continue :outer;
        }
        centers[runs.items.len] = p.y;
        var run: Run = .{
            .x = box.x + (p.x * opts.pitch + 8) / 16,
            .y = box.y + (p.y * opts.pitch + 8) / 16,
            .pitch = @as(f32, @floatFromInt(p.step * opts.pitch)) / 32,
            .count = p.count,
            .score = p.score,
            .cells = @splat(@splat(0)),
            .before = sample(working, p, -1),
            .after = sample(working, p, @intCast(p.count)),
        };
        for (0..p.count) |i| run.cells[i] = sample(working, p, @intCast(i));
        try runs.append(a, run);
        if (runs.items.len == centers.len) break;
    }
    return runs.toOwnedSlice(a);
}

test "stamps: separate stacked serials and ignore rules at multiple scales" {
    const a = std.testing.allocator;
    for ([_]u32{ 1, 2 }) |scale| {
        var img = try GrayImage.initFill(a, 232 * scale, 188 * scale, 255);
        defer img.deinit(a);
        for (0..img.height) |y| {
            for (0..img.width) |x| {
                const dx = x / scale;
                const dy = y / scale;
                if (dy == 80 or dx == 18) img.set(@intCast(x), @intCast(y), 0);
                if (dx < 48 or dx >= 160) continue;
                const col = dx % 16;
                if (col < 3 or col > 12) continue;
                if ((dy >= 34 and dy < 54) or (dy >= 130 and dy < 150))
                    img.set(@intCast(x), @intCast(y), 32);
            }
        }
        const runs = try detect(a, img, .{ .region = .{ .x = 8 * scale, .y = 8 * scale, .w = 208 * scale, .h = 164 * scale }, .pitch = 16 * scale });
        defer a.free(runs);
        try std.testing.expectEqual(2, runs.len);
        try std.testing.expect(runs[0].y != runs[1].y);
        for (runs) |r| {
            try std.testing.expectEqual(7, r.count);
            try std.testing.expect(r.x >= 46 * scale and r.x <= 50 * scale);
            try std.testing.expect(r.cells[0][75] > 120);
            try std.testing.expectEqual(0, r.after[75]);
        }
    }
}

test "stamps: recover a faded line without displacing a dark one" {
    const a = std.testing.allocator;
    var img = try GrayImage.initFill(a, 200, 164, 255);
    defer img.deinit(a);
    for (0..7) |i| {
        for (0..20) |dy| {
            for (0..7) |dx| {
                const x: u32 = @intCast(36 + i * 16 + dx);
                img.set(x, @intCast(34 + dy), 206);
                img.set(x, @intCast(106 + dy), 26);
            }
        }
    }
    const runs = try detect(a, img, .{ .region = .{ .x = 0, .y = 0, .w = 200, .h = 164 }, .pitch = 16 });
    defer a.free(runs);
    try std.testing.expectEqual(2, runs.len);
    try std.testing.expect(runs[0].y > 100 and runs[1].y < 60);
    try std.testing.expect(runs[0].score > runs[1].score);
    try std.testing.expectEqual(7, runs[1].count);
    // The classifier still sees the original ink levels.
    try std.testing.expectEqual(21, runs[1].cells[2][75]);
}

test "stamps: blank and invalid regions" {
    const a = std.testing.allocator;
    const img = try GrayImage.initFill(a, 140, 32, 255);
    defer img.deinit(a);
    var opts = Options{ .region = .{ .x = 0, .y = 0, .w = 140, .h = 32 }, .pitch = 16 };
    const empty = try detect(a, img, opts);
    defer a.free(empty);
    try std.testing.expectEqual(0, empty.len);
    opts.max_cells = 13;
    try std.testing.expectError(error.InvalidArgument, detect(a, img, opts));
    opts.max_cells = 8;
    opts.region.w = std.math.maxInt(u32);
    try std.testing.expectError(error.InvalidArgument, detect(a, img, opts));
}

test "stamps: an exact field crop need not include extra horizontal margins" {
    const a = std.testing.allocator;
    for ([_]u32{ 1, 2 }) |scale| {
        var img = try GrayImage.initFill(a, 144 * scale, 48 * scale, 255);
        defer img.deinit(a);
        for (0..img.height) |y| {
            if (y / scale < 14 or y / scale >= 34) continue;
            for (0..img.width) |x| {
                const col = (x / scale) % 16;
                if (col >= 2 and col < 14) img.set(@intCast(x), @intCast(y), 20);
            }
        }
        // The two neighboring glyphs are outside the requested field.
        const runs = try detect(a, img, .{
            .region = .{ .x = 16 * scale, .y = 0, .w = 112 * scale, .h = img.height },
            .pitch = 16 * scale,
        });
        defer a.free(runs);
        try std.testing.expectEqual(1, runs.len);
        try std.testing.expectEqual(7, runs[0].count);
        try std.testing.expectEqual(16 * scale, runs[0].x);
        try std.testing.expectEqual(@as(f32, @floatFromInt(16 * scale)), runs[0].pitch);
        try std.testing.expectEqual(0, runs[0].before[75]);
        try std.testing.expectEqual(0, runs[0].after[75]);
    }
}
