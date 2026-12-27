//! Unified layout segmentation types (compatible with both Kraken `Segmentation`
//! and Tesseract word/line/block TSV geometry).
const std = @import("std");
const Point = @import("../preprocess/dewarp.zig").Point;

pub const TextDirection = enum {
    horizontal_lr,
    horizontal_rl,
    vertical_lr,
    vertical_rl,
};

pub const PageSegMode = enum(u8) {
    /// Single pre-cropped text line (Tesseract `--psm 7` / Kraken direct line).
    line = 0,
    /// Single column of variable-size lines (Tesseract `--psm 4`, great for form labels).
    column = 1,
    /// Alias of column, accepting the uniform-block PSM 6 spelling.
    block = 2,
    /// Sparse text scattered across card/page (Tesseract `--psm 11`).
    sparse = 3,
    /// Full automatic multi-column layout analysis (Kraken `pageseg`).
    auto = 4,
    /// Automatic XY cut plus sparse detection.
    multi = 5,
};

pub const BBox = struct {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
};

pub const WordBox = struct {
    text: []u8,
    conf: u8, // 0..100
    bbox: BBox,
    line_idx: u32 = 0,

    pub fn deinit(self: WordBox, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
    }
};

pub const TextLine = struct {
    id: u32,
    bbox: BBox,
    baseline: ?[]Point = null,
    boundary: ?[]Point = null,
    direction: TextDirection = .horizontal_lr,

    pub fn deinit(self: TextLine, allocator: std.mem.Allocator) void {
        if (self.baseline) |b| allocator.free(b);
        if (self.boundary) |b| allocator.free(b);
    }
};

pub const Segmentation = struct {
    width: u32,
    height: u32,
    direction: TextDirection = .horizontal_lr,
    lines: []TextLine,
    neural_fallback: bool = false,

    pub fn deinit(self: Segmentation, allocator: std.mem.Allocator) void {
        for (self.lines) |l| l.deinit(allocator);
        allocator.free(self.lines);
    }
};
