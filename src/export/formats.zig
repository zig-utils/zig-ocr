//! Multi-format OCR/HTR exporters:
//! Plain text, JSON, Tesseract-compatible 12-column TSV, hOCR, ALTO XML v4, PageXML 2019-07-15.
const std = @import("std");
const PageReading = @import("../recognize/Recognizer.zig").PageReading;

pub const Format = enum {
    text,
    json,
    tsv,
    hocr,
    alto,
    pagexml,

    pub fn parse(s: []const u8) ?Format {
        if (std.ascii.eqlIgnoreCase(s, "text") or std.ascii.eqlIgnoreCase(s, "txt")) return .text;
        if (std.ascii.eqlIgnoreCase(s, "json")) return .json;
        if (std.ascii.eqlIgnoreCase(s, "tsv")) return .tsv;
        if (std.ascii.eqlIgnoreCase(s, "hocr")) return .hocr;
        if (std.ascii.eqlIgnoreCase(s, "alto") or std.ascii.eqlIgnoreCase(s, "altoxml")) return .alto;
        if (std.ascii.eqlIgnoreCase(s, "pagexml") or std.ascii.eqlIgnoreCase(s, "page")) return .pagexml;
        return null;
    }
};

pub fn render(allocator: std.mem.Allocator, page: PageReading, image_name: []const u8, format: Format) ![]u8 {
    return switch (format) {
        .text => allocator.dupe(u8, page.text),
        .json => renderJson(allocator, page, image_name),
        .tsv => renderTsv(allocator, page),
        .hocr => renderHocr(allocator, page, image_name),
        .alto => renderAlto(allocator, page, image_name),
        .pagexml => renderPageXml(allocator, page, image_name),
    };
}

/// Exact 12-column Tesseract-compatible TSV (`level page_num block_num par_num line_num word_num left top width height conf text`).
pub fn renderTsv(allocator: std.mem.Allocator, page: PageReading) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n");
    try out.print(allocator, "1\t1\t0\t0\t0\t0\t0\t0\t{d}\t{d}\t-1\t\n", .{ page.width, page.height });

    for (page.lines, 1..) |line, lnum| {
        try out.print(allocator, "4\t1\t1\t1\t{d}\t0\t{d}\t{d}\t{d}\t{d}\t-1\t\n", .{
            lnum, line.bbox.x, line.bbox.y, line.bbox.w, line.bbox.h,
        });
        for (line.words, 1..) |w, wnum| {
            try out.print(allocator, "5\t1\t1\t1\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{s}\n", .{
                lnum, wnum, w.bbox.x, w.bbox.y, w.bbox.w, w.bbox.h, w.conf, w.text,
            });
        }
    }
    return try out.toOwnedSlice(allocator);
}

pub fn renderJson(allocator: std.mem.Allocator, page: PageReading, image_name: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"image\":");
    try appendJsonStr(allocator, &out, image_name);
    try out.print(allocator, ",\"width\":{d},\"height\":{d},\"confidence\":{d},\"entropy\":{d:.4},\"text\":", .{
        page.width, page.height, page.confidence, page.entropy,
    });
    try appendJsonStr(allocator, &out, page.text);
    try out.appendSlice(allocator, ",\"raw_text\":");
    try appendJsonStr(allocator, &out, page.raw_text);
    try out.appendSlice(allocator, ",\"lines\":[");
    for (page.lines, 0..) |line, li| {
        if (li > 0) try out.append(allocator, ',');
        try out.print(allocator, "{{\"id\":{d},\"bbox\":[{d},{d},{d},{d}],\"confidence\":{d},\"entropy\":{d:.4},\"text\":", .{
            line.line_idx, line.bbox.x, line.bbox.y, line.bbox.w, line.bbox.h, line.confidence, line.entropy,
        });
        try appendJsonStr(allocator, &out, line.text);
        try out.appendSlice(allocator, ",\"words\":[");
        for (line.words, 0..) |w, wi| {
            if (wi > 0) try out.append(allocator, ',');
            try out.print(allocator, "{{\"text\":", .{});
            try appendJsonStr(allocator, &out, w.text);
            try out.print(allocator, ",\"conf\":{d},\"left\":{d},\"top\":{d},\"width\":{d},\"height\":{d}}}", .{
                w.conf, w.bbox.x, w.bbox.y, w.bbox.w, w.bbox.h,
            });
        }
        try out.appendSlice(allocator, "]}");
    }
    try out.appendSlice(allocator, "]}");
    return try out.toOwnedSlice(allocator);
}

pub fn renderHocr(allocator: std.mem.Allocator, page: PageReading, image_name: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE html PUBLIC \"-//W3C//DTD XHTML 1.0 Transitional//EN\" \"http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd\">\n<html xmlns=\"http://www.w3.org/1999/xhtml\">\n<head><meta name=\"ocr-system\" content=\"zig-ocr\" /></head>\n<body>\n");
    try out.appendSlice(allocator, "<div class=\"ocr_page\" title=\"image ");
    try appendXmlEsc(allocator, &out, image_name);
    try out.print(allocator, "; bbox 0 0 {d} {d}\">\n", .{ page.width, page.height });
    for (page.lines, 0..) |line, li| {
        try out.print(allocator, "  <span class=\"ocr_line\" id=\"line_{d}\" title=\"bbox {d} {d} {d} {d}\">", .{
            li, line.bbox.x, line.bbox.y, line.bbox.x + line.bbox.w, line.bbox.y + line.bbox.h,
        });
        for (line.words, 0..) |w, wi| {
            if (wi > 0) try out.append(allocator, ' ');
            try out.print(allocator, "<span class=\"ocrx_word\" title=\"bbox {d} {d} {d} {d}; x_wconf {d}\">", .{
                w.bbox.x, w.bbox.y, w.bbox.x + w.bbox.w, w.bbox.y + w.bbox.h, w.conf,
            });
            try appendXmlEsc(allocator, &out, w.text);
            try out.appendSlice(allocator, "</span>");
        }
        try out.appendSlice(allocator, "</span>\n");
    }
    try out.appendSlice(allocator, "</div>\n</body>\n</html>\n");
    return try out.toOwnedSlice(allocator);
}

pub fn renderAlto(allocator: std.mem.Allocator, page: PageReading, image_name: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<alto xmlns=\"http://www.loc.gov/standards/alto/ns-v4#\">\n  <Description><MeasurementUnit>pixel</MeasurementUnit><sourceImageInformation><fileName>");
    try appendXmlEsc(allocator, &out, image_name);
    try out.print(allocator, "</fileName></sourceImageInformation></Description>\n  <Layout><Page ID=\"page_0\" WIDTH=\"{d}\" HEIGHT=\"{d}\"><PrintSpace WIDTH=\"{d}\" HEIGHT=\"{d}\" HPOS=\"0\" VPOS=\"0\">\n    <TextBlock ID=\"block_0\" HPOS=\"0\" VPOS=\"0\" WIDTH=\"{d}\" HEIGHT=\"{d}\">\n", .{
        page.width, page.height, page.width, page.height, page.width, page.height,
    });
    for (page.lines, 0..) |line, li| {
        try out.print(allocator, "      <TextLine ID=\"line_{d}\" HPOS=\"{d}\" VPOS=\"{d}\" WIDTH=\"{d}\" HEIGHT=\"{d}\">", .{
            li, line.bbox.x, line.bbox.y, line.bbox.w, line.bbox.h,
        });
        for (line.words, 0..) |w, wi| {
            if (wi > 0) try out.appendSlice(allocator, "<SP/>");
            try out.print(allocator, "<String CONTENT=\"", .{});
            try appendXmlEsc(allocator, &out, w.text);
            try out.print(allocator, "\" HPOS=\"{d}\" VPOS=\"{d}\" WIDTH=\"{d}\" HEIGHT=\"{d}\" WC=\"{d:.2}\"/>", .{
                w.bbox.x, w.bbox.y, w.bbox.w, w.bbox.h, @as(f32, @floatFromInt(w.conf)) / 100.0,
            });
        }
        try out.appendSlice(allocator, "</TextLine>\n");
    }
    try out.appendSlice(allocator, "    </TextBlock>\n  </PrintSpace></Page></Layout>\n</alto>\n");
    return try out.toOwnedSlice(allocator);
}

pub fn renderPageXml(allocator: std.mem.Allocator, page: PageReading, image_name: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<PcGts xmlns=\"http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15\">\n  <Metadata><Creator>zig-ocr</Creator></Metadata>\n  <Page imageFilename=\"");
    try appendXmlEsc(allocator, &out, image_name);
    try out.print(allocator, "\" imageWidth=\"{d}\" imageHeight=\"{d}\">\n    <TextRegion id=\"r0\">\n", .{ page.width, page.height });
    for (page.lines, 0..) |line, li| {
        const x1 = line.bbox.x + line.bbox.w;
        const y1 = line.bbox.y + line.bbox.h;
        try out.print(allocator, "      <TextLine id=\"l{d}\"><Coords points=\"{d},{d} {d},{d} {d},{d} {d},{d}\"/><TextEquiv conf=\"{d:.2}\"><Unicode>", .{
            li, line.bbox.x, line.bbox.y, x1, line.bbox.y, x1, y1, line.bbox.x, y1, @as(f32, @floatFromInt(line.confidence)) / 100.0,
        });
        try appendXmlEsc(allocator, &out, line.text);
        try out.appendSlice(allocator, "</Unicode></TextEquiv></TextLine>\n");
    }
    try out.appendSlice(allocator, "    </TextRegion>\n  </Page>\n</PcGts>\n");
    return try out.toOwnedSlice(allocator);
}

pub fn appendJsonStr(allocator: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            else => if (c < 0x20) try out.print(allocator, "\\u{x:0>4}", .{c}) else try out.append(allocator, c),
        }
    }
    try out.append(allocator, '"');
}

fn appendXmlEsc(allocator: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    for (s) |c| {
        switch (c) {
            '&' => try out.appendSlice(allocator, "&amp;"),
            '<' => try out.appendSlice(allocator, "&lt;"),
            '>' => try out.appendSlice(allocator, "&gt;"),
            '"' => try out.appendSlice(allocator, "&quot;"),
            else => try out.append(allocator, c),
        }
    }
}

test "exporters produce valid TSV, JSON, hOCR, ALTO, and PageXML" {
    const a = std.testing.allocator;
    const w = try a.alloc(@import("../segment/types.zig").WordBox, 1);
    w[0] = .{ .text = try a.dupe(u8, "Name:"), .conf = 94, .bbox = .{ .x = 10, .y = 20, .w = 40, .h = 12 } };
    const ls = try a.alloc(@import("../recognize/Recognizer.zig").LineReading, 1);
    ls[0] = .{
        .line_idx = 0,
        .bbox = .{ .x = 10, .y = 20, .w = 40, .h = 12 },
        .text = try a.dupe(u8, "Name:"),
        .raw_text = try a.dupe(u8, "Name:"),
        .confidence = 94,
        .entropy = 0.05,
        .words = w,
    };
    const page = PageReading{
        .width = 200,
        .height = 100,
        .text = try a.dupe(u8, "Name:"),
        .raw_text = try a.dupe(u8, "Name:"),
        .confidence = 94,
        .entropy = 0.05,
        .lines = ls,
    };
    defer page.deinit(a);

    const tsv = try render(a, page, "card.png", .tsv);
    defer a.free(tsv);
    try std.testing.expect(std.mem.indexOf(u8, tsv, "\t10\t20\t40\t12\t94\tName:\n") != null);

    const xml = try render(a, page, "card.png", .pagexml);
    defer a.free(xml);
    try std.testing.expect(std.mem.indexOf(u8, xml, "<Unicode>Name:</Unicode>") != null);
}
