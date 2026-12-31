//! Full Kraken & Tesseract VGSL (Variable-size Graph Specification Language) parser.
//!
//! Supports:
//!   Input:  `[B,H,W,C ...]`
//!   Conv:   `C[T](s|t|r|l|lr|m)[{name}]<ky>,<kx>,<d>[,<sy>,<sx>][,<dy>,<dx>]`
//!   Pool:   `Mp[{name}]<ky>,<kx>[,<sy>,<sx>]`
//!   Norm:   `Gn[{name}]<groups>`
//!   Drop:   `Do[{name}][<p>,<dim>]`
//!   RNN:    `L(f|r|b)(x|y)[s][{name}]<hidden>`
//!   Reshape:`S[{name}]<src>(<a>x<b>)<hi>,<lo>`
//!   Output: `O(1|2)(c|l|s)[{name}]<classes>`
const std = @import("std");
const ops = @import("../tensor/ops.zig");
const rnn = @import("../tensor/rnn.zig");

pub const max_vgsl_layers: usize = 256;

pub const LayerSpec = union(enum) {
    conv2d: struct {
        name: []const u8,
        transposed: bool,
        act: ops.Activation,
        kh: usize,
        kw: usize,
        out_c: usize,
        sy: usize,
        sx: usize,
        dy: usize,
        dx: usize,
    },
    maxpool: struct {
        name: []const u8,
        kh: usize,
        kw: usize,
        sy: usize,
        sx: usize,
    },
    groupnorm: struct {
        name: []const u8,
        num_groups: usize,
    },
    dropout: struct {
        name: []const u8,
        p: f32,
        dim: u8,
    },
    lstm: struct {
        name: []const u8,
        dir: rnn.Direction,
        axis: rnn.Axis,
        summarize: bool,
        hidden: usize,
    },
    reshape: struct {
        name: []const u8,
        src_dim: u8,
        part_a: usize,
        part_b: usize,
        hi: u8,
        lo: u8,
    },
    output: struct {
        name: []const u8,
        dim: u8, // 1 for 1D CTC, 2 for 2D heatmap
        kind: u8, // 'c' CTC, 'l' linear/logistic, 's' softmax
        classes: usize,
    },

    pub fn layerName(self: LayerSpec) []const u8 {
        return switch (self) {
            inline else => |s| s.name,
        };
    }
};

pub const ParsedVgsl = struct {
    batch: usize,
    height: usize,
    width: usize,
    channels: usize,
    layers: []LayerSpec,
    owned_names: [][]u8,

    pub fn deinit(self: ParsedVgsl, allocator: std.mem.Allocator) void {
        for (self.owned_names) |n| allocator.free(n);
        allocator.free(self.owned_names);
        allocator.free(self.layers);
    }
};

/// Default high-accuracy Kraken-compatible CRNN VGSL spec for archival handwriting & print.
pub const default_htr_spec = "[1,48,0,1 Cr3,3,32 Do0.1,2 Mp2,2 Cr3,3,64 Do0.1,2 Mp2,2 Cr3,3,64 Do0.1,2 S1(1x0)1,3 Lbx128 Do0.1,2 Lbx128 Do0.1,2 O1c1]";

fn tokenize(allocator: std.mem.Allocator, raw_spec: []const u8) !std.ArrayList([]const u8) {
    const trimmed = std.mem.trim(u8, raw_spec, " \t\r\n");
    if (trimmed.len < 4 or trimmed[0] != '[' or trimmed[trimmed.len - 1] != ']') return error.InvalidVgsl;
    const inner = std.mem.trim(u8, trimmed[1 .. trimmed.len - 1], " \t\r\n");

    var tokens: std.ArrayList([]const u8) = .empty;
    errdefer tokens.deinit(allocator);
    var it = std.mem.tokenizeAny(u8, inner, " \t\r\n");
    while (it.next()) |raw_tok| {
        // Support BOTH whitespace-separated Kraken VGSL and compact Tesseract VGSL
        // (e.g. `1,48,0,1Ct3,3,16Mp3,3Lfys64Lfx96Lrx96Lfx384O1c115`).
        var start: usize = 0;
        var in_brace = false;
        var in_paren = false;
        for (raw_tok, 0..) |ch, pos| {
            if (ch == '{') in_brace = true else if (ch == '}') in_brace = false else if (ch == '(') in_paren = true else if (ch == ')') in_paren = false;
            if (pos > start and !in_brace and !in_paren and
                (ch == 'C' or ch == 'M' or ch == 'L' or ch == 'O' or ch == 'S' or ch == 'D' or ch == 'G' or ch == 'T'))
            {
                try tokens.append(allocator, raw_tok[start..pos]);
                start = pos;
            }
        }
        if (start < raw_tok.len) try tokens.append(allocator, raw_tok[start..]);
    }
    if (tokens.items.len < 2) return error.InvalidVgsl;

    return tokens;
}

/// Bind the serialized modules to their actual tensor names. Kraken uses
/// different defaults for unnamed layers (e.g. L_2 instead of Lbx_2).
pub fn namedSpec(allocator: std.mem.Allocator, raw_spec: []const u8) ![]u8 {
    var tokens = try tokenize(allocator, raw_spec);
    defer tokens.deinit(allocator);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.append(allocator, '[');
    try out.appendSlice(allocator, tokens.items[0]);
    for (tokens.items[1..], 0..) |tok, idx| {
        try out.append(allocator, ' ');
        if (tok[0] != 'O' and (std.mem.indexOfScalar(u8, tok, '{') != null or tok.len == 1)) {
            try out.appendSlice(allocator, tok);
            continue;
        }
        const layer = try parseToken(allocator, tok, idx);
        defer allocator.free(layer.owned_name);
        if (layer.spec == .output) {
            const head = layer.spec.output;
            try out.print(allocator, "O{{{s}}}{d}{c}{d}", .{ head.name, head.dim, head.kind, head.classes });
        } else {
            var split: usize = 0;
            while (split < tok.len and std.ascii.isAlphabetic(tok[split])) split += 1;
            try out.print(allocator, "{s}{{{s}}}{s}", .{ tok[0..split], layer.owned_name, tok[split..] });
        }
    }
    try out.append(allocator, ']');
    return out.toOwnedSlice(allocator);
}

pub fn parse(allocator: std.mem.Allocator, raw_spec: []const u8) !ParsedVgsl {
    var tokens = try tokenize(allocator, raw_spec);
    defer tokens.deinit(allocator);

    // Parse input block `B,H,W,C`
    var dims = std.mem.splitScalar(u8, tokens.items[0], ',');
    const batch = std.fmt.parseInt(usize, dims.next() orelse return error.InvalidVgsl, 10) catch return error.InvalidVgsl;
    const height = std.fmt.parseInt(usize, dims.next() orelse return error.InvalidVgsl, 10) catch return error.InvalidVgsl;
    const width = std.fmt.parseInt(usize, dims.next() orelse return error.InvalidVgsl, 10) catch return error.InvalidVgsl;
    const channels = std.fmt.parseInt(usize, dims.next() orelse return error.InvalidVgsl, 10) catch return error.InvalidVgsl;
    if (channels == 0 or channels > 4096) return error.InvalidVgsl;

    var layers: std.ArrayList(LayerSpec) = .empty;
    errdefer layers.deinit(allocator);
    var owned_names: std.ArrayList([]u8) = .empty;
    errdefer {
        for (owned_names.items) |n| allocator.free(n);
        owned_names.deinit(allocator);
    }

    for (tokens.items[1..], 0..) |tok, idx| {
        if (layers.items.len >= max_vgsl_layers) return error.InvalidVgsl;
        // Skip bare grouping tokens if present in simple sequential specs.
        if (std.mem.eql(u8, tok, "[") or std.mem.eql(u8, tok, "]") or std.mem.eql(u8, tok, "(") or std.mem.eql(u8, tok, ")")) continue;

        try owned_names.ensureUnusedCapacity(allocator, 1);
        const parsed = try parseToken(allocator, tok, idx);
        owned_names.appendAssumeCapacity(parsed.owned_name);
        try layers.append(allocator, parsed.spec);
    }

    const specs = try layers.toOwnedSlice(allocator);
    errdefer allocator.free(specs);
    return .{
        .batch = batch,
        .height = height,
        .width = width,
        .channels = channels,
        .layers = specs,
        .owned_names = try owned_names.toOwnedSlice(allocator),
    };
}

fn extractOptionalName(allocator: std.mem.Allocator, tok: []const u8, default_prefix: []const u8, idx: usize) !struct { name: []u8, prefix: []const u8, args: []const u8 } {
    if (std.mem.indexOfScalar(u8, tok, '{')) |open| {
        const close = std.mem.indexOfScalarPos(u8, tok, open + 1, '}') orelse return error.InvalidVgsl;
        const name = try allocator.dupe(u8, tok[open + 1 .. close]);
        return .{ .name = name, .prefix = tok[0..open], .args = tok[close + 1 ..] };
    }
    // Split leading alphabetic prefix from numeric args.
    var split: usize = 0;
    while (split < tok.len and std.ascii.isAlphabetic(tok[split])) : (split += 1) {}
    const prefix = tok[0..split];
    const args = tok[split..];
    const name = try std.fmt.allocPrint(allocator, "{s}_{d}", .{ if (default_prefix.len > 0) default_prefix else prefix, idx });
    return .{ .name = name, .prefix = prefix, .args = args };
}

fn parseToken(allocator: std.mem.Allocator, tok: []const u8, idx: usize) !struct { spec: LayerSpec, owned_name: []u8 } {
    if (tok.len == 0) return error.InvalidVgsl;

    // Output layer: supports both Kraken 7 `O{name}(1|2)(c|l|s)<classes>` and `O(1|2)(c|l|s)[{name}]<classes>`
    if (tok[0] == 'O' and tok.len >= 4) {
        var rest = tok[1..];
        var name: ?[]const u8 = null;
        if (rest.len > 0 and rest[0] == '{') {
            const close = std.mem.indexOfScalar(u8, rest, '}') orelse return error.InvalidVgsl;
            name = rest[1..close];
            rest = rest[close + 1 ..];
        }
        if (rest.len < 3) return error.InvalidVgsl;
        const dim: u8 = if (rest[0] == '2') 2 else 1;
        const kind: u8 = rest[1];
        rest = rest[2..];
        if (rest.len > 0 and rest[0] == '{') {
            const close = std.mem.indexOfScalar(u8, rest, '}') orelse return error.InvalidVgsl;
            name = rest[1..close];
            rest = rest[close + 1 ..];
        }
        const classes = std.fmt.parseInt(usize, rest, 10) catch return error.InvalidVgsl;
        if (classes == 0 or classes > 65_536) return error.InvalidVgsl;
        const final_name = if (name) |n|
            try allocator.dupe(u8, n)
        else
            try std.fmt.allocPrint(allocator, "O{d}{c}_{d}", .{ dim, kind, idx });
        return .{ .spec = .{ .output = .{ .name = final_name, .dim = dim, .kind = kind, .classes = classes } }, .owned_name = final_name };
    }

    // Reshape `S[{name}]<src>(<a>x<b>)<hi>,<lo>` (e.g., `S1(1x0)1,3` or `S1(1x12)1,3`)
    if (tok[0] == 'S') {
        var rest = tok[1..];
        var name: []u8 = undefined;
        if (rest.len > 0 and rest[0] == '{') {
            const close = std.mem.indexOfScalar(u8, rest, '}') orelse return error.InvalidVgsl;
            name = try allocator.dupe(u8, rest[1..close]);
            rest = rest[close + 1 ..];
        } else {
            name = try std.fmt.allocPrint(allocator, "S_{d}", .{idx});
        }
        errdefer allocator.free(name);
        const open_p = std.mem.indexOfScalar(u8, rest, '(') orelse return error.InvalidVgsl;
        const x_p = std.mem.indexOfScalarPos(u8, rest, open_p + 1, 'x') orelse return error.InvalidVgsl;
        const close_p = std.mem.indexOfScalarPos(u8, rest, x_p + 1, ')') orelse return error.InvalidVgsl;
        const comma = std.mem.indexOfScalarPos(u8, rest, close_p + 1, ',') orelse return error.InvalidVgsl;
        const src_dim = std.fmt.parseInt(u8, rest[0..open_p], 10) catch return error.InvalidVgsl;
        const part_a = std.fmt.parseInt(usize, rest[open_p + 1 .. x_p], 10) catch return error.InvalidVgsl;
        const part_b = std.fmt.parseInt(usize, rest[x_p + 1 .. close_p], 10) catch return error.InvalidVgsl;
        const hi = std.fmt.parseInt(u8, rest[close_p + 1 .. comma], 10) catch return error.InvalidVgsl;
        const lo = std.fmt.parseInt(u8, rest[comma + 1 ..], 10) catch return error.InvalidVgsl;
        if (src_dim != 1 or part_a != 1 or hi != 1 or lo != 3) return error.UnsupportedLayer;
        return .{ .spec = .{ .reshape = .{ .name = name, .src_dim = src_dim, .part_a = part_a, .part_b = part_b, .hi = hi, .lo = lo } }, .owned_name = name };
    }

    const parts = try extractOptionalName(allocator, tok, "", idx);
    errdefer allocator.free(parts.name);

    // Conv2d / Transposed Conv2d: `C[T](s|t|r|l|lr|m)`
    if (parts.prefix.len >= 2 and parts.prefix[0] == 'C') {
        var p = parts.prefix[1..];
        var transposed = false;
        if (p.len > 0 and p[0] == 'T') {
            transposed = true;
            p = p[1..];
        }
        const act: ops.Activation = if (std.mem.eql(u8, p, "r"))
            .relu
        else if (std.mem.eql(u8, p, "lr") or std.mem.eql(u8, p, "rl"))
            .leaky_relu
        else if (std.mem.eql(u8, p, "s"))
            .sigmoid
        else if (std.mem.eql(u8, p, "t"))
            .tanh
        else if (std.mem.eql(u8, p, "m"))
            .softmax
        else if (std.mem.eql(u8, p, "l"))
            .linear
        else
            return error.InvalidVgsl;

        var nums: [7]usize = .{ 3, 3, 32, 1, 1, 1, 1 };
        var count: usize = 0;
        var nit = std.mem.splitScalar(u8, parts.args, ',');
        while (nit.next()) |seg| {
            if (count >= 7) break;
            nums[count] = std.fmt.parseInt(usize, seg, 10) catch return error.InvalidVgsl;
            count += 1;
        }
        if (count == 4 or count == 6 or nums[5] == 0 or nums[6] == 0 or count < 3 or nums[0] == 0 or nums[1] == 0 or nums[2] == 0 or nums[3] == 0 or nums[4] == 0) return error.InvalidVgsl;
        return .{
            .spec = .{ .conv2d = .{
                .name = parts.name,
                .transposed = transposed,
                .act = act,
                .kh = nums[0],
                .kw = nums[1],
                .out_c = nums[2],
                .sy = if (count >= 5) nums[3] else 1,
                .sx = if (count >= 5) nums[4] else 1,
                .dy = if (count >= 7) nums[5] else 1,
                .dx = if (count >= 7) nums[6] else 1,
            } },
            .owned_name = parts.name,
        };
    }

    // MaxPool: `Mp<ky>,<kx>[,<sy>,<sx>]`
    if (std.mem.eql(u8, parts.prefix, "Mp")) {
        var nums: [4]usize = .{ 2, 2, 2, 2 };
        var count: usize = 0;
        var nit = std.mem.splitScalar(u8, parts.args, ',');
        while (nit.next()) |seg| {
            if (count >= 4) break;
            nums[count] = std.fmt.parseInt(usize, seg, 10) catch return error.InvalidVgsl;
            count += 1;
        }
        if (count < 2 or nums[0] == 0 or nums[1] == 0) return error.InvalidVgsl;
        return .{
            .spec = .{ .maxpool = .{
                .name = parts.name,
                .kh = nums[0],
                .kw = nums[1],
                .sy = if (count >= 4) nums[2] else nums[0],
                .sx = if (count >= 4) nums[3] else nums[1],
            } },
            .owned_name = parts.name,
        };
    }

    // GroupNorm: `Gn<groups>`
    if (std.mem.eql(u8, parts.prefix, "Gn")) {
        const g = std.fmt.parseInt(usize, parts.args, 10) catch return error.InvalidVgsl;
        if (g == 0) return error.InvalidVgsl;
        return .{ .spec = .{ .groupnorm = .{ .name = parts.name, .num_groups = g } }, .owned_name = parts.name };
    }

    // Dropout: `Do[<p>[,<dim>]]`
    // Some Kraken writers insert the layer name after the decimal point
    // in a leading-fraction dropout (Do.{name}1,2 means p=0.1).
    const fractional = std.mem.eql(u8, parts.prefix, "Do.");
    if (fractional or std.mem.eql(u8, parts.prefix, "Do")) {
        var p: f32 = 0.5;
        var dim: u8 = 1;
        if (parts.args.len > 0) {
            var nit = std.mem.splitScalar(u8, parts.args, ',');
            const rate = nit.next().?;
            const digits = if (fractional) try std.fmt.allocPrint(allocator, "0.{s}", .{rate}) else rate;
            defer if (fractional) allocator.free(digits);
            if (rate.len == 0) return error.InvalidVgsl;
            p = std.fmt.parseFloat(f32, digits) catch return error.InvalidVgsl;
            if (nit.next()) |s| dim = std.fmt.parseInt(u8, s, 10) catch return error.InvalidVgsl;
        }
        if (fractional and parts.args.len == 0) return error.InvalidVgsl;
        if (!std.math.isFinite(p) or p < 0 or p >= 1 or (dim != 1 and dim != 2)) return error.InvalidVgsl;
        return .{ .spec = .{ .dropout = .{ .name = parts.name, .p = p, .dim = dim } }, .owned_name = parts.name };
    }

    // LSTM: `L(f|r|b)(x|y)[s]<hidden>`
    if (parts.prefix.len >= 3 and parts.prefix[0] == 'L') {
        const dir: rnn.Direction = switch (parts.prefix[1]) {
            'f' => .forward,
            'r' => .reverse,
            'b' => .bidirectional,
            else => return error.InvalidVgsl,
        };
        const axis: rnn.Axis = switch (parts.prefix[2]) {
            'x' => .x,
            'y' => .y,
            else => return error.InvalidVgsl,
        };
        const summarize = parts.prefix.len >= 4 and parts.prefix[3] == 's';
        const hidden = std.fmt.parseInt(usize, parts.args, 10) catch return error.InvalidVgsl;
        if (hidden == 0 or hidden > 4096) return error.InvalidVgsl;
        return .{
            .spec = .{ .lstm = .{
                .name = parts.name,
                .dir = dir,
                .axis = axis,
                .summarize = summarize,
                .hidden = hidden,
            } },
            .owned_name = parts.name,
        };
    }

    return error.InvalidVgsl;
}

test "VGSL parser parses Kraken 7 McCATMuS specs with O{name} and bare Do{name}" {
    const a = std.testing.allocator;
    const spec = "[1,120,0,1 Cr{C_0}3,13,32 Do{Do_1}0.1,2 Mp{Mp_2}2,2 Cr{C_3}3,13,32 Do{Do_4}0.1,2 Mp{Mp_5}2,2 Cr{C_6}3,9,64 Do{Do_7}0.1,2 Mp{Mp_8}2,2 Cr{C_9}3,9,64 Do{Do_10}0.1,2 S{S_11}1(1x0)1,3 Lbx{L_12}200 Do{Do_13}0.1,2 Lbx{L_14}200 Do{Do_15}0.1,2 Lbx{L_16}200 Do{Do_17} O{O_18}1c121]";
    const parsed = try parse(a, spec);
    defer parsed.deinit(a);

    try std.testing.expectEqual(@as(usize, 120), parsed.height);
    try std.testing.expectEqual(@as(usize, 19), parsed.layers.len);
    const out = parsed.layers[18].output;
    try std.testing.expectEqualStrings("O_18", out.name);
    try std.testing.expectEqual(@as(u8, 1), out.dim);
    try std.testing.expectEqual(@as(u8, 'c'), out.kind);
    try std.testing.expectEqual(@as(usize, 121), out.classes);
}

test "VGSL parser parses Kraken recognition specs with named and unnamed blocks" {
    const a = std.testing.allocator;
    const spec = "[1,120,0,1 Cr3,13,32 Do0.1,2 Mp2,2 Cr3,9,64 Gn16 S1(1x0)1,3 Lbx{lstm_main}200 O1c103]";
    const parsed = try parse(a, spec);
    defer parsed.deinit(a);

    try std.testing.expectEqual(@as(usize, 120), parsed.height);
    try std.testing.expectEqual(@as(usize, 0), parsed.width);
    try std.testing.expectEqual(@as(usize, 1), parsed.channels);
    try std.testing.expectEqual(@as(usize, 8), parsed.layers.len);
    try std.testing.expectEqualStrings("lstm_main", parsed.layers[6].layerName());
    try std.testing.expectEqual(@as(usize, 103), parsed.layers[7].output.classes);
}

test "Kraken decimal dropout names retain their probability" {
    const a = std.testing.allocator;
    const parsed = try parse(a, "[1,120,0,1 Do.{Do_15}1,2 Do{Do_16}0.1,2 Do{Do_17} O{O_18}1c161]");
    defer parsed.deinit(a);
    try std.testing.expectEqualStrings("Do_15", parsed.layers[0].dropout.name);
    try std.testing.expectEqual(parsed.layers[1].dropout.p, parsed.layers[0].dropout.p);
    try std.testing.expectEqual(2, parsed.layers[0].dropout.dim);
    try std.testing.expectError(error.InvalidVgsl, parse(a, "[1,1,0,1 Do.{name}x,2]"));
}

test "explicit Kraken module names bind compact specs and legacy output names" {
    const a = std.testing.allocator;
    const spec = try namedSpec(a, "[1,40,0,1Cr3,3,16,2,2 Gn4 S1(1x0)1,3 Lbx64 Do.{rate}1,2 O1c{head}16]");
    defer a.free(spec);
    try std.testing.expectEqualStrings("[1,40,0,1 Cr{Cr_0}3,3,16,2,2 Gn{Gn_1}4 S{S_2}1(1x0)1,3 Lbx{Lbx_3}64 Do.{rate}1,2 O{head}1c16]", spec);
    const again = try namedSpec(a, spec);
    defer a.free(again);
    try std.testing.expectEqualStrings(spec, again);
}
