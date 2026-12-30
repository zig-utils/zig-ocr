//! Deterministic decoder replay with real model alphabets. See fidelity.md.
const std = @import("std");
const ocr = @import("ocr");
const frames = 160;

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) return error.ExpectedModel;
    for (args[1..]) |path| {
        var model = try ocr.model.hub.loadFromFile(a, init.io, path);
        defer model.deinit(a);
        const classes = model.codec.numClasses();
        const book = model.codec.book orelse return error.ExpectedCodebook;
        if (book.entries.len == 0) return error.EmptyCodebook;
        const logits = try a.alloc(f32, frames * classes);
        defer a.free(logits);
        var prng = std.Random.DefaultPrng.init(19);
        const rng = prng.random();
        for (0..12) |run| {
            // Tied diffuse evidence, then strong and weak token sequences.
            for (logits) |*x| x.* = @floatFromInt(rng.uintLessThan(u8, 8));
            if (run % 3 != 0) {
                const boost: f32 = if (run % 3 == 1) 14 else 5;
                var t: usize = 0;
                while (t < frames) {
                    const entry = book.entries[rng.uintLessThan(usize, book.entries.len)];
                    for (entry.ids) |id| {
                        if (t >= frames) break;
                        logits[id * frames + t] += boost;
                        t += 1;
                        if (t < frames) logits[t] += 12; // blank between components
                        t += 1;
                    }
                }
            }
            for ([_]u32{ 1, 4, 12 }) |width| {
                const seq = try ocr.recognize.ctc.decode(a, logits, classes, frames, model.codec, .{ .beam_width = width });
                defer seq.deinit(a);
                std.debug.print("{s} {d} {d} {d} {d}", .{ seq.text, seq.confidence, seq.entropy, seq.spans.len, width });
                for (seq.spans) |span| {
                    std.debug.print(" {d}/{d}/{d}/{d}", .{ span.label, span.start_t, span.end_t, span.prob });
                }
                std.debug.print("\n", .{});
            }
        }
    }
}
