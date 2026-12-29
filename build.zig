const std = @import("std");
const zon = @import("build.zig.zon");

/// The package/library name used for the C ABI libraries and header.
const lib_name = "zig-ocr";
/// The standalone CLI executable name.
const bin_name = "ocr";

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const strip = b.option(bool, "strip", "Strip debug info from release artifacts") orelse (optimize == .fast or optimize == .small);
    const lto = b.option(bool, "lto", "Enable full link-time optimization") orelse false;
    const accelerate = b.option(bool, "accelerate", "Link Apple Accelerate BLAS (cblas_sgemm / AMX) on native macOS") orelse false;

    const options = b.addOptions();
    options.addOption([]const u8, "version", zon.version);
    options.addOption(bool, "use_accelerate", accelerate and target.result.os.tag == .macos);

    const unwind_tables = unwindTables(target, strip);
    const error_tracing: ?bool = if (strip) false else null;
    const omit_frame_pointer: ?bool = if (strip) true else null;

    // The library module other Zig packages import as `ocr`.
    const lib_mod = b.addModule("ocr", .{
        .root_source_file = b.path("src/lib.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .unwind_tables = unwind_tables,
        .error_tracing = error_tracing,
        .omit_frame_pointer = omit_frame_pointer,
    });
    lib_mod.addOptions("build_options", options);
    if (accelerate and target.result.os.tag == .macos) {
        lib_mod.linkFramework("Accelerate", .{});
    }

    // Executable (`ocr`).
    const exe = b.addExecutable(.{
        .name = bin_name,
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .unwind_tables = unwind_tables,
            .error_tracing = error_tracing,
            .omit_frame_pointer = omit_frame_pointer,
            .imports = &.{.{ .name = "ocr", .module = lib_mod }},
        }),
    });
    if (lto) exe.lto = .full;
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    b.step("run", "Run the ocr CLI").dependOn(&run_cmd.step);

    // C ABI: static and shared libraries built from src/capi.zig, plus include/zig_ocr.h.
    const static_lib = b.addLibrary(.{
        .linkage = .static,
        .name = lib_name,
        .root_module = capiModule(b, target, optimize, lib_mod, strip),
    });
    const shared_lib = b.addLibrary(.{
        .linkage = .dynamic,
        .name = lib_name,
        .root_module = capiModule(b, target, optimize, lib_mod, strip),
    });
    if (lto) shared_lib.lto = .full;
    const lib_step = b.step("lib", "Build the static and shared C ABI libraries and install the header");
    lib_step.dependOn(&b.addInstallArtifact(static_lib, .{}).step);
    lib_step.dependOn(&b.addInstallArtifact(shared_lib, .{}).step);
    lib_step.dependOn(&b.addInstallHeaderFile(b.path("include/zig_ocr.h"), "zig_ocr.h").step);

    // Cross-compiled release binaries for `pantry release --package-artifacts`.
    const release_step = b.step("release", "Cross-compile release CLI binaries into zig-out/release/<platform>");
    const release_targets = [_]struct { query: []const u8, slug: []const u8 }{
        .{ .query = "x86_64-linux-gnu.2.17", .slug = "linux-x64" },
        .{ .query = "aarch64-linux-gnu.2.17", .slug = "linux-arm64" },
        .{ .query = "x86_64-macos", .slug = "darwin-x64" },
        .{ .query = "aarch64-macos", .slug = "darwin-arm64" },
        .{ .query = "x86_64-windows", .slug = "windows-x64" },
        .{ .query = "aarch64-windows", .slug = "windows-arm64" },
        .{ .query = "x86_64-freebsd", .slug = "freebsd-x64" },
    };
    const rel_options = b.addOptions();
    rel_options.addOption([]const u8, "version", zon.version);
    rel_options.addOption(bool, "use_accelerate", false);
    for (release_targets) |rt| {
        const parsed = std.Target.Query.parse(.{ .arch_os_abi = rt.query }) catch unreachable;
        const resolved = b.resolveTargetQuery(parsed);
        const rel_unwind = unwindTables(resolved, true);
        const rel_lib_mod = b.createModule(.{
            .root_source_file = b.path("src/lib.zig"),
            .target = resolved,
            .optimize = .fast,
            .strip = true,
            .unwind_tables = rel_unwind,
            .error_tracing = false,
            .omit_frame_pointer = true,
        });
        rel_lib_mod.addOptions("build_options", rel_options);
        const rel_exe = b.addExecutable(.{
            .name = bin_name,
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/main.zig"),
                .target = resolved,
                .optimize = .fast,
                .strip = true,
                .unwind_tables = rel_unwind,
                .error_tracing = false,
                .omit_frame_pointer = true,
                .imports = &.{.{ .name = "ocr", .module = rel_lib_mod }},
            }),
        });
        const inst = b.addInstallArtifact(rel_exe, .{
            .dest_dir = .{ .override = .{ .custom = b.fmt("release/{s}", .{rt.slug}) } },
        });
        release_step.dependOn(&inst.step);
    }

    // Tests: library root (recursively testing all submodules), capi, main, plus C99 smoke test.
    const test_step = b.step("test", "Run all tests");
    const test_filters = b.option([]const []const u8, "test-filter", "Run only tests matching this filter") orelse &.{};
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lib_mod, .filters = test_filters })).step);
    for ([_][]const u8{ "src/capi.zig", "src/main.zig" }) |path| {
        const mod = b.createModule(.{
            .root_source_file = b.path(path),
            .target = target,
            .optimize = optimize,
            // Test roots and their imported library must agree on debug metadata.
            .strip = strip,
            .unwind_tables = unwind_tables,
            .error_tracing = error_tracing,
            .omit_frame_pointer = omit_frame_pointer,
            .imports = &.{.{ .name = "ocr", .module = lib_mod }},
        });
        test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mod, .filters = test_filters })).step);
    }

    const c_smoke = b.addExecutable(.{
        .name = "c-smoke",
        .root_module = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true }),
    });
    c_smoke.root_module.addCSourceFile(.{ .file = b.path("tests/c/smoke.c"), .flags = &.{ "-std=c99", "-Wall", "-Wextra", "-Werror" } });
    c_smoke.root_module.addIncludePath(b.path("include"));
    c_smoke.root_module.linkLibrary(static_lib);
    const run_smoke = b.addRunArtifact(c_smoke);
    run_smoke.setCwd(b.path("."));
    test_step.dependOn(&run_smoke.step);

    // Deterministic fuzzing: `zig build fuzz -Dfuzz-iterations=20000 -Dfuzz-seed=1`.
    const fuzz_optimize: std.lang.Optimize = if (optimize == .debug) .safe else optimize;
    const fuzz_lib_mod = if (fuzz_optimize == optimize) lib_mod else blk: {
        const m = b.createModule(.{
            .root_source_file = b.path("src/lib.zig"),
            .target = target,
            .optimize = fuzz_optimize,
        });
        m.addOptions("build_options", options);
        break :blk m;
    };
    const fuzz_exe = b.addExecutable(.{
        .name = "fuzz",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/fuzz.zig"),
            .target = target,
            .optimize = fuzz_optimize,
            .imports = &.{.{ .name = "ocr", .module = fuzz_lib_mod }},
        }),
    });
    const fixtures = .{ "image/fixtures/grey.png", "image/fixtures/baseline.jpg", "image/fixtures/rgb-be.tif", "image/fixtures/pair.bmp", "image/fixtures/bars.pgm", "model/fixtures/letter.safetensors", "model/fixtures/letter.mlmodel", "model/fixtures/letter.traineddata" };
    inline for (fixtures) |name| fuzz_exe.root_module.addAnonymousImport(name, .{ .root_source_file = b.path("src/" ++ name) });
    const run_fuzz = b.addRunArtifact(fuzz_exe);
    const fuzz_iterations = b.option(usize, "fuzz-iterations", "Deterministic fuzz case count") orelse 10_000;
    const fuzz_seed = b.option(u64, "fuzz-seed", "Deterministic fuzz seed") orelse 0x5eed_5eed;
    run_fuzz.addArgs(&.{ b.fmt("{d}", .{fuzz_iterations}), b.fmt("{d}", .{fuzz_seed}) });
    b.step("fuzz", "Run deterministic fuzz cases").dependOn(&run_fuzz.step);

    const layers = b.addExecutable(.{
        .name = "ocr-layers",
        .root_module = b.createModule(.{
            .root_source_file = b.path("bench/layers.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .imports = &.{.{ .name = "ocr", .module = lib_mod }},
        }),
    });
    b.step("layers", "Build the layer comparison probe").dependOn(&b.addInstallArtifact(layers, .{}).step);

    // Benchmarks with zig-bench: `zig build bench -- zig-out/bench.json`.
    const bench_step = b.step("bench", "Run benchmarks and write a JSON result file");
    if (b.lazyDependency("bench", .{ .target = target, .optimize = .fast })) |bench_dep| {
        const bench_lib_mod = if (optimize == .fast) lib_mod else blk: {
            const m = b.createModule(.{
                .root_source_file = b.path("src/lib.zig"),
                .target = target,
                .optimize = .fast,
                .strip = true,
                .unwind_tables = unwindTables(target, true),
                .error_tracing = false,
                .omit_frame_pointer = true,
            });
            m.addOptions("build_options", options);
            break :blk m;
        };
        const bench_mod = bench_dep.module("bench");
        bench_mod.strip = bench_lib_mod.strip;
        const bench_exe = b.addExecutable(.{
            .name = "bench",
            .root_module = b.createModule(.{
                .root_source_file = b.path("bench/main.zig"),
                .target = target,
                .optimize = .fast,
                .strip = bench_lib_mod.strip,
                .imports = &.{
                    .{ .name = "ocr", .module = bench_lib_mod },
                    .{ .name = "bench", .module = bench_mod },
                },
            }),
        });
        const run_bench = b.addRunArtifact(bench_exe);
        run_bench.addPassthruArgs();
        bench_step.dependOn(&run_bench.step);
    }
}

fn capiModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, lib_mod: *std.Build.Module, strip: bool) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("src/capi.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .strip = strip,
        .unwind_tables = unwindTables(target, strip),
        .error_tracing = if (strip) false else null,
        .omit_frame_pointer = if (strip) true else null,
        .imports = &.{.{ .name = "ocr", .module = lib_mod }},
    });
}

/// Strip unwind tables except on Windows, where mingw-w64 SEH / winpthreads requires them.
fn unwindTables(target: std.Build.ResolvedTarget, strip: bool) ?std.builtin.UnwindTables {
    const needed = target.result.os.tag == .windows;
    return if (strip and !needed) .none else null;
}
