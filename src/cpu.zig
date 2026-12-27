//! Runtime CPU-variant detection for SIMD GEMM, Conv2d, and LSTM micro-kernels.
const std = @import("std");
const builtin = @import("builtin");

pub const Variant = enum {
    baseline,
    x86_64_v2,
    x86_64_v3,
    aarch64_neon,
    aarch64_dotprod,
};

pub const accelerate = @import("build_options").use_accelerate;
pub const compiled = switch (builtin.cpu.arch) {
    .x86_64 => if (std.Target.x86.featureSetHas(builtin.cpu.features, .avx2)) "avx2" else "x86_64",
    .aarch64 => if (std.Target.aarch64.featureSetHas(builtin.cpu.features, .dotprod)) "neon+dotprod" else "neon",
    else => "portable",
};
pub const fma = @import("tensor/gemm.zig").has_hw_fma;

pub fn detect() Variant {
    return switch (builtin.cpu.arch) {
        .x86_64 => detectX86(),
        .aarch64 => if (aarch64HasDotprod()) .aarch64_dotprod else .aarch64_neon,
        else => .baseline,
    };
}

fn cpuid(leaf: u32, subleaf: u32) [4]u32 {
    var eax: u32 = undefined;
    var ebx: u32 = undefined;
    var ecx: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("cpuid"
        : [eax] "={eax}" (eax),
          [ebx] "={ebx}" (ebx),
          [ecx] "={ecx}" (ecx),
          [edx] "={edx}" (edx),
        : [leaf] "{eax}" (leaf),
          [subleaf] "{ecx}" (subleaf),
    );
    return .{ eax, ebx, ecx, edx };
}

fn detectX86() Variant {
    if (builtin.cpu.arch != .x86_64) return .baseline;
    const leaf1 = cpuid(1, 0);
    const ecx1 = leaf1[2];
    const ext = cpuid(0x80000001, 0)[2];
    const has_v2 = ext & 1 != 0 and (ecx1 >> 13) & 1 != 0 and (ecx1 >> 0) & 1 == 1 and
        (ecx1 >> 9) & 1 == 1 and
        (ecx1 >> 19) & 1 == 1 and
        (ecx1 >> 20) & 1 == 1 and
        (ecx1 >> 23) & 1 == 1;
    if (!has_v2) return .baseline;
    const leaf7 = cpuid(7, 0);
    const ebx7 = leaf7[1];
    const has_avx = (ecx1 >> 28) & 1 == 1;
    const has_fma = (ecx1 >> 12) & 1 == 1;
    if (!has_avx or ecx1 & (1 << 27) == 0) return .x86_64_v2;
    const state = asm volatile ("xgetbv"
        : [lo] "={eax}" (-> u32),
        : [index] "{ecx}" (@as(u32, 0)),
        : .{ .edx = true });
    const has_v3 = state & 6 == 6 and ext & (1 << 5) != 0 and ecx1 & (1 << 22) != 0 and ecx1 & (1 << 29) != 0 and has_fma and (ebx7 >> 5) & 1 == 1 and (ebx7 >> 3) & 1 == 1 and (ebx7 >> 8) & 1 == 1;
    return if (has_v3) .x86_64_v3 else .x86_64_v2;
}

fn aarch64HasDotprod() bool {
    if (builtin.cpu.arch != .aarch64) return false;
    switch (builtin.os.tag) {
        .macos, .ios, .tvos, .watchos, .visionos => return true,
        .linux => {
            const AT_HWCAP: usize = 16;
            const HWCAP_ASIMDDP: usize = 1 << 20;
            return std.os.linux.getauxval(AT_HWCAP) & HWCAP_ASIMDDP != 0;
        },
        else => return std.Target.aarch64.featureSetHas(builtin.cpu.features, .dotprod),
    }
}

test detect {
    const v = detect();
    _ = @tagName(v);
    if (builtin.cpu.arch == .aarch64) {
        try std.testing.expect(v == .aarch64_neon or v == .aarch64_dotprod);
    }
}
