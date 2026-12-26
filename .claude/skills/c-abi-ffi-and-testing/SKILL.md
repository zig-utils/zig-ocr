---
name: c-abi-ffi-and-testing
description: Maintain zig-ocr's versioned C99 ABI (src/capi.zig, include/zig_ocr.h), Bun FFI binding (ts/index.ts), deterministic fuzzer, benchmarks, and cross-platform CLI releases. Use when running zig build lib, bun test ts, zig build fuzz, zig build bench, or zig build release.
---

# C ABI, Bun FFI, fuzzing, and releases for zig-ocr

## 1. Build and verify every surface

```bash
zig build test --summary all           # Zig tests + C smoke test (tests/c)
zig build lib -Doptimize=fast          # static + shared lib + include/zig_ocr.h
bun test ts                            # Bun FFI binding against zig-out
zig build fuzz -Dfuzz-iterations=100000 -Dfuzz-seed=1
zig build bench -- zig-out/bench.json
zig build release                      # cross-compiled CLI release binaries
bun scripts/check-pin.ts               # verify Zig 0.17.1 & package version pin
```

## 2. ABI & commit conventions

- Keep [`src/capi.zig`](../../../src/capi.zig), [`include/zig_ocr.h`](../../../include/zig_ocr.h),
  and [`ts/index.ts`](../../../ts/index.ts) synchronized on every exported symbol
  or option struct change.
- Push small conventional commits directly to `origin/main` as the human author,
  with no `Co-Authored-By` trailers.
