# Project skills

Packaged workflows for developing and verifying `zig-ocr`.

| Skill | Use it for |
| --- | --- |
| [`ocr-development`](ocr-development/SKILL.md) | Kraken/Tesseract models, `pageseg`/archival preprocessing, CTC decoding, SIMD/Accelerate GEMM, CRNN trainer. |
| [`c-abi-ffi-and-testing`](c-abi-ffi-and-testing/SKILL.md) | `zig build lib`, C99 ABI (`include/zig_ocr.h`), Bun FFI `ts/`, fuzzing, benchmarks, pin checks. |

`.agents/skills` symlinks to this directory so all agent tools share one copy.
