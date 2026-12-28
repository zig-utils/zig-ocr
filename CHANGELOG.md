# Changelog

## v0.8.32 (2026-12-28)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.31...v0.8.32)

- Prevent a noisy alternate view from replacing a decoded initial with repeated strokes. Preserve original readings, dictionary matches and German triple letters.
- Compare multiple scales for isolated narrow glyphs and recover missing characters between separate groups of strokes in Kraken lines.

## v0.8.31 (2026-12-28)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.30...v0.8.31)

- Keep the last letter and comma together in letter-spaced names, including names followed immediately by a given name.
- Keep a contiguous ch inside spaced German words. Separate a following capital when a mixed-case word ends.

## v0.8.30 (2026-12-28)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.29...v0.8.30)

- Keep a typed comma between a surname and a given name when the original has no space. Continue to discard text in the neighboring address column.
- Separate wrapped rows before resizing, recover sparse ink on faded lines and keep upright letters in stacked labels.

## v0.8.29 (2026-12-28)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.28...v0.8.29)

- Measure horizontal ink on each row, with optional vertical bands for tilted text and rules.
- Add the same single-decode measurement to the C ABI and Bun with `projectInkRowsBytes`.

## v0.8.28 (2026-12-28)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.27...v0.8.28)

- Measure column ink in a rectangular area of a grayscale image without allocating a crop.
- Expose the same measurement for encoded pages through `projectInkBytes` and the C ABI.

## v0.8.27 (2026-12-28)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.26...v0.8.27)

- Recognize clipped form labels before compound surnames without losing the printed hyphen.
- Handle a degraded colon read as a question mark or asterisk after a dotless label fragment.

## v0.8.26 (2026-12-28)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.25...v0.8.26)

- Preserve a spaced hyphen between surname parts followed by a given name.
- Keep the printed final period on engineering titles.
- Remove detached name labels with a dotless initial and a rule in place of the colon.

## v0.8.25 (2026-12-28)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.24...v0.8.25)

- Remove detached lowercase name-label remnants with a faint final letter and colon when two name tokens follow.

## v0.8.24 (2026-12-28)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.23...v0.8.24)

- Handle clipped lowercase name labels when the printed colon loses its upper dot.
- Improve line recognition using stroke contours, local paper levels and alignment across sampling scales.
- Separate broken form borders from the writing and preserve isolated strokes in uneven margins.

## v0.8.23 (2026-12-28)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.22...v0.8.23)

- Separate words joined by dotted rules and keep adjacent address text out of name recognition.
- Recognize clipped lowercase name labels ending in a dash while preserving initials and hyphenated names.
- Recover faint grayscale strokes before resampling and check frame entropy before replacing a Kraken reading.

## v0.8.22 (2026-12-28)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.21...v0.8.22)

- Strip printed Zuname headings and clipped variants before names on dotted rules. Preserve comma-separated surnames.
- Improve sampling of small type and faint strokes, wide margins and line boundaries in Tesseract and Kraken.
- Compare complementary alphabets by word position and document the results on 636 scans.

## v0.8.21 (2026-12-28)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.20...v0.8.21)

- Remove clipped, lowercase "Name:" headings with a leading stroke. Keep capitalized surnames and names followed by commas intact.
- Repair interrupted strokes in grayscale scans and restrict Kraken stroke repair to textured backgrounds.
- Improve Greek and Latin print recognition with a wider model and separate recurrent features. Document results across 636 scans.

## v0.8.20 (2026-12-28)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.19...v0.8.20)

- Release intermediate line recognition buffers as each layer finishes. A single worker used 199 MiB of peak resident memory on 48 historical name strips, down from 284 MiB. Text and scores were identical.
- Improve line scale estimation on grayscale Tesseract inputs and printed identifier recognition in Kraken.
- Extend the modern print alphabet and support transferring the extra characters between aligned checkpoints.

## v0.8.19 (2026-12-28)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.18...v0.8.19)

- Reduce temporary memory for full-page Sauvola and nlbin filters by keeping sums per column. Both filters matched their previous output pixel for pixel on 122 archive scans.
- Improve recognition of sideways lines, low-resolution print and form fields. Keep neighboring strokes and table rules out of line height estimates.
- Add an optional Greek and Latin print checkpoint and document recognition gains and regressions on 636 scans.

## v0.8.18 (2026-12-27)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.17...v0.8.18)

- Preserve initials, capital I suffixes and printed periods on abbreviated names and titles when cleaning form fields.

## v0.8.17 (2026-12-27)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.16...v0.8.17)

- Check printed colons and word positions before expanding clipped form labels into names. Preserve the original pixels, raw reading and known spellings.

## v0.8.16 (2026-12-27)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.15...v0.8.16)

- Recover faint fixed-pitch stamps with a separate contrast pass. Preserve the original ink levels for recognition and prioritize strong bands.

## v0.8.15 (2026-12-27)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.14...v0.8.15)

- Locate fixed-pitch stamp runs on scanned forms from Zig, C and Bun. Return normalized cells and neighboring ink for classification.
- Preserve fine marks during Kraken line reduction, improve Syriac training coverage and update the Estrangela model.

## v0.8.14 (2026-12-27)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.13...v0.8.14)

### Features

- **recognize**: add heterogeneous full-page printed+HTR spatial per-word fusion (`fusePrintedWithHtrWords`), restore logical reading order for bidirectional lines, and align text, confidence, and word boxes to complete codec tokens by [@chrisbbreuer](https://github.com/chrisbbreuer)
- **ctc**: stream frames with rolling beam storage, constrain beam search and lexicon scoring to valid code sequences, retain weak frame evidence across wide alphabets, and score right-to-left prefixes in reading order by [@chrisbbreuer](https://github.com/chrisbbreuer)
- **tesseract**: import variable-length recoders, normalize line contrast from stroke/background extrema, preserve stroke intensity during resampling, and compare line polarity via nonblank frame probabilities by [@chrisbbreuer](https://github.com/chrisbbreuer)
- **kraken**: center strided convolutions on the trained sampling grid, honor declared line dimensions, rectify box lines from ink geometry, and export native token maps & CoreML custom reshape layers by [@chrisbbreuer](https://github.com/chrisbbreuer)
- **cli / export / unicode**: stream bounded ordered batches & multipage files, generate canonical Unicode normalization/lowercase tables, and add length-indexed lexicon lookup by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Bug Fixes

- **segment / image / ffi**: separate neural ridges across gutters, validate PNG CRCs / JPEG markers / TIFF strips, enforce strict v1 FFI layouts and atomic checkpoint writes, and align bidirectional CTC training targets by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Contributors

- [@chrisbbreuer](https://github.com/chrisbbreuer)

## v0.8.13 (2026-12-26)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.12...v0.8.13)

### Features

- **ctc**: add typewriter visual confusion pairs (c/f, e/s, f/h, g/y) ([`11da16c`](https://github.com/zig-utils/zig-ocr/commit/11da16c17273e0222796caea9d0c2f3915ae5039)) by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Bug Fixes

- **ocr**: strip stray name labels before full names ([`72d9df1`](https://github.com/zig-utils/zig-ocr/commit/72d9df17b136695f0026ef8b1a5c2008633299e2)) by [@chrisbbreuer](https://github.com/chrisbbreuer)
- **ctc**: reserve blank without losing the best character ([`5a67d05`](https://github.com/zig-utils/zig-ocr/commit/5a67d0564ab1df0719e7a518a939da2bcb579097)) by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Contributors

- [@chrisbbreuer](https://github.com/chrisbbreuer)

## v0.8.12 (2026-12-26)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.11...v0.8.12)

### Features

- **pageseg**: add 15-slope (±2.5°) thin-stroke Hough tilted vertical-divider detector & eraser for single/double/triple column dividers (`|`, `||`, `|||`), trim margin dust specks from active ink bounds, and tighten pure-white gutter speck tolerance so single-line words are never sliced by [@chrisbbreuer](https://github.com/chrisbbreuer)
- **recognize**: add spatial per-word CTC-confidence fusion (`fusePageWordsByOverlap`) for full-page multi-model OCR (`deu`+`deu_latf`) preserving stamped digits while adopting crisp Fraktur labels, plus automatic gamma-darkened fallback for faint lines by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Bug Fixes

- **preprocess**: upgrade `eraseIsolated2DDots` to tilt-tolerant 2D dot-chain erasure and strip residual edge vertical divider bars in `cleanSegmentedPageLine` by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Contributors

- [@chrisbbreuer](https://github.com/chrisbbreuer)

## v0.8.11 (2026-12-26)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.10...v0.8.11)

### Bug Fixes

- **pageseg**: tighten `splitMergedDoubleLines` thresholds (`2.15×` median height with `<= 28%` valley, `3.3×` stacked threshold) so tall bold stamped membership numbers are never sliced horizontally in half by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Contributors

- [@chrisbbreuer](https://github.com/chrisbbreuer)

## v0.8.10 (2026-12-26)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.9...v0.8.10)

### Bug Fixes

- **pageseg**: isolate main bright microfilm frame past peeking adjacent frames and dark film divider bars, bridge thin vertical/horizontal form rules cleanly, and add horizontal-first 2-up stacked-card X-Y splitting by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Contributors

- [@chrisbbreuer](https://github.com/chrisbbreuer)

## v0.8.9 (2026-12-26)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.8...v0.8.9)

### Bug Fixes

- **pageseg,preprocess,recognize**: mask dark microfilm borders and embedded frame counters, add balanced 2-column X-Y cut, split merged double lines before proportional re-padding, add 2D isolated-dot baseline cleaning for full-page lines, and guard full-page same-family ensembles against Fraktur fallback dropping typewriter words ([`2f3dfef`](https://github.com/zig-utils/zig-ocr/commit/2f3dfef)) by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Contributors

- [@chrisbbreuer](https://github.com/chrisbbreuer)

## v0.8.8 (2026-12-25)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.7...v0.8.8)

### Performance Improvements

- **gemm,ops**: add AVX2 `vpmaddwd` 16-wide INT8 matmul (`1.45×` faster `deu`, `1.91×` faster INT8 BiLSTM), fused tile Conv2D bias/activation, SIMD-8 MaxPool2d, in-place inference GroupNorm, zero-copy SIMD tensor normalization, and in-place soft LUT stretch ([`339fe50`](https://github.com/zig-utils/zig-ocr/commit/339fe5073d8330e29317b8794d6b6bb767ef1334)) by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Contributors

- [@chrisbbreuer](https://github.com/chrisbbreuer)

## v0.8.7 (2026-12-25)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.6...v0.8.7)

### Performance Improvements

- **png,gemm**: stream PNG inflate per-scanline (780x less decode RAM) and BLIS L1-pack sgemmNT ([`019d8e0`](https://github.com/zig-utils/zig-ocr/commit/019d8e0e127739d1b9299f46ad1bb0cb8ee91141)) by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Contributors

- [@chrisbbreuer](https://github.com/chrisbbreuer)

## v0.8.6 (2026-12-25)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.5...v0.8.6)

### Performance Improvements

- **png**: SIMD-4 Paeth/Sub unfilter, SIMD-8 RGB-to-gray, zero-clone unsharp, and 8-thread bytes batch pool ([`53b8b72`](https://github.com/zig-utils/zig-ocr/commit/53b8b7240753fcc2f7566c73a33256f6692429a4)) by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Contributors

- [@chrisbbreuer](https://github.com/chrisbbreuer)

## v0.8.5 (2026-12-25)

[Compare changes](https://github.com/zig-utils/zig-ocr/compare/v0.8.4...v0.8.5)

### Bug Fixes

- **deskew**: restore full f32 bilinear precision in rotateDegrees ([`a7d2686`](https://github.com/zig-utils/zig-ocr/commit/a7d2686303c36c5264972c688c9e505e55e846bf)) by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Contributors

- [@chrisbbreuer](https://github.com/chrisbbreuer)

## v0.8.4 - 2026-12-25

- perf(preprocess): lazy cardStripSoft, L1 sliding box-sum flatten, fixed-point deskew, and fast histogram (1e11451)
- perf(tensor): row-tile conv2d im2col into L2/L3-hot 2 MB buffers (630fd12)

## v0.8.3 - 2026-12-25

- perf(gemm,batch): add BLIS L1-packed 6x16 sgemmNN, 8-thread batching, soft early-skip, and Geborene/Verehelichte cleanup (1c9fccc)

## v0.8.2 - 2026-12-25

- feat(recognize): add heterogeneous ensemble token fusion, hybrid consensus, and archival cleanup (6eb6efa)
- feat(preprocess): add soft grayscale card-strip pipeline and border/valley isolation upgrades (643e19e)
- perf(tensor): avoid scalar libm fmaf on baseline x86_64 and ship AVX2+FMA linux-x64 lib (2961edb)

## v0.8.1 - 2026-12-25

- fix(recognize): use proportional resize for Kraken L models and improve name postprocessing (4815505)
- fix(capi): link libc and use c_allocator for multi-threaded dlopen FFI on Linux (d732f1e)
- fix(model): support Kraken 7 O{name} VGSL syntax and H*C S1(1x0)1,3 reshape permutation (b01d72a)

## v0.8.0 - 2026-12-25

- fix(segment): use transitive reading-order sort, SIMD input norm, and split glued Dr. honorifics (4506d6a)
- fix(preprocess): preserve two-word given names from right-rule/bleed cuts and vectorize deskew (87d3f5e)

## v0.7.0 - 2026-12-25

- feat(cli): add ram_bytes to model info, RAM column to models list, and p50/p95/--preprocess to ocr bench (eae9b50)
- perf(model): skip eager gradient allocation on traineddata load and expose exact memoryBytes() (c7fed93)
- perf(ctc): add specialized 3x3 MaxPool, streaming SIMD greedy CTC, arena beam search, and zero-alloc lexicon lookup (6f9404c)
- perf(preprocess): use row-major scans, O(W) monotonic-deque ink floor, fsqrt gamma, and zero-clone crops (4b224d4)

## v0.6.0 - 2026-12-25

- feat(api): add zero-disk batch-bytes recognition and in-memory strip preprocessing to C ABI and Bun FFI (9176a7a)
- feat(cli): add Markdown/CSV exporters, stdin pipes, parallel batch read, and models list (9c1a367)
- perf(image): vectorize horizontal Lanczos-3, PNG unfiltering, and fix symlinked parent dirs (e89dc19)
- perf(model): lazily allocate gradients and drop redundant FP32 weights on INT8 models (c06246a)
- perf(tensor): add ARMv8.2 SDOT INT8 kernels, SIMD fastExp, batched LSTM, parallel BiLSTM, and fast im2col (9cfb7f2)

## v0.5.0 - 2026-12-24

- feat(api): add multi-threaded native ocr_recognize_batch_files_v1 C ABI and Bun FFI batch recognition (9880e1d)
- perf(pipeline): use u64 integral Sauvola/NLBin, incremental deskew, banded CTC loss, SIMD AdamW, and parallel eval (8e86a2d)
- perf(tensor): add 8-row INT8 GEMV, 2x4 INT8 GEMM, fused LSTM bias, SIMD GroupNorm, and fast 2x2 MaxPool (cbab650)

## v0.4.2 - 2026-12-24

- feat(preprocess): add column-windowed local ink-floor contrast recovery for uneven ribbon wear and restore 0.86 white-floor knee (810af6c)

## v0.4.1 - 2026-12-24

- fix(accuracy): preserve faint ink strokes in baseline erasure/flattening, add thickened TTA view, and clean comma/wom/slash debris (74373bd)

## v0.4.0 - 2026-12-24

- feat(api): expose tta flag in C ABI, Bun FFI, and ocr read/eval CLI (0de948c)
- feat(accuracy): add OCR visual-confusion lexicon reranker and multi-view morphological TTA consensus (80a2239)
- feat(preprocess): add 3x3 unsharp stroke de-blurring, optimal 20% Tesseract scale padding, and Woh/comma debris cleanup (914bd1f)

## v0.3.0 - 2026-12-24

- feat(cli): upgrade ocr eval with multi-model, preprocessing, lexicon fusion, INT8, and throughput metrics (8ab038c)
- perf(tensor): add 16-wide dynamic INT8xINT8 SIMD matmul, 2x4 sgemmNT, and vectorized fused Conv2d activations (69fc2b2)
- feat(accuracy): add local background flattening, wide-gap compression, deskew, blank-skipping beam search, and multi-model early exit (c3dbdcb)

## v0.2.3 - 2026-12-24

- fix(ts): guard zero-length CString in takeOwnedString (2f5f367)

## v0.2.2 - 2026-12-24

- fix(ts): narrow readonly string[] cleanly in OcrLexicon.fromText and cancel superseded CI runs (4e77704)
- fix(ts): narrow string | readonly string[] in OcrLexicon.fromText for strict tsc (8050016)

## v0.2.1 - 2026-12-24

- fix(ts): pass 64-bit bigint handles directly to Bun FFI ptr symbols (dd71559)

## v0.2.0 - 2026-12-24

- ci(release): parallelize 7-platform cross-compilation matrix (f24cb9a)
- feat(api): add C ABI/FFI lexicon handles, model info, INT8 quantization, segmentation, and ocr bench/quantize CLI (6ac8bb7)
- feat(codecs): add TIFF LZW + horizontal predictor decoding and morphological/slant HTR augmentation (bc32e67)
- perf(tensor): add SIMD sgemv, vectorized LSTM gates, 4-row INT8 matmul, and native INT8 safetensors quantization (c431091)
- feat(accuracy): add pad-exact word boxes, exact beam spans, scale-aware dotted-baseline erasure, and pageseg rule removal + valley splitting (fa85320)

## v0.1.0 - 2026-12-24

- fix(cpu): use Linux AT_HWCAP constant for aarch64 runtime detection (94c5ea7)
- feat(cli): add ocr CLI, versioned C ABI, Bun FFI binding, fuzzer, and zig-bench suite (0e37747)
- feat(train): add native analytical-backprop CRNN+CTC trainer with AdamW, EMA, and augmentation (ddb3134)
- feat(recognize): add CTC greedy/prefix beam search, lexicon trie, form-name cleaner, and hOCR/ALTO/PageXML/TSV exporters (6959dd1)
- feat(model): add VGSL compiler and triple .safetensors, .mlmodel, and .traineddata model loader (cffcba9)
- feat(tensor): add cache-blocked SIMD SGEMM, Conv2d, GroupNorm, MaxPool2d, and fused BiLSTM with backprop (26d9f97)
- feat(preprocess): add nlbin, Sauvola, deskew, dewarp, card-strip cleaner, and page/blla segmentation (6483b2e)
- feat(image): add pure-Zig PNG, JPEG, TIFF, BMP, PNM codecs, Lanczos3, and Unicode NFC/NFD (b0473d8)
- chore: scaffold zig-ocr package, Zig 0.17.1 build, and Pantry CI/release workflows (27648a6)
