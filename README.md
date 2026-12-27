# zig-ocr

High-performance, zero-dependency OCR & HTR (Handwritten Text Recognition) library, trainer, versioned C ABI (`libzig-ocr`), Bun FFI binding (`zig-ocr`), and standalone CLI (`ocr`) written in pure Zig — designed to replace both [Kraken](https://github.com/mittagessen/kraken) (`kraken` + `ketos`) and [Tesseract](https://github.com/tesseract-ocr/tesseract) with a single native binary.

## Highlights

- **Zero Runtime Dependencies**: Pure-Zig PNG, JPEG, multi-page TIFF, BMP, and PNM codecs, Lanczos-3 resampling, `nlbin` / O(1) integral-image Sauvola / Otsu binarization, deskew, `CenterNormalizer` dewarping, archival card-strip cleaner (with dotted-baseline suppression & microfilm edge trimming), and NFC/NFD Unicode normalization.
- **Triple Model Format Compatibility**:
  - **Kraken 7 `.safetensors`** (read & write with full `kraken_meta` interoperability)
  - **Legacy Kraken CoreML `.mlmodel`** (pure-Zig Protobuf v3 wire decoder — no `coremltools`)
  - **Tesseract 4/5 `.traineddata`** (`TessdataManager` + `TESSDATA_LSTM` FP64/FP32 `tessdata_best` & INT8 `tessdata_fast` + `TESSDATA_LSTM_UNICHARSET` — no `libtesseract` or `libleptonica`)
- **Superior Decoding**: SIMD Greedy CTC + exact log-space **CTC Prefix Beam Search** + optional **Lexicon Prefix-Trie shallow fusion**, calibrated per-char/word/line confidence (0–100), normalized frame Shannon entropy, and exact pixel word bounding boxes.
- **Multi-Mode Layout Segmentation**: `line` (PSM 7), `column` and `block` (aliases using single-column projection, PSM 4 and 6), `sparse` (PSM 11), `auto` (X-Y cut `pageseg`), `multi` (automatic X-Y cut plus sparse detection), plus neural `blla` baseline segmentation.
- **Native CRNN+CTC Trainer (`ocr train`)**: Analytical reverse-mode backprop for Conv2d, GroupNorm, MaxPool2d, BiLSTM (BPTT), Linear, and log-space CTC Loss; AdamW + EMA weights + warmup/cosine LR + gradient clipping + on-the-fly augmentation & SpecAugment + `--base --resize union --freeze-backbone` transfer learning.
- **Rich Exporters**: Plain text, JSON, Tesseract-compatible 12-column TSV, hOCR, ALTO XML v4, and PageXML 2019-07-15.
- **Every Language Surface**: Native Zig module (`ocr`), versioned C ABI (`include/zig_ocr.h`), zero-copy Bun FFI binding (`ts/index.ts`), and 7-platform prebuilt CLI & shared libraries via Pantry.

## Requirements

- Zig `0.17.1`. `pantry install` provides it from `deps.yaml`.
- Bun 1.3.14 or newer, for the TypeScript/FFI binding and its tests.

## Quick Start

```sh
# Build CLI (`zig-out/bin/ocr`) and C ABI libraries (`zig-out/lib/libzig-ocr.*`)
zig build -Doptimize=fast
zig build lib -Doptimize=fast

# Fetch printed German + Fraktur models (from tessdata_best)
./zig-out/bin/ocr models get deu deu_latf -o storage/ocr/models

# Full-page OCR with word bounding boxes (replaces tesseract --psm 4 tsv)
./zig-out/bin/ocr read page.png -m storage/ocr/models/deu.traineddata -m storage/ocr/models/deu_latf.traineddata --mode column --format tsv

# Single-line / batch HTR with archival strip cleaning & lexicon beam search (replaces kraken)
./zig-out/bin/ocr read strip.png -m model_best.safetensors --mode line --preprocess card-strip --clean-name --beam-width 5 --lexicon names.txt

# Train / fine-tune a handwriting model (replaces ketos train)
./zig-out/bin/ocr train -t training.lst -e evaluation.lst -o models/nsdap --base base.mlmodel --resize union --freeze-backbone 250 --epochs 20 --ema 0.999 --augment
```

## Testing & Verification

```sh
zig build test --summary all            # All Zig modules, finite-diff gradient checks, synthetic HTR training, C99 smoke test
zig build test -Doptimize=safe          # ReleaseSafe verification
zig build fuzz -Dfuzz-iterations=20000  # Deterministic fuzzing across all parsers
zig build bench -- zig-out/bench.json   # zig-bench performance benchmarks
bun test ts                             # Bun FFI binding tests
bun scripts/check-pin.ts                # Toolchain & version pin check
```

## License

MIT
