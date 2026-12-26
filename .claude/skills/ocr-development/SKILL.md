---
name: ocr-development
description: Develop zig-ocr — pure-Zig OCR engine supporting Kraken safetensors/CoreML and Tesseract LSTM traineddata, page segmentation, archival microfilm preprocessing, CTC beam decoding, SIMD/Accelerate GEMM kernels, and native CRNN+CTC training. Use when editing src/image/, src/preprocess/, src/segment/, src/model/, src/tensor/, src/recognize/, src/train/, or src/export/.
---

# zig-ocr development

`zig-ocr` (`ocr`) is a zero-dependency, pure-Zig OCR engine (Zig `0.17.1`,
pinned across `build.zig.zon`, `deps.yaml`, CI, and `README.md`) with native
support for Kraken 7 `.safetensors`, legacy Kraken `.mlmodel`, and Tesseract
4/5 `.traineddata` models.

## 1. Architecture map

- Image decoders: [`src/image/`](../../../src/image/) (`Image.zig`, `png.zig` streaming per-scanline inflate, `jpeg.zig`, `tiff.zig`, `bmp_pnm.zig`, `detect.zig`)
- Preprocessing & layout segmentation: [`src/preprocess/`](../../../src/preprocess/) (`binarize.zig`, `deskew.zig`, `dewarp.zig`, `card_strip.zig`), [`src/segment/`](../../../src/segment/) (`pageseg.zig`, `blla.zig`, `types.zig`)
- Models & tensor kernels: [`src/model/`](../../../src/model/) (`Network.zig`, `vgsl.zig`, `safetensors.zig`, `mlmodel.zig`, `traineddata.zig`, `codec.zig`, `hub.zig`), [`src/tensor/`](../../../src/tensor/) (`Tensor.zig`, `gemm.zig`, `ops.zig`, `rnn.zig`), [`src/cpu.zig`](../../../src/cpu.zig)
- Recognition, training & export: [`src/recognize/`](../../../src/recognize/) (`Recognizer.zig`, `ctc.zig`, `postprocess.zig`), [`src/train/`](../../../src/train/) (`Trainer.zig`, `ctc_loss.zig`, `optim.zig`, `augment.zig`), [`src/export/formats.zig`](../../../src/export/formats.zig), [`src/eval.zig`](../../../src/eval.zig)

## 2. Performance & accuracy invariants

- **Streaming memory discipline:** Keep image decode (e.g. per-scanline PNG
  inflate) and BLIS L1-packed `sgemmNT` / fused tile Conv2D / AVX2 `vpmaddwd`
  INT8 matmul allocation-lean and cache-resident.
- **Page segmentation & archival regression guards:** Changes to
  `src/segment/pageseg.zig` (microfilm border masking, 2-up horizontal split,
  `splitMergedDoubleLines`, 2-column balancing) or `src/preprocess/` must add
  synthetic geometry regression tests so bold stamped headers/numbers and
  multi-column pages never regress.
- **Portable SIMD + opt-in Accelerate:** `-Daccelerate=true` links Apple
  Accelerate BLAS (`cblas_sgemm` / AMX) on native macOS; default builds must
  stay 100% pure Zig across all platforms.

## 3. Core commands

```bash
zig build -Doptimize=fast
zig build -Doptimize=fast -Daccelerate=true
zig build test --summary all
zig build test -Dtest-filter=<substr>
zig build test -Doptimize=safe
bun scripts/check-pin.ts
```
