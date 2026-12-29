# Kraken layer comparison

Use this probe to isolate differences in neural network inference. It applies
zig-ocr's line preparation once, runs each Zig layer, and streams the prepared
tensor and layer outputs to a Python process on the same machine. The probe
is a separate build target. The OCR library has no Python dependencies.

With the upstream Kraken environment from [scans.md](scans.md), run

```sh
zig build layers -Doptimize=fast
python3 bench/layers.py zig-out/bin/ocr-layers models/modern-print.safetensors tests/fixtures/kraken/text.png
```

Use a sequential Kraken recognition model. Each row compares the full NCHW
tensor at the named layer. Both networks use float32 on the CPU with dropout
disabled. The final linear layer returns logits. No decoding, lexicon or
reference text is involved.

- Local errors compare the Zig and Kraken operations on the same Zig input.
- Total errors compare each network's output after all operations up to that
  point. They include any error propagated from earlier layers.
- Max is the largest absolute difference. RMS is the root mean square error.
- Frame winners count time positions with a different highest-scoring class
  before CTC collapsing.

The script checks shapes, finite values and layer counts. It reports numerical
differences without imposing a single tolerance across layers of different
scales. It does not compare image transforms or the final page transcription.
