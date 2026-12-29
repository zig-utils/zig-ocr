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

## Numerical checks

On Apple Silicon with Zig 0.17.1, pure-Zig fast kernels, Kraken 7.3 and
PyTorch 2.10.0, run the probe on all 39 PNGs in `tests/fixtures/kraken`.
These inputs stress tensor arithmetic. Their text is irrelevant to the
comparison, including when the script does not match the model.

| Model | Mean output RMS before | Mean output RMS after | Largest absolute error before | Largest absolute error after | Changed frame winners vs Kraken |
| --- | ---: | ---: | ---: | ---: | ---: |
| modern-print | 3.22e-6 | 1.85e-6 | 4.96e-5 | 3.53e-5 | 0 / 3,540 |
| antiqua | 3.41e-6 | 1.85e-6 | 1.79e-4 | 2.67e-5 | 0 / 3,540 |
| estrangela | 1.61e-5 | 9.32e-7 | 2.19e-4 | 5.72e-6 | 0 / 2,233 |

The baseline is `bf20fdc`. The table gives each image equal weight when
averaging output-layer RMS. Frame winners also agreed before the changes.
For the first two models the change comes from the LSTM gate functions.
For Estrangela the first GroupNorm layer dominated the error. Its mean local
RMS dropped from 6.69e-6 to 7.39e-8 with centered normalization and
double-precision reductions. These measurements do not establish a CER gain.
