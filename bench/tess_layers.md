# Replaying native Tesseract layers

This developer probe isolates the recurrent stack and classifier. Native
Tesseract and Zig start from the same max-pool tensor, so image normalization,
random convolution padding, segmentation and decoding cannot affect the
comparison. The native executable is used only to capture traces. No reference
text is involved.

## Capture

In a private checkout of [Tesseract 5.5.4](https://github.com/tesseract-ocr/tesseract/blob/5.5.4/src/lstm/series.cpp),
add the following function inside the tesseract namespace in
`src/lstm/series.cpp`. Use a little-endian host with 32-bit int and float.

```cpp
static void dump_io(const NetworkIO *v) {
  const char *path = getenv("TRACE_NET");
  if (!path) return;
  FILE *file = fopen(path, "ab");
  if (!file) abort();
  int dims[] = {v->Width(), v->NumFeatures(), v->stride_map().Size(FD_HEIGHT),
                v->stride_map().Size(FD_WIDTH)};
  fwrite(dims, sizeof(dims), 1, file);
  std::vector<TFloat> row(dims[1]);
  for (int t = 0; t < dims[0]; ++t) {
    v->ReadTimeStep(t, row.data());
    for (auto x : row) {
      float y = x;
      fwrite(&y, sizeof(y), 1, file);
    }
  }
  if (ferror(file) || fclose(file)) abort();
}
```

In `Series::Forward`, immediately after each of its three child
`Forward` calls, call `dump_io` on that call's output argument. In order,
these are `buffer1`, `i + 1 < stack_size ? buffer2 : output` and
`i + 2 < stack_size ? buffer1 : output`. Build with FAST_FLOAT enabled and
OpenMP off. Use the same tessdata_fast English model for both engines.

```sh
traces=$(mktemp -d)
for image in tests/fixtures/kraken/*.png; do
  TRACE_NET="$traces/$(basename "$image").bin" "$TESSERACT" "$image" stdout \
    --tessdata-dir "$TESSDATA" --psm 13 -l eng >/dev/null || exit 1
done
zig build layers -Doptimize=fast -j1
python3 bench/tess_layers.py zig-out/bin/ocr-layers "$TESSDATA/eng.traineddata" \
  --layers 10 --pool 4 --start 2 --blank 110 "$traces"/*.bin
```

Run again with `--int8` for the compact path. Python requires NumPy.
Each line can produce multiple passes. Use a new trace directory for each
run because the instrumented build appends every pass.

## Interpretation

Check the model topology before choosing indices. In this English network,
the ten records are the input, patch extraction, convolution activation,
its enclosing series output, pool, four recurrent outputs and softmax.
Record 4 feeds Zig layer 2 (zero-based). Native blank 110 trades places
with class zero on import. The script applies that same permutation and
compares native probabilities with softmax of the Zig logits.

Rows report cumulative RMS error at each layer following the injected
tensor, then the count of changed top classes over all time steps.
The summary averages RMS equally over passes and counts every frame.
This measures numerical agreement, not recognition accuracy.

## Baseline

Using Zig 0.17.1 with pure Zig kernels on Apple Silicon, revision
`6c428fa`, Tesseract 5.5.4 and the English fast model, the 39 fixture
images produced 48 passes including retries. All passes were scored.

| Path | LSTM 1 | LSTM 2 | LSTM 3 | LSTM 4 | Probability RMS | Frame disagreements |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 0.003557 | 0.003349 | 0.004609 | 0.005738 | 0.004755 | 72 / 3295 |
| Compact INT8 | 0.003810 | 0.003754 | 0.005312 | 0.006718 | 0.005310 | 72 / 3295 |

The first measurable difference after injection is the vertical LSTM.
Tesseract's integer NetworkIO rounds the hidden output to multiples of
1/127 before the next recurrent step. The floating-point path retains
that extra precision. The compact path also rescales input and recurrent
weights independently, whereas the file stores one scale per combined row.

## Rejected inference changes

The following experiments used the same native traces. They are diagnostics,
not shipped engine options.

| Experiment | Frame disagreements on first passes | UNLV character edits | UNLV word edits |
| --- | ---: | ---: | ---: |
| Default | 51 / 2707 | 220 | 162 |
| Round convolution and recurrent outputs to signed bytes, clip cell | 32 / 2707 | 223 | 161 |
| Also interpolate sigmoid and tanh on the native grid | 12 / 2707 | 225 | 163 |
| Compact integer dot products, shared scale and native grid | 5 / 2707 | 225 | 163 |

On **all** 48 passes including retries, the integer prototype had five
disagreements in 3,295 frames and mean probability RMS 0.000186.
The shipped compact path had 221 character and 159 word edits across
the 20 [magazine zones](unlv.md). The prototype had three more character
edits on the first page and one more on the second. Exact zones stayed at
two. Gains on individual words were offset by new errors in spacing,
punctuation and character recognition. Keep the existing path until the
effect of input preparation and line crops is isolated.

The layer experiment injects native pool outputs. The page experiment uses
Zig's own crops, resampling, contrast and convolution boundary handling.
The two experiments answer different questions. Neither uses ground truth
during inference.
