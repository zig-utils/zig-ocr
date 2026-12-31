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

## Isolating input and convolution differences

With the same captures, supply the directory containing the original
images. Each trace must be named after its image including the extension,
followed by `.bin`. This compares only the first pass of each image,
since subsequent passes may use different polarity. Shape mismatches
stop the comparison so that no frames are silently dropped or realigned.

```sh
python3 bench/tess_layers.py zig-out/bin/ocr-layers "$TESSDATA/eng.traineddata" \
  --layers 10 --pool 4 --start 2 --blank 110 --images tests/fixtures/kraken \
  "$traces"/*.bin
```

The image run starts with Zig's own decoding, scaling and normalization.
The replay run injects native record zero into Zig layer zero. Both use
the original model and compare their final frame winners to native
softmax. The two pool columns measure RMS against native record four.
The last row below uses the original pool probe, counting only rows
ending in `#0` in the pass name.

| Starting point | Mean input RMS | Mean pool RMS | Different winners / frames |
|---|---:|---:|---:|
| Original image | 0.16138 | 0.11469 | 170 / 2707 |
| Native normalized input | 0 | 0.06597 | 86 / 2707 |
| Native max-pool output | — | 0 | 51 / 2707 |

The 39 fixtures at `f498880` include 14 exact input tensors. Three
fixtures (book-test-0, clusters-test-112 and faces-short-test-128)
account for 51 disagreements from the image and two on input replay.
Logging the first black and white points at the end of native
`ComputeBlackWhite` gave black levels of 254.015, 254.034 and 254.105
and white levels of 255.738, 255.750 and 255.750. The resulting contrast
window is under two grayscale levels wide in each case. Matching these
values is a poor objective for reading dark strokes on white paper.

Even with identical input, convolution differs at the boundary. Native
`Convolve::Forward` randomizes out-of-bounds patch entries and Zig pads
with zero. Quantization also affects interior samples. The counts are
paired diagnostics, not additive estimates of each layer's error or a
measurement of transcription accuracy.

### Convolution boundary experiment

Starting from identical input, the one-pixel perimeter accounted for
99.74% of summed squared convolution error and 99.91% of summed squared
pool error across the 39 images. The pooled interior RMS over all scalar
samples was 0.00218 versus 0.15112 on the perimeter. These are pooled
sample statistics, unlike the per-image averages above.

The native recognizer initializes its generator from the model's
`sample_iteration_` times `0x10000001` and consumes one draw before the
first image. Convolution fills missing samples in destination row order,
then kernel column, kernel row and input channel order. This differs
from the weight order in Zig. Advancing the sequence in matrix storage
order, or restarting it for each tile, gives different patches.

A pure-Zig prototype replayed this sequence for the first convolution.
The following are diagnostic results with the same traces and model.

| Prototype | Pool RMS on native input | Changed with native input | Changed from image |
|---|---:|---:|---:|
| Seeded padding | 0.0021972 | 50 | 139 |
| Also byte activations and native interpolation | 0.00000517 | 12 | 134 |
| Also shared-scale compact dot products | 0.00000517 | 5 | 136 |

All counts are out of 2,707 first-pass frames. Two images still differed
at the pool output with byte activations. These two images had no
classifier disagreements on replay.

Fusing the interpolation and cell multiply-adds in the compact prototype
left four disagreements on native input and 138 on images. Replaying
the native pool, the four disagreements occurred in just two lines,
`faces-short-test-5.png` and `text.png`. Trace the first differing hidden
byte in each before changing the recurrence again.

### Recognition cross-check

The next comparison uses each reader's own inputs, with no replay. The
magazine runs use the [20 UNLV zones](unlv.md) without deskew. The
historical runs use all [65 OCR-D line polygons](ocrd.md) and deu_latf.
The entries are character edits, word edits and exact zones or lines.

| Reader | Magazine | Historical |
|---|---:|---:|
| Default | 190 / 132 / 2 | 233 / 117 / 18 |
| Seeded padding | 183 / 128 / 2 | 248 / 119 / 19 |
| Also byte activations and native interpolation | 186 / 130 / 2 | 247 / 120 / 19 |
| Also shared-scale compact dot products | 186 / 130 / 2 | 244 / 118 / 19 |

Padding alone reduced magazine character edits on both pages, from 88
to 84 and 102 to 99. With deskew at −2°, edits increased from 206 to
210. On the four historical pages, character edits went from 80, 13,
120 and 20 to 86, 16, 127 and 19. The historical losses persisted
across both integer variants. These experiments remain outside the
shipped reader.

The compact prototype took 9.73 s and 15.4 MiB peak RSS on the magazines,
14.85 s and 38.0 MiB on the historical lines. The corresponding runs
without compact dot products took 13.19 s and 26.3 MiB, then 22.98 s and
48.8 MiB. These are single runs on a busy machine.

### Precision of serialized gate scales

A further compact prototype matched **all four recurrent tensors on all
48 passes**, with zero changed frame winners in 3,295 frames and mean
probability RMS 2.345e-8 when starting from native pooling. From normalized
native input, 37 of 39 first-pass pool tensors were exact and all 2,707
winners matched. From the original image, 136 frame winners still differed.

The residual error in the previous experiment first appeared in the
summarizing LSTM. For `text.png`, `faces-short-test-5.png` and
`antiqua-test-17.png`, the first different output columns were 20, 60
and 2 respectively. Compare every internal step, since a one-byte
difference can propagate through several steps before the summary.

For a double-serialized integer matrix, native FAST_FLOAT divides the
stored double by 127 **before** narrowing to float. Reconstructing this
scale from the largest dequantized weight changed 54 of 192 row scales
in the first LSTM. The signs and magnitudes of the original signed bytes
were identical. The changed scales alone produced gate differences up
to 1.19e-7. To isolate the source, capture the four activated gate vectors,
cell state and exposed output after `FuncMultiply<HFunc>` in the native
LSTM forward pass. Using the original scales, fused interpolation and
a fused input-gate product added to the already rounded forget term
reproduced every captured gate on these three lines.

The result applies to the experimental implementation. The normal reader
still uses its existing floating-point gates. The compact candidate and
shipped compact reader had the following full-image results. Entries
are character edits, word edits and exact matches.

| Compact path | UNLV | OCR-D JPEG polygons | OCR-D TIFF polygons |
|---|---:|---:|---:|
| Existing | 189 / 130 / 2 | 240 / 120 / 19 | 1453 / 1047 / 27 |
| Serialized scales with integer recurrence and seeded padding | 186 / 130 / 2 | 250 / 120 / 19 | 1407 / 1034 / 30 |

The TIFF run used every annotated polygon on the six historical pages
(325 lines, 11,641 characters, 2,036 words). Five pages improved in
character edits. Aepinus regressed from 166 to 171 character edits and
110 to 112 word edits. On Aventinus character edits fell by two while
word edits rose from 116 to 121. Arnold accounts for 35 of the 46
character edits saved. Separate page results matter here.

On those TIFFs the candidate took 269.3 seconds and peaked at 37.8 MiB,
versus 94.3 seconds and 53.5 MiB for the existing compact implementation.
The machine was under variable load. For a fair throughput decision,
benchmark the integer matrix-vector operations in isolation. Keep the
serialized row scales and measure the cost of per-step conversions before
considering a change to the compact reader.

### Integer recurrence cost and padding control

On an ARM64 host, the English compact model produced 339 input columns
for UNLV crop `3-10.png`. Each run loaded and prepared the model once,
then ran each layer once to derive the next input and 35 more times
on that same input. Median process instruction counts across three
interleaved runs with Zig 0.17.1 and `-Osmall` were

| Implementation | Billions of instructions |
|---|---:|
| Existing compact reader | 1.049 |
| Experimental integer recurrence | 3.012 |
| Integer recurrence with shared signed dot products and precomputed bias contributions | 1.980 |

The two experimental implementations produced identical hashes at all
seven layer outputs on this crop. The optimized version still used
about 89% more instructions than the shipped reader. This comparison
includes setup and layer dispatch. It does not measure page throughput.

With zero convolution padding the optimized integer prototype produced
191 / 133 / 2 on UNLV, 242 / 121 / 18 on the JPEGs and 1458 / 1056 / 27
on the TIFFs, using the same units and inputs as above. On the TIFFs,
two pages improved in character edits, three regressed and one tied.
The earlier TIFF gain did not survive removal of seeded padding.
Before enabling this path, compare the native input pixels and border
activations on the regressing pages and profile the remaining conversions.

### German Fraktur replay

Use the 22 [Clauren 0038 polygons](ocrd.md#jpeg-input-fidelity) in PAGE
order with the German Fraktur fast model. Use `--psm 13 -l deu_latf`
during capture and `--layers 10 --pool 4 --start 2 --blank 98` during
replay. The model has 48 input rows and 99 output classes. Each line
produced one native pass, for 4,904 frames in total.

| Starting point | Default changed frames | Experimental integer changed frames |
|---|---:|---:|
| PNG | 470 | 462 |
| Native normalized input | 262 | 0 |
| Native pool | 83 | 0 |

The default pool replay had recurrent RMS errors of 0.003181,
0.003239, 0.004290 and 0.006176 in layer order. With the experimental
integer implementation, all four recurrent outputs matched exactly
and mean probability RMS was 1.89e-8. The two initial input tensors
from PNG differed by 0.0540 RMS on average.

For an isolated greedy comparison, collapse adjacent equal argmax
classes, remove blank, then concatenate the model's single-ID labels.
Use the same operation on the native classifier and on each replay.
Keep all 761 reference characters and 134 words. This bypasses the
production reader's retries, spacing rules and word decoder.

| Greedy classifier | Character edits | Word edits | Exact lines |
|---|---:|---:|---:|
| Native | 96 | 57 | 2 |
| Default from PNG | 87 | 58 | 2 |
| Default from native normalized input | 90 | 61 | 2 |
| Default from native pool | 97 | 56 | 2 |
| Experimental integer from PNG | 86 | 55 | 2 |

Of 462 changed experimental frame winners, the resulting strings
differed from the native greedy output on 14 lines, with 41 character
edits between the two sets of predictions. Exact native replay on
this model does not justify replacing the current preprocessing.

### Korean recoder diagnosis

Use the first 24 [Korean fixture records](fidelity.md#korean-line-images)
and the same pinned Korean fast model for both engines. Run the capture
above with `-l kor --psm 13`, then the two probes with `--layers 10
--pool 4 --start 2 --blank 143`. Each trace had one pass.

| Starting point | Different top classes / 4,279 frames |
|---|---:|
| Original image | 90 |
| Native normalized input | 77 |
| Native max-pool tensor | 38 |

Mean RMS between normalized inputs was 0.04848. On native pool replay,
the following four recurrent layers had mean RMS errors of 0.00309,
0.00318, 0.00427 and 0.00639. The classifier probability RMS was 0.00224.

On zero-based line 9, immediately before the apostrophe, class 143
(space after the import permutation) reached probability 0.408 in Zig
and 0.366 in native output at frame 172. Both lost to blank. Only the
native reader returned a space. On line 11 every image-probe winner
matched across the engines. Frames 66 and 67 gave adjacent competing
final consonants, classes 127 and 140. The final line readings differed.
Inspect how the production line reader prepares and ranks alternate
views, and how each decoder integrates rival alignment paths. A wider
beam alone did not recover either line.

### Linear interpolation against Leptonica

For [KORIE](korie.md) offset 7 take the 117 original field images
where scaling to 48 rows gives a height ratio of at least 0.7.
Use the nearest integer proportional width. Compare
`tesseract_scale.linear` directly with Leptonica's `pixScaleGrayLI`
on the same 8-bit inputs, passing each output dimension divided by
its source dimension to the native function. Unpack only valid bytes
in each native row, accounting for word ordering. All 1,118,400
pixels matched. This isolates the interpolator from page cleanup
and the condensed-print width adjustment.

At `0f80971`, cache 128 horizontal samples at a time, preserving
the absolute index when computing each sixteenth-pixel position.
The buffer uses 1,536 stack bytes. Decode each PNG once and repeat
the resize and Wyhash pixel checksum 60 times. All hashes matched
the previous implementation in small and fast builds. With Zig
0.17.1 on ARM64, small builds went from 2.58 to 1.94–1.96 billion
retired instructions, fast builds from 1.94–1.95 to 1.43–1.44
billion. Fast user CPU time fell from 0.13 to 0.10 s. Across two
runs per build, peak RSS was 3.0–3.1 MiB before and 2.9–3.2 MiB
after. This measures a repeated kernel, not reader throughput.
