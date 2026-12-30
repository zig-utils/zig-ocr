# Line segmentation on magazine scans

[unlv.py](unlv.py) evaluates line segmentation and recognition within annotated
magazine zones. The [source files](https://github.com/tesseract-ocr/test/tree/232ff181c66516116ec0e84c4963f70de15050fd/testing)
come from Tesseract's test repository. This is a separate evaluation from the
636 fixed-region scans. It does not measure page zoning or column order.

## Reproduce

Use Python 3.11 with Pillow, rapidfuzz and optionally tesserocr. Run from the
repository root with the English model specified in [scans.md](scans.md).

```sh
data=$(mktemp -d)
base=https://raw.githubusercontent.com/tesseract-ocr/test/232ff181c66516116ec0e84c4963f70de15050fd/testing
for page in 8071_093.3B 8087_054.3B; do
  for ext in tif txt uzn; do
    curl -fsSL "$base/$page.$ext" -o "$data/$page.$ext" || exit 1
  done
done
zig build -Doptimize=fast
python3 bench/unlv.py "$data" --model eng.traineddata
python3 bench/unlv.py "$data" --model models/modern-print.safetensors
OMP_THREAD_LIMIT=1 python3 bench/unlv.py "$data" --engine tesseract --model eng.traineddata
```

Each UZN record supplies a left edge, top edge, width and height in pixels.
Read every zone in file order, including captions, headings and page numbers.
Use only the image for recognition. Zig runs block mode, one thread and greedy
CTC. Tesseract runs LSTM-only single-block mode. The runner removes the
terminal newline added by the native API. Three line feeds separate zones
in the reference files. Preserve indentation, internal blank lines, accents,
punctuation and case.

CER sums Unicode code point edit distances per zone and divides by reference
characters. WER uses whitespace-delimited words. Exact counts compare complete
zones. The two pages contain 20 zones, 7,984 characters and 1,374 words.
The runner fails on mismatched zone counts or missing predictions.

The timer includes model loading. Zig timing covers the CLI subprocess and
PNG decoding. Native timing covers the Python binding with in-memory images.
Peak RSS covers the Zig child process or the native Python process respectively.
Compare performance within one engine on the same machine.

## Results

The 8071 page exposed merged text lines during development. Treat it as a
development page. Keep 8087 separate as a regression check. Neither the zone
transcriptions nor their line counts enter segmentation. The baseline is
`bf20fdc`. The updated runs include the change to line spacing in `7d8edbc`.

| Model and engine | 8071 edits | 8087 edits | CER | Word edits | WER | Exact zones |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English, Zig baseline | 958 | 103 | 13.29% | 310 | 22.56% | 2 |
| English, Zig updated | 117 | 103 | 2.76% | 162 | 11.79% | 2 |
| English, Tesseract 5.5.4 | 90 | 95 | 2.32% | 117 | 8.52% | 2 |
| modern-print, Zig baseline | 1,104 | 122 | 15.36% | 366 | 26.64% | 2 |
| modern-print, Zig updated | 266 | 122 | 4.86% | 255 | 18.56% | 2 |

Two long columns on 8071 each had 36 lines but originally yielded only 28
readings. Sparse descenders and ascenders kept the horizontal ink projection
above its threshold. Estimating line spacing from the dense parts of letters
allows a split even when many neighboring lines are joined. Both updated
models improved on 8071 and were unchanged on 8087. The arithmetic fixes
alone preserved all 20 zone transcripts for each model.

After development, two additional full-block checks using `phototest.tif`
and `eurotext.tif` from the same source gave unchanged counts. English had
17 edits and 15 word edits, modern-print had 48 and 33, and native Tesseract
had 9 and 7. These two pages contain 697 characters and 126 words. Convert
the TIFFs to grayscale PNGs, use their matching text files with the final
newline removed, and use the same block settings as above.

## Priorities for further work

1. Separate line extraction errors from decoder errors on fresh pages.
   English still trails native Tesseract by 35 characters and 45 words
   across the magazine zones. Compare crops and word boundaries before
   changing the recognizer.
2. Compare native and Zig input tensors on identical line images, isolating
   crop geometry, resampling and convolution boundaries. The [integer
   replay](tess_layers.md) improved frame agreement but increased character
   edits on both pages, so the prototype was rejected.
3. Profile modern-print on long columns. Its updated run still has 168 more
   character edits than the English model. Collect additional scripts and
   layouts before drawing broader accuracy conclusions.

## Skew sensitivity

```sh
python3 bench/unlv.py "$data" --model eng.traineddata --deskew
python3 bench/unlv.py "$data" --model eng.traineddata --deskew --tilt 2
python3 bench/unlv.py "$data" --model eng.traineddata --deskew --tilt -2
OMP_THREAD_LIMIT=1 python3 bench/unlv.py "$data" --model eng.traineddata --engine tesseract --tilt 2
```

A nonzero tilt adds white margins of at least 50 pixels to avoid clipping
and applies a clockwise bilinear rotation with Pillow. The engine receives
only the resulting image. These are transformations of the same 20 zones.
The zero-tilt control uses the original pixels. The references and scoring
are unchanged. The Zig runs below enable the optional deskewer in both
versions. The default remains off. The prior rows use ea26ceb to isolate
the estimator from the preceding segmentation changes.

| Tilt | Model and deskewer | Edits on 8071 | Edits on 8087 | CER | Word edits | WER | Exact |
|---|---|---:|---:|---:|---:|---:|---:|
| 0° | English, prior | 119 | 103 | 2.78% | 160 | 11.64% | 2 |
| 0° | English, every row | 112 | 103 | 2.69% | 157 | 11.43% | 2 |
| +2° | English, prior | 815 | 143 | 12.00% | 334 | 24.31% | 2 |
| +2° | English, every row | 109 | 105 | 2.68% | 155 | 11.28% | 2 |
| +2° | Native Tesseract 5.5.4 | 108 | 103 | 2.64% | 132 | 9.61% | 2 |
| −2° | English, prior | 167 | 143 | 3.88% | 243 | 17.69% | 2 |
| −2° | English, every row | 121 | 103 | 2.81% | 165 | 12.01% | 2 |

On large pages, sampling every other row and column concentrates the
zero-angle projection into half the bins. This inflates the sum of squared
counts at zero, even for skewed pages. Sampling every fourth column on
every row retains the sample budget and removes the bias. Both pages
improved at each applied tilt. The +2° case still trails native Tesseract
by three character edits and 23 word edits.

### Pixel-center rotation

The next comparison keeps the estimator fixed and rotates about the
center of the pixel grid, interpolating the background at the boundary.
Coordinates accumulate in double precision to avoid phase drift across
wide scans. Reproduce with the same deskew commands above. Use
`--engine tesseract --tilt -2` for the additional native comparison.

| Tilt | Reader | Edits on 8071 | Edits on 8087 | CER | Word edits | WER | Exact |
|---|---|---:|---:|---:|---:|---:|---:|
| 0° | English, pixel centers | 106 | 103 | 2.62% | 156 | 11.35% | 2 |
| +2° | English, pixel centers | 101 | 105 | 2.58% | 155 | 11.28% | 2 |
| −2° | English, pixel centers | 120 | 101 | 2.77% | 165 | 12.01% | 2 |
| −2° | Native Tesseract 5.5.4 | 98 | 98 | 2.45% | 124 | 9.02% | 2 |

At −2° the rebuilt CLI reported three fewer character edits and the
same total word edits as the previous rotation. On 8071, joining “by the”
added one word error. On 8087, dropping a spurious standalone hyphen
removed one. At +2° Zig has five fewer character edits than native Tesseract
and 23 more word edits. Word boundaries remain a priority across angles.
With Zig fast optimization, eight rotations of a 2048 × 1600 test image
took a median 0.09 user CPU seconds over five runs, previously 0.07.
The peak RSS was approximately 8 MiB in both cases.

The optimized small CLI took 2.74, 2.99 and 2.68 seconds at 0°, +2° and
−2° respectively. Peak RSS ranged from 21.2 to 21.9 MiB. Host load varied during
these single runs, limiting runtime comparisons.

## Removing fragments of neighboring lines

The padding around a detected line can include ink from adjacent lines.
Counting that ink in the tight crop shrinks the target text at model input.
In `f2e425e` the page cleaner looks for a projection valley near a clipped
edge and follows a continuous path through paper. A path cannot split an
eight-connected stroke. If no path exists the edge stays intact. This
changes neither the public segmentation boxes nor standalone line mode.

The baseline is `3bc00a4`. The English CLI used the commands above. For
modern-print, the comparison replays the segmented and cleaned line PNGs
in greedy line mode, caching identical inputs and joining lines in order.
The original replay matched the earlier block results. All rows have two
exact zones out of 20.

| Reader | Edits on 8071 | Edits on 8087 | CER | Word edits | WER |
|---|---:|---:|---:|---:|---:|
| English before | 117 | 103 | 2.76% | 162 | 11.79% |
| English after | 88 | 102 | 2.38% | 132 | 9.61% |
| Modern-print before | 266 | 122 | 4.86% | 255 | 18.56% |
| Modern-print after | 104 | 113 | 2.72% | 150 | 10.92% |
| English after, deskew 0° | 95 | 102 | 2.47% | 137 | 9.97% |
| English after, deskew +2° | 92 | 104 | 2.45% | 142 | 10.33% |
| English after, deskew −2° | 106 | 100 | 2.58% | 146 | 10.63% |

Without deskew, six English zones improved in character distance and
14 were unchanged. With deskew, 8087 gained one character error at +2°.
Native Tesseract still leads on the unrotated zones by five character and
15 word edits. Across three interleaved runs per version of segmentation,
cleaning and PNG export stages, median user CPU time went from 0.40 to
0.41 seconds and maximum RSS from 8.3 to 8.7 MiB. Full CLI runs with
second-stage optimization disabled took 9.7–12.8 seconds and peaked at
18.9–24.7 MiB. These timings use different compiler settings from the
preceding section.

On the [OCR-D historical pages](ocrd.md), replaying all detected lines in
automatic segmentation order with deu_latf reduced character edits from
5015 to 4874 and word edits from 1483 to 1430 on the six TIFFs. On the four
JPEGs with line annotations, edits went from 1726 to 1724 and word edits
from 401 to 402. No page was exact. Aventinus gained five character errors
and Clauren one word error. This diagnostic includes reading order,
marginalia and unannotated figure labels. Gerstner alone accounts for
1139 edits against a reference containing only a heading and plate number.
Preserving diagram labels while separating illustrations from text and
resolving side notes on Arnold take priority for historical layout.
