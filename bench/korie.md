# Korean receipt OCR

Use the [KORIE OCR test archive](https://drive.google.com/file/d/1GtEzSUA2wTNfOujO67-JEZ_PLpJOdBhg/view?usp=sharing)
from [Kasem et al.](https://github.com/MahmoudSalah/KORIE/tree/5f0c98426674a74fdf5c97875dba48fbc4f08dff),
[KORIE, Mathematics 14(1), 187 (2026)](https://doi.org/10.3390/math14010187).
The dataset is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Keep receipt images and transcripts local. The script reports counts by receipt ID.

* Archive SHA-256 is `71d2f56214d090f9adcbd3eed7142a450abcee786e49bdf70d13dac72c9d9a54`.
* Use [tessdata_fast Korean](https://github.com/tesseract-ocr/tessdata_fast/blob/2a9d6efdcaf27824c24a87d5b6309e9c250ff868/kor.traineddata)
  with SHA-256 `6b85e11d9bbf07863b97b3523b1b112844c43e713df8b66418a081fd1060b3b2`.
* Install Pillow, RapidFuzz and tesserocr for the comparison.

```sh
zig build -Doptimize=small -j1
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1
for offset in 0 5; do
  for engine in zig tesseract; do
    python3 bench/korie.py test.zip --model kor.traineddata --offset "$offset" \
      --engine "$engine" --mode auto > "korie-$offset-$engine.json"
  done
done
```

Select every tenth sorted unique receipt ID starting at a zero-based offset.
Include every field of each selected receipt. Offset 0 was used for development.
Offset 5 was held out until the row check was implemented and tested.
Both engines receive identical Pillow grayscale pixels. Zig uses one thread
and beam width 1. Native uses Tesseract 5.5.4 LSTM only. The comparison
uses automatic segmentation on field crops, which can contain several lines.
Use `--mode block` for uniform blocks, `line` for single-line diagnostics
and `raw` for native PSM 13. Compare changes within each mode.

Count Unicode code point edits and whitespace-token edits per crop, then
sum counts before dividing by total reference length. Insertions can raise
WER above 100%. Exact matches preserve spaces, line breaks and punctuation.
Use verbatim labels, including cases where printed rows appear absent
from the annotation. Remove only the native API's final line terminator.

## Automatic segmentation

| Offset | Engine | CER | WER | Exact crops | Seconds | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| 0 | 94bc888 | 38.87% | 98.33% | 38/168 | 6.46 | 50.1 |
| 0 | 00c25dc | 37.06% | 93.00% | 41/168 | 6.42 | 50.8 |
| 0 | Native | 49.66% | 108.00% | 27/168 | 2.29 | 62.3 |
| 5 | 94bc888 | 43.68% | 101.87% | 42/203 | 6.58 | 28.3 |
| 5 | 00c25dc | 41.79% | 95.73% | 44/203 | 9.70 | 27.5 |
| 5 | Native | 57.34% | 112.00% | 27/203 | 2.39 | 62.3 |

On offset 0, 14 receipts improved and two regressed by two character
edits each. On offset 5, 19 improved and three regressed by one, two
and two edits. Each regression involved reading a full row previously
split into fragments. There were 64 receipts per partition. Native emitted
a Leptonica box warning on offset 5. All crops were scored.

Timing includes model load and recognition. Zig reads PNGs in a CLI child,
while native receives in-memory images and peak RSS includes Python.
A reverse-order repeat on offset 5 gave identical per-receipt scores,
8.90 s and 28.9 MiB for the revision versus 7.88 s and 28.5 MiB for the
baseline. Investigate the runtime difference before claiming any speedup.

## Follow-up priorities

1. Investigate tall strokes and word spaces still splitting multi-row
   fields. Block mode scored 518 edits on offset 0 versus 656 in auto.
2. Compare normalization and decoding on the joined rows that regressed.
   In line mode the earlier Hangul expansion also increased edits from
   543 to 544 on offset 0, with 223 word errors and 56 exact crops in both.
3. Profile crop dimensions, inference work and peak allocation per receipt.
   Keep the other offsets for future independent checks.

## Distinguishing rules and letter strokes

The baseline here is the row check above (00c25dc), compared with d463828. Use offsets 0, 5, 8
and 3 in the same commands. Offset 5 is now a development partition.
Offset 8 was held out for divider validation, then used to diagnose a
line split. Offset 3 was reserved until both changes were implemented.

A projection peak from aligned letters could erase an entire vertical
strip. The revised detector checks for whitespace on both sides of the
stroke in the rows voting for it. Sizing the margins by the detected bar
width preserved a narrow real divider on Arnold where a fixed margin
failed. A second failure appeared when the corrected column boundary
exposed a digit with three horizontal bars. A row-count minimum could
be entirely made up of strokes connecting two bars. Count the continuous
columns through the valley to distinguish these strokes from vertically
overlapping lines.

The paired [OCR-D geometry check](ocrd.md) used Arnold and the 11
annotated TIFFs from Basilius through Dannhauer. All 446 line boxes and
their order matched, including 139 of Arnold's 159 annotated lines at
IoU 0.50. In aggregate the same 377/508 and 237/508 lines matched at
0.50 and 0.75 respectively.

| Offset | Engine | CER | WER | Exact crops | Seconds | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| 0 | Baseline | 37.06% | 93.00% | 41/168 | 7.53 | 51.8 |
| 0 | Revised | 29.49% | 80.33% | 44/168 | 12.00 | 44.1 |
| 5 | Baseline | 41.79% | 95.73% | 44/203 | 6.78 | 28.6 |
| 5 | Revised | 36.56% | 86.93% | 44/203 | 14.88 | 26.5 |
| 8 | Baseline | 33.43% | 73.65% | 41/169 | 6.52 | 40.7 |
| 8 | Revised | 31.85% | 71.26% | 41/169 | 14.76 | 37.4 |
| 8 | Native | 55.93% | 110.78% | 19/169 | 2.00 | 63.0 |
| 3 | Baseline | 31.83% | 83.14% | 44/195 | 12.51 | 26.8 |
| 3 | Revised | 30.84% | 79.71% | 45/195 | 14.64 | 29.8 |
| 3 | Native | 55.41% | 114.29% | 24/195 | 4.98 | 59.6 |

Across 735 crops, edits fell from 2700 to 2412 over 7459 characters
and from 1175 to 1084 over 1359 words. Exact crops increased from
170 to 174. The aggregate includes development data. The fresh offset 3
had four receipts with fewer errors, one with 16 additional errors and
59 unchanged. Native emitted three Leptonica box warnings on this offset.
All fields were scored. Offset 0 had eight improvements and no losses,
offset 5 had five improvements and two losses (+1, +6), and offset 8
had two improvements and no losses. The divider change alone had added
15 errors on one receipt in offset 8. The stem check turned that into
a three-edit improvement over baseline.

The table reports single runs under varying load. Repeating offset 0
in reverse order with the same PNG batch and macOS `/usr/bin/time -l`
gave identical scores. The revised CLI retired 59.01 billion instructions
versus 63.21 billion, using 4.44 versus 5.01 CPU seconds and 47.2 versus
48.6 MiB peak RSS. Wall time was 10.92 versus 12.48 seconds.

Next investigate dashed separators on receipts (offset 3), then whitespace
cuts inside wrapped addresses (both regressions in offset 5). Continue to
reserve offsets 1, 2, 4, 6, 7 and 9 for independent evaluation.

## Dashed separators

The offset 3 loss came from a line of printed dashes that produced
a long spurious transcription. Commit 3638fdc checks the width, spacing
and thickness of isolated dash runs when rule suppression is enabled.
It allows clipping at either end. The check preserved the same 446 boxes
on the 12 historical pages above. A row consisting entirely of regularly
spaced long dashes can be visually indistinguishable from a separator.

| Offset | Engine | CER | WER | Exact crops | Seconds | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| 0 | 3638fdc | 27.57% | 76.33% | 44/168 | 11.53 | 50.0 |
| 5 | 3638fdc | 29.98% | 74.93% | 44/203 | 17.40 | 23.9 |
| 8 | 3638fdc | 31.85% | 71.26% | 41/169 | 15.62 | 36.8 |
| 3 | 3638fdc | 29.95% | 77.43% | 45/195 | 13.77 | 26.4 |
| 1 | 00c25dc | 37.24% | 86.10% | 45/175 | 9.03 | 22.5 |
| 1 | d463828 | 30.14% | 77.04% | 45/175 | 16.87 | 27.2 |
| 1 | 3638fdc | 30.14% | 77.04% | 45/175 | 14.83 | 26.1 |
| 1 | Native | 48.28% | 104.53% | 25/175 | 3.92 | 55.1 |

The separator change alone removed 187 character and 65 word errors
from four receipts. The offset 3 regression became a one-edit improvement.
Across the original 735 crops, the cumulative change from 00c25dc reduced
CER from 36.20% to 29.83% and WER from 86.46% to 74.98%. Exact crops
increased from 170 to 174. Of 255 receipts, 22 improved, 231 tied and two
regressed by one and six edits on the wrapped addresses described above.

Offset 1 was held out until the separator change was implemented. All
64 receipt scores were identical with and without that change. The earlier
divider and stem fixes improved seven receipts and regressed none here.
Native emitted a Leptonica box warning. All crops were scored. The timing
spread under concurrent load precludes a speedup claim.

The next layout issue is whitespace splitting short wrapped fields into
columns. Offsets 2, 4, 6, 7 and 9 remain unused.

## Aligned spaces in wrapped fields

A word space can occupy the same horizontal position in successive
lines. Commit 4197925 compares a candidate gutter to the widest interior
gap on each band of text spanning the cut. A gap at least as wide as the
line is tall still separates groups. Short endings entirely on one side
of the gap supply no evidence either way. This restored both previously
regressed addresses on offset 5. Their edit counts went from 21 and 15
to 5 and 7, below the original 15 and 14.

With the same commands on offsets 0, 5, 8, 3, 1 and 2, the combined
development and evaluation set has 383 receipts and 1,095 crops. Against
3638fdc, character edits fell from 3,214 to 3,184 over 11,040 characters
(29.11% to 28.84%). Word edits fell from 1,527 to 1,520 over 2,017 words
(75.71% to 75.36%). Exact crops remained at 266. Five receipts improved
and none regressed. All 446 boxes on the same 12 historical pages matched.

Offset 2 was the fresh comparison. All 64 receipts scored identically on
both revisions. Zig had 454 character edits (25.14%), 253 word edits
(77.37%) and 47 exact crops out of 185. Native had 938 (51.94%), 367
(112.23%) and 26 exact crops. Two Leptonica box warnings occurred and all
crops were scored. Seconds and peak MiB were 14.47 and 25.4 before,
16.01 and 23.4 after, and 5.61 and 59.2 for native. These measurements
come from a shared host. Offsets 4, 6, 7 and 9 remain unused.

## Marginal specks near word spaces

The grouping change after 68ca76e moved boxes on seven of 1,095
development fields across offsets 0, 5, 8, 3, 1 and 2. Re-reading those
fields gave the same total of 151 character errors. Two fields gained
one character error each, two lost one each, and word errors fell by one.
Neither reader produced an exact field among the seven. The two regressions
involved a two-pixel speck and a chain of small specks at the right edge.
The crop change also changes the network's input width and alignment.

Offset 4 was held out until this version was built. Use the same model,
archive and auto reader as above. All 172 fields across 64 receipts were
included. Every receipt score was unchanged. Zig had 711 edits over
1,869 characters (38.04% CER), 281 word errors over 340 words (82.65% WER)
and 35 exact fields. Native had 1,145 edits (61.26% CER), 421 word errors
(123.82% WER) and 18 exact fields. Zig took 23.35 and 18.71 s with 29.8
and 33.2 MiB peaks. Native took 3.02 s with a 63.6 MiB host process peak.
Host load varied. Offsets 6, 7 and 9 remain unused.

## Local projections and short paragraph endings

Offset 6 stayed held out until the short-line implementation was frozen.
Use the archive, model and auto mode above with `--offset 6`. Across all
174 fields on 64 receipts, every receipt score was unchanged from the
initial local projection reader. Zig had 544 edits in 1,779 characters
(30.58% CER), 237 word errors in 311 words (76.21% WER) and 46 exact
fields. Native had 948 edits (53.29% CER), 344 word errors (110.61% WER)
and 27 exact fields. Leptonica reported out-of-bounds clipping on field
index 24. A fresh native recognizer per crop reproduced the warnings and
all 174 predictions. No fields were excluded.

Wall times were 15.51 and 12.91 s for Zig, 3.10 s native. Peaks were
28.8 and 26.5 MiB for the CLI and 61.8 MiB for the native host. Host load
varied. Offsets 7 and 9 remain unused.

## Held-out fields after exposure and rule changes

Offset 7 stayed unused until the changes through `94db936` were frozen.
Run the commands above with `--offset 7`. The archive and model hashes
matched. Keep all 171 fields across 64 receipts, with 1,560 characters
and 272 words. Auto mode is the original comparison. Run the additional
line modes separately on the same fields to measure segmentation and
reader sensitivity. Do not select a mode per field.

| Reader | CER | WER | Exact fields | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zig auto before | 33.72% | 90.07% | 50 | 4.49 | 35.9 |
| Zig auto after | 33.72% | 90.07% | 50 | 4.22 | 35.4 |
| Native auto | 59.23% | 120.96% | 31 | 2.05 | 61.4 |
| Zig line | 31.09% | 71.69% | 66 | 10.46 | 22.9 |
| Native single line | 46.47% | 89.34% | 35 | 1.73 | 60.0 |
| Native raw line | 40.51% | 83.82% | 41 | 1.99 | 62.1 |

All 64 auto receipt scores matched `ccb660d`. Leptonica emitted six
pairs of clipping and foreground warnings in auto mode. The two native
line modes emitted none. Every mode returned a result for every crop.
Native memory includes the Python process. Times are single runs on
a shared host. Zig line recovered 16 additional exact fields overall
and took longer than auto. Investigate which differences come from
segmentation versus the line reader before changing defaults.
Offset 9 remains unused.

## Worn receipt separators

Offset 7 now enters development. On one field a double dashed rule
generated two spurious text lines. The dashes occupied about 31
columns with gaps of four to seven columns, but isolated one-column
dropouts broke some dashes. After the ordinary pitch test fails, retry
with one-column gaps bridged where the adjoining strokes touch in
projection. Count only occupied columns and require a solid run
longer than the mark height to protect groups of dots.

Compare with `b53f731`. Ordered boxes and boundaries changed on two
of 1,612 fields across offsets 0 through 8. Both changes removed only
printed separators. All 75 historical layout controls were unchanged.
Read the two affected partitions in auto mode as above.

| Offset | Character edits / CER | Word edits / WER | Exact fields | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 before | 530 / 29.94% | 238 / 79.33% | 44/168 | 12.54 | 50.0 |
| 0 after | 530 / 29.94% | 238 / 79.33% | 44/168 | 11.38 | 51.4 |
| 7 before | 526 / 33.72% | 245 / 90.07% | 50/171 | 8.00 | 31.9 |
| 7 after | 428 / 27.44% | 219 / 80.51% | 50/171 | 8.01 | 31.3 |

One receipt improved and none regressed. All 98 character and 26 word
errors saved came from that one receipt. The candidate executable
included only the CLI read command because full builds were killed
under load. Do not infer a speedup from these timings.

## Clipped fragments inside adjacent crops

Twelve of 1,612 development fields on offsets 0 through 8 had a line
box inside another line box. Eleven were fragments at the top or
bottom of a crop. One was an interior mark. For the candidate,
every separate ink run in a fragment must touch the same image edge.
Keep single marks. Suppress a fragment only when the adjacent crop
already contains it and its ink lies entirely within the natural
padding outside the larger line's ink.

This changed 11 fields. The interior mark and all 75 historical
layout controls retained their boxes. Read the 11 affected fields
in auto mode with the same Korean model, one worker and greedy
decoding. Use raw text from the public C API on debug libraries built
by the test suite. The sample has 211 characters and 37 words.

| Reader | Character edits / CER | Word edits / WER | Exact fields |
| --- | ---: | ---: | ---: |
| Before | 194 / 91.94% | 56 / 151.35% | 0 |
| After | 31 / 14.69% | 15 / 40.54% | 1 |
| Native Tesseract auto | 154 / 72.99% | 42 / 113.51% | 0 |

Nine fields improved, two had the same scores and none regressed.
The baseline library returned the same raw text as the read command
on every field. Debug elapsed times were 59.47 and 13.84 seconds.
The cumulative child-process memory peak was 31.8 MiB after each.
Native took 0.61 seconds with a 45.8 MiB host peak. The selection
favors this change and debug timings do not predict release throughput.

## Final independent receipt partition

Freeze the segmentation changes through `ce717d6` before opening offset 9.
This gives 63 new receipts with 174 fields, 1,749 characters and 322 words.
Use auto mode with the pinned Korean model. Compare raw text from the
optimized CLI at `94db936` with the debug public library as above.
The optimized rebuild was killed under load. Timings and memory include
different builds and reader processes and should not be used to rank performance.

| Reader | Character edits / CER | Word edits / WER | Exact fields | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zig before | 526 / 30.07% | 237 / 73.60% | 44 | 13.24 | 39.6 |
| Zig after | 516 / 29.50% | 235 / 72.98% | 44 | 85.63 | 35.5 |
| Native Tesseract auto | 985 / 56.32% | 375 / 116.46% | 22 | 2.91 | 62.8 |

Only one field changed in both ordered boxes and raw text. Its first
box was entirely within the top padding of the second box. Character
errors on that field fell from 12 to 2 and word errors from 4 to 2.
One receipt improved and 62 were unchanged. Native reported one
out-of-bounds clipping warning. Retain all results, including empty
predictions. These scores describe cropped fields, not whole receipts.
All ten offsets have now been used. Future independent checks need
a new source of scans.

After the projection optimization at `42c8a8a`, the optimized read command
matched all 174 debug predictions byte for byte. Three runs per version
of the optimized reader took 13.24, 17.10 and 18.30 seconds before and
14.60, 13.61 and 23.19 seconds after. Peak memory ranged from 38.2 to
39.6 MiB before and 36.9 to 41.4 MiB after. Host load varied substantially.
The second executable contained only the read command.

## Isolating the single-line gap

On offset 7 after `42c8a8a`, group all 145 fields with a single
rectangular detection by whether its box spans the entire image.
Compare auto mode with line mode on the original pixels and line
mode on exactly the detected rectangle. In a separate debug build,
keep auto segmentation but pass its cropped pixels directly to
`recognizeLineWithSoft` in `processLine`, skipping illumination
leveling and segmented line cleanup. Keep all other settings fixed.

| Input | Full image, 131 fields | Smaller rectangle, 14 fields |
| --- | ---: | ---: |
| Auto | 191 / 128 / 43 | 19 / 12 / 6 |
| Line on original | 133 / 116 / 61 | 20 / 13 / 5 |
| Line on rectangle | 133 / 116 / 61 | 19 / 12 / 5 |
| Auto bypass experiment | 134 / 117 / 60 | 19 / 12 / 5 |

Cells give character errors, word errors and exact fields. The bypass
matched line mode on the rectangle on 144 of 145 predictions. The one
exception was a 21 by 54 pixel field. On full images, CER fell from
18.02% to 12.64% and WER from 68.09% to 62.23%. Of 59 receipts in
this group, 34 improved and 11 regressed by 15 characters combined.
On smaller rectangles two of 12 improved and four regressed. Groups
can share receipts. Do not ship this bypass. Isolate contrast scaling,
edge erasure and padding separately before changing the cleanup path.

## Enclosed stems and page dividers

Replay the 145 detected rectangles above through line mode after
segmented line cleanup. This reproduced 144 auto readings and all
131 full-image readings. Of the latter, omitting vertical divider
erasure alone reduced character errors from 191 to 143. Omitting
dot removal gave 191, omitting clipped-edge cleanup gave 190, and
restoring the original tones inside the cleaned crop gave 186.
Omitting padding increased errors to 213. Illumination leveling had
no effect on the 145 crops.

A column dark over 76% of the height can belong to a printed digit.
Examine the lateral extent of the stroke before clearing any pixels.
A blank column separates neighboring strokes. Keep a stem when there
is paper above and below and the outermost column is not itself a
dense bar. Requiring ink at both ends of every column instead lost
11 characters on Dannhauer 0121 and 12 on Arnold 0114. Their real
borders drift across columns or end inside the crop.

Compare optimized single-worker auto readings at `42c8a8a` and
`2714b90` using offsets 0, 5 and 7, all development data. The
intervening card-strip change affects a separate preprocessing mode.
The 192 receipts include 542 fields, 5,395 characters and 947 words.

| Reader | Character errors / CER | Word errors / WER | Exact fields | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before | 1,529 / 28.34% | 725 / 76.56% | 138 | 30.64 | 49.0 |
| After | 1,411 / 26.15% | 685 / 72.33% | 173 | 46.68 | 50.7 |
| Native auto, earlier runs | 2,987 / 55.37% | 1,073 / 113.31% | 85 | 6.73 | 62.3 |

Character errors fell on 73 receipts, rose by 15 total on 13 and
held steady on 106. Replaying the regressions and inspecting their
edges showed mostly printed numeral strokes, including the sides
of zeros. Keeping those pixels can still change the recognition of
nearby digits. Check the input scaling and frame alignments next.

Load varied during the runs. Repeat offset 7 directly under
`/usr/bin/time -l` in both orders. The old reader took 8.95 and
3.05 seconds versus 12.95 and 2.39 seconds. CPU times were 3.36
and 2.85 versus 2.94 and 2.35 seconds. Instructions fell from
44.82–44.89 to 41.14–41.23 billion. These runs do not establish
a consistent wall-time improvement.

## First input tensor after stem preservation

Replay every field from receipts whose character error count changed
in the preceding comparison. Hold segmentation fixed and use both
versions of the divider detector. For each line, capture the cleaned
image, the initial recognition view, the scaled pixels and the
normalized tensor. Exclude alternate readings from this diagnosis.
Compare the central half of each image and tensor horizontally,
including all rows. This keeps most of the directly changed strokes
outside the measurement.

On the 13 regressing receipts, 19 lines changed. Every pair had
identical cleaned dimensions, recognition view dimensions, scaled
width and horizontal origin. The first change in the central half
occurred during cleanup on two, recognition view preparation on nine
and conversion to signed network input on six. Two retained identical
central samples through all steps. None first differed during resampling.
The largest central tensor RMS was 0.03934.

On the improving receipts, 30 of 122 changed lines had different
scaled widths. These counts are grouped by receipt and include
individual fields with equal scores. The regression evidence points
to contrast normalization or contextual predictions. It does not
support changing the interpolation grid.
