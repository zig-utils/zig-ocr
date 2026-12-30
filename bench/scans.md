# Recognition on scanned documents

[scans.py](scans.py) scores the CLI's raw line output against public transcriptions.
It uses the supplied word boxes or line images, so these numbers measure recognition
with known regions. Page detection, reading order and form cleanup are separate tasks.

## Inputs

Download the following files into a working directory. See each dataset's source for
its license, citation and annotation conventions. No source images are bundled here.

| Corpus | File | SHA-256 |
| --- | --- | --- |
| [FUNSD](https://guillaumejaume.github.io/FUNSD/) | [forms.zip](https://guillaumejaume.github.io/FUNSD/dataset.zip) | `c31735649e4f441bcbb4fd0f379574f7520b42286e80b01d80b445649d54761f` |
| [SROIE, corrected test split](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE) | [receipts.parquet](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/resolve/main/data/test-00000-of-00001.parquet) | `04f8f31b45944cc6e6459a7a95c851a721fc93ffec0a5c29ece9ded734a684c2` |
| [GT4HistComment](https://github.com/AjaxMultiCommentary/GT-commentaries-OCR/tree/d2c4b09d12c2f73f804860938a7259317dca603c) | [ajax.zip](https://codeload.github.com/AjaxMultiCommentary/GT-commentaries-OCR/zip/d2c4b09d12c2f73f804860938a7259317dca603c) | `854f40ea82fdbfad8b286a4336651d3611d687873ea5f67545a7f573b00ffefd` |
| [Tesseract English](https://github.com/tesseract-ocr/tessdata_fast) | [eng.traineddata](https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata) | `7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2` |

From the repository root, set `data` to that directory. These commands use
Python 3.11 in a virtual environment and the macOS Accelerate build.

```sh
zig build -Doptimize=fast -Daccelerate=true
python3 -m pip install Pillow==13.0.0 rapidfuzz==4.0.1 duckdb==2.0.1
for model in models/modern-print.safetensors "$data/eng.traineddata"; do
  python3 bench/scans.py --model "$model" train "$data/forms.zip"
  python3 bench/scans.py --model "$model" test "$data/forms.zip"
  python3 bench/scans.py --model "$model" receipts "$data/receipts.parquet"
  python3 bench/scans.py --model "$model" hist "$data/ajax.zip"
done
```

Pass `--by-page` to include a `by_page` object keyed by the source page
identifier. Each value contains the raw counts from all valid regions on
that page, including regions processed in different batches. Compare the
`edits` counts for matching page identifiers across two runs. Summing those
counts also works for pages with no reference characters.

### Upstream recognizers

Use the same four corpus and file arguments with each engine. The optional
Python packages run only in the benchmark. For example, on the form test split
run the following commands in the benchmark environment.

```sh
python3 -m pip install kraken==7.3 tesserocr==2.13.0
for engine in kraken kraken-baseline; do
  python3 bench/scans.py --engine "$engine" --model models/modern-print.safetensors test "$data/forms.zip"
done
for engine in tesseract tesseract-raw; do
  python3 bench/scans.py --engine "$engine" --model "$data/eng.traineddata" test "$data/forms.zip"
done
```

Kraken uses its CPU recognition task with one full-image bounding box per
crop, as in its CLI's `--no-segmentation` mode. The `kraken-baseline` option
instead treats each crop as an extracted baseline. It uses Kraken's
`ImageInputTransforms` without centerline normalization, 16 pixels of
horizontal padding and `TorchSeqRecognizer` with greedy decoding.
Tesseract uses its LSTM
engine with single-line segmentation (PSM 7) or raw-line segmentation
(PSM 13). The binding returns a final line feed which the runner removes.
The runner keeps spaces and empty predictions. Report each mode separately
and record the native library version with
`python3 -c 'import tesserocr; print(tesserocr.tesseract_version())'`.

## Protocol

Convert each page to grayscale and crop using the supplied coordinates as
left/top inclusive and right/bottom exclusive. Read the historical line PNGs
directly. One receipt box has zero height and is counted as degenerate.
The runner processes up to 400 regions at once. Failed or missing predictions
stop the run. No dictionary, text correction or case conversion is applied
before computing the primary score.

CER is the sum of per-region Levenshtein distances divided by the total
number of reference Unicode code points. Spaces, case and punctuation count.
Empty references contribute insertion errors and zero reference characters.
The 624 empty development references, 266 empty test form references and 77
empty historical references can include visible content. Exact counts include
all valid boxes. The secondary score lowercases both strings because receipt
annotations use capitals even when the scan contains lowercase letters.

Use FUNSD training for development and report it separately. Neither model
was trained on these scans by this project. The historical set tests the
limits of the two models. It contains mixed languages and typefaces, including
1,800 lines with Greek characters. English and modern Latin models cannot
represent all of those transcriptions.

### Reference conflicts

Two [GT4HistComment crops](https://github.com/AjaxMultiCommentary/GT-commentaries-OCR/tree/d2c4b09d12c2f73f804860938a7259317dca603c/data/sophoclesplaysa05campgoog/GT-pairs)
with stems `sophoclesplaysa05campgoog_0112_80` and
`sophoclesplaysa05campgoog_0112_83` have the same 1,443 × 108 grayscale
pixels. The SHA-256 of the row-major bytes is
`f64aad9d508a5ab6afa26eaf2c5f68269d669ec6ec4ef61104cae7690fc1702e`.
Their transcriptions differ by six code-point edits, or five after NFC
normalization. A deterministic recognizer given those pixels incurs at least
six edits across the pair under the primary metric. Both rows remain in the
benchmark.

## Results

Compare [0e345f8](https://github.com/zig-utils/zig-ocr/tree/0e345f8) with
[cd0e102](https://github.com/zig-utils/zig-ocr/tree/cd0e102). Kraken uses the
[modern print model](../models/modern-print.md) from each revision. Tesseract
uses the same English weights in both runs. Both use greedy decoding.
These are regression measurements on known corpora. Scanner contrast,
monospaced training data and table borders were investigated using these
corpora. No real benchmark crops or transcriptions were used to train
the new weights.

| Set | Pages | Regions | Kraken CER before → after | Tesseract CER before → after |
| --- | ---: | ---: | ---: | ---: |
| FUNSD development | 149 | 22,512 | 18.46% → 16.90% | 10.09% → 10.03% |
| FUNSD test | 50 | 8,973 | 19.94% → 18.55% | 11.82% → 11.84% |
| SROIE test | 361 | 19,385 | 42.78% → 40.60% | 37.48% → 37.21% |
| GT4HistComment | 76 | 3,364 | 33.35% → 33.35% | 32.71% → 32.71% |
| Excluding development | 487 | 31,722 | 36.84% → 35.52% | 32.86% → 32.72% |
| All | 636 | 54,234 | 32.72% → 31.35% | 27.76% → 27.64% |

Across 496,768 reference characters, Kraken's edits fell from 162,548 to
155,718 and Tesseract's fell from 137,902 to 137,302. Page counts compare
the total edits on each page. Exact matches count individual regions.

| Model | Fewer edits | Same | More edits | Exact regions before → after |
| --- | ---: | ---: | ---: | ---: |
| Kraken | 474 | 22 | 140 | 25,009 → 26,350 |
| Tesseract | 237 | 258 | 141 | 31,098 → 31,300 |

Outside development (385,524 reference characters), exact matches rose
from 12,292 to 12,976 for Kraken and from 14,394 to 14,598 for Tesseract.

### Tracking the original regressions

Build a CLI for each of [bf73959](https://github.com/zig-utils/zig-ocr/tree/bf73959),
`0e345f8` and `cd0e102`. Run the current benchmark script with `--by-page`
and `--ocr` pointing at each binary in turn. For Kraken, set `--model` to
the corresponding revision's checkpoint. Match pages by corpus and page ID.
The original regressions had more edits at `0e345f8` than at `bf73959`.
A recovered page now has at most as many edits as at `bf73959`. The last
column includes all pages that currently exceed that older baseline.

| Model | Original regressions | Recovered | Still above baseline | Newly above baseline | Total above baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kraken | 49 | 36 | 13 | 10 | 23 |
| Tesseract | 58 | 19 | 39 | 7 | 46 |

On Kraken's original 49 pages, edits fell from 21,801 to 20,827. Six
unrecovered pages improved, two were unchanged and five worsened. On
Tesseract's original 58 pages, edits fell from 10,282 to 10,087. Seven
unrecovered pages improved, 22 were unchanged and ten worsened.

### Where errors remain

On the 679 digit-only FUNSD test references, Kraken exact matches fell
from 430 to 426 with the same 712 edits. Kraken's modern print model stores
decomposed characters. For example, its labels for `ι` and the combining
acute accent can encode `ί`. To audit alphabet coverage, normalize each
reference to the checkpoint's NFD form before testing its code points
against the codec. This changes only the coverage audit. CER still compares
the original strings. At `cd0e102`, 27 development fields, three test form
fields, 25 receipt fields and 716 historical lines contain at least one
missing code point. The 925 missing occurrences on historical lines
include 172 instances of `β` and 100 of `ζ`.
Historical edits stayed at 45,438 for Kraken while exact matches fell
from 601 to 572. Tesseract added 11 edits on the test forms and two on
the historical set. Rounding hides the latter change in the table.

On receipts, lowercase CER fell from 20.42% to 17.97% for Kraken and
from 13.93% to 13.67% for Tesseract. The primary score retains case.
Some boxes and labels disagree even after case conversion. A one-pixel
receipt box on `X51005741929` labeled `5.50` remains in the scores.

### Mixed-language historical lines

To supply both English and [Ancient Greek](https://github.com/tesseract-ocr/tessdata_fast/blob/main/grc.traineddata)
weights, repeat the model argument. The Greek file used here had SHA-256
`57b735557eeb67503803cf9f99786dd0b62417931352601952a0b1a23b6c4759`.

```sh
python3 bench/scans.py --model "$data/eng.traineddata" --model "$data/grc.traineddata" hist "$data/ajax.zip"
```

With both models enabled for every historical line, there were 21,575
edits and 820 exact matches (15.84% CER), compared with 21,577 edits and
819 exact matches at `0e345f8`. The main table uses English alone.

The table splits the historical lines by whether the reference contains
at least one character in Greek and Coptic or Greek Extended. This grouping
only affects reporting. Adding Greek weights increased edits by 55 on lines
without Greek and removed 23,041 edits on lines with Greek.

| Historical lines | Regions | Kraken edits | Tesseract English edits | Tesseract English + Greek edits |
| --- | ---: | ---: | ---: | ---: |
| With Greek | 1,800 | 39,262 | 39,047 | 16,006 |
| Without Greek | 1,564 | 6,176 | 5,514 | 5,569 |

## Follow-up across all 636 scans

Compare `cd0e102` with [1ff9f47](https://github.com/zig-utils/zig-ocr/tree/1ff9f47)
using the same inputs, greedy line decoding and raw Unicode scores above.
Keep the older `bf73959` page totals as the regression baseline. The two
fixed-model runs use modern print and English throughout. The specialist
runs change the model arguments on **all 76 historical pages** and reuse
the fixed-model results on forms and receipts. No choice depends on an
individual page's score, text or language labels.

| Configuration | Edits | CER | Exact regions | Recovered | Still above | Newly above | Total above |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kraken at cd0e102 | 155,718 | 31.35% | 26,350 | — | 23 | — | 23 |
| Kraken, modern print | 155,401 | 31.28% | 26,377 | 3 | 20 | 0 | 20 |
| Kraken, Antiqua on historical lines | 129,871 | 26.14% | 26,471 | 18 | 5 | 4 | 9 |
| Tesseract at cd0e102 | 137,302 | 27.64% | 31,300 | — | 46 | — | 46 |
| Tesseract, English | 136,962 | 27.57% | 31,383 | 5 | 41 | 0 | 41 |
| Tesseract, English and Greek on historical lines | 114,026 | 22.95% | 31,511 | 10 | 36 | 0 | 36 |

### Fixed-model changes

Fine dot patterns can make contrast expansion amplify noise. The new
filter checks paper variation and local diagonal detail before integrating
neighboring samples. On bilevel lines, the recognizer looks for a gap
between the main line and clipped strokes at a crop boundary. Tesseract
also samples tightly spaced upright stems more densely before pooling.
These changes were developed on the benchmark. Treat the scores as
regression measurements.

| Set | Kraken edits before → after | Tesseract edits before → after |
| --- | ---: | ---: |
| Development forms | 18,795 → 18,795 | 11,158 → 11,154 |
| Test forms | 8,177 → 8,177 | 5,222 → 5,223 |
| Receipts | 83,308 → 83,063 | 76,361 → 76,071 |
| Historical lines | 45,438 → 45,366 | 44,561 → 44,514 |

Compared with `cd0e102`, Kraken improved 48 pages and worsened 21.
Tesseract improved 106 and worsened 50. None of these increases crossed
the older baseline from at or below it. Among the 23 previous Kraken
regressions, seven improved, 15 stayed level and one gained an edit.
Among the 46 Tesseract regressions, ten improved and 36 stayed level.

### Historical model selection

Run the following with the same data directory and Greek weights as above.

```sh
python3 bench/scans.py --by-page --model models/antiqua.safetensors hist "$data/ajax.zip"
python3 bench/scans.py --by-page --model "$data/eng.traineddata" --model "$data/grc.traineddata" hist "$data/ajax.zip"
```

| Historical model | Edits with Greek | Edits without Greek | CER overall | Exact lines |
| --- | ---: | ---: | ---: | ---: |
| Kraken modern print | 39,203 | 6,163 | 33.30% | 575 |
| [Kraken Antiqua](../models/antiqua.md) | 13,616 | 6,220 | 14.56% | 669 |
| Tesseract English | 39,013 | 5,501 | 32.67% | 699 |
| Tesseract English and Greek | 16,021 | 5,557 | 15.84% | 827 |
| Tesseract English, Greek and German Fraktur | 16,134 | 5,136 | 15.61% | 793 |

Antiqua added 57 edits on lines without Greek. The four newly regressed
pages relative to `bf73959` were `bsb10234118_0009`, `bsb10234118_0011`,
`bsb10234118_0014` and `sophoclesplaysa05campgoog_0035`. Adding
[German Fraktur](https://github.com/tesseract-ocr/tessdata_fast/blob/main/deu_latf.traineddata)
as the third Tesseract model reduced edits by 308 against English and Greek
but lost 34 exact lines. Its SHA-256 was
`7cd1b541e9d3884b9546a7d292c4f349cdb45ff646b4b43166dfc5099a8ad1a1`.

The conflicting and empty references described above remain in every
comparison. Empty references alone contributed 5,828 Kraken edits and
6,112 Tesseract edits in the fixed-model runs.

## Line orientation, form rules and clipped strokes

Compare `3be12d6` with `5f92b29` on all 636 scans, 54,234 regions and
496,768 reference code points. Both runs used the same weights and
greedy decoding. The counts below use raw text and keep every scored
region, including the conflicting references above. These are regression
measurements on scans used to develop the changes.

A page regresses when its total edit count exceeds the count at
`bf73959`. A recovery brings one of the 20 Kraken or 41 Tesseract
regressions at `3be12d6` back to or below that baseline. A recovered
page can still have transcription errors.

| Fixed model | Edits before → after | CER before → after | Exact regions before → after | Recovered | Still above | Newly above |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kraken modern print | 155,401 → 154,453 | 31.28% → 31.09% | 26,377 → 26,456 | 3 | 17 | 0 |
| Tesseract English | 136,962 → 135,878 | 27.57% → 27.35% | 31,383 → 31,509 | 20 | 21 | 0 |

| Set | Kraken edits before → after | Kraken pages above baseline | Tesseract edits before → after | Tesseract pages above baseline |
| --- | ---: | ---: | ---: | ---: |
| Development forms | 18,795 → 18,232 | 1 | 11,154 → 10,508 | 6 |
| Test forms | 8,177 → 7,838 | 0 | 5,223 → 4,848 | 0 |
| Receipts | 83,063 → 83,063 | 1 | 76,071 → 76,064 | 11 |
| Historical lines | 45,366 → 45,320 | 15 | 44,514 → 44,458 | 4 |

Relative to `3be12d6`, Kraken improved on 145 pages and worsened on 11.
Tesseract improved on 176 and worsened on 23. Among the previous
regressions, Kraken improved on six pages and worsened on three,
while Tesseract improved on 24 and worsened on two. The remaining 17
Kraken pages exceeded `bf73959` by 84 edits in total. The remaining 21
Tesseract pages exceeded it by 73.

### What changed

Both engines read sideways strips in either direction and preserve the
source coordinates of words. On forms, orientation accounted for 902
fewer Kraken edits. Tesseract also separates horizontal rules from
touching letter strokes. On long bilevel historical lines, correcting
the baseline slope removed 35 Kraken edits. Clearing sparse fragments
of neighboring lines without changing the margins removed another 11
Kraken edits and 56 Tesseract edits. The two bilevel changes require
a strip at least 16 pixels high and at least three times as wide as it
is high. No form or receipt crop met both the geometry and bilevel tests.

### Remaining differences

On form `88547278_88547279`, 96 of 229 boxes have empty references.
Compared with `bf73959`, Kraken removed 20 edits on nonempty references
and added 28 on empty ones. Tesseract removed 10 and added 25,
respectively. Receipt case alone accounts for 2,316 inexact regions
for Kraken and 3,802 for Tesseract. A separate error on receipt
`X51007231331` is Kraken reading repeated zeros as capital O.

Using the historical model commands above on all 76 historical pages
gives the following totals across 636 pages. These runs use the same
form and receipt results. With Antiqua, three pages that were at or
below baseline with modern print at `3be12d6` exceed it.

| Historical models | All edits | CER | Exact regions | Total pages above baseline |
| --- | ---: | ---: | ---: | ---: |
| Kraken Antiqua | 128,860 | 25.94% | 26,558 | 8 |
| Tesseract English and Greek | 112,952 | 22.74% | 31,641 | 18 |

## Line margins and extended modern print

Compare `b2b1156` with `b289f18` across the same 636 scans, 54,234
regions and 496,768 reference code points. The primary runs use each
revision's modern print checkpoint and the same English Tesseract
weights. Both use raw, case-sensitive output and greedy decoding. All
regions remain in the score. These scans informed model selection and
engineering decisions, so the results measure regression on known data.

| Model | Edits before → after | CER before → after | Exact regions before → after | Pages above `bf73959` before → after |
| --- | ---: | ---: | ---: | ---: |
| Kraken modern print | 154,453 → 154,043 | 31.09% → 31.01% | 26,456 → 26,531 | 17 → 15 |
| Tesseract English | 135,878 → 135,193 | 27.35% → 27.21% | 31,509 → 31,698 | 21 → 14 |

| Set | Kraken edits before → after | Kraken pages above baseline | Tesseract edits before → after | Tesseract pages above baseline |
| --- | ---: | ---: | ---: | ---: |
| Development forms | 18,232 → 18,344 | 1 | 10,508 → 10,372 | 5 |
| Test forms | 7,838 → 7,819 | 0 | 4,848 → 4,786 | 0 |
| Receipts | 83,063 → 82,756 | 1 | 76,064 → 75,697 | 6 |
| Historical lines | 45,320 → 45,124 | 13 | 44,458 → 44,338 | 3 |

Relative to `b2b1156`, Kraken improved on 304 pages and worsened on
231. Five of the 17 regressions returned to or below `bf73959`, while
`bsb10234118_0017`, `sophokle1v3soph_0047` and `X51005724609` crossed
above it by one, one and two edits respectively. Total excess edits
above baseline fell from 84 to 49. Tesseract improved on 312 pages and
worsened on 84. Seven of its 21 regressions recovered, no new pages
crossed above baseline and total excess edits fell from 73 to 42.

### Effects of the changes

Both engines now measure the full gap after a clipped line fragment
even when the gap extends beyond the outer third of the crop. With the
previous modern print model, this removed 31 edits on two historical
lines. Tesseract also separates isolated edge ink from the main text.
On uncertain grayscale lines it can estimate padding from the body of
the letters and compare the two readings. These changes preserve the
source coordinates of the text.

The [modern print transfer](../models/modern-print.md#extended-print-alphabet)
reduced historical lines containing out-of-alphabet code points after
NFD decomposition from 716 to 106. Missing occurrences fell from 925
to 115. Across the historical set the model emitted only two of the
new symbols. We observed `·` five times and `ʼ` once. Receipts gained
the most, while development forms lost accuracy.

For example, on the receipt crop labeled `0.00` on page `X51005719905`,
Kraken previously read `0.OO`. On `X51007433809` Tesseract
previously read `10:78` for `10.75`. Both now match the reference.

For a separate check we supplied Antiqua or English plus Greek on all
3,364 historical lines, keeping the primary outputs everywhere else.
The baseline is still the original single-model run at `bf73959`.

| Historical models | All edits | CER | Exact regions | Total pages above baseline |
| --- | ---: | ---: | ---: | ---: |
| Kraken Antiqua | 128,573 | 25.88% | 26,623 | 8 |
| Tesseract English and Greek | 112,213 | 22.59% | 31,831 | 12 |

### Limits of the scores

Lowercasing both sides for diagnosis drops receipt edits to 36,044
for Kraken and 27,353 for Tesseract. Case differences can reflect both
recognition failures and transcription conventions. Empty references
contribute 5,866 Kraken edits and 6,144 Tesseract edits across all sets.
Some of those crops contain visible text. On form `88547278_88547279`
alone, compared with `bf73959`, Kraken made 21 fewer edits on labeled
content and 23 more on empty references. Tesseract made 10 fewer on
labeled content and 22 more on empty references. The
[conflicting references](#reference-conflicts) prevent a deterministic
recognizer from achieving zero raw edits.

## Broken strokes and Greek recognition

Compare `020948f` with `df12119` on 636 scans, 54,234 regions and
496,768 reference code points. The primary runs use each revision's
modern print checkpoint and the same Tesseract English weights. We
kept greedy decoding, case, punctuation, empty references and the
[conflicting historical labels](#reference-conflicts). These are
development measurements because the scans informed model selection.

| Model | Edits before → after | CER before → after | Exact regions before → after | Pages above `bf73959` before → after |
| --- | ---: | ---: | ---: | ---: |
| Kraken modern print | 154,043 → 143,460 | 31.01% → 28.88% | 26,531 → 26,563 | 15 → 5 |
| Tesseract English | 135,193 → 134,244 | 27.21% → 27.02% | 31,698 → 31,897 | 14 → 12 |

| Set | Kraken edits before → after | Kraken pages above baseline | Tesseract edits before → after | Tesseract pages above baseline |
| --- | ---: | ---: | ---: | ---: |
| Development forms | 18,344 → 18,586 | 1 | 10,372 → 10,346 | 5 |
| Test forms | 7,819 → 7,923 | 0 | 4,786 → 4,782 | 0 |
| Receipts | 82,756 → 82,808 | 1 | 75,697 → 74,778 | 4 |
| Historical lines | 45,124 → 34,143 | 3 | 44,338 → 44,338 | 3 |

Compared with `020948f`, Kraken improved on 119 pages and worsened on
226. Tesseract improved on 207 and worsened on 55. The older regression
threshold uses each page's edit count at `bf73959`. Ten Kraken and two
Tesseract pages returned to or below that threshold. Neither primary
run added a new page above it. The remaining excess fell from 49 to 17
edits for Kraken and from 42 to 38 for Tesseract.

### What changed

With unchanged line preparation, the [wider Kraken model](../models/modern-print.md#greek-and-latin-recurrent-features)
removed 10,981 historical edits. Of those, 10,958 were on lines
containing Greek. The model still mixes alphabets within words and
misses combining marks. It added 349 edits on forms and 318 on receipts.
Of the 278 form regions that got worse, 277 produced a Greek letter or
combining mark. The two wider recurrent layers increased the FP16
file size from 8.1 to 17.3 MB. The earlier blended model remains
available at `020948f` for users who prioritize modern Latin forms.

Both engines now compare an uncertain grayscale reading with one that
repairs single-sample gaps between opposing ink pixels. They reject
near-solid edge rules and require repeated strokes through the central
band. Tesseract recovered the amounts `20.00` and `3.11` on receipts
`X51006619506` and `X51006857137`. An isolated `1` on `X51005757282`
still reads as `L`. Additional inference can increase latency.

Kraken requires variation in the paper highlights before repairing
strokes. The first version included gray letter edges in its estimate
and lost the decimal in `89659.21`. Measuring the brightest quarter
restored it. The final repair removed 269 edits and added 51 exact
matches relative to the wider model alone. After the full runs we
recomputed every crop eligible for this final change, including 13
development fields, one test field and 6,620 receipt regions. No
historical crop qualified.

### Audit of the remaining regressions

We rebuilt `bf73959` and reproduced the baseline totals on all five
remaining Kraken pages and twelve remaining Tesseract pages. The
following differences include only those pages. Negative numbers
mean fewer edits.

| Engine | Regions improved | Regions worse | Change on nonempty references | Change on empty references | Net change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kraken | 65 | 75 | −14 | +31 | +17 |
| Tesseract | 55 | 83 | +18 | +20 | +38 |

On form `88547278_88547279` both models improved on labeled boxes
and lost more on empty references. Some of the 96 boxes with empty
references contain visible writing. The benchmark still charges one
insertion for each emitted code point in these boxes.

There are also clear recognition errors. On receipt `X51005724609`
Kraken reads `IOO.OO` for `100.00`. Tesseract drops the spaces around
the equals sign in `SR = GST @6%` on both `X51006414592` and
`X51006913060`, and reads the 6 as an 8 on the former.

### Historical specialists

Historical edit counts stayed at 19,654 with Antiqua and 21,358 with
English plus Greek. The other sets use the new primary runs. Page counts
still compare against the original single-model baseline at `bf73959`.

| Historical models | All edits | CER | Exact regions | Total pages above baseline |
| --- | ---: | ---: | ---: | ---: |
| Kraken Antiqua | 128,971 | 25.96% | 26,638 | 8 |
| Tesseract English and Greek | 111,264 | 22.40% | 32,030 | 10 |

## Line margins, stroke spacing and form borders

Compare `45258df` with `960fefc` on the same 636 pages, 54,234 regions
and 496,768 reference code points. These are development measurements.
We used the same modern print weights, Tesseract English weights, greedy
decoding and raw scoring, including case, punctuation and empty labels.
The page threshold is still the edit count at `bf73959`.

| Engine | Edits before → after | CER before → after | Exact regions before → after | Pages above threshold | Excess edits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kraken | 143,460 → 142,426 | 28.88% → 28.67% | 26,563 → 26,884 | 5 → 2 | 17 → 10 |
| Tesseract | 134,244 → 133,683 | 27.02% → 26.91% | 31,897 → 32,137 | 12 → 10 | 38 → 25 |

| Set | Kraken edits before → after | Kraken pages above threshold | Tesseract edits before → after | Tesseract pages above threshold |
| --- | ---: | ---: | ---: | ---: |
| FUNSD training | 18,586 → 18,301 | 1 | 10,346 → 10,229 | 5 |
| FUNSD test | 7,923 → 7,862 | 0 | 4,782 → 4,756 | 0 |
| GT4HistComment | 34,143 → 34,126 | 1 | 44,338 → 44,320 | 2 |
| SROIE test | 82,808 → 82,137 | 0 | 74,778 → 74,378 | 3 |

Kraken improved on 312 pages and worsened on 93.
Tesseract improved on 268 pages and worsened on 64.
Those counts compare against `45258df`. Neither engine added a page
above the older threshold. Kraken recovered `Wecklein1894_0007`,
`bsb10234118_0015` and `X51005724609`. Tesseract recovered
`bsb10234118_0010` and `X51006647933`.

### What the recognizers read

* On `X51005724609` Kraken confused digits and capital letters in two
  amounts. Balancing the paper margins changed both readings from
  `IOO.OO` to `100.00`. It also recovered `01` from `OI`.
* On `X51006647933` the finer Tesseract sampling grid recovered
  `RM25.00`, `RM78.30` and `RM4.70`. On `X51006414592` it recovered
  the 6 in `SR = GST @6%` but still omits the spaces around the equals
  sign. On `0060308251` separating a rule from the text recovered
  `T.` and `Nicotine`.
* A solid margin can look like a form rule when heavy print covers
  more than half the crop. Checking paper polarity at all four edges
  preserved Tesseract's reading of `36` on `bsb10234118_0050`.
* Kraken's remaining historical regression is on `sophokle1v3soph_0007`.
  Centering the line recovered the visible name `MORIZ HAUPT`. Its
  reference is empty, so that reading still costs 11 edits. The other
  remaining Kraken page, `88547278_88547279`, has 96 empty references.
  Compared with `bf73959` Kraken saved 22 edits on its labeled regions
  and added 31 on its empty ones.

### Verification

Each engine ran on all 54,234 regions. After the margin run, the final
form-rule comparison reran all 1,961 possible Kraken candidates. A rule
must reach every column of the line. We checked that each bilevel strip
eligible for vertical alignment had a paper-only column, which a vertical
shift cannot turn into ink. We also checked both axes for tall inputs.
Tesseract ran in full with the border comparison. The last polarity check
could change 19 crops and we ran those again on both engines. Region totals
were checked against every page total. No labels or scores were corrected.

## Small print, isolated symbols and gutter fragments

We compared `adee510` with `fb669bd` on the same 636 scans and 54,234
regions using raw greedy output from modern print and English.
A page exceeds the threshold when its edit count exceeds its own
count at `bf73959`. All empty and conflicting references still count.

| Engine | Edits before → after | CER before → after | Exact regions before → after | Pages above threshold | Excess edits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kraken | 142,426 → 141,497 | 28.67% → 28.48% | 26,884 → 27,306 | 2 → 1 | 10 → 1 |
| Tesseract | 133,683 → 132,699 | 26.91% → 26.71% | 32,137 → 32,600 | 10 → 1 | 25 → 2 |

| Set | Kraken edits before → after | Tesseract edits before → after |
| --- | ---: | ---: |
| FUNSD training | 18,301 → 17,632 | 10,229 → 9,670 |
| FUNSD test | 7,862 → 7,622 | 4,756 → 4,484 |
| GT4HistComment | 34,126 → 34,118 | 44,320 → 44,266 |
| SROIE test | 82,137 → 82,125 | 74,378 → 74,279 |

Against `adee510`, Kraken improved on 149 pages and worsened on 48.
Tesseract improved on 205 and worsened on 22. Neither engine put
a new page above the older threshold.

* Completing the paper margins on short Kraken strips saved 25 edits
  on `88547278_88547279`. Three came from labeled regions and 22 from
  regions with blank references. The latter measure output length.
* Tesseract recovered `Approval`, `Circle-K` and `BRAND` on small forms.
  The spacing comparison changed 20 receipt readings. All 20 became
  exact matches, including `SR = GST @6%` on `X51006414592`.
* Separating scattered gutter fragments reduced Tesseract's edit
  count on `bsb10234118_0501` from 501 to 477. Its threshold is 497.

### Two pages still above threshold

Kraken reads the three printed names on `sophokle1v3soph_0007` as
`HERMANN SAUPPE`, `CARL SINTENIS` and `MORIZ HAUPT`. The references
are `133142Ν 8A977Ν`, `6411. 81NINNIS` and an empty string. These
readings score 32 edits against a threshold of 31.

The English Tesseract model has no Greek letters. The single reference
on `cu31924087948174_0061` contains 20. English scored 22 edits against
a threshold of 20. Supplying the [Greek model](#mixed-language-historical-lines) alongside English
reduced this to one. The last glyph decoded as U+0375 instead of U+002C.
Across all 3,364 historical lines that separate run scored 21,334 edits
and 856 exact lines. Compared with English alone, 58 pages improved
and two worsened. On `cu31924087948174_0035` the paired models scored
127 edits against 123 for English and a threshold of 124.

### Verification

We used Accelerate with fast optimization for the initial Kraken
run and size optimization for the final rechecks and Tesseract run.
Both engines covered every region. After the gutter change, Tesseract
repeated the full run and Kraken repeated all 3,201 bilevel strips
within the gutter detector's dimension limits. The final fast build
reproduced 4,100 transcriptions covering all regions whose edit counts
changed and all regions on each engine's initially flagged pages.
Single-worker checks reproduced the batch text on 869 readings and
all 1,361 projected word boxes stayed within the source images.

## Text scale, sideways identifiers and mixed alphabets

We compared `a05a7fa` with `de9fb8e` on the same 636 scans, 54,234
regions and 496,768 reference characters. The main comparison uses
raw greedy output from Kraken modern print and Tesseract English.
All references count, including blanks and conflicting transcripts.

| Engine | Edits before → after | CER before → after | Exact regions before → after | Pages better / worse |
| --- | ---: | ---: | ---: | ---: |
| Kraken | 141,497 → 139,121 | 28.48% → 28.01% | 27,306 → 27,875 | 173 / 10 |
| Tesseract | 132,699 → 132,574 | 26.71% → 26.69% | 32,600 → 32,650 | 72 / 30 |

| Set | Kraken edits before → after | Tesseract edits before → after |
| --- | ---: | ---: |
| FUNSD training | 17,632 → 15,831 | 9,670 → 9,594 |
| FUNSD test | 7,622 → 7,053 | 4,484 → 4,456 |
| GT4HistComment | 34,118 → 34,117 | 44,266 → 44,267 |
| SROIE test | 82,125 → 82,120 | 74,279 → 74,257 |

The tighter line view recovered `VICEROY` and `STRENGTH` on
`0001239897` for Kraken and `PROFESSIONAL` on `83573282` for
Tesseract. On `0060165115`, wide margins and a form edge obscured
the orientation of a sideways identifier. Both engines now read
`2505430204`. Kraken previously read `1` and Tesseract read `|`.

A higher model score can still favor the wrong text. Tesseract recovered
`RESEARCH` on `00836244` and lost it on `00838511_00838525`.
Kraken improved on 1,013 regions and worsened on 150, including
65 former exact matches. Tesseract improved on 142 and worsened
on 61, including 22 former exact matches.

Against the original `bf73959` threshold, Kraken improved on 628
pages and tied on seven. Tesseract improved on 627 and tied on
eight. The [two pages above threshold](#two-pages-still-above-threshold)
are unchanged. Kraken scored 32 against 31 on the three names.
English scored 22 against 20 on the Greek line.

### English and ancient Greek together

We also repeated the [paired model run](#mixed-language-historical-lines)
on all 3,364 historical lines across 76 pages. Both runs used
`--mode line -m eng.traineddata -m grc.traineddata --beam-width 1`.

| Output | Edits before → after | Exact lines before → after |
| --- | ---: | ---: |
| Raw | 21,334 → 15,537 | 856 → 935 |
| Displayed | 35,281 → 15,468 | 770 → 943 |

Against the previous paired run, raw edits decreased on 48 pages
and increased by one on `bsb10234118_0019`. Against current English
alone, the pair improved 62 pages and worsened two. The pair still
exceeds the original English threshold on `cu31924087948174_0035`
with 127 edits against 124. It reads the title `AJAX.` as `ΑἸΑΧ.`.

On `cu31924087948174_0061`, spelling votes previously changed the
displayed Greek text to `vadss dpwyol tijs Αἴαντος͵`. The displayed
and raw readings now agree on `ναὸς ἀρωγοὶ τῆς Αἴαντος͵`. Displayed
errors fell from 16 to one. The last character remains U+0375
where the reference uses U+002C.

### Verification of the scale and alphabet changes

Both primary models ran on every region with Accelerate and fast
optimization. After the orientation change we repeated all 441
eligible tall regions with each engine. Only the sideways identifier
changed. The final build reproduced 2,246 primary readings covering
every changed edit count, every tall region and the flagged pages.
It also reproduced all 3,364 paired readings. Single-worker and batch
output agreed on all 5,610 readings. All 25,984 projected word boxes
stayed inside the source images.

## Context around small print and token loss

The starting revision `fadab63` had 10 Kraken pages and 30 Tesseract
pages above their counts at `a05a7fa`. The earlier revision used the
same models, references, region coordinates and raw greedy scoring.
We counted a page as recovered when its edit count returned to or
fell below its own `a05a7fa` count.

### Changes in recognition

* Removing faint letters can increase mean confidence because the
  surviving letters have higher probabilities. Kraken now checks the
  number of decoded tokens and whether a change affects one or several
  positions. The comparison uses complete codec mappings. On the forms
  it restored `We`, `Tammi` and `FIFTH` and retained `PORTLAND`.
* A short baseline can have excess paper on just one side even when
  text occupies more than two thirds of the strip. Kraken checks for
  that imbalance when the ink is less than twelve pixels tall.
* Tesseract can lose context as small letters move across pooling
  cells. It balances the paper around the text and compares another
  sampling grid when the readings disagree. It recovered `Pressure`,
  `0465E`, `RESEARCH` and `GST SUMMARY`. On `X51005676548` it restored
  the missing colon in `Time: 14:24:00`. The reference uses uppercase
  and the remaining case differences still count.

### Results on all 636 scans

At `67f1463` all 40 flagged engine and page combinations recovered.
Five of the ten Kraken pages improved beyond `a05a7fa`, and five tied.
For Tesseract, eleven improved beyond that revision and nineteen tied.
No other page crossed above its `a05a7fa` count.

| Engine | Edits at fadab63 → current | CER | Exact regions | Better / tied / worse pages vs fadab63 | Better / tied / worse pages vs a05a7fa |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kraken | 139,121 → 138,888 | 28.01% → 27.96% | 27,875 → 27,918 | 88 / 507 / 41 | 176 / 460 / 0 |
| Tesseract | 132,574 → 132,485 | 26.69% → 26.67% | 32,650 → 32,667 | 59 / 538 / 39 | 77 / 559 / 0 |

| Set | Kraken edits before → after | Tesseract edits before → after |
| --- | ---: | ---: |
| FUNSD training | 15,831 → 15,670 | 9,594 → 9,519 |
| FUNSD test | 7,053 → 6,997 | 4,456 → 4,436 |
| GT4HistComment | 34,117 → 34,118 | 44,267 → 44,266 |
| SROIE test | 82,120 → 82,103 | 74,257 → 74,264 |

Against the immediate starting point `fadab63`, Kraken improved on
216 regions and worsened on 134, including 78 former exact matches.
Tesseract improved on 108 and worsened on 75, including 31 former
exact matches. For example, Kraken changed a correct `NAME` on
`0060007216` to `NMIAE`. These losses count in the totals.

There are still 26,316 Kraken regions and 21,567 Tesseract regions
with at least one edit. The [two pages above the older threshold](#two-pages-still-above-threshold)
still exceed their `bf73959` counts by one and two edits respectively.
On empty references, outputs account for 5,893 Kraken edits and 6,090
Tesseract edits. Case alone differs on 2,910 Kraken regions and
4,414 Tesseract regions outside the Greek lines. All scores retain
the original reference case, punctuation and spacing.

### Verification of line context and token comparisons

Both engines read all 54,234 regions with the same greedy protocol
and 496,768 reference characters. We used Accelerate with fast
optimization for Kraken and checked Tesseract with both fast and
size optimization. The two Tesseract runs agreed on every raw
transcription. We also checked single-worker decoding on all changed
readings, all 40 flagged engine and page combinations and both pages
above the older threshold.
All 5,643 single-worker readings matched batch output, and all 6,692
word boxes stayed inside the source images.

## Small text and clipped form borders

We tracked the 41 Kraken and 39 Tesseract pages whose raw edit counts
rose from `fadab63` to `d084592`. A page recovers when its new edit count
is at or below its own `fadab63` count. The following results cover
all 636 scans through `f8c5b17`, with the same models, greedy decoder,
54,234 regions and 496,768 reference characters.

| Engine | Flagged pages better / tied / still above fadab63 | Flagged page edits at d084592 → now | Previously worsened regions on those pages back at or below fadab63 |
| --- | ---: | ---: | ---: |
| Kraken | 29 / 5 / 7 | 5,251 → 5,046 | 38 of 67 |
| Tesseract | 26 / 6 / 7 | 6,109 → 5,899 | 20 of 58 |

Gains on one region can offset losses on another. Across all pages,
50 additional Kraken pages and 53 additional Tesseract pages crossed
above their `fadab63` counts. The total number above that revision
rose to 57 and 60 respectively.

| Engine | Edits at d084592 → now | CER | Exact regions | Better / tied / worse pages vs d084592 | Better / tied / worse pages vs fadab63 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kraken | 138,888 → 138,067 | 27.96% → 27.79% | 27,918 → 28,194 | 194 / 381 / 61 | 201 / 378 / 57 |
| Tesseract | 132,485 → 131,054 | 26.67% → 26.38% | 32,667 → 33,293 | 342 / 236 / 58 | 342 / 234 / 60 |

Kraken improved 1,093 regions and worsened 594, including 281 former
exact matches. Tesseract improved 1,673 and worsened 660, including
324 former exact matches. All punctuation, spacing, case differences
and empty references count.

### What changed in recognition

* On small grayscale baselines, a row of paper can span several input
  samples. Kraken measures the outer gray edges and compares two
  margins while keeping the source coordinates of the retained rows.
  An extra boundary space in a supporting reading no longer prevents
  agreement on the compact reading. Neither output is edited.
* A crop through a table rule can leave only a fractional row of ink.
  Kraken checks for a continuous edge, reconstructs supported stem ends
  and distinguishes a separated side border from a letter. This recovered
  `DAYTON`, `COMPOUND` and `SUPPLIER`.
* Tesseract measures grayscale edges on a finer grid before the integer
  crop and scale decisions. When a weak outer sample is separated from
  the letter body, it also compares a view weighted by fractional ink
  coverage. This recovered `TESTED` and `AND` without stripping punctuation.
  The selected reading keeps its complete decoder spans and time axis.

### Remaining errors and verification

The printed models still make confident errors. On `0060308251`,
Tesseract lost the period from `A.` and misread an ampersand. Some
reference errors also penalize legible text. On `88547278_88547279`,
zero-based regions 123, 133 and 147 visibly contain `quotation`, `those`
and `acceptance`. Tesseract reads all three, and all three references
are empty. On `sophoclesplaysa05campgoog_0112`, regions 79 and 82
have identical grayscale pixels and references six edits apart. A
deterministic recognizer given those pixels alone must incur at least
six edits across the pair.

We ran both engines on the full corpus with Accelerate. For the final
Kraken border change, we rechecked the geometry of every region and
reran 3,423 possible inputs, including all potential quarter turns.
That pass changed 80 raw readings. Tesseract ran on all 54,234 regions
again after the fringe change. Single-worker verification covered the
flagged pages and changed readings, with additional checks for the last
80 Kraken and 24 Tesseract changes. All 16,656 comparisons matched batch
text and all 19,061 word boxes stayed inside their source images.

As a final check we reran the complete benchmark with one Accelerate
build of `e533a3c` using fast optimization. All 108,468 engine and region
pairs matched the reported raw text, confidence and entropy at CLI
precision. This second pass included every crop for both engines.

## Posterior evidence and weak grayscale strokes

The comparison starts at `a2e9cce`. All 61 Kraken and 58 Tesseract
flags came from comparing that revision with `d084592`. A flagged page
recovers if its raw edit count is back at or below its `d084592` count.
The final column also counts pages that crossed above that threshold
for the first time in this comparison.

| Engine | Edits | Exact regions | Pages better / equal / worse vs `a2e9cce` | Flags recovered | All above `d084592` |
|---|---:|---:|---:|---:|---:|
| Kraken | 138,067 → 137,778 | 28,194 → 28,246 | 137 / 449 / 50 | 21 / 61 | 49 |
| Tesseract | 131,054 → 129,917 | 33,293 → 33,628 | 276 / 311 / 49 | 29 / 58 | 42 |

Of the recovered pages, 4 for Kraken and 21 for Tesseract improved
beyond their `d084592` scores. Another 9 Kraken and 13 Tesseract pages
crossed above those scores. Compared with `a2e9cce`, Kraken lost
49 previously exact regions and Tesseract lost 99. The net counts
include those losses.

The decoder compares the same token's posterior before and after a
two-token reading collapses to one. Dropping a weak companion can
inflate the mean even when the surviving token gains no evidence.
Kraken also checks uncertainty across all frames before changing text
at a different sampling pitch. For example, on `0000989556` this
restored `PHOENIX` in region 2 and `N/A` in region 25.

Before resampling a textured grayscale crop, the recognizer can raise
the coverage of weak strokes while preserving black and white levels.
Kraken uses the milder curve only when faint pixels carry most of the
ink. Both engines require a higher reading score and lower frame
entropy to switch. A denser image can still merge symbols. In region 13
of `0001477983`, Tesseract changed a correct `(d)` to `@`.

### What the reference text measures

These counts use all 496,768 reference characters, including case and
punctuation. Tesseract had 4,066 receipt regions where letter case was
the only difference, accounting for 30,150 edits. On `X51005621482`,
region 39 visibly starts with `All goods sold`, as Tesseract reads it.
The reference is uppercase. Region 36 contains a full line starting with
`invoices.` but its reference contains only `INVOICES`. On
`sophokle1v3soph_0011`, region 33 ends at `zer-` while the reference
continues onto subsequent lines. Region numbers start at zero.

Comparing canonically decomposed characters against each model's
output alphabet found at least one unavailable component in 161 Kraken
regions and 2,301 Tesseract regions. Of the latter, 2,101 are historical
lines. This check only measures coverage. It does not change any score.

### Verification on the 636 scans

We ran all 54,234 regions with both engines using the Accelerate debug
build of `6f245e2`. The earlier `a2e9cce` scores used fast optimization.
We kept the same crop pixels, models, beam width and raw scoring.
The optimizer was repeatedly terminated during compilation, so this
comparison does not establish parity between optimization modes.

Single-worker checks covered all changed transcriptions and all regions
that had worsened on the flagged pages. All 2,396 readings matched the
batch text, and all 3,685 word boxes stayed within their source crops.
Across the full set, 25,988 Kraken and 20,606 Tesseract readings still
differed from the references. Of the 156 individual Kraken regressions
on the original flagged pages, 40 returned to or beat their earlier edit
counts. For Tesseract, 26 of 153 did so. Improvements elsewhere on the
same page can offset an individual error in the page total.

## Sampling pitch and grayscale coverage

We compared `fd574f7` with the 636-page results for `6f245e2`.
The 50 Kraken flags and 49 Tesseract flags are the pages whose edit
counts had increased between `a2e9cce` and `6f245e2`. A flag clears
when the page returns to or below its `a2e9cce` edit count. The final
column includes every page above that level, including new losses.

| Engine | Raw edits | Exact regions | Better / equal / worse pages vs `6f245e2` | Flags cleared | All above `a2e9cce` |
|---|---:|---:|---:|---:|---:|
| Kraken | 137,778 → 137,750 | 28,246 → 28,259 | 40 / 574 / 22 | 23 / 50 | 30 |
| Tesseract | 129,917 → 129,837 | 33,628 → 33,660 | 44 / 588 / 4 | 9 / 49 | 40 |

Of the original flags, 27 Kraken and 40 Tesseract pages remain above
the earlier counts. Three more Kraken pages crossed above them.
No additional Tesseract pages did. Kraken lost 21 previously exact
regions and Tesseract lost two. The net counts include those losses.

A page can improve because a different word was fixed. Among the
individual regions that worsened on the flagged pages, 34 of 67 for
Kraken and 8 of 81 for Tesseract returned to or beat their
`a2e9cce` edit counts.

### What changed

Kraken's baseline margins change the number of frames over which
the decoder averages uncertainty. For a single substitution it can now
compare the two competing token probabilities directly. For other
readings with higher frame uncertainty it requires the same or more
tokens and a stronger reading of the complete sequence at an
intermediate margin. The confirming pass supplies no page coordinates.
On `0001129658`, Kraken recovered `OPERATOR` in region 142, but
region 145 changed from `AS` to `A5`.

Darkening can merge neighboring glyphs or alter the width used by
Tesseract. When the average number of frames per token grows by at
least half on a confident reading, the comparison also checks total
frame entropy divided by token count. On `0001477983`, region 13 went
from `@` back to `(d)`. On `X51006555833`, region 57 returned from
`@.8@` to `0.80`.

When the brightest samples are outliers, Tesseract can estimate
paper from the background quartile. This second comparison alone
removed 54 receipt edits and added 24 net exact matches relative
to `f312479`. It recovered `6.65SR` and `5.60SR` on `X51005605287`,
but changed `SDN` to `SON` on `X51005806718`. All region numbers are
zero-based.

### Verification

We ran the fast Accelerate build of `fd574f7` on all 54,234 regions
with each engine. The raw text, confidence and entropy matched the
debug runs at CLI precision for all 108,468 readings. The Kraken debug
run used `f312479` and the Tesseract debug run used `fd574f7`.
We also ran the latter build with a single worker for every changed
transcription and every region that had worsened on a flagged page.
All 330 readings agreed with batch mode and all 459 word boxes fit
inside their original crops.

The counts retain all reference text and all model output, including
case, spaces and punctuation. There are 25,975 Kraken and 20,574
Tesseract regions with at least one difference. For example, Kraken
still reads `REVISED` as `REVDED` on `0060136394` and Tesseract reads
`35.03` as `3.8` on `X51006556603`. The contradictory labels on identical
crops described above also remain in the sample.

## Pooling alignment and low-contrast ink

We compared the fast Accelerate build of `88738b1` with `fd574f7` on
the same 636 scans. The 22 Kraken and four Tesseract flags are the pages
that worsened between `6f245e2` and `fd574f7`. A flagged page recovers
when its raw edit count returns to or below its `6f245e2` count.

| Engine | Raw edits | Exact regions | Better / equal / worse pages vs `fd574f7` | Flags cleared | All above `6f245e2` |
|---|---:|---:|---:|---:|---:|
| Kraken | 137,750 → 137,678 | 28,259 → 28,324 | 42 / 593 / 1 | 18 / 22 | 5 |
| Tesseract | 129,837 → 129,831 | 33,660 → 33,662 | 4 / 632 / 0 | 4 / 4 | 0 |

Of the 23 Kraken regions that worsened on flagged pages, 18 returned
to or beat their earlier edit counts and 12 matched exactly.
All four Tesseract regions returned to or beat their earlier edit counts.
Two matched exactly.

### What changed

Kraken can put the same stem in different pooling windows when
baseline margins change. For a disputed substitution the comparison
now tests the original reading at other horizontal positions inside
the existing padding. It also checks vertical alignment and whether
the apparent change in letter case follows the scale change. Only
the original, unshifted passes can supply text or word coordinates.
Measuring the core before including faint edges keeps a two-row dash
from setting the body height. On `0060036622`, this restored `-`
where Kraken had read `w`.

For isolated horizontal strokes, Kraken can estimate scale from the
width of the connected ink. Relative to `3a33885`, this last change
reduced edits in 53 regions, increased them in one and changed another
eight transcriptions without changing their edit counts. Tesseract's
raw text, confidence and entropy stayed identical at CLI precision.

The one new page loss was region 44 on `71206427`. The 10 × 7 crop
shows a horizontal stroke. Kraken returned `-` where it previously
returned nothing. The reference is empty, so we counted one insertion.

Tesseract now accounts for faint ink when disconnected fragments
become a single confident glyph. This restored `@` on `71563825`
and preserved `(d)` on `0001477983`. If clipping at the paper level
lengthens the time axis, a weak replacement has to keep a majority
of the probability at the next pooling position. This recovered
`SDN` on `X51005806718`. On `X51006008083`, `16:32.00` became
`15:32.00`, still one punctuation mark away from `15:32:00`.

### Remaining regressions

Each of the four remaining flagged Kraken pages is one edit above
its `6f245e2` count. On `0001123541`, an improvement elsewhere on the
page offsets one of the two losses below. Region numbers start at zero.

| Engine | Page | Region | Reference | `6f245e2` | `fd574f7` | `88738b1` |
|---|---|---:|---|---|---|---|
| Kraken | `0001123541` | 54 | `Status` | `status` | `statur` | `statur` |
| Kraken | `0001123541` | 179 | `Responder/` | `Respondorf` | `Rospondorf` | `Rospondorf` |
| Kraken | `0001438955` | 4 | `BRAND SMOKER` | `BRAND SMOKED:` | `BRAND SHOKED:` | `BRAND SHOKED:` |
| Kraken | `93455715` | 142 | `H.` | `H.` | `M.` | `M.` |
| Kraken | `83443897` | 30 | `11,` | `I1,` | `Il,` | `Il,` |

### Verification

Each engine read all 54,234 regions with beam width one. The benchmark
kept the raw transcriptions and all 496,768 reference characters. A
single-worker rerun covered every changed transcription and every prior
region loss on the flagged pages. All 111 readings agreed with batch mode
and all 116 word boxes stayed inside the source crops.

25,910 Kraken regions and 20,572 Tesseract regions still differ from
the references. Rechecking the grayscale pixels confirmed one pair
of identical inputs with incompatible references, regions 79 and 82
of `sophoclesplaysa05campgoog_0112`. Their references are six edits
apart. The alphabet check again found missing
components in 161 Kraken and 2,301 Tesseract reference regions.

## Contours, form rules and stroke alignment

At `15571d4`, both engines read every supplied region again. The comparison
uses the same models, beam width one and raw Unicode scoring as `88738b1`.
The five Kraken pages each started one edit above their `6f245e2` total.
Four were outstanding from the previous comparison. The fifth was
`71206427`.

| Engine | Raw edits | Exact regions | Better / equal / worse pages vs `88738b1` | Better / equal / worse pages vs `6f245e2` |
|---|---:|---:|---:|---:|
| Kraken | 137,678 → 137,556 | 28,324 → 28,348 | 36 / 600 / 0 | 89 / 547 / 0 |
| Tesseract | 129,831 → 129,823 | 33,662 → 33,668 | 8 / 628 / 0 | 52 / 584 / 0 |

Compared with `88738b1`, 48 Kraken regions and eight Tesseract regions
improved. No region increased its edit count. All gains were on forms.
Kraken removed 104 edits on FUNSD training and 18 on FUNSD test.
Tesseract removed seven and one respectively.

| Kraken page | `6f245e2` | `88738b1` | `15571d4` |
|---|---:|---:|---:|
| `0001123541` | 219 | 220 | 218 |
| `0001438955` | 63 | 64 | 61 |
| `71206427` | 16 | 17 | 16 |
| `93455715` | 52 | 53 | 52 |
| `83443897` | 81 | 82 | 80 |

### How the readings changed

* On small print, changing the baseline scale can change a single decoded
  label. Kraken now checks the stronger stroke cores against half coverage
  and the midpoint between those thresholds. On `0012602424` the outer
  thresholds both gave `Fext` but the midpoint gave `Pext`. Rejecting
  the unstable replacement kept `Next`.
* A clipped rule can shift the apparent writing body even when the rule
  consists of faint disconnected segments. Both engines compare the
  original with a reading that isolates the rule in the same rectangle.
  Tesseract recovered `Lorillard` on `92091873` and `in` on `87125460`.
  For slanted rules, Kraken measures horizontal coverage across neighboring
  rows and checks for a gap before the writing.
* When a short isolated stroke has much more paper above than below it,
  equal padding leaves it off center. Kraken now balances the paper around
  the stroke while retaining all source pixels. On `81749056_9057` this
  changed `--` to `-`.

### Region evidence

The table lists every region that lost ground between `6f245e2` and
`88738b1` on the five pages. Region numbers start at zero.

| Page | Region | Reference | `6f245e2` | `88738b1` | `15571d4` |
|---|---:|---|---|---|---|
| `0001123541` | 54 | `Status` | `status` | `statur` | `statur` |
| `0001123541` | 179 | `Responder/` | `Respondorf` | `Rospondorf` | `Responderf` |
| `0001438955` | 4 | `BRAND SMOKER` | `BRAND SMOKED:` | `BRAND SHOKED:` | `BRAND SMOKED:` |
| `71206427` | 44 | empty | empty | `-` | `-` |
| `93455715` | 142 | `H.` | `H.` | `M.` | `H.` |
| `83443897` | 30 | `11,` | `I1,` | `Il,` | `11,` |

Four regions returned to or beat their earlier edit counts. Two now
match exactly. On `0001438955`, region 19 also recovered `(105)`.
On `71206427`, separating a slanted underline restored `SUMMARY` from
`SUIMARY` in region 3. Both engines still read the visible dash in
region 44. The empty reference makes that one insertion.

Two other readings matched temporarily at the intermediate build
`dd9ca21`. On `0011845203` the final reading was `☑` for `-`, and on
`71341634` it was `64` for `84`. Both cost one edit, the same as at
`88738b1`.

### Verification and limits

Each engine read 54,234 regions with 496,768 reference characters on
636 scans. The four-worker benchmark used the fast build and beam width
one. Single-worker checks covered all 64 changed readings plus two
unchanged losses on the five flagged pages. Both `15571d4` and the
subsequent 0.8.24 build at `3599e36` reproduced all 66 readings. All 72
word boxes stayed within their crops.

| Remaining differences | Kraken | Tesseract |
|---|---:|---:|
| Output on an empty reference | 960 | 962 |
| Empty output on a nonempty reference | 31 | 6 |
| Matched after lowercasing only | 2,900 | 4,506 |
| Other mismatches | 21,995 | 15,092 |
| **Total** | **25,886** | **20,566** |

Both engines missed 17,651 of the same regions. The grayscale check
again found two pixel-identical lines with incompatible references six
edits apart. A deterministic reader given only those pixels must incur
at least six edits across the pair. The codec check found missing
Unicode components in 161 Kraken and 2,301 Tesseract reference regions.

## Wrapped rows, faded strokes and upright labels

The fast build at `946e58b` used the same 636 scans, 54,234 crops,
496,768 reference characters, models and beam width one as `15571d4`.
The comparison uses raw Unicode edits with the original region assignments,
including blank references and annotations that disagree with the pixels.

| Engine | Edits | Exact regions | Better / equal / worse pages | Better / equal / worse regions |
|---|---:|---:|---:|---:|
| Kraken | 137,556 → 137,415 | 28,348 → 28,351 | 13 / 622 / 1 | 13 / 54,220 / 1 |
| Tesseract | 129,823 → 129,707 | 33,668 → 33,672 | 15 / 620 / 1 | 16 / 54,217 / 1 |

No previously exact transcription was lost. The FUNSD training split
improved by nine edits for Kraken and seven for Tesseract. Neither
engine changed on the test split. The receipt gains were seven and
12 edits respectively. The historical gains were 125 and 97 edits
after including the increase below.

### What the pixels showed

* A line model normalizes the whole crop to one writing height. A bilevel
  strip with two or three rows can therefore put unrelated glyphs in the
  same time step. The recognizer checks for substantial rows with similar
  heights and rejects an interior column gutter. It accepts separate rows
  when each reading beats the unsplit strip, then maps word boxes back to
  the scan. On `sophokle1v3soph_0085` the three rows beginning with
  `ungestörte Vorbereitung` cost 67 fewer edits for Kraken and 62 fewer
  for Tesseract.
* On faded receipts, a few dark pixels can set the ink endpoint. A second
  measurement uses the surrounding weaker strokes when the core covers
  less than a tenth of the crop and the weaker ink covers at least as much
  area. A replacement must improve confidence and reduce uncertainty.
  Kraken recovered `TAX TOTAL:` and Tesseract recovered `10.00` from
  `10.60`.
* On `0060077689`, region 20 contains upright letters stacked vertically.
  The reader arranges the glyphs horizontally without rotating them and
  projects each word back onto the original column. Both engines read
  `APPROVALS` where Kraken previously returned `i` and Tesseract returned
  nothing. The final visible `S` still costs one edit against `APPROVAL`.

### The increase on a historical page

Both engines added 72 edits on `sophokle1v3soph_0011`. Region 28 shows
two German rows beginning with `streuten Aufsätzen`. Its reference is
`AXSXTuAXSS`. Region 33 ends visually at `zer-`, but its reference
continues for another 118 characters with the text printed in region 28.
Each engine's new reading for region 28 is two edits from that continuation
and 116 edits from its assigned reference. The reported totals include
all 116 edits per engine. Region indices start at zero.

### Verification

Each changed transcription was read again with one worker. All 15
Kraken and 18 Tesseract results matched the four-worker batches, and
all 194 word boxes were within the source crops.

There are still 25,883 Kraken and 20,562 Tesseract mismatches, including
17,648 shared misses. Of these totals, 2,900 Kraken and 4,508 Tesseract
readings differ only in case. The model alphabets lack at least one
Unicode component in 161 and 2,301 reference regions respectively.
The pixel comparison found the same two identical inputs with conflicting
references on `sophoclesplaysa05campgoog_0112`.

## Isolated glyphs and missing peaks

The comparison with `946e58b` covers all 636 scans, 54,234 regions and
496,768 reference characters per engine. Both fast builds used the same
models, raw line output and beam width one. All references, including
empty strings and conflicting transcriptions, count toward the totals.

| Engine | Edits | Exact regions | Better / equal / worse pages | Better / equal / worse regions |
|---|---:|---:|---:|---:|
| Kraken | 137,415 → 137,223 | 28,351 → 28,535 | 103 / 533 / 0 | 192 / 54,042 / 0 |
| Tesseract | 129,707 → 129,653 | 33,672 → 33,722 | 32 / 604 / 0 | 50 / 54,184 / 0 |

### What changed

* In a tight crop, scaling one narrow glyph to line height makes its
  strokes too large. The reader estimates the missing vertical margins
  from the ink bounds and requires a second scale to confirm a replacement.
  Kraken recovered 48 instances of `1` previously read as `I`.
* Two compact marks can acquire the appearance of a stem after scaling.
  The reader measures their contours on the original grid. It checks
  alignment and ink density to distinguish them from broken strokes, then
  requires agreement across two line heights. This recovered 46 additional
  exact Kraken readings and 20 additional Tesseract readings.
* Some short Kraken strips have more separated bodies of ink than decoded
  tokens. On a narrower grid the reader can recover one missing peak while
  retaining all earlier codec entries in order. It recovered `of` from
  `f` 25 times and the missing first digit of `487` on `bsb10234118_0501`.
  An added word boundary cannot account for missing ink. Rejecting it
  prevented `U.Price` becoming `U. Price`, leaving the original case error
  against `U.PRICE`.
* On a receipt the initial Tesseract comparison replaced `x` with `K`
  because it ignored a stronger reading of `x` at an intermediate scale.
  Confirmation now compares against the strongest support for the original
  codec entry. The reference is `X`, so the case difference remains.

### Verification and limits

Kraken ran at `a1f1a27`. After the Tesseract confirmation change at
`10ca3fa`, all 227 changed Kraken transcriptions were checked again and
matched. Tesseract ran all 54,234 regions again at `10ca3fa`. The only
difference from its first full run at `a1f1a27` was the receipt above.

Single-worker verification covered the 227 Kraken and 51 Tesseract
changes plus the historical region on `sophokle1v3soph_0011` for each
engine. All readings matched the four-worker batches and all 310 word
boxes were within their source crops. Of the changed outputs, 35 Kraken
and one Tesseract reading had unchanged edit distance. Neither engine
lost an exact match.

Kraken still missed 25,699 regions and Tesseract missed 20,512. Both
missed 17,571. Case alone accounts for 2,908 Kraken and 4,508 Tesseract
misses. The models lack at least one Unicode component needed by 161
Kraken and 2,301 Tesseract references. On `sophoclesplaysa05campgoog_0112`,
regions 79 and 82 have identical grayscale pixels and dimensions but
their references differ by six edits. A deterministic reader of those
pixels alone must incur at least six edits across the pair. These
limitations explain only part of the residual error.

## Comparing zig-ocr with the upstream recognizers

At `ae77d65` the fast Accelerate build read the same grayscale crops as
Kraken 7.3 and Tesseract 5.5.4. Both Kraken runs and zig-ocr used
`modern-print.safetensors`. Both Tesseract runs and zig-ocr used the
English fast model listed above. The zig-ocr runs used line mode, beam
width one and four workers. All six runs scored 54,234 regions on 636
pages against 496,768 reference characters.

The last column compares zig-ocr with the named upstream mode on each
page using raw edit counts. The totals include the development forms.
These are comparisons on the scans used to investigate recognition errors,
so the observed gains may differ on unseen documents.

| Reader | Edits (CER) | Exact regions | Pages zig-ocr won / tied / lost |
|---|---:|---:|---:|
| zig-ocr · Kraken | 137,171 (27.613%) | 28,571 | — |
| Kraken box | 230,251 (46.350%) | 13,767 | 585 / 10 / 41 |
| Kraken baseline | 149,164 (30.027%) | 25,872 | 544 / 42 / 50 |
| zig-ocr · Tesseract | 129,511 (26.071%) | 33,864 | — |
| Tesseract PSM 7 | 149,879 (30.171%) | 28,804 | 612 / 7 / 17 |
| Tesseract PSM 13 | 148,843 (29.962%) | 28,672 | 622 / 7 / 7 |

Each cell below gives **edits / exact regions** for one split.

| Split | zig-ocr Kraken | Kraken box | Kraken baseline | zig-ocr Tesseract | PSM 7 | PSM 13 |
|---|---:|---:|---:|---:|---:|---:|
| FUNSD train | 14,842 / 14,615 | 40,538 / 7,925 | 19,419 / 13,313 | 8,881 / 17,576 | 13,735 / 15,883 | 13,550 / 15,816 |
| FUNSD test | 6,669 / 5,615 | 17,478 / 2,892 | 8,332 / 5,183 | 3,935 / 6,800 | 6,633 / 6,070 | 6,196 / 6,102 |
| SROIE | 81,668 / 7,732 | 138,668 / 2,326 | 86,622 / 6,790 | 72,526 / 8,769 | 83,737 / 6,242 | 83,347 / 6,163 |
| GT4HistComment | 33,992 / 609 | 33,567 / 624 | 34,791 / 586 | 44,169 / 719 | 45,774 / 609 | 45,750 / 591 |

Kraken's full-box mode made 425 fewer edits and matched 15 more regions
than zig-ocr on the historical lines. Its advantage on that split is
included in the totals. The full-box run emitted numerical warnings in
Kraken's line normalizer. It returned a prediction for every crop and all
predictions count. The extracted baseline mode had the lower overall CER
of the two upstream Kraken modes.

### Changes since `e01ccc8`

* Strong enlargement can merge a faint dot into the stem below it.
  On small grayscale lines the Kraken reader measures the dip in ink
  coverage between them. It accepts a single dotted-letter change only
  when the model agrees at two levels of separation. This saved 38 edits
  on training forms and 14 on test forms, with 36 additional exact matches.
* A diagonal can obscure the two openings inside a small printed oval.
  The Tesseract reader checks for a closed rim and two openings on opposite
  sides of the stroke. It averages opposite samples and requires the
  same codec entry on two distinct input grids. This recovered 142 exact
  receipt readings. Ten more readings changed at equal edit distance.

Neither engine increased the error count on any region relative to
`e01ccc8`. All 52 changed Kraken readings and 152 changed Tesseract
readings matched on one worker. Including the historical cross-check on
`sophokle1v3soph_0011` for each engine, all 239 checked word boxes fell
inside their source crops. The reference conflict on that page remains.
Both engines still score 72 edits above `6f245e2` there.

### Remaining errors

Kraken still missed 25,663 regions and Tesseract missed 20,370. Both
missed 17,569. Case alone accounts for 2,904 and 4,508 misses respectively.
For example, region 34 of `X51006311714` starts with “Dispensed medicines”
in the scan and “DISPENSED MEDICINES” in the reference.

On form `88547278_88547279`, zig-ocr with the Tesseract model made 20 fewer
edits than PSM 13 on nonempty references and 66 more on empty ones. Region
123 visibly contains “quotation”. Reading it exactly adds nine insertions
against the empty reference. All these edits count in the raw results.

## Digit spacing and straight stems

The fast Accelerate build at `a6cbbd2` and the previous run at `416f05b`
used identical crops, models, line mode and beam width one. Each reader
processed 54,234 regions and 496,768 reference characters on 636 pages.
The last column compares page edit counts with the previous build.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 137,171 → 136,941 | 27.566% | 28,571 → 28,664 | 66 / 570 / 0 |
| Tesseract | 129,511 → 129,473 | 26.063% | 33,864 → 33,901 | 31 / 605 / 0 |

* With a wide horizontal pitch Kraken can read zeros as capital letters.
  With a narrow pitch Tesseract can interpret a dot as a comma. The
  reader locates a detached mark near the baseline and measures the
  height and spacing of the groups on either side. It accepts a complete
  numeric reading only if the same model agrees on two distinct grids
  and preserves all previously recognized digits and their codec entries.
  A mark cut off below the baseline cannot establish a decimal point.
* A dot can blur into a straight stem with no serif. The Kraken reader
  checks for a dip in ink along the stroke axis and rejects a broad cap
  or crossbar. Processing flared stems first lets it retain earlier
  confirmed letters in mixed cases such as `registration`.

Kraken reduced errors on 20 training and 13 test form regions and
recovered 73 exact receipt readings, including 42 cases of `O.OO`
read correctly as `0.00`. Tesseract reduced errors on one training form
region and 37 receipt regions. The historical lines
were unchanged for both models. No region gained edits. All 144 changed
readings matched on a single worker. Including one additional historical
region per engine, all 180 checked word boxes stayed inside their crops.

Kraken still missed 25,570 regions and Tesseract missed 20,333.
Both missed 17,565. Case alone accounts for 2,903 Kraken and 4,508
Tesseract mismatches. All reference conflicts remain in the scores.
The historical page `sophokle1v3soph_0011`
still scores 72 edits above `6f245e2` on each model. As before, these
scans have been used for error analysis and do not measure generalization
to unseen documents.

## Isolated digits and faint decimal points

The fast Accelerate build at `474f0c1` read the same 54,234 regions
and 496,768 reference characters on 636 pages as `346109b`. The models,
line mode, beam width of one and raw scoring stayed the same.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 136,941 → 136,890 | 27.556% | 28,664 → 28,715 | 35 / 601 / 0 |
| Tesseract | 129,473 → 129,438 | 26.056% | 33,901 → 33,935 | 29 / 607 / 0 |

* Tight crops of an isolated `1` sometimes produced `I` or `4`. The reader
  checks for a continuous upright stroke with a short flag extending to
  the left. It centers the original ink on two widths of paper and
  requires the model to decode the same digit on both. This recovered
  46 ones with Kraken and 25 with Tesseract.
* A decimal point only one or two pixels across can disappear during
  sampling. The reader checks for a detached mark near the baseline,
  estimates its position from the spacing on both sides, then extends
  its edges upward and sideways at two coverage levels. Both readings
  must agree on the point and retain every digit and its codec mapping.
  Kraken recovered five points and Tesseract recovered ten. For example,
  `31 80` became `31.80`. In `284` → `2.84`, the first digit
  still differs from the reference `3.84`.

All 86 improvements were on receipts. Kraken recovered 51 exact readings
and Tesseract recovered 34. The form and historical readings were
unchanged. No region gained edits. A single worker reproduced every
change and one historical control per model. All 118 checked word boxes
stayed within the source crops.

Kraken still missed 25,519 regions and Tesseract missed 20,299.
The raw scores include reference conflicts. We used these scans for
error analysis, so the gains describe this corpus only.

The two sets of misses overlap on 17,548 regions. Among all current
mismatches, 1,628 Kraken and 1,550 Tesseract readings have an exact
match in at least one of the two cached upstream modes for that model.
Those counts include shared misses. After Unicode decomposition, 161
Kraken and 2,301 Tesseract references contain at least one character
absent from the corresponding model's output alphabet. For the English
Tesseract model, 2,101 of those regions are on historical pages.

## Isolated initials, leading signs and thin dashes

The fast Accelerate build at `729d45b` used the same models, crops, line
mode and beam width of one as `046b7c7`. We checked 2,148 focused
readings first, then ran each model on all 54,234 regions from 636 scans
with 496,768 reference characters.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 136,890 → 136,816 | 27.541% | 28,715 → 28,787 | 47 / 589 / 0 |
| Tesseract | 129,438 → 129,408 | 26.050% | 33,935 → 33,965 | 24 / 612 / 0 |

* Excess paper around an isolated initial can shrink the letter on the
  input grid. A detached full stop anchors the baseline. The tight crop
  and a second crop with a small margin must decode the same capital and
  preserve the stop's codec mapping. A central stem alone gives too
  little evidence to distinguish `1.` from `I.`. Kraken recovered 53
  initials and Tesseract recovered 13.
* A narrow leading sign can merge with the first digit during sampling.
  The reader checks for a complete horizontal stroke above the baseline,
  then resamples its width and the gap at two spacings. Both readings
  must agree on the sign and preserve all following digits and separators.
  The inverse column map restores word coordinates. This recovered 17
  signs with Kraken and one with Tesseract.
* An isolated dash gives no direct measurement of line height. Estimating
  it from the stroke width and checking two margins recovered four
  dashes with Kraken and 16 with Tesseract. Separated parallel strokes
  fail the single-stroke check.

All 104 changes reduced the edit count. Of these, 102 became exact.
On two receipts Kraken recovered the sign but still differed from the
reference. It read `-3.08` against `-3.98` and `-0.01` against `-0.1`.
The latter crop visibly contains `-0.01`. Both differences count in the
raw scores. No historical line changed. A single worker reproduced all
changes and one historical control per model. All 136 checked word
boxes stayed inside their source crops.

Kraken still missed 25,447 regions and Tesseract missed 20,269. We used these
scans to investigate the errors, so this comparison measures changes
on the same corpus.

## Decimal spacing and slashed zeros

The fast Accelerate build at `14c2528` used the same crops, models, line
mode and beam width of one as `60a49ee`. After 1,093 focused readings,
both readers ran on all 54,234 regions and 496,768 reference characters
from 636 scans.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 136,816 → 136,785 | 27.535% | 28,787 → 28,815 | 15 / 621 / 0 |
| Tesseract | 129,408 → 129,313 | 26.031% | 33,965 → 34,059 | 43 / 593 / 0 |

* On receipts, the blank columns beside a small decimal point can look
  like a word break. When the digits align across a detached point, the
  reader samples two narrower gaps while retaining the ink. Both passes
  must preserve every digit, the point and their codec entries. The
  inverse map restores the original column positions. This fixed spacing in
  31 Kraken and 62 Tesseract readings, including `278. 80` → `278.80`.
* In a small slashed zero, the diagonal can merge with the rim on a
  narrow grid. Tesseract now checks for contrast in both halves and
  measures the strength of the whole diagonal. If the first grid fails
  to confirm a digit, it resamples from the original pixels at a wider
  pitch. Two margins must produce the same digit. This recovered 33
  zeros. Nine other zeros changed between incorrect symbols, including
  `Q` → `@`, and still count as errors.

Of 126 improved readings, 122 became exact. Three Kraken amounts and
one Tesseract amount still differ from the references by a digit or a
sign. For example, Tesseract closed the gap in `574 .00` but still read
the first digit of `674.00` as `5`. No region gained edits. The forms
and historical readings stayed unchanged. A single worker reproduced
all 135 changes and one historical control per model. All 167 checked
word boxes stayed within their source crops.

Kraken still missed 25,419 regions and Tesseract missed 20,175. We used these
scans for error analysis, so the results describe this corpus only.

## Offset dots and faint decimal points

After 1,428 focused readings, the fast Accelerate build at `a4f35be`
ran on all 54,234 regions from 636 scans. The crops, models, line mode,
beam width of one and 496,768 reference characters match `8b9e383`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 136,785 → 136,718 | 27.521% | 28,815 → 28,866 | 39 / 597 / 0 |
| Tesseract | 129,313 → 129,303 | 26.029% | 34,059 → 34,069 | 9 / 627 / 0 |

* At low resolution, an offset dot can overlap the stem of an `i`.
  Kraken now checks for a short serif just below the dip in ink coverage.
  It reduces the ink in that row by two different amounts and checks
  that the changed character overlaps the measured dip. Both readings
  must agree on the same codec entry.
* A decimal point can fall below the contrast threshold for the whole
  crop. When the model reads a space between digits, both readers now
  measure the paper above the gap and check for a compact mark near
  the baseline. Two levels of local contrast must yield the same point
  and preserve the codec entries of every digit.

All 77 changed readings improved by one edit. Kraken recovered 49
dotted letters on forms and 18 decimal points on receipts. Tesseract
recovered 10 decimal points. Of these readings, 61 became exact. The
other 16 still contain errors. For example, Kraken changed `18 67` to
`18.67` where the reference is `18.87`. No historical line changed.

No region gained edits. A single worker reproduced every change and
one historical control per model. All 109 checked word boxes stayed
inside their source crops.

Kraken still missed 25,368 regions and Tesseract missed 20,165. These scans guided
development, so the results measure progress on this corpus only.

## Narrow receipt glyphs and omitted decimal points

The fast Accelerate build at `60dbed0` ran 7,421 focused readings,
then both engines read all 54,234 regions on 636 scans. The models,
crops, line mode, beam width of one and 496,768 reference characters
match `bdf729f`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 136,718 → 136,679 | 27.514% | 28,866 → 28,905 | 23 / 613 / 0 |
| Tesseract | 129,303 → 129,234 | 26.015% | 34,069 → 34,137 | 45 / 591 / 0 |

* A narrow letter separated from an amount by a wide gap can look like
  another digit. The reader resamples that glyph at two widths based on
  its height. It accepts a capital only if both readings agree on the
  full line and preserve every preceding codec entry. The original
  coordinates are restored for word boxes. This helped 24 Kraken and
  18 Tesseract readings.
* A faint point sometimes leaves no space in the decoded digits. The
  reader checks local contrast in the widest gap and estimates its
  position from the widths of both digit groups. Two readings must
  restore the same point without changing any digit. Kraken recovered
  10 points and Tesseract recovered 32.
* A narrow flag on a standalone `1` can merge with its shaft during
  pooling. A wider grid separates the strokes. The shape check also
  tests the foot for curvature when the flag meets the crop edge.
  Kraken recovered 5 ones and Tesseract recovered 19.

All 108 changes reduced the edit count on receipts. Of these, 107
became exact. Tesseract read `19,90 S` in place of `19,90 $`, still
different from `19.80 S`. No form or historical reading changed.
A single worker reproduced all changes and one historical control per
engine. All 182 checked word boxes stayed within their source crops.

Kraken still missed 25,329 regions and Tesseract missed 20,097. These scans
guided development, so the results apply to this corpus only.

## Word breaks in small print and quantity fields

The fast Accelerate build at `ffd0e1e` ran 2,208 focused readings.
Then both engines read all 54,234 regions from 636 scans in line mode
with beam width one. The crops, models and 496,768 reference characters
match `e0e2720`. After an interruption, the Kraken run resumed from
17,400 saved readings. Ten checks around the two restart points
reproduced the text, confidence and entropy exactly.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 136,679 → 136,606 | 27.499% | 28,905 → 28,957 | 50 / 586 / 0 |
| Tesseract | 129,234 → 129,192 | 26.007% | 34,137 → 34,165 | 21 / 615 / 0 |

* In small print, enlarging the scan can turn the spaces around narrow
  letters into false word breaks. When the largest gap resembles other
  letter gaps, the reader checks two narrower pitches. Kraken joined
  64 readings, including `inspect ion` → `inspection`.
* In quantities such as `2 PCS`, a wide gap can disappear between
  digits and letters. The reader measures the digit runs, checks the
  height and alignment of the following letter, and expands the gap
  on two grids. The original boundaries map the new word boxes back
  to the scan. Kraken recovered 10 spaces and Tesseract recovered 42.

Both readings must agree on every codec entry. All 116 changes affected
a single space. Of these, 115 reduced the edit count and 80 became exact.
Kraken changed `Attomey s` to `Attomeys`. Both readings have the same
edit distance from `Attorney's`. No region gained edits. Historical lines
stayed unchanged. One worker reproduced every change and one historical
control per engine. All 219 checked word boxes stayed within their crops.

Kraken still missed 25,277 regions and Tesseract missed 20,069. These scans guided
development, so the results measure progress on this corpus only.

## Clipped descenders, faint crossbars and leading digits

The fast Accelerate build at `941841c` ran 9,283 focused readings before
both engines read all 54,234 regions from 636 scans. The models, crops,
496,768 reference characters, line mode and beam width of one match
`95708e5`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 136,606 → 136,584 | 27.495% | 28,957 → 28,972 | 18 / 618 / 0 |
| Tesseract | 129,192 → 129,188 | 26.006% | 34,165 → 34,168 | 4 / 632 / 0 |

* In 8 readings, a descender reached the bottom edge. Adding paper
  below the stroke before scaling resolved the hook in words such
  as `Aqency` → `Agency`.
* In 15 readings, a faint horizontal stroke lay between two curves
  within the predicted letter. Increasing vertical contrast resolved
  the crossbar, including `seoms` → `seems`.
* In 3 numeric fields, the leading digit had a short flag above a
  continuous stem. Two narrower pitches resolved `48.02` → `18.02`.
  In `465,00` → `165,00`, the comma still differed from the reference
  `165.00`.

Each change required agreement on the same single codec substitution
in two distinct views. All 26 changes removed one edit and 18 made the
entire region exact. No region gained edits. Historical lines stayed
unchanged. A single worker reproduced all changes and one historical
control per engine. All 60 checked word boxes stayed within their crops.

Against the saved upstream readings on the same crops, Kraken 7.3
in baseline mode had 149,164 edits and Tesseract 5.5.4 in PSM 13 had
148,843. Both zig-ocr runs had fewer edits overall. The upstream
readers still won on 45 and 7 pages respectively.

Kraken still missed 25,262 regions and Tesseract missed 20,066.
These scans guided development, so the results measure progress
on this corpus only.

## Slashed zeros and wide base serifs

The fast Accelerate build at `9541457` ran 4,323 focused readings, then
read all 54,234 regions on 636 scans with both engines. The models, crops,
line mode, beam width of one and 496,768 reference characters match
`0880c85`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 136,584 → 136,566 | 27.491% | 28,972 → 28,990 | 14 / 622 / 0 |
| Tesseract | 129,188 → 129,119 | 25.992% | 34,168 → 34,235 | 31 / 605 / 0 |

* A slash can merge with a printed zero's rim during resizing.
  The reader checks both sides of the oval and looks for a diagonal
  crossing the center. It gives more weight to ink shared by the two
  sides. Two margins confirmed 42 isolated zeros, including
  Tesseract's `@` → `0`.
* Inside a number, the reader adjusts only the measured digits.
  Two contrast levels must agree on every codec entry. This recovered
  30 zeros in 29 fields, including `5.48` → `5.40` with Kraken and `@.72` → `0.72`
  with Tesseract.
* A wide foot can make a printed one look like a capital I. Measuring
  the shaft above the foot and checking for a left flag recovered
  15 ones at two margins.

The first full run exposed a regression from `2.99` to `2.09` on
`X51007391390`. Averaging the two openings of a nine hid the ink in
the lower opening. Checking each opening independently preserved
`2.99` in the second full run.

All 86 changes were on receipts. They removed 87 edits and brought
85 readings into exact agreement. Tesseract improved `53.88` to
`53.08` against `53.00`. No region gained edits. A single worker
reproduced all changes and one historical control per engine. All 118
checked word boxes stayed within their crops.

Kraken still missed 25,244 regions and Tesseract missed 19,999.
These scans guided development, so the results measure progress
on this corpus only.

## Periods on forms and dots touching stems

The fast Accelerate build at `26089a4` ran 4,720 focused readings and
rechecked 151 earlier Kraken changes. Both engines then read all
54,234 regions on 636 scans with the same models, crops, line mode
and beam width of one as `7f1785c`. The references contain 496,768
characters per engine.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 136,566 → 136,517 | 27.481% | 28,990 → 29,035 | 31 / 605 / 0 |
| Tesseract | 129,119 → 129,092 | 25.986% | 34,235 → 34,262 | 24 / 612 / 0 |

* A form rule can join a period to an initial or short abbreviation.
  After separating the rule, the reader checks for a detached mark
  near the baseline. Two margins must preserve every letter and agree
  on the period. This recovered 28 missing periods and corrected 24
  commas, including Kraken’s `Dr` → `Dr.` and Tesseract’s `P,` → `P.`.
* A dot touching the top of a small crop may occupy just one row.
  Kraken now checks for a brief widening of the stem below a fading
  dot, including when the serif extends beyond the central columns.
  Two contrast levels confirmed 24 readings of `i` at the affected
  position, including `Dlscontinue` → `Discontinue`.

All 76 changes were on forms. They removed 76 edits and made 72
readings exact. For example, Kraken corrected the punctuation in
`Ho,` but still read the first letter of `No.` as `H`. No region gained
edits. One worker reproduced all changes and one historical control
per engine. All 109 checked word boxes stayed within their crops.

Kraken still missed 25,199 regions and Tesseract missed 19,972.
These scans guided development, so the results measure progress
on this corpus only.

## Slashes, minus signs and decimal points in numeric fields

The final fast Accelerate build at `1842506` ran 1,444 focused readings before
both engines read all 54,234 regions on 636 scans. The models, line mode,
beam width of one, crops and 496,768 reference characters match `9b770cb`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 136,517 → 136,493 | 27.476% | 29,035 → 29,059 | 16 / 620 / 0 |
| Tesseract | 129,092 → 129,071 | 25.982% | 34,262 → 34,281 | 19 / 617 / 0 |

* A leading slash can take up the width of a seven. The reader checks
  for a continuous diagonal without a top bar. Two horizontal scales
  agreed on 12 slashes and preserved every following digit, including
  Kraken’s `716` → `/16`.
* Tight crops left too little paper before some minus signs. Restoring
  that margin and measuring the sign separately from the digits recovered
  11 signs, including `10.00` → `-10.00`. The reader maps both the added
  margin and the change in spacing back to the source.
* The reader now measures small decimal points relative to digit height.
  It samples a narrow point at two widths within its own gap and keeps
  the lower edge fixed. This recovered 13 missing points and corrected
  10 comma readings. Tesseract recovered `5.00` from `500` and
  `4.40` from `4,40`.

The first full run introduced a decimal in `13` on page
`Wecklein1894_0016`, region 23. The ink between the digits ended at
the baseline, but the estimated digit advances were 27 and 44 pixels.
The reader now requires comparable advances before inserting a point
from a mark spanning more than two pixels on both axes. The second
full run restored `13`. All other raw readings matched the first run.

Of 46 changes, 45 reduced the edit count and 43 became exact. On
page `83624198`, region 41 shows `/335`. Kraken changed `7335` to `/335`,
which ties against the supplied `335-` reference. No region gained edits.
One worker reproduced the changed readings and one historical control
per engine. All 78 checked word boxes stayed within their crops.

Kraken still missed 25,175 regions and Tesseract missed 19,953.
These scans guided development, so the results measure progress
on this corpus only.

## Narrow numeral strokes and initials beside periods

The fast Accelerate build at `e78f70a` ran 8,516 focused readings before
both engines read all 54,234 regions on 636 scans. The models, crops,
line mode, beam width of one and 496,768 reference characters match
`b54bad1`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 136,493 → 136,485 | 27.475% | 29,059 → 29,067 | 6 / 630 / 0 |
| Tesseract | 129,071 → 129,053 | 25.979% | 34,281 → 34,298 | 15 / 621 / 0 |

* A blurred flag can merge with the upright of a one. The reader checks
  for a persistent vertical stroke and looks for faint crossbars before
  testing two margins. This recovered 16 isolated ones.
* Resampling just the leading digit improved five fields, including
  `4999` → `1999` and `§.20` → `5.20`. A five needs a flat cap and a
  visible opening beside it. The reader consumes the full UTF-8 prefix
  and preserves the following pixels, labels and codec mappings.
* A detached period anchors the baseline of an initial. Kraken recovered
  five initials including `3.` → `J.` and `$.` → `S.`. Two widths must
  produce the same letter and keep the original period mapping.

All 26 changed readings reduced edit distance and 25 became exact.
Tesseract improved `Ix` to `1x` but the reference uses `1X`. No region
gained edits. A single worker reproduced the changed readings and one
historical control per engine. All 58 checked word boxes stayed within
their crops.

Kraken still missed 25,167 regions and Tesseract missed 19,936.
These scans guided development, so the results measure progress
on this corpus only.

## Dotted stems and cap height in small print

The fast Accelerate build at `e66d944` ran 5,106 focused readings and
then processed all 54,234 regions on each engine. All 636 scans, the
496,768 reference characters, crops, weights, line mode and beam
width of one match `4cd4822`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 136,485 → 136,410 | 27.459% | 29,067 → 29,125 | 50 / 586 / 0 |
| Tesseract | 129,053 → 129,049 | 25.978% | 34,298 → 34,302 | 4 / 632 / 0 |

* When each letter occupies a separate run of columns, the reader
  measures the ink below a possible dot across the full stroke.
  Two contrast levels agreed on 59 Kraken changes from `l` to `i`,
  including `Quallty` → `Quality`. A narrow crossbar can resemble a serif,
  so stronger separation requires room for both the serif and stem.
* A continuous upright can also be mistaken for a dotted letter.
  Changing the paper above the line shifts the contrast scanline.
  Tesseract recovered `Florida.` from `Fiorida.` on two distinct inputs.
* A narrow first stem can merge with the next letter during pooling.
  A surplus run and a shorter neighbor on the same baseline prompted
  two wider readings. They recovered six initial letters, including the
  `i` in `increase`, with the following codec mappings unchanged.
* For short labels, a neighboring capital establishes the height and
  baseline of a round letter. This changed 14 readings, including
  `N0.` → `NO.` and `oF` → `OF`. Both vertical margins must yield the
  same capital and preserve any punctuation.

Of 80 changes, 79 reduced the edit count and 62 became exact.
Kraken’s `classitled` → `classitied` tied against `classifIed`. No region
gained edits. A single worker reproduced every changed reading and one
historical control per engine. All 112 checked word boxes stayed inside
their crops.

Across the same regions, the saved Kraken 7.3 baseline readings had
149,164 edits and Tesseract 5.5.4 PSM 13 had 148,843. The new build
had fewer edits overall. It still had more edits on 45 pages against
that Kraken baseline and seven pages against that Tesseract mode.

Kraken still missed 25,109 regions and Tesseract missed 19,932.
These scans guided development, so the results measure progress
on this corpus only.

## Leading decimals and strokes at crop boundaries

The fast Accelerate build at `0590953` ran 10,304 focused readings,
then processed all 54,234 regions per engine across 636 scans.
The crops, 496,768 reference characters, model weights, line mode
and beam width of one match `c93ce24`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 136,410 → 136,393 | 27.456% | 29,125 → 29,142 | 7 / 629 / 0 |
| Tesseract | 129,049 → 129,033 | 25.974% | 34,302 → 34,318 | 9 / 627 / 0 |

* A detached leading point can disappear or occupy a digit position.
  The reader measures it against the following figures and requires
  two distinct model inputs to agree while preserving each digit’s
  codec mapping. This recovered 25 points, including Kraken’s
  `297` → `.97` and Tesseract’s `39` → `.39`.
* A horizontal trim moves the decoded columns relative to the scan.
  Mapping them back lets the reader check the original crossbar in
  `screening` and the low stroke in `Diego`. A thin table rule can hide
  the end of a stroke, so the reader checks for connected ink above
  it. Two margins must agree on the changed letter. The engines
  recovered 5 readings of `g` and 2 of `y`, including the last letter
  in `Laboratory`.
* The crossbar and slashed numeral filters now reconstruct light ink
  by adding coverage to dark paper. Inversion tests compare every
  output pixel with the inverse of its counterpart.

All 33 changed readings became exact. No region gained edits. A single
worker reproduced the changed readings and one historical control
per engine. All 65 checked word boxes stayed inside their crops.

The saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 readings
had 149,164 and 148,843 edits respectively. The new build had fewer edits
overall and more edits on 45 pages against Kraken and 7 against
Tesseract. Kraken still missed 25,092 regions and Tesseract missed 19,916.
These scans guided development, so the results measure progress
on this corpus only.

## Detached receipt codes and capital letters in small print

The fast Accelerate build at `b136bb0` ran 11,653 focused readings,
then processed all 54,234 regions per engine across 636 scans.
The crops, 496,768 reference characters, model weights, line mode
and beam width of one match `c59d171`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 136,393 → 136,334 | 27.444% | 29,142 → 29,199 | 29 / 607 / 0 |
| Tesseract | 129,033 → 129,029 | 25.974% | 34,318 → 34,322 | 3 / 633 / 0 |

* Recurrent context from an amount can bias a separate letter toward
  a digit. With a wide gap and a single tall character, the reader
  runs the isolated character at two widths. It joins each class’s
  scores to the original frames through the space and decodes the
  whole line again. Both passes must agree on the letter and preserve
  the complete prefix mappings and frame boundaries. The 49 changes
  included `10.90 2` → `10.90 Z` and `13.78 8` → `13.78 S`.
* Small capitals can lose a narrow opening or an overhanging arm during
  pooling. The reader checks the source stroke against the decoded
  columns and requires agreement at two wider pitches. It recovered
  11 readings of `F` and 3 of `T`, including `SELP-` → `SELF-`.

All 63 changes reduced the edit count and 61 became exact. Two Kraken
readings still differed by one character. The model read `Fcbruary`
for `February` and `0.90 Z` for `9.90 Z`. No region gained edits.

A single worker reproduced every change and one historical control
per engine. All 144 checked word boxes stayed inside their crops.
For all 49 detached codes, the amount, its confidence and both word
boxes matched the previous build.

The saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 readings
had 149,164 and 148,843 edits respectively. The new build had fewer edits
overall and more edits on 45 pages against Kraken and 7 against
Tesseract. Kraken still missed 25,035 regions and Tesseract missed 19,912.
These scans guided development, so the results measure progress
on this corpus only.

## Numeric fields in mixed text

The fast Accelerate build at `8f5c3a7` ran 5,857 focused readings,
then processed all 54,234 regions per engine across 636 scans.
The crops, 496,768 reference characters, model weights, line mode
and beam width of one match `eb7dda6`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 136,334 → 135,963 | 27.370% | 29,199 → 29,259 | 142 / 494 / 0 |
| Tesseract | 129,029 → 128,991 | 25.966% | 34,322 → 34,340 | 27 / 609 / 0 |

Surrounding letters can lead the model to read zeros and ones as
`O` and `I`. The recognizer uses gaps between
words or the alignment of occupied columns with decoded characters
to locate a numeric field. It reads the field at two horizontal scales.
For standalone amounts it keeps the original margins. For mixed text
it joins the new model scores to the surrounding frames and decodes
the complete line again.

Both passes must predict the same digits and preserve surrounding
codec entries and their timing. Kraken recovered `O.OO` → `0.00` and
kept the initial `I` in `SR I00100000006- Pork`. Tesseract recovered
`TRN: CROO02815` → `TRN: CR0002815`.

Of 219 changed readings, 216 reduced the edit count and 78 became
exact. No region gained edits. Three postal codes were visible beyond
the ends of the supplied references, so reading them correctly left
the scores unchanged. A single worker reproduced every change and
one historical control per engine. All 804 checked word boxes stayed
inside their crops. All 772 boxes in the changed readings retained
their original coordinates.

The saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 readings
had 149,164 and 148,843 edits respectively. The new build had fewer edits
overall and more edits on 40 pages against Kraken and 7 against
Tesseract. Kraken still missed 24,975 regions and Tesseract missed 19,894.
These scans guided development, so the results measure progress
on this corpus only.

## Faint decimal points, slashed zeros and minus signs

The fast Accelerate build at `54c7253` ran 7,551 focused readings
and then all 54,234 regions per engine on 636 scans. It used the
same crops, 496,768 reference characters, weights, line mode and
beam width of one as `ca023c2`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 135,963 → 135,951 | 27.367% | 29,259 → 29,271 | 11 / 625 / 0 |
| Tesseract | 128,991 → 128,958 | 25.959% | 34,340 → 34,373 | 26 / 610 / 0 |

* A blurred rim can split a slashed zero into separate column runs.
  Measuring the fainter outline while checking the rim, diagonal and
  both openings on the original pixels recovered 16 zeros, including
  `@.72` → `0.72`.
* In a wide gap, the edges of adjacent digits can dominate the local
  contrast estimate. Measuring the center separately and requiring
  clear columns on both sides helped recover points such as the one
  in `384` → `3.84`.
* The detector now excludes an existing minus from the digit pitch
  estimate and preserves its codec entry. Across signed and unsigned
  fields, 18 missing points, 3 comma misreadings and 6 extra spaces
  were corrected. Resampling the sign and digits together also
  recovered 2 omitted minus signs, including `210` → `-210`.

The first full run introduced a false point in `9084135`. The final
build requires a clear column beyond the blurred edge of each digit.
A second full run confirmed that this correction affected only that
reading.

All 45 changed readings became exact. No region gained edits.
A single worker reproduced all changes and one historical control
per engine. All 77 checked word boxes stayed within their crops.

The saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 results
had 149,164 and 148,843 edits respectively. The new build had fewer edits
overall and more edits on 40 pages against Kraken and 7 against
Tesseract. The remaining mismatch counts were 24,963 and 19,861.
These scans guided development, so the comparison measures progress
on this corpus only.

## Word boundaries in fixed-pitch text and numeric fields

The fast Accelerate build at `0f6a53c` ran 13,403 focused readings,
then read all 54,234 regions per engine across 636 scans. The crops,
496,768 reference characters, weights, line mode and beam width of
one match `3a259ff`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 135,951 → 135,863 | 27.349% | 29,271 → 29,320 | 66 / 570 / 0 |
| Tesseract | 128,958 → 128,910 | 25.950% | 34,373 → 34,417 | 21 / 615 / 0 |

* Narrow letters can leave a wide gap even when their centers are
  evenly spaced. Checking the pitch and resampling tight lowercase
  joins removed 54 false word breaks, including `Suppl ier` → `Supplier`.
* Measuring decimal spacing separately from a letter prefix lets
  the model retain the prefix and any real space after it. Resampling
  wide decimal cells removed 65 extra spaces in amounts such as
  `RM 110. 00` → `RM 110.00`.
* When two dots follow a gap at least twice as wide as the preceding
  gaps, widening that gap for inference can recover a word boundary.
  This restored 17 spaces, including `TOTAL:` → `TOTAL :`.

Each change required two complete readings to agree. Of 136 improved
readings, 93 became exact. No region gained edits. A single worker
reproduced all changes and one historical control per engine.
All 209 checked word boxes stayed within their crops.

The remaining mismatch counts were 24,914 for Kraken and 19,817 for Tesseract.
The saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 results had
149,164 and 148,843 edits respectively. This build had fewer edits overall
and more edits on 39 pages against Kraken and 7 against Tesseract.
These scans guided development, so the comparison measures progress
on this corpus only.

## Detached leading colons and narrow decimal points

The fast Accelerate build at `0275652` ran 7,558 focused readings,
then read 54,234 regions per engine across all 636 scans. The crops,
weights, 496,768 reference characters, line mode and beam width of
one match `ffbff26`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 135,863 → 135,841 | 27.345% | 29,320 → 29,329 | 14 / 622 / 0 |
| Tesseract | 128,910 → 128,897 | 25.947% | 34,417 → 34,428 | 10 / 626 / 0 |

* The recognizer sometimes emitted a leading space while missing the
  colon before it. When two short bands of ink precede a word gap,
  the model now resamples the dots at two widths and decodes the
  local scores together with the original scores from the space onward.
  This recovered 21 colons, including the one before `1223`. Each
  recovered box overlapped the measured dots and stayed clear of the
  following word. The existing tokens kept their timing and codec entries.
* A small decimal point can have only one clear column between it
  and the adjacent digit. Resampling the point independently preserves
  that separation and all neighboring digit pixels. Two agreeing
  readings recovered 14 points, including `636` → `6.36`.

Of 35 improved readings, 20 became exact. No region gained edits.
A single worker reproduced every change and one historical control
per engine. All 95 checked word boxes stayed within their crops.

The remaining mismatch counts were 24,905 for Kraken and 19,806 for Tesseract.
The saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 results had
149,164 and 148,843 edits respectively. This build had fewer edits overall
and more edits on 39 pages against Kraken and 7 against Tesseract.
These scans guided development, so the comparison measures progress
on this corpus only.

## Underlines, percentage signs and broken minus strokes

The fast Accelerate build at `b4ac276` ran 18,339 focused readings
and then all 54,234 regions per engine on 636 scans. The crops,
496,768 reference characters, weights, line mode and beam width
of one match `c3c2491`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 135,841 → 135,827 | 27.342% | 29,329 → 29,343 | 14 / 622 / 0 |
| Tesseract | 128,897 → 128,891 | 25.946% | 34,428 → 34,434 | 6 / 630 / 0 |

* A thin underline can join a leading point to the digits even if
  paper remains below the rule. Measuring above the rule and
  varying the margins and digit pitch recovered 9 leading points,
  including `00` → `.00`.
* A narrow percent sign can resemble an extra digit. Checking the
  offset of the two loops and the rising stroke before resampling
  the sign recovered 3 percentages, including `38` → `3%` and
  `1008` → `100%`.
* A broken minus can occupy multiple runs of ink. Measuring aligned
  fragments together and resampling the sign separately from its
  gap to the digits recovered 8 minus signs, including
  `~1.20` → `-1.20`.

Each change required agreement on two input grids. All 20 changed
readings became exact. No region gained edits. A single worker
reproduced all changes and one historical control per engine.
All 52 checked word boxes stayed within their crops.

The remaining mismatch counts were 24,891 for Kraken and 19,800 for Tesseract.
The saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 results had
149,164 and 148,843 edits respectively. This build had fewer edits overall
and more edits on 39 pages against Kraken and 7 against Tesseract.
These scans guided development, so the comparison measures progress
on this corpus only.

## Initials and short letter pairs

The fast Accelerate build at `22ed8f1` ran 17,727 focused readings
before the full run of 54,234 regions per engine across 636 scans.
The crops, 496,768 reference characters, weights, line mode and beam
width of one match `69c3974`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 135,827 → 135,778 | 27.332% | 29,343 → 29,382 | 32 / 604 / 0 |
| Tesseract | 128,891 → 128,879 | 25.943% | 34,434 → 34,444 | 9 / 627 / 0 |

* Measuring an initial and its period together recovered 23 exact
  readings. The detector checks the hook of `J`, the open curves of
  `S` and the right crossbar of `G` before changing an ambiguous
  symbol. Both passes must preserve the period's full codec entry.
* Measuring the shared cap line and the neighboring strokes beside
  a round letter recovered 17 exact readings, including `ro` → `TO`
  and `or` → `OF`.
* Checking for a separate bowl or dotted stem before a single decoded
  letter recovered 9 exact readings, including `f` → `of` and
  `n` → `in`. The second letter kept its original codec entry.

Each changed reading required agreement on two distinct grids.
Of 51 changes, 49 became exact. Two changes on page `716552`
still differ from the reference. In region 63, Kraken changed
`N0.` to `NO.`. The scan shows the period and the annotation reads
`NO`, so the edit count fell from two to one. In region
201, Tesseract changed `w.` to `W.`. The reference is empty,
so both readings count as two insertions. No region gained edits.
A single worker reproduced every change and one historical control
per engine. All 83 checked word boxes stayed inside their crops.

The remaining mismatch counts were 24,852 for Kraken and 19,790 for Tesseract.
The saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 results had
149,164 and 148,843 edits respectively. This build had fewer edits overall
and more edits on 39 pages against Kraken and 7 against Tesseract.
These scans guided development, so the comparison measures progress
on this corpus only.

## Letter codes after amounts and narrow dotted stems

The fast Accelerate build at `9002513` ran 8,159 focused readings
before processing all 54,234 regions per engine across 636 scans.
The inputs, 496,768 reference characters, weights, line mode and beam
width of one match `389c426`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 135,778 → 135,755 | 27.328% | 29,382 → 29,399 | 15 / 621 / 0 |
| Tesseract | 128,879 → 128,853 | 25.938% | 34,444 → 34,462 | 12 / 624 / 0 |

* A decimal amount can run straight into a pair of letters. Using the
  second capital to measure both letters and restarting the recurrent
  context at the boundary changed 25 readings. Of these, 19 became
  exact, including `9.155R` → `9.15SR` and `0.482R` → `0.48ZR`.
* The detached code reader now measures the complete final codec entry
  even when it spans multiple UTF-8 bytes. A narrow curved letter can
  also need more vertical space when read alone. These changes recovered
  14 exact readings from 16 changes, including `7.20 §` → `7.20 S`.
  Both code paths retain the amount's original token mappings and frames.
* Joined letters can leave a single narrow stroke beneath a dot.
  Checking the entire gap for a continuous stroke before varying
  contrast changed 11 readings. Of these, 2 became exact,
  including `Prlze` → `Prize` and `ralsed` → `raised`.

Of 52 changes, 35 became exact, 14 improved partially and 3 kept the
same edit count. No region gained edits. A single worker reproduced
all changes and one historical control per engine. All 110 checked
word boxes stayed within their crops.

The remaining mismatch counts were 24,835 for Kraken and 19,772 for Tesseract.
The saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 results had
149,164 and 148,843 edits respectively. This build had fewer edits overall
and more edits on 39 pages against Kraken and 7 against Tesseract.
These scans guided development, so the comparison measures progress
on this corpus only.

## Decimal points on tightly cropped and faint receipts

The fast Accelerate build at `050e48c` ran 5,669 focused readings
before processing all 54,234 regions per engine across 636 scans.
The inputs, 496,768 reference characters, weights, line mode and beam
width of one match `8e554dd`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 135,755 → 135,747 | 27.326% | 29,399 → 29,406 | 6 / 630 / 0 |
| Tesseract | 128,853 → 128,823 | 25.932% | 34,462 → 34,492 | 22 / 614 / 0 |

* A compact mark near the baseline can occupy too few columns to
  distinguish it from a comma. The reader checks the mark for a tail,
  then resamples its columns at two widths. If the readings disagree
  or fail validation, it checks both widths again with extra paper
  above and below the field. The model must preserve the digits, sign
  and any trailing code. All 23 corrected comma readings became
  exact, including `-0,02` → `-0.02` and `9,14SR` → `9.14SR`.
* Faint ink between digits can be weaker than the blurred edges of
  those digits. Measuring and enhancing only the connected core of
  the mark recovered 13 points read as spaces and 2 omitted points.
  Kraken recovered the point in `85 80` but still read `85.80` for
  `26.20`. Tesseract read the same crop correctly.

All 38 changes were on receipts. Of these, 37 became exact and
1 improved partially. No region gained edits. A single worker
reproduced all changes and one historical control per engine.
All 73 checked word boxes stayed within their crops.

The remaining mismatch counts were 24,828 for Kraken and 19,742 for Tesseract.
The saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 results had
149,164 and 148,843 edits respectively. This build had fewer edits overall
and more edits on 39 pages against Kraken and 7 against Tesseract.
These scans guided development, so the comparison measures progress
on this corpus only.

## Short and faint minus signs

The fast Accelerate build at `44f09b2` ran 7,601 focused readings
before processing all 54,234 regions per engine across 636 scans.
The inputs, 496,768 reference characters, weights, line mode and beam
width of one match `b4f6ddb`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 135,747 → 135,730 | 27.323% | 29,406 → 29,423 | 13 / 623 / 0 |
| Tesseract | 128,823 → 128,819 | 25.931% | 34,492 → 34,496 | 4 / 632 / 0 |

A faint minus can disappear at the contrast threshold of the digits.
A short one can have a nearly square bounding box even when most of
its ink lies on a horizontal line. The reader measures local contrast
before the first digit and compares horizontal and vertical ink spread.
It checks two stroke widths while keeping the digit pixels intact.
Both readings must agree and preserve the original digit mappings.

All 21 changes became exact. Kraken recovered 17 omitted signs,
including `10.00` → `-10.00`. Tesseract recovered two omitted signs
and two read as tildes, including `~2.66` → `-2.66`. No region gained
edits. A single worker reproduced all changes and one historical
control per engine. All 53 checked word boxes stayed inside their crops.

The remaining mismatch counts were 24,811 for Kraken and 19,738 for Tesseract.
The saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 results had
149,164 and 148,843 edits respectively. This build had fewer edits overall
and more edits on 39 pages against Kraken and 7 against Tesseract.
These scans guided development, so the comparison measures progress
on this corpus only.

### Cumulative comparison with `14c2528`

Matching by corpus, page, region index, crop dimensions and reference
length gave 54,234 pairs per engine. Partial improvements count regions
that still contain errors but need fewer character edits.

| Model | Mismatches | Newly exact | Partially improved | Regions with more edits | Better / equal / worse pages |
|---|---:|---:|---:|---:|---:|
| Kraken | 25,419 → 24,811 | 608 | 254 | 0 | 358 / 278 / 0 |
| Tesseract | 20,175 → 19,738 | 437 | 39 | 0 | 224 / 412 / 0 |

On 2,128 receipt regions both readers returned the same text and
differed from an uppercase reference only in case. Those differences
still contribute 11,988 edits per engine. For example, region 14 on
`X51005675103` shows `Cashier` and region 22 on `X51006414592` shows
`Amount`. The references read `CASHIER` and `AMOUNT`. Agreement between
the readers alone cannot establish which case appears in a crop.

## Isolated printed symbols

The fast Accelerate build at `8d20e9c` ran 8,528 focused readings
before processing all 54,234 regions per engine across 636 scans.
The crops, 496,768 reference characters, line models, line mode and
beam width of one match `6151b37`. This build adds a shared
[symbol classifier](../models/training/README.md#isolated-print-symbols)
trained on synthetic scans. It measures the ink in the original crop
when the line model has only one uncertain character.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 135,730 → 135,597 | 27.296% | 29,423 → 29,556 | 84 / 552 / 0 |
| Tesseract | 128,819 → 128,809 | 25.929% | 34,496 → 34,506 | 9 / 627 / 0 |

Of 145 changed readings, 143 became exact. The largest groups were
74 ampersands, 28 number signs, 16 asterisks and 15 percent signs.
Two crops had empty references. Kraken changed `α` to `&` and `*`
respectively, with one insertion still counted in each crop. No
region gained edits. Among the 42 uppercase `S` references, Kraken still
read 13 as `$` and Tesseract read two as `$`. Neither added new
errors of this kind.
A single worker reproduced every change and one historical control
per engine. All 177 checked word boxes stayed within their crops.

The remaining mismatch counts were 24,678 for Kraken and 19,728 for Tesseract.
The saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 results had
149,164 and 148,843 edits respectively. The combined reader had fewer edits
overall and more edits on 39 pages against Kraken and 7 against
Tesseract. These scans guided development, so the comparison measures
progress on this corpus only.

## Narrow punctuation in isolated crops

The fast Accelerate build at `56ee80d` ran 11,421 focused readings
before processing all 54,234 regions per engine across 636 scans.
The inputs, 496,768 reference characters, line models, line mode and
beam width of one match `d6f57e0`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 135,597 → 135,560 | 27.288% | 29,556 → 29,593 | 17 / 619 / 0 |
| Tesseract | 128,809 → 128,797 | 25.927% | 34,506 → 34,518 | 11 / 625 / 0 |

A tight square normalization can turn a narrow mark into a solid
block. The [punctuation classifier](../models/training/README.md#narrow-punctuation)
keeps paper along the shorter axis. Both crop thresholds must agree,
and the original ink must support the predicted stroke layout.

All 49 changes became exact, including 35 colons, 10 dashes and
4 forward slashes. No region gained edits. A single worker
reproduced all changes and one historical control per engine.
All 81 checked word boxes stayed inside their crops.

The remaining mismatch counts were 24,641 for Kraken and 19,716 for Tesseract.
The saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 results had
149,164 and 148,843 edits respectively. The combined reader had fewer edits
overall and more edits on 39 pages against Kraken and 7 against
Tesseract. These scans guided development, so the comparison measures
progress on this corpus only.

### Cumulative comparison through `56ee80d`

With `14c2528` as the starting point, all 54,234 region keys matched
per engine. No region or page gained edits. The table counts partial
improvements only when a mismatch remained after the change.

| Model | Mismatches | Newly exact | Partially improved | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 25,419 → 24,641 | 778 | 254 | 392 / 244 / 0 |
| Tesseract | 20,175 → 19,716 | 459 | 39 | 236 / 400 / 0 |

Of the pages with more edits than the corresponding native engine,
13 of 39 for Kraken and none of seven for Tesseract reached parity
or better when comparing lowercase text. That diagnostic leaves all
raw scores unchanged.

## Isolated digits and numeric fields

The fast Accelerate build at `c3d767b` ran 13,254 focused readings
and then read all 54,234 regions per engine across 636 scans. The
line models, beam width of one, source crops and 496,768 reference
characters match `5ae166a`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 135,560 → 135,528 | 27.282% | 29,593 → 29,617 | 26 / 610 / 0 |
| Tesseract | 128,797 → 128,742 | 25.916% | 34,518 → 34,565 | 42 / 594 / 0 |

An isolated digit lacks the neighboring strokes a line model uses to
infer scale and baseline. In longer numbers a faint stroke can cause
a substitution even when the line model locates the glyph correctly.
The [digit classifiers](../models/training/README.md#isolated-digits-and-numeric-fields)
read ink from the original image. In a numeric field, each token must
align with a separate group of occupied columns. A sign or decimal
separator keeps its original label and position.

The reader changed 19 isolated digits and one token in each of
68 longer readings. Of these 87 changes, 71 matched the reference
exactly and 16 still contained other errors. No region gained edits.
A single worker reproduced all changes and one historical control
per engine. All 119 checked word boxes stayed inside their crops.

The remaining mismatch counts were 24,617 for Kraken and 19,669 for Tesseract.
Against saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 readings,
the combined reader made 13,636 and 20,101 fewer edits overall. It still made
more edits on 38 pages against Kraken and 7 against Tesseract.
These scans guided development. The comparison measures progress
on this corpus only.

### Cumulative comparison through `c3d767b`

All 54,234 region keys per engine matched the run at `14c2528`.
No region gained edits. Partial improvements count only regions
that still differ from the reference.

| Model | Mismatches | Newly exact | Partially improved | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 25,419 → 24,617 | 802 | 262 | 398 / 238 / 0 |
| Tesseract | 20,175 → 19,669 | 506 | 47 | 257 / 379 / 0 |

## Letter substitutions in printed words

The fast Accelerate build at `df12056` ran 4,534 focused readings
and then read all 54,234 regions per engine across 636 scans. The
line models, beam width of one, source crops and 496,768 reference
characters match `0986503`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 135,528 → 135,516 | 27.280% | 29,617 → 29,625 | 11 / 625 / 0 |
| Tesseract | 128,742 → 128,740 | 25.916% | 34,565 → 34,567 | 2 / 634 / 0 |

Tight normalization can erase the difference between a capital and
a lowercase letter or hide a missing descender. The [letter classifier](../models/training/README.md#letters-in-printed-words)
checks the source pixels at two thresholds. The word reader compares
the proposed letter with neighboring stems and the baseline. It keeps
the original token if the bottom edge cuts through the letter, as
happened with the `j` in `Project`.

Of 15 substitutions, 10 produced exact matches and 4 removed
one error each from readings that still differed from the reference.
Kraken read `Amount` in place of `Amouns`. The image shows `Amount`
and the reference says `AMOUNT`, leaving the raw edit count unchanged.
No region gained edits and no change affected capitalization alone.
A single worker reproduced all changes and one historical control
per engine. All 47 checked word boxes stayed inside their crops.

The remaining mismatch counts were 24,609 for Kraken and 19,667 for Tesseract.
Against saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 readings,
the combined reader made 13,648 and 20,103 fewer edits overall. It still made
more edits on 38 pages against Kraken and 7 against Tesseract.
These scans guided development. The comparison measures progress
on this corpus only.

### Cumulative comparison through `df12056`

All 54,234 region keys per engine matched the run at `14c2528`.
No region gained edits. Partial improvements count only regions
that still differ from the reference.

| Model | Mismatches | Newly exact | Partially improved | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 25,419 → 24,609 | 810 | 266 | 400 / 236 / 0 |
| Tesseract | 20,175 → 19,667 | 508 | 47 | 257 / 379 / 0 |

## Symbols within printed lines

The fast Accelerate build at `7878cea` ran 5,361 focused readings
and then read all 54,234 regions per engine across 636 scans. The
line models, beam width of one, source crops and 496,768 reference
characters match `0c667fd`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 135,516 → 135,197 | 27.215% | 29,625 → 29,765 | 133 / 503 / 0 |
| Tesseract | 128,740 → 128,703 | 25.908% | 34,567 → 34,582 | 25 / 611 / 0 |

Line models sometimes read a printed symbol as a letter or digit.
The [symbol classifiers](../models/training/README.md#symbols-embedded-in-a-line)
check the original pixels on either side of each gap between glyphs.
Both classifiers must agree on two views. The reader checks the source
height and position as well. A rule below the baseline can resemble
a dash once cropped, and the edge of a bracket can resemble a colon.

The reader changed 301 readings. Of those, 155 matched exactly, 143
improved partially and 3 kept the same edit count after a change to
a leading slash. No region gained edits. The 31 readings with multiple
substitutions include a run of five stars read as `KKAKK` by Tesseract.
The 359 individual substitutions include 141 asterisks, 46 number signs,
47 at signs and 39 ampersands.

The first full run exposed a form rule crossing a digit in a sideways
identifier. It made the `5` in `8805/7519` resemble a dollar sign.
The reader now checks for a stroke that spans the crop and requires
currency at an amount boundary. The revised build preserved the
original reading. The extra slash remains an error.

The focused set includes sideways identifiers. The final full run
found 0 changes outside that set.
A single worker reproduced all changes and one historical control
per engine. All 766 checked word boxes stayed inside their crops.

The remaining mismatch counts were 24,469 for Kraken and 19,652 for Tesseract.
Against saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 readings,
the combined reader made 13,967 and 20,140 fewer edits overall. It still made
more edits on 30 pages against Kraken and 7 against Tesseract.
These scans guided development. The comparison measures progress
on this corpus only.

### Cumulative comparison through `7878cea`

All 54,234 region keys per engine matched the run at `14c2528`.
No region gained edits. Partial improvements count only regions
that still differ from the reference.

| Model | Mismatches | Newly exact | Partially improved | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 25,419 → 24,469 | 950 | 395 | 453 / 183 / 0 |
| Tesseract | 20,175 → 19,652 | 523 | 60 | 270 / 366 / 0 |

## Minus signs at the start of a number

The fast Accelerate build at `959002b` ran 2,701 focused readings
and then read all 54,234 regions per engine across 636 scans. The
line models, beam width of one, source crops and 496,768 reference
characters match `7878cea`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 135,197 → 135,183 | 27.213% | 29,765 → 29,777 | 6 / 630 / 0 |
| Tesseract | 128,703 → 128,700 | 25.907% | 34,582 → 34,585 | 3 / 633 / 0 |

A line model can give every digit high confidence while the leading
bar falls entirely into blank frames. A narrow crop can also cut off
the blank margin to its left. The reader now checks for a separate
horizontal stroke at mid-height and aligns the rest of the number
with its original ink. The same two classifiers used for embedded
marks must identify the bar as a minus sign.

Of 17 changes, 14 recovered a missing sign. The other 3
replaced a token that already occupied the sign's position. All digits
after the sign kept their original labels and frame positions.
15 readings became exact and 2 still had other errors.
No region gained edits.

A single worker reproduced all changes and one historical control
per engine. All 49 checked word boxes stayed inside their crops.

A separate check rendered ten strings in six fonts at four sizes
with dark and light ink, for 480 samples per engine. Kraken exact
matches rose from 259 to 271 and Tesseract stayed at 470. Both
readers preserved every output on the 288 controls per engine,
including unsigned numbers and the prefixes `+`, `~`, `=` and `_`.
These samples are excluded from the scan totals.

The remaining mismatch counts were 24,457 for Kraken and 19,649 for Tesseract.
Against saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 readings,
the combined reader made 13,981 and 20,143 fewer edits overall. It still made
more edits on 30 pages against Kraken and 7 against Tesseract.
These scans guided development. The comparison measures progress
on this corpus only.

### Cumulative comparison through `959002b`

All 54,234 region keys per engine matched the run at `14c2528`.
No region gained edits. Partial improvements count only regions
that still differ from the reference.

| Model | Mismatches | Newly exact | Partially improved | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 25,419 → 24,457 | 962 | 397 | 453 / 183 / 0 |
| Tesseract | 20,175 → 19,649 | 526 | 60 | 270 / 366 / 0 |

## Numeric punctuation and trimmed lines

The fast Accelerate build at `451952f` ran 4,648 focused readings
and then read all 54,234 regions per engine across 636 scans. The
line models, beam width of one, source crops and 496,768 reference
characters match `959002b`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 135,183 → 135,171 | 27.210% | 29,777 → 29,786 | 8 / 628 / 0 |
| Tesseract | 128,700 → 128,625 | 25.892% | 34,585 → 34,629 | 58 / 578 / 0 |

A tightly cropped period can look like the head of a comma. The
[stop classifier](../models/training/README.md#periods-and-commas-in-numbers)
uses the neighboring digits to keep the mark at its original height
above or below the baseline. A point requires visible room below the
baseline. A comma needs a descending tail. The reader can also recover
a missed point from a separate ink run in unoccupied frames.

Tesseract sometimes trims the horizontal margins before inference.
Earlier builds skipped all glyph checks on such lines. The reader
now checks the original pixels from the retained columns when the
page box maps exactly to the scan. It skips ambiguous mappings.

All 82 changed readings improved. 53 became exact, and 29 still
had other errors. Changes included 19 inserted points and 26 substitutions
between commas and periods. No region gained edits.

A single worker reproduced all changes and one historical control
per engine. All 139 checked word boxes stayed inside their crops.

A separate check rendered 12 strings in six fonts, four sizes and
both polarities. These included `1,23`, `1.23`, `4.500,00`, `4,500.00`
and unsigned controls. Of 576 readings per engine, Kraken retained
444 exact matches and Tesseract rose from 548 to 560. All 12 changes
recovered the point in `.08`. These samples are excluded from the
scan totals.

The remaining mismatch counts were 24,448 for Kraken and 19,605 for Tesseract.
Against saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 readings,
the combined reader made 13,993 and 20,218 fewer edits overall. It still made
more edits on 30 pages against Kraken and 7 against Tesseract.
These scans guided development. The comparison measures progress
on this corpus only.

### Cumulative comparison through `451952f`

All 54,234 region keys per engine matched the run at `14c2528`.
No region gained edits. Partial improvements count only regions
that still differ from the reference.

| Model | Mismatches | Newly exact | Partially improved | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 25,419 → 24,448 | 971 | 400 | 454 / 182 / 0 |
| Tesseract | 20,175 → 19,605 | 570 | 85 | 290 / 346 / 0 |

## Leading labels in line padding

The fast Accelerate build at `1564c55` ran 4,556 focused readings
and then read all 54,234 regions per engine across 636 scans. The
line models, beam width of one, source crops and 496,768 reference
characters match `451952f`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 135,171 → 135,099 | 27.196% | 29,786 → 29,819 | 50 / 586 / 0 |
| Tesseract | 128,625 → 128,624 | 25.892% | 34,629 → 34,630 | 1 / 635 / 0 |

A recurrent model can emit its first label at frame zero, entirely
inside the left padding. Requiring its peak to overlap ink prevented
the reader from checking even the later symbols. The reader now
accepts the first ink run in this case only if it ends before the
next peak. Every other glyph still needs independent alignment.
This recovered readings such as `B&W` and `31,000`. The original
frame indices and multi-ID codec mappings stay intact.

The numeric reader now checks the leading sign after aligning a
decimal point. A unit test covers a misread sign and a missing point
in the same field, each encoded with two IDs.

Of 63 changes, 34 became exact, 27 improved partially and 2
kept the same edit count. No region gained edits. On two receipts
the recovered `&` and `#` are visible in the scans. The references
end before the ampersand or use different capitalization. Both
regions still count as mismatches.

A single worker reproduced all changes and one historical control
per engine. All 152 checked word boxes stayed inside their crops.

Two additional rendering suites covered numbers, punctuation and
short words in six fonts, four sizes and both polarities. All 1,536
outputs per engine matched the previous build, including its errors.
These examples are excluded from the scan totals.

The remaining mismatch counts were 24,415 for Kraken and 19,604 for Tesseract.
Against saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 readings,
the combined reader made 14,065 and 20,219 fewer edits overall. It still made
more edits on 28 pages against Kraken and 7 against Tesseract.
These scans guided development. The comparison measures progress
on this corpus only.

### Cumulative comparison through `1564c55`

All 54,234 region keys per engine matched the run at `14c2528`.
No region gained edits. Partial improvements count only regions
that still differ from the reference.

| Model | Mismatches | Newly exact | Partially improved | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 25,419 → 24,415 | 1,004 | 427 | 458 / 178 / 0 |
| Tesseract | 20,175 → 19,604 | 571 | 84 | 290 / 346 / 0 |

## Blurred dots above printed stems

The fast Accelerate build at `ad72526` ran 3,605 focused readings
and then read all 54,234 regions per engine across 636 scans. The
line models, beam width of one, source crops and 496,768 reference
characters match `1564c55`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 135,099 → 135,068 | 27.189% | 29,819 → 29,836 | 18 / 618 / 0 |
| Tesseract | 128,624 → 128,624 | 25.892% | 34,630 → 34,630 | 0 / 636 / 0 |

On small text the gap above a stem can remain darker than the
midpoint between ink and paper. The Kraken reader measures the
drop in ink across the stroke and checks that the shaft recovers
for three rows. It rejects a widening cap or a crossing stroke.
Two different amounts of separation must produce the same single
change from `l` or `I` to `i`. Both predictions must place that
letter on the changed columns. Without the position check, the
dot in `Single` can affect the prediction of the later `l`.

Of 32 changes, 17 became exact, 14 improved partially and 1
kept the same edit count. No region gained edits. The receipt
reading `BarWangRice` gained the visible `i`, but spacing and case
still differ from the reference. The Tesseract path was unchanged.

A single worker reproduced all changes and one historical control
per engine. All 65 checked word boxes stayed inside their crops.

A separate check rendered 30 strings including `Filter`, `Single`,
`ill` and `Ivy` in six fonts, four sizes and both polarities. All
1,440 Kraken readings matched the previous build, including its
errors. These examples are excluded from the scan totals.

The remaining mismatch counts were 24,398 for Kraken and 19,604 for Tesseract.
Against saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 readings,
the combined reader made 14,096 and 20,219 fewer edits overall. It still made
more edits on 28 pages against Kraken and 7 against Tesseract.
These scans guided development. The comparison measures progress
on this corpus only.

### Cumulative comparison through `ad72526`

All 54,234 region keys per engine matched the run at `14c2528`.
No region gained edits. Partial improvements count only regions
that still differ from the reference.

| Model | Mismatches | Newly exact | Partially improved | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 25,419 → 24,398 | 1,021 | 441 | 459 / 177 / 0 |
| Tesseract | 20,175 → 19,604 | 571 | 84 | 290 / 346 / 0 |

## Per-character confidence and repeated asterisks

The fast Accelerate build at `80d149c` ran 3,942 focused readings
and then read all 54,234 regions per engine across 636 scans. The
line models, beam width of one, source crops and 496,768 reference
characters match `ad72526`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 135,068 → 134,940 | 27.164% | 29,836 → 29,871 | 61 / 575 / 0 |
| Tesseract | 128,624 → 128,583 | 25.884% | 34,630 → 34,643 | 21 / 615 / 0 |

A rounded average can hide an uncertain character. For example,
four certain tokens and one at 98% give a displayed confidence of
100%. The word, number and symbol checks now use the individual
peak probabilities to decide whether to inspect the line. The
reader also recognizes ampersands between periods in initialisms.

The models sometimes emit one label for several printed asterisks
or split one star into multiple labels. The reader counts distinct
ink runs at each edge and checks them with two classifiers at two
contrast thresholds. It keeps spaces and the interior tokens on
their original frames. When the count changes, every new mark needs
a distinct frame inside the group. Performing this check last
preserves independent corrections at the other edge.

Of 103 changes, 48 became exact and 55 improved partially.
No region gained edits. Both builds also reproduced the 2 changes
outside the focused sample in a separate run.

A single worker reproduced all changes and one historical control
per engine. All 406 checked word boxes stayed inside their crops.

A separate check rendered 30 strings including `***?`, `2.50***`,
`X NOTE X` and `A.8.B.` in six fonts, four sizes and both polarities.
Across 1,440 examples per model, exact readings rose from 716 to 792
for Kraken and from 1012 to 1058 for Tesseract. No example gained
edits. These examples are excluded from the scan totals.

The remaining mismatch counts were 24,363 for Kraken and 19,591 for Tesseract.
Against saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 readings,
the combined reader made 14,224 and 20,260 fewer edits overall. It still made
more edits on 28 pages against Kraken and 7 against Tesseract.
These scans guided development. The comparison measures progress
on this corpus only.

### Cumulative comparison through `80d149c`

All 54,234 region keys per engine matched the run at `14c2528`.
No region gained edits. Partial improvements count only regions
that still differ from the reference.

| Model | Mismatches | Newly exact | Partially improved | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 25,419 → 24,363 | 1,056 | 482 | 465 / 171 / 0 |
| Tesseract | 20,175 → 19,591 | 584 | 94 | 297 / 339 / 0 |

## Quantities and prefixed amounts

The fast Accelerate build at `2e7c9ac` ran 6,691 focused readings
and then read all 54,234 regions per engine across 636 scans. The
line models, beam width of one, source crops and 496,768 reference
characters match `80d149c`.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 134,940 → 134,905 | 27.157% | 29,871 → 29,876 | 13 / 623 / 0 |
| Tesseract | 128,583 → 128,569 | 25.881% | 34,643 → 34,653 | 14 / 622 / 0 |

The line model can read a quantity as a letter and keep reading
letters after a prefix. The reader aligns the quantity, operator
and numeric field separately on the original frame grid. It checks
the vertical position of the decimal mark and the digit heights.
The numeric classifier must also confirm an existing digit.

For a decimal with an ambiguous character, the reader resets the
recurrent context at the start of the amount. Both margin settings
must give the same digits and preserve the separator and all known
digits for that reading to count as evidence. Each revision needs
agreement from the numeric classifier. For an uncertain peak the
digit classifier can supply independent confirmation. The operator,
prefix, spaces and already decoded digits stay unchanged.

A capital just before a period may belong to an abbreviation.
For a possible single whole digit after a letter prefix, the reader
checks a matching printed digit in the fraction. The width, height
and ink at the center distinguish an open counter from a slashed
zero. A matching copy of the original letter inside the prefix
leaves the boundary ambiguous and prevents a correction.

Of 40 changes, 15 became exact and 25 improved partially.
No region gained edits.

A single worker reproduced all changes and one historical control
per engine. All 116 checked word boxes stayed inside their crops.

An early test changed four Tesseract readings of `ISO.01` to use
a zero in the abbreviation. Two italic readings of `BOO.01` exposed
a second ambiguity. The final check rendered 50 strings,
including `ISO.01`, `IIX 345`, `1 × 34` and `RM0.00`, in six fonts,
four sizes and both polarities. Across 2,400 examples per model,
exact readings rose from 1051 to 1136 for Kraken and from
1778 to 1862 for Tesseract. No example gained edits. These examples
are excluded from the scan totals.

The remaining mismatch counts were 24,358 for Kraken and 19,581 for Tesseract.
Against saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 readings,
the combined reader made 14,259 and 20,274 fewer edits overall. It still made
more edits on 28 pages against Kraken and 7 against Tesseract.
These scans guided development. The comparison measures progress
on this corpus only.

### Cumulative comparison through `2e7c9ac`

All 54,234 region keys per engine matched the run at `14c2528`.
No region gained edits. Partial improvements count only regions
that still differ from the reference.

| Model | Mismatches | Newly exact | Partially improved | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 25,419 → 24,358 | 1,061 | 501 | 466 / 170 / 0 |
| Tesseract | 20,175 → 19,581 | 594 | 98 | 301 / 335 / 0 |

## Isolated checkboxes, raised apostrophes and enclosed letters

The fast Accelerate build at `0925252` read all 54,234 regions per
model across 636 scans. The input crops, text models, beam width of
one and 496,768 reference characters match `2e7c9ac`. The comparison
includes intervening changes to the main branch.

| Model | Edits | New CER | Exact regions | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 134,905 → 134,869 | 27.149% | 29,876 → 29,894 | 28 / 608 / 0 |
| Tesseract | 128,569 → 128,471 | 25.861% | 34,653 → 34,736 | 18 / 618 / 0 |

The English Tesseract alphabet lacks both checkbox symbols. A
classifier reads the frame and the ink inside it, with its own
confidence and word rectangle. Requiring an outline that spans every
column prevents a small pair of digits from looking like a frame.

For a detached apostrophe, the reader checks the height above the
baseline, the adjacent characters and the vacant frame between them.
An early full pass mistook a faint arm of the T in `True` for an
apostrophe. Following the ink at lower contrast now detects that
connection even when the other neighbor is shorter. Kraken still
reads `Trne` on this crop.

A separate Tesseract run measured the effect of rounding intensities
on anisotropic enlargement. Two raw readings changed. The correction
recovered `RECEIVED` but a wider grid changed `Philip` to `Philiv`.
Both grids place the last token on a glyph with a closed loop. Checking
for a path from the light interior to the rim now preserves the
original reading. The final run recovered both words.

Of 120 changed readings, 101 became exact and 15 improved partially.
Three changed from `o` to `☐` against empty references. One gained a
straight apostrophe where the reference has a curly one. All four
still count as mismatches. No region gained edits. Single-worker
replay of the changes and three controls reproduced 123 readings.
All 217 checked word rectangles stayed inside their crops.

The final focused check covered 1,795 readings. A separate synthetic
comparison against `f7ce6bf` used 38 text samples in six fonts,
empty and marked boxes with six stroke widths, four heights and both
polarities. Across 1,920 readings per model, exact matches rose from
1,199 to 1,317 for Kraken and from 1,622 to 1,718 for Tesseract. None
gained edits. These examples are excluded from scan totals.

After the LSTM and integer kernel changes, `8f1db83` reproduced the
text, confidence and entropy of all 1,795 focused readings. These
included every changed reading. The synthetic outputs also matched.

| Model | Remaining mismatches | Case only | Empty reference | Other |
|---|---:|---:|---:|---:|
| Kraken | 24,340 | 2,968 | 960 | 20,412 |
| Tesseract | 19,498 | 4,530 | 962 | 14,006 |

Case-only differences include both recognition errors and annotation
conventions. For example, the first crop on receipt `X00016469670`
shows lowercase letters. Both readers preserved the printed case,
while the reference uses capitals. All scores retain the original
case and include insertions against empty references.

Against saved Kraken 7.3 baseline and Tesseract 5.5.4 PSM 13 readings,
the reader made 14,295 and 20,372 fewer edits overall. It still made
more edits on 26 pages against Kraken and 7 against Tesseract.
These scans guided development. The results measure this corpus only.

### Cumulative comparison through `0925252`

All 54,234 region keys per engine matched `14c2528`. No region
gained edits. Partial improvements count only readings that still
differ from the reference.

| Model | Mismatches | Newly exact | Partially improved | Better / equal / worse pages |
|---|---:|---:|---:|---:|
| Kraken | 25,419 → 24,340 | 1,079 | 516 | 470 / 166 / 0 |
| Tesseract | 20,175 → 19,498 | 677 | 98 | 313 / 323 / 0 |
