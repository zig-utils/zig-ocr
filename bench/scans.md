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

Compare [bf73959](https://github.com/zig-utils/zig-ocr/tree/bf73959) with
[137e531](https://github.com/zig-utils/zig-ocr/tree/137e531). Kraken uses
the [modern print model](../models/modern-print.md) from each revision.
Tesseract uses the same English weights in both runs. All results use greedy
decoding. These are regression measurements on known corpora.

| Set | Pages | Regions | Kraken CER before → after | Tesseract CER before → after |
| --- | ---: | ---: | ---: | ---: |
| FUNSD development | 149 | 22,512 | 25.15% → 18.46% | 11.95% → 10.09% |
| FUNSD test | 50 | 8,973 | 26.06% → 19.94% | 14.37% → 11.82% |
| SROIE test | 361 | 19,385 | 45.97% → 42.78% | 40.13% → 37.48% |
| GT4HistComment | 76 | 3,364 | 33.67% → 33.35% | 33.99% → 32.71% |
| Excluding development | 487 | 31,722 | 39.35% → 36.84% | 35.01% → 32.86% |
| All | 636 | 54,234 | 36.17% → 32.72% | 29.85% → 27.76% |

Across 496,768 reference characters, Kraken's edits fell from
179,660 to 162,548 and Tesseract's fell from 148,281 to 137,902.
The table counts pages by the change in raw edits and regions by exact
agreement with the complete transcription.

| Model | Fewer edits | Same | More edits | Exact regions before → after |
| --- | ---: | ---: | ---: | ---: |
| Kraken | 579 | 8 | 49 | 20,861 → 25,009 |
| Tesseract | 559 | 19 | 58 | 28,676 → 31,098 |

Outside development (385,524 reference characters), exact matches rose
from 10,729 to 12,292 for Kraken and from 12,797 to 14,394 for Tesseract.

### Where errors remain

On the FUNSD test split, Kraken matched 66 of 105 references containing
one of the seven new symbols, up from zero. Exact matches for single
characters rose from 146 to 208 out of 380. On the 679 decimal digit
strings, exact matches fell from 433 to 430 even as edits fell from 715
to 712. The new alphabet still lacks at least one character in three test
form references and 1,959 historical lines, counting Unicode code points
without normalization.

On receipts, lowercase CER fell from 23.61% to 20.42% for Kraken and
from 16.70% to 13.93% for Tesseract. The primary score retains case.
Some boxes and labels disagree even after case conversion. A one-pixel
receipt box on `X51005741929` labeled `5.50` remains in the scores.

### Mixed-language historical lines

To supply both English and [Ancient Greek](https://github.com/tesseract-ocr/tessdata_fast/blob/main/grc.traineddata)
weights, repeat the model argument. The Greek file used here had SHA-256
`57b735557eeb67503803cf9f99786dd0b62417931352601952a0b1a23b6c4759`.

```sh
python3 bench/scans.py --model "$data/eng.traineddata" --model "$data/grc.traineddata" hist "$data/ajax.zip"
```

With both models enabled for every historical line, CER fell from 17.82%
to 15.84% (21,577 edits and 819 exact matches across 3,364 lines).
The English-only result in the main table uses the same model selection
as the other three sets.

The table splits the historical lines by whether the reference contains
at least one character in Greek and Coptic or Greek Extended. This grouping
only affects reporting. Adding Greek weights increased edits by 59 on lines
without Greek and removed 23,041 edits on lines with Greek.

| Historical lines | Regions | Kraken edits | Tesseract English edits | Tesseract English + Greek edits |
| --- | ---: | ---: | ---: | ---: |
| With Greek | 1,800 | 39,330 | 39,047 | 16,006 |
| Without Greek | 1,564 | 6,108 | 5,512 | 5,571 |
