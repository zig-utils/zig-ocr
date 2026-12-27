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

The baseline used [81a51fa](https://github.com/zig-utils/zig-ocr/tree/81a51fa)
and the original modern-print checkpoint. The updated results include
[0a2670a](https://github.com/zig-utils/zig-ocr/tree/0a2670a) and the
[scan-adapted checkpoint](../models/modern-print.md). Tesseract used the
same English weights throughout. Both runs used greedy decoding.

| Set | Pages | Regions | Kraken CER before → after | Tesseract CER before → after |
| --- | ---: | ---: | ---: | ---: |
| FUNSD development | 149 | 22,512 | 39.98% → 25.15% | 12.85% → 11.95% |
| FUNSD test | 50 | 8,973 | 37.81% → 26.06% | 14.74% → 14.37% |
| SROIE test | 361 | 19,385 | 57.41% → 45.97% | 40.76% → 40.13% |
| GT4HistComment | 76 | 3,364 | 37.34% → 33.67% | 34.52% → 33.99% |
| **Combined excluding development** | **487** | **31,722** | **48.08% → 39.35%** | **35.58% → 35.01%** |

Across 385,524 reference characters outside development, Kraken's edits
fell from 185,345 to 151,685 and exact matches rose from 4,799 to 10,729.
Tesseract's edits fell from 137,162 to 134,989 and exact matches rose
from 12,264 to 12,797. The final uniform-input change affected four crops.
We reran those four with Kraken and reused its other predictions. We reran
the entire Tesseract set. The scan data informed development, so the results
are regression measurements on known corpora.

On receipts, lowercase CER fell from 37.81% to 23.61% for Kraken and
from 17.42% to 16.70% for Tesseract. Some boxes and labels disagree even
after case conversion. For example, a one-pixel receipt region has a
four-character reference. It remains in the scores.

### Mixed-language historical lines

To supply both English and [Ancient Greek](https://github.com/tesseract-ocr/tessdata_fast/blob/main/grc.traineddata)
weights, repeat the model argument. The Greek file used here had SHA-256
`57b735557eeb67503803cf9f99786dd0b62417931352601952a0b1a23b6c4759`.

```sh
python3 bench/scans.py --model "$data/eng.traineddata" --model "$data/grc.traineddata" hist "$data/ajax.zip"
```

The two models together improved from 18.21% to 17.82% CER on all 3,364
historical lines. Greek alone regressed from 63.93% to 63.98% across the
full set. On the 976 lines with at least half their reference code points
in Greek and Coptic or Greek Extended, Greek alone improved from 16.86%
to 16.60%. These subsets use the references only for reporting.
