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
