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
