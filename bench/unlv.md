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
