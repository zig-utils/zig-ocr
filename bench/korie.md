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
