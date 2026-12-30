# Historical line recognition on OCR-D pages

This small evaluation uses the [OCR-D text and structure collection](https://github.com/OCR-D/gt_structure_text/tree/379f597a8dada882e6c2e4f509dbf9fdf2ebffa1)
from the Deutsches Textarchiv (CC BY-SA 4.0). It is separate from the
[636 scans](scans.md) and the [UNLV magazine zones](unlv.md). The selection
is the middle JPEG by filename (zero-based index `count // 2`) in every
volume with JPEG scans. Selection preceded inference. Both engines see the
same crops. No transcription is used to select a line, crop, language or model.

## Reproduce

Use Python 3.11 with Pillow, rapidfuzz and tesserocr. The German Fraktur
fast model used here has SHA-256
`b1cf0bbacbe65bb07ba6bcfc944733202ba1ea30c84f37824312d73fa5918bc8`.

```sh
data=$(mktemp -d)
base=https://raw.githubusercontent.com/OCR-D/gt_structure_text/379f597a8dada882e6c2e4f509dbf9fdf2ebffa1/data
for page in clauren_mimil_1815_0041 gerstner_mechaniktafeln01_1831_0019 \
            herder_geschichte03_1787_0007 hilbert_zahlkoerper_1897_0380 \
            laube_europa0202_1837_0105 ruempler_gartenbau_1882_1011 \
            vischer_aesthetikregister_1858_0081; do
  for ext in jpg xml; do
    curl -fsSL "$base/${page%_*}/GT-PAGE/$page.$ext" -o "$data/$page.$ext" || exit 1
  done
done
curl -fsSL https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/deu_latf.traineddata \
  -o "$data/deu_latf.traineddata"
zig build -j1 -Doptimize=small
python3 bench/ocrd.py "$data" --model "$data/deu_latf.traineddata"
OMP_THREAD_LIMIT=1 python3 bench/ocrd.py "$data" --engine tesseract --model "$data/deu_latf.traineddata"
```

Use every PAGE TextLine polygon, including headings and page numbers.
Keep its inclusive pixel bounds, filling pixels outside the polygon with
white. Three of seven XML files have no TextLine elements. The report lists
those files explicitly. Region-level text is outside this line evaluation.

The JSON uses the same scoring function as UNLV, with one line per zone.
Keep Unicode code points, capitalization, punctuation, spaces and historical
spellings intact. Count edits within each line, then divide total edits by
total reference length. WER uses whitespace splitting. Native Tesseract uses
SINGLE_LINE with its normal decoder. Zig uses raw line output and beam width
one. Both use one worker. Timings include model loading. Zig peak memory
measures its CLI process, while native peak memory includes the Python process
and image preparation. These measurements should not be compared directly.

## Initial held-out results

The 65 lines contain 2,238 characters and 365 words. Native runs used
Tesseract 5.5.4. For the second native run, replace `--engine tesseract`
with `--engine tesseract-raw` to use RAW_LINE. The latter skips parts of
page analysis, which can help when a tightly cropped line is already given.

| Engine | Character edits | CER | Word edits | WER | Exact lines |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zig | 233 | 10.41% | 117 | 32.05% | 18 |
| Tesseract SINGLE_LINE | 400 | 17.87% | 151 | 41.37% | 16 |
| Tesseract RAW_LINE | 292 | 13.05% | 137 | 37.53% | 16 |

| Scan | Lines | Zig edits | SINGLE_LINE edits | RAW_LINE edits |
| --- | ---: | ---: | ---: | ---: |
| Clauren 0041 | 23 | 80 | 207 | 102 |
| Gerstner 0019 | 2 | 13 | 21 | 21 |
| Herder 0007 | 14 | 120 | 141 | 138 |
| Laube 0105 | 26 | 20 | 31 | 31 |

The per-page counts were unchanged by the traineddata parser and allocation
fixes. These are baseline results on a small set of known polygons.
They do not establish a page segmentation advantage or independence from
the original model's training data.

The largest source of character errors is the Herder page, responsible
for 120 of 233 edits. Native Tesseract had **two fewer word edits** on
that page. Investigate word boundaries and compare the polygon crops to
the underlying page before tuning recognition. Keep private-use characters,
long s and historical spellings in the references.

A separate resampling experiment applied a 5×5 unsharp mask after near-native
bilinear scaling, following Leptonica's grayscale scaling. Six English
fixture inputs became identical to the captured native tensors. On these
German pages the change gave 233 character edits, 121 word edits and
19 exact lines. On the English UNLV pages it increased edits from 220 to
225 and word edits from 162 to 163. The change was rejected.

Comparing the ground truth to the imported model's codec after scoring,
14 character occurrences on 12 lines have no matching code point in the
alphabet. None are on the Herder page. All remain in the evaluation.
Rates with a zero reference denominator are reported as JSON null, with
insertion counts retained in the totals.

## Automatic line detection

Run `python3 bench/ocrd_layout.py "$data" --ocr zig-out/bin/ocr` on the same
files. The CLI sees only a full grayscale PNG. The evaluator converts each
PAGE line polygon to its enclosing pixel rectangle and compares it with
the returned box including padding. At each intersection-over-union (IoU)
threshold it finds the largest one-to-one matching. Each duplicate costs
precision and a merged box can match at most one reference. Divide matches
by detected boxes for precision or by reference lines for recall.

This measures geometry independently of recognition and reading order.
The drawing in Gerstner has just two annotated lines. Detected artwork and
any unannotated text count as unmatched detections. As in the line test,
pages without TextLine annotations are reported separately. Time includes
one process launch and PNG decode per annotated page. Peak RSS is the
largest child process measurement.

At 53eca8e the four pages yielded 100 detections for 65 reference lines,
51 matches at IoU ≥ 0.50 and 9 at IoU ≥ 0.75.

### Detected-crop diagnostic

Add `--model "$data/deu_latf.traineddata"` to the layout command to run the
raw line reader on **all** detected rectangles. This includes duplicates,
artwork and unmatched boxes. Join the results in detector order with one
newline between lines. Join reference TextLine transcriptions in XML order
with the same separator. The reading report uses one zone per page. This
diagnostic includes ordering errors (XML order sometimes differs from
vertical order) and should be kept separate from the known-polygon test.
It measures crop quality without downstream page postprocessing. The
optional timer includes launching the reader once per page. Peak memory
then includes both types of child process.

| Page | IoU ≥ 0.50 before → after | IoU ≥ 0.75 before → after | Character edits | Word edits |
|---|---:|---:|---:|---:|
| Clauren | 21 → 23 | 6 → 8 | 254 → 237 | 81 → 74 |
| Gerstner | 0 → 0 | 0 → 0 | 1467 → 1463 | 241 → 241 |
| Herder | 9 → 14 | 2 → 4 | 318 → 258 | 64 → 58 |
| Laube | 21 → 22 | 1 → 1 | 70 → 68 | 23 → 21 |

The change from 53eca8e to the ink-span detector reduces detections from
100 to 98. CER goes from 2109/2299 to 2026/2299 and WER from 409/365 to
394/365. Neither version reads any page exactly. Gerstner dominates
insertions. Just two lines are annotated and the dense mechanical drawings
contain additional small labels. On Herder, cropping alone increased errors
by exposing a slanted separator to the recognizer. Checking for a continuous
thin stroke across the candidate removes both plain separators.
The English UNLV check retained 220 character edits, 162 word edits and
two exact zones.

### Independent geometry check

The six additional scans are the middle TIFF in each of the first six
volumes containing TIFFs in sorted repository order at the revision above.
Use a separate directory with the same download loop, extensions `tif xml`
and the following basenames.

```text
aepinus_bekentnis_1548_0007
alberti_pictura_1540_0008
arnimb_goethe03_1835_0029
arnold_ketzerhistorie01_1699_0114
aventinus_grammatica_1515_0007
ballenstedt_delatio_1777_00005
```

The first run after developing the ink-span detector gave 99 matches at
0.50 and 26 at 0.75, up from 92 and 16, with 211 detections for 325 lines.
No page lost matches at either threshold. Geometry-only peak memory fell
from 37.3 to 28.4 MiB and elapsed time was 2.21 and 2.25 seconds respectively
on a busy host. The largest misses are Arnold (3/159 at 0.50, two tightly
set columns with marginalia) and Aventinus (2/49, a branching diagram).

### Divider sensitivity

The first TIFF run above exposed a second failure. Arnold's divider had
125 votes out of 200 sampled rows, above the 90-vote threshold. The
detector expanded through whitespace to neighboring text peaks with fewer
than 90 votes, then rejected the apparent width of the combined bars.
Requiring each disjoint bar to qualify independently changed only Arnold
among the ten annotated scans. This is now a development result.

| Arnold | Before | After |
|---|---:|---:|
| Detected lines | 67 | 142 |
| Matched at 0.50 | 3 | 137 |
| Matched at 0.75 | 1 | 113 |
| CER | 4338/5965 (72.72%) | 2517/5965 (42.20%) |
| WER | 1014/1079 (93.98%) | 801/1079 (74.24%) |

Neither result was exact. The same raw line reader processed the two sets
of crops in 73 and 99 seconds on a loaded host, with a 57.7 MiB peak in
both runs. The six TIFFs together now give 233/325 matches at 0.50 and
138/325 at 0.75. The spanning title is split between columns and small
side notes are often merged with the body. Preserving headings and
identifying separate note regions are the next reading-order issues.
