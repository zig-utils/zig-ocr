# Historical line recognition on OCR-D pages

This small evaluation uses the [OCR-D text and structure collection](https://github.com/OCR-D/gt_structure_text/tree/379f597a8dada882e6c2e4f509dbf9fdf2ebffa1)
from the Deutsches Textarchiv (CC BY-SA 4.0). It is separate from the
[636 scans](scans.md) and the [UNLV magazine zones](unlv.md). The selection
is the middle JPEG by filename (zero-based index `count // 2`) in every
volume with JPEG scans. Selection preceded inference. Both engines see the
same crops. No transcription is used to select a line, crop, language or model.

## Reproduce

Use Python 3.11 with Pillow, rapidfuzz and tesserocr. The German Fraktur
fast model recorded for the original runs has SHA-256
`b1cf0bbacbe65bb07ba6bcfc944733202ba1ea30c84f37824312d73fa5918bc8`.
The upstream model has since changed. The commands below pin the
[version used for the binding-shadow comparison](#binding-shadows).
Use the original file for direct comparisons to historical scores.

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
curl -fsSL https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/2a9d6efdcaf27824c24a87d5b6309e9c250ff868/deu_latf.traineddata \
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

## JPEG input fidelity

The default Python evaluation decodes pages with Pillow before cropping.
That bypasses changes to Zig's JPEG decoder. For this paired experiment
only, decode the whole JPEG with Zig's `jpeg.decodeGray`, check the width
and height against PAGE, then use `Image.frombytes("L", size, pixels)`
before the existing polygon crop. Keep the exact same recognizer, model,
raw line settings, references and scoring on both runs. For independent
pixel verification, use Pillow's `draft("L", image.size)` before reading
pixels so libjpeg emits luminance directly, avoiding an RGB round trip.

On the seven pages above, changing only the inverse transform from
floating point to the two-pass fixed-point implementation in `1134917`
removed 688,218 one-level discrepancies in 68,624,582 samples. The four
annotated pages gave the following transcription results.

| JPEG decoder | Character edits | CER | Word edits | WER | Exact lines |
|---|---:|---:|---:|---:|---:|
| Zig floating point | 241 | 10.77% | 120 | 32.88% | 18/65 |
| Zig fixed point | 233 | 10.41% | 117 | 32.05% | 18/65 |

Gerstner accounted for six of the eight character edits saved. Clauren
and Herder each improved by one. Laube tied. The fixed-point scores
match the original Pillow-based results above.

For a second sample, select JPEG index `count // 4` in sorted order
from each of the four volumes with more than one JPEG in the same
collection revision. This yields Clauren 0038, Hilbert 0379, Laube 0007
and Ruempler 0018. Only Clauren and Laube have line annotations, with
30 lines, 850 characters and 148 words in total. The other two pages
contribute only to the pixel comparison. All 27,596,912 samples matched
libjpeg after the change, compared with 196,411 mismatches before.

| Second sample | Character edits | CER | Word edits | WER | Exact lines |
|---|---:|---:|---:|---:|---:|
| Zig floating point JPEG | 89 | 10.47% | 59 | 39.86% | 10/30 |
| Zig fixed point JPEG | 80 | 9.41% | 54 | 36.49% | 11/30 |
| Native Tesseract SINGLE_LINE | 550 | 64.71% | 111 | 75.00% | 4/30 |
| Native Tesseract RAW_LINE | 100 | 11.76% | 60 | 40.54% | 5/30 |

All nine character edits saved came from Clauren. Zig read all eight
Laube lines exactly with both decoders. RAW_LINE still made two fewer
word edits than Zig on Clauren (52 versus 54). The second sample shares
volumes with the first, so this tests new pages within known typography.
Native results use the original Pillow crops. Recognition time for Zig
was 42.57 and 42.77 seconds with peak child RSS of 37.16 and 35.95 MiB
respectively. Page decoding occurred before this timer started.

On the original seven JPEGs, the SIMD decoder at `ac9058d` also matched
every luminance sample. Three alternating runs per version on ARM64 with
Zig 0.17.1, `-Ofast`, reading each file once and writing the pixels to
the null device, gave the following medians against `0ea5e3e`.

| Decoder | Instructions | User CPU time | Wall time | Peak RSS |
|---|---:|---:|---:|---:|
| Floating point | 2.707 billion | 0.34 s | 0.98 s | 48.1 MiB |
| SIMD fixed point | 2.190 billion | 0.28 s | 0.93 s | 47.5 MiB |

Wall time varied with system load. The next input comparison should
isolate the 80 remaining character edits on Clauren using identical
line crops for native and Zig contrast normalization and frame replay.

### Spanning headings above divided columns

The tilted column divider on Arnold begins below a sloping horizontal
rule. Extending the divider through the title split the first line and
made the line reader transcribe part of the horizontal rule as text.
The revised segmenter traces the crossbar in both directions before
processing the heading as a single region above the columns.

| Arnold | Before | After |
|---|---:|---:|
| Detected lines | 142 | 141 |
| Matched at 0.50 | 137 | 139 |
| Matched at 0.75 | 113 | 115 |
| Character edits | 2517 | 2374 |
| CER | 42.20% | 39.80% |
| Word edits | 801 | 790 |
| WER | 74.24% | 73.22% |

Neither page transcription was exact. This comparison scores every
crop in reading order against all 5,965 characters and 1,079 words.
Both layouts used one fixed raw Fraktur reader. The second run reused
predictions only for identical source rectangles on the same page,
and decoded the three new rectangles. The heading now includes the
page number, which PAGE annotates separately. A merged body line also
split after the preliminary regions changed. The other eleven annotated
pages across the two JPEG samples and the first TIFF sample had
byte-identical box lists. All 287 boxes on the 20 UNLV zones also stayed
identical under automatic segmentation.

### Second independent geometry check

After implementing the spanning heading change, take the middle TIFF in
each of the next six volumes (positions 7 through 12 using the same
selection and revision). All six have annotated lines. The bounding
boxes and their order were identical before and after this change.

| Page | Reference | Detected | IoU ≥ 0.50 | IoU ≥ 0.75 |
|---|---:|---:|---:|---:|
| basilius_legendi_1515_0008 | 36 | 36 | 27 | 1 |
| bebel_frau_1879_0176 | 51 | 52 | 51 | 45 |
| benner_herrnhuterey04_1748_0015 | 34 | 31 | 29 | 23 |
| bernd_lebensbeschreibung_1738_0021 | 21 | 22 | 18 | 7 |
| blumenbach_anatomie_1805_0048 | 29 | 28 | 27 | 18 |
| boeschenstain_gedicht_1520_0002 | 45 | 16 | 6 | 2 |
| Total | 216 | 185 | 158 | 96 |

One interleaved run of the standalone small-build segmenter, including
PNG loading, took 1.89 s before and 2.05 s after with a combined peak of
31 MiB. Individual timings varied substantially on this shared machine.
This was a geometry-only comparison. The right binding edge on Basilius
extended even short lines to nearly the edge of the scan.

### Binding shadows

On Basilius a curved binding shadow in the outer two threshold windows
occupied 2,040 of 2,349 rows. Even its darkest column only contributed
1,016 rows, so straight-rule detection missed it. Testing the strip for
persistent ink separated from the interior by a quiet gap improved line
bounds. The other five pages above had identical box lists in both runs.

| Basilius | Before | After |
|---|---:|---:|
| Detected lines | 36 | 36 |
| Matched at 0.50 | 27 | 34 |
| Matched at 0.75 | 1 | 12 |
| Character edits / 1,667 | 579 | 472 |
| CER | 34.73% | 28.31% |
| Word edits / 272 | 251 | 245 |
| WER | 92.28% | 90.07% |
| Exact pages | 0 | 0 |
| Reading time | 35.66 s | 31.77 s |
| Peak child RSS | 39.6 MiB | 36.9 MiB |

These are paired full-page scores using all detected lines, with the
same raw reader on both sides. The Fraktur download on the main branch
changed. For this comparison use the [pinned model](https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/2a9d6efdcaf27824c24a87d5b6309e9c250ff868/deu_latf.traineddata)
with SHA-256 `7cd1b541e9d3884b9546a7d292c4f349cdb45ff646b4b43166dfc5099a8ad1a1`.
Its hash differs from the one recorded for the earlier evaluations.
Geometry on the six scans took 1.83 and 1.98 seconds in one paired run,
with a combined peak of 30.7 MiB. Timing variation precludes a speed claim.

The next six volume positions (13 through 18) provided five more
annotated middle TIFFs. The selected `clauren_mimil_1815_0041_B.tif`
has no same-stem PAGE file and was left unscored. All 120 detections
were identical before and after shadow masking. Matches at 0.50 and
0.75 were unchanged at 73 and 15 of 133 reference lines.

| Page | Reference | Detected | IoU ≥ 0.50 | IoU ≥ 0.75 |
|---|---:|---:|---:|---:|
| bohse_helicon_1696_0021 | 27 | 24 | 19 | 5 |
| brenz_abentmal_1550_0046 | 27 | 20 | 16 | 5 |
| buerger_gedichte_1778_0066 | 15 | 14 | 5 | 0 |
| calvi_beutelschneider01_1627_0013 | 30 | 23 | 10 | 0 |
| dannhauer_catechismus10_1673_0113 | 34 | 39 | 23 | 5 |

### Skew and wide images

A minimum preview height of 32 for a 512-pixel width changes the
apparent slope on wide images. Measuring the projection in source
coordinates reduced mean absolute error from 0.550° to 0.030° across
148 synthetic strips. The maximum fell from 2.029° to 0.105°.
Each strip was 128 pixels tall, width 1024, 2048, 3072, 4096, 6144
or 8192. The ink was 11 pixels high with 30 filled columns in every
37. Rise varied from −96 to +96 pixels in steps of 8 within the ±5°
search range. The eleven annotated scans above retained the same
angle estimates at the estimator's 0.1° resolution.

The following separate comparison tests the **existing** opt-in
`--deskew` flag on full grayscale PNGs with `read --mode auto --threads 1`
and the pinned model. The page score uses the JSON text field against
all PAGE lines joined by newlines. Only two of those eleven scans
exceeded the rotation threshold. On Boeschenstain (1.0°), rotation
increased matches from 6 to 28 at 0.50 and 2 to 14 at 0.75. The reader
returned 39 lines instead of 16. CER fell from 86.90% to 31.51%
(2,799 to 1,015 edits). WER fell from 97.16% to 81.61% (581 to 488).
Elapsed time rose from 7.61 to 12.19 seconds and peak child memory
from 47.7 to 59.8 MiB.

On Buerger (−0.4°), both runs produced 71 character and 22 word
edits (31.70% CER and 59.46% WER). Neither scan was exact in either
mode. Two rotated pages are insufficient evidence to enable deskew
by default.

## Full-page reader and interrupted binding shadows

Run `bench/ocrd_pages.py` with the pinned Fraktur model from the binding
shadow comparison above. The evaluator passes each complete Pillow
grayscale page to the production reader and scores the JSON `text` field
against PAGE lines joined by a newline in XML order. For native Tesseract
5.5.4 it uses PSM AUTO and removes the API's final line terminator.
This differs from the polygon evaluator and from reading detected boxes
as independent lines. Each page includes model startup. Native peak RSS
includes Python and Zig peak RSS is the high-water mark of the CLI children.

```sh
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1
python3 bench/ocrd_pages.py "$data"/*.xml --model "$data/deu_latf.traineddata"
python3 bench/ocrd_pages.py "$data"/*.xml --model "$data/deu_latf.traineddata" --deskew
python3 bench/ocrd_pages.py "$data"/*.xml --model "$data/deu_latf.traineddata" --engine tesseract
```

Compare d18db53 with 8b45375. The latter also incorporates the film-frame
change in 68fa5fe. A separate geometry comparison to 68fa5fe confirmed
the same changes. Thin binding artifacts can disappear intermittently
after local thresholding. Checking their position across occupied rows
keeps them from stretching otherwise short lines to the edge of a scan.
Broad marks and rows touching text are retained in this additional pass.

| Page and mode | Character edits before → after | Word edits before → after | Seconds before → after |
|---|---:|---:|---:|
| Buerger | 71 → 23 | 22 → 12 | 0.91 → 0.71 |
| Buerger with deskew | 71 → 30 | 22 → 16 | 0.79 → 0.37 |
| Boeschenstain | 2,799 → 2,799 | 581 → 580 | 2.32 → 2.11 |
| Boeschenstain with deskew | 1,015 → 1,015 | 488 → 488 | 4.05 → 3.99 |

Native scored 33 character and 14 word edits on Buerger (224 characters,
37 words), and 810 and 430 on Boeschenstain (3,221 characters, 598 words).
No page was exact. The paired Zig run peaked at 71.6 MiB. The two other
readings of Buerger obtained from detected crops alone were 94 and 19
character edits, illustrating why the production reader needs its own check.

Buerger went from zero to two IoU 0.75 matches without rotation and from
one to two with rotation. At 0.50 it retained five and four respectively.
Boeschenstain retained its match counts. The other nine annotated TIFFs
from volume positions 7–18 and Arnold had identical boxes in default mode.

### Additional historical holdout

Continue the TIFF selection above with volume positions 19 through 24
at the same OCR-D revision. The middle TIFFs for Gerstner and Herder
have no same-stem XML. The four remaining basenames are
`estor_rechtsgelehrsamkeit02_1758_0119`, `euler_rechenkunst01_1738_0031`,
`glauber_opera01_1658_0032` and `heyden_paedono_1548_0013`.
Use a separate directory for these files in the commands above.

The paired comparison before and after the shadow change preserved all
114 detected boxes (93 and 63 matches out of 132 at 0.50 and 0.75)
and all four default page scores. No pages were exact. Native emitted a
Leptonica box warning. All four pages were included.

| Page | Zig CER | Zig with deskew | Native CER |
|---|---:|---:|---:|
| Estor | 29.19% | 11.05% | 5.58% |
| Euler | 28.51% | 28.51% | 53.31% |
| Glauber | 31.06% | 33.93% | 15.14% |
| Heyden | 25.51% | 23.62% | 16.67% |
| Combined over 5,783 characters | 29.38% | 24.68% | 18.93% |

Over 891 words WER was 65.99%, 59.48% and 57.91% respectively. Wall time
was 12.41, 8.55 and 8.59 seconds with peak RSS of 60.7, 82.3 and 175.1 MiB.
The default baseline took 8.77 seconds and 63.4 MiB. Host load varied.
Deskew gained 325 edits on Estor but lost 66 on Glauber and dropped
Glauber's IoU 0.75 matches from 14 to 3. Keep the option explicit.

For diagnosis, run `bench/ocrd.py` with the same directory and model on
each engine. On the 132 annotated polygon crops Zig had 846 edits over
5,655 characters (14.96%), 500 word errors (56.12%) and 15 exact lines.
Native single-line mode had 1,532 edits (27.09%), 539 word errors (60.49%)
and six exact lines. The crop comparison took 23.97 and 4.74 seconds with
45.5 and 125.7 MiB peaks. These labels omit inter-line separators. Crop
masking and reading mode both change, so the gap to page CER cannot be
attributed entirely to segmentation.

Prioritize line extraction on Estor (134 crop errors versus 523 on the
page), and compare the signal inside polygon and rectangular crops on
Glauber (524 crop errors, 62% of all Zig polygon errors). Retain the
four scans as development cases after this first comparison.

### Recursive splits in overlapping paragraphs

Compare `2219db8` and `80b9251` with the binding-shadow model, using
`bench/ocrd_layout.py` and `bench/ocrd_pages.py` as above. The development
set comprises Arnold and the annotated middle TIFFs in volume positions
7–24. Twelve of the 16 default layouts were identical. The table includes
all four pages whose boxes changed. Score both readers on the complete
pages, including diagrams and marginalia.

| Page | Detected lines | Matches at 0.50 | Matches at 0.75 | Character edits | Word edits |
|---|---:|---:|---:|---:|---:|
| Boeschenstain | 16 → 17 | 6 → 6 | 2 → 2 | 2,799 → 2,780 | 580 → 580 |
| Calvi | 23 → 28 | 10 → 10 | 0 → 0 | 392 → 336 | 135 → 132 |
| Estor | 32 → 35 | 30 → 34 | 25 → 30 | 523 → 313 | 143 → 124 |
| Glauber | 32 → 33 | 26 → 27 | 14 → 14 | 716 → 673 | 274 → 273 |

On these four pages alone, CER fell from 54.04% to 50.04% over 8,197
characters and WER from 81.85% to 80.19% over 1,383 words. Neither run
had an exact page. Elapsed time rose from 26.15 to 34.06 s and peak child
RSS fell from 58.5 to 46.8 MiB under varying host load. More detected
lines also mean more recognition calls.

With `--deskew`, only Calvi and Boeschenstain changed. Calvi had the
same improvement as above. Boeschenstain went from 1,015 to 927 edits
and 488 to 481 word errors. Across the pair, CER fell from 34.32% to
30.80% and WER from 82.96% to 81.62%, with no exact pages. Elapsed
time was 19.55 and 20.40 s with peaks of 63.3 and 49.3 MiB. All 1,095
KORIE development crops retained identical default segmentation.

On Estor the initial 327-row band had a valley with 110 ink pixels
against a peak of 316. After two splits, a 166-row child with a valley
of 130 against 316 lost its parent’s overlap classification because
the median line height was 51. Keeping that evidence for descendants
recovered repeated lines. Carrying it through every deep separator
also split a large title on Heyden and increased rectangular crop
errors from 210 to 226. That variant was rejected.

### Five further held-out pages

Before inspecting these scans, freeze the same two builds used for
the recursive split comparison. Select middle TIFFs in volume positions
25–30 at the pinned revision. Hilbert's `0380_B` has no matching XML.
Verify each TIFF and PAGE file against its upstream Git blob. Run
`bench/ocrd_pages.py` in default mode with the same fast Fraktur model
on the five pairs. Hohberg 0009 and 0601 are in parts 1 and 2 respectively.

| Page | Baseline edits | Revised edits | Native edits | Baseline word errors | Revised word errors | Native word errors |
|---|---:|---:|---:|---:|---:|---:|
| hohberg_georgica01_1682_0009 | 530 | 530 | 239 | 225 | 225 | 177 |
| hohberg_georgica01_1682_0601 | 2,849 | 2,831 | 2,212 | 763 | 765 | 613 |
| huebner_handbuch_1696_0015 | 195 | 195 | 191 | 77 | 77 | 60 |
| justi_abhandlung01_1758_0133 | 390 | 390 | 262 | 167 | 167 | 117 |
| kant_aufklaerung_1784_0020 | 279 | 279 | 216 | 96 | 96 | 111 |

Over 11,207 characters, CER was 37.86%, 37.70% and 27.84%. Over 1,756
words, WER was 75.63%, 75.74% and 61.39%. No exact pages. Reader times
were 23.97, 24.12 and 17.31 s. The interleaved run peaked at 75.6 MiB
across Zig children and 225.6 MiB in the Python process hosting native
Tesseract. Default matches rose from 188 to 190 of 246 at 0.50 and
83 to 84 at 0.75. Detections rose from 245 to 246.

The two additional word errors on Hohberg 0601 warrant a reading-order
fix. The only changed output was a merged line replaced by two lines
matching PAGE lines 62 and 63 (zero-based) at IoU 0.73 and 0.81.
Against their own annotations the lines improved from 104 to 25 edits
and 21 to 14 word errors. They occur at output indices 46–47 because
the reader traverses the entire left column before the upper right
paragraph. The page contains a spanning section heading between two
pairs of columns. Keep the corrected split and the original whole-page
scores. Treat these scans as development examples from now on.

### Column order across a section heading

Re-evaluate the five pages above as a development set at `6b06480`.
On Hohberg 0601, the central divider stops for the two-line chapter
heading. Reading the upper pair of columns first reduced CER from
50.51% to 30.45% and WER from 83.79% to 70.54%. The other four pages
had unchanged error counts. Over all five pages the reader made 3,101
character errors (27.67%) and 1,209 word errors (68.85%), with no exact
pages. Wall time was 27.25 s and peak child RSS was 70.0 MiB. Native
Tesseract still leads on WER and time. The 19-character advantage on
this development set depends on one page.

Of 246 annotated lines, matches rose from 190 to 193 at 0.50 and from
84 to 86 at 0.75. Detections rose from 246 to 253. Cropping away the
margins beside headings lost the page number. Projecting those margins
separately preserves the number but adds false detections on the frame.
This cost 28 character and ten word errors compared with discarding
the margins. The previous 16 TIFF layouts were unchanged. All 61 of
1,095 KORIE crops large enough for divider detection retained their boxes.

Next, measure how often curved frame lines contaminate the right column
on Hohberg 0601. It contributes 1,707 of 3,101 character errors. Check
the blank margins and line inputs before changing recognition. For a
fresh comparison, continue at TIFF volume position 31 and keep default
page scores separate from experiments with deskew.

### Scanner padding

At `1790113`, 56 Hohberg 0601 boxes starting in the text columns
extended past x=2450, across a wide gutter into a curved shadow. The
shadow was about 167 px inside the scan, beyond the 98 px edge band.
At `3c20ad2`, the mask uses the distribution of outermost ink positions
to find padded edges. Requiring dense support inside the scan retained
the partial stroke on Hohberg 0009. Moving already occupied edge bands
had added one word error on Boeschenstain. Extending sparse stroke
removal had added 69 character errors on Hohberg 0009. Both changes
were rejected.

Of 21 development TIFFs, only Hohberg 0601 changed layout. Its matches
rose from 100 to 107 at 0.50 and from 44 to 88 at 0.75. CER fell from
30.45% to 23.68% and WER from 70.54% to 62.76%. Rechecking the five
pages above plus Boeschenstain took 39.58 s with a 59.9 MiB peak and
no exact pages. The five alone had 2,721 edits (24.28%) and 1,138 word
errors (64.81%). No KORIE development boxes changed.

### Independent TIFF volumes 31–36

Use the same middle TIFF selection and model. Laube's `0007_B` has no
matching XML. The files below passed upstream blob checks. Default Zig
results were identical before and after the scanner padding change.

| Page | Zig edits | Native edits | Zig word errors | Native word errors |
|---|---:|---:|---:|---:|
| karlstadt_sermon_1523_0020 | 286 | 308 | 249 | 224 |
| kistler_kraeuter_1500_0021 | 619 | 404 | 223 | 197 |
| lessing_menschengeschlecht_1780_0084 | 66 | 44 | 41 | 27 |
| loeber_heuschrecken_1693_0009 | 432 | 263 | 226 | 174 |
| lohenstein_agrippina_1665_0019 | 501 | 269 | 162 | 115 |

Over 6,514 characters and 1,098 words, Zig scored 29.23% CER and
82.06% WER versus Tesseract's 19.77% and 67.12%. No exact pages.
Zig took 26.46 s before and 27.21 s after with peaks of 41.9 and
38.3 MiB. Native took 19.60 s with a 106.9 MiB peak in the host process.
There were 142 detections for 143 reference lines, 112 matches at 0.50
but only 13 at 0.75. On Kistler, the median right edge of matched lines
extends 374 pixels beyond the annotation. Investigate distant fragments
and compare page scores before and after tightening line boxes. Keep
these scans for development after this initial evaluation.

### Vertical ink support in distant groups

Compare `3c20ad2` with `e816a77` on Arnold and all 25 annotated pages
from TIFF volume positions 7–36. Use the pinned fast Fraktur model and
`bench/ocrd_pages.py` in default mode. Preserve every page, including the
ones with diagrams, drop capitals and marginal notes. A pair of dots
on different rows used to count as a stroke spanning their full vertical
separation. The revised line trimmer counts rows that actually contain
ink when a group has too few occupied columns to survive on width alone.

| Metric | Before | After |
|---|---:|---:|
| Character edits / 44,881 | 14,454 (32.21%) | 14,163 (31.56%) |
| Word errors / 7,367 | 5,134 (69.69%) | 5,064 (68.74%) |
| Exact pages | 0 | 0 |
| Line matches at 0.50 / 1,029 | 787 | 799 |
| Line matches at 0.75 / 1,029 | 450 | 473 |
| Reader wall time | 69.69 s | 74.70 s |
| Peak child RSS | 75.09 MiB | 74.95 MiB |

Of 966 detections, 105 changed bounds. Character errors fell on 21
pages and rose by two on Calvi, where a decorated initial was recognized
differently and word errors fell by one. Heyden, Hohberg 0009 and
Lohenstein each gained one word error and improved by 3, 22 and 2
characters respectively. To check for clipping, intersect each removed
area with the PAGE polygon whose bounding box had the highest IoU
with the old detection. No removed pixels below intensity 128 belonged
to that polygon. This diagnostic can miss faint text or misassigned
lines. Page scores above use the original transcription throughout.

All 1,095 KORIE development boxes were unchanged. With six interleaved
runs per build of a segmentation-only CLI on Kistler, Lohenstein and
Glauber, median instructions retired increased by less than 0.1% on
each scan. Wall time for the reader also includes recognition on the
changed crops and varied with host load.

### Independent TIFF volumes 37–42

At the same pinned revision, the middle TIFF of `nn_besuch_1780`
has no same-stem PAGE file. The other five pairs were verified against
their repository blobs. Use the same builds and model as for vertical
ink support. Native runs use Tesseract 5.5.4 with automatic layout.

| TIFF stem | Before edits | After edits | Native edits | Before word errors | After word errors | Native word errors |
|---|---:|---:|---:|---:|---:|---:|
| luther_auszlegunge_1520_0029 | 282 | 276 | 258 | 184 | 184 | 156 |
| luther_babstum_1526_0011 | 264 | 264 | 203 | 99 | 99 | 78 |
| luz_blitz_1784_0020 | 490 | 416 | 139 | 189 | 165 | 100 |
| meyfart_rhetorica_1634_0022 | 489 | 501 | 316 | 145 | 147 | 105 |
| nn_historia_1500_0009 | 422 | 407 | 297 | 207 | 202 | 172 |

Over 5,913 characters and 1,011 words, CER was 32.93%, 31.52% and
20.51% respectively. WER was 81.50%, 78.83% and 60.44%. There were
no exact pages. Elapsed times were 8.65, 11.55 and 8.77 s with peak
RSS of 42.6, 41.0 and 190.5 MiB. Line matches rose from 115 to 119
at 0.50 and 53 to 61 at 0.75 out of 147 annotations, with 154 boxes
in both runs. No page lost matches at either threshold.

Meyfart regressed by 12 edits and two word errors. Only boxes 13,
23 and 26 changed (zero-based). Their right edges moved left by 44,
104 and 58 px, retaining the last annotated characters in all three
crops. Inspection shows parts of neighboring lines in the vertical
padding and a frame line far to the left. The second crop still includes
a wide blank interval after the last word, and the third mixes a
catchword with the preceding line. Keep these cases for development.

### Isolated curved rules

Compare `2b47dfd` with `6eb83d8` using the same model and reader.
A fixed margin gutter can include text even where a drifting thin
stroke is separated from that text by a clear gap. Testing each row
locally changed three of the 31 development pages. Another 28 retained
identical boxes. The first variant also mistook two Korean receipt
fields' aligned strokes for a rule. Requiring the minimum rule length
restored that crop from four errors to one. No KORIE development
crops changed in the final comparison.

| Page | Matches at 0.50 | Matches at 0.75 | Character edits | Word errors |
|---|---:|---:|---:|---:|
| Luz | 29 → 30 | 7 → 12 | 416 → 412 | 165 → 167 |
| Meyfart | 22 → 22 | 0 → 2 | 501 → 473 | 147 → 143 |
| Loeber | 30 → 32 | 2 → 13 | 417 → 313 | 224 → 187 |

On these three pages, CER fell from 29.33% to 26.34% over 4,548
characters and WER from 72.63% to 67.34% over 738 words. Neither run
read a page exactly. Time was 5.96 and 4.88 s with peak RSS of 39.9
and 40.8 MiB. Luz still has stray leading characters from faint marks
across a wide left margin. Its two extra word errors offset part of
the improvement on the other pages.

### Independent TIFF volumes 43–48

The middle TIFF for `nn_lied_1515` lacks a same-stem XML file. Both Zig
builds produced identical boxes and scores on the other five scans.
There were 129 detections for 128 annotated lines, 118 matches at 0.50
and 57 at 0.75. The five file pairs passed upstream blob checks.

| TIFF stem | Zig edits | Native edits | Zig word errors | Native word errors |
|---|---:|---:|---:|---:|
| nn_lied_1520_0006 | 297 | 207 | 162 | 128 |
| nn_mirabilia_1500_0019 | 174 | 137 | 127 | 109 |
| nn_vertrag_1525_0007 | 344 | 219 | 190 | 153 |
| oesterreicher_sachsen_1548_0011 | 132 | 131 | 84 | 84 |
| osiander_predigt_1553_0008 | 159 | 141 | 122 | 118 |

Over 5,378 characters, CER was 20.57% in Zig and 15.53% in native
Tesseract. WER was 68.64% and 59.32% over 998 words. No pages were
exact. The two Zig runs took 9.45 and 7.01 s with peaks of 38.3 and
39.1 MiB. Native took 8.15 s with a 156.4 MiB peak in the host process.
Use these pages as development examples after this initial comparison.

### Faint margin rules with gaps

Compare `6eb83d8` and `9c265a1` using the same full-page reader. The
intervening film ordering change had identical boxes across all 42
pages with and without the new margin logic. A continuous frame can
fade in and out after local thresholding. Count the span between
observations up to one thresholding window per gap. Sparse candidates
must cover three quarters of the page and contain a connected stroke
longer than a dot. This protects aligned list markers.

Of 36 development pages, these five changed. Each improved on both
text metrics. Luz now has 23 matches at 0.75, up from 12. Its word
errors fell below the 165 recorded before curved rule detection.

| Page | Character edits | Word errors |
|---|---:|---:|
| Vertrag | 344 → 326 | 190 → 187 |
| Luz | 412 → 358 | 167 → 149 |
| Lohenstein | 499 → 478 | 163 → 151 |
| Hohberg 0009 | 508 → 486 | 226 → 210 |
| Calvi | 338 → 324 | 131 → 123 |

For these pages, CER fell from 30.53% to 28.66% over 6,881 characters
and WER from 80.09% to 74.89% over 1,095 words. Neither build read a
page exactly. Wall times were 14.20 and 14.37 s with peaks of 76.3
and 74.2 MiB. No KORIE development boxes changed in the isolated
margin check.

### Independent TIFF volumes 49–54

All six middle TIFFs had PAGE files. Verify against upstream Git blobs
and use the same reader, model and settings as above. Zig retained 195
boxes for 221 annotations and matched 141 at 0.50 and 56 at 0.75. Both
Zig builds had identical page scores.

| TIFF stem | Zig edits | Native edits | Zig word errors | Native word errors |
|---|---:|---:|---:|---:|
| petrarca_psalmi_1506_0012 | 252 | 223 | 131 | 113 |
| pinder_epiphanie_1506_0041 | 594 | 355 | 259 | 212 |
| pistoris_regiment_1506_0010 | 870 | 652 | 285 | 241 |
| praetorius_syntagma02_1619_0020 | 853 | 793 | 196 | 193 |
| praetorius_syntagma02_1619_0132 | 723 | 319 | 305 | 250 |
| praetorius_verrichtung_1668_0108 | 390 | 608 | 168 | 158 |

Over 10,672 characters and 1,702 words, Zig had 34.50% CER and 78.97%
WER versus 27.64% and 68.57% native. No exact pages. Zig took 18.08
and 19.23 s with 53.6 and 60.1 MiB peaks. Native took 11.76 s with a
286.1 MiB peak in the host process. These scans enter development
after this comparison.

### Interrupted rules and short lines

Praetorius 0132 is now a development page. On its 33 detections with IoU
at least 0.50 (2,378 characters and 391 words), compare direct line
recognition with Tesseract RAW_LINE using the same model. For the polygon
comparison use the corresponding PAGE crops only as an input diagnostic.

| Input | Zig edits | Native edits | Zig word errors | Native word errors | Exact Zig / native |
|---|---:|---:|---:|---:|---:|
| Detected rectangles | 347 | 281 | 279 | 248 | 1 / 0 |
| Annotated polygons | 262 | 262 | 246 | 218 | 1 / 0 |

A broken rule under the running header generated 134 spurious characters.
Following aligned strokes across short gaps removed that detection and
kept all 33 matches including 29 at IoU 0.75. The other 41 development
pages and 1,095 KORIE development fields retained identical boxes.
On the whole page CER fell from 27.18% to 22.11% (723 to 588 edits),
WER from 70.28% to 69.12% (305 to 300), neither exact. Single runs took
4.49 and 3.39 s with 54.1 and 61.1 MiB peaks. Host load varied.

The next change uses the height of neighboring line bodies to test for a
short paragraph ending and retains the inferred position after validating
both valleys. Two merged pairs separated on Praetorius 0132, increasing
matches from 33 to 37 of 39 at 0.50 and from 29 to 30 at 0.75. Character
errors fell from 588 to 439 (16.50% CER) and word errors from 300 to 287
(66.13% WER). No exact page. Runtime was 3.77 s and peak RSS 61.5 MiB.
The other 41 pages, the five below and 1,095 receipt fields kept their
boxes. The five pages below also kept their recognition scores.

### Independent TIFF volumes 55–60

Five middle TIFFs had matching PAGE files. Volume 59 lacked a same-stem
XML. Verify the five pairs against the pinned Git blobs and score as above.
The interrupted rule change left every score unchanged.

| TIFF stem | Zig edits | Native edits | Zig word errors | Native word errors |
|---|---:|---:|---:|---:|
| reinkingk_policey_1653_0017 | 785 | 707 | 250 | 225 |
| reinkingk_policey_1653_0151 | 1044 | 588 | 355 | 274 |
| rhegius_artzney_1529_0014 | 271 | 239 | 128 | 118 |
| rollenhagen_reysen_1603_0011 | 213 | 304 | 98 | 98 |
| sachs_drey_1553_0011 | 209 | 191 | 142 | 134 |

Over 7,397 characters and 1,210 words, Zig scored 34.09% CER and 80.41%
WER versus 27.43% and 70.17% native. No exact pages. Zig took 11.51
and 15.20 s with 61.7 and 54.1 MiB peaks. Native took 10.72 s with a
210.0 MiB host process peak. These scans now enter development.

### Marginal notes on Reinkingk

The two 1653 development pages have margin notes after the body in PAGE
order. Deskew gave identical scores. Narrow annotations fail the balanced
column cut. After finding a sustained extension beyond an aligned edge,
check the gutter and project the extension independently. Accept a denser
line grid and insert the notes after the affected body lines.

| Page | Matches at 0.50 | Matches at 0.75 | Character edits | Word edits |
|---|---:|---:|---:|---:|
| 0017 | 24 → 54 | 4 → 28 | 785 → 478 | 250 → 234 |
| 0151 | 29 → 50 | 16 → 27 | 1,044 → 896 | 355 → 351 |

Over 4,459 characters and 725 words, CER fell from 41.02% to 30.81%
and WER from 83.45% to 80.69%. Native scored 29.04% and 68.83%.
No exact pages. Zig took 8.28 and 8.79 s with 54.4 and 58.6 MiB peaks.
Native took 4.50 s with a 175.0 MiB host process peak. The other 45
development pages and 1,095 KORIE fields kept identical geometry.
The detector handles one
sustained run per page. It needs a preceding aligned edge and cannot
recover notes extending from the first line. Scanner targets and merged
body lines remain in the output.

### Independent TIFF volumes 61–66

All six middle TIFFs had matching PAGE annotations. Verify the same
upstream Git blobs and use the same reader settings as for volumes
55–60. Before and after the marginal note change, 155 boxes matched 118
of 160 annotations at 0.50 and 73 at 0.75. Both Zig versions produced
the same geometry and page scores throughout.

| TIFF stem | Zig edits | Native edits | Zig word errors | Native word errors |
|---|---:|---:|---:|---:|
| schiller_raeuber_1781_0024 | 205 | 193 | 100 | 98 |
| silesius_seelenlust01_1657_0021 | 366 | 262 | 67 | 75 |
| trota_mordtbrenner_1540_0013 | 114 | 94 | 50 | 49 |
| valentinus_occulta_1603_0031 | 198 | 203 | 107 | 105 |
| vespucci_insule_1506_0019 | 613 | 406 | 250 | 221 |
| wecker_kochbuch_1598_0017 | 373 | 271 | 261 | 207 |

Over 6,637 characters and 1,180 words, Zig scored 28.16% CER and 70.76%
WER versus 21.53% and 63.98% native. No exact pages. Zig took 16.03
and 11.39 s with 44.6 and 44.1 MiB peaks. Native took 8.02 s with a
160.2 MiB host process peak. These single runs under variable load are
unsuitable for speed comparisons. These pages now enter development.

### Crop diagnostics on Vespucci and Wecker

For each detection with IoU at least 0.50, compare line recognition on
the same images as above, using Zig batch raw output and Tesseract RAW_LINE.
The best matching annotation was distinct for each retained detection.
Substituting only the horizontal or vertical extent of a PAGE rectangle
is a diagnostic. No coordinates from PAGE enter the production reader.

| Scan | Lines | Zig box edits | Native box edits | Zig with PAGE x | Zig with PAGE y | Zig polygon edits | Native polygon edits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vespucci 0019 | 25 | 542 | 477 | 454 | 478 | 391 | 353 |
| Wecker 0017 | 32 | 314 | 284 | 266 | 298 | 246 | 216 |

On 1,311 and 1,956 reference characters respectively, horizontal extent
alone accounted for 88 and 48 fewer edits. Cutting halfway through the
vertical overlap with neighbors yielded 510 and 308. For both scans the
full PAGE rectangles and polygons gave the same aggregate Zig scores.

### Shaded paper

On Pistoris 0010 a dark region inside a bright sheet was treated as a
film divider. Checking for paper crossing the shadow on both sides
increased the matches at 0.50 from 24 to 33 of 33 and at 0.75 from
zero to eight. The remaining 52 development pages kept their boxes.
Recovering shaded paper alone increased character errors from 870 to 898.
The original line contrast stretch turned the darker paper into ink.

Estimate paper locally in half-height strips and interpolate the white
point before cleaning lines with sustained illumination differences. On
Pistoris the combined change reduced character edits to 595 (44.78% to
30.62% CER) and word errors from 285 to 280 (83.33% to 81.87% WER).
Native scored 652 and 241. Two extra detections along the top of the
shadow remain.

Across the five affected development scans, edits fell from 3,125 to
2,744 (33.56% to 29.47% CER) and word edits from 1,157 to 1,152
(76.57% to 76.24% WER). No exact pages or regressions. Of 381 fewer
character errors, 104 came from shorter erroneous readings of unannotated
scanner labels on Glauber and both Praetorius pages. Calvi improved by
two edits. Single runs on a shared host took 11.12 and 14.50 s with
63.4 and 64.3 MiB peaks. The wider Pistoris crops increase inference work.
The 1,095 KORIE development fields kept identical geometry and none
triggered the new illumination correction.

### Independent TIFF volumes 67–68

Both remaining middle TIFFs had matching PAGE files. Verify the files
against pinned upstream Git blobs and keep the reader settings unchanged.
Both Zig builds produced the same boxes and page scores, with 45 matches
at 0.50 and 27 at 0.75 for 56 annotations.

| TIFF stem | Zig edits | Native edits | Zig word errors | Native word errors |
|---|---:|---:|---:|---:|
| weigel_gnothi02_1618_0016 | 349 | 259 | 180 | 147 |
| witzstat_buchszbaum_1540_0021 | 195 | 218 | 123 | 114 |

Over 2,265 characters and 379 words, Zig scored 24.02% CER and 79.95%
WER versus 21.06% and 68.87% native. Neither engine produced an exact
page. Zig took 2.88 and 3.24 s with 49.1 and 50.6 MiB peaks. Native
took 3.35 s with a 147.6 MiB host process peak. This completes the
middle TIFF sample. These two scans now enter development.

### Marginal ink across word spaces

Commit ec9c45f measures the support of small marks separately from a
neighboring word. It retains a wider grouping for fields and detached
punctuation. A single tighter gap threshold removed an ellipsis on
Bebel 0176 and was rejected. The final version kept the Bebel boxes.

Across 55 development scans, 322 of 1,854 boxes changed. Matches to
1,945 annotations rose from 1,535 to 1,550 at IoU 0.50 and from 868 to
922 at 0.75. No page lost matches at either threshold. Run the automatic
reader without deskew on **all 48 pages whose boxes changed**, with the
same model and settings as above. These are paired development results.

| Metric | Before | After | Pages improved / tied / worse |
|---|---:|---:|---:|
| Character edits over 73,634 | 22,287 (30.27%) | 21,831 (29.65%) | 39 / 3 / 6 |
| Word edits over 12,353 | 9,116 (73.80%) | 9,007 (72.91%) | 32 / 9 / 7 |
| Exact pages | 0 | 0 | 0 / 48 / 0 |
| Total reader seconds | 143.16 | 152.31 | |
| Peak child MiB | 80.0 | 80.0 | |

The six character regressions were Estor (+11), Boeschenstain (+7),
Heyden (+5), Reinkingk 0151 (+5), Trota (+3) and Basilius (+2).
Inspection of the crop edges on all nine pages with either metric worse
showed specks, margin rules and background. No missing word was apparent.
On Estor, two trims removed only one or two ink pixels, yet changed
readings within the retained words. Investigate input alignment sensitivity.
The gain of 456 net edits includes all 33 extra errors on those six pages.
See also [held-out Korean receipt fields](korie.md#marginal-specks-near-word-spaces).

### Page edges during deskew

Page deskew now extends the nearest edge sample outside the source.
Filling corners with white had generated high-contrast edges against
dark film. Explicit fill in the general rotation API remains unchanged.

On the 55 development pages, 11 rotated with the existing opt-in
`--deskew` setting. Compare all 11, including unchanged predictions.
At IoU 0.50 matches rose from 344 to 345 and at 0.75 from 168 to 170.
Detected boxes fell from 439 to 438. Over 22,550 characters and 3,724
words, edits fell from 5,195 to 5,086 (23.04% to 22.55% CER) and word
errors from 2,505 to 2,496 (67.27% to 67.02% WER). No exact pages.
Five pages improved in CER and five tied. Hohberg 0601 regressed by
eight character edits and one word edit with unchanged match counts.
A marginal mark became a separate reading and text within lines changed.
Zig took 45.25 and 28.12 s with 77.1 MiB peaks under variable load.
These timings do not establish a speedup.

Two angle experiments remain outside production. Counting projection
votes beyond the canvas corrected an off-center synthetic line from
−1.6° to −3.4° for a slope of −1/16. With edge extension the combined
change saved 545 character edits on the 16 affected pages, but Heyden
lost 46 as pairs merged. Refining angles with full-resolution grayscale
projection differences raised Hohberg 0601 from 1,348 to 4,317 edits.
Investigate the stability of the column cut under small rotations before
changing angle selection. Deskew remains opt-in.

## Divider stability under rotation

On Hohberg 0601 the old search could follow at most 28 pixels of
horizontal drift in 3,447 active rows. At 0.6° deskew the rule moves
about 40 pixels. Only 49 of 200 samples at the old winning slope
had clear margins, below the 90 needed. Searching farther when the
first pass fails recovers 100 clear samples. An unconditional wider
search moved a valid split at 0.5° and cost 11 character edits, so
the second pass keeps validated cuts intact.

Using the same experimental angle refinement on both sides at 0.6°,
detections went from 57 to 125 and one-to-one matches at IoU 0.5
from 0 to 96. Only 18 matched at 0.75. Character edits fell from
4,317 to 1,727 of 5,605 (77.02% to 30.81% CER), word edits from 886
to 670 of 913 (97.04% to 73.38% WER). Neither reading was exact.
Wall time was 7.00 and 8.74 s, peak RSS 89.1 and 75.1 MiB. This is
a stress test on one development page. The shipped estimator still
chooses 0.5° and produces fewer errors there (1,356).

For a layout stress test, rotate the grayscale page by the negative
of each angle below with `rotatePage` and segment in auto mode.

| Correction in degrees | 0.3 | 0.4 | 0.5 | 0.55 | 0.6 | 0.65 | 0.7 | 0.8 | 0.9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous boxes | 125 | 124 | 124 | 60 | 57 | 55 | 57 | 60 | 58 |
| Two-pass boxes | 125 | 124 | 124 | 127 | 125 | 129 | 126 | 127 | 125 |

The nine layout runs took 9.14 and 8.91 s wall time, 5.89 and 5.88 s
CPU, and peaked at 37.6 MiB each. Host load varied. All 55 original
auto layouts and the 11 rotated by the production estimator retained
identical boxes in reading order. No default accuracy gain is claimed.

## Sloping paragraphs

A 1° slope across Boeschenstain 0002 spreads the ink across neighboring
rows. In the paragraph starting near y = 1,430 the full projection
retained about 40% of peak ink at a gap where the central third retained
only 7%. The local pass checks for repeated gaps in each third of an
unresolved band and requires consistent drift across the width. Running
it before median-height splitting cost 62 edits on Arnold, 11 on Bohse
and 75 on Estor. Running it afterwards preserves those boundaries.

Compare the auto reader at `3a78b57` with the local projection pass using
`bench/ocrd_pages.py` without deskew on `boeschenstain_gedicht_1520_0002`.
The page has 45 lines, 3,221 characters and 598 words.

| Measurement | Previous | Local projections |
| --- | ---: | ---: |
| Detections | 17 | 32 |
| Matches at 0.50 / 0.75 | 7 / 4 | 27 / 15 |
| Character edits / CER | 2,779 / 86.28% | 1,591 / 49.39% |
| Word edits / WER | 578 / 96.66% | 521 / 87.12% |
| Exact pages | 0 | 0 |
| Wall seconds / peak MiB | 2.83 / 72.8 | 4.85 / 63.7 |

The reader now processes 15 extra lines. The timings include recognition
on a contended machine. Native Tesseract made 810 character and 430 word
errors. Zig with opt-in deskew still does better on this page at 808
character edits. Several short paragraph endings remain joined to the
preceding line because they occupy only the left third.

The other 54 default layouts, all 11 deskewed layouts and 1,267 KORIE
fields across offsets 0, 5, 8, 3, 1, 2 and 4 retained identical geometry.
Only changed default pages were reread for this development comparison.

### First TIFF comparison

After freezing both segmentation changes, use the lexicographically
first TIFF in each of the same six volumes as the independent geometry
check. Arnimb has just one TIFF, so its 0029 is a repeat. It had 56
character and 41 word errors in both Zig builds versus 48 and 28 native.
The five additional pages below are a same-volume check. Use the pinned
Fraktur model and `bench/ocrd_pages.py` in auto mode without deskew.
The builds compared the source at `c5c330a` and both layout changes
before rebasing onto the independent card-strip work.

| Page | Zig character edits before / after | Native | Zig matches at 0.50 / reference |
| --- | ---: | ---: | ---: |
| Aepinus 0006 | 269 / 269 | 98 | 16 / 18 |
| Alberti 0007 | 227 / 227 | 103 | 19 / 28 |
| Arnold 0010 | 268 / 268 | 125 | 5 / 13 |
| Aventinus 0006 | 580 / 580 | 386 | 25 / 26 |
| Ballenstedt 00003 | 435 / 435 | 387 | 27 / 31 |

Zig text was identical on every page. Across 5,719 characters and
866 words Zig made 1,779 character and 608 word errors (31.11% CER,
70.21% WER), versus 1,099 and 496 native (19.22%, 57.27%). No exact
pages. Sequential runs took 15.07 s before, 16.50 s after and 7.36 s
native. Peaks were 59.0 MiB for each Zig CLI and 245.5 MiB for Python
hosting Tesseract. The process boundaries differ. These single runs
on a shared host cannot isolate the incremental cost. Aepinus and
Aventinus had 28 and 35 detections for 18 and 26 lines respectively.

## Short closing lines on tilted pages

Compare the local pass above with `1b1b71d` on the same 55 default
layouts, 11 deskewed pages and six first TIFFs. Only the default
Boeschenstain 0002 layout changed. In four paragraphs a final line covers
too little of the page to support gaps in all three strips. Applying
the measured slope and pitch to the next line body recovers its width.
A valley in that narrower span must still separate the two rows.

Using the same full page reader and model, detections rose from 32 to
36 for 45 lines, matches at 0.50 from 27 to 31 and at 0.75 from 15 to
19. Character edits fell from 1,591 to 1,422 (49.39% to 44.15% CER).
Word edits fell from 521 to 509 (87.12% to 85.12% WER). Neither reading
was exact. Wall times were 4.85 and 7.37 s with 63.7 and 61.8 MiB peaks
on a shared host. The narrower experimental crop saved one further edit
but clipped a detached period in a synthetic test. Keep the word space
for punctuation. The opt-in deskew result remains 808 edits.

## Local alignment at recognition time

Compare `6627990` and `e51a8cf`. The splitter previously kept the gap
heights but discarded the slope once it found rows. The reader now
samples between parallel edges fitted to those gaps. It retains one
source column per output column and interpolates only vertically.
Word boxes follow the same edges over each word's horizontal span.

Boeschenstain 0002 retained 36 boxes and 31 matches at 0.50. Matches
at 0.75 rose from 19 to 27. Character edits fell from 1,422 to 1,316
(44.15% to 40.86% CER) and word errors from 509 to 500 (85.12% to
83.61% WER). Neither page was exact. The two runs took 7.37 and 3.54 s
and peaked at 61.8 and 78.6 MiB on a shared host. These timings do not
establish a speedup. One and four workers gave identical lines and text,
including 344 word boxes contained in their parent lines. No other
layout changed in the 55 default, 11 deskewed or six first TIFF checks.
No sloping boundaries were generated for 1,441 KORIE receipt fields on
offsets 0, 5, 8, 3, 1, 2, 4 and 6.

### Rotation stress test on five volumes

Use the five pages in the [first TIFF comparison](#first-tiff-comparison).
For each image from `bench.ocrd.load_page`, call `bench.unlv.tilt` with
−1.5 and +1.5 degrees separately and pass each result to
`bench.ocrd_pages.recognize`. Score the unchanged page transcription for
each rotation. This is a stress test with two views per source, not ten
independent pages. There are 11,438 reference characters and 1,732 words.
The default comparison keeps global deskew off.

| Reader | Edits / CER | Word errors / WER | Exact | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous | 6,941 / 60.68% | 1,650 / 95.27% | 0 | 15.87 | 171.1 |
| Local alignment | 6,676 / 58.37% | 1,620 / 93.53% | 0 | 15.30 | 171.1 |
| Native Tesseract | 2,363 / 20.66% | 1,034 / 59.70% | 0 | 11.93 | 220.2 |

Peaks cover Zig CLI children and the Python native host respectively.
Three readings improved. Aepinus +1.5° saved 58 character edits, Arnold
−1.5° saved four and Aventinus −1.5° saved 203. The other seven tied.
Alberti +1.5° returned one box for 28 lines. Aepinus +1.5° found seven
boxes for 18 lines. These merges precede the new sampling step.

Opt-in global deskew on the same ten views produced 8,030 character
edits (70.20% CER) and 2,018 word errors (116.51% WER), no exact pages,
36.98 s and 102.0 MiB. Six character counts improved, one tied and three
regressed. Both Arnold estimates recovered the injected angle exactly.
The two views nevertheless went from 14 and 15 detections to 41 and 46,
adding 1,054 and 1,157 character errors. Boxes span the dark film border
inside the synthetic white padding and cross rows of show-through.
Separate this border failure from angle estimation.

## Partial film inside white padding

Compare `04719ff` with `63f1a65`. On the Arnold −1.5° view after
correction, a 52-pixel white margin crossed the top film bar on both
sides. The border mask interpreted those crossings as paper. A row of
254-valued pixels ran to the edge of the otherwise white canvas. The scan
also lacks a right-hand film bar. The exposure detector now allows one
quantization step of variation in the white canvas. If the four-sided
test fails, two adjacent continuous dark bars can establish the exposure.
The original counter-tolerant test for stacked cards is unchanged.

Repeat the ten-view rotation stress test above with `--deskew`.
Character edits fell from 8,030 to 5,164 (70.20% to 45.15% CER), word
errors from 2,018 to 1,607 (116.51% to 92.78% WER). Both Arnold and
both Aventinus views improved, six tied and none was exact. Arnold went
from 41 and 46 detections to 15 and 11 versus 13 references. Runs took
36.98 and 40.83 s with peaks of 102.0 and 75.4 MiB. The ten default
layouts, 55 original pages, 11 corrected layouts and six first TIFF
layouts were unchanged. Native is still well ahead on the rotated set.

### Padding without rotation

For a separate geometry check, add 64 white pixels on all four edges
with `ImageOps.expand(image, 64, 255)` on the 55-page set. Restrict this
diagnostic to the 19 images with solid adjacent film bars as defined by
the new detector. Subtract 64 from x and y before comparing ordered boxes
to the unpadded layout. The previous reader reproduced one of 19 layouts
exactly. The new reader reproduced all 19.

For full recognition use the first five qualifying pages in filename
order, with the same Fraktur model and auto mode without deskew.
All five improved over the previous Zig reader. No exact pages.
The sample has 11,271 characters and 1,932 words.

| Page | Previous edits | New edits | Native edits |
| --- | ---: | ---: | ---: |
| Arnold 0114 | 3,071 | 2,220 | 3,285 |
| Blumenbach 0048 | 356 | 43 | 36 |
| Dannhauer 0113 | 1,263 | 979 | 304 |
| Estor 0119 | 572 | 316 | 104 |
| Heyden 0013 | 237 | 178 | 117 |

| Reader | CER | Word errors / WER | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| Previous | 48.79% | 1,603 / 82.97% | 26.29 | 65.3 |
| New | 33.15% | 1,272 / 65.84% | 16.17 | 65.3 |
| Native Tesseract | 34.12% | 1,204 / 62.32% | 17.54 | 198.7 |

The aggregate CER advantage over native comes entirely from Arnold,
the largest page. Native won the other four and the overall word score.
Peaks are process high-water marks for the CLI children and the native
Python host. Single runs under variable load give limited timing evidence.

## Tilted film and enclosed calibration strips

Repeat the [five-volume stress test](#rotation-stress-test-on-five-volumes)
with the same model, image bytes, scoring and native readings. The
default and deskew baselines are the previously recorded readers above.
These are synthetic rotations of real scans. They measure sensitivity
to canvas geometry and give no estimate of the frequency in production.

The white triangles inside a tilted exposure leaked into both paper
projections. Cropping just the exterior whitespace still returned one
box on Alberti +1.5°. Trace the transition from canvas to film and check
the slopes of adjoining edges for perpendicularity. A short interruption
also needs two parallel bars. Flood from the exposure perimeter even
when neither axis trims a whole band. Estimate the angle on surviving
ink and shear the binary mask in place. The resulting line polygons
sample the original grayscale image. Full-page deskew stays opt-in.

On Arnold 0010 the exterior flood stopped at a bright calibration strip.
Removing small regions fully surrounded by border-connected film saved
42 and 41 default edits. With deskew, the changed line-height distribution
also merged rows on the negative rotation, losing two matches at 0.50
despite saving seven character edits and twelve word errors. The drop
capital remains a challenge.

For line geometry, rotate the four corners of each source reference box
about the original image center, translate to the padded center and
round outward. Count matches against these 232 boxes in source space.

| Mode | Detections | Matches at 0.50 | Matches at 0.75 |
| --- | ---: | ---: | ---: |
| Default before | 229 | 102 | 6 |
| Default after | 270 | 175 | 94 |
| Deskew before | 308 | 108 | 48 |
| Deskew after | 262 | 182 | 104 |

| Reader | Edits / CER | Word errors / WER | Exact | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default before | 6,676 / 58.37% | 1,620 / 93.53% | 0 | 15.30 | 171.1 |
| Default after | 3,443 / 30.10% | 1,217 / 70.27% | 0 | 39.35 | 70.2 |
| Deskew before | 5,164 / 45.15% | 1,607 / 92.78% | 0 | 40.83 | 75.4 |
| Deskew after | 3,409 / 29.80% | 1,192 / 68.82% | 0 | 37.00 | 78.0 |
| Native Tesseract | 2,363 / 20.66% | 1,034 / 59.70% | 0 | 11.93 | 220.2 |

All ten default readings improved in both metrics. Eight deskewed
readings improved and two tied. Default recognition now processes
more text and took substantially longer. Timings include variable
machine load. Memory is the CLI child high-water mark for Zig and
the native Python host for Tesseract. All 55 original page layouts,
11 deskew controls, six first TIFF layouts and the 19 unrotated
padding controls retained identical ordered boxes.

### Divider validation on another five pages

Use the five pages from [padding without rotation](#padding-without-rotation)
with `tilt(image, 1.0)` in place of the 64-pixel border. Use default
auto layout and the same model. This is a development comparison.
Removing the calibration strip changed the sampled projection rows on
Arnold 0114. A rising flank at the search limit exceeded 90 votes and
widened the proposed divider to 24 pixels. Requiring a valley beyond
each additional bar restored both columns. Detections rose from 64
to 141 and character edits fell from 4,368 to 2,338 on this ablation.

| Reader | Edits / CER | Word errors / WER | Exact | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before | 6,796 / 60.30% | 1,701 / 88.04% | 0 | 22.44 | 268.3 |
| After | 3,684 / 32.69% | 1,249 / 64.65% | 0 | 18.06 | 65.0 |
| Native Tesseract | 3,236 / 28.71% | 1,097 / 56.78% | 0 | 14.65 | 179.7 |

Four improved in CER. Dannhauer tied at 929 character edits versus
328 native. All five improved in WER. The rotated recognition runs
above used the three segmentation changes on top of `9a79fe7`.

### Additional rotation check after freezing the changes

Use the next five qualifying files in the same order, Hohberg 0009,
Kant 0020, Lessing 0084, Luther 0029 and Luz 0020. Apply
`tilt(image, -1.0)` with default auto segmentation. These transformed
views were held back until after development. Their original layouts
were already in the 55-page set. There are 6,668 characters and 1,034
words. All five improved in both metrics. Native won all five in CER.

| Reader | Edits / CER | Word errors / WER | Exact | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before | 3,481 / 52.20% | 925 / 89.46% | 0 | 16.96 | 86.4 |
| After | 1,790 / 26.84% | 732 / 70.79% | 0 | 12.73 | 86.4 |
| Native Tesseract | 978 / 14.67% | 571 / 55.22% | 0 | 8.42 | 234.5 |

The last comparison interleaved the Zig executables. The child RSS
high-water mark accumulates across both, so 86.4 MiB describes the
pair. Native uses the host process. The larger drop in default runtime
on these five than on the development pages needs a controlled replay.

## Drifting borders and broken rules

Compare against `314063f` on the [original layout grid](#automatic-line-detection).
A long, nearly vertical stroke on Dannhauer moved by about 25 pixels
over 2,100 rows. No one column had the required run length. Track the
centers of thin runs after column detection, sharing the horizontal
rule walker. Reject sparse or steep trails and retain thick crossings.
Dropping the stroke can leave only flecks. Previously such a band
expanded back to the full untrimmed width.

A separate failure on Hohberg 0009 came from an isolated bottom rule.
At −1° the stroke occupied 98% of the columns. Long continuous pieces
alone accounted for 92%. Short fragments between those pieces vetoed
the entire detection. They must still align with their neighbors but
contribute no support toward the 90% minimum. The vertical change
alone cost 16 edits there and the recognizer emitted 125 characters
from the bottom rule. Keep the entire transcription in the score.

### Line-crop diagnostic on Dannhauer 0113

Use the 28 one-to-one matches at IoU 0.50, processing candidate pairs
in descending IoU order. Read the original PAGE polygons with
`bench.ocrd.crop`, then the corresponding detected rectangles without
polygon masking. Use the unmodified transcription of each matched
line. The rectangles are from the vertical trace pass. Zig uses the
same width-one line batch as `bench.ocrd`. This diagnostic omits
unmatched boxes and uses line mode instead of the page reader.
There are 1,745 characters and 307 words. No exact lines.

| Reader | Polygon edits / word errors | Rectangle edits / word errors |
| --- | ---: | ---: |
| Zig | 289 / 220 | 485 / 255 |
| Tesseract single line | 233 / 179 | 526 / 231 |
| Tesseract raw line | 231 / 183 | 384 / 224 |

Changing the crop cost Zig 196 edits. The gap to native raw line on
identical polygon inputs was 58 edits. Several rectangle readings begin
with repeated vertical bars, and their boxes extend to x = 0 across
the binding. Two more broken strokes sit outside the printed border.

### Geometry and page recognition

Only four of the 55 original ordered box lists changed. These four
pages contain 10,660 reference characters and 1,735 words. No page
was exact. Read the four in default auto mode with the Fraktur model.
The subset is selected for changed layout, so these numbers describe
the impact of the change, not an independent engine ranking.

| Page | Matches at 0.50 | Matches at 0.75 | Edits before | Edits after | Native edits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dannhauer 0113 | 23 → 28 | 5 → 17 | 979 | 819 | 331 |
| Hohberg 0009 | 25 → 25 | 15 → 15 | 483 | 389 | 239 |
| Hohberg 0601 | 107 → 107 | 89 → 93 | 1,321 | 1,195 | 2,212 |
| Luther 0029 | 23 → 24 | 21 → 22 | 248 | 244 | 258 |

| Reader | Edits / CER | Word errors / WER | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| Before | 3,031 / 28.43% | 1,261 / 72.68% | 17.70 | 76.5 |
| After | 2,647 / 24.83% | 1,206 / 69.51% | 16.38 | 67.7 |
| Native Tesseract | 3,040 / 28.52% | 1,143 / 65.88% | 11.35 | 261.8 |

All four Zig readings improved on both measures. Native had fewer
word errors overall. Peak memory covers child processes for Zig and
the Python host for native. Single timings on a busy host vary.

The ten ±1.5° layouts and six first TIFF controls retained their
ordered boxes. Of the ten ±1° development and follow-up views above,
three changed. Default edits fell from 929 to 694 on Dannhauer +1°,
595 to 488 on Hohberg −1° and 369 to 356 on Luther −1°. On those
three CER fell from 37.45% to 30.43% and WER from 85.64% to 80.41%.
Native reached 17.55% and 63.87%. None was exact. Zig took 11.70
and 13.11 seconds with process peaks of 86.4 and 85.8 MiB.

One of the 11 deskewed controls changed. Hohberg 0601 went from 124
boxes to 122. Character errors fell from 1,356 to 1,307 and word
errors from 580 to 571. The eight changed readings across these
checks all improved in both measures.
After rebasing onto `ea9a4c0`, all eight transcriptions matched
the pre-rebase results byte for byte.

## Measuring binding shadows on the exposure

Compare against `ccb660d` with the [pinned model](#binding-shadows).
The binding detector counted erased film rows against shadow coverage.
Rotation also moved its search window onto white canvas. On Dannhauer
0113 at +1°, white wedges at both edges made a dark separator look
like a shadow on contiguous paper. The resulting boxes included the
library credit and calibration scale.

Use the paper rows for binding coverage, exclude exterior white
padding from separator crossings on confirmed film, and measure the
edge band from the exposure on tilted frames. Keep the full scan
threshold for vertical dividers. A partial fix using only paper height
raised errors on that rotation from 694 to 741. Correcting the separator
alone on top of that still gave 684 character errors and 275 word
errors, ten more word errors than the baseline.

Only two of 55 original ordered layouts changed. The six first TIFF
and 11 deskew controls retained their ordered boxes, as did all 19
white padding comparisons after undoing the translation.

| Changed original | Matches at 0.50 | Matches at 0.75 | Character edits | Word edits |
| --- | ---: | ---: | ---: | ---: |
| Dannhauer 0113 | 28 → 31 | 17 → 23 | 819 → 634 | 283 → 227 |
| Luther 0029 | 24 → 26 | 22 → 24 | 244 → 233 | 173 → 169 |

The two affected originals have 3,133 characters and 551 words.
No page was exact. This is a change-selected comparison.

| Reader | CER | WER | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| Before | 33.93% | 82.76% | 5.66 | 52.6 |
| After | 27.67% | 71.87% | 4.16 | 57.7 |
| Native Tesseract | 18.80% | 64.07% | 4.50 | 261.8 |

Of ten ±1° views and ten ±1.5° views (the latter also run with
deskew), three readings changed. All three improved on both measures.

| View | Character edits | Word edits |
| --- | ---: | ---: |
| Dannhauer 0113 +1° | 694 → 511 | 265 → 240 |
| Ballenstedt 00003 −1.5° | 432 → 423 | 133 → 131 |
| Aepinus 0006 +1.5° with deskew | 207 → 196 | 109 → 95 |

### Additional page controls

Select Aepinus 0021, Dannhauer 0121, Luther 0003 and Hohberg 0011
(teil2) before scoring. Use TIFF and PAGE XML from the same pinned
collection with the default page scorer. These are new scans from
previously sampled volumes, so they test page transfer within volumes.

The four pages contain 9,110 characters and 1,525 words. All four
ordered layouts and transcriptions were unchanged. No page was exact.

| Reader | Character edits / CER | Word edits / WER | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| Before | 2,523 / 27.69% | 1,094 / 71.74% | 14.20 | 72.5 |
| After | 2,523 / 27.69% | 1,094 / 71.74% | 12.33 | 75.4 |
| Native Tesseract | 1,929 / 21.17% | 921 / 60.39% | 10.54 | 217.2 |

The new Zig runs used a small driver calling `recognizeImage` with
the same model and one worker after full CLI builds were killed.
The two changed original transcriptions matched the intermediate
CLI run exactly. Host contention, driver differences and native
in-process memory accounting preclude speed or memory conclusions.
Dannhauer 0121 and Hohberg 0011 account for 670 more character errors
than native, partly offset by gains on the other two pages.

## Binding strokes crossing the gutter

At `7304675`, pair the detected rectangles with PAGE lines by
descending overlap, each used at most once, at IoU ≥ 0.50. Compare
the paired reference polygon crops and plain detected rectangles
using the same line readers as above. The rectangles exclude the
page reader's later cleanup. These measurements isolate crop effects
and exclude unpaired lines.

| Page | Pairs | Zig polygon / rectangle edits | Tesseract raw polygon / rectangle edits |
| --- | ---: | ---: | ---: |
| Dannhauer 0121 | 38 | 295 / 607 | 261 / 504 |
| Hohberg 0011 | 39 | 333 / 585 | 316 / 506 |

On Dannhauer the second binding stroke wanders across the nominal
98-pixel band. Only 41% of paper rows have edge ink and a clear
49-pixel gutter there. Moving the boundary to 105 gives 84%.
For dense margins that fail the original isolation check, search up
to one vertical stroke width inward. Require a single offset with
a full clear gutter on at least three quarters of the paper rows.
Keep the original check against cutting through ink.

Two layouts changed across 55 original scans and the four additional
page controls. Both readings improved. No changed page was exact.
The six first TIFFs, 11 deskew controls and 30 rotated readings
retained their ordered boxes.

| Page | Matches at 0.75 | Character edits | Word edits | Native character / word edits |
| --- | ---: | ---: | ---: | ---: |
| Dannhauer 0121 | 21 → 30 | 754 → 539 | 326 → 282 | 408 / 254 |
| Meyfart 0022 | 3 → 14 | 463 → 336 | 146 → 113 | 316 / 105 |

The four additional pages now serve as development controls. CER
fell from 27.69% to 25.33% and WER from 71.74% to 68.85%, with zero
exact pages throughout. The full page reads took 12.33 and 15.40
seconds, peaking at 75.4 and 75.6 MiB. Meyfart took 1.98 and 1.73
seconds with a 38.7 MiB peak in both runs.

On Dannhauer 0121, Meyfart 0022 and Luther 0029, four alternating
segmentation trials gave median CPU times of 0.641 and 0.710 seconds
for the three pages together. Eight more paired trials gave 0.831
and 0.840 seconds, with median elapsed times of 1.193 and 1.138
seconds. The search adds work on crowded edges. The host was under
memory pressure and these timings do not establish a throughput gain.

## Separate border and binding crease

On Hohberg 0011, a neighboring page border near x = 25 concealed a
broken binding crease around x = 185. After clearing the outer band,
1,188 rows supported the crease. Bridging gaps up to the threshold
window covered 3,509 of 3,797 rows. The first attempt at a second
trace also fragmented a printed border on Dannhauer 0113, dropping
matches at IoU 0.75 from 23 to 20. Requiring a separate corridor and
its own sustained gutter restored the original ordered boxes there.

Against `932e1da`, the 55 originals, six first TIFF controls, 11
deskew checks and 30 rotated views retained their ordered layouts.
Only Hohberg changed on the four additional pages. The detected count
went from 46 to 45 for 46 annotated lines. Matches stayed at 39 at
IoU 0.50 and increased from 30 to 31 at 0.75. Character errors fell
from 795 to 713, and word errors fell from 378 to 353. Native still
leads on this page with 471 character and 279 word errors.

Across the four pages, CER went from 25.33% to 24.43%, WER from
68.85% to 67.21%, with zero exact pages and no regressions. The two
runs took 15.40 and 12.31 seconds with peaks of 75.6 and 76.2 MiB.
These single timings on a busy host cannot establish a speedup.

## Fragmented horizontal rules

Compare to `131ba85`. A slightly curved horizontal rule can span many
rows. Removing long straight runs erases some portions and leaves
short fragments elsewhere. On Dannhauer 0113 the upper heading rule
lost 94 occupied columns at that step. Two spurious lines produced
157 and 103 characters. Both printed rules are visible in the scan.

For a fragmented band require the full height to fit within two
rule thicknesses, at least three quarters of its columns occupied,
and a connected stroke spanning at least 20 times the band height.
Reject tall adjoining strokes and gaps wider than twice the height.
That last check deliberately leaves some false positives, including a
rule on Hohberg 0011 separated from marginal ink by a 237-pixel gap.

The 55 originals, four additional pages, six first TIFFs, 11 deskew
controls and 30 rotated views produced nine changed readings. Each
removed box was visually checked against the source image. The scores
below include repeated views and describe the changed subset only.

| Changed reading | Character edits | Word edits |
| --- | ---: | ---: |
| Bernd 0021 | 201 → 132 | 59 → 58 |
| Dannhauer 0113 | 634 → 378 | 227 → 219 |
| Dannhauer 0121 | 539 → 398 | 282 → 274 |
| Hohberg 0011 | 713 → 653 | 353 → 353 |
| Hohberg 0601 with deskew | 1,307 → 1,251 | 571 → 570 |
| Kant 0020 −1° | 393 → 307 | 105 → 104 |
| Ballenstedt 00003 | 435 → 439 | 134 → 130 |
| Ballenstedt −1.5° with deskew | 423 → 430 | 129 → 128 |
| Ballenstedt +1.5° with deskew | 447 → 455 | 120 → 119 |

All surviving lines matched byte for byte, in order. On Ballenstedt,
the first detection was a double horizontal rule above the title.
The new output starts with the exact title in all three views. The
PAGE transcription puts footer lines ahead of the main body. In the
original scan, minimum edit alignment paired 12 characters of the
spurious first line with reference characters. Removing that line
increased the measured character errors by four. Retain all three
regressions in the score and leave PAGE order unchanged.

| Reader | CER | WER | Exact pages | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before | 24.74% | 61.30% | 0/9 | 29.11 | 76.3 |
| After | 21.58% | 60.53% | 0/9 | 28.32 | 76.3 |
| Native Tesseract | 24.33% | 57.43% | 0/9 | 21.91 | 236.7 |

The net change is 649 fewer character edits and 25 fewer word errors
over 20,585 characters and 3,230 words. Native had fewer character
errors on seven of the nine readings. The aggregate reverses mainly
because of Hohberg 0601. Both Zig runs used the same single-worker
driver. Peak memory is the process high-water mark across the run.

## Combined replay on the four additional pages

Repeat the [additional page controls](#additional-page-controls) from
`ccb660d` through `94db936`. Keep the original input order, model,
one worker and default mode. The scans were used for development after
the initial run. There are 9,110 characters and 1,525 words.

| Page | Character edits | Word edits | Native character / word edits |
| --- | ---: | ---: | ---: |
| Aepinus 0021 | 162 → 162 | 114 → 114 | 192 / 120 |
| Dannhauer 0121 | 754 → 398 | 326 → 274 | 408 / 254 |
| Luther 0003 | 812 → 812 | 276 → 276 | 858 / 268 |
| Hohberg 0011 | 795 → 653 | 378 → 353 | 471 / 279 |

Two transcriptions improved and two were identical. No page was exact.
Zig CER fell from 27.69% to 22.23% and WER from 71.74% to 66.69%.
Native Tesseract scored 21.17% and 60.39%. The two Zig runs took 14.20
and 10.87 seconds with process peaks of 72.5 and 71.1 MiB. Both used
the full CLI. The final CLI reproduced the smaller driver's four
transcriptions byte for byte. Native took 10.54 seconds with a 217.2
MiB host peak. Host load varied.

## Page divider controls

Check the [enclosed stem change](korie.md#enclosed-stems-and-page-dividers)
by hashing cleaned rectangular crops on the 75 historical controls.
Six of 2,169 changed. This check excludes 260 nonrectangular crops.
Score all four affected original pages with the German Fraktur model,
auto segmentation, one worker and greedy decoding. Check the original
PNG pixels against the source scan before reading.

| Page | Character errors before / after | Word errors before / after |
| --- | ---: | ---: |
| Meyfart 0022 | 336 / 337 | 113 / 112 |
| Reinkingk 0151 | 901 / 899 | 352 / 351 |
| Schiller 0024 | 195 / 192 | 94 / 94 |
| Weigel 0016 | 343 / 342 | 172 / 171 |

Across 6,429 characters and 1,054 words, CER moved from 27.61% to
27.53% and WER from 69.35% to 69.07%. Native scored 21.29% and
59.68%. None was exact. Elapsed times were 10.49, 9.86 and 7.97 s.
Observed child peaks for Zig were 56.0 and 55.1 MiB, with a 149.6 MiB
native host peak. Some differences on Reinkingk, Schiller and Weigel
involve calibration marks, so the small net change is weak evidence.
On Meyfart the first letter of a marginal note was being erased.
Keeping it changed the prefix from `/e Haſſer` to `Hie Haſſer` against
`die Haſſer`. The extra page character error includes a punctuation
change farther along the same merged line. The reader still interleaves
the marginal note with the main column.

## Paper edges and short labels

The right border of Hohberg 0011 had already lost 187 scanner columns
when the crease detector treated it as an interior margin. The crease
had 861 supporting rows and covered 1,521 of 3,797 rows including
short gaps. Keep the measured paper bounds and use the straight rule
length near a trimmed edge, with inferred gaps capped at observed ink.

This change alone made Hohberg 0009 worse (389 to 424 character errors).
It exposed a curved rule with a 48-pixel break. Across large breaks
require a complete elongated stroke in each field to protect nearby
labels. Arnimb also went from 56 to 57 errors. The horizontal projection
split a short page number where only the stems remained. Follow stems
through shallow dips with continuous ink, excluding dividers spanning
both bodies. Without that exclusion a deskewed crop on Hohberg 0601
gained an error where a divider reached the bottom of the region.

Compare ordered line geometry on 75 historical inputs. Six originals
and one rotation changed. All 1,786 KORIE field layouts stayed identical.
Read the six changed originals with deu_latf, auto segmentation, one
worker and greedy decoding. These are selected development pages.

| Page | Character errors before / after | Word errors before / after |
| --- | ---: | ---: |
| Arnimb 0029 | 56 / 53 | 41 / 39 |
| Calvi 0013 | 322 / 319 | 123 / 122 |
| Heyden 0013 | 178 / 175 | 87 / 86 |
| Hohberg 0009 | 389 / 346 | 206 / 200 |
| Hohberg 0011 | 653 / 548 | 353 / 338 |
| Petrarca 0012 | 224 / 195 | 126 / 120 |

Across 8,854 characters and 1,374 words, CER fell from 20.58% to
18.48% and WER from 68.12% to 65.87%. Native Tesseract scored 14.05%
and 54.59%. No page was exact. Of 181 reference lines, matches rose
from 135 to 143 at IoU 0.50 and 70 to 76 at 0.75. Detections fell
from 180 to 176. Single runs took 11.18, 11.66 and 9.80 s respectively.
Zig child high-water marks were 73.9 and 70.9 MiB across the runs.
The native host peaked at 213.0 MiB. These are cumulative process
measurements and timing varied with concurrent work.

On Aventinus 0006 at −1.5°, errors fell from 558 to 548 characters
and 212 to 211 words. Separately check 31 deskewed or tilted views.
Read all nine where geometry changed at any point in development.
Character errors fell from 3,985 to 3,945 and word errors stayed at
1,726. None was exact. Four views improved on characters, five tied.
Hohberg 0009 at −1° gained two word errors despite seven fewer character
errors. The changes are confined to the ornament and title, including
an extra isolated vertical bar. Keep this case for testing separation
of decorations from headings.

## Isolated pairs below the stack threshold

Two neighboring rows can overlap enough to measure less than 2.15
times the median line height. On Hohberg 0009 the title and subtitle
occupied 163 pixels against a median of 85. The gap had 93 ink pixels
against peaks of 1,052 and 384. Compare the valley with the weaker
peak, check for continuous stems and measure the vertical extent of
ink in each column. Only test an original band as an isolated pair.
Reapplying this test inside a previously split stack divided an
ornament and raised errors from 346 to 369. The column check also
avoids reading a sloping border above the Dannhauer 0121 heading,
which cost 69 characters in an earlier trial.

Of the same 75 inputs, 11 originals and three rotations changed.
Score all affected originals against the unchanged full references,
with the same reader settings as above.

| Page | Character errors before / after | Word errors before / after |
| --- | ---: | ---: |
| Aepinus 0006 | 269 / 242 | 117 / 111 |
| Ballenstedt 00003 | 439 / 430 | 130 / 127 |
| Basilius 0008 | 435 / 420 | 238 / 238 |
| Benner 0015 | 210 / 172 | 105 / 101 |
| Euler 0031 | 278 / 195 | 85 / 70 |
| Hohberg 0009 | 346 / 325 | 200 / 201 |
| Hohberg 0601 | 1,195 / 1,159 | 544 / 541 |
| Luther 0003 | 812 / 733 | 276 / 276 |
| Osiander 0008 | 159 / 136 | 122 / 117 |
| Pinder 0041 | 594 / 519 | 259 / 256 |
| Rhegius 0014 | 259 / 235 | 126 / 125 |

| Reader | CER (20,663 chars) | WER (3,310 words) | Exact | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before | 24.18% | 66.53% | 0 | 23.50 | 77.2 |
| After | 22.10% | 65.35% | 0 | 24.79 | 70.4 |
| Native Tesseract | 27.18% | 65.74% | 0 | 18.76 | 240.9 |

These are single readings with cumulative child or native host peaks.
Hohberg 0601 alone accounts for 1,053 of the 1,050 character lead
over native. The selection depends on geometry changes and cannot
establish a general lead. Of 425 reference lines, matches rose from
369 to 380 at IoU 0.50 and 255 to 265 at 0.75. Detections rose from
423 to 435.

### Rotation and receipt regressions

* Ballenstedt at ±1.5° saved 19 characters and one word combined.
  Alberti at +1.5° cost six characters and five words. The newly read
  last sentence and footer reduced errors on those lines from 46 to
  12, but the unchanged noise below now aligns differently against
  the page ending. Deskewing this view saved 20 characters and one word
  compared with the previous deskewed reader.
* Including that deskewed view, four of the 31 extra controls changed.
  Character errors rose from 3,261 to 3,325 and word errors from 1,154
  to 1,184. Heyden and Hohberg 0009 saved 41 and seven characters
  respectively but cost one and four words. On the original Hohberg
  title alone, character errors fell from 44 to 22 and word errors
  from 11 to nine. The subtitle crop still includes left-margin noise.
* Arnold 0114 at +1° cost 132 characters and 26 words. Reading the
  right-column notes as four lines instead of two reduced errors from
  188 to 109 characters against their own four annotations. The reader
  emits the left column first while the reference switches columns
  around the notes. Keep the page regression in the totals. The local
  comparisons diagnose alignment effects only.
* One of 1,786 KORIE fields changed. On IMG00402 the first product
  code separated from the Korean text beneath it. Both lines are
  visible and only the code is in the reference. Errors stayed at 40
  characters and rose from eight to nine words. None of these changed
  rotations, extra controls or receipt readings was exact.

## Vertical support at line margins

On Hohberg 0009 the subtitle begins at x=976. Eleven columns of
scattered marks near x=0 occupied 14 of the 55 rows. This barely
passed the quarter-height minimum for an upright. Count consecutive
ink-bearing rows for vertical support. The crop now begins at x=960,
removing a false prefix and saving six character errors. The horizontal
support test for dashes is unchanged.

Compare ordered geometry on the same 75 inputs. On the 43 affected
originals, 115 boxes changed and their combined area fell from 11.61
to 9.93 megapixels. Of 1,611 reference lines, matches increased from
1,331 to 1,339 at IoU 0.50 and from 802 to 824 at 0.75. Neither count
declined on any page. Both runs detected 1,523 lines.

Read all 43 originals using the same settings and full references.
The 72,301 characters and 12,090 words include all marginalia.

| Reader | Character edits | CER | Word edits | WER | Exact | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 18,814 | 26.02% | 8,565 | 70.84% | 0 | 86.60 | 78.2 |
| After | 18,527 | 25.62% | 8,480 | 70.14% | 0 | 89.79 | 78.2 |
| Native Tesseract | 19,380 | 26.80% | 8,035 | 66.46% | 0 | 86.24 | 240.9 |

These totals combine cached and new single readings under varying load.
Peaks are child or native host high-water marks. The pages are selected
development cases. Two large native losses on Arnold 0114 and Hohberg
0601 exceed the aggregate Zig advantage on characters. Zig still has
445 extra word errors.

Character edits improved on 31 pages, tied on seven and worsened on
five. Word edits improved on 23, tied on 16 and worsened on four.
Review all seven pages with an increase on either metric. The 15 changed
margins contained marks, shadows and neighboring ink. No target-line
text was visibly cut. A changed crop can still alter predictions
inside the line. On Bohse a change at the left edge affected the last
letter of a word near the middle, and a rose border still generated text.

| Page | Change in character edits | Change in word edits |
| --- | ---: | ---: |
| Bohse 0021 | +4 | +1 |
| Glauber 0032 | +6 | +1 |
| Luther 0029 | −4 | +1 |
| Rhegius 0014 | +1 | 0 |
| Rollenhagen 0011 | +1 | 0 |
| Schiller 0024 | −1 | +1 |
| Silesius 0021 | +3 | −1 |

On the five affected rotations, errors fell from 1,283 to 1,257
characters and 494 to 482 words. None regressed or was exact. One
of 1,786 KORIE fields changed. A clipped pair of marks after 600
stopped producing a colon. Character errors fell from 16 to 15 and
word errors from 11 to ten on that field.

## Matched line diagnostics on three word-error regressions against native

Use the three largest word gaps from the 43 originals in the previous
comparison. Match annotation and detection rectangles one to one in
descending IoU order at 0.50 or higher, breaking ties by decreasing
reference and detection index. This gives 31/45 Boeschenstain lines,
50/61 Reinkingk lines and 32/37 Wecker lines. The counts agree with
maximum cardinality on each page. Keep the same 113 pairs, 6,787
characters and 1,194 words for every comparison. Read each annotated
polygon on white and its corresponding detected rectangle independently.
This diagnostic omits unmatched lines, reading order and polygon-based
alignment of detected lines. Keep the complete page scores above.

| Reader | Polygon char / word errors | Exact lines | Rectangle char / word errors | Exact lines |
| --- | ---: | ---: | ---: | ---: |
| Zig greedy | 1,272 / 897 | 6 | 1,608 / 935 | 2 |
| Zig beam 5 | 1,253 / 880 | 6 | 1,618 / 933 | 2 |
| Native Tesseract raw line | 947 / 735 | 5 | 1,377 / 847 | 6 |
| Native Tesseract single line | 2,916 / 904 | 6 | 2,941 / 895 | 8 |
| Zig greedy with experimental area filter | 1,265 / 899 | 6 | 1,614 / 935 | 2 |
| Same filter with sharpening | 1,297 / 904 | 6 | 1,633 / 942 | 2 |

Zig greedy took 24.5 and 28.3 seconds on the two sets, beam five 28.0
and 30.2, native raw 3.6 and 4.2. Child peaks reached 41.6 MiB for
Zig and the native host reached 114.5 MiB. One worker, one batch per
page, same deu_latf model. Zig includes process startup and model
loading per batch. Native uses tesserocr. Compare quality separately
for the two native segmentation modes.

On Reinkingk alone the two Zig greedy readings cost 424 and 608
characters versus 263 and 494 in native raw mode. Across all three
pages, RapidFuzz character edit operations counted 341 deleted spaces
and ten inserted spaces on Zig polygons versus 287 and 12 in native
raw mode. Beam five reduced deletions to 325 but raised insertions to
16. On rectangles beam five raised space insertions from 43 to 72.

A separate prototype quantized area boundaries to sixteenths of a
source pixel and copied the top-left sample near the bottom and right
edges. Compare the area filter alone against Leptonica pixScaleAreaMap,
then with its 3×3 unsharp mask against pixScale. On the 54 KORIE offset
seven fields taller than 48/0.7, scale to 48 rows and nearest proportional
width. Both comparisons matched all 354,912 grayscale pixels. This does
not cover every reduction ratio or the rest of the input transform.
Neither variant improved the combined rectangle scores. Keep the
existing filter and greedy default.

## Deskew and marginal note recovery

Previously a candidate skew could project ink beyond the working image
and lose votes. The same synthetic line with slope −1/16 gave −1.6°
at the upper edge and −3.4° farther inside. Reserve the maximum vertical
displacement on each side and round scalar and vector projections
consistently. The edge estimate is now −3.4°. Reject negative or
nonfinite limits and bound the search to a half turn.

On Reinkingk 0151 the projection fix alone moved the estimated angle
from −0.3° to −0.6°. Character errors fell from 882 to 731 but the
margin detector missed the notes. A short paragraph ending interrupted
the three aligned right edges. Allow one inset among four consecutive
lines and require the notes to cover at least half the affected height.
Without the coverage check, scattered marks on Lied 0006 produced nine
false notes. The recovered column reduced Reinkingk to 520 errors.
Projecting the body independently then separated two merged lines and
reduced errors to 433. The extra projection retains existing sloped
boundaries and only replaces rectangular rows if it recovers more lines.

Compare 75 historical inputs. With deskew disabled, all ordered layouts
and all 1,786 KORIE field layouts remained identical. With deskew enabled,
nine originals changed rotation and box geometry. Read those nine with
the same model, one worker and greedy decoding. These are development
comparisons. The default remains unchanged.

| Page | Estimated degrees before / after | Character errors before / after | Word errors before / after |
| --- | ---: | ---: | ---: |
| Aepinus 0006 | 0.3 / 0.6 | 242 / 193 | 111 / 93 |
| Brenz 0046 | 0 / 0.5 | 188 / 125 | 76 / 63 |
| Heyden 0013 | 0.5 / 1.0 | 146 / 174 | 72 / 79 |
| Kistler 0021 | 0 / 0.5 | 527 / 390 | 212 / 205 |
| Luther 0003 | −0.6 / −0.9 | 786 / 803 | 272 / 272 |
| Meyfart 0022 | 0.2 / 0.5 | 337 / 331 | 112 / 107 |
| Reinkingk 0151 | −0.3 / −0.6 | 882 / 433 | 350 / 303 |
| Schiller 0024 | 0 / −0.4 | 191 / 171 | 95 / 89 |
| Wecker 0017 | −0.9 / −1.0 | 278 / 269 | 225 / 211 |

For 12,329 characters and 2,136 words, CER fell from 29.01% to 23.43%
and WER from 71.40% to 66.57%. Native Tesseract automatic page mode
scored 24.84% and 63.67%. None was exact. A second run alternating the
order of the two Zig binaries reproduced every transcription. Elapsed
time was 23.35 and 22.28 s, user CPU 15.85 and 15.36 s, and peak RSS
54.0 and 53.1 MiB. Instructions retired fell from 205.8 to 196.3 billion.
Native readings from separate runs totaled 14.51 s with a cumulative
240.9 MiB host peak.

The geometry tradeoff matters. Detections rose from 283 to 292 for 298
references. Matches rose from 241 to 254 at IoU 0.50 but fell from 138
to 110 at 0.75. The source rectangle encloses the four rotated corners,
so even a small additional angle can increase the height of a long line.
Heyden lost three matches at 0.50 and now has a short extra band below
the illustrated initial. Luther kept 30 matches at 0.50 but lost ten
at 0.75. Inspect the source ink bounds and the separated bands before
broadening the use of deskew.

### Source bounds after deskew

Compared 7b04965 and 3f92628 on all 19 originals where deskew rotates
the image in the 65-page development pool. The classical segmenter now
projects the ink in each assigned row before restoring the requested
vertical margin. The reader retains its padded crops and word boxes.
The production segment command agreed with the Zig API on every page.

| Sample | Reference lines | Detections | Matches at 0.50 | Matches at 0.75 |
| --- | ---: | ---: | ---: | ---: |
| All 19 rotated originals | 699 | 697 | 569 → 589 | 283 → 464 |
| Nine with changed angles above | 298 | 292 | 254 → 260 | 110 → 206 |

No page lost matches at 0.50. At 0.75 Bürger went from 2 to 1 and
Reinkingk from 40 to 39. The Bürger example near y=1463 has a short
printed line inside a wider annotation. The Reinkingk example near
y=781 has overlapping vertical extents with both neighbors. Inspection
showed the tighter boxes still enclosed the print in these examples.
Including neighboring ink from the padded rows in the projection only
raised the total to 311 at 0.75.

Alternating the segment binaries on the 19 scans took 6.73 and 5.16 s
elapsed, 3.98 and 4.01 s user CPU, 37.7 and 37.0 MiB peak RSS and
41.53 and 41.63 billion retired instructions. Wall time varied under
load. All nine transcriptions remained identical at 23.43% CER, 66.57%
WER and zero exact pages. Full read JSON including word coordinates
matched on Heyden and Reinkingk. The extra Heyden band and Luther's
803 character errors remain recognition and layout follow-ups.

### Staggered lines sharing a projection band

Check the 75 historical layouts without deskew, the 19 originals with
active deskew and 1,786 receipt fields. Only the three historical
layouts below changed. Each gained one detection. Compare the same
single-threaded deu_latf page reader before and after the split.
The previous source-bound change left reader crops untouched.

| Page | Deskew | Matches at 0.50 / 0.75 | Character errors | Word errors |
| --- | --- | --- | ---: | ---: |
| Historia 0009 | off | 28 / 20 → 28 / 20 | 395 → 385 | 198 → 198 |
| Luther 0003 | on | 31 / 26 → 33 / 27 | 803 → 810 | 272 → 273 |
| Reinkingk 0151 | on | 56 / 39 → 57 / 40 | 433 → 424 | 303 → 302 |

CER fell from 29.08% to 28.86% on 5,609 characters. WER stayed at
81.80% on 945 words. No page was exact. Alternating the builds took
7.70 and 7.25 s elapsed, 6.13 and 6.06 s user CPU, 59.3 and 58.7 MiB
peak RSS and 86.14 and 86.17 billion retired instructions.

The Luther regression is real under the unchanged page metric. The
reference places five lines near y=1831–2146 before the block starting
at y=929, both in XML sequence and in the indexed reading order.
The last short line in the image reads “dꝛeyerley weyſze.” and is
followed by “a ij”. The earlier reader returned “Feperepmwain a”.
The split returned “„dreperley weyſze.” and “ai” at the physical end
of the page. Keep the localization gain and report the page penalty.

The widest gutter on Reinkingk falls between two fields of the lower
line. Assigning each half directly to its own line increased errors.
Using the two dense row ranges to recover the fields across the band
also recovers the end of the upper line. Short crossbars in a stretched
receipt word triggered a false split in an earlier trial. Requiring
both dense bodies to span half a typical line height removed it.

Further work should separate illustration fragments from short lines
on Heyden and measure the cost of missing spaces on correctly paired
lines. Keep reading-order disagreements visible in the page scores.

### Sampling height when the dense band fills the crop

Using the same matched pairs and greedy deu_latf model, follow the first
forward pass through centering, edge cleanup, contrast normalization,
then cropping with synthetic vertical context. These diagnostics use
the source ink polarity. The full reader can also retry other views.

| Stage | Polygon char / word errors | Rectangle char / word errors |
| --- | ---: | ---: |
| Source tensor | 963 / 792 | 1,438 / 897 |
| Center and clear edge islands | 963 / 792 | 1,438 / 897 |
| Normalize contrast | 968 / 786 | 1,397 / 889 |
| Crop and add vertical context | 1,399 / 923 | 1,778 / 974 |
| Previous full reader | 1,272 / 897 | 1,608 / 935 |
| Full reader at bf2cb61 | 1,015 / 822 | 1,441 / 903 |

On source polygons, align greedy text to the reference with RapidFuzz.
For 194 of 312 deleted spaces the maximum space logit minus blank
logit in the intervening blank frames was below −5. Sum the likelihood
ratios of all contiguous space runs over the all-blank path in each
gap. Only five missing spaces had ratios above one, as did two other
gaps. This restricted calculation leaves neighboring emissions fixed.
It indicates limited evidence for recovering spaces solely at decoding.

When the dense text body reaches both edges, adding margins based on
that body reproduced the padded first view. Keep the original rows as
the second scale. For the 113 annotated polygons CER fell from 18.74%
to 14.96% and WER from 75.13% to 68.84%. For detected rectangles CER
fell from 23.69% to 21.23% and WER from 78.31% to 75.63%. Exact lines
remained six and two respectively. All three pages improved on both
metrics in both views. Native raw still leads on both sets.

Alternate builds 2710bd7 and bf2cb61 on positions 0, 7, 14 and so on
per page and shape. The 36 readings matched the corresponding outputs
from the larger runs. Elapsed time increased from 9.54 to 11.38 s,
user CPU from 5.95 to 6.73 s, retired instructions from 98.45 to
116.37 billion and peak RSS from 37.3 to 38.9 MiB. Measure how to
avoid unnecessary second passes without dropping recovered text.

#### Additional scans

Before evaluation select the last sorted GT-PAGE TIFF in the first four
alphabetical volumes with at least three TIFFs, a corresponding XML
file and a previously unused final scan, excluding binary _B versions.
Use the collection revision at the top of this file. The fixed set is
Alberti 0009, Arnold 0115, Aventinus 0008 and Ballenstedt 00010.
Take every fourth annotated line starting at zero. Use native raw
for polygons and native automatic mode for pages. A wider trial using
the original scale for all supported bodies was evaluated first. These
scans are now development data. That trial added five errors across
371 KORIE receipt fields and four on the sampled Aventinus lines.

The final change preserved all 74 sampled line readings, four full
page transcriptions and 371 single-line KORIE fields (offsets 0 and 5).

| Set | Zig CER / WER | Native CER / WER | Exact Zig / native |
| --- | ---: | ---: | ---: |
| 74 polygons | 11.02% / 47.43% | 12.56% / 47.20% | 7 / 10 |
| Four pages | 26.67% / 63.74% | 43.65% / 69.71% | 0 / 0 |

Arnold accounts for the overall page advantage. On Ballenstedt Zig
made 589 character and 187 word errors versus native 396 and 117.

### Stroke retention after staggered splitting

A synthetic staggered pair with 40-pixel surrounding lines exposed
a discontinuity. Nine-pixel tips were dropped while ten-pixel tips
were retained. The horizontal margin could also stop at the first
column of a detached mark. Use dense projections to find the bodies,
then follow touching ink past their limits. Constrain horizontal
growth to the corresponding side of the gap. One-pixel tips can
fall below the initial projection threshold, so check for a shared
nonblank gap between already separated projections as well.

The regression test checks 1, 2, 9 and 10 pixel tips, a detached
six-pixel square, both orientations and automatic and block modes.
Against bf2cb61 two of 75 default layouts changed (Historia 0009
and Praetorius 0132), plus two of 19 deskewed originals (Luther
0003 and Reinkingk 0151). Counts at both IoU thresholds held on
each page. All 1,786 KORIE field layouts matched.

Read the four affected images with the corresponding deskew settings.
Historia and Luther each saved one character error. Reinkingk changed
text at equal error counts. Praetorius was identical. CER went from
2,027 to 2,025 errors in 8,269 characters (24.51% to 24.49%). WER
remained 76.79% (1,059/1,379) with no exact pages. In alternating
runs elapsed time was 10.01 and 9.61 s, user CPU 8.64 and 8.13 s,
peak RSS 58.3 and 61.3 MiB and retired instructions 126.48 and
126.51 billion. An earlier trial that expanded through occupied
columns without checking continuity added a stray dash on Luther.

## Facing pages and variable-width printer's rules

The following comparisons use the same pinned deu_latf model in automatic
layout with one thread and greedy decoding. Compare 9ba3390 with the
layout changes in 3a668f3, measured before merging e868134. Use the
same XML transcription order throughout. On Ballenstedt 00010 that
order puts the bottom passage before the body, unlike both readers.

A facing page on Ballenstedt extended the line boxes past the binding.
Its paper passed the scanner-bed brightness threshold. On framed scans
with one open side, look for a darker margin separated from the main
leaf by an uninterrupted clear strip and a bright gutter. Cutting each
row independently cost five edits on Euler 0031. The continuous cut
left it unchanged. Removing adjacent ink exposed a broken horizontal
rule on Huebner, costing 15 character errors. Measuring long black
runs across the band handles a stroke whose thickness varies with
printing pressure. Mirrored shadow, bright paper, crossing stroke and
dense separated character tests exercise these distinctions.

| Changed page | Deskew | IoU ≥ 0.50 | IoU ≥ 0.75 | Character edits | Word edits |
| --- | --- | ---: | ---: | ---: | ---: |
| Ballenstedt 00010 | off | 26 → 30 | 6 → 30 | 589 → 413 | 187 → 128 |
| Ballenstedt 00003 | off | 28 | 13 → 25 | 418 → 377 | 124 → 103 |
| Huebner 0015 | off | 19 → 22 | 11 → 14 | 183 → 113 | 72 → 63 |
| Hohberg 0601 | on | 103 | 77 | 1,205 → 1,157 | 557 → 556 |
| Praetorius 0132 | on | 36 | 36 | 507 → 378 | 273 → 270 |

The last two pages each lost one unmatched detection. Outside these
changes, the other 73 of 75 original and rotated layouts, 17 of 19
deskewed layouts and 1,786 KORIE fields matched. Ballenstedt 00010
was inspected separately. On the five changed inputs CER fell from
23.15% to 19.45% (12,537 characters) and WER from 61.89% to 57.14%
(1,960 words). None were exact. Alternating runs took 14.03 and
15.13 s elapsed, 12.80 and 11.55 s user time, 85.0 and 78.1 MiB
peak RSS and 204.34 and 178.43 billion retired instructions.

### Independent page check after fixing the layout

Continue the four-page selection above with the last eligible unseen
TIFF in each of the next four volumes. These are Basilius 0023,
Bebel 0186, Benner 0016 and Bernd 0066. All four Zig transcripts were
identical across builds. CER was 847/3,541 and WER 319/573, against
334 and 197 edits for native Tesseract. Neither reader had an exact
page. Zig elapsed time was 5.99 and 4.71 s, user time 4.27 and 4.30 s,
peak RSS 64.3 and 65.4 MiB and retired instructions 62.51 and 62.50
billion. The largest remaining gaps are Bernd (294 vs 67 characters),
Benner (280 vs 127) and Basilius (239 vs 127). Compare line geometry
and matched inputs on Bernd first. These pages now enter development.

### Rechecking the original horizontal stroke

On Bernd 0066 the heading rule occupied all 925 columns before
horizontal suppression. It covered only 79% afterwards, leaving
apparent breaks of 21 and 76 columns. Erasing the full local thickness
of qualifying runs introduced extra detections on six other pages.
Instead, 4c447ed records the erased pixels as bits along the measured
runs. Only the rule classifier sees the reconstructed projection.
Stored evidence is discarded when layout shear changes coordinates.

Bernd lost one false line, saving 95 character and two word errors.
The other three development texts matched. Across the four pages
CER fell from 23.92% to 21.24% and WER from 55.67% to 55.32%, with
zero exact pages. Against the cached 3a668f3 layout results, elapsed
time was 4.71 and 3.88 s, user time 4.30 and 3.50 s, peak RSS 65.4
and 63.4 MiB and retired instructions 62.50 and 59.15 billion.
All 75 earlier layouts, 19 deskewed layouts and 1,786 field layouts
matched. Bernd still includes a narrow strip of the adjacent page.

### Raised folds between similarly lit pages

Bernd 0066 has no sustained brightness step between pages. Instead,
the shadow changes polarity as it leaves the paper. Check both ends
against the dark surround and require an isolated stroke inside.
Measuring all evidence before the flood lost four matches on Euler
and Huebner. Measuring it all after the flood lost the crease in a
synthetic control. Measure the crease first and verify the clear
gutter after border removal. Mirrored controls include an ordinary
divider, displaced ends, a crossing and missing interior shadow.

Against 4c447ed, Bernd 0066 improved from 28 to 30 matches at IoU
0.50 and two to six at 0.75. Character edits fell from 199 to 67
(native 67) and word edits from 110 to 46 (native 41). The other
three pages were identical. Across the four, Zig had 620/3,541
character edits and 253/573 word edits, still behind native. No
page was exact. Elapsed times were 3.88 and 4.33 s, user CPU 3.50
and 3.87 s, peak RSS 63.4 and 65.0 MiB and retired instructions
59.15 and 53.72 billion. The earlier 75 layouts, 19 deskewed
layouts and 1,786 fields held.

Check the remaining Bernd page (0007) and the next three eligible
unseen final TIFFs in the same snapshot. Verify all XML and image
blobs against the Git tree. Both Zig versions returned identical text
and match counts. Both engines scored zero exact pages.

| Page | Characters | Zig edits | Native edits | Words | Zig edits | Native edits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bernd 0007 | 499 | 126 | 142 | 65 | 41 | 35 |
| Blumenbach 0049 | 854 | 405 | 134 | 136 | 119 | 74 |
| Bohse 0036 | 1,484 | 332 | 403 | 227 | 174 | 170 |
| Brenz 0158 | 348 | 102 | 127 | 61 | 46 | 53 |
| Total | 3,185 | 965 | 806 | 489 | 380 | 332 |

Zig elapsed times were 7.57 and 7.00 s, user CPU 6.06 and 6.01 s,
peak RSS 42.7 and 40.8 MiB and retired instructions 76.54 and 76.48
billion. Native took 4.00 s in the Python harness. The aggregate
character gap comes from Blumenbach. Treat all four as development
inputs for subsequent work.

### Interline show-through

On Blumenbach 0049, the 22 matched lines gave 103 Zig character
errors and 105 native raw errors on annotated polygons. Detected
rectangles gave 154 and 151. Whole pages gave 405 and 134. Five
extra boxes between lines contained scattered points of reversed
print. A global ink cutoff also removed real scanner footers and
was rejected. Compare with both overlapping neighbors and protect
continuous stems even in pale print.

Against be1a559, 2 of 75 original and rotated layouts changed, plus
1 of 8 recent development scans. No match counts changed at 0.5 or
0.75 IoU. All 19 deskewed layouts and 1,786 KORIE fields were
unchanged. Below are **all changed pages**, single thread, auto,
beam 1, same deu_latf best model. Both versions gave zero exact pages.

| Page | Boxes | Characters | Edits | Words | Word edits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arnold 0010 | 11 → 10 | 391 | 268 → 270 | 57 | 49 → 49 |
| Aventinus 0006 | 35 → 34 | 1,719 | 580 → 545 | 248 | 212 → 208 |
| Blumenbach 0049 | 30 → 25 | 854 | 405 → 216 | 136 | 119 → 95 |

CER fell from 42.27% to 34.78% and WER from 86.17% to 79.82%.
The Arnold regression reflects deletion of one spurious transcription
of mirrored print. All other output on that page stayed identical.
Elapsed time was 9.12 → 7.27 s, user CPU 8.04 → 6.10 s, retired
instructions 101.50 → 75.13 billion and peak RSS 64.2 → 59.7 MiB.
These single runs include cached baseline measurements on Blumenbach.
The timing gain reflects fewer lines sent to recognition.

### Connected illustrations in automatic layout

On Basilius 0023 a connected component occupied 77% of a woodcut's
ink. The splitter found nine false lines in the drawing. Clearing it
from the projection changed the estimated text pitch and merged lines.
Instead, record the graphic and discard contained boxes after splitting
and interline noise detection. The original 11 matched text boxes are
unchanged. One annotated line is still missing.

Compare 5d58df5 with 199ad16, auto, one thread, beam 1, deu_latf best.
Among 75 original and rotated layouts, 19 deskewed layouts, eight recent
scans and 1,786 KORIE fields, only the first three originals below and
three transformed views of Aepinus 0006 changed. Original and deskewed
match counts at both IoU thresholds held. The stamp on Aepinus kept its
boxes. On the −1.5°, +1.5° and deskewed views respectively, character
errors went from 229 to 198, 230 to 192 and 193 to 154. Word errors
went from 108 to 105, 115 to 111 and 93 to 90.

| Original | Characters | Edits | Words | Word edits |
| --- | ---: | ---: | ---: | ---: |
| Basilius 0023 | 574 | 239 → 154 | 96 | 86 → 81 |
| Luther 0011 | 598 | 258 → 202 | 105 | 97 → 96 |
| Aepinus 0006 | 1,088 | 242 → 170 | 201 | 111 → 105 |
| Aepinus 0020 | 699 | 135 → 99 | 111 | 65 → 63 |
| Bohse 0009 | 376 | 166 → 161 | 56 | 43 → 43 |
| Estor 0007 | 739 | 407 → 407 | 111 | 94 → 94 |

Across the five changed originals CER fell from 31.18% to 23.57%
and WER from 70.65% to 68.19%. Wall time was 9.77 → 8.36 s,
user CPU 7.52 → 6.26 s, instructions 82.73 → 63.82 billion and
peak RSS 37.75 → 38.95 MiB. These are single runs under variable load.

The last three rows were a separate check. From the same pinned
OCR-D tree, scan unused GT-PAGE XML paths in lexical order, taking
the first three pages with a text line and a GraphicRegion bounding
rectangle covering at least 5% of the image. Both XML and TIFF blobs
were verified against the tree. The initial tall-band detector left all
three transcripts unchanged with 708/1,814 character and 202/278 word
errors. Native had 426 and 171. These pages became development data
when investigating wide engravings. The revised detector scored 667
and 200. No engine returned an exact page in this three-page check.
Estor still has six false lines from a fragmented ornament. Its largest
component accounts for only 11% of the ornament's ink.

### Independent illustration check

Freeze 199ad16 and repeat the illustrated-page selection on the next
unused files in the same tree. These scans were unseen during detector
development. Other pages from the same collection were used previously.
After checking 19 XMLs, the first qualifying scans were Glauber 0029,
Hohberg 0007 and Justi 0031. Verify the TIFF and XML blob IDs before
reading. Compare against 5d58df5 with the same auto, single-thread,
beam 1 settings. The later fold and interline changes preserved all
three layouts byte for byte.

| Page | Characters | Earlier / revised / native edits | Words | Earlier / revised / native word edits |
| --- | ---: | ---: | ---: | ---: |
| Glauber 0029 | 1,377 | 497 / 497 / 354 | 196 | 169 / 169 / 142 |
| Hohberg 0007 | 1,822 | 428 / 368 / 331 | 259 | 177 / 169 / 141 |
| Justi 0031 | 945 | 272 / 272 / 186 | 144 | 71 / 71 / 49 |
| Total | 4,144 | 1,197 / 1,137 / 871 | 599 | 417 / 409 / 332 |

CER was 28.89%, 27.44% and 21.02%. WER was 69.62%, 68.28%
and 55.43%. All three engines or builds had zero exact pages.
Only Hohberg changed, from 41 to 36 boxes, retaining 31 matches
at 0.50 IoU and 19 at 0.75. The five removed readings were noise.
The engraving does contain curved lettering outside the transcription.
Auto layout skips that lettering with the artwork. Reading inscriptions
inside illustrations remains an open problem.

Elapsed times were 14.12, 14.60 and 7.38 s. Zig user CPU went from
9.71 to 9.45 s and instructions from 94.56 to 90.87 billion. First-run
peak RSS was 58.3 and 71.7 MiB. Native ran in the Python harness.

Repeat Hohberg in revised, earlier, earlier, revised order. Loading and
segmenting alone peaked at 36.95 MiB earlier and 36.91 MiB revised.
The full reader ranged from 65.27 to 71.73 MiB earlier and 71.91 to
72.13 MiB revised. All four transcripts matched their respective
first runs. The peak gap narrowed on repetition. These measurements
do not establish a memory saving.

### Faded horizontal rules

The three scans from the independent illustration check are now
development inputs. On 18 matched Glauber lines (IoU ≥ 0.50), Zig
made 110 character errors against 118 native raw on annotated polygons.
Using detected boxes instead gave 183 and 157. On 17 matched Justi
lines the respective counts were 42 and 32 on polygons and 37 and 41
on boxes. Neither comparison includes the unmatched rows.

On Glauber one worn horizontal rule accounted for a long false line.
Sauvola found foreground in 74% of the columns. Within the narrow
band Otsu separated enough weak ink to follow the rule over small gaps.
Only count revived columns in long connected strokes. Control cases
include a dotted leader, an upright, blank gaps and displaced gray
marks. The second threshold never changes recognition pixels.

At 1b75040 compared with bb4703f, the only transcript change was
removal of the false line. Glauber dropped from 497 to 373 character
errors and 169 to 158 word errors against 354 and 142 native. Across
all three pages CER fell from 27.44% to 24.44% and WER from 68.28%
to 66.44%, with zero exact pages. Layouts were unchanged on the 75
controls, 19 deskewed views, 11 earlier development scans and 1,786
KORIE fields.

In the three-page run retired instructions decreased from 90.68
to 86.82 billion, elapsed time increased from 6.86 to 7.30 s, user
CPU from 5.79 to 6.50 s and peak RSS from 76.7 to 80.2 MiB.
Repeating Glauber alone in revised, earlier, earlier, revised order
gave 41.61 → 37.64 billion mean instructions, 3.28 → 3.10 s mean
elapsed time, 2.93 → 2.82 s mean user CPU and 52.8 → 52.1 MiB
maximum RSS. Elapsed times overlapped.

### Connected initials in automatic layout

Two development pages changed against f8ad8b3. The unconnected
projection prototype also changed 11/75 controls and lost matches on
several. Requiring a dominant connected drawing, a separator and
independent text rows left all 75 unchanged. The 19 deskewed views,
1,786 KORIE fields and 11 other recent development layouts also
stayed fixed. The initial gets its own crop in reading order. The
split is limited to horizontal left-to-right auto layout.

| Page | Character errors before → after (native) | Word errors before → after (native) | Matched lines at IoU 0.50 / 0.75 |
| --- | --- | --- | --- |
| Justi 0031 | 272 → 226 (186) | 71 → 64 (49) | 17 → 20 / 11 → 12 |
| Bohse 0009 | 161 → 93 (123) | 43 → 41 (46) | 7 → 14 / 6 → 9 |

Across these two pages only, CER fell from 32.78% to 24.15% on
1,321 characters and WER from 57% to 52.5% on 200 words. Native
scored 23.39% and 47.5%. No exact pages. New boxes excluded two
isolated pixels on Justi and 129 mask pixels on Bohse, with the
largest clusters in the speckled right margin. Neither initial
decoded correctly in the full-page run.

Replaying each page in revised, earlier, earlier, revised order
reproduced both transcripts. Mean totals per pair went from 22.40
to 21.35 billion instructions, 2.29 to 2.19 s user CPU and 3.23 to
3.23 s elapsed. Peak RSS went from 35.3 to 33.4 MiB.

Next investigate the wide heading illustration on Justi and separate
its small marginal notes from body text. Check the remaining
fragmented initials on Estor and Glauber against the same negative
controls. A clean cut alone did not establish connectivity. Check
initial recognition in page context separately from line crops.

### Padding and line cleaner cost

At c7535d4 Bohse's isolated initial read D on the original box, the
tight crop and the contrast-stretched tight crop. Adding the cleaner's
white margins to the stretched crop gave `=Z` in raw line mode.
Native raw also changed from `Dv.` to `[|`. Justi's tight stretched
initial read N in Zig and A in native, changing to F and R with padding.
Page and isolated line decoding still differ.

Removing all final cleaner margins in an experimental build on the
six illustration development pages and four grid pages (Bebel 0176,
Brenz 0046, Euler 0031 and Kant 0020) changed CER from 22.68% to
21.94% (12,225 characters), WER from 52.52% to 50.60% (1,828 words)
and left zero exact pages. Character edits increased on Justi (+11),
Bebel (+3) and Kant (+56). Instructions rose from 198.08 to 315.66
billion, user CPU from 18.66 to 29.86 s, elapsed from 23.39 to 36.75 s
and peak RSS went from 78.83 to 78.25 MiB. Rejected. The next scale
comparison should separate model-side context and alternate body-scale
inference from the cleaner's synthetic margins.

7ebbf3a retains margins. It removes two intermediate image copies
and computes both contrast ranks from one histogram. Comparing 302
detected rectangles across 13 development scans yielded byte-identical
cleaned pixels, rejection decisions, origins and margins. A separate
replay decoded each PNG once, cleaned each crop 16 times and hashed
all outputs. In revised, earlier, earlier, revised order the mean
instruction count fell from 38.86 to 36.63 billion and user CPU
from 3.33 to 3.14 s. Peak RSS was 5.94 vs 5.67 MiB. Elapsed time
was noisy (4.38 and 4.00 s earlier, 6.88 and 3.74 s revised).

An ablation with both final margins and the second body-scale
prediction disabled gave 2,691 character and 919 word errors on the
same ten pages. It consumed 242.16 billion instructions. Disabling
the second prediction recovered most of the additional cost but
still left 12 extra character errors on Kant and three on Bebel
relative to the original. Neither experimental change shipped.

### Fragmented engravings

8ac8f96 checks whether a complex fragment belongs to a larger drawing
by pooling at the mean horizontal stroke width. It protects text rows
by checking for deep valleys separately on each side of the band.
Pooling alone joined type to large initials on Bohse 0036, Brenz
0158 and other controls. The two-sided check preserved those rows.

Only five out of 88 development layouts changed (75 controls and
13 more recent scans). All 16 removed lines were in ornaments on
visual inspection. No other transcript lines changed on those pages.
Line matches at 0.50 and 0.75 IoU stayed constant. One of 19
deskewed views changed (Glauber 0032, two fewer boxes and unchanged
matches). All 1,786 KORIE field layouts stayed fixed.

| Changed page | Character errors before → after (native) | Word errors before → after (native) |
| --- | --- | --- |
| Estor 0007 | 407 → 315 (145) | 94 → 74 (54) |
| Glauber 0029 | 373 → 343 (354) | 158 → 155 (142) |
| Glauber 0032 | 554 → 546 (349) | 261 → 259 (212) |
| Hohberg 0009 | 319 → 272 (239) | 201 → 199 (177) |
| Justi 0031 | 226 → 158 (186) | 64 → 53 (49) |

Across these five affected pages CER changed from 25.78% to 22.42%
(7,288 characters) and WER from 72.44% to 68.90% (1,074 words).
Native scored 17.47% and 59.03%. No exact pages. Comparing the
build before the cleaner optimization with both changes together
gave 149.03 → 130.65 billion instructions, 13.35 → 11.17 s user
CPU, 16.67 → 13.24 s elapsed and 67.45 → 65.69 MiB peak RSS.
These timings include machine load and are specific to changed pages.

For an independent check, continue through previously unused OCR-D
PAGE files in path order, keeping the first three with text lines and
a GraphicRegion bounding box covering at least 5% of the page. Of
16 files screened, Loeber 0005, Luz 0007 and nn_besuch 00001
qualified. Both builds returned identical text on all three with
745/1,672 character errors (44.56%), 222/269 word errors (82.53%)
and zero exact pages. Native had 598 and 196 errors respectively
(35.77% and 72.86%) and zero exact pages. The two Zig runs took
4.09 and 4.61 s elapsed, 3.50 and 3.58 s user CPU, 46.59 and
46.54 billion instructions and 38.14 and 36.81 MiB peak RSS.
The new scans show no generalization gain yet. Investigate the
extra boxes on Luz and nn_besuch separately from matched line errors.

### Tilted rules with pressure changes

The three illustrations in the last independent check are now
development pages. Two rules on Luz and one on Kant were read as
text. At bfc538e a least squares fit to column centers can establish
a common stroke despite the tilt. Check connected support on both
sides of a break and local thickness to protect crossing strokes.

Only Luz and Kant changed among 91 layouts (75 controls and 16
later scans). Those three false lines disappeared, with no other
transcript differences on the two pages. Line matches at IoU 0.50
and 0.75 were unchanged. The 19 deskewed views and 1,786 KORIE
field layouts were identical.

| Page | Character edits before → after (native) | Word edits before → after (native) |
| --- | --- | --- |
| Luz 0007 | 166 → 59 (73) | 33 → 28 (18) |
| Kant 0020 | 254 → 236 (216) | 88 → 87 (111) |

Across the two changed pages, CER fell from 25.01% to 17.57% on
1,679 characters and WER from 48.99% to 46.56% on 247 words.
There were zero exact pages. Native had 289 character and 129 word
edits. Retired instructions fell from 30.90 to 24.78 billion,
elapsed time from 5.25 to 4.64 s, user CPU from 3.11 to 2.58 s
and peak RSS from 41.03 to 37.08 MiB. These are single runs on
development inputs. No rate of occurrence in other scans is implied.

A short title separator on nn_besuch remains below the width gate.
The nearby faint writing should be preserved. Next investigate
cuts inside narrow numeric rows above wider type, including cases
where a minimum in the ink count lies inside an intact digit.
