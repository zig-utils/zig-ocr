# Inference and image fidelity backlog

This work uses independent scans and tensor comparisons. Keep the
[636-scan evaluation](scans.md) separate. Use the same image files, model,
settings and references on both sides of each comparison.

## Priorities after border and rule recovery

1. **Show-through, column layout and merged paragraphs.**
   [Local ink comparisons](ocrd.md#interline-show-through) saved 222
   character edits on three originals. Investigate the remaining 82-edit
   deficit on Blumenbach 0049 and the missing line on Basilius
   0023 (154 Zig errors against 127 native).
   [Connected illustrations](ocrd.md#connected-illustrations-in-automatic-layout)
   saved 254 edits across five originals. [Fragmented engravings](ocrd.md#fragmented-engravings)
   saved 245 edits across five more pages. [Separating initials](#margins-around-initials) reduced the
   Glauber 0032 deficit to 27 edits. Prioritize the 170 on Estor 0007
   and 199 on Silesius 0010. Both show interference from ornament
   bands and fragmented initials. Investigate
   nn_besuch 00001 (162 vs 101) for handwriting and ornament crops.
   [Tilted rules](ocrd.md#tilted-rules-with-pressure-changes) saved
   125 edits on Luz and Kant.
   Check Benner 0016 (280 against 127) for merged bands and neighboring ink.
   [Tilted film recovery](ocrd.md#tilted-film-and-enclosed-calibration-strips)
   saved 3,233 default and 1,755 deskewed edits on ten views. The
   remaining 3,443 and 3,409 still exceed native's 2,363 on that run.
   [Tracing the printed rules](ocrd.md#drifting-borders-and-broken-rules)
   saved 384 edits on four original pages. On Dannhauer 0113 changing
   the crop from detected rectangles to annotated polygons saves 196
   edits on 28 matched lines. The native raw line advantage on those
   polygons is 58 edits.
   [Exposure-relative binding detection](ocrd.md#measuring-binding-shadows-on-the-exposure)
   saved 196 edits on two originals and 203 across three tilted views.
   [Matched line inputs](ocrd.md#binding-strokes-crossing-the-gutter)
   attribute 564 extra Zig errors to switching from polygons to detected
   rectangles on 77 paired lines. Finding a consistent gutter saved
   342 page errors across Dannhauer 0121 and Meyfart 0022.
   [Separating the crease](ocrd.md#separate-border-and-binding-crease)
   saved 82 on Hohberg 0011, leaving a 242-edit gap to native.
   [Fragmented rules](ocrd.md#fragmented-horizontal-rules) saved 649
   edits across nine readings.
   [Paper edges and short labels](ocrd.md#paper-edges-and-short-labels)
   saved 186 edits on six originals. Hohberg 0011 now trails native by
   77 edits. [Isolated pairs](ocrd.md#isolated-pairs-below-the-stack-threshold)
   saved 430 edits across 11 originals. Recover reading order across
   the inline notes on Arnold 0114 (+132 at +1° despite 79 fewer local
   errors). The reference switches between paragraphs at unequal heights.
   [Vertical support](ocrd.md#vertical-support-at-line-margins) recovered
   the left edge of the Hohberg 0009 subtitle and saved 287 edits over
   43 originals. The ornament above the title is now separated.
   Trace the largest
   remaining word gaps to native on Reinkingk 0151 (+76), Boeschenstain
   0002 (+63) and Wecker 0017 (+54) to line geometry or recognition.
   [Matched crops](ocrd.md#matched-line-diagnostics-on-three-word-error-regressions-against-native)
   show 336 additional Zig character errors from switching polygons to
   rectangles. Wider beams and closer area resampling did not close the gap.
   [Deskew and marginal notes](ocrd.md#deskew-and-marginal-note-recovery)
   saved 688 character errors on nine deskewed pages, including 449 on
   Reinkingk 0151. Check the 28 lost tight matches, the extra band on
   Heyden and the source-space height of long lines on Luther 0003.
   On Dannhauer 0113 the gap is 47. Check the merged lines
   beside the drop capital on Arnold 0010.
   Removing a calibration strip exposed a median-height dependency
   and cost two line matches despite lower CER. Profile the additional
   recognition time on recovered rows. Inspect how often an entire
   bright insert is enclosed before optimizing the extra flood.
   [Boeschenstain 0002](ocrd.md#local-alignment-at-recognition-time)
   fell from 2,779 to 1,316 edits versus 808 with deskew. Local alignment
   improved matches at 0.75 from 19 to 27 of 45.
   [Hohberg 0601](ocrd.md#divider-stability-under-rotation)
   retains both columns through the rotation sweep, but only 18 boxes
   match at IoU 0.75 at 0.6°. The projection experiment
   also merged two pairs on Heyden. Keep deskew opt-in. On [Pistoris](ocrd.md#shaded-paper)
   two false detections remain on the top edge of the shadow.
   [Tighter margins](ocrd.md#marginal-ink-across-word-spaces) saved 456
   net character edits but exposed recognition sensitivity to small shifts.
   [Reinkingk 0151](ocrd.md#marginal-notes-on-reinkingk) improved from
   1,044 to 896 edits versus 588 native. Check where its body lines merge.
   On [Praetorius 0132](ocrd.md#interrupted-rules-and-short-lines)
   edits fell from 723 to 439 versus 319 native. On 33 matched lines
   the detected rectangles cost Zig 85 more edits than the polygons.
2. **Separate adjacent lines and illustrations.** In the
   [first TIFF comparison](ocrd.md#first-tiff-comparison) Aepinus 0006
   and Aventinus 0006 had legible seals outside the PAGE transcription.
   Preserve their text. At 199ad16 the four Aepinus ornament boxes
   disappeared while the stamp boxes remained. On Luther 1526, 39
   detections fell to 31 with all 19 matches retained. The right
   illustration lost eight false lines. Examine the left illustration
   and the six remaining false lines on Estor 0007. Pooling foreground
   over 5×5 cells linked 98% of the Estor ornament, but increasing
   the cell size to 8×8 linked 95% of the Basilius paragraph.
   Avoid indiscriminate closing. On the [three later scans](ocrd.md#independent-illustration-check),
   Hohberg saved 60 edits but curved lettering inside the engraving
   remains unread. A [faded rule](ocrd.md#faded-horizontal-rules)
   explained 124 of the 143 excess edits on Glauber. Isolate the
   large capital spanning four lines on Justi, where the matched
   boxes cost Zig 37 edits against 41 native raw but full pages
   still differ by 86 edits.
   On Praetorius 0020, only 13 of 46
   lines matched at 0.50. Trace the transition from full width to columns.
   The middle TIFF sample is exhausted. Use a separate collection for
   future independent volumes and label same-volume comparisons separately.
3. **Recognition after cropping.** On annotated TIFF polygons Arnold alone
   contributed 771/1431 character edits and 584/1033 word edits. Compare
   the native and Zig inputs on matched crops before changing the decoder.
   Keep raw greedy scores separate from retries and lexical decoding.
   On [Korean fields](korie.md#clipped-fragments-inside-adjacent-crops)
   suppressing clipped fragments saved 163 edits across 11 fields.
   [Matched Korean crops](korie.md#isolating-the-single-line-gap)
   locate 57 of 58 extra character errors on full-image fields in
   page preprocessing. Bypassing cleanup regressed 11 of 59 receipts.
   [Preserving enclosed stems](korie.md#enclosed-stems-and-page-dividers)
   saved 118 edits on three partitions. The [initial tensor](korie.md#first-input-tensor-after-stem-preservation)
   retained its grid on all 19 changed lines of the 13 regressing
   receipts. Trace contrast and recurrent context. Separate marginal
   notes on [Meyfart](ocrd.md#page-divider-controls).
4. **Compact inference.** [Native-input replay](tess_layers.md) gives
   exact recurrent outputs on English and Fraktur in an experimental
   implementation. On the Fraktur page, 462/4904 frame winners still
   differ when starting from the original image. Replaying native inputs
   increased greedy character edits. Keep the prototype out of the
   default reader pending stronger page results and lower conversion cost.
5. **Resampling cost.** After streaming the intermediate rows, 364 real
   line resizes had identical output hashes and used about 23% fewer
   instructions. On four large synthetic resizes median peak RSS fell
   from about 100 MiB to 18 MiB, with roughly 6% more instructions.
   Recheck source-row conversion overhead when the strip width shrinks.

## TIFF and RGB checks

Use the first image of each of the 60 TIFF files in the Leptonica
1.87.0 `prog` directory. Decode the original bytes with
`image.detect.loadGrayFromBytes`. Compare all pixels against the following
independent references, preserving page dimensions and polarity.

| Files | Reference |
|---:|---|
| 55 Group 4 | Pillow with libtiff, converted to L |
| 1 gray with alpha | Composite over opaque white and convert to L |
| 1 unsigned 16-bit grayscale | High byte of each decoded sample |
| 1 16-bit RGB | Pillow RGB converted to L |
| 1 grayscale with JPEG tables | Pillow with libtiff, converted to L |
| 1 YCbCr with embedded JPEG | Decode the original JPEG strip directly to L with libjpeg |

All 60 matched. The Group 4 subset covers 210,294,758 pixels, both TIFF
photometric interpretations and 55 previously unsupported files. The
decoder implements the two-dimensional modes from [ITU-T T.6](https://www.itu.int/rec/T-REC-T.6-198811-I/en).
Optional uncompressed extensions, tiled TIFFs and planar RGB remain
unsupported. The fixtures have no text annotations.

For the RGB check, enumerate all 16,777,216 RGB triples in ascending
packed RGB order in a 4096 by 4096 raster. Save as PNG, BMP, PPM and
raw TIFF and compare each Zig result with Pillow's RGB-to-L conversion.
The old formula differed on 9,040 triples. All four new outputs were exact.

On the six historical TIFFs the previous decoder differed from Pillow by
one level on 56,075 of 29,717,354 samples, touching 284 of 325 polygons.
The new decoder matched Pillow across all six pages. Holding the same
Fraktur reader fixed, the two inputs both yielded 1,431/11,641 character
edits (12.29% CER) and 28 exact lines. Word edits fell from 1,034 to 1,033
out of 2,036 (50.79% to 50.74% WER). Arnold improved by one word edit
and the other five pages tied. The new pixels were verified against the
Pillow input used for the second recognition run. The recognizer took
82.7 and 206.4 seconds at 48.5 and 47.8 MiB peak RSS under varying load.
Decoding was outside those timers. In three alternating runs reading
and decoding the six TIFFs to the null device, median instruction count
fell from 602 to 312 million, with about 71 MiB peak RSS for both.

## Multi-ID decoding

The decoder now traverses sorted outgoing edges for a single active
codec state. When multiple token boundaries are legal it checks all
active states. Every frame retains the strongest merged prefixes in
stable order. A new extension can coincide only with a blank or a repeat
of an existing sequence. Linking those sequences before expansion lets
the decoder defer copying other histories until they survive pruning.
Lexicon scoring still has access to the complete sequence.

To compare two source trees, compile [ctc_probe.zig](ctc_probe.zig)
against each tree's `src/lib.zig`. The fast models used below are from
[tessdata_fast at 2a9d6ef](https://github.com/tesseract-ocr/tessdata_fast/tree/2a9d6efdcaf27824c24a87d5b6309e9c250ff868).
Run the same model files in the same order and compare stderr byte for
byte. Synthetic logits include ties, noise, strong token sequences and
ambiguous components. These measure decoder equivalence and cost.

```sh
d=$(mktemp -d)
echo 'pub const version="0.0.0"; pub const use_accelerate=false;' > "$d/opts.zig"
zig build-exe -Ofast --dep ocr -Mroot=bench/ctc_probe.zig \
  --dep build_options -Mocr=src/lib.zig -Mbuild_options="$d/opts.zig" \
  -femit-bin="$d/probe"
"$d/probe" chi_sim.traineddata jpn.traineddata kor.traineddata 2>"$d/results"
```

Comparing ce4ebfe with 8e16168 gave identical transcripts, confidence,
entropy and recorded spans for 108 decodes (12 inputs of 160 frames per
language at widths 1, 4 and 12). Median of five interleaved runs per
revision on Apple silicon, including loading and printing results:

| Measure | Before | After |
|---|---:|---:|
| Instructions retired | 4.83 billion | 1.81 billion |
| User CPU time | 0.53 s | 0.27 s |
| Elapsed | 0.60 s | 0.35 s |
| Peak RSS | 19.0 MiB | 18.9 MiB |

### Korean line images

Use the first 24 embedded PNGs in file order from the
[Tesseract Korean Arial Unicode fixture](https://github.com/tesseract-ocr/test/blob/232ff181c66516116ec0e84c4963f70de15050fd/testdata/kor.Arial_Unicode_MS.exp0.lstmf)
and the matching UTF-8 transcriptions. These are synthetic training
examples, so this is a decoder check with no claim of generalization.
Use the pinned Korean model above, a single worker and the unchanged
`bench.unlv.score` on all 392 characters and 96 words.

| Reader | CER | WER | Exact lines |
|---|---:|---:|---:|
| Zig raw line, each width 1, 4, 12 | 2.30% | 9.38% | 18/24 |
| Native Tesseract 5.5.4 RAW_LINE | 2.04% | 6.25% | 20/24 |
| Native Tesseract 5.5.4 SINGLE_LINE | 2.04% | 6.25% | 20/24 |

All 72 JSON results stayed byte-identical. For width 12 the median
small-build CLI time across three paired runs fell from 1.40 to 0.63 s,
instructions from 10.19 to 5.44 billion and peak RSS from 20.0 to 18.6
MiB. The baseline CLI predates the layout changes and used line mode
with no page segmentation. Times varied under concurrent load.

Four reference syllables are missing from the Korean model's codebook.
Neither reader reproduced those syllables. Zig also lost a space before
an apostrophe and misread a syllable that native Tesseract got right.
Those two errors persisted through width 12. Compare their native and
Zig inputs and class trajectories before adjusting beam search.

### Composing Korean syllables

The [Tesseract recoder](https://github.com/tesseract-ocr/tesseract/blob/5.5.4/src/ccutil/unicharcompress.cpp)
decomposes Hangul into initial, vowel and final classes. It removes
unused class numbers, so final IDs can skip Unicode components. The
pinned Korean model contains 1,076 syllables with 19 initials, 21 vowels
and 23 finals including the empty final. The network can therefore emit
9,177 distinct triples. The old decoder silently discarded complete
triples absent from the explicit table.

At import Zig verifies that the mapping from components to classes is
consistent, ordered, contiguous after compaction and exclusive to Hangul.
It then uses the Unicode composition formula to fill missing combinations.
It adds no network classes. On the original 24 lines this reduced character
edits from 9 to 6 and word edits from 9 to 7, with 19 exact lines. One
formerly dropped triple decoded to an incorrect syllable.

The remaining 440 records in file order were separate from diagnosis.
The first 96 improved from 81 to 87 exact, the last 344 from 274 to 299.
Over all 440, 33 improved on both edit counts, three changed with equal
edit counts and none regressed. All scores include every reference symbol
and space. This tests unseen combinations within the same synthetic
fixture. Real Korean scans and other fonts still need evaluation.

| Reader | Character edits / 6,946 | CER | Word edits / 1,713 | WER | Exact / 440 |
|---|---:|---:|---:|---:|---:|
| Zig before composition | 120 | 1.73% | 103 | 6.01% | 355 |
| Zig with composition | 86 | 1.24% | 70 | 4.09% | 386 |
| Tesseract 5.5.4 RAW_LINE | 148 | 2.13% | 128 | 7.47% | 338 |
| Tesseract 5.5.4 SINGLE_LINE | 125 | 1.80% | 117 | 6.83% | 342 |

Use the same training fixture linked above and the same pinned
`kor.traineddata`. The evaluator reads PNG bytes and transcriptions
directly from little-endian records. Only the PNG reaches the reader.

```sh
zig build -j1 -Doptimize=small
for engine in zig tesseract tesseract-raw; do
  OMP_THREAD_LIMIT=1 python3 bench/lstmf.py kor.Arial_Unicode_MS.exp0.lstmf \
    --start 24 --model kor.traineddata --engine "$engine"
done
```

The Zig evaluator took 13.19 s before and 13.34 s after on a busy host.
Using [Memory.zig](Memory.zig) around `hub.loadFromFile`, the Korean
model retained 4,559,737 bytes before composition, 6,428,511 with the
expanded vocabulary, and 5,448,855 after reserving trie storage and
reusing normalization scratch. The allocation changes reduced peak
requested bytes from 11,314,224 to 10,195,708 and allocations from
19,760 to 1,269. All 464 JSON results were unchanged by that optimization.
All 16,504 entries across the Bengali, Chinese, Fraktur, Hindi, Japanese,
Korean, Tamil and Thai models round-tripped from IDs to NFC and back.

## Projection cost

Compare the pre-optimization layout at `ce717d6` with `42c8a8a`.
Reuse active row counts after cutting projection valleys and search
only outside the current horizontal ink bounds. The column projection
now stores one 16-bit count per column since a mask can have at most
32,768 rows. The sum across columns still uses 64 bits.

Ordered rectangles and boundary points matched on all 1,786 KORIE
fields and 75 historical controls. On Apple Silicon, build a single
worker with Zig 0.17.1 in small mode. Decode the PNGs for Dannhauer
0121, Meyfart 0022 and Luther 1520 0029, segment each with defaults
and write the ordered geometry. Over eight pairs with alternating
order, median CPU time fell from 530 to 512 ms and median wall time
from 546 to 528 ms. A separate timed pair reported 6.14 versus 5.96
billion retired instructions and 35.5 versus 37.1 MiB peak RSS.
The column buffer is smaller but the process peak did not improve.
These measurements exclude recognition.

## NLBin storage

Threshold the flattened raster in place after querying both percentiles
from a single histogram. The fixed-buffer regression allows one raster
plus column storage. All 75 historical controls matched the previous
output pixel hashes under default NLBin settings. The default page
segmenter uses Sauvola, so this saving applies to explicit NLBin calls.

Using the three PNGs from the projection check, decode each, run NLBin
and hash its pixels with Wyhash. In two pairs in opposite order, peak
RSS was 42.4 and 40.8 MiB before versus 35.3 MiB both times after.
Retired instructions fell from 5.19 and 5.14 billion to 5.06 and 5.05
billion. Elapsed times were 1.25 and 0.52 s before versus 1.22 and
0.54 s after, with no clear wall-time advantage.

## Binary line alignment cost

For the Kraken binary strip path, compare the scalar per-point division
with integer runs of identical vertical shifts. Mirror the column index
for a negative slope to preserve half-pixel rounding. The search keeps
the same foreground sampling phase even when a row ends partway through
a sample interval. Use direct evaluation for strips wider than the sample
count. Wide intermediates also cover offset calculations beyond the
current 32,768-pixel image dimension limit.

Take the rectangular bounds of detections at least five times as wide as
high from Reinkingk 0151, Boeschenstain 0002, Wecker 0017, Hohberg 0009
and Alberti 0007 (including the two rotated Alberti views). Binarize
at gray < 140. For each of the 224 crops also apply nearest-neighbor
shears of both signs with a total rise of the smaller of one quarter
height and one thirty-second width, rounded down. Invert the negative
view. Compare alignment decisions, signed rises and all returned pixels
byte for byte. All 672 results were identical. Eight original crops
and 102 stress views returned a correction.

Load each original PNG once and run alignment four times, hashing the
result each time. In a ReleaseFast run bracketed by two optimized runs,
instructions retired fell from 15.55 billion to 9.61–9.64 billion and
user CPU from 1.85 s to 1.56–1.57 s. Elapsed times were 2.56 s and
2.15–2.42 s under varying load. Process peak memory footprint varied
from 3.77 to 4.06 MiB across the optimized runs versus 3.94 MiB before.
For the 217 crops reaching the search, maximum requested scratch space
for points, histogram and shifts fell from 192,812 to 99,290 bytes.
The measurements exclude recognition. Tesseract does not use this path.

## Beam alignment after prefix merging

Prefix ranking sums the probabilities of paths with the same collapsed
IDs. For geometry, retain the best path ending in blank and the best
ending in a label separately. A repeat must come from the label state.
A new occurrence of the same label must come from the blank state.
Trace the best ending backwards after ranking. This uses eight bytes
per frame per beam slot and removes repeated copies of span arrays.
A pruned path cannot be recovered. The confidence reported for a span
is still a peak frame posterior averaged over its component IDs.

The three-frame exhaustive test exposed a path with relative weight
1.491825 where the highest weight for that text was 1.822119. The tests
compare summed mass, maximum alignment weight and peak probabilities,
plus the outer bounds of multi-ID alignments across 48 four-frame inputs.

Repeat the multi-ID probe above with Zig 0.17.1 small builds against
147ece6. All 108 texts, entropy values and rounded confidences matched.
Greedy results matched byte for byte. Across 3,959 beam spans, 24 had
different positions and 17 had different scores. Twelve readings changed
at least one span. Three alternating runs per build gave median retired
instructions of 2.60 and 2.51 billion, user time 0.37 and 0.33 s and
maximum RSS 19.4 and 22.3 MiB. Elapsed times varied from 0.38 to 1.71 s.

On the [113 matched historical lines](ocrd.md#matched-line-diagnostics-on-three-word-error-regressions-against-native)
with beam five, two raw readings changed, both on Reinkingk. Polygon CER
remained 18.46% and WER 73.70% with six exact lines. Rectangle errors
fell from 1,618 to 1,616 characters (23.84% to 23.81%), with WER 78.14%
and two exact lines unchanged. No other page changed. Both changed
readings were included in a separate alternating check of 46 crops,
using positions 0 and 18 plus every seventh position starting at 1 in
each page and shape. The outputs reproduced the earlier and revised
readings. Elapsed time was 19.94 and 19.55 s, user CPU 9.47 and 9.55 s,
peak RSS 40.4 and 35.9 MiB and retired instructions 140.52 and 140.28
billion. There is little evidence of a reader speed change here.

### Live prefix probability across the class cutoff

At beam width two, give blank and a target relative weights of 47 and
53 on frame one. On frame two give them 4 and 6, with seven other
labels at 13 each. The strongest two-letter path weighs 689. The target
alone weighs 812, including 282 from blank followed by the target.
Dropping that last contribution when selecting the seven top labels
changed the winner. Preserve transitions into existing children before
ranking. The unit test moves the target through all eight positions.

Replay the direct, single-scale deu_latf logits for the 113 matched
historical lines in each crop style at widths 2, 5 and 12. Against
9ba3390, 12 of 678 readings changed. All 678 now matched text and spans
from 9ba3390 with the class shortlist expanded to the whole alphabet
at the same beam widths. This checks class pruning within a finite beam.

| Width | Crop | Character errors / 6,787 | Word errors / 1,194 | Exact / 113 |
| ---: | --- | ---: | ---: | ---: |
| 2 | Polygon | 954 → 953 | 790 | 5 |
| 2 | Rectangle | 1,456 | 894 | 4 |
| 5 | Polygon | 955 | 788 | 5 |
| 5 | Rectangle | 1,459 → 1,460 | 890 → 891 | 4 |
| 12 | Polygon | 955 | 787 | 5 |
| 12 | Rectangle | 1,457 → 1,458 | 891 | 4 |

At width five the rectangles lost two characters on Reinkingk and
saved one on Boeschenstain. At width twelve Reinkingk lost one.
Running the full line reader on the 12 changed crop and width pairs
gave two changed readings, both on the same Reinkingk line. All error
counts held (481/852 characters, 139/151 words, zero exact). This
targeted check does not establish an accuracy gain. Two alternating
decoder replay runs per build averaged 8.06 and 8.15 billion retired
instructions, 1.04 and 1.00 s user time, with peak RSS 22.6 and
21.5 MiB. Elapsed time ranged from 1.13 to 2.66 s.

### Deferring codec transitions

The legal extension check already determines whether a prefix can
finish. Without a lexicon, only surviving new prefixes need the full
list of active codec states. A matching live child already has it.

Compared with c5bbb4e, all 108 multi-ID probe outputs for chi_sim,
jpn and kor matched byte for byte. The same held for 108 additional
hin, ben and tam decodes. In three alternating small-build runs per
version on the first group, median instructions fell from 2.512 to
2.016 billion (19.7%), user time from 0.31 to 0.26 s and elapsed time
from 0.41 to 0.32 s. Peak RSS was 20.7 and 20.9 MiB. This measures
decoding on synthetic logits, excluding image inference.

### Lexicon word boundaries

With 12 labels spaced by 0.01 from 2.00 down and blank at -40,
use each label as a one-word dictionary in turn. Repeat with a
shared leading component forced on frame one for a two-ID codec.
Across widths 2, 4, 5, 6, 7 and 32 the 0.35-weighted bonus should
always win. At c704711, 28 of 144 cases missed it. At 27a6f94 all
passed, and all acoustic controls retained the strongest class.
Tests also force a low-ranked space before the last frame. Earlier
beam pruning can still lose a word before it reaches a boundary.

Repeat the 678 direct decodes above with a fixed test lexicon of German
articles and conjunctions, one entry per line without frequencies.

```text
der die das den dem des ein eine eines einem einen einer und oder aber denn sondern
```

All text and spans matched at all three revisions. Scoring completions
increased mean retired instructions from 71.76 to 77.41 billion over
two runs. Avoiding allocations and redundant normalization on short
words below U+0300 reduced that to 41.27 billion. Tests check the
composition and combining-class tables, NFC stability of all 768 code
points, a combining mark across tokens and the long-word fallback.
Mean user times were 6.15, 6.69 and 3.69 s, maximum RSS 27.8, 28.6
and 23.2 MiB. Elapsed ranges were 6.89–13.33, 7.31–14.14 and
4.06–9.89 s. This small dictionary probes decoder behavior and cost.

### Canonical dictionary keys and queries

At 9100a55, the beam lookup and dictionary loader both use NFC.
On six letters at widths 2, 5 and 32 the 18 decomposed-key misses
fell to zero. Across 13 padding lengths with both key forms, 156
cases agreed on prefix, complete token, split token and OOV scores.
At b58e6f2, literal case variants get distinct entries before folded
aliases are generated. Repeated NFC keys use the largest supplied
weight. The preferred spelling for an ambiguous case lookup has
the greatest frequency, with file order breaking ties.

At 586d4c3, direct lookup, scoring and correction accept decomposed
queries. Exact hits work even in a dictionary without any fuzzy
candidates. The focused test also compiled for wasm32-wasi. Replaying
the same 678 historical decodes and fixed dictionary returned byte
identical text and spans (41.41 billion instructions, 4.43 s user,
16.61 s elapsed and 24.5 MiB peak RSS). The historical dictionary
contains only ASCII and cannot measure gains for decomposed keys.

### Mirrored frames and small type

A four-pixel sampling cell shifted three pixels on reflection.
Reflecting the whole cell at 2eee710 reduced differences from 8/48
mirrored pairs to zero on synthetic 960 and 1,824 pixel wide frames.
At 1c1c51b the interline filter measures local contrast and checks
overlap of the upper and lower column projections. Across six shades,
three pitches, two stem variants and three layout modes, losses of
the entire small numeric row fell from 20/108 to zero. All five
neighboring body lines remained. Both changes preserved the 75 layout
controls, 11 later originals and 19 deskewed outputs. The interline
change also preserved all 1,786 KORIE field layouts.

### Narrow rows next to wider print

A minimum in the row ink projection can lie inside intact digits
when the other row has a much higher peak. Check the onset of ink
on both sides before choosing a cut. Moving the boundary for both
rows regressed two synthetic pages. Retaining the original wide
crop where most of the valley ink still crosses the proposed cut
removed those regressions.

Render eight digits at 78 pixels over a 47 pixel line, using PIL
text cropped to its ink bounds, ink 34 on paper 242. Repeat the
body four more times at fixed pitch. Vary the gap between the
digits and first line from overlap to clear separation.

* Times New Roman, Arial Bold, Arial Narrow and Courier New numbers
  over Times New Roman or Arial Bold, gaps −10, −5, 0, 4 and 12.
  Six of 40 narrow boxes clipped ink, now zero. Flipping the layouts
  vertically reduced five misses to zero.
* Georgia, Tahoma, Trebuchet MS and Verdana Bold over Georgia Bold
  or Tahoma, gaps −8, −3, 0, 3 and 10. Two misses in 40, now zero.

Score only the ten changed upright pages against the complete
synthetic text, including all repeated lines. Use the same
tessdata_best English weights for Zig and native (SHA-256
`8280aed0782fe27257a68ea10fe7ef324ca0f8d85bd2fd145d1c2b560bcb66ba`).
Character edits fell from 99 to 66 in 2,180 characters and word
edits from 35 to 30 in 370 words. Six pages improved, four stayed
level. Exact numbers increased from four to seven and exact pages
from zero to one. Native had 173 character edits, 38 word edits,
one exact number and zero exact pages. Instructions fell from
25.73 to 25.29 billion, user CPU from 2.72 to 2.67 s and elapsed
from 4.92 to 3.97 s. Peak RSS rose from 34.69 to 35.27 MiB.

All 91 development layouts, 19 deskewed views and 1,786 KORIE
field layouts stayed unchanged. A gain on historical stamps is
unverified. Test original scans separately from synthetic coverage.

### Margins around initials

Compare `46f908b` and `7859c49` on the 91 development layouts.
Sparse marks can precede an otherwise continuous engraved initial
or follow it below a blank row. Check column counts against line
pitch and keep the connected drawing and independent row tests.
A narrow upright in the margin and a new row below the cap both
veto the split in the regression fixture.

Four layouts changed. Score the entire pages in auto mode with
one thread and beam one. Use the same deu_latf weights in native
Tesseract and Zig (SHA-256
`7cd1b541e9d3884b9546a7d292c4f349cdb45ff646b4b43166dfc5099a8ad1a1`).

| OCR-D page | Character edits before → after | Word edits before → after | Native character / word edits |
|---|---:|---:|---:|
| glauber_opera01_1658_0032 | 546 → 376 | 259 → 250 | 349 / 212 |
| nn_vertrag_1525_0007 | 317 → 246 | 186 → 185 | 219 / 153 |
| rollenhagen_reysen_1603_0011 | 190 → 173 | 89 → 88 | 304 / 98 |
| trota_mordtbrenner_1540_0013 | 115 → 91 | 49 → 44 | 94 / 49 |

Matches at 0.5 IoU rose from 87 to 96 of 111 lines and at
0.75 from 47 to 64. No exact pages. On 5,262 characters and
839 words, CER fell from 22.20% to 16.84% and WER from 69.49%
to 67.58%. Native scored 18.36% and 61.03%. These pages were
selected for changed geometry. The separate glyph can still be
wrong, including an F for a nontext symbol on Trota.

One small build run per page took 8.83 → 8.56 s elapsed,
7.52 → 6.89 s user CPU and 88.74 → 83.29 billion instructions.
Peak RSS was 59.09 → 51.97 MiB. Three of 19 deskewed views
changed (Boeschenstain 0002, Glauber 0032 and Vertrag 0007).
All three improved, with 1,785 → 1,370 character edits and
915 → 892 word edits. All 1,786 KORIE field layouts agreed.

After freezing the patch, order unseen OCR-D GT-PAGE XML/TIFF
pairs at `379f597a8dada882e6c2e4f509dbf9fdf2ebffa1` by SHA-256 of
the XML repository path. Take the first three with a TextLine
and a drop-capital TextRegion. Check the Git blob IDs. Of 13
metadata files examined, the qualifying pages were Praetorius
Verrichtung 0110, Silesius Seelenlust 0010 and Praetorius
Syntagma II 0017. This holds out scans, not authors.

Only Syntagma improved (1,154 → 988 character edits and 309 →
304 word edits). On 4,043 characters and 620 words, CER fell
from 46.82% to 42.72% and WER from 87.90% to 87.10%. Native
scored 21.22% and 71.77%. Zero exact pages. Elapsed time rose
from 5.47 to 5.77 s, CPU went from 4.97 to 4.91 s, instructions
from 75.14 to 75.93 billion and peak RSS from 54.98 to 56.06 MiB.

Use these pages for development going forward. First localize
the 560 character gap on Syntagma with identical crops, then
inspect the Silesius header. Check spacing separately. RapidFuzz
alignments on the three pages count 225 deleted ASCII spaces
versus 94 in native output. Missing lines can also delete spaces.

**Follow-up on fixed crops.** Greedily pair boxes in descending
IoU order at 0.5, then compare individual lines without page retries.
For the 28 paired Syntagma lines the annotated polygons gave
287 Zig and 254 native raw-line character edits. Detected boxes
gave 425 and 414. On 19 Verrichtung lines the same comparison
was 101 and 100 versus 189 and 167. On 12 Silesius lines it was
86 and 117 versus 115 and 80. These exclude unpaired lines.

On Syntagma the existing optional deskew reduced whole-page edits
from 988 to 540 and word edits from 304 to 265. Neither of the
other scores moved. Prioritize projection through sloped baselines
on Syntagma, then repeated ornament bands on Silesius. Keep the
deskew flag unchanged and retain Heyden as a merge control.

### Sloping pairs

A residual band with two lines has only one gap. Estimate the
pitch from the distance between the two body centers in each of
three strips. Require consistent drift of both centers and the
valley. Check for long rule strokes before fitting parallel edges.
A fitted pair below an initial must leave that initial eligible
for separation. The tilted double rule on Ballenstedt at −1.5°
cost ten additional character edits in the first experiment.
The stroke check restored its original layout.

Compare with `65a2485` using the preceding auto page protocol.
Four of 94 development layouts changed. The 19 deskewed views
and 1,786 KORIE fields were identical. No new holdout claim.

| Page | Matches at 0.5 IoU | Character edits | Word edits |
|---|---:|---:|---:|
| Praetorius Syntagma 0017 | 28 → 31 | 988 → 756 | 304 → 285 |
| Arnold 0114 | 139 → 141 | 2,215 → 2,328 | 728 → 758 |
| Boeschenstain 0002 | 31 → 32 | 1,258 → 1,131 | 493 → 485 |
| Luther 0003 | 30 → 31 | 727 → 824 | 274 → 277 |

On 13,222 characters and 2,332 words CER fell from 39.24% to
38.11% and WER rose from 77.14% to 77.40%. Native Tesseract
scored 39.54% and 76.07%. No exact pages. Matches at 0.75
rose from 189 to 199 of 274 annotated lines.

Keep both page regressions in the score. In each case the only
changed output is the recovered passage. On Arnold the four
citation lines at y≈1118 follow text at y≈3300 in XML order.
On Luther the two lines at y≈1888 precede text at y≈1499.
Compare each replaced passage separately to the corresponding
source regions as a diagnostic. Arnold (zero-based PAGE lines
98–101) went from 185 to 50 character edits and 43 to 32 word
edits. Luther (13–14) went from 102 to 21 and 17 to 13.
The new readings recover printed text. The discrepancy between
physical order and the page transcript remains unresolved.

On these four pages, elapsed time increased from 25.73 to 38.10 s
under variable host load. User CPU rose from 17.79 to 19.73 s,
retired instructions from 181.13 to 190.21 billion and peak RSS
fell from 54.69 to 51.22 MiB. The extra recognition work matters.

For a separate synthetic test, use 42 px Georgia, Times New Roman,
Arial and Courier New at −2° to +2° in half-degree steps. Render
“Before the last train leaves the station,” with and without
“check the ticket and the time of arrival.” 48 pixels below.
Use bicubic rotation and the English weights above. The 36 single
lines remained exact. Two-line detections increased from 24 to
36 of 36. On 2,988 characters and 540 words, edits fell from 824
to one and 176 to one, respectively. Exact pairs rose from 23 to
35. Native had three character edits, zero word edits and 33 exact
pairs. Zig still read a period as a comma at −0.5° in Times New
Roman. Pair CPU went from 2.37 to 2.74 s and peak RSS from 34.22
to 35.16 MiB.

Next inspect the remaining Syntagma band at y=1747. In its left
strip one dense body breaks into two runs separated by one row.
Check stroke continuity before joining any fragments. Keep the
double rule and single-line controls and measure the cost of the
extra line reads separately from segmentation.

### Fragmented bodies inside sloping lines

On Syntagma 0017, one row in the left strip at y=1811 had
122 ink pixels against a strip mean of 123. Of these 102 reached
both adjacent rows. Treating the two shoulders as separate
bodies lost the paragraph pitch. Apply the existing continuous
stroke check before counting local bodies. An actual blank
row still prevents this join.

The first and last fitted crops were then only 31.7 and 30.7 px
high at a 63 px pitch. Recover the adjacent pitch if a horizontal
cut would enter the central half pitch around a measured body
center. On the binary mask, the two polygons now contain 22,642
and 19,069 ink pixels, up from 13,259 and 11,328. The middle
polygon stayed at 22,042. Extending every outer crop to one pitch
instead added eight character edits on Boeschenstain. Reject that
variant.

Relative to `e967f30`, Syntagma matches at 0.5 / 0.75 IoU rose
from 31 / 26 to 34 / 29 of 37. With the same auto page protocol,
character edits fell from 756 to 571 (31.91% → 24.10%) and word
edits from 285 to 272 (80.06% → 76.40%). Native had 428 and 235,
respectively. No exact pages. Elapsed time rose from 6.51 to
8.43 s under load, user CPU from 3.78 to 3.84 s and instructions
from 35.66 to 37.99 billion. Peak RSS fell from 51.22 to 42.30 MiB.

The other 93 development layouts, 19 deskewed views and 1,786
KORIE field layouts were unchanged. Inspect the remaining pair
at y=1561. Its last strip extends well past the end of the type.

### Measuring sloping pairs across the printed width

When only the middle strip confirms a pair, a margin of at least
one pitch can leave too little type in the outer projection.
Use columns with a quarter pitch of ink to repartition the band.
Require both centers and the gap to drift consistently in all three
strips again. Retain the full horizontal extent for ink tightening.

On Praetorius Syntagma 0017 the final strip originally began at
x=1331. The shorter second line ended around x=1510. Its body
appeared as two peaks separated by nine rows below the local mean.
The new fit recovered both lines. Matches at 0.5 / 0.75 IoU rose
from 34 / 29 to 35 / 30. With the preceding setup, character edits
fell from 571 to 447 (24.10% → 18.87%) and word edits from 272 to
261 (76.40% → 73.31%). Native still leads by 19 characters and
26 words. Elapsed time fell from 8.43 to 6.44 s under variable load.
User CPU rose from 3.84 to 4.10 s, instructions from 37.99 to
39.50 billion and peak RSS from 42.30 to 46.14 MiB.

Other development layouts were unchanged, including the deskew and
KORIE controls. Time PNG decode and segmentation only on Syntagma,
Boeschenstain, Heyden and Luther together. Two runs before both
changes took 8.65–8.68 billion retired instructions, 0.88–0.90 s
user CPU and 47.0 MiB peak RSS. After both changes they took
8.66 billion instructions, 0.91–0.92 s user CPU and 46.0–47.1 MiB.
The higher page reading cost includes recognizing extra rows.

### Independent overlap check

Freeze both changes before selecting new scans. Among the 59
metadata-only XML files left from the illustration and drop-cap
screens, score consecutive lines within a TextRegion that span
at least half the page width. Keep pairs where both top and bottom
advance. Divide vertical overlap by the shorter height. Of the 37
pages with at least 12 such pairs take the top three by median.
Verify XML and TIFF against the same OCR-D revision as above.
These are unseen scans from the same collection. High overlap is
a proxy for difficult crops. Measured skew varies.

| Scan | Estimated skew | Character edits before → after | Word edits before → after | Native edits |
|---|---:|---:|---:|---:|
| Pinder Epiphanie 0045 | 1.3° | 661 → 589 | 304 → 295 | 342 / 219 |
| Huebner Handbuch 0021 | 0.3° | 239 → 239 | 90 → 90 | 184 / 92 |
| Benner Herrnhuterey IV 0014 | 0.0° | 227 → 227 | 102 → 102 | 272 / 106 |

From `e967f30` across 4,789 characters and 750 words, CER fell
from 23.53% to 22.03% and WER from 66.13% to 64.93%. Native
scored 16.66% and 55.60%. No exact pages. Elapsed time went from
11.34 to 10.85 s, user CPU from 8.18 to 7.63 s, instructions
from 80.11 to 74.06 billion and peak RSS from 49.08 to 43.30 MiB.

Pinder gained two tight matches (27 → 29 at 0.75) while 36 of
41 lines matched at 0.5 in both builds. Its geometry already
matched the final result at `bb742d5`. The margin adjustment
contributed no further change here. Prioritize the remaining
247-character deficit on Pinder. Compare line inputs on the
36 paired crops and inspect the five unmatched lines.

After the overlap check, use Pinder as a development page. On
the same 36 matched lines, annotated crops gave 303 / 229 edits
in Zig and 295 / 216 in native raw-line mode (characters / words).
Detected rectangles gave 449 / 265 and 517 / 266 respectively.
Neither engine read a whole line exactly in either comparison.
Rectangles omit the sloping polygons used during page recognition.
Optional deskew on the whole page cut Zig errors from 589 / 295
to 406 / 264.

The five unpaired references include a folio number and a short
paragraph ending. The other three intersect a merged band beside
a two-line note. At y=1030–1119 the mask has a 22-pixel gutter
at x=1388–1409. Above it a fleck divides the gutter. The main
text and note have different baselines. Test independent strips
through this area and preserve the handwritten mark to the right.

### Short notes beside sloping pairs

Compare `77108a8` and the short-note pass on Pinder 0045.
This is now a development page. A pair of tilted lines fills one
band beside two lines of small type with a different baseline.
With the margin included the outer strip has no consistent valley.
The full-width region spans y=1031–1122 before padding.

When a justified edge resumes after a short protrusion, look for
a single tall band. Require a clear gutter, a sloping pair on the
inside and two independent bodies on the outside. Check that the
valleys differ at the gutter. Reject transfers of supported ink
from previous lines. Keep the body pair together before the note.
The handwritten mark stays inside the note crops and contributes
spurious punctuation.

On the original page matches rose from 36 to 37 of 41 at 0.5 IoU
and from 29 to 31 at 0.75. The other 96 development layouts, 19
deskewed views and 1,786 KORIE fields stayed identical. Resize the
same grayscale page with Lanczos at 50, 67, 75, 90, 100, 110, 125,
133 and 150 percent. Transform boxes back before matching. All nine
views gained matches. Totals went from 299 to 316 at 0.5 and
220 to 241 at 0.75. A first version missed the largest scale when
a narrow mark widened the next line as well. The final version
leaves that following line intact.

With the same automatic page protocol the original went from
24.29% to 20.95% CER and 75.45% to 73.66% WER. Elapsed time
rose from 5.03 to 8.09 s under load, user CPU from 3.54 to
3.58 s and instructions retired from 34.70 to 38.02 billion.
Peak RSS fell from 43.02 to 39.91 MiB. Two runs of PNG decode
and segmentation alone on Pinder, Boeschenstain, Heyden and
Luther took 8.86–8.87 billion instructions before and 8.86–8.88
billion after.

| Scale | Character edits | Word edits | Native character / word edits |
|---|---:|---:|---:|
| 50% | 964 → 891 | 303 → 300 | 361 / 247 |
| 100% | 589 → 508 | 295 → 288 | 342 / 219 |
| 150% | 649 → 572 | 291 → 285 | 415 / 213 |

All full transcripts had errors. The half-size gap of 530 characters
is the largest. Check alignment and line coverage there before
attributing it to resolution loss. At original scale measure the
effect of the existing optional deskew on this revision.

### Clipped outer bodies at reduced resolution

Compare with `8cb3fb1` on the same nine Pinder views. Optional
deskew estimated 1.3° at 50%, 100% and 150%. It produced 439,
406 and 382 character edits and 291, 264 and 256 word edits
respectively before this change. Keep deskew opt-in.

At half size two bands starting at y=607 and 698 contain three
lines each. The last body in the right third clears the local
mean for only five pixels. The usual six-pixel requirement loses
that entire strip's contribution. After the center strip confirms
a paragraph, reconsider a side strip with only one valley if
a partial body reaches the horizontal cut. Keep the full height
requirement on interior runs.

An experiment reconsidering established paragraphs also extended
a short line through a faint mark. This cost nine character edits
on a transformed Heyden 0013 control at 75%. Preserving those
paragraphs restored its layout and transcript (208 edits).
All 12 views at 50% and 75% of the original Boeschenstain 0002,
Heyden 0013, Silesius 0021, Wecker 0017, Alberti 0007 and
Praetorius Syntagma 0017 kept their layouts.

| Pinder scale | Matches at 0.5 / 0.75 IoU | Character edits | Word edits | Native edits |
|---|---:|---:|---:|---:|
| 50% | 30 / 23 → 36 / 27 | 891 → 543 | 300 → 277 | 361 / 247 |
| 75% | 33 / 27 → 36 / 28 | 693 → 532 | 302 → 292 | 352 / 236 |

These two resampled views of one development page went from
32.66% to 22.16% CER and 76.98% to 72.76% WER. Native scored
14.70% and 61.76%. No page was exact. Restoring six rows in
total raised elapsed time from 13.16 to 19.97 s under load,
user CPU from 7.38 to 8.90 s, instructions from 75.36 to 89.19
billion and peak RSS from 33.36 to 36.78 MiB.

The seven other scales, all 97 development layouts, 19 deskewed
views and 1,786 KORIE fields stayed unchanged. Compare the 182
remaining half-size edits over native against the 78-edit gap
with deskew. Measure short endings separately from full lines.

A separate synthetic margin probe reproduced a pair-splitting
failure. With 720 px of text in a 1,200 px band at 40 px pitch,
a detached six-column mark 10 px tall at x=1140 prevents a split
that succeeds at nine pixels. Check post-padding coverage as well
as the count. In a sweep across widths and slopes, 106 of 112
split pairs with a detached mark of height 1–16 lost it from
both polygons. Some are isolated specks. Distinguish type from
noise before broadening crops.

### Fitting sloping pairs across a margin

When the first projection fails, estimate the printed span from
groups of columns whose ink extends over more than one pitch.
Keep the full search width for padding. In the extrapolated pair,
assign each pixel center to its fitted strip before measuring
stroke support.

The 540 synthetic bands used both horizontal directions, five
body widths, three slopes and nine detached mark heights. Correct
splits rose from 164 to 180 of 180 sloping pairs. All 270 single
rows and 90 flat pairs stayed unsplit by this pass. Of 128
detached marks on sloping pairs, 28 were fully inside the upper
polygon, up from six. None entered the lower one. Eighty marks
were at or below the existing quarter-pitch threshold. The other
20 losses were in pairs that already had a complete projection.

A separate rendered control used two English lines at 41 px
pitch, with a detached digit on either end of the first row,
four fonts at 36 px and rotations of ±1°, ±1.5° and ±2°.
With automatic layout and beam one, five merged readings became
exact and the other 43 transcripts stayed identical.

| Engine | CER | WER | Exact / 48 |
|---|---:|---:|---:|
| Before | 10.54% | 18.60% | 17 |
| After | 1.44% | 8.18% | 22 |
| Native Tesseract | 2.94% | 7.14% | 0 |

On this control elapsed time rose from 11.31 to 12.14 s under
load, user CPU from 4.07 to 4.18 s, instructions from 36.32 to
40.59 billion and peak RSS from 34.47 to 35.89 MiB. Only the
Praetorius layout changed in 97 development views. Its text
was identical. Nine Pinder scales, 12 additional resized views
and 1,786 KORIE fields retained their layouts.

Applying sloping padding to every paragraph pulled marginal
text into the body on reduced Pinder views, adding nine character
edits at 50% and 75% combined. Refitting successful pairs also
lost a 0.75 overlap match on Arnold. Both variants were rejected.
Prioritize separating marginal notes from body lines before
extending mark recovery to complete projections.

### Short rows in overlapping stacks

On the half-size Pinder development page, the last line of body
text and the signature below it shared a 48 px band. The lightest
row at y=1091 passed through the hollow capital. At y=1087 only
six pixels on the two sides of the cut touched across it, counting
diagonals. For a short row in a confirmed stack, check for this
separation near the valley and require substantial type on both
sides. Keep the existing cuts when they already resolve the stack.

With 41 reference lines the half-size view went from 36 to 37
matches at 0.5 IoU and 27 to 28 at 0.75. Page errors fell from
543 to 499 of 2,425 characters (22.39% to 20.58% CER). Both had
277 word errors out of 391 (70.84% WER). The signature itself
still decoded incorrectly. Native Tesseract scored 14.89% CER
and 63.17% WER. No transcript was exact.

The extra line raised instructions from 47.92 to 48.59 billion.
Elapsed time was 3.80 and 4.28 s, user CPU 3.34 and 3.63 s and
peak RSS 39.23 and 40.36 MiB. The other eight scales, 12 resized
controls, 97 development layouts, 19 deskewed views and 1,786
KORIE fields were unchanged. Transfer to other short lines still
needs independent measurement.

The remaining half-size gap over native is 138 character edits.
Compare the two short paragraph endings and the lower paragraph
against deskewed crops. Preserve the handwritten note as a
separate region when investigating the printed body. It is
visible in the image and absent from the page reference.

### Short endings after a horizontal cut

Compare `b791076` to `4c0c49b`. When a line slopes down, the
last word of a paragraph can sit below its beginning and alongside
its end. A narrow final line may leave only one of three vertical
strips with two text bodies. Measure the interval to the preceding
row in all three strips. Check for a separate body on the predicted
grid and a valley over its own width. Leave the preceding row intact.

In the 97 development views, seven original layouts changed.
These are results on those seven only, with automatic segmentation,
one thread and beam one using the same German Fraktur model.

| Scan | Character edits before → after | Word edits before → after |
|---|---:|---:|
| Basilius 0023 | 154 → 133 | 81 → 79 |
| Boeschenstain 0002 | 1131 → 1020 | 485 → 475 |
| Calvi 0013 | 319 → 296 | 122 → 115 |
| Hohberg 0601 | 1155 → 1125 | 537 → 526 |
| Reinkingk 0017 | 458 → 449 | 234 → 232 |
| Wecker 0017 | 373 → 368 | 261 → 265 |
| Pinder 0045 | 508 → 488 | 288 → 288 |

CER fell from 24.81% to 23.49% and WER from 71.31% to 70.31%.
Native Tesseract scored 27.96% and 65.59%. On Wecker the last
body line became more legible and the signature got its own crop,
but decoded as “As”. Extra words from the digitization footer
remain. On Hohberg the reference combines two visible rows at
y=2865–2973 with the short ending first. Keep the original scores
and the visible reading order. With deskew enabled this was the
only change among 19 views, saving 10 character and three word
edits while losing one match at 0.75 IoU.

Across the seven pages elapsed time was 41.41 and 62.53 s under
variable load. User CPU was 26.90 and 26.24 s, retired instructions
261.50 and 266.36 billion and peak RSS 65.06 and 59.69 MiB.
Two alternating runs of PNG decode and segmentation alone on the
same four controls as the short-note test took 8.85–8.87 billion
instructions before and 8.87–8.88 billion after.

Pinder gained one match at 0.5 IoU on each of nine scales.
Of 12 other resized controls only Boeschenstain and Wecker
changed at 50% and 75%. Across these two scales for all three
books CER fell from 26.31% to 24.72% and WER from 76.10% to
75.46%. Native scored 15.95% and 65.78%. All 1,786 KORIE field
layouts and 72 rendered line counts stayed unchanged.

### Held-out short endings

Use cached PAGE metadata for previously unread TIFFs in the same
OCR-D snapshot and verify both blob IDs. Within each text region
look for a line wider than half the page followed by a line less
than one third its width with both y bounds advancing. Rank by
maximum vertical overlap divided by the shorter height. Take the
first three distinct volumes. These are new scans of previously
sampled books. Freeze the selection before inspecting the images.

Bohse 0007, Estor 0819 and Weigel 0112 all retained identical
layouts and transcripts. On 3,076 characters and 492 words,
both Zig versions scored 24.84% CER and 60.77% WER against
21.68% and 53.05% native. No complete page was exact in any
comparison above. The new set shows no measured transfer gain.
Prioritize Weigel's 109 extra character errors over native and
the 15 unmatched lines on Estor. Treat both as development pages
after inspecting them.

### Narrow gaps around calibration cards

Compare `c22f51c` with `6e32931`. Weigel 0112 is now a development
page. Its film gap measured 59 rows against a 65-row bar threshold.
In 41 consecutive rows no pixel reached paper brightness. Accept
a shorter gap only if both ends of the scan and the gap have a
fully dark core, the shorter side is small enough to be an insert
and its peak bright extent is substantially narrower. Test both
axes, both directions, a full-width rule, a shadow, an open edge
and two substantial leaves.

Four of 100 original and transformed development layouts changed.
Each lost two or three spurious lines. On Arnold 0114 the adjusted
paper extent also moved body boxes. At 0.5 IoU all 141 matches
remained, at 0.75 matches fell from 121 to 117. Investigate the
right edge of its second column separately from card detection.
On Weigel 0112 only the three card readings disappeared. At all
seven tested scales from 33% to 125% no line remained on the
card. None of the 19 deskewed controls or 1,786 receipt field
layouts changed.

| Scan | Character edits before → after | Word edits before → after | Native edits |
|---|---:|---:|---:|
| Arnold 0010 | 270 → 241 | 49 → 45 | 125 / 43 |
| Arnold 0114 | 2328 → 2294 | 758 → 755 | 3132 / 841 |
| Weigel 0016 | 342 → 275 | 171 → 159 | 259 / 147 |
| Weigel 0112 | 298 → 238 | 157 → 148 | 189 / 127 |

Across just these four scans CER fell from 34.94% to 32.89%
and WER from 70.15% to 68.42%. Native scored 39.98% and 71.57%,
with its aggregate dominated by Arnold 0114. Native had fewer
errors on the other three. No page was exact. Wall time was
16.94 and 20.70 s under load, user CPU 13.32 and 13.02 s,
retired instructions 133.63 and 129.62 billion and peak RSS
47.91 and 50.09 MiB.

### Detached glyphs on a full-width fit

Compare `e2f08ef` with `2ebec53`. A provisional horizontal cut can
cross an isolated glyph even if all strips contributed to the
slope. Measure a detached edge field in the fitted strip after
confirming a line-height gap in both projections. Leave wider
fields and ink touching the fitted cut alone. Projecting the
entire line changed unrelated body boxes. Allowing a cut field
included the top of Pinder's handwritten annotation at 50% and
75% scale. Both alternatives were rejected.

Measure inverted pixel intensity in the six source columns after
tightening, fitting and cropping the sloping pairs. Use widths
720, 780, 840 and 960, drifts 12 and 24 per 780 px, both mirrors,
two vertical positions seven pixels apart and mark heights 0–5,
9, 10 and 16. All 288 pairs split. Complete 16 px marks rose from
28 to 32 of 32. No neighboring crop contained mark ink. The
smaller marks still fell below the existing support requirement.

All 100 development layouts, nine Pinder scales, 12 other resized
views, 19 deskewed controls and 1,786 KORIE field layouts stayed
identical. The 48 rendered pairs with a detached digit also kept
identical layouts. No real-document CER or WER gain established.
Two runs of the four-page segmentation control took 8.86–8.87
billion instructions before and 8.88–8.91 billion after. User CPU
was 0.89–0.90 and 0.91–0.93 s. Peak RSS stayed below 46 MiB.
