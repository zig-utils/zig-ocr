# Reproduce the line data

The renderer uses AppKit on macOS. Recognition and training themselves run in Zig.
Use a fresh working directory for the generated PNGs, UTF-8 labels, manifests and
checkpoints. Run these commands from the repository root, in one shell.

```sh
zig build -Doptimize=fast -Daccelerate=true
ocr="$PWD/zig-out/bin/ocr"
source_dir="$PWD/models/training"
work=$(mktemp -d)
cd "$work"
clang -fobjc-arc -framework CoreText -framework AppKit "$source_dir/render.m" -o render
python3 "$source_dir/generate.py"
```

The generator uses separate seeds and rejects duplicate transcriptions across all
splits. Each row of a TSV holds the image stem, face, point size and transcription.
System font versions and display scale can affect rasterization. Keep the test
lists out of training and checkpoint selection.

## Modern Latin print

The first group includes dates, digit runs and short phrases. The second uses
random letter sequences to cover both cases independently of word frequency.
Rendering requires the macOS system font, Helvetica and Arial.

```sh
./render latin.tsv
./render letters.tsv
cat latin-train.lst letters-train.lst > mixed-train.lst
cat latin-val.lst letters-val.lst > mixed-val.lst
```

## Syriac

Put [SyrCOMEdessa.otf and SyrCOMTalada.otf](https://github.com/esoleyman/syriac-linux/tree/2c33d1baf3c82a285e574c598010feff382667f9/meltho-fonts/estrangelo)
under `$work/fonts/`. These are Meltho fonts by Beth Mardutho, The Syriac Institute.
The renderer registers them for its process only. It also uses the macOS Noto Sans
Syriac Regular font. The corpus contains random letter sequences, spaces and
periods. Varying character width, stroke thickness and word spacing gives the
network examples of gaps within and between words. The renderer paints
the black letters first and uses antialiased white outlines for thinning.
This preserves fractional ink coverage on fine strokes and periods.
Width, weight and spacing draw from a private random sequence seeded with
42 at the start of each file. Run the renderer on the whole TSV in order.

The second set balances single, doubled and tripled letters across the alphabet in varying positions.
The two `faces` sets use equal numbers of samples from all three fonts for
a second training stage.

```sh
./render book.tsv
./render clusters.tsv
cat book-train.lst clusters-train.lst > train.lst
cat book-val.lst clusters-val.lst > val.lst
./render faces-words.tsv
./render faces-short.tsv
cat faces-words-train.lst faces-short-train.lst > faces-train.lst
cat faces-words-val.lst faces-short-val.lst > faces-val.lst
```

## Syriac letter combinations

The `contexts` set covers each letter in runs of one, two and three in each
font. Each combination appears at both ends of a line and between other words.
The `neighbors` set covers every ordered pair of adjacent one-letter words in
each font. Longer words, punctuation and position vary around each pair.

Mix the new training lines with the previous four sets so that the model still
sees longer joined words and punctuation. The same split names on all six
sets keep training and validation separate.

```sh
./render contexts.tsv
./render neighbors.tsv
for split in train val; do
  cat book-"$split".lst clusters-"$split".lst faces-words-"$split".lst \
    faces-short-"$split".lst contexts-"$split".lst neighbors-"$split".lst > syriac-"$split".lst
done
```

## Compare renderer versions

To reproduce the earlier training images, reuse the same lists and fonts
in a separate directory. Older versions rasterized the white outline as
a binary mask. That could erase small marks, including the final period
on `contexts-test-24`. Keep the two versions in their respective splits.

```sh
mkdir original
git -C "$source_dir" show 25eaa40:models/training/render.m > original/render.m
clang -fobjc-arc -framework CoreText -framework AppKit original/render.m -o original/render
ln -s ../fonts original/fonts
(
  cd original
  for group in book clusters faces-words faces-short contexts neighbors; do
    ./render "../$group.tsv"
  done
)
for split in train val; do
  sed 's,^,original/,' "syriac-$split.lst" > "original-$split.lst"
done
```

## Low-resolution Latin print

After rendering the modern Latin sets above, run the following in the same
working directory. The scan generator uses Python 3.11 with Pillow 13.0.0
and nine macOS supplemental font faces. See `FACES` in [scans.py](scans.py)
for the required fonts. Each sample starts at four times the target size.
The generator varies the paper margins and horizontal scale, resamples the
glyphs, and thresholds a portion of the lines to simulate bilevel documents.
It rejects labels already present in any Latin or random-letter split.

```sh
python3 "$source_dir/scans.py"
cat scans-train.lst latin-train.lst letters-train.lst > all-train.lst
cat scans-val.lst latin-val.lst letters-val.lst > all-val.lst
```

This adds 1,200 training, 120 validation and 200 test examples. Keep
`scans-test.lst` out of checkpoint selection. The [model card](../modern-print.md)
records the base checkpoint and training commands.

## Small printed fields

Run [documents.py](documents.py) in the working directory used above, after
rendering the clean and low-resolution Latin sets. The generator reads their
labels to keep the new splits disjoint. In addition to the previous faces, it
uses Arial Italic, Courier New Bold, Tahoma, Times New Roman Italic, Arial
Unicode and Apple Symbols. Use the same Python and Pillow versions.

```sh
python3 "$source_dir/documents.py"
(
  cat documents-train.lst
  head -n 300 scans-train.lst
  head -n 100 latin-train.lst
  head -n 100 letters-train.lst
) > field-train.lst
cat documents-val.lst scans-val.lst letters-val.lst latin-val.lst > field-val.lst
```

This stage simulates a page printed at high resolution, scanned to bilevel
pixels, then reduced to grayscale. It varies the sampling grid, stroke weight,
blur, case, font and space above and below the ink. The training split includes
isolated checked and unchecked boxes rendered at different sizes. Validation
and test include boxes next to unseen digit sequences. The 2,000 new fields and
500 examples from earlier stages form the training set. Use the 352 validation
lines for checkpoint selection. Keep the 240 lines in `documents-test.lst`
separate for evaluation.

## Isolated glyphs

Short fields also occur as a single mark. [glyphs.py](glyphs.py) renders
582 examples using the fonts from the previous stage. It uses both tight
crops and line-height boxes so the model sees the relative position of a
period, comma or dash. Each letter and digit appears five times and each
punctuation mark or form symbol appears 17 times.

Run these commands after generating the small fields. The remaining 932
training examples preserve exposure to words and longer sequences. Reuse
the field validation split. None of the isolated labels occur in validation
or in the four synthetic test splits.

```sh
python3 "$source_dir/glyphs.py"
(
  cat glyphs-train.lst letters-train.lst latin-train.lst
  head -n 200 scans-train.lst
  tail -n 360 documents-train.lst
) > symbol-train.lst
```

## Thermal print

Run [thermal.py](thermal.py) after the other Latin generators. This stage
covers longer numeric sequences, uppercase words and lines of monospaced
print. It rasterizes a binary dot grid, varies the grid pitch, drops a
fraction of the printed dots and samples the page at a separate scanner
resolution. The generator uses Andale Mono, PT Mono, Courier New Bold,
Menlo, Courier, Arial Narrow, Arial Narrow Bold and Times New Roman on macOS.

```sh
python3 "$source_dir/thermal.py"
(
  cat thermal-train.lst
  head -n 320 documents-train.lst
  head -n 160 scans-train.lst
  head -n 160 glyphs-train.lst
  cat letters-train.lst latin-train.lst
) > train.lst
cat thermal-val.lst field-val.lst > val.lst
```

The 1,152 new training lines and 1,012 examples from prior stages give
2,164 training pairs. Select the checkpoint on 472 validation pairs.
The 200 lines in `thermal-test.lst` are separate. The generator excludes
transcriptions from earlier stages and rejects repeats across splits.

## Greek and Latin print

Run [antiqua.py](antiqua.py) after the Latin stages through thermal print.
It draws mixed lines using Times New Roman (regular, italic and bold)
and Arial at 96 pixels, then resamples and thresholds each image on a
separate scan grid. The Greek samples mix common words with random
letter sequences to expose rare characters and combining marks. One in
four lines uses only Latin text. The generator reads earlier labels to
avoid repeats. It uses no transcriptions or pixels from the scan benchmark.

```sh
python3 "$source_dir/antiqua.py"
(
  cat antiqua-train.lst
  head -n 240 thermal-train.lst
  head -n 300 documents-train.lst
  head -n 160 scans-train.lst
  head -n 120 glyphs-train.lst
  cat letters-train.lst latin-train.lst
) > mixed.lst
cat antiqua-val.lst thermal-val.lst documents-val.lst scans-val.lst \
  letters-val.lst latin-val.lst > valid.lst
```

This combines 1,536 new lines and 1,192 earlier training examples.
Use the 632 validation lines for checkpoint selection. Reserve the
240 lines in `antiqua-test.lst` for evaluation.

## Modern print weight transfer

To rebuild the distributed modern print checkpoint, run the following
from the repository root with NumPy 2.4.6. Use the thermal checkpoint
from before the alphabet extension. Antiqua was fine-tuned from that
exact checkpoint and kept all its existing label IDs.

```sh
work=$(mktemp -d)
git show b2b1156:models/modern-print.safetensors > "$work/thermal.safetensors"
python3 models/training/transfer.py "$work/thermal.safetensors" \
  models/antiqua.safetensors "$work/modern-print.safetensors"
shasum -a 256 "$work/modern-print.safetensors"
python3 models/training/test_transfer.py
```

[transfer.py](transfer.py) checks both inputs, interpolates the shared
weights (85% thermal, 15% Antiqua) in FP32, and rounds once to FP16.
It copies the extended alphabet and its 13 additional classifier rows
from Antiqua. The script checks this intermediate checkpoint against
the SHA-256 recorded for the blended model at `020948f`.

The blended model supplies the convolution layers and first bidirectional
LSTM. For each direction in the last two LSTMs, the script places the
200 blended units alongside 200 Antiqua units. Each group has its own
recurrent state. Both see the same first-layer output. The final LSTM
receives the matching forward and reverse features from the previous
layer. All four gates use this ordering.

One CTC head combines these features. Rows for Greek characters and
combining marks use the Antiqua group. The remaining rows, including
the blank, use the blended group. Every label competes at every time
step. The script verifies the final SHA-256 before writing the file.
The tests check the combined matrix products against independent gate
and output calculations.

## Isolated print symbols

A single character offers little context for a recurrent line reader.
The auxiliary classifier in `src/recognize/PrintSymbol.zig` sees a
12 × 12 grid of ink coverage. A 128-unit ReLU layer feeds a softmax
over rejection and the eight characters `&#%$*+@?`, in that order.
The Zig reader uses the same area integrals as the Python trainer.
It requires a score of at least 0.999 for the same symbol at 35% and
55% foreground contrast. These scores can be overconfident on new fonts.

The training script renders 64,000 synthetic examples. Negatives include
letters, numbers, punctuation, short pairs and neighboring stroke
fragments. Separate validation uses four held-out font faces. No benchmark
images or reference strings enter training. The script uses the macOS
supplemental fonts listed in `scans.py` and `symbols.py`. To reproduce
the weights from the repository root with Python 3.11, NumPy 2.4.6 and
Pillow 13.0.0, run

```sh
work=$(mktemp -d)
VECLIB_MAXIMUM_THREADS=1 python3.11 models/training/symbols.py "$work/symbols.f32"
cmp "$work/symbols.f32" src/recognize/symbols.f32
```

The file contains little-endian float32 values in row-major order.
The arrays are the input kernel (144 × 128), hidden biases (128),
output kernel (128 × 9) and output biases (9). The checked-in file has
SHA-256 `b668a8472cf0d571bfed3d2a338d96b0fc5f7d563fd480ff39ac3b594bd38284`.
Font revisions and numerical libraries can change the result.

On 8,000 validation crops with measurable ink at both thresholds,
3,319 depicted one of the target symbols. The classifier accepted
2,845 crops, including one low-resolution `S` mistaken for `$`.
This measures the classifier on its own. The line reader also requires
a single aligned character below 99 confidence and a supported codec
entry. It keeps the line model's prediction in all other cases.

### Narrow punctuation

A second set of weights handles isolated colons, forward slashes and
horizontal dashes. Stretching a one-pixel dash to fill a square would
turn it into a solid block. The grid therefore includes enough paper
to keep the longer axis at most twice the length of the shorter one.
At half contrast the reader also checks for two bands of ink in a colon,
a stroke on every row of a slash, or an unbroken row across a dash.

Run the same trainer with the punctuation recipe to reproduce the file.

```sh
VECLIB_MAXIMUM_THREADS=1 python3.11 models/training/symbols.py --marks "$work/marks.f32"
cmp "$work/marks.f32" src/recognize/marks.f32
```

The file layout is the same, with 64 hidden units and four outputs
(rejection, `:`, `/`, `-`). The file has SHA-256
`8e8abbd36e0b0e7eb9880370a8bbaa89d94bdeb641535b05398bf1d9294cd7e3`.
Training uses 40,000 synthetic examples. Of 10,000 held-out crops,
3,877 depicted one of these marks. The classifier accepted 2,719 and
made three errors before the stroke and line-model checks.

### Isolated digits and numeric fields

Two classifiers share the aspect-preserving grid used for narrow marks.
The first learns digits among letters, punctuation and pairs on 80,000
synthetic examples. The second learns digits in numeric fields on 72,000
examples. Its negatives include punctuation and joined pairs. Some
positive examples have a clipped stroke to simulate faint edges between
neighboring digits.

```sh
for recipe in digits field; do
    VECLIB_MAXIMUM_THREADS=1 python3.11 models/training/symbols.py "--$recipe" "$work/$recipe.f32"
    cmp "$work/$recipe.f32" "src/recognize/$recipe.f32"
done
```

Each file stores a 144 × 128 input kernel, 128 hidden biases, a 128 × 11
output kernel and 11 output biases in the same float32 layout. Output
zero means rejection, followed by the digits in ascending order.

| Weights | SHA-256 |
| --- | --- |
| `digits.f32` | `aae21fb8200b6fdd6a07a20df7f35f50af3c4983c6935e950e182180b059f1f5` |
| `field.f32` | `5e038db2c17b76827e10c93e00a1e97a65166cfc204dd431d5cd802fad6c2601` |

Each trainer checks 12,000 synthetic crops rendered with held-out fonts.
At a minimum softmax score of 0.999 on both views, the first classifier
accepted 3,657 crops with no errors and the second accepted 7,479 with
five errors on its own validation set. Requiring both classifiers to
agree at 0.99 on the first set accepted 3,934 crops with one error.
These scores measure the classifiers before line alignment and codec
checks. They do not estimate accuracy on real documents.

### Letters in printed words

The letter model uses the same grid as the digit classifiers. It learns
from 208,000 synthetic crops. About four in five contain a Latin letter.
The rejection examples include digits, punctuation and joined pairs.

```sh
VECLIB_MAXIMUM_THREADS=1 python3.11 models/training/symbols.py --letters "$work/letters.f32"
cmp "$work/letters.f32" src/recognize/letters.f32
```

The file contains a 144 × 192 input kernel, 192 hidden biases, a 192 × 53
output kernel and 53 output biases in little-endian float32 format.
The first output is rejection, followed by lowercase `a` through `z`
and uppercase `A` through `Z`. The SHA-256 digest is
`e7f4e6278913f5804dbbedeba2d1e6c23c3eca9f0a77effd405b4012dfc07671`.

Of 21,000 validation crops rendered in held-out fonts, 16,893 contained
letters. At a minimum score of 0.999 on both views, the classifier
accepted 9,604 crops and misclassified 19 of them. Tight normalization
can erase distinctions in height and baseline position. The word
reader checks these against neighboring glyphs in the original image
and keeps the original token if the proposed change affects only case.

### Symbols embedded in a line

A classifier trained on isolated punctuation can give a high score to
a partial letter between two other strokes. The second classifier sees
compact symbols and narrow marks together. Its rejection class includes
Latin letters, lowercase Greek letters, digits, other punctuation and
pairs of characters. Training uses 136,000 synthetic crops.

```sh
VECLIB_MAXIMUM_THREADS=1 python3.11 models/training/symbols.py --inline "$work/inline.f32"
cmp "$work/inline.f32" src/recognize/inline.f32
```

The arrays in little-endian float32 order are the 144 × 160 input
kernel, 160 hidden biases, 160 × 12 output kernel and 12 output biases.
Rejection comes first, followed by the characters in `&#%$*+@?:/-`.
The SHA-256 digest is
`7c9baf2f6b67c0fd51cf862a053662c59c125665e123aa1560eb22ac74409d16`.

On 16,000 held-out synthetic examples, 7,194 contained target symbols.
At the trainer's two-view minimum score of 0.999, the joint classifier
accepted 5,761 and made seven mistakes. The line reader requires a score
of at least 0.99 from both classifiers on both views. At least one
classifier must also reach 0.999 on both views. It also checks the original character height,
line-model alignment and neighboring tokens.

### Periods and commas in numbers

A tight box around a period or comma loses the position of the tail
relative to the digits. This classifier measures the mark in a square
centered on the baseline, with sides three quarters of the digit height.
It uses the same 12 × 12 coverage grid as the other print classifiers.
Training renders 72,000 synthetic samples. The baseline comes from the
zero in the same font, at the same size and stroke width.

```sh
VECLIB_MAXIMUM_THREADS=1 python3.11 models/training/stops.py "$work/stops.f32"
cmp "$work/stops.f32" src/recognize/stops.f32
```

The file stores a 144 × 64 kernel, 64 biases, a 64 × 3 kernel and three
biases as little-endian float32 values. The outputs are rejection,
period and comma. Its SHA-256 digest is
`c77a9c30ca8c0c56591bfb79d75cd82dba9213d689b0578c88e0325c9de3f3a7`.

Of 12,000 synthetic samples from held-out fonts, 11,369 contained a
period or comma. Both views scored at least 0.999 for the same mark
on 5,298 samples, all correct. At the reader's thresholds of 0.90 for
a period and 0.99 for a comma, the classifier alone accepted 5,365
periods with 80 errors and 5,371 commas with no errors. The reader
also checks baseline agreement, descender depth and alignment.

### Isolated checkboxes

`boxes.py` draws empty frames and frames containing ticks and crosses.
Negative examples include curved or open frames, loose marks, letters,
numbers, and pairs of digits with overlapping edges. The model trains
on 96,000 synthetic crops. Its three outputs represent rejection,
an empty box and a marked box.

```sh
VECLIB_MAXIMUM_THREADS=1 python3.11 models/training/boxes.py "$work/boxes.f32"
cmp "$work/boxes.f32" src/recognize/boxes.f32
```

The file stores a 144 × 96 kernel, 96 biases, a 96 × 3 kernel and
three biases as little-endian float32 values. Its SHA-256 digest is
`35dd6041c5295c80f65566c3970f23e1f7cd8561fd7fa00ede3483343dd3d1ff`.

Of 16,000 validation crops, 3,020 contained an empty box and 3,078 a
marked box. With a minimum score of 0.95 on both views the classifier
accepted 2,917 empty and 3,007 marked boxes with no errors. The reader
also checks all four sides, horizontal continuity and the ink in the
central third of the frame.

### Raised apostrophes

`apostrophes.py` reuses the baseline and font sampler for numeric
punctuation. The square input includes the space below the mark down
to the baseline. Training uses 48,000 synthetic samples, including
partial letters, other punctuation and broken strokes.

```sh
VECLIB_MAXIMUM_THREADS=1 python3.11 models/training/apostrophes.py "$work/apostrophes.f32"
cmp "$work/apostrophes.f32" src/recognize/apostrophes.f32
```

The file stores a 144 × 48 kernel, 48 biases, a 48 × 2 kernel and
two biases as little-endian float32 values. The outputs are rejection
and apostrophe. Its SHA-256 digest is
`c3707cacc2aad5d741c39f25c2da34ef0b8c02bd50c1f5605cd1dc764552d731`.

Of 12,000 held-out samples, 4,887 contained an apostrophe. At a
minimum score of 0.95 on both views, the classifier alone accepted
4,083 samples with 17 errors. The reader also checks the adjoining
letters, the height and density of the stroke, and the gaps beside it.

### Slashed zeros and the loops of six and nine

A thermal printer can produce a six with a diagonal lead-in, a shape
that a line model can confuse with a four. A slashed zero has ink in
the middle where ordinary zeros have paper. The classifier in
`counters.py` learns these shapes from 96,000 synthetic examples.
It renders printer dots and scanning blur at separate resolutions.
Plain ovals, ordinary zeros, at signs, other characters and joined
pairs provide rejection examples. No scan crops enter training.

Using the same environment and fonts as the isolated symbol models,
run the following commands from the repository root.

```sh
VECLIB_MAXIMUM_THREADS=1 python3.11 models/training/counters.py "$work/counters.f32"
cmp "$work/counters.f32" src/recognize/counters.f32
```

The little-endian float32 arrays contain a 144 × 128 input kernel,
128 biases, a 128 × 4 output kernel and four biases. The outputs are
rejection, slashed zero, six and nine in that order. The SHA-256 of
`counters.f32` is
`4328d0e0eaeaf6ced83e20fb52b7534c4ee0c141d77c1471f5804514f491b568`.

At a minimum probability of 0.999 for the same class on both crops,
the classifier gave the following results on 16,000 separate synthetic
samples. The validation generator uses a new seed and held-out faces
for the font examples. The geometric examples use the same drawing
rules as training. These counts measure the classifier alone.

| Glyph | Positives | Accepted | Incorrect among accepted |
|---|---:|---:|---:|
| Slashed zero | 1,634 | 1,530 | 0 |
| Six | 2,465 | 2,343 | 0 |
| Nine | 2,366 | 2,244 | 0 |
