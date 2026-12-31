# zig-ocr

High-performance, zero-dependency OCR & HTR (Handwritten Text Recognition) library, trainer, versioned C ABI (`libzig-ocr`), Bun FFI binding (`zig-ocr`), and standalone CLI (`ocr`) written in pure Zig — designed to replace both [Kraken](https://github.com/mittagessen/kraken) (`kraken` + `ketos`) and [Tesseract](https://github.com/tesseract-ocr/tesseract) with a single native binary.

## Highlights

- **Zero Runtime Dependencies**: Pure-Zig PNG, JPEG, multi-page TIFF, BMP, and PNM codecs, Lanczos-3 resampling, `nlbin` / sliding-window Sauvola / Otsu binarization, deskew, `CenterNormalizer` dewarping, archival card-strip cleaner (with dotted-baseline suppression & microfilm edge trimming), and NFC/NFD Unicode normalization.
- **Triple Model Format Compatibility**:
  - **Kraken 7 `.safetensors`** (read & write with full `kraken_meta` interoperability)
  - **Legacy Kraken CoreML `.mlmodel`** (pure-Zig Protobuf v3 wire decoder — no `coremltools`)
  - **Tesseract 4/5 `.traineddata`** (`TessdataManager` + `TESSDATA_LSTM` FP64/FP32 `tessdata_best` & INT8 `tessdata_fast` + `TESSDATA_LSTM_UNICHARSET` — no `libtesseract` or `libleptonica`)
- **Superior Decoding**: SIMD Greedy CTC + exact log-space **CTC Prefix Beam Search** + optional **Lexicon Prefix-Trie shallow fusion**, calibrated per-char/word/line confidence (0–100), normalized frame Shannon entropy, and exact pixel word bounding boxes.
- **Multi-Mode Layout Segmentation**: `line` (PSM 7), `column` and `block` (aliases using single-column projection, PSM 4 and 6), `sparse` (PSM 11), `auto` (X-Y cut `pageseg`), `multi` (automatic X-Y cut plus sparse detection), plus neural `blla` baseline segmentation.
- **Native CRNN+CTC Trainer (`ocr train`)**: Analytical reverse-mode backprop for Conv2d, GroupNorm, MaxPool2d, BiLSTM (BPTT), Linear, and log-space CTC Loss; AdamW + EMA weights + warmup/cosine LR + gradient clipping + on-the-fly augmentation & SpecAugment + `--base --resize union --freeze-backbone` transfer learning.
- **Rich Exporters**: Plain text, JSON, Tesseract-compatible 12-column TSV, hOCR, ALTO XML v4, and PageXML 2019-07-15.
- **Every Language Surface**: Native Zig module (`ocr`), versioned C ABI (`include/zig_ocr.h`), zero-copy Bun FFI binding (`ts/index.ts`), and 7-platform prebuilt CLI & shared libraries via Pantry.

## Requirements

- Zig `0.17.1`. `pantry install` provides it from `deps.yaml`.
- Bun 1.3.14 or newer, for the TypeScript/FFI binding and its tests.

## Quick Start

```sh
# Build CLI (`zig-out/bin/ocr`) and C ABI libraries (`zig-out/lib/libzig-ocr.*`)
zig build -Doptimize=fast
zig build lib -Doptimize=fast

# Fetch printed German + Fraktur models (from tessdata_best)
./zig-out/bin/ocr models get deu deu_latf -o storage/ocr/models

# Full-page OCR with word bounding boxes (replaces tesseract --psm 4 tsv)
./zig-out/bin/ocr read page.png -m storage/ocr/models/deu.traineddata -m storage/ocr/models/deu_latf.traineddata --mode column --format tsv

# Single-line / batch HTR with archival strip cleaning & lexicon beam search (replaces kraken)
./zig-out/bin/ocr read strip.png -m model_best.safetensors --mode line --preprocess card-strip --clean-name --beam-width 5 --lexicon names.txt

# Train / fine-tune a handwriting model (replaces ketos train)
./zig-out/bin/ocr train -t training.lst -e evaluation.lst -o models/nsdap --base base.mlmodel --resize union --freeze-backbone 250 --epochs 20 --ema 0.999 --augment
```

The Linux arm64 Bun package includes a baseline library and a build with the Arm dot product extension. The binding checks the kernel's hardware capability flags in `/proc/self/auxv` before trying `libzig-ocr-dotprod.so`. If the flags are unavailable or the optional library fails to load, it uses the baseline library. Explicit library paths and local builds retain precedence. The standalone CLI stays portable.

## Testing & Verification

```sh
zig build test --summary all            # All Zig modules, finite-diff gradient checks, synthetic HTR training, C99 smoke test
zig build test -Doptimize=safe          # ReleaseSafe verification
zig build fuzz -Dfuzz-iterations=20000  # Deterministic fuzzing across all parsers
zig build bench -- zig-out/bench.json   # zig-bench performance benchmarks
bun test ts                             # Bun FFI binding tests
bun scripts/check-pin.ts                # Toolchain & version pin check
```

## Recognition and batch output

Read and evaluation share the mode, preprocessing, normalization, thread, lexicon, and beam settings. A lexicon selects beam width 5 by default. An explicit `--beam-width` from 1 to 32 takes precedence in either order. Use `--normalization nfc|nfd|none` to control the form of decoded text and words. Both `--clean-name` and `--clean-form-name` enable form cleanup. JSON keeps the original reading in `raw_text` even for lines removed by cleanup.

Use `--seg-model PATH` on `read` or `segment` for neural baseline detection. When no usable ridges are found, the engine runs automatic classical segmentation and sets `segmentation_fallback` in JSON. With `--deskew`, the segmenter and recognizer share the rotated page. The engine maps the boxes back to the page before rotation.

```sh
ocr read archive.tif -m model.safetensors --all-pages -f alto -o archive.xml
ocr read archive.tif -m model.safetensors --all-pages -f pagexml -o 'page-{page}.xml'
ocr read --batch pages.jsonl -m model.safetensors --threads 4 -o readings.json
ocr preprocess --batch crops.jsonl --preset sauvola
```

For TIFF input, `--all-pages` writes a JSON array, one TSV or CSV table with one-based page numbers, or one hOCR or ALTO document. Multipage PAGE XML needs the `{page}` filename placeholder. Other image types retain single-image output, including when piped through stdin.

Each nonblank JSONL input line supplies `{"path":"scan.png"}` for recognition or `{"src":"scan.png","dst":"clean.png"}` for preprocessing. Recognition batches require JSON output. The ordered `results` array includes a zero-based `index` and one-based source `line` for each job, including invalid jobs. Records at or above the 1 MiB reader capacity return `RecordTooLong`. At most two jobs per worker are buffered, with a maximum of 32 batch workers. Rejected strips report `ok=false` and `rejected_sliver=true` in recognition JSON. Bun exposes `rejectedSliver`. File batches in the v1 ABI use newline separators, so Bun rejects empty paths and paths containing CR, LF or NUL.

### Repeating inference with a different decoder

When reading a batch twice with different beam widths or lexicons, a resident model can retain the network output before decoding. Enable this only for a bounded group of related reads on a trusted machine.

```ts
import { OcrModel } from 'zig-ocr'

using model = OcrModel.load('model.safetensors')
model.setInferenceCache(16 * 1024 * 1024)
const inputs = ['first.png', 'second.png']
const first = model.recognizeBatchFiles(inputs, { mode: 'line', threads: 1, beamWidth: 1 })
const second = model.recognizeBatchFiles(inputs, { mode: 'line', threads: 1, beamWidth: 5 })
console.log(model.inferenceCacheHits)
model.setInferenceCache(0)
```

Each hit saves one forward pass. The engine still reads and prepares each image and runs decoding and postprocessing. Reuse requires the same model handle, execution mode, tensor shape and every input byte. Entries include image data and logits in process memory. They are never written to disk by the cache.

The default is zero. The limit covers input and output tensors together, up to 64 MiB per model, plus a fixed index for 512 entries and allocator overhead. Oldest entries leave first. Contended accesses and oversized inputs can miss. Setting the limit again, quantizing or closing the model releases all entries. Configure the model only between calls with exclusive access. In C use `ocr_model_cache_v1` and `ocr_model_cache_hits_v1`.

### Measuring spaces between letters

Use `projectInkBytes` on an encoded page to measure the ink in each column of a line. The returned `Uint32Array` starts at the left edge of the rectangle. Each pixel contributes `max(white - gray, 0)` to its column. The default white level is 255. Lower it to ignore a pale background.

```ts
import { projectInkBytes } from 'zig-ocr'

const scan = await Bun.file('form.png').bytes()
const columns = projectInkBytes(scan, { x: 100, y: 50, width: 320, height: 40 }, 225)
```

The rectangle must fit in the image. In Zig, call `GrayImage.projectInk` directly on a decoded page. In C, pass a buffer of `width` unsigned 32-bit integers to `ocr_project_ink_bytes_v1`.

Use `projectInkRowsBytes(scan, region, white, bands)` for row sums. By default it returns one sum per row. To follow a sloping line, divide each row into vertical bands in a single decode. Pass an integer from 1 through `region.width`. Band `i` starts at `floor(i * region.width / bands)` pixels from the left edge. Read its sum at `rows[y * bands + i]` where `y` is relative to the top of the rectangle.

The Zig method `GrayImage.projectInkRows` and C function `ocr_project_ink_rows_bytes_v1` take a caller-owned buffer of `height * bands` unsigned 32-bit integers. Both check the full rectangle before writing.

For several measurements on one page, decode it once. The returned arrays remain usable after the image is closed.

```ts
import { InkImage } from 'zig-ocr'

using image = InkImage.decode(await Bun.file('form.png').bytes())
const region = { x: 100, y: 50, width: 320, height: 40 }
const columns = image.columns(region, 225)
const rows = image.rows(region, 180, 8)
```

Without `using`, call `image.close()` in a `finally` block. In C, pass the handle from `ocr_ink_decode_v1` to `ocr_ink_columns_v1` or `ocr_ink_rows_v1`, then call `ocr_ink_free_v1` once. The handle owns the grayscale pixels. You can release the encoded buffer immediately after decoding.

### Fixed-pitch form stamps

Use `segmentStampBytes` to locate serial numbers on a form. Supply a rectangle and the estimated spacing between glyph centres in pixels. Set `minCells` and `maxCells` to restrict run length within 3 to 12 cells. The defaults are 5 and 8.

```ts
import { segmentStampBytes } from 'zig-ocr'

const scan = await Bun.file('form.png').bytes()
const lines = segmentStampBytes(scan, { x: 100, y: 50, width: 320, height: 400, pitch: 16 })
for (const { x, y, cells } of lines)
  console.log(x, y, cells.length)
```

The detector returns the strongest run per horizontal band, up to 16 bands. The detector ranks standard-contrast bands first, then faded bands. Contrast adjustment affects detection only. Each result includes the left edge, vertical centre, fitted pitch and a relative score for ranking. Each cell is a 10 by 14 row-major array of ink intensities, with zero for white. The `before` and `after` cells give a classifier context for detecting a clipped number. A complete cell can touch either horizontal edge of the supplied rectangle. Samples outside the rectangle carry zero ink, so an empty context cell at an edge cannot rule out a longer number. Printed labels can also produce periodic runs. Verify candidate digits against the scan.

The same detector is available as `ocr.segment.stamps.detect` in Zig and `ocr_segment_stamps_bytes_v1` in C. Both use a working pitch of 16 pixels and cap the rescaled region at 4 million pixels, 4096 wide and 8192 high.

## Models and training

Use `ocr models get URL --sha256 HEX -o models` to check an expected SHA-256 digest for one download. Downloads are limited to 512 MiB and must load as models before installation. Missing parameters, incompatible tensor dimensions and ambiguous names are errors.

### Kraken line checkpoints

See the [real-scan benchmark](bench/scans.md) for recognition results on forms, receipts and historical books.

The repository includes three opt-in FP16 models. Choose the checkpoint for the
line you are reading. The CLI uses the model supplied with `-m`.

| Model | Intended use |
| --- | --- |
| [Modern print](models/modern-print.md) | Modern Latin letters, dates and numbers, adapted from Gallicorpora+ |
| [Antiqua](models/antiqua.md) | Polytonic Greek and Latin print, adapted from modern print |
| [Estrangela](models/estrangela.md) | Unpointed Syriac print using the 13 letters listed in the model card, spaces and periods |

```sh
zig-out/bin/ocr read tests/fixtures/kraken/date.png -m models/modern-print.safetensors --mode line -f text
zig-out/bin/ocr read tests/fixtures/kraken/book-test-0.png -m models/estrangela.safetensors --mode line -f text
```

Each model card includes its training recipe, scope and evaluation results.
The CLI tests exercise both raw and final transcripts with greedy and beam
decoding. To include the scanned Syriac line, set `KRAKEN_TEST_RESOURCES`
to a local copy of [Kraken's test resources](https://github.com/mittagessen/kraken/tree/fafc2c5a9af7dc5b3911fc2af62df475cc29969a/tests/resources)
containing `000236.png` and `000236.gt.txt` when running `python3 tests/cli.py`.

### Microfilm on white pages

For a dark film frame surrounded by pure white padding, page segmentation
can measure the film borders within the exposure. Line boxes still refer
to the original page. Frames with interrupted side bars may retain the
padding, including cases where another card crosses the frame edge.

### Line preparation

In single-line mode, an unrectified tall strip with repeated separated
glyphs or dense stroke crossings can contain a sideways page identifier.
The recognizer evaluates both quarter turns and projects the selected
word boxes back into the source coordinates. A tall shape alone cannot
trigger rotation. If broad paper margins obscure the stroke pattern,
the recognizer repeats the orientation check on the ink bounds. It
can exclude an isolated scanner rule at the edge. Card preprocessing
and page segmentation retain their own orientation handling.

Excess paper above and below the text can shrink letters during
resizing. On uncertain lines, variable-width Tesseract and grayscale
Kraken baseline models can compare a second view that retains the ink
band, including detached punctuation. A new reading must be nonempty
and improve the entropy-adjusted confidence by more than three points.

Tesseract keeps at least three rows of context above and below small
type, filling missing rows with the estimated paper color. When a
change in scale could move strokes across pooling cells, it can check
the reading on a third sampling grid. Synthetic paper stays outside
the reported word boxes.

Kraken also checks for one-sided margins around letters less than
twelve pixels tall. Losing a faint character can raise the average
confidence of the remaining characters. The recognizer compares CTC
tokens to distinguish a deletion or isolated substitution from changes
across a word. On short or ambiguous strips it can check the reading
with balanced margins. These comparisons can add inference time.

On bilevel strips, both engines check for a second line cut off at the top
or bottom. A fragment must contain several strokes, be separated by a gap
and leave substantial text in the center. In single-line mode, sparse
fragments require a wider gap. The recognizer clears them to paper while
keeping the margins. It crops denser fragments and maps word boxes to
the retained rows. On long binary strips, at least four disconnected
flecks near a side edge can indicate gutter noise. The recognizer
requires a full line height of clear paper between them and the text.

For long bilevel lines with variable-width Kraken models, the recognizer
also checks whether shifting columns brings the strokes into horizontal
alignment. It skips weak slopes and shifts that would clip more than 1%
of the ink. Word boxes map back to the original slope. Tesseract keeps
the original grid and separates thin horizontal form rules from touching
letter strokes before estimating the text height. A small island of ink
at a bilevel crop boundary can also distort that estimate. Tesseract
clears isolated edge fragments when a wide local gap separates them
from the main line.

On tightly cropped grayscale lines, tall letters or stray marks can
cause Tesseract to add too much vertical padding. When several rows
show repeated stems and the first reading has confidence below 95,
the recognizer can run a second pass with margins based on the main
body of the letters. This removes only added paper. The second reading
must improve the confidence score adjusted for entropy by more than
three points. This can increase recognition time on uncertain lines.

Variable-width models can also retry uncertain grayscale lines after
repairing one-pixel gaps between opposing strokes. This requires
repeated strokes near the middle of the line and skips crops with
a nearly solid horizontal rule near the edge. Kraken limits this pass
to grayscale baseline models and scans with variation in the paper
highlights. Both engines keep the repaired reading and its coordinate
mapping only if the text is nonempty and the adjusted score improves
by more than three points.

For uncertain grayscale text with closely spaced stems, Tesseract can
sample 25% more columns than the proportional width. It resamples from
the original grid in one step. Both polarities use the same width so
the decoded positions still map to the source. On high-resolution
bilevel print, unusually broad strokes can close the openings in letters.
Tesseract can also compare a reading with lighter stroke edges.

When widening a line changes just one character, the reader checks
whether both predictions align with the same isolated glyph. A closed
loop in the original ink can rule out an open letter, even if the wider
reading scores higher. The reader follows the light interior out to
the rim so even a diagonal opening keeps the loop from counting.

When a grayscale strip needs at least 2× vertical enlargement,
Tesseract can compare a second reading of uncertain small print.
For dense ink it lightens stroke edges. For a stem cut off at the side
it subdivides the pixels before interpolation. Otherwise it allows one
extra row of paper at each edge. All three preserve the source box.

Two similar gaps around a short midline symbol can disappear from an
otherwise confident reading. Tesseract compares the original with a
view that widens the gaps when they stand out from letter spacing.
The second reading must keep every glyph and existing space, add an
internal space and score within three points of the first or better.
Word boxes map through the inserted columns to the original scan.

Kraken grayscale baseline models can compare a second crop with equal
paper margins above and below the ink. The recognizer measures the text
band before resizing and rejects crops with a gap through the middle.
A margin can contain isolated dust. Larger detached marks prevent the
crop. On strips shorter than 16 pixels, the recognizer keeps all rows
and can extend the paper around the ink to cover the three-pixel
support of the Lanczos filter. Word boxes exclude synthetic padding.

For a single uncertain printed character, grayscale Kraken baseline
models and Tesseract can also use small [symbol classifiers](models/training/README.md#isolated-print-symbols).
They recognize digits, `& # % $ * + @ ?` and narrow punctuation (`:`, `/`, `-`)
from the original ink. Two crop thresholds must agree at high confidence.
Narrow marks also require a matching stroke layout. The selected line
model must have a matching codec entry, and its original alignment supplies
the word position. The classifier weights are embedded in the Zig build.

For an [isolated checkbox](models/training/README.md#isolated-checkboxes),
a separate classifier reads the frame and its interior directly.
A tick or cross gives `☑` and an empty frame gives `☐`. The result
has its own confidence and word rectangle. It can appear in raw and
normalized text even when the text codec lacks these symbols. The
reader skips this step for codecs containing `口`, `ロ` or `囗` to
avoid confusing a written character with a form control.

The reader checks confidence for each token before comparing it with
the printed glyph. A line can score 100% after rounding even when an
individual digit, letter or symbol is uncertain.

The first label can fire at frame zero, entirely inside the left
padding. In that case the reader can match it to the first ink
cluster if the cluster ends before the next label starts. It keeps
the original frame range and checks each later label independently.

For an isolated digit, two classifiers must agree. One learns to reject
lookalike letters. The other learns from numeric fields with clipped
strokes. In a number, the reader checks that each character lines up
with its own ink cluster and preserves the sign and decimal separator.
It can revise one uncertain token when the field classifier has support
from another digit or the classifier trained to distinguish letters.
Replacing a letter always needs agreement from both classifiers.

When a quantity shares a line with a price or an item number, the
reader checks their digits separately. It keeps the operator and
any spaces on their original frames. For a prefixed amount or a
price, two readings of the isolated decimal can also confirm an
ambiguous glyph. They must preserve the decimal separator and
every existing digit, and the numeric classifier must agree.
A capital just before a period can belong to an abbreviation.
The reader checks for a matching digit after the period with
similar dimensions and ink at the center.

In a printed Latin word, the [letter classifier](models/training/README.md#letters-in-printed-words)
can revise a single uncertain token. Each token has to align with a
separate group of ink columns and at least two other letters must
agree with the line model. The reader checks the proposed letter
against neighboring stems and descenders. It keeps the line reading
when the letter touches the bottom edge or only its case differs.

For [symbols inside text](models/training/README.md#symbols-embedded-in-a-line),
the reader checks each non-space token against its own ink cluster.
A symbol specialist and a second classifier must agree at two crop
thresholds. The original stroke size, vertical position and nearby
characters help distinguish a dash from an underline and a time
separator from a decimal point. Each accepted symbol keeps its
original frame range, including when several symbols occur together.

An [apostrophe](models/training/README.md#raised-apostrophes) may
leave a blank frame between two decoded characters. The reader
checks the detached stroke relative to the neighboring baseline
and looks for gaps on both sides. It needs a free frame and an
exact codec mapping for `'`. It preserves both neighboring spans.

At either end of a line, several printed asterisks can share one
label, or a single star can produce several labels. The reader checks
each separate ink cluster with both symbol classifiers. If the count
changes, it assigns each star a distinct frame within the group and
keeps the positions of surrounding words and spaces.

A minus sign can touch the left crop edge or disappear into the blank
frames before a number. The reader checks for a separate horizontal
stroke near the middle of the digits. Both classifiers must agree on
the sign and each remaining token must align with its own ink. A
recovered sign uses only frames before the first digit.

The [numeric punctuation classifier](models/training/README.md#periods-and-commas-in-numbers)
keeps the mark at its original height relative to nearby digits.
A visible tail below the baseline supports a comma. To recover a
missing point before two fractional digits, the reader requires
separate ink and unoccupied frames. The reader checks the leading
sign after placing the point so the digits on both sides line up
with their ink. When Tesseract trims side
margins, the reader checks the original pixels in the retained
columns if the page coordinates identify them exactly.

On forms, a solid border sometimes touches bold letters. Both engines
can compare a reading with the border removed, keeping stem ends that
continue through two neighboring rows. These extra passes can increase
latency. They use the same three-point margin and nonempty text check.

On textured grayscale scans, the recognizer checks local variation
before stretching the contrast. Smoothing applies to faint Kraken input
and can also apply at higher contrast for Tesseract, whose center-row
normalization can amplify fine dots.

Before resizing or adding white padding, the Kraken line transform measures
the intensity range and checks the four margins of the crop. If all agree on
the paper polarity, it maps dark or light ink onto white paper and stretches
the contrast. It leaves ambiguous margins and single-level differences alone.
This transform is shared by training and inference.

Kraken input dimensions follow the [image transforms](https://github.com/mittagessen/kraken/blob/main/kraken/lib/dataset/utils.py). With one dimension fixed, the other scales proportionally and the model's horizontal padding defaults to 16 pixels per side. A model with both dimensions fixed or both dynamic receives no extra columns. Single-channel box models with a fixed height above one pixel and a dynamic width use [center normalization](https://github.com/mittagessen/kraken/blob/main/kraken/lib/lineest.py). The box transform uses Otsu's threshold to measure ink position and spread, then samples the original grayscale pixels. When reducing the rectified strip, zig-ocr averages the area covered by each output pixel so that thin strokes and isolated punctuation contribute even between sample positions. Enlargement uses bilinear interpolation. Baseline models use proportional scaling for variable-width lines.

Tesseract recognition limits empty side margins to one horizontal sampling stride on pooled models. For tightly cropped text, it adds missing paper above and below the strokes before scaling. It maps word boxes back to the original crop. When closely spaced stems persist through most of the letter height, the resampler increases horizontal sampling by 50% to separate strokes before pooling. The convolution sees zero signed contrast outside the crop. Linear resizing follows [Leptonica’s grayscale sampling grid](https://github.com/DanBloomberg/leptonica/blob/master/src/scale1.c).

Tesseract models use the [scaled line width and center-row contrast estimate](https://github.com/tesseract-ocr/tesseract/blob/main/src/lstm/networkio.cpp). When all four margins are light, recognition retains the original polarity. Ambiguous margins trigger an [opposite polarity](https://github.com/tesseract-ocr/tesseract/blob/main/src/lstm/lstmrecognizer.cpp) check if the mean winning probability on nonblank frames is below 0.7. When all four margins are dark, the engine checks both polarities regardless of confidence. The higher-scoring output goes to CTC decoding. This can add a second inference pass.

Older safetensors exports marked `tesseract_signed` still use zero horizontal padding. New conversions record `tesseract_int_input` to preserve integer input rounding and clipping. Earlier exports without this field use floating-point input. To recover integer input behavior for a previously converted model, convert the original integer traineddata again.

### Mixed alphabets on one line

For a line containing both English and ancient Greek, supply both models
with `--mode line -m eng.traineddata -m grc.traineddata`. A single
model can only output characters covered by its codec.

When models share an input normalization mode but have complementary
alphabets, the recognizer compares words at the same image position.
The overlap must cover more than half of each word. A run can replace
the original words when each codec lacks most of the other reading's
characters and the local confidence gain covers the model's deficit
on the whole line plus seven points. The selected words keep their
own boxes and confidence scores. The original spacing stays in
`raw_text`. Text cleanup skips positional spelling votes between
these alphabets, even when word boundaries disagree.

### Reading order

The decoder groups components into tokens and applies the implicit rules of the [Unicode bidirectional algorithm](https://www.unicode.org/reports/tr9/) to each line. Text and words follow logical reading order. Timesteps and pixel coordinates stay attached to the original tokens, so a right-to-left line can have decreasing word positions. Numbers keep their internal order.

The engine infers the base direction from the first strong token. Mixed lines with an ambiguous base direction can have more than one plausible reading. The engine assumes plain OCR lines without explicit directional embeddings or isolates. Training accepts logical transcripts and orders complete tokens for left-to-right image traversal. The Zig codec's `encode` preserves caller order and `encodeVisual` produces the CTC training order.

### Multi-ID codecs

Kraken safetensors and CoreML models accept a bare text-to-ID map or a wrapped `c2l` map. For example, `{"c2l":{"ch":[1,2],"x":[1,1]," ":[3]}}` encodes `chx` as `[1,2,1,1]`. Encoding takes the longest matching text token. Zero is the CTC blank. Codes may share initial IDs, but each complete Kraken code must be unique and cannot prefix another code. See the [Kraken codec](https://github.com/mittagessen/kraken/blob/main/kraken/lib/codec.py).

Kraken imports preserve NFC, NFD and explicitly disabled normalization in
`hyper_params.normalization`. Transfer training applies the base model's
normalization before collecting labels. Native Kraken exports record that
setting alongside a bare token map and explicit VGSL layer names.

Tesseract traineddata models use the [LSTM recoder](https://github.com/tesseract-ocr/tesseract/blob/main/src/ccutil/unicharcompress.cpp). Loading moves the blank to row zero and remaps every component. For overlapping codes, the decoder covers as many IDs as possible, then prefers fewer tokens and the longest leftmost match. If several unichars share an identical code, the last entry supplies its reading. `ocr models convert` preserves these rules in safetensors with the `tesseract_recoder` flag alongside `c2l`. The `num_classes` field preserves unused trailing output rows. Only mapped classes and the blank can win a frame. Reserved rows still contribute to the probability distribution used for confidence.

Greedy decoding collapses repeated frames and removes blanks before resolving tokens. Two consecutive identical IDs require a separating blank frame. Incomplete fragments contribute no text or confidence. Beam search tracks valid continuations through blanks and scores complete tokens against the lexicon. Each token spans its first through last component and uses their mean confidence. In Zig, `span.ids(codec)` and `span.text(codec)` expose the complete mapping. `codec.numClasses()` counts network rows including blank.

When fine-tuning, `--resize union` keeps the base codes and adds unseen tokens. `--resize both` keeps tokens used in training and copies each shared output row once. `--resize new` builds a fresh alphabet from training codepoints and retains the blank row.

### Training

Training requires `-o PREFIX` and saves `PREFIX_best.safetensors`. Both the returned network and the checkpoint contain the parameters that earned the best validation CER, including EMA when enabled. Validation labels never extend the training vocabulary. Use `--manifest-relative` on `train` and `eval` to resolve image paths from the manifest directory. The default base is the working directory. A sibling `.gt.txt` file supplies the transcription. The CLI caches targets and loads pixels as workers need them. Each reload checks
the dimensions and SHA-256 of the decoded grayscale pixels against the initial
read. Changed pixels stop training or evaluation with `SampleImageChanged`.
When `-e` is supplied, training rejects identical images across the manifests
with `OverlappingManifestImages`, even under different names or encodings.
Group related scans and crops by original document before splitting. This
check cannot detect different views of the same source.

## Validation and measurements

Run `python3 tests/cli.py` after building the CLI. The test uses `xmllint` and checks the hashes of the [ALTO 4.4](https://www.loc.gov/standards/alto/v4/alto-4-4.xsd), [XLink](https://www.loc.gov/standards/mets/xlink.xsd) and [PAGE 2019](https://www.primaresearch.org/schema/PAGE/gts/pagecontent/2019-07-15/pagecontent.xsd) schemas. For offline checks set `OCR_SCHEMA_DIR` to a directory containing the original files named `alto.xsd`, `xlink.xsd` and `page.xsd`.

```sh
zig build -Doptimize=fast
zig build bench -- zig-out/bench.json
python3 bench/report.py zig-out/bench.json zig-out/bin/ocr
```

The benchmark suite measures kernels, a BiLSTM, CTC, and generated three-line pages. The companion `.pipeline.jsonl` records requested peak heap bytes during inference separately from resident model weights, plus single-run latency and text agreement. The synthetic models make comparisons repeatable. Use a labeled evaluation manifest for recognition accuracy. On Linux and macOS the report script adds a beam-memory chart and ordered batch timings with a large first page. CI keeps these measurements by commit on Ubuntu 24.04.

## License

The code is licensed under MIT. The [modern print](models/modern-print.md) and [Antiqua](models/antiqua.md) checkpoints are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
