# Modern print line recognizer

Use this FP16 checkpoint on cropped, horizontal lines of modern Latin print.
The training examples cover upper and lowercase ASCII letters, spaces, digits,
decimal prices, separators, punctuation and checkboxes on clean and low-resolution lines.
For historical French or other writing systems, evaluate an appropriate model on
your own material. The inherited alphabet alone does not establish accuracy.

```sh
zig-out/bin/ocr read line.png -m models/modern-print.safetensors --mode line -f text
```

## Source and license

This checkpoint adapts [Gallicorpora+](https://zenodo.org/records/7410529)
by Ariane Pinche and Simon Gabay (2022), a model for early modern and
nineteenth-century French print. The original and this adapted checkpoint
are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Retain attribution and indicate modifications when redistributing it.

The base was Kraken's [Gallicorpora+_best.safetensors](https://github.com/mittagessen/kraken/blob/fafc2c5a9af7dc5b3911fc2af62df475cc29969a/tests/resources/Gallicorpora%2B_best.safetensors).
Changes include expanding the classifier from 161 to 163 classes to encode
`W` and `w`, then to 164 to include `/`. The field adaptation adds
`$`, `%`, `+`, `=`, `@`, `☐` and `☑`, bringing the total to 171 classes.
The final checkpoint combines the thermal stage with its [Antiqua](antiqua.md)
descendant. It has 184 classes including the CTC blank. Both adaptations
used synthetic training lines.

## Training

Follow the [data preparation instructions](training/README.md) for Latin.
Place the linked base file in the working directory and run the following in
the same shell. The first stage used 372 training lines and selected epoch 4 by
minimum character error rate (CER) on 72 validation lines.

```sh
echo 'b78c42da0dec9c848ce7098bde4a212018895f84273e931956f1d459df6b2be2  Gallicorpora+_best.safetensors' | shasum -a 256 -c -
"$ocr" train --base Gallicorpora+_best.safetensors -t mixed-train.lst -e mixed-val.lst \
  -o balanced --epochs 5 --warmup 12 --lrate 0.00025 --threads 2
"$ocr" models convert balanced_best.safetensors modern-print.safetensors --fp16
"$ocr" eval -m modern-print.safetensors -e latin-test.lst --threads 2
"$ocr" eval -m modern-print.safetensors -e letters-test.lst --threads 2
```

### Scan adaptation

Use the [low-resolution Latin sets](training/README.md#low-resolution-latin-print)
with the clean training and validation sets. Stage two uses 1,572 training
lines and 192 validation lines. The published model started from the first
stage FP16 checkpoint in commit [e62f8bd](https://github.com/zig-utils/zig-ocr/tree/e62f8bd/models).
The lowest validation CER was 2.60% at epoch 3. The trainer saves the
best weights automatically. Scores can vary with system fonts and hardware.

```sh
echo '1d392cfe3682a728dba763b67d0c011e3bf08e42b615dda4b69ae8cd31d53b2a  modern-print.safetensors' | shasum -a 256 -c -
"$ocr" train --base modern-print.safetensors -t all-train.lst -e all-val.lst \
  -o scans --epochs 4 --warmup 20 --lrate 0.00015 --threads 3
"$ocr" models convert scans_best.safetensors scan-print.safetensors --fp16
for split in latin letters scans; do
  "$ocr" eval -m scan-print.safetensors -e "$split-test.lst" --threads 2
done
```

### Forms and isolated characters

Prepare the [small fields and isolated glyphs](training/README.md#small-printed-fields).
Start with the FP16 model from [bf73959](https://github.com/zig-utils/zig-ocr/tree/bf73959/models)
as `scan-print.safetensors`. Training on 2,500 lines reached 2.48% CER at
epoch 3 on the 352 validation lines. One more epoch on 1,514 examples with
an exponential moving average of the weights reached 2.26% on that split.

```sh
echo '566271e06f0e74ff2aac4278cf96383cf15d7adf604d7dfa3aa5ede3cd85c5f8  scan-print.safetensors' | shasum -a 256 -c -
"$ocr" train --base scan-print.safetensors -t field-train.lst -e field-val.lst \
  -o field --epochs 3 --warmup 32 --lrate 0.00013 --threads 3
"$ocr" models convert field_best.safetensors fields.safetensors --fp16
"$ocr" train --base fields.safetensors -t symbol-train.lst -e field-val.lst \
  -o glyphs --epochs 1 --warmup 20 --lrate 0.000055 --ema 0.998 --threads 3
"$ocr" models convert glyphs_best.safetensors field-print.safetensors --fp16
for split in latin letters scans documents; do
  "$ocr" eval -m field-print.safetensors -e "$split-test.lst" --threads 2
done
```

### Thermal and monospaced print

The [thermal print stage](training/README.md#thermal-print) uses the
171-class FP16 model from [0e345f8](https://github.com/zig-utils/zig-ocr/tree/0e345f8/models)
as `field-print.safetensors`. Keep the same alphabet. This stage varies
character width and dot pitch independently of the final scan resolution.
The validation CER fell from 2.33% at epoch 1 to 2.12% at epoch 2.

```sh
echo 'efca47d7afce17786ffd9f3bc31e0d8cf1d0cfe3408528df3ba128f194428fd7  field-print.safetensors' | shasum -a 256 -c -
"$ocr" train --base field-print.safetensors -t train.lst -e val.lst \
  -o thermal --epochs 2 --warmup 30 --lrate 0.00008 --ema 0.998 --threads 4
"$ocr" models convert thermal_best.safetensors thermal.safetensors --fp16
for split in latin letters scans documents thermal; do
  "$ocr" eval -m thermal.safetensors -e "$split-test.lst" --threads 3
done
```

The thermal stage FP16 file has SHA-256
`a3d8510d3c5bb372a38d61301274d243c0b0f9b4df22ba7527b7c09af19e39d6`.

### Extended print alphabet

Follow the [weight transfer recipe](training/README.md#modern-print-weight-transfer)
to reproduce the distributed checkpoint. The original thermal classifier
lacked 13 labels available in Antiqua. The two checkpoints share a network
and label order, so the transfer keeps all 13 new rows and interpolates
the common parameters with 15% weight on Antiqua. A larger transfer
reduced exact matches on forms. We compared candidates on the scan
benchmark, so those results are development measurements.

The blended FP16 file at `020948f` has SHA-256
`43baaf580e7da8228a969e71222c5c31a1c07a5f55656d75c288ac6e943e6100`.

### Greek and Latin recurrent features

Adding Greek classifier rows alone left the model reading Greek letters
as Latin lookalikes. Replacing the final recurrent layers entirely lost
accuracy on modern print. The distributed network preserves both sets
of features in two wider bidirectional LSTMs, with 400 units per
direction. A single 184-class CTC layer scores all labels together.
The [transfer script](training/transfer.py) builds this network directly
from the thermal and Antiqua checkpoints.

The resulting FP16 file is 17,260,576 bytes, up from 8,140,544.
The wider layers increase computation and memory use. SHA-256 is
`2a93c0c788d20a507cd0f20daaef4c4f90a2fe00726a4f7ae015c288a137ed3f`.

## Evaluation

The first stage used greedy decoding on held-out synthetic text using the
same three fonts as training. The phrase and digit set helped identify the
need for broader alphabet coverage. The random-letter test set was separate.

| Lines | Base exact | Base CER | Adapted exact | Adapted CER |
| --- | ---: | ---: | ---: | ---: |
| Phrases and numbers | 8/40 | 30.70% | 40/40 | 0.00% |
| Random letter sequences | 14/80 | 18.45% | 80/80 | 0.00% |

The second stage retained all 120 exact matches on the two clean sets.
On 200 additional held-out low-resolution examples, exact matches rose from
61 to 181 and CER fell from 20.77% to 3.04%. The generated examples share
font families and rendering code with training. For document results and
limitations see the [real-scan benchmark](../bench/scans.md).

The field and glyph stages improved small fields most. One random-letter
line that the previous model read correctly now has a substitution.

| Synthetic test set | Scan model exact | Scan CER | Field model exact | Field CER |
| --- | ---: | ---: | ---: | ---: |
| Phrases and numbers | 40/40 | 0.00% | 40/40 | 0.00% |
| Random letter sequences | 80/80 | 0.00% | 79/80 | 0.12% |
| Low-resolution lines | 181/200 | 3.04% | 183/200 | 2.91% |
| Small fields | 125/240 | 10.48% | 222/240 | 1.79% |

With the thermal stage, exact matches on 200 separate simulated thermal
lines rose from 159 to 179 and CER fell from 3.16% to 1.15%. Small fields
improved from 222 to 224 exact matches out of 240, with 1.49% CER.
Low-resolution lines improved from 183 to 184 exact matches out of 200,
with 2.91% CER. The two clean sets retained 40/40 and 79/80 exact matches.
These results use the trainer's evaluation transform. The scan benchmark
also exercises input preparation in the recognition CLI.

We regenerated the synthetic sets to compare the two checkpoints on
identical inputs with `ocr eval`. The thermal set differs from the earlier
run above. Counts are exact lines and percentages are CER.

| Synthetic set | Thermal stage | Blended checkpoint |
| --- | ---: | ---: |
| Phrases and numbers | 40/40, 0.00% | 40/40, 0.00% |
| Random letters | 79/80, 0.12% | 79/80, 0.12% |
| Low resolution | 184/200, 2.91% | 185/200, 2.77% |
| Small fields | 224/240, 1.49% | 224/240, 1.55% |
| Thermal | 183/200, 1.04% | 183/200, 1.04% |
| Greek and Latin | 31/240, 58.97% | 31/240, 58.80% |

The blended model recovered `5900` and `then` in the CLI at beam widths
1 and 5. It lost `96=292` and `23854` at both widths. The largest gain
was on receipts, while development forms had more edits. The blended
model rarely emits the additional symbols.

With the wider layers, greedy CLI decoding on the same 240 synthetic
Greek and Latin test lines improved from 1,746 to 1,094 edits and
from 31 to 32 exact lines. Both greedy and beam decoding recovered
`εαφφ` from the previous reading `EOcc`. Many lines still mix scripts
or miss combining marks. Some Latin forms now have extra Greek letters.
With identical preprocessing, the wider model removed 10,981 edits
on the historical set but added 349 on forms and 318 on receipts.
It lost 19 exact matches across all 54,234 regions. For the earlier
Latin model, use the checkpoint at `020948f`.
See the [scan comparison](../bench/scans.md) for these tradeoffs.
Use [Antiqua](antiqua.md) for polytonic Greek.
