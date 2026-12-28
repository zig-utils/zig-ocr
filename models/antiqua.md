# Greek and Latin print

Use this Kraken checkpoint on horizontal lines of typeset polytonic Greek,
including commentary with Latin text. Supply the model explicitly.

```sh
zig-out/bin/ocr read line.png -m models/antiqua.safetensors --mode line -f text
```

Expect errors on breathings, accents, similar Greek and Latin letters,
and German blackletter. For modern forms and receipts, keep using
[modern print](modern-print.md). The two checkpoints have different
training distributions.

## Source and license

This checkpoint adapts the [thermal stage](modern-print.md#thermal-and-monospaced-print) of modern print, derived from
[Gallicorpora+](https://zenodo.org/records/7410529) by Ariane Pinche and
Simon Gabay (2022). The original and both adaptations are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain attribution
and indicate modifications when redistributing the weights.

This stage extends the NFD output alphabet and fine-tunes the network on
synthetic Greek and Latin lines with examples from earlier print stages.
The shipped weights use FP16.

## Training

Follow the [data preparation instructions](training/README.md) for the
Latin stages and [Greek and Latin print](training/README.md#greek-and-latin-print).
In the same working directory, run the following with the Accelerate build.

```sh
base=thermal.safetensors
git -C "$source_dir" show b2b1156:models/modern-print.safetensors > "$base"
echo "a3d8510d3c5bb372a38d61301274d243c0b0f9b4df22ba7527b7c09af19e39d6  $base" | shasum -a 256 -c -
"$ocr" train --base "$base" -t mixed.lst -e valid.lst -o greek \
  --epochs 3 --warmup 32 --lrate 0.00018 --ema 0.997 --threads 3
"$ocr" models convert greek_best.safetensors antiqua.safetensors --fp16
for model in "$base" antiqua.safetensors; do
  "$ocr" eval -m "$model" -e antiqua-test.lst --threads 3
done
```

Epoch three had the lowest validation CER (3.03%). The resulting file
has SHA-256 `a8817a32711ec38f21285366e1ae73c4bbe372eba76b910c23616e867fd11d58`.

## Evaluation

These regenerated synthetic test sets share rendering methods and fonts
with training. Scores use the trainer's evaluation transform.

| Synthetic lines | Modern print exact | Modern print CER | Antiqua exact | Antiqua CER |
| --- | ---: | ---: | ---: | ---: |
| Greek and Latin | 31/240 | 58.97% | 156/240 | 5.62% |
| Thermal print | 183/200 | 1.04% | 177/200 | 1.69% |
| Small fields | 224/240 | 1.49% | 210/240 | 2.50% |
| Low resolution | 184/200 | 2.91% | 179/200 | 3.65% |

The checkpoint's 183 labels cover all decomposed characters in 3,258
of the 3,364 [historical lines](../bench/scans.md). The most common gaps
are the left single quotation mark and the double oblique hyphen.
