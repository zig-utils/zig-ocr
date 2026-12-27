# Estrangela line recognizer

Use this FP16 checkpoint on tightly cropped horizontal lines of unpointed
Syriac print. Its intentionally small alphabet matches the character inventory
of Kraken's [overfit fixture](https://github.com/mittagessen/kraken/blob/fafc2c5a9af7dc5b3911fc2af62df475cc29969a/tests/resources/overfit.mlmodel).
It recognizes `ܐܕܗܘܝܟܠܡܢܣܦܪܬ`, space and period. It cannot represent other
Syriac letters, vowel marks or additional punctuation.

```sh
zig-out/bin/ocr read line.png -m models/estrangela.safetensors --mode line -f text
```

The fixture has two strided convolutions and a linear head. It missed five
characters in [line 000236](https://github.com/mittagessen/kraken/blob/fafc2c5a9af7dc5b3911fc2af62df475cc29969a/tests/resources/000236.png).
The new network adds a bidirectional LSTM so predictions can use information
from both sides of each gap. It was trained from scratch on synthetic text
in three typefaces. The scan and its transcription were used only for evaluation.

## Training

Follow the [data preparation instructions](training/README.md) for Syriac,
then run these commands in the same shell. The trainer selects the lowest
validation character error rate (CER) on 120 lines, using 1,792 lines for training.
This checkpoint came from epoch 6.

```sh
"$ocr" train --spec '[1,40,0,1 Cr3,3,16,2,2 Gn4 Cr3,3,32,2,2 Gn8 S1(1x0)1,3 Lbx64 O1c16]' \
  -t train.lst -e val.lst -o full --epochs 9 --warmup 25 --lrate 0.002 --threads 2
"$ocr" models convert full_best.safetensors estrangela.safetensors --fp16
"$ocr" eval -m estrangela.safetensors -e book-test.lst --threads 2
"$ocr" eval -m estrangela.safetensors -e clusters-test.lst --threads 2
```

## Evaluation

Greedy decoding on 90 held-out synthetic lines gave the following results.
These are random strings rendered with the same font family mix as training.
One additional scan cannot establish accuracy across other books or scripts.

| Checkpoint | Exact lines | CER | Word error rate | Characters correct on 000236 |
| --- | ---: | ---: | ---: | ---: |
| overfit.mlmodel | 0/90 | 80.20% | 109.63% | 34/39 |
| estrangela.safetensors | 90/90 | 0.00% | 0.00% | 39/39 |

An earlier model trained on the 700 random lines alone omitted two letters
in the 90-line test set. Additional training examples cover single, doubled
and tripled letters across the entire alphabet. On 156 separate test lines
with this pattern, exact matches rose from 130 to 151 and CER fell from
1.35% to 0.22%. Errors remain on short and repeated sequences.
