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
then run these commands in the same shell. Each stage selects the lowest
validation character error rate (CER). Stage one used 1,792 training lines
and 120 validation lines, selecting epoch 6. Stage two balanced the typefaces
on 1,890 additional training lines and 138 validation lines, selecting epoch 1.

```sh
"$ocr" train --spec '[1,40,0,1 Cr3,3,16,2,2 Gn4 Cr3,3,32,2,2 Gn8 S1(1x0)1,3 Lbx64 O1c16]' \
  -t train.lst -e val.lst -o full --epochs 9 --warmup 25 --lrate 0.002 --threads 2
"$ocr" train --base full_best.safetensors -t faces-train.lst -e faces-val.lst \
  -o faces --epochs 5 --warmup 15 --lrate 0.00045 --threads 2
"$ocr" models convert faces_best.safetensors estrangela.safetensors --fp16
"$ocr" eval -m estrangela.safetensors -e book-test.lst --threads 2
"$ocr" eval -m estrangela.safetensors -e clusters-test.lst --threads 2
"$ocr" eval -m estrangela.safetensors -e faces-words-test.lst --threads 2
"$ocr" eval -m estrangela.safetensors -e faces-short-test.lst --threads 2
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
in the 90-line set. Training on single, doubled and tripled letters resolved
these omissions. Four of five errors on the 156-line stress set were in
Estrangelo Talada, which comprised only 15% of the font sampling distribution.
Balancing the typefaces in stage two improved both sets of short sequences.

| Synthetic test set | Stage one exact | Final exact | Final CER |
| --- | ---: | ---: | ---: |
| Short and repeated letters | 151/156 | 156/156 | 0.00% |
| New random words, balanced fonts | 119/120 | 120/120 | 0.00% |
| New short sequences, balanced fonts | 152/156 | 153/156 | 0.32% |

The first two evaluation sets (90 and 156 lines) informed the training design.
The two balanced-font test sets were held out for the final comparison.
All splits have distinct transcriptions.
