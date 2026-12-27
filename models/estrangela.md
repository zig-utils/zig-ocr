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

The first two stages trained on synthetic lines with random words, then
balanced the typefaces. Their [training recipe and results](https://github.com/zig-utils/zig-ocr/blob/c7639f7a181dacc9c0b191587b0f75c6753a4e3c/models/estrangela.md)
use the older line resampler. The current checkpoint starts from the published
FP16 weights from stage two. Further training uses area averaging when shrinking
lines, so even a small period between sample positions contributes to the input.

Each font now has examples of every letter alone, doubled and tripled, in
initial, medial and final word positions. The training set also includes all
169 ordered pairs of adjacent single-letter words per font. Mixing these
examples with the earlier training sets keeps longer words and punctuation
represented. All 10,234 training labels are distinct from the 1,116
validation labels and all evaluation labels.

Follow the [data preparation instructions](training/README.md) including the
renderer comparison. From the same shell, retrieve the exact starting weights
from the repository history. The trainer uses an exponential moving average.
The best validation character error rate on the original renderings came
from epoch two. A final epoch trains on both renderings of each line,
keeping each transcription in its original split.

```sh
git -C "$source_dir" show c7639f7a181dacc9c0b191587b0f75c6753a4e3c:models/estrangela.safetensors > stage-two.safetensors
echo '8ce77994064bdb5649034f0b517df8f4ca43f118a16f17ad5deba0d390619a77  stage-two.safetensors' | shasum -a 256 -c -
"$ocr" train --base stage-two.safetensors -t original-train.lst -e original-val.lst \
  -o integrated --epochs 3 --warmup 25 --lrate 0.00032 --ema 0.995 --threads 2
for split in train val; do
  cat "syriac-$split.lst" "original-$split.lst" > "both-$split.lst"
done
"$ocr" train --base integrated_best.safetensors -t both-train.lst -e both-val.lst \
  -o both --epochs 1 --warmup 25 --lrate 0.00017 --ema 0.995 --threads 2
"$ocr" models convert both_best.safetensors estrangela.safetensors --fp16
for split in book clusters faces-words faces-short contexts; do
  sed 's,^,original/,' "$split-test.lst" > "original-$split-test.lst"
  "$ocr" eval -m estrangela.safetensors -e "original-$split-test.lst" --threads 2
  "$ocr" eval -m estrangela.safetensors -e "$split-test.lst" --threads 2
done
```

## Evaluation

The first four synthetic sets guided development. The `contexts` evaluation
revealed a rendering problem and prompted a second evaluation on the same
labels with antialiased stroke thinning. All use the same three
typefaces as training. These scores and one real scan do not establish
accuracy on other books, fonts or scripts.

Both greedy decoding and beam width 5 produced these exact line counts.
The two columns use identical ground truth. The real scan matched all
39 characters. On the separate 2,232 validation images, character error
rate was 0.08% and exact line accuracy was 99.19%.

| Test set | Original rendering | Antialiased outlines |
| --- | ---: | ---: |
| Random words | 90/90 | 90/90 |
| Short and repeated letters | 156/156 | 156/156 |
| Random words, balanced fonts | 120/120 | 120/120 |
| Short sequences, balanced fonts | 156/156 | 156/156 |
| Letter runs in varied positions | 350/351 | 351/351 |
| Total | 872/873 | 873/873 |

On the original `contexts-test-24` the thinning operation erased the final
period. Four ink pixels survive at the same position in the antialiased
rendering. The original image still counts as a miss. No punctuation is
inferred from the reference text.
