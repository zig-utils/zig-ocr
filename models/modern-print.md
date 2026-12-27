# Modern print line recognizer

Use this FP16 checkpoint on cropped, horizontal lines of modern Latin print.
The training examples cover upper and lowercase ASCII letters, spaces and digits.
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
`W` and `w`, fine-tuning the network on synthetic modern print, and converting
the selected weights to FP16. No historical-print evaluation was performed.

## Training

Follow the [data preparation instructions](training/README.md) for Latin.
Place the linked base file in the working directory and run the following in
the same shell. The trainer used 372 training lines and selected epoch 4 by
minimum character error rate (CER) on 72 validation lines.

```sh
echo 'b78c42da0dec9c848ce7098bde4a212018895f84273e931956f1d459df6b2be2  Gallicorpora+_best.safetensors' | shasum -a 256 -c -
"$ocr" train --base Gallicorpora+_best.safetensors -t mixed-train.lst -e mixed-val.lst \
  -o balanced --epochs 5 --warmup 12 --lrate 0.00025 --threads 2
"$ocr" models convert balanced_best.safetensors modern-print.safetensors --fp16
"$ocr" eval -m modern-print.safetensors -e latin-test.lst --threads 2
"$ocr" eval -m modern-print.safetensors -e letters-test.lst --threads 2
```

## Evaluation

Greedy decoding on held-out synthetic text using the same three fonts as
training gave these results. The phrase and digit set helped identify the
need for broader alphabet coverage. The random-letter test set was separate.

| Lines | Base exact | Base CER | Adapted exact | Adapted CER |
| --- | ---: | ---: | ---: | ---: |
| Phrases and numbers | 8/40 | 30.70% | 40/40 | 0.00% |
| Random letter sequences | 14/80 | 18.45% | 80/80 | 0.00% |
