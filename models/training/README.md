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
network examples of gaps within and between words. The second set balances
single, doubled and tripled letters across the alphabet in varying positions.
The last two sets use equal numbers of samples from all three fonts for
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
