"""Render small printed fields through a high-resolution bilevel scan stage."""
from pathlib import Path
import random
import string

from PIL import Image, ImageDraw, ImageFilter, ImageFont
from generate import WORDS
from scans import FACES, FONTS

FONTS_PRINT = FACES + ("Times New Roman", "Times New Roman", "Arial", "Arial",
                       "Arial Italic", "Courier New Bold", "Tahoma", "Times New Roman Italic")
SYMBOLS = ("Arial Unicode", "../Apple Symbols")


def label(rng):
    def digits(n):
        return "".join(rng.choices(string.digits, k=n))

    kind = rng.randrange(20)
    if kind < 2:
        return "$" + digits(rng.randint(1, 4)) + "." + digits(2)
    if kind < 4:
        return digits(rng.randint(1, 3)) + rng.choice(["", "." + digits(1)]) + "%"
    if kind < 6:
        return digits(2) + rng.choice(["+", "=", "/", "-", "@"]) + digits(3)
    if kind == 6:
        return "(" + digits(3) + ") " + digits(3)
    if kind == 7:
        return digits(rng.randint(4, 10))
    if kind < 14:
        word = "".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 8)))
    else:
        word = rng.choice(WORDS)
    if rng.random() < .28:
        word += " " + rng.choice(WORDS)
    word = rng.choice([word.upper(), word.lower(), word.capitalize()])
    return word + rng.choice(["", "", "", "", "", ".", ":", ",", "-"])


def render(rng, text):
    # Typeset above sensor resolution. Leave unequal margins to simulate the
    # difference between a word's ink bounds and a shared line baseline.
    size = rng.choice([10, 11, 12, 13, 14, 15, 16, 18, 20])
    face = rng.choice(SYMBOLS if text[0] in "☑☐" else FONTS_PRINT)
    font = ImageFont.truetype(str(FONTS / (face + ".ttf")), size * 6)
    left, top, right, bottom = font.getbbox(text)
    x, y = rng.randint(0, size), rng.randint(0, 2 * size)
    width = right - left + x + rng.randint(0, size)
    height = bottom - top + y + rng.randint(0, size)
    page = Image.new("L", (width, height), 255)
    ImageDraw.Draw(page).text((x - left, y - top), text, font=font, fill=0)
    # Fax and photocopier edges are quantized before a subsequent reduction.
    # Sampling a gray glyph once cannot reproduce the resulting broken stems.
    out = (round(width * rng.uniform(.15, .19)), round(height / 6))
    factor = rng.uniform(1.1, 2.8)
    page = page.resize(tuple(round(n * factor) for n in out), Image.Resampling.LANCZOS)
    cutoff = rng.randint(105, 175)
    page = page.point(lambda p: 255 if p > cutoff else 0)
    if rng.random() < .5:
        page = page.filter(ImageFilter.GaussianBlur(rng.uniform(.25, .65)))
    return page.resize(out, Image.Resampling.LANCZOS)


def main():
    rng = random.Random(635902)
    seen = {p.read_text(encoding="utf-8").strip() for group in ("latin", "letters", "scans")
            for p in Path(".").glob(group + "-*.gt.txt")}
    for split, count in (("train", 2000), ("val", 160), ("test", 240)):
        with open(f"documents-{split}.lst", "w") as manifest:
            for i in range(count):
                # Repeat isolated checkboxes only in training. Validation and
                # test use unseen sequences to measure their discrimination.
                if split == "train" and i < 100:
                    text = rng.choice(["☑", "☐"])
                elif i % 16 == 0:
                    text = rng.choice(["☑ ", "☐ "]) + str(rng.randrange(1000, 9999))
                else:
                    text = label(rng)
                while text in seen:
                    text = label(rng)
                if len(text) > 1:
                    seen.add(text)
                stem = f"documents-{split}-{i}"
                render(rng, text).save(stem + ".png")
                Path(stem + ".gt.txt").write_text(text + "\n", encoding="utf-8")
                print(stem + ".png", file=manifest)


if __name__ == "__main__":
    main()
