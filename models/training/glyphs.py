"""Balance isolated form symbols against single letters and punctuation."""
from pathlib import Path
import random
import string

from PIL import Image, ImageDraw, ImageFont
from documents import FONTS, FONTS_PRINT, SYMBOLS


PUNCTUATION = ".:,/-+=$%&@()#☐☑"


def glyph(rng, char):
    size = rng.randint(10, 21)
    face = rng.choice(SYMBOLS if char in "☐☑" else FONTS_PRINT)
    font = ImageFont.truetype(str(FONTS / (face + ".ttf")), size * 5)
    # A period or dash often inherits the baseline of a neighboring word.
    # Use both a shared line box and a tight glyph box during training.
    left, top, right, bottom = font.getbbox(char)
    if rng.random() < 0.7:
        _, cap, _, desc = font.getbbox("Hg")
        top, bottom = min(top, cap), max(bottom, desc)
    x, y = rng.randint(1, size), rng.randint(1, size)
    im = Image.new("L", (right - left + x + rng.randint(1, size),
                         bottom - top + y + rng.randint(1, size)), 255)
    ImageDraw.Draw(im).text((x - left, y - top), char, font=font, fill=0)
    scale = rng.choice([1, 2, 3])
    dims = (max(2, round(im.width * rng.uniform(0.17, 0.23))), max(2, round(im.height / 5)))
    im = im.resize(tuple(n * scale for n in dims), Image.Resampling.LANCZOS)
    if rng.random() < 0.7:
        cutoff = rng.randint(125, 175)
        binary = im.point(lambda p: 255 if p > cutoff else 0)
        if binary.getextrema() == (0, 255):
            im = binary
    return im.resize(dims, Image.Resampling.LANCZOS)


def main():
    rng = random.Random(31821)
    chars = string.ascii_letters + string.digits + PUNCTUATION
    with open("glyphs-train.lst", "w") as out:
        for i, char in enumerate(chars * 5 + PUNCTUATION * 12):
            stem = f"glyph-{i}"
            glyph(rng, char).save(stem + ".png")
            Path(stem + ".gt.txt").write_text(char + "\n", encoding="utf-8")
            print(stem + ".png", file=out)


if __name__ == "__main__":
    main()
