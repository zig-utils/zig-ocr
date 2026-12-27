"""Render long monospaced lines and digits on a simulated thermal print grid."""
from pathlib import Path
import random
import string

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from generate import WORDS
from scans import FONTS


FACES = ("Andale Mono.ttf", "PTMono.ttc", "Courier New Bold.ttf",
         "../Menlo.ttc", "../Courier.ttc", "Arial Narrow.ttf",
         "Arial Narrow Bold.ttf", "Times New Roman.ttf")


def label(rng):
    def digits(n):
        return "".join(rng.choices(string.digits, k=n))

    kind = rng.randrange(10)
    if kind == 0:
        return digits(rng.randint(1, 5)) + "." + digits(2)
    if kind == 1:
        return digits(rng.randint(1, 4)) + rng.choice("-/ ") + digits(rng.randint(4, 10))
    if kind < 4:
        return digits(rng.randint(5, 21))
    words = rng.choices(WORDS, k=rng.randint(1, 4))
    if kind == 4:
        words.append(digits(rng.randint(3, 8)))
    if kind == 5:
        words[0] = "".join(rng.choices(string.ascii_letters, k=rng.randint(3, 9)))
    text = " ".join(words)
    if kind < 9:
        text = text.upper()
    return text + rng.choice(("", "", "", ".", ":", ","))


def render(rng, text):
    font = ImageFont.truetype(str(FONTS / rng.choice(FACES)), 80)
    left, top, right, bottom = font.getbbox(text)
    src = Image.new("L", (right - left + 8, bottom - top + 8), 255)
    ImageDraw.Draw(src).text((4 - left, 4 - top), text, font=font, fill=0)
    # Distinguish the printer's dot pitch from the scanner's sampling rate.
    rows = rng.randint(12, 28)
    cols = round(src.width * rows / src.height * rng.uniform(0.7, 1.18))
    grid = src.resize((cols, rows), Image.Resampling.LANCZOS)
    threshold = rng.randint(102, 192)
    grid = grid.point(lambda p: 0 if p < threshold else 255)
    if rng.random() < 0.5:
        # Independent heater dropouts leave gaps inside narrow strokes.
        missing = rng.uniform(0, 0.08)
        grid.putdata([255 if p == 0 and rng.random() < missing else p
                      for p in grid.get_flattened_data()])
    height = rng.randint(10, 40)
    width = round(cols * height / rows * rng.uniform(0.8, 1.25))
    grid = grid.resize((width, height), Image.Resampling.BILINEAR)
    grid = grid.filter(ImageFilter.GaussianBlur(rng.uniform(0, 0.75)))
    x, y = rng.randrange(4), rng.randrange(4)
    out = Image.new("L", (width + x + rng.randrange(4), height + y + rng.randrange(4)), 255)
    out.paste(grid, (x, y))
    return out


def main():
    rng = random.Random(874121)
    seen = {p.read_text(encoding="utf-8").strip()
            for group in ("latin", "letters", "scans", "documents", "glyph")
            for p in Path(".").glob(group + "-*.gt.txt")}
    for split, count in (("train", 1152), ("val", 120), ("test", 200)):
        with open(f"thermal-{split}.lst", "w") as manifest:
            for i in range(count):
                text = label(rng)
                while text in seen:
                    text = label(rng)
                seen.add(text)
                stem = f"thermal-{split}-{i}"
                render(rng, text).save(stem + ".png")
                Path(stem + ".gt.txt").write_text(text + "\n", encoding="utf-8")
                print(stem + ".png", file=manifest)


if __name__ == "__main__":
    main()
