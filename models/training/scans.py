"""Generate low-resolution Latin print for fine-tuning on scan-like inputs."""
from pathlib import Path
import random
import string

from PIL import Image, ImageDraw, ImageFont
from generate import WORDS

FONTS = Path("/System/Library/Fonts/Supplemental")
FACES = ("Arial", "Arial Bold", "Arial Narrow", "Times New Roman", "Times New Roman Bold",
         "Courier New", "Georgia", "Verdana", "Trebuchet MS")


def transcription(rng):
    def digits(n):
        return "".join(rng.choices(string.digits, k=n))

    kind = rng.randrange(10)
    if kind < 2:
        return digits(rng.randint(1, 5)) + "." + digits(2)
    if kind == 2:
        return digits(2) + rng.choice("-/") + digits(rng.randint(2, 6))
    if kind == 3:
        return digits(rng.randint(3, 10))
    if kind < 7:
        word = "".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 9)))
    else:
        word = rng.choice(WORDS)
    if rng.random() < .3:
        word += " " + rng.choice(WORDS)
    word = rng.choice([word.upper(), word.upper(), word.capitalize(), word.lower()])
    return word + rng.choice(["", "", "", "", "", ".", ":", ","])


def render(rng, text):
    # Rasterize with subpixel coverage before simulating scanner sampling
    # and the thresholding applied to bilevel fax and document images.
    size = rng.randint(10, 26)
    font = ImageFont.truetype(str(FONTS / (rng.choice(FACES) + ".ttf")), size * 4)
    left, top, right, bottom = font.getbbox(text)

    def margin():
        return rng.randint(0, size)

    x, y = margin(), margin()
    image = Image.new("L", (right - left + x + margin(), bottom - top + y + margin()), 255)
    ImageDraw.Draw(image).text((x - left, y - top), text, font=font, fill=0)
    image = image.resize((round(image.width * rng.uniform(.21, .28)), round(image.height / 4)),
                         Image.Resampling.LANCZOS)
    if rng.random() < .6:
        threshold = rng.randint(115, 185)
        image = image.point(lambda p: 255 if p > threshold else 0)
    return image


def main():
    rng = random.Random(937614)
    seen = set()
    for group in ("latin", "letters"):
        for row in Path(group + ".tsv").read_text().splitlines():
            seen.add(row.split("\t")[-1])
    for split, count in (("train", 1200), ("val", 120), ("test", 200)):
        prefix = "scans-" + split
        with open(prefix + ".lst", "w") as manifest:
            for index in range(count):
                while (text := transcription(rng)) in seen:
                    pass
                seen.add(text)
                stem = f"{prefix}-{index}"
                render(rng, text).save(stem + ".png")
                Path(stem + ".gt.txt").write_text(text + "\n", encoding="utf-8")
                print(stem + ".png", file=manifest)


if __name__ == "__main__":
    main()
