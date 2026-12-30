"""Train on slashed zeros and single-loop digits from simulated print grids."""
import argparse
from pathlib import Path
import random
import string

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from symbols import Recipe, TRAIN, VALIDATE, render, features, train, probabilities


COUNTERS = Recipe("069", string.ascii_letters + string.punctuation + "01234578",
                  128, (.13, .48), (.74, 1.2), 8823, 96000, 5703, 16000)


def outline(rng, symbol):
    # Draw the slash inside the outline. A thermal printer can join
    # its ends to either the shoulders or the sides of the zero.
    image = Image.new("L", (96, 112))
    draw = ImageDraw.Draw(image)
    w, h = rng.randint(41, 70), 80
    x, y = (96 - w) // 2, 16
    pen = rng.randint(6, 13)
    if symbol in ("0", "oval"):
        radius = rng.randint(w // 3, w // 2)
        draw.rounded_rectangle((x, y, x+w, y+h), radius=radius, outline=255, width=pen)
        if symbol == "0":
            dx = rng.randint(pen // 2, w // 3)
            dy = rng.randint(h // 9, h // 4)
            draw.line((x+dx, y+h-dy, x+w-dx, y+dy), fill=255, width=rng.randint(5, pen+2))
    else:
        top = y + rng.randint(26, 40)
        draw.rounded_rectangle((x, top, x+w, y+h), radius=rng.randint(12, 24),
                               outline=255, width=pen)
        sx = x+pen//2
        # Some print heads produce a diagonal lead-in on a six,
        # with a vertical stem below the bend.
        draw.line([(sx, top+16), (sx, top+rng.randint(-10, 6)),
                   (x+rng.randint(w//2, w-5), y+pen//2)], fill=255, width=pen, joint="curve")
        if symbol == "9":
            image = image.transpose(Image.Transpose.ROTATE_180)
    image = image.rotate(rng.uniform(-6, 6), Image.Resampling.BILINEAR)
    pitch = rng.randint(14, 36)
    cols = round(pitch * rng.uniform(.65, 1.03))
    grid = image.resize((cols, pitch), Image.Resampling.LANCZOS)
    threshold = rng.randint(75, 150)
    dropout = rng.uniform(0, .064)
    grid.putdata([255 if v >= threshold and rng.random() >= dropout else 0
                  for v in grid.get_flattened_data()])
    scale = rng.uniform(.68, 1.42)
    dims = max(8, round(cols * scale)), max(10, round(pitch * scale))
    result = grid.resize(dims, Image.Resampling.BILINEAR)
    return np.array(result.filter(ImageFilter.GaussianBlur(rng.uniform(.1, .85))), dtype=np.int32)


def samples(seed, count, faces, paired=False):
    rng = random.Random(seed)
    x, y = [], []
    while len(y) < count:
        mode = rng.randrange(10)
        if mode < 3:
            digit = rng.choice(COUNTERS.symbols)
            ink = outline(rng, digit)
        elif mode == 3:
            digit = ""
            ink = outline(rng, "oval")
        else:
            if mode < 5:
                text = rng.choice("69")
            elif mode < 8:
                text = rng.choice("000488@QBOSsgbq2537")
            else:
                text = "".join(rng.choices(COUNTERS.other, k=rng.choice((1, 2))))
            # A plain zero is a rejection example. Only a visible
            # diagonal distinguishes a slashed zero from a letter O.
            digit = text if text in ("6", "9") else ""
            ink = render(rng, faces, text, COUNTERS)
        thresholds = (35, 55) if paired else (rng.randint(30, 60),)
        views = [features(ink, t, COUNTERS) for t in thresholds]
        if all(v is not None for v in views):
            x.append(views if paired else views[0])
            y.append(COUNTERS.symbols.index(digit) + 1 if digit else 0)
    return np.array(x), np.array(y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    params = train(COUNTERS, *samples(COUNTERS.seed, COUNTERS.count, TRAIN))
    x, y = samples(COUNTERS.validation_seed, COUNTERS.validation_count, VALIDATE, paired=True)
    w, b, v, c = params
    scores = probabilities(np.maximum(0, x @ w + b) @ v + c).min(axis=1)
    labels = scores.argmax(axis=1)
    for label, text in enumerate(COUNTERS.symbols, 1):
        take = (labels == label) & (scores[:, label] >= .999)
        print(text, "accepted", take.sum(), "wrong", (take & (labels != y)).sum(),
              "positives", (y == label).sum(), "total", len(y))
    with args.output.open("wb") as out:
        for param in params:
            out.write(param.astype("<f4").tobytes())
