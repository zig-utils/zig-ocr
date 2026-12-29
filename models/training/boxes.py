"""Train a form-mark classifier on synthetic boxes, symbols and print."""
import argparse
from pathlib import Path
import random
import string

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from symbols import Recipe, TRAIN, VALIDATE, render, features, train, probabilities


BOXES = Recipe("☐☑", string.ascii_letters + string.digits + string.punctuation,
               96, (0.095, 0.50), (0.72, 1.30), 9137, 96000, 7051, 16000)


def drawing(rng, kind):
    w, h = round(80 * rng.uniform(.8, 1.24)), 80
    margin = 24
    size = (w + margin * 2, h + margin * 2)
    img = Image.new("L", size)
    draw = ImageDraw.Draw(img)
    x = y = margin
    rect = x, y, x+w, y+h
    pen = rng.randint(4, 14)
    if kind == "circle":
        draw.ellipse(rect, outline=255, width=pen)
    elif kind == "rounded":
        draw.rounded_rectangle(rect, radius=rng.randint(21, 30), outline=255, width=pen)
    elif kind == "solid":
        draw.rectangle(rect, fill=255)
    elif kind == "open":
        points = [(x, y), (x+w, y), (x+w, y+h), (x, y+h)]
        start = rng.randrange(4)
        draw.line((points*2)[start:start+4], fill=255, width=pen)
    elif kind != "mark":
        for side in [((x, y), (x+w, y)), ((x, y+h), (x+w, y+h)),
                     ((x, y), (x, y+h)), ((x+w, y), (x+w, y+h))]:
            draw.line(side, fill=rng.randint(160, 255), width=max(3, pen+rng.randint(-2, 2)))
    if kind in ("☑", "mark"):
        ox, oy = rng.randint(-9, 9), rng.randint(-8, 8)
        d = rng.randint(-5, 22)
        stroke = rng.randint(5, 15)
        if rng.random() < .65:
            for direction in (1, -1):
                top, bottom = (y+d, y+h-d)[::direction]
                draw.line([(x+d+ox, top+oy), (x+w-d+ox, bottom+oy)], fill=255, width=stroke)
        else:
            draw.line([(x+10+ox, y+38+oy), (x+30+ox, y+h-14+oy),
                       (x+w+ox, y+oy)], fill=255, width=stroke, joint="curve")
    img = img.rotate(rng.uniform(-5, 5), Image.Resampling.BILINEAR)
    k = rng.uniform(.08, .45)
    size = tuple(round(d*k) for d in size)
    if rng.random() < .55:
        img = img.resize(tuple(t*2 for t in size), Image.Resampling.LANCZOS)
        cutoff = rng.randrange(70, 150)
        img = img.point(lambda v: 255 if v > cutoff else 0)
    img = img.resize(size, Image.Resampling.LANCZOS)
    if rng.random() < .75:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(.2, .9)))
    return np.array(img, dtype=np.int32)


def samples(seed, count, faces, paired=False):
    rng = random.Random(seed)
    x, y = [], []
    while len(y) < count:
        p = rng.random()
        if p < .16:
            # Adjacent type can touch after thresholding. Form rules
            # along the crop boundary can supply another straight side.
            pool = rng.choice((string.digits, string.ascii_letters, "OXo0D8"))
            pair = "".join(rng.choices(pool, k=2))
            ink = render(rng, faces, pair, BOXES)
            gap = rng.randint(0, max(1, ink.shape[1] // 6))
            mid = ink.shape[1] // 2
            if gap:
                ink = np.concatenate((ink[:, :mid-gap],
                                      np.maximum(ink[:, mid-gap:mid], ink[:, mid:mid+gap]),
                                      ink[:, mid+gap:]), axis=1)
            if rng.random() < .5:
                if rng.random() < .5:
                    ink = ink[::-1]
                ink[:rng.randint(1, 2)] = 255
            label = 0
        elif p < .42:
            chars = rng.choice("0OoQDCXx8[]Uu" if rng.random() < .5 else BOXES.other)
            if rng.random() < .2:
                chars += rng.choice(BOXES.other)
            ink, label = render(rng, faces, chars, BOXES), 0
        else:
            kind = rng.choice(BOXES.symbols) if p < .8 else rng.choice(
                ("circle", "rounded", "solid", "mark", "open"))
            ink, label = drawing(rng, kind), BOXES.symbols.find(kind)+1
        thresholds = (35, 55) if paired else (rng.randint(30, 60),)
        pair = [features(ink, t, BOXES) for t in thresholds]
        if all(v is not None for v in pair):
            x.append(pair if paired else pair[0])
            y.append(label)
    return np.array(x), np.array(y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    params = train(BOXES, *samples(BOXES.seed, BOXES.count, TRAIN))
    x, y = samples(BOXES.validation_seed, BOXES.validation_count, VALIDATE, paired=True)
    w, b, v, c = params
    scores = probabilities(np.maximum(0, x @ w + b) @ v + c).min(axis=1)
    labels = scores.argmax(axis=1)
    for label, text in enumerate(BOXES.symbols, 1):
        take = (labels == label) & (scores[:, label] >= .95)
        print(text, "accepted", take.sum(), "wrong", (take & (labels != y)).sum(),
              "positives", (y == label).sum(), "total", len(y))
    with args.output.open("wb") as out:
        for param in params:
            out.write(param.astype("<f4").tobytes())
