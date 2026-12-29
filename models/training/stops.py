"""Train printed period and comma recognition with a measured baseline."""
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from symbols import Recipe, TRAIN, VALIDATE, coverage, font, probabilities, train, validate

STOPS = Recipe(".,", ":;-_+=/*'|!0123456789", 64, (0.12, 0.78), (0.68, 1.35),
               7141, 72000, 7241, 12000, positive_fraction=0.72)


def render(rng, faces, recipe=STOPS):
    face = font(rng.choice(faces))
    positive = rng.random() < recipe.positive_fraction
    text = rng.choice(recipe.symbols if positive else recipe.other)
    stroke = rng.choice((0, 0, 1, 2))
    # Align the punctuation with the same face's printed figures before
    # sampling. Randomize the grid phase relative to the baseline.
    _, top, _, bottom = face.getbbox("0", anchor="ls")
    baseline = 88 + rng.randint(-4, 4)
    image = Image.new("L", (96, 128))
    ImageDraw.Draw(image).text((48, baseline), text, font=face, fill=255,
                               anchor="ms", stroke_width=stroke)
    scale = rng.uniform(*recipe.size)
    dims = (round(image.width * scale * rng.uniform(*recipe.stretch)),
            round(image.height * scale))
    oversample = rng.choice((1, 2, 3))
    image = image.resize(tuple(v * oversample for v in dims), Image.Resampling.LANCZOS)
    if rng.random() < 0.75:
        cutoff = rng.randint(80, 170)
        image = image.point(lambda v: 255 if v >= cutoff else 0)
    image = image.resize(dims, Image.Resampling.LANCZOS)
    if rng.random() < 0.55:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.85)))
    base = round((baseline + bottom + stroke) * dims[1] / 128)
    height = base - round((baseline + top - stroke) * dims[1] / 128)
    return np.asarray(image, dtype=np.int32), base, height, recipe.symbols.find(text) + 1


def features(ink, base, height, threshold):
    y, x = np.nonzero(ink * 100 >= threshold * 255)
    if not len(x):
        return None
    left, right = x.min(), x.max() + 1
    top, bottom = y.min(), y.max() + 1
    width = right - left
    side = (3 * height + 2) // 4
    if width > side or bottom - top > side:
        return None
    patch = np.zeros((side, side), dtype=np.int32)
    offset = (side - width) // 2
    origin = base - side // 2
    start = max(top, origin)
    end = min(bottom, origin + side)
    if end <= start:
        return None
    patch[start-origin:end-origin, offset:offset+width] = ink[start:end, left:right]
    grid = coverage(side) @ patch @ coverage(side).T
    return (grid / (255 * side * side)).astype(np.float32).ravel()


def examples(faces, seed, count, *, paired=False):
    rng = random.Random(seed)
    x, y = [], []
    while len(x) < count:
        ink, base, height, label = render(rng, faces)
        thresholds = (35, 55) if paired else (rng.randint(30, 60),)
        views = [features(ink, base, height, t) for t in thresholds]
        if all(view is not None for view in views):
            x.append(views if paired else views[0])
            y.append(label)
    return np.array(x), np.array(y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    weights = train(STOPS, *examples(TRAIN, STOPS.seed, STOPS.count))
    x, y = examples(VALIDATE, STOPS.validation_seed, STOPS.validation_count, paired=True)
    validate(weights, x, y)
    w, bias, v, output = weights
    scores = probabilities(np.maximum(0, x @ w + bias) @ v + output).min(axis=1)
    for label, minimum in enumerate((0.90, 0.99), start=1):
        take = scores[:, label] >= minimum
        print(STOPS.symbols[label - 1], "accepted", take.sum(), "wrong", (take & (y != label)).sum())
    with args.output.open("wb") as out:
        for param in weights:
            out.write(param.astype("<f4").tobytes())
