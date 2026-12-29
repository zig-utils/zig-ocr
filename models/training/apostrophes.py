"""Train raised apostrophes against punctuation, letters and broken strokes."""
import argparse
from pathlib import Path
import random

import numpy as np
from stops import render
from symbols import Recipe, TRAIN, VALIDATE, coverage, train, probabilities

MARK = Recipe("'", ':-+=/*|!0123456789.,;()+*#^~"TIlijt', 48,
              (.11, .57), (.7, 1.32), 8771, 48000, 6701, 12000)


def features(ink, base, height, threshold):
    y, x = np.nonzero(ink * 100 >= threshold * 255)
    if not len(x):
        return None
    left, top = x.min(), y.min()
    bottom = y.max() + 1
    width = x.max() - left + 1
    # Use the full cap height, including the gap below the mark.
    start = min(top, base - height)
    side = base - start
    if width > side or top >= base:
        return None
    end = min(base, bottom)
    patch = np.zeros((side, side), dtype=np.int32)
    offset = (side - width) // 2
    patch[top-start:end-start, offset:offset+width] = ink[top:end, left:left+width]
    grid = coverage(side) @ patch @ coverage(side).T
    return (grid / (255 * side * side)).astype(np.float32).ravel()


def examples(faces, seed, count, paired=False):
    rng = random.Random(seed)
    x, y = [], []
    while len(y) < count:
        ink, base, height, label = render(rng, faces, MARK)
        if not label and rng.random() < .25:
            # Broken shoulders and serifs leave fragments above the baseline.
            ink[base-rng.randint(1, height*2//3):] = 0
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
    weights = train(MARK, *examples(TRAIN, MARK.seed, MARK.count))
    x, y = examples(VALIDATE, MARK.validation_seed, MARK.validation_count, paired=True)
    w, bias, v, output = weights
    scores = probabilities(np.maximum(0, x @ w + bias) @ v + output).min(axis=1)
    for minimum in (.9, .95, .99, .999):
        take = scores[:, 1] >= minimum
        print(minimum, "accepted", take.sum(), "wrong", (take & (y == 0)).sum(),
              "positives", y.sum(), "total", len(y))
    with args.output.open("wb") as out:
        for param in weights:
            out.write(param.astype("<f4").tobytes())
