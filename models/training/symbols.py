"""Train an isolated print symbol classifier using synthetic scans only."""
import argparse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import random
import string

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scans import FACES, FONTS


@dataclass(frozen=True)
class Recipe:
    symbols: str
    other: str
    hidden: int
    size: tuple
    stretch: tuple
    seed: int
    count: int
    validation_seed: int
    validation_count: int
    positive_fraction: float = 0.4
    pair_fraction: float = 0.25


ALNUM = string.ascii_letters + string.digits
PRINT = Recipe("&#%$*+@?", ALNUM + ":;!()[]{}=<>/\\^~-.,|", 128,
               (0.095, 0.33), (0.68, 1.3), 2048, 64000, 4096, 8000)
MARKS = Recipe(":/-", ALNUM + ";!()[]{}=<>\\^~.,|%#$&*@?", 64,
               (0.115, 0.42), (0.8, 1.24), 3482, 40000, 1773, 10000)
DIGITS = Recipe(string.digits, string.ascii_letters + string.punctuation, 128,
                (0.105, 0.42), (0.76, 1.24), 5172, 80000, 3563, 12000)
FIELD = Recipe(string.digits, string.punctuation, 128,
               (0.1, 0.48), (0.73, 1.25), 9127, 72000, 3177, 12000,
               positive_fraction=0.75, pair_fraction=0.5)
LETTERS = Recipe(string.ascii_letters, string.digits + string.punctuation, 192,
                 (0.105, 0.42), (0.76, 1.24), 7175, 208000, 3128, 21000,
                 positive_fraction=0.8)
# A full-height letter or a pair of fragments can look like punctuation
# once the neighboring text has been cropped away.
INLINE = Recipe(PRINT.symbols + MARKS.symbols,
                "".join(ch for ch in PRINT.other if ch not in MARKS.symbols)
                + "αβγδεζηθικλμνξοπρσςτυφχψω", 160,
                (0.105, 0.45), (0.71, 1.3), 1623, 136000, 9011, 16000,
                positive_fraction=0.45)
TRAIN = FACES + ("Arial Italic", "Courier New Bold", "Georgia Bold",
                 "Times New Roman Italic", "Arial Narrow Bold", "Tahoma")
VALIDATE = ("Microsoft Sans Serif", "Andale Mono", "Trebuchet MS Bold", "Verdana Italic")
SIDE = 12


@lru_cache(None)
def font(face):
    return ImageFont.truetype(str(FONTS / (face + ".ttf")), 80)


def render(rng, faces, text, recipe):
    face = font(rng.choice(faces))
    left, top, right, bottom = face.getbbox(text)
    image = Image.new("L", (right - left + 20, bottom - top + 20))
    width = rng.choice([0, 0, 0, 1, 2])
    ImageDraw.Draw(image).text((10 - left, 10 - top), text, font=face, fill=255, stroke_width=width)
    if rng.random() < 0.5:
        image = image.rotate(rng.uniform(-5, 5), Image.Resampling.BILINEAR)
    k = rng.uniform(*recipe.size)
    dims = (round(image.width * k * rng.uniform(*recipe.stretch)), round(image.height * k))
    scale = rng.choice((1, 2, 3))
    image = image.resize(tuple(v * scale for v in dims), Image.Resampling.LANCZOS)
    if rng.random() < 0.8:
        cutoff = rng.randint(85, 170)
        image = image.point(lambda v: 255 if v >= cutoff else 0)
    image = image.resize(dims, Image.Resampling.LANCZOS)
    if rng.random() < 0.4:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.75)))
    # Include fragments of adjacent strokes on negative examples.
    if (len(text) != 1 or text not in recipe.symbols) and rng.random() < 0.20:
        x = rng.choice((0, image.width - 1))
        y = rng.choice((0, image.height - 1))
        ImageDraw.Draw(image).line((x, y, x, rng.randrange(image.height)), fill=255, width=2)
    ink = np.array(image, dtype=np.int32)
    # A digit extracted from a number may lose the end of a stroke
    # to a faint edge or the gap separating it from its neighbor.
    if recipe == FIELD and rng.random() < 0.2 and len(text) == 1 and text.isdigit():
        y, x = np.nonzero(ink >= 100)
        if len(y):
            extent = min(1 + (max(y) - min(y)) // 8, 4)
            side = rng.randrange(4)
            if side == 0:
                ink[:min(y)+extent, :] = 0
            elif side == 1:
                ink[max(y)-extent+1:, :] = 0
            elif side == 2:
                ink[:, :min(x)+extent] = 0
            else:
                ink[:, max(x)-extent+1:] = 0
    return ink


@lru_cache(None)
def coverage(size):
    # Integer overlaps of input pixels and equal-width output cells.
    source = np.arange(size) * SIDE
    cells = np.arange(SIDE)[:, None] * size
    return np.maximum(0, np.minimum(source + SIDE, cells + size) - np.maximum(source, cells))


def features(ink, threshold, recipe):
    ink = ink - ink.min()
    peak = ink.max()
    if peak < 48:
        return None
    y, x = np.nonzero(ink * 100 >= threshold * peak)
    crop = ink[y.min():y.max()+1, x.min():x.max()+1]
    h, w = crop.shape
    if recipe != PRINT:
        if max(w, h) < 4:
            return None
        if max(w, h) > 2 * min(w, h):
            # Keep short strokes narrow even after removing the margins.
            margins = (max(0, (w+1)//2 - h), max(0, (h+1)//2 - w))
            crop = np.pad(crop, [(m//2, m-m//2) for m in margins])
            h, w = crop.shape
    elif min(w, h) < 4 or max(w, h) > 2 * min(w, h):
        return None
    grid = coverage(h) @ crop @ coverage(w).T
    return (grid / (peak * w * h)).astype(np.float32).ravel()


def dataset(recipe, seed, count, faces, *, paired=False):
    rng = random.Random(seed)
    x, y = [], []
    while len(x) < count:
        positive = rng.random() < recipe.positive_fraction
        if positive:
            text = rng.choice(recipe.symbols)
        elif rng.random() < recipe.pair_fraction:
            text = ''.join(rng.choices(recipe.other + recipe.symbols, k=2))
        else:
            text = rng.choice(recipe.other)
        ink = render(rng, faces, text, recipe)
        thresholds = (35, 55) if paired else (rng.randint(30, 60),)
        views = [features(ink, t, recipe) for t in thresholds]
        if all(view is not None for view in views):
            x.append(views if paired else views[0])
            y.append(recipe.symbols.index(text) + 1 if positive else 0)
    return np.array(x), np.array(y)


def probabilities(logits):
    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def train(recipe, x, y):
    rng = np.random.default_rng(9037)
    def matrix(n, m):
        return (rng.normal(size=(n, m)) * (2 / n)**0.5).astype(np.float32)
    classes = len(recipe.symbols) + 1
    w, b = matrix(x.shape[1], recipe.hidden), np.zeros(recipe.hidden, np.float32)
    v, c = matrix(recipe.hidden, classes), np.zeros(classes, np.float32)
    params = (w, b, v, c)
    mean = [np.zeros_like(p) for p in params]
    var = [np.zeros_like(p) for p in params]
    step = 0
    for epoch in range(32):
        order = rng.permutation(len(y))
        for start in range(0, len(y), 128):
            step += 1
            ids = order[start:start+128]
            h = np.maximum(0, x[ids] @ w + b)
            mask = (rng.random(h.shape) >= 0.15).astype(np.float32) / 0.85
            h *= mask
            delta = probabilities(h @ v + c)
            delta[np.arange(len(ids)), y[ids]] -= 1
            delta /= len(ids)
            dh = (delta @ v.T) * mask * (h > 0)
            grads = (x[ids].T @ dh, dh.sum(0), h.T @ delta, delta.sum(0))
            rate = (0.003 if epoch < 24 else 0.0006) * (1 - 0.999**step)**0.5 / (1 - 0.9**step)
            for p, m, s, g in zip(params, mean, var, grads):
                m *= 0.9
                m += 0.1 * g
                s *= 0.999
                s += 0.001 * g * g
                p -= rate * m / (np.sqrt(s) + 1e-8)
    return params


def validate(params, x, y):
    w, b, v, c = params
    p = probabilities(np.maximum(0, x @ w + b) @ v + c)
    # Both crop thresholds must support the same non-rejection class.
    score = p.min(axis=1)
    choice = score.argmax(1)
    take = (choice > 0) & (score.max(1) >= 0.999)
    print("accepted", take.sum(), "wrong", (take & (choice != y)).sum(),
          "of", len(y), "including", (y > 0).sum(), "symbols")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group()
    for option, recipe, help_text in (
            ("--inline", INLINE, "verify symbols embedded in printed text"),
            ("--marks", MARKS, "train narrow punctuation"),
            ("--digits", DIGITS, "train digits against letter and punctuation negatives"),
            ("--letters", LETTERS, "train Latin letters in segmented words"),
            ("--field", FIELD, "train digits in segmented numeric fields")):
        group.add_argument(option, dest="recipe", action="store_const", const=recipe, help=help_text)
    args = parser.parse_args()
    recipe = args.recipe or PRINT
    weights = train(recipe, *dataset(recipe, recipe.seed, recipe.count, TRAIN))
    validate(weights, *dataset(recipe, recipe.validation_seed, recipe.validation_count,
                               VALIDATE, paired=True))
    with args.output.open("wb") as out:
        for param in weights:
            out.write(param.astype("<f4").tobytes())
