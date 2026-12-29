"""Evaluate recognition on PAGE XML line polygons. See ocrd.md."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import resource
import sys
from tempfile import TemporaryDirectory
import time
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw

if __package__:
    from .scans import predict_batch, reference_engine
    from .unlv import score
else:
    from scans import predict_batch, reference_engine
    from unlv import score


def polygon_bounds(image, points):
    polygon = [tuple(map(int, xy.split(","))) for xy in points.split()]
    if len(polygon) < 3:
        raise ValueError("Incomplete line polygon")
    xs, ys = zip(*polygon, strict=True)
    left, top = min(xs), min(ys)
    if left < 0 or top < 0 or max(xs) > image.width or max(ys) > image.height:
        raise ValueError("Line polygon outside image")
    return polygon, (left, top, min(image.width, max(xs) + 1), min(image.height, max(ys) + 1))


def crop(image, points):
    polygon, bounds = polygon_bounds(image, points)
    left, top, _, _ = bounds
    line = image.crop(bounds)
    mask = Image.new("1", line.size)
    ImageDraw.Draw(mask).polygon([(x - left, y - top) for x, y in polygon], fill=1)
    return Image.composite(line, Image.new("L", line.size, 255), mask)


def load_page(path):
    page = ET.parse(path).find("{*}Page")
    if page is None:
        raise ValueError(f"No Page in {path}")
    with Image.open(path.with_name(Path(page.attrib["imageFilename"]).name)) as source:
        if source.size != (int(page.attrib["imageWidth"]), int(page.attrib["imageHeight"])):
            raise ValueError(f"Image dimensions disagree with {path}")
        image = source.convert("L")
    return page, image


def lines(path):
    page, image = load_page(path)
    for line in page.iterfind(".//{*}TextLine"):
        refs = line.findall("{*}TextEquiv/{*}Unicode")
        if len(refs) != 1:
            raise ValueError(f"Expected one transcription per line in {path}")
        yield crop(image, line.find("{*}Coords").attrib["points"]), refs[0].text or ""


def evaluate(args, folder):
    labels, images, unannotated = [], [], []
    for path in sorted(args.source.glob("*.xml")):
        start = len(labels)
        for image, text in lines(path):
            if args.engine == "zig":
                image.save(folder / f"{len(labels)}.png", compress_level=1)
            else:
                images.append(image)
            labels.append((path.stem, text))
        if len(labels) == start:
            unannotated.append(path.stem)
    if not labels:
        raise ValueError("No annotated lines")
    start = time.perf_counter()
    with reference_engine(args.engine, args.model) as predict:
        predictions = (list(predict_batch(args, folder, len(labels))) if predict is None
                       else [predict(image) for image in images])
    elapsed = time.perf_counter() - start
    who = resource.RUSAGE_CHILDREN if args.engine == "zig" else resource.RUSAGE_SELF
    peak = resource.getrusage(who).ru_maxrss / (1048576 if sys.platform == "darwin" else 1024)
    pages = defaultdict(list)
    for (page, truth), text in zip(labels, predictions, strict=True):
        pages[page].append((truth, text))
    return dict(engine=args.engine, model=args.model,
                total=score([pair for group in pages.values() for pair in group]),
                by_page={page: score(group) for page, group in pages.items()},
                no_text_lines=unannotated, seconds=elapsed, peak_mib=peak)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--ocr", default="zig-out/bin/ocr")
    p.add_argument("--model", action="append", required=True)
    p.add_argument("--engine", choices=("zig", "tesseract", "tesseract-raw", "kraken"), default="zig")
    args = p.parse_args()
    args.threads = 1
    with TemporaryDirectory() as tmp:
        print(json.dumps(evaluate(args, Path(tmp)), indent=2))


if __name__ == "__main__":
    main()
