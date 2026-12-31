"""Evaluate OCR fields on disjoint receipt-level partitions of KORIE test."""
import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

if __package__:
    from .unlv import native, recognize, score
else:
    from unlv import native, recognize, score


def fields(archive, offset):
    names = archive.namelist()
    images = sorted(name[:-4] for name in names if name.endswith(".jpg"))
    labels = sorted(name[:-4] for name in names if name.endswith(".txt"))
    if not images or images != labels or len(images) != len(set(images)):
        raise ValueError("Expected unique matching JPG and TXT pairs")
    receipts = defaultdict(list)
    for stem in images:
        receipt, _, field = Path(stem).name.partition("_")
        if not receipt or not field:
            raise ValueError(f"Invalid crop name {stem}")
        receipts[receipt].append(stem)
    for receipt in sorted(receipts)[offset::10]:
        for stem in receipts[receipt]:
            truth = archive.read(stem + ".txt").decode("utf-8")
            with Image.open(io.BytesIO(archive.read(stem + ".jpg"))) as image:
                yield receipt, truth, image.convert("L")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--offset", type=int, choices=range(10), required=True)
    p.add_argument("--engine", choices=("zig", "tesseract"), default="zig")
    p.add_argument("--mode", choices=("auto", "block", "line", "raw"), default="auto")
    p.add_argument("--ocr", default="zig-out/bin/ocr")
    p.add_argument("--model", required=True)
    args = p.parse_args()
    if args.engine == "zig" and args.mode == "raw":
        p.error("raw denotes Tesseract PSM 13")
    with ZipFile(args.archive) as archive:
        rows = list(fields(archive, args.offset))
    if not rows:
        p.error("no crops in partition")
    images = [image for _, _, image in rows]
    if args.engine == "tesseract":
        texts, elapsed, peak = native(args.model, images, args.mode)
    else:
        args.deskew = False
        with TemporaryDirectory() as folder:
            texts, elapsed, peak = recognize(args, Path(folder), images, args.mode)
    pages = defaultdict(list)
    for (receipt, truth, _), text in zip(rows, texts, strict=True):
        pages[receipt].append((truth, text))
    print(json.dumps(dict(engine=args.engine, mode=args.mode, offset=args.offset,
                          total=score([pair for page in pages.values() for pair in page]),
                          by_page={k: score(v) for k, v in pages.items()},
                          seconds=elapsed, peak_mib=peak / (1048576 if sys.platform == "darwin" else 1024)),
                     indent=2))


if __name__ == "__main__":
    main()
