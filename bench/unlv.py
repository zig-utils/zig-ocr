"""Score entire UNLV zones, including line segmentation within each zone."""
import argparse
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

from PIL import Image, ImageOps
from rapidfuzz.distance import Levenshtein


def zones(root):
    for path in sorted(root.glob("*.uzn")):
        boxes = path.read_text().splitlines()
        # Three line feeds separate zones. Only discard the file terminator.
        texts = path.with_suffix(".txt").read_text().removesuffix("\n").split("\n\n\n")
        if len(texts) == len(boxes) + 1 and not texts[-1].strip():
            texts.pop()  # optional final zone separator followed by whitespace
        with Image.open(path.with_suffix(".tif")) as page:
            for box, text in zip(boxes, texts, strict=True):
                x, y, w, h = map(int, box.split()[:4])
                if min(x, y) < 0 or min(w, h) <= 0 or x + w > page.width or y + h > page.height:
                    raise ValueError(f"{path}: invalid zone {box}")
                yield path.stem, text, page.crop((x, y, x + w, y + h)).convert("L")


def tilt(image, degrees):
    """Apply a known clockwise rotation with white margins to avoid clipping."""
    if degrees == 0:
        return image
    extra = max(image.size) * abs(math.sin(math.radians(degrees)))
    padded = ImageOps.expand(image, max(50, math.ceil(extra / 2)), 255)
    return padded.rotate(-degrees, resample=Image.Resampling.BILINEAR, fillcolor=255)


def native(model, images, mode="block"):
    import tesserocr as tess

    model = Path(model).resolve(strict=True)
    if model.suffix != ".traineddata":
        raise ValueError("Expected a .traineddata model")
    psm = {"line": tess.PSM.SINGLE_LINE, "raw": tess.PSM.RAW_LINE,
           "block": tess.PSM.SINGLE_BLOCK, "auto": tess.PSM.AUTO}[mode]
    texts = []
    start = time.perf_counter()
    with tess.PyTessBaseAPI(path=str(model.parent), lang=model.stem,
                           oem=tess.OEM.LSTM_ONLY, psm=psm) as api:
        for image in images:
            api.SetImage(image)
            texts.append(api.GetUTF8Text().removesuffix("\n"))
    return texts, time.perf_counter() - start, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def recognize(args, folder, images, mode="block"):
    jobs = folder / "jobs.jsonl"
    with jobs.open("w") as f:
        for i, image in enumerate(images):
            path = folder / f"{i}.png"
            image.save(path)
            print(json.dumps({"path": str(path)}), file=f)
    start = time.perf_counter()
    output = subprocess.check_output([
        args.ocr, "read", "--batch", jobs, "--mode", mode, "--threads", "1",
        "--beam-width", "1", "-m", args.model, *(["--deskew"] if args.deskew else []),
    ])
    elapsed = time.perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    results = json.loads(output)["results"]
    if len(results) != len(images) or any(
            not r["ok"] or r["index"] != i for i, r in enumerate(results)):
        raise RuntimeError("Missing or failed zone")
    return [r["raw_text"] for r in results], elapsed, peak


def score(pairs):
    chars = words = edits = word_edits = exact = 0
    for truth, text in pairs:
        chars += len(truth)
        words += len(truth.split())
        edits += Levenshtein.distance(truth, text)
        word_edits += Levenshtein.distance(truth.split(), text.split())
        exact += truth == text
    return dict(zones=len(pairs), exact=exact, chars=chars, edits=edits,
                words=words, word_edits=word_edits, cer=edits / chars if chars else None,
                wer=word_edits / words if words else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--ocr", default="zig-out/bin/ocr")
    p.add_argument("--model", required=True)
    p.add_argument("--engine", choices=("zig", "tesseract"), default="zig")
    p.add_argument("--deskew", action="store_true", help="enable the Zig page deskewer")
    p.add_argument("--tilt", type=float, default=0, help="rotate each zone clockwise in degrees")
    args = p.parse_args()
    if args.deskew and args.engine != "zig":
        p.error("--deskew is a Zig option")
    if not math.isfinite(args.tilt):
        p.error("--tilt must be finite")
    rows = list(zones(args.data))
    if not rows:
        p.error("no UNLV zones found")
    images = [tilt(image, args.tilt) for _, _, image in rows]
    if args.engine == "tesseract":
        texts, elapsed, peak = native(args.model, images)
    else:
        with tempfile.TemporaryDirectory() as folder:
            texts, elapsed, peak = recognize(args, Path(folder), images)
    peak /= 1048576 if sys.platform == "darwin" else 1024
    pages = {}
    for (page, truth, _), text in zip(rows, texts, strict=True):
        pages.setdefault(page, []).append((truth, text))
    result = dict(total=score([pair for page in pages.values() for pair in page]),
                  by_page={k: score(v) for k, v in pages.items()},
                  seconds=elapsed, peak_mib=peak)
    if args.tilt or args.deskew:
        result.update(tilt=args.tilt, deskew=args.deskew)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
