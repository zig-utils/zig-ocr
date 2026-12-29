"""Evaluate automatic segmentation against PAGE line boxes. See ocrd.md."""
import argparse
import json
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

if __package__:
    from .ocrd import load_page, polygon_bounds, predict_batch, score
else:
    from ocrd import load_page, polygon_bounds, predict_batch, score


def iou(a, b):
    x, y, right, bottom = a
    u, v, end, base = b
    overlap = (max(0, min(right, end) - max(x, u)) *
               max(0, min(bottom, base) - max(y, v)))
    return overlap / ((right - x) * (bottom - y) + (end - u) * (base - v) - overlap)


def matches(refs, boxes, threshold):
    """Maximum cardinality one-to-one matching at a fixed IoU threshold."""
    edges = [[i for i, box in enumerate(boxes) if iou(ref, box) >= threshold]
             for ref in refs]
    owners = {}

    def assign(line, seen):
        for box in edges[line]:
            if box in seen:
                continue
            seen.add(box)
            if box not in owners or assign(owners[box], seen):
                owners[box] = line
                return True
        return False

    return sum(assign(line, set()) for line in range(len(refs)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--model", help="also read every detected crop and score in XML order")
    parser.add_argument("--ocr", default="zig-out/bin/ocr")
    args = parser.parse_args()
    pages, unannotated = {}, []
    transcripts = {}
    elapsed = recognition = 0
    with TemporaryDirectory() as folder:
        path = Path(folder) / "page.png"
        for xml in sorted(args.source.glob("*.xml")):
            page, image = load_page(xml)
            lines = page.findall(".//{*}TextLine")
            refs = [polygon_bounds(image, line.find("{*}Coords").attrib["points"])[1]
                    for line in lines]
            if not refs:
                unannotated.append(xml.stem)
                continue
            image.save(path, compress_level=1)
            start = time.perf_counter()
            result = subprocess.check_output([args.ocr, "segment", path])
            elapsed += time.perf_counter() - start
            boxes = []
            for line in json.loads(result)["lines"]:
                x, y, w, h = line["bbox"]
                if min(x, y) < 0 or min(w, h) <= 0 or x + w > image.width or y + h > image.height:
                    raise ValueError(f"Invalid box on {xml.name}")
                boxes.append((x, y, x + w, y + h))
            pages[xml.stem] = dict(reference=len(refs), detected=len(boxes),
                                   matched50=matches(refs, boxes, .5),
                                   matched75=matches(refs, boxes, .75))
            if args.model:
                for index, box in enumerate(boxes):
                    image.crop(box).save(Path(folder) / f"{index}.png", compress_level=1)
                config = SimpleNamespace(ocr=args.ocr, model=[args.model], threads=1)
                start = time.perf_counter()
                outputs = list(predict_batch(config, Path(folder), len(boxes))) if boxes else []
                recognition += time.perf_counter() - start
                if len(outputs) != len(boxes):
                    raise RuntimeError(f"Missing line predictions on {xml.name}")
                truths = []
                for line in lines:
                    texts = line.findall("{*}TextEquiv/{*}Unicode")
                    if len(texts) != 1:
                        raise ValueError(f"Expected one transcription per line in {xml.name}")
                    truths.append(texts[0].text or "")
                transcripts[xml.stem] = ("\n".join(truths), "\n".join(outputs))
    if not pages:
        parser.error("no annotated pages")
    total = {k: sum(p[k] for p in pages.values()) for k in next(iter(pages.values()))}
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    report = dict(total=total, by_page=pages, no_text_lines=unannotated,
                  seconds=elapsed, peak_mib=peak / (1048576 if sys.platform == "darwin" else 1024))
    if args.model:
        report["reading"] = dict(model=args.model, seconds=recognition,
                                 total=score(list(transcripts.values())),
                                 by_page={k: score([v]) for k, v in transcripts.items()})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
