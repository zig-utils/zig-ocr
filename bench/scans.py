"""Score raw line recognition on public scans. See scans.md for inputs."""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image
from rapidfuzz.distance import Levenshtein


def forms(path, split):
    prefix = f"dataset/{split}ing_data/annotations/"
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.startswith(prefix) or not name.endswith(".json"):
                continue
            image = name.replace("annotations/", "images/").replace(".json", ".png")
            page = Image.open(archive.open(image)).convert("L")
            for group in json.loads(archive.read(name))["form"]:
                for word in group["words"]:
                    yield Path(name).stem, page, word["box"], word["text"]


def commentaries(path):
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if name.endswith(".gt.txt"):
                stem = name.removesuffix(".gt.txt")
                line = Image.open(archive.open(stem + ".png")).convert("L")
                page = Path(stem).name.rsplit("_", 1)[0]
                yield page, line, None, archive.read(name).decode().rstrip("\r\n")


def receipts(path):
    import duckdb

    with duckdb.connect(config={"threads": 1, "memory_limit": "600MB",
                                "preserve_insertion_order": False}) as db:
        result = db.execute("select key, image.bytes, words, bboxes from read_parquet(?)", [str(path)])
        while row := result.fetchone():
            key, data, words, boxes = row
            page = Image.open(io.BytesIO(data)).convert("L")
            for word, box in zip(words, boxes, strict=True):
                yield key, page, box, word


def crops(source, stats):
    pages = set()
    for page, image, box, text in source:
        pages.add(page)
        if box is not None:
            x, y, right, bottom = box
            if right <= x or bottom <= y:
                stats["degenerate"] += 1
                continue
            image = image.crop(box)
        yield image, text
    stats["pages"] = len(pages)


def score_batch(args, folder, labels, stats):
    jobs = folder / "jobs.jsonl"
    with jobs.open("w", encoding="utf-8") as out:
        for index in range(len(labels)):
            print(json.dumps({"path": str(folder / f"{index}.png")}), file=out)
    command = [args.ocr, "read", "--batch", jobs, "--mode", "line",
               "--threads", str(args.threads), "--beam-width", "1"]
    for model in args.model:
        command.extend(["-m", model])
    results = json.loads(subprocess.check_output(command))["results"]
    for i, (ref, result) in enumerate(zip(labels, results, strict=True)):
        if result["index"] != i or not result["ok"]:
            raise RuntimeError(result)
        text = result["raw_text"]
        stats["regions"] += 1
        stats["empty_references"] += not ref
        stats["characters"] += len(ref)
        stats["exact"] += ref == text
        stats["edits"] += Levenshtein.distance(ref, text)
        stats["lowercase_edits"] += Levenshtein.distance(ref.lower(), text.lower())
        stats["lowercase_characters"] += len(ref.lower())


def evaluate(args, source):
    stats = Counter(degenerate=0)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        labels = []
        for image, text in crops(source, stats):
            image.save(folder / f"{len(labels)}.png", compress_level=1)
            labels.append(text)
            if len(labels) == 400:
                score_batch(args, folder, labels, stats)
                labels.clear()
        if labels:
            score_batch(args, folder, labels, stats)
    if not stats["characters"]:
        raise ValueError("No reference text found. Check the input archive and split.")
    stats["cer"] = stats["edits"] / stats["characters"]
    stats["lowercase_cer"] = stats["lowercase_edits"] / stats["lowercase_characters"]
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ocr", default="zig-out/bin/ocr")
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("corpus", choices=["train", "test", "receipts", "hist"])
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    if args.corpus == "receipts":
        source = receipts(args.source)
    elif args.corpus == "hist":
        source = commentaries(args.source)
    else:
        source = forms(args.source, args.corpus)
    print(json.dumps(dict(corpus=args.corpus, models=args.model, **evaluate(args, source))))


if __name__ == "__main__":
    main()
