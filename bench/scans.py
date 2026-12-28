"""Score raw line recognition on public scans. See scans.md for inputs."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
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
        yield page, image, text
    stats["pages"] = len(pages)


def predict_batch(args, folder, count):
    jobs = folder / "jobs.jsonl"
    with jobs.open("w", encoding="utf-8") as out:
        for index in range(count):
            print(json.dumps({"path": str(folder / f"{index}.png")}), file=out)
    command = [args.ocr, "read", "--batch", jobs, "--mode", "line",
               "--threads", str(args.threads), "--beam-width", "1"]
    for model in args.model:
        command.extend(["-m", model])
    results = json.loads(subprocess.check_output(command))["results"]
    for i, result in enumerate(results):
        if result["index"] != i or not result["ok"]:
            raise RuntimeError(result)
        yield result["raw_text"]


def score_batch(labels, transcripts, stats, by_page):
    for (page, ref), text in zip(labels, transcripts, strict=True):
        scores = dict(regions=1, empty_references=int(not ref), characters=len(ref),
                      exact=int(ref == text), edits=Levenshtein.distance(ref, text),
                      lowercase_edits=Levenshtein.distance(ref.lower(), text.lower()),
                      lowercase_characters=len(ref.lower()))
        stats.update(scores)
        if by_page is not None:
            by_page[page].update(scores)


def reference_engine(engine, models):
    if engine == "zig":
        return nullcontext()
    if len(models) != 1:
        raise ValueError("An upstream comparison requires exactly one model")
    if __package__:
        from . import upstream
    else:
        import upstream

    if engine == "kraken":
        return upstream.kraken(models[0])
    if engine == "kraken-baseline":
        return upstream.kraken_baseline(models[0])
    return upstream.tesseract(models[0], raw=engine == "tesseract-raw")


def evaluate(args, source):
    stats = Counter(degenerate=0)
    by_page = defaultdict(Counter) if args.by_page else None
    with reference_engine(args.engine, args.model) as predict, TemporaryDirectory() as tmp:
        folder = Path(tmp)
        labels = []
        texts = []

        def flush():
            transcripts = predict_batch(args, folder, len(labels)) if predict is None else texts
            score_batch(labels, transcripts, stats, by_page)
            labels.clear()
            texts.clear()

        for page, image, text in crops(source, stats):
            if predict is None:
                image.save(folder / f"{len(labels)}.png", compress_level=1)
            else:
                texts.append(predict(image))
            labels.append((page, text))
            if len(labels) == 400:
                flush()
        if labels:
            flush()
    if not stats["characters"]:
        raise ValueError("No reference text found. Check the input archive and split.")
    stats["cer"] = stats["edits"] / stats["characters"]
    stats["lowercase_cer"] = stats["lowercase_edits"] / stats["lowercase_characters"]
    if by_page is not None:
        return dict(stats, by_page=by_page)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ocr", default="zig-out/bin/ocr")
    parser.add_argument("--engine", default="zig",
                        choices=["zig", "kraken", "kraken-baseline", "tesseract", "tesseract-raw"],
                        help="Run zig-ocr or an upstream line recognizer on the same crops")
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--by-page", action="store_true",
                        help="Include raw counts for each page with scorable regions")
    parser.add_argument("corpus", choices=["train", "test", "receipts", "hist"])
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    if args.corpus == "receipts":
        source = receipts(args.source)
    elif args.corpus == "hist":
        source = commentaries(args.source)
    else:
        source = forms(args.source, args.corpus)
    print(json.dumps(dict(engine=args.engine, corpus=args.corpus, models=args.model,
                          **evaluate(args, source))))


if __name__ == "__main__":
    main()
