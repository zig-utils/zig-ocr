"""Score the full page reader against PAGE lines in document order."""
import argparse
import json
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

if __package__:
    from .ocrd import load_page
    from .unlv import native, score
else:
    from ocrd import load_page
    from unlv import native, score


def transcription(page):
    texts = []
    for line in page.iterfind(".//{*}TextLine"):
        values = line.findall("{*}TextEquiv/{*}Unicode")
        if len(values) != 1:
            raise ValueError("Expected one Unicode transcription per PAGE line")
        texts.append(values[0].text or "")
    if not texts:
        raise ValueError("Page has no annotated lines")
    return "\n".join(texts)


def recognize(args, image, path):
    if args.engine == "tesseract":
        (text,), seconds, peak = native(args.model, [image], "auto")
        return text, seconds, peak
    image.save(path, compress_level=1)
    command = [args.ocr, "read", path, "--mode", "auto", "-m", args.model,
               "--threads", "1"]
    if args.deskew:
        command.append("--deskew")
    start = time.perf_counter()
    output = subprocess.check_output(command)
    elapsed = time.perf_counter() - start
    result = json.loads(output)
    if not result["ok"]:
        raise RuntimeError("Page recognition failed")
    return result["text"], elapsed, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path, nargs="+")
    parser.add_argument("--model", required=True)
    parser.add_argument("--engine", choices=("zig", "tesseract"), default="zig")
    parser.add_argument("--ocr", default="zig-out/bin/ocr")
    parser.add_argument("--deskew", action="store_true")
    args = parser.parse_args()
    if args.engine != "zig" and args.deskew:
        parser.error("--deskew is a Zig option")
    if len({p.stem for p in args.xml}) != len(args.xml):
        parser.error("Expected distinct page IDs")
    results = {}
    pairs = []
    seconds = peak = 0
    with TemporaryDirectory() as folder:
        for xml in args.xml:
            page, image = load_page(xml)
            truth = transcription(page)
            text, elapsed, rss = recognize(args, image, Path(folder) / "page.png")
            pairs.append((truth, text))
            seconds += elapsed
            peak = max(peak, rss)
            results[xml.stem] = dict(score([pairs[-1]]), seconds=elapsed)
    print(json.dumps(dict(engine=args.engine, model=args.model, deskew=args.deskew,
                          total=score(pairs), by_page=results, seconds=seconds,
                          peak_mib=peak / (1048576 if sys.platform == "darwin" else 1024)),
                     indent=2))


if __name__ == "__main__":
    main()
