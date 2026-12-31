"""Compare line readers on Tesseract training fixtures. See fidelity.md."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

if __package__:
    from .scans import predict_batch, reference_engine
    from .unlv import score
else:
    from scans import predict_batch, reference_engine
    from unlv import score


def records(stream):
    """Read little-endian ImageData records with PNG images and 16-bit boxes."""
    end = stream.seek(0, 2)
    stream.seek(0)

    def take(size):
        if size > end - stream.tell():
            raise ValueError("Truncated LSTMF record")
        return stream.read(size)

    def count():
        return int.from_bytes(take(4), "little")

    def field():
        return take(count())

    for index in range(count()):
        if take(1) != b"\x01":
            raise ValueError(f"Missing image at index {index}")
        field()  # filename
        take(4)  # page number
        png = field()
        if not png.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Expected PNG at index {index}")
        field()  # language
        text = field().decode("utf-8")
        take(8 * count())
        for _ in range(count()):
            field()  # box text
        take(1)  # vertical flag
        yield png, text
    if stream.read(1):
        raise ValueError("Trailing data after LSTMF records")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--model", required=True, action="append")
    p.add_argument("--ocr", default="zig-out/bin/ocr")
    p.add_argument("--engine", default="zig", choices=["zig", "tesseract", "tesseract-raw"])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--start", type=int, default=0, help="First record index, zero-based")
    args = p.parse_args()
    if args.start < 0:
        p.error("Expected a nonnegative index")
    refs, outputs = [], []
    with args.source.open("rb") as stream, TemporaryDirectory() as tmp, \
            reference_engine(args.engine, args.model) as predict:
        folder = Path(tmp)
        for index, (png, text) in enumerate(records(stream)):
            if index < args.start:
                continue
            if predict is None:
                (folder / f"{len(refs)}.png").write_bytes(png)
            else:
                with Image.open(BytesIO(png)) as image:
                    outputs.append(predict(image))
            refs.append(text)
        if not refs:
            p.error("No records in evaluation range")
        if predict is None:
            outputs = list(predict_batch(args, folder, len(refs)))
    print(json.dumps(score(list(zip(refs, outputs, strict=True)))))


if __name__ == "__main__":
    main()
