"""Exercise the built binary, including schema validation with pinned upstream XSDs."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import urllib.request
from xml.etree import ElementTree as ET

exe = sys.argv[1] if len(sys.argv) > 1 else "zig-out/bin/ocr"
img = "src/image/fixtures/bars.pgm"
model = "src/model/fixtures/letter.safetensors"
special = "src/model/fixtures/special.safetensors"
fallback = "src/model/fixtures/fallback.safetensors"


def cli(*args, data=None, ok=True):
    p = subprocess.run([exe, *args], input=data, capture_output=True)
    assert (p.returncode == 0) == ok, (args, p.stderr.decode())
    assert b"leaked" not in p.stderr, p.stderr
    return p.stdout.decode()


def tiff(count):
    # Two or more independent IFDs, each pointing to one uncompressed grey strip.
    pixels = Path(img).read_bytes()[-1024:]
    result = bytearray(b"II*\0\x08\0\0\0")
    for i in range(count):
        offset = len(result) + 2 + 9 * 12 + 4
        result.extend(struct.pack("<H", 9))
        for tag, value in [(256, 64), (257, 16), (258, 8), (259, 1), (262, 1),
                           (273, offset), (277, 1), (278, 16), (279, len(pixels))]:
            typ = 4 if tag in (273, 279) else 3
            result.extend(struct.pack("<HHII", tag, typ, 1, value))
        result.extend(struct.pack("<I", offset + len(pixels) if i + 1 < count else 0))
        result.extend(pixels)
    return result


def schemas(folder):
    files = {
        "alto": ("https://www.loc.gov/standards/alto/v4/alto-4-4.xsd",
                 "5564fd29d2dd090d8102b8a0aa081906afd677cd5ecc632312e56f21ea14702b"),
        "page": ("https://www.primaresearch.org/schema/PAGE/gts/pagecontent/2019-07-15/pagecontent.xsd",
                 "5d7da5af5f5e06d3b9cd1e78b407ffca1862f78ad9823ed89c302fb6409932d5"),
        "xlink": ("https://www.loc.gov/standards/mets/xlink.xsd",
                  "f1f5bb6003165cdd8f6c1fcc32f8fd1f965e1681010f3b9806d9460bcffa8a3c"),
    }
    for name, (url, digest) in files.items():
        target = folder / (name + ".xsd")
        cache = Path(os.environ.get("OCR_SCHEMA_DIR", folder)) / target.name
        data = cache.read_bytes() if cache.exists() else urllib.request.urlopen(url, timeout=30).read()
        assert hashlib.sha256(data).hexdigest() == digest, url
        target.write_bytes(data.replace(b"http://www.loc.gov/standards/xlink/xlink.xsd", b"xlink.xsd"))


with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    schemas(folder)

    def validate(name, path):
        subprocess.run(["xmllint", "--nonet", "--noout", "--schema", folder / (name + ".xsd"), path], check=True)

    dest = folder / "out.json"
    for args in ([img, "-o", dest], ["--output", dest, img]):
        assert cli("read", *args, "-m", model) == ""
        assert json.loads(dest.read_text())["text"] == "a"
    cli("read", img, "-m", model, "-o", img, ok=False)
    cli("read", img, "-m", model, "--format", "bad", ok=False)
    png = Path("src/image/fixtures/grey.png").read_bytes()
    assert cli("read", "-", "-m", model, data=png) == cli("read", "-", "-m", model, "--all-pages", data=png)
    # A bare preprocessing flag must leave the following positional image alone.
    assert cli("read", "--preprocess", img, "-m", model) == cli("read", img, "--preprocess", "card-strip", "-m", model)
    sliver = folder / "sliver.pgm"
    sliver.write_bytes(b"P5\n1 1\n255\n\xff")
    rejected = json.loads(cli("read", sliver, "-m", model, "--preprocess"))
    assert not rejected["ok"] and rejected["rejected_sliver"]
    nfd = json.loads(cli("read", img, "-m", special, "--normalization", "nfd"))
    assert "u\u0308" in nfd["text"] and "u\u0308" in nfd["lines"][0]["words"][0]["text"]
    raw = json.loads(cli("read", img, "-m", "src/model/fixtures/label.safetensors", "--clean-name"))
    assert raw["raw_text"] == "Name:" and not raw["text"]
    for cmd in (["segment", img], ["read", img, "-m", model]):
        assert json.loads(cli(*cmd, "--seg-model", fallback))["segmentation_fallback"]
        assert not json.loads(cli(*cmd, "--seg-model", model))["segmentation_fallback"]
    jobs = folder / "jobs.jsonl"
    jobs.write_text('bad\n\n{}\n{"path":3,"src":false}\n' + json.dumps(dict(path=img, src=img, dst=str(folder / "out.png"))))
    cli("read", "--batch", jobs, "-m", model, "--format", "csv", "-o", dest, ok=False)
    assert cli("read", "--batch", jobs, "-m", model, "-o", dest) == ""
    for doc in (json.loads(dest.read_text()), json.loads(cli("preprocess", "--batch", jobs, "--preset", "sauvola"))):
        rows = doc["results"]
        assert [row["index"] for row in rows] == list(range(4))
        assert [row["line"] for row in rows] == [1, 3, 4, 5]
        assert [row["ok"] for row in rows] == [False, False, False, True]
        assert all(row["reason"] for row in rows[:-1])
    jobs.write_text("x" * (1024 * 1024 + 1) + "\n" + json.dumps(dict(path=img)))
    records = json.loads(cli("read", "--batch", jobs, "-m", model))["results"]
    assert records[0]["reason"] == "RecordTooLong" and records[1]["text"] == "a"
    corpus = folder / "source.files"
    corpus.mkdir()
    (corpus / "image").write_bytes(Path(img).read_bytes())
    (corpus / "image.gt.txt").write_text("a")
    manifest = folder / "samples.lst"
    manifest.write_text("source.files/image\n" * 3)
    summary = json.loads(cli("eval", "-m", model, "-e", manifest, "--manifest-relative", "--threads", "2"))
    assert summary["total"] == 3 and summary["cer"] == 0
    training = ["train", "-t", manifest, "--manifest-relative", "--epochs", "10", "--lag", "0", "--spec", "[1,1,0,1 O1c2]"]
    cli(*training, ok=False)
    cli(*training, "-o", folder / "run", "--schedule", "unknown", ok=False)
    cli(*training, "-o", folder / "run", "--threads", "2")
    assert (folder / "run_best.safetensors").exists()
    manifest.write_text("source.files/missing\n")
    cli("eval", "-m", model, "-e", manifest, "--manifest-relative", ok=False)
    archive = folder / 'Müller & "A".tif'
    archive.write_bytes(tiff(2))
    args = ["read", archive, "-m", special, "--all-pages"]
    name = 'Müller & "A"\tß'
    pages = json.loads(cli(*args))
    assert [p["lines"][0]["words"][0]["text"] for p in pages] == [name] * 2
    assert pages[0]["image"] == str(archive)
    rows = list(csv.reader(io.StringIO(cli(*args, "-f", "tsv")), delimiter="\t", quoting=csv.QUOTE_NONE))
    assert all(len(row) == 12 for row in rows)
    assert [r[1] for r in rows if r[0] == "1"] == ["1", "2"]
    rows = list(csv.DictReader(io.StringIO(cli(*args, "-f", "csv"))))
    assert [(row["page"], row["text"]) for row in rows] == [("1", name), ("2", name)]
    assert "Müller" in cli(*args, "-f", "md")
    assert "Müller" in cli(*args, "-f", "text")
    for fmt in ["hocr", "alto"]:
        xml = cli(*args, "-f", fmt)
        root = ET.fromstring(xml)
        ids = [el.get("ID") or el.get("id") for el in root.iter() if "ID" in el.attrib or "id" in el.attrib]
        assert len(ids) == len(set(ids))
        if fmt == "alto":
            assert [el.get("CONTENT") for el in root.findall(".//{*}String")] == [name, name]
            dest.write_text(xml)
            validate("alto", dest)
        else:
            assert [el.text for el in root.findall(".//{*}span[@class='ocrx_word']")] == [name, name]
    cli(*args, "-f", "pagexml", "-o", folder / "page-{page}.xml")
    for i in (1, 2):
        xml = folder / f"page-{i}.xml"
        validate("page", xml)
        assert "Müller" in ET.parse(xml).find(".//{*}Unicode").text
