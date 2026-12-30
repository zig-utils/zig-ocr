"""Exercise the built binary, including schema validation with pinned upstream XSDs."""
import csv
import hashlib
import io
import json
from itertools import product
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


def sequence_models(folder, *, core_mapping=None, normalization="NFC"):
    # Black, grey and white emit class 1, class 2 and CTC blank respectively.
    # The same head is serialized in each format's native input scale and row order.
    mapping = {"ch": [1, 2], "x": [1, 1], " ": [3]}
    spec = "[1,1,0,1 O{head}1c4]"
    codec = json.dumps({"c2l": mapping})
    weights = struct.pack("<4f", 0, 48, 24, 0)
    biases = struct.pack("<4f", 0, -24, -6, -12)
    meta = {"__metadata__": {"vgsl": spec, "codec": codec},
            "nn.head.lin.weight": dict(dtype="F32", shape=[4, 1], data_offsets=[0, 16]),
            "nn.head.lin.bias": dict(dtype="F32", shape=[4], data_offsets=[16, 32])}
    header = json.dumps(meta).encode()
    header += b" " * (-len(header) % 8)
    safe = folder / "sequence.safetensors"
    safe.write_bytes(struct.pack("<Q", len(header)) + header + weights + biases)

    def varint(n):
        return bytes([n]) if n < 128 else bytes([128 | (n & 127)]) + varint(n >> 7)

    def field(tag, payload):
        return varint(tag * 8 + 2) + varint(len(payload)) + payload

    core_spec = "[1,1,0,1 Cr{ink}1,1,1 S{flatten}1(1x0)1,3 O{head}1c4]"
    core_meta = {"vgsl": core_spec, "codec": json.dumps(core_mapping or mapping),
                 "kraken_meta": json.dumps({"hyper_params": {"normalization": normalization}})}
    metadata = b"".join(field(100, field(1, key.encode()) + field(2, val.encode()))
                        for key, val in core_meta.items())
    conv = field(90, field(1, struct.pack("<f", 1))) + field(91, field(1, struct.pack("<f", 0)))
    layers = field(1, field(1, b"ink_conv") + field(100, conv))
    layers += field(1, field(1, b"flatten") + field(500, field(10, b"reshape")))
    linear = field(20, field(1, weights)) + field(21, field(1, biases))
    layers += field(1, field(1, b"head_lin") + field(140, linear))
    core = folder / "sequence.mlmodel"
    core.write_bytes(b"\x08\x01" + field(2, field(100, metadata)) + field(500, layers))

    tess = folder / "sequence.traineddata"
    write_tesseract(tess, [(0, -12), (-24, 0), (-12, 6), (0, 0)], {"ch": [1, 2], "x": [1, 1]})
    return mapping, (safe, core, tess)


def write_tesseract(path, rows, tokens, *, integer=False, double=True):
    # A one-pixel-high signed grayscale classifier. Class zero is space,
    # the final row is blank, and other tokens can span multiple classes.
    def network(kind, outputs):
        return struct.pack("<BBBiiiiI", kind, 0, 0, 0, 1, outputs, 0, 0)

    classes = len(rows)
    lstm = network(9, classes) + struct.pack("<I", 2) + network(1, 1) + struct.pack("<5i", 1, 1, 0, 1, 0)
    lstm += network(22, classes)
    # kDoubleFlag governs both floating point weights and integer row scales.
    mode = (0x80 if double else 0) | int(integer)
    precision = "d" if double else "f"
    if integer:
        lstm += struct.pack("<BIIB", mode, classes, 2, 0)
        lstm += b"".join(struct.pack("<bb", *row) for row in rows)
        # Legacy float scales already account for signed byte inputs.
        scale = 1.0 if double else 1.0 / 127
        lstm += struct.pack("<I", classes) + struct.pack("<" + precision, scale) * classes
    else:
        lstm += struct.pack("<BII" + precision, mode, classes, 2, 0)
        lstm += b"".join(struct.pack("<2" + precision, *row) for row in rows)
    spec = f"[1,1,0,1 O1c{classes}]".encode()
    lstm += struct.pack("<I", len(spec)) + spec + struct.pack("<4i", 0, 0, 0, classes - 1)
    unicharset = f"{len(tokens) + 1}\nNULL 0\n".encode()
    unicharset += b"".join(f"{token} 1\n".encode() for token in tokens)
    recoder = struct.pack("<I", len(tokens) + 1)
    for ids in ([0], *tokens.values()):
        recoder += struct.pack("<BI" + "i" * len(ids), 1, len(ids), *ids)
    offsets = [-1] * 24
    payload = b""
    for index, data in [(17, lstm), (21, unicharset), (22, recoder), (23, b"5.5.0")]:
        offsets[index] = 196 + len(payload)
        payload += data
    path.write_bytes(struct.pack("<i24q", 24, *offsets) + payload)


def check_kraken_corpora(folder):
    # Verify the training design without installing fonts or rendering on CI.
    data = folder / "corpora"
    data.mkdir()
    subprocess.run([sys.executable, Path("models/training/generate.py").resolve()],
                   cwd=data, check=True)
    labels, runs, pairs = set(), set(), set()
    for table in data.glob("*.tsv"):
        for row in table.read_text(encoding="utf-8").splitlines():
            name, face, _, text = row.split("\t")
            assert text not in labels, (name, text)
            labels.add(text)
            words = text.replace(".", "").split()
            if name.startswith("contexts-train-"):
                runs.add((face, "first", words[0]))
                runs.add((face, "last", words[-1]))
                runs.update((face, "middle", word) for word in words[1:-1])
            if name.startswith("neighbors-train-"):
                pairs.update((face, a, b) for a, b in zip(words, words[1:]))

    letters = "ܐܕܗܘܝܟܠܡܢܣܦܪܬ"
    fonts = ("EstrangeloEdessa", "EstrangeloTalada", "NotoSansSyriac-Regular")
    for face, letter, n in product(fonts, letters, range(1, 4)):
        for position in ("first", "middle", "last"):
            assert (face, position, letter * n) in runs, (face, position, letter, n)
    missing = set(product(fonts, letters, letters)) - pairs
    assert not missing, missing


def check_kraken_transcriptions():
    fixtures = Path("tests/fixtures/kraken")
    cases = [(fixtures / name, "modern-print")
             for name in ("text", "date", "digits", "greeting", "letters-test-0")]
    # Held-out bilevel and grayscale samples include a decimal, punctuation,
    # and a slash absent from the first-stage classifier.
    cases.extend((fixtures / f"scans-test-{i}", "modern-print") for i in (4, 16, 27, 41, 49))
    # Every newly trained field symbol must survive both greedy and beam decoding.
    cases.extend((fixtures / f"documents-test-{i}", "modern-print")
                 for i in (0, 4, 9, 14, 29, 36, 44, 48))
    # Monospaced fields cover letter/digit confusion, decimal marks,
    # deliberate spaces and uninterrupted digit sequences.
    cases.extend((fixtures / f"thermal-test-{i}", "modern-print")
                 for i in (24, 40, 65, 110, 163))
    # The modern print checkpoint must distinguish Greek from Latin
    # lookalikes and retain repeated phi across the CTC blank.
    cases.append((fixtures / "antiqua-test-97", "modern-print"))
    # Polytonic marks, beta and zeta exercise the extended NFD alphabet
    # and the final sample switches from Greek to Latin within one line.
    cases.extend((fixtures / f"antiqua-test-{i}", "antiqua") for i in (14, 17, 23, 71))
    # The tiny final dot on book-test-36 and the repeated letters on
    # clusters-test-112 exercise reductions at different scales.
    cases.extend((fixtures / name, "estrangela") for name in (
        "book-test-0", "book-test-36", "book-test-85",
        "clusters-test-112", "clusters-test-125",
        "faces-short-test-5", "faces-short-test-69", "faces-short-test-128",
        "contexts-original-23", "contexts-test-23", "contexts-test-24",
    ))

    # The scanned line is supplied by an optional local Kraken checkout.
    if resources := os.environ.get("KRAKEN_TEST_RESOURCES"):
        cases.append((Path(resources) / "000236", "estrangela"))

    for stem, checkpoint in cases:
        expected = stem.with_suffix(".gt.txt").read_text(encoding="utf-8")
        path = Path("models") / (checkpoint + ".safetensors")
        for width in ("1", "5"):
            doc = json.loads(cli("read", stem.with_suffix(".png"), "-m", path,
                                 "--mode", "line", "--beam-width", width))
            reading, = doc["lines"]
            assert doc["raw_text"] == doc["text"] == expected, (stem, width, doc)
            assert reading["raw_text"] == reading["text"] == expected, (stem, width, reading)


def check_sideways_sequences(folder):
    # Each 6x6 block becomes one sample. The reverse order leaves an
    # unmatched class at either end, despite equal per-class confidence.
    _, models = sequence_models(folder)
    strip = folder / "sideways.pgm"
    samples = [255, 0, 128, 255] * 5
    for order in (samples, samples[::-1]):
        strip.write_bytes(b"P5\n6 120\n255\n" + b"".join(bytes([v]) * 36 for v in order))
        for checkpoint in models:
            doc = json.loads(cli("read", strip, "-m", checkpoint, "--mode", "line",
                                 "--beam-width", "1"))
            assert doc["raw_text"] == "ch" * 5, (checkpoint, doc)
            word, = doc["lines"][0]["words"]
            assert [word[k] for k in ("left", "top", "width", "height")] == [0, 6, 6, 108], word


def check_uniform_lines(folder):
    line = folder / "uniform.pgm"
    for level in (0, 128, 255):
        line.write_bytes(b"P5\n10 36\n255\n" + bytes([level]) * 360)
        for checkpoint in ("models/modern-print.safetensors", "src/model/fixtures/letter.traineddata"):
            doc = json.loads(cli("read", line, "-m", checkpoint, "--mode", "line"))
            reading, = doc["lines"]
            assert doc["raw_text"] == doc["text"] == reading["raw_text"] == ""
            assert reading["confidence"] == 0 and not reading["words"]


def check_line_boundaries(folder):
    # Every synthetic white column scores as punctuation. Any added border
    # therefore changes the CTC path. A real final mark has a weak but
    # winning score, so trimming uncertain punctuation would fail too.
    base = folder / "edges.traineddata"
    converted = folder / "edges.safetensors"
    line = folder / "edges.pgm"
    rows = [(0, -12), (-36, 0), (-24, 6), (12, -6), (0, 0)]
    glyph = bytes([0] * 4 + [128] * 4)
    # Include both black and white samples for the adaptive contrast estimate.
    body = glyph + bytes([255] * 2) + glyph
    for mark in ("、", "，", "."):
        write_tesseract(base, rows, {"中": [1, 2], mark: [3]})
        cli("models", "convert", base, converted)
        weak = bytes([195])
        text = "中" + mark + "中"
        for pixels, expected in [(body, text), (body + weak, text + mark), (weak + body, mark + text)]:
            line.write_bytes(f"P5\n{len(pixels)} 1\n255\n".encode() + pixels)
            for model_path in (base, converted):
                for beam in ("1", "5"):
                    doc = json.loads(cli("read", line, "-m", model_path, "--beam-width", beam))
                    reading, = doc["lines"]
                    word, = reading["words"]
                    assert doc["text"] == doc["raw_text"] == expected, doc
                    assert reading["text"] == reading["raw_text"] == word["text"] == expected, doc
                    assert (word["left"], word["width"]) == (0, len(pixels)), word
                    assert word["conf"] == reading["confidence"]
                    if expected != text:
                        assert word["conf"] < 90, word


def check_faded_line(folder):
    # Both gray levels exceed the old midpoint. Only the ink should emit.
    line = folder / "faded.pgm"
    line.write_bytes(b"P5\n6 1\n255\n" + bytes([200, 200, 160, 160, 200, 200]))
    tensors = {}
    for integer, double in product((True, False), repeat=2):
        base = folder / "faded.traineddata"
        safe = folder / "faded.safetensors"
        write_tesseract(base, [(0, -12), (-12, 0), (12, 0)], {"a": [1]},
                        integer=integer, double=double)
        cli("models", "convert", base, safe)
        with safe.open("rb") as stream:
            size, = struct.unpack("<Q", stream.read(8))
            metadata = json.loads(stream.read(size))["__metadata__"]
            # The same classification alone would not detect a scale error.
            payload = stream.read()
            assert payload and tensors.setdefault(integer, payload) == payload
        assert next(iter(json.loads(metadata["kraken_meta"]).values()))["tesseract_int_input"] is integer
        for model_path in (base, safe):
            doc = json.loads(cli("read", line, "-m", model_path))
            assert doc["text"] == doc["raw_text"] == "a", doc
            word, = doc["lines"][0]["words"]
            assert (word["left"], word["width"]) == (2, 2), word


def read_mapping(path):
    with path.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        metadata = json.loads(f.read(size))["__metadata__"]
    codec = next(iter(json.loads(metadata["kraken_meta"]).values()))["codec"]
    if codec.get("tesseract_recoder") is True:
        return codec["c2l"]
    assert all(isinstance(ids, list) for ids in codec.values()), codec
    return codec


def check_sequences(folder):
    mapping, models = sequence_models(folder)
    line = folder / "sequence.pgm"
    line.write_bytes(b"P5\n12 1\n255\n" + bytes([255, 0, 0, 128, 128, 255, 0, 0, 255, 0, 0, 255]))
    line.with_suffix(".gt.txt").write_text("chx")
    manifest = folder / "sequence.lst"
    manifest.write_text(str(line) + "\n")
    for base in models:
        converted = folder / "converted.safetensors"
        for dtype in ("--fp32", "--fp16", "--int8"):
            cli("models", "convert", base, converted, dtype)
            assert read_mapping(converted) == mapping
            if dtype == "--fp32":
                initial = converted.read_bytes()[-32:]  # Four weights and four biases.
            for beam in ("1", "4"):
                for path in (base, converted):
                    doc = json.loads(cli("read", line, "-m", path, "--beam-width", beam))
                    assert doc["text"] == "chx", (path, doc)
                    word, = doc["lines"][0]["words"]
                    assert (word["text"], word["left"], word["width"]) == ("chx", 1, 10), word
        for mode in ("union", "both"):
            cli("train", "-t", manifest, "--base", base, "--resize", mode, "--epochs", "1",
                "--warmup", "0", "--schedule", "constant", "--lrate", "0.0001", "-o", folder / "seq")
            saved = folder / "seq_best.safetensors"
            assert read_mapping(saved) == (mapping if mode == "union" else {"ch": [1, 2], "x": [1, 1]})
            if mode == "union":
                assert saved.read_bytes()[-32:] != initial
            assert json.loads(cli("read", line, "-m", saved))["text"] == "chx"
            saved.unlink()


def check_training_normalization(folder):
    # The same two trained rows spell a decomposed accent in both models.
    # Neither fine-tuning nor conversion should create a new row for é.
    mapping = {"e": [1], "\u0301": [2], " ": [3]}
    line = folder / "accent.pgm"
    line.write_bytes(b"P5\n6 1\n255\n" + bytes([255, 0, 0, 128, 128, 255]))
    manifest = folder / "accent.lst"
    manifest.write_text(str(line) + "\n")
    for form, transcript in [("NFD", "é"), (None, "e\u0301")]:
        line.with_suffix(".gt.txt").write_text(transcript, encoding="utf-8")
        _, (_, core, _) = sequence_models(folder, core_mapping=mapping, normalization=form)
        safe = folder / "accent.safetensors"
        cli("models", "convert", core, safe)
        for base in (core, safe):
            cli("train", "-t", manifest, "--base", base, "--epochs", "1", "-o", folder / "accent")
            saved = folder / "accent_best.safetensors"
            assert read_mapping(saved) == mapping
            assert json.loads(cli("read", line, "-m", saved))["text"] == "é"
            saved.unlink()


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
    check_sequences(folder)
    check_training_normalization(folder)
    check_kraken_corpora(folder)
    check_kraken_transcriptions()
    check_uniform_lines(folder)
    check_sideways_sequences(folder)
    check_line_boundaries(folder)
    check_faded_line(folder)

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
    # A second filename and a different PGM header still give identical model input.
    held = folder / "validation.lst"
    held.write_text("source.files/alternate.pgm\n")
    other = corpus / "alternate.pgm"
    (corpus / "alternate.gt.txt").write_text("a")
    raster = Path(img).read_bytes().replace(b"P5\n", b"P5 \n", 1)
    other.write_bytes(raster)
    paired = [*training, "-e", held, "-o", folder / "paired"]
    cli(*paired, ok=False)
    assert not (folder / "paired_best.safetensors").exists()
    other.write_bytes(raster[:-1] + bytes([raster[-1] ^ 1]))
    cli(*paired)
    assert (folder / "paired_best.safetensors").exists()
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
