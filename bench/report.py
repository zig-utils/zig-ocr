"""Render allocator measurements and time ordered CLI batches. Run after zig build bench."""
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

baseline, cli = sys.argv[1:]
rows = [json.loads(line) for line in Path(baseline + ".pipeline.jsonl").read_text().splitlines()]
ctc = [row for row in rows if row.get("workload") == "ctc"]
widths = sorted({row["width"] for row in ctc})
frames = sorted({row["frames"] for row in ctc})
lo = min(int(math.log2(row["peak_bytes"] / 1024)) for row in ctc) - 1
hi = math.ceil(math.log2(max(row["peak_bytes"] for row in ctc) / 1024))


def ordinate(log_kib):
    return 340 - 260 * (log_kib - lo) / (hi - lo)


with open(baseline + ".beam.svg", "w") as svg:
    def emit(s):
        print(s, file=svg)

    emit('<svg xmlns="http://www.w3.org/2000/svg" width="700" height="414" viewBox="0 0 700 414">')
    emit('<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#12304b" font-size="14">')
    emit('<text x="30" y="32" font-size="21" font-weight="bold">Peak CTC heap by sequence length</text>')
    emit('<text x="30" y="55">Requested KiB, logarithmic scale</text>')
    for tick in range(lo, hi + 1, 2):
        y = ordinate(tick)
        emit(f'<path d="M 90 {y} H 530" stroke="#dce2e9"/><text x="80" y="{y+4}" text-anchor="end">{2**tick:g}</text>')
    for i, n in enumerate(frames):
        emit(f'<text x="{100 + i*210}" y="367" text-anchor="middle">{n}</text>')
    emit('<text x="310" y="395" text-anchor="middle">Frames</text>')
    for w, color in zip(widths, ("#137657", "#1e55b6", "#a43e16")):
        values = sorted((r["frames"], r["peak_bytes"]) for r in ctc if r["width"] == w)
        coords = [(100 + i * 210, ordinate(math.log2(value / 1024))) for i, (_, value) in enumerate(values)]
        points = " ".join(f"{x},{y}" for x, y in coords)
        emit(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        for x, y in coords:
            emit(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
        emit(f'<text x="535" y="{coords[-1][1]+5}" fill="{color}">Beam width {w}</text>')
    emit('</g></svg>')

# The first job has 2 million pixels. The following jobs are only 64 x 16.
with tempfile.TemporaryDirectory() as tmp, open(baseline + ".batch.jsonl", "w") as log:
    slow = Path(tmp) / "scan.pgm"
    slow.write_bytes(b"P5\n2000 1000\n255\n" + b"\xff" * 2_000_000)
    jobs = Path(tmp) / "jobs.jsonl"
    for count in (32, 2048):
        jobs.write_text(json.dumps(dict(path=str(slow))) + "\n" +
                        (json.dumps(dict(path="src/image/fixtures/bars.pgm")) + "\n") * (count - 1))
        command = [cli, "read", "-m", "src/model/fixtures/letter.safetensors", "--threads", "2", "--batch", jobs]
        start = time.monotonic_ns()
        with subprocess.Popen(command, stdout=subprocess.PIPE) as child:
            prefix = bytearray()
            while b'"raw_text"' not in prefix:
                block = child.stdout.read1(4096)
                if not block:
                    raise RuntimeError("No batch results")
                prefix.extend(block)
            first_ns = time.monotonic_ns() - start
            results = json.loads(prefix + child.stdout.read())["results"]
            assert child.wait() == 0
            assert all(row["ok"] for row in results) and [r["index"] for r in results] == list(range(count))
        rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        print(json.dumps(dict(jobs=count, first_result_ns=first_ns, total_ns=time.monotonic_ns()-start,
                              children_max_rss_bytes=rss if sys.platform == "darwin" else rss*1024)), file=log)
