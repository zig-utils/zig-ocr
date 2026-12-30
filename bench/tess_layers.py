"""Compare a native Tesseract Series trace with zig-ocr, starting at max-pool."""
import argparse
import io
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np


def tensors(stream, native=False):
    while header := stream.read(16):
        n, c, h, w = struct.unpack("<4I", header)
        if not c or not h or not w or n != (h * w if native else 1):
            raise ValueError(f"Expected one line, got {n} {c} {h} {w}")
        buf = stream.read(c * h * w * 4)
        if len(buf) != c * h * w * 4:
            raise EOFError("Incomplete layer")
        values = np.frombuffer(buf, dtype="=f4")
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite activation")
        if native:
            yield values.reshape(1, h, w, c).transpose(0, 3, 1, 2)
        else:
            yield values.reshape(1, c, h, w)


def read_trace(args, trace):
    with trace.open("rb") as stream:
        layers = list(tensors(stream, native=True))
    if not layers or len(layers) % args.layers:
        raise ValueError(f"{trace}: incomplete native pass")
    return layers


def passes(args, trace, path):
    layers = read_trace(args, trace)
    for offset in range(0, len(layers), args.layers):
        name = f"{trace.name}#{offset // args.layers}"
        yield compare(args, name, path, layers[offset + args.pool:offset + args.layers])


def compare(args, name, path, expected):
    pool = expected[0]
    path.write_bytes(struct.pack("<4I", *pool.shape) + pool.tobytes())
    command = [args.probe.resolve(), args.model, path, str(args.start)]
    if args.int8:
        command.append("--int8")
    actual = list(tensors(io.BytesIO(subprocess.check_output(command))))
    if [a.shape for a in actual] != [e.shape for e in expected]:
        raise ValueError(f"{name}: mismatched layer counts or shapes")
    np.testing.assert_array_equal(actual[0], pool)

    # zig-ocr swaps the null class with zero at load and emits raw logits.
    logits = actual[-1]
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    actual[-1] = prob / prob.sum(axis=1, keepdims=True)
    expected[-1] = probabilities(expected[-1], args.blank)

    differences = [a - e for a, e in zip(actual[1:], expected[1:], strict=True)]
    errors = [float(np.sqrt(np.mean(d * d, dtype=np.float64))) for d in differences]
    changed = actual[-1].argmax(1) != expected[-1].argmax(1)
    print(name, *(f"{v:.4g}" for v in errors), f"{changed.sum()}/{changed.size}")
    return errors, changed.sum(), changed.size


def probabilities(native, blank):
    if blank >= native.shape[1] or not np.allclose(native.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Expected native softmax probabilities and a valid blank class")
    prob = native.copy()
    prob[:, [0, blank]] = prob[:, [blank, 0]]
    return prob


def compare_inputs(args, trace, path):
    # Later passes may use different polarity. Compare the original image
    # exactly once, without selecting a pass based on the output.
    expected = read_trace(args, trace)[:args.layers]
    if trace.suffix != ".bin":
        raise ValueError(f"{trace}: expected <image filename>.bin")
    source = expected[0]
    image = args.images / trace.stem
    command = [args.probe.resolve(), args.model]
    flags = ["--int8"] if args.int8 else []
    raw = list(tensors(io.BytesIO(subprocess.check_output(command + [image] + flags))))
    path.write_bytes(struct.pack("<4I", *source.shape) + source.tobytes())
    replay = list(tensors(io.BytesIO(subprocess.check_output(command + [path, "0"] + flags))))
    np.testing.assert_array_equal(replay[0], source)
    if raw[0].shape != source.shape:
        raise ValueError(f"{image}: input shapes differ {raw[0].shape} vs {source.shape}")

    def rms(a, b):
        if a.shape != b.shape:
            raise ValueError(f"{image}: layer shapes differ {a.shape} vs {b.shape}")
        return float(np.sqrt(np.mean(np.square(a - b, dtype=np.float64))))

    prob = probabilities(expected[-1], args.blank)
    winners = prob.argmax(1)
    errors = [rms(raw[0], source)]
    changes = []
    for observed in (raw, replay):
        errors.append(rms(observed[args.start], expected[args.pool]))
        if observed[-1].shape != prob.shape:
            raise ValueError(f"{image}: classifier shapes differ")
        changes.append(int(np.count_nonzero(observed[-1].argmax(1) != winners)))
    print(image.name, *(f"{e:.5g}" for e in errors), *changes, winners.size)
    return errors, changes, winners.size


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("probe", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("traces", type=Path, nargs="+")
    p.add_argument("--layers", type=int, required=True, help="native records per pass")
    p.add_argument("--pool", type=int, required=True, help="native max-pool trace index")
    p.add_argument("--start", type=int, required=True, help="first Zig layer after pooling")
    p.add_argument("--blank", type=int, required=True, help="native null class")
    p.add_argument("--int8", action="store_true")
    p.add_argument("--images", type=Path, help="compare first passes from image files named by stripping .bin")
    args = p.parse_args()
    if min(args.pool, args.start, args.blank) < 0:
        p.error("indices must be nonnegative")
    if args.layers < args.pool + 2:
        p.error("expected classifier after pooling")
    with tempfile.TemporaryDirectory() as folder:
        if args.images:
            print("image input_rms pool_rms replay_pool_rms changed replay_changed frames")
            runs = [compare_inputs(args, t, Path(folder) / "input.bin") for t in args.traces]
            errors, changes, frames = zip(*runs)
            print("Mean RMS", *(f"{v:.5g}" for v in np.mean(errors, axis=0)))
            print("Frame winners changed (image, replay, total)", *np.sum(changes, axis=0), sum(frames))
            return
        rows = [row for t in args.traces for row in passes(args, t, Path(folder) / "pool.bin")]
    errors, changed, frames = zip(*rows)
    print("Mean RMS", *(f"{v:.4g}" for v in np.mean(errors, axis=0)))
    print(f"Frame winners changed {sum(changed)}/{sum(frames)}")


if __name__ == "__main__":
    main()
