"""Compare Kraken and zig-ocr activations using identical prepared inputs."""
import argparse
from pathlib import Path
import struct
import subprocess

import numpy as np
import torch
from kraken.tasks import RecognitionTaskModel


def read_tensor(stream):
    shape = struct.unpack("<4I", stream.read(16))
    size = int(np.prod(shape)) * 4
    data = stream.read(size)
    if len(data) != size:
        raise EOFError(f"Truncated tensor {shape}")
    return torch.from_numpy(np.frombuffer(data, dtype="=f4").copy().reshape(shape))


def errors(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError(f"Zig {actual.shape} vs Kraken {expected.shape}")
    diff = (actual - expected).abs()
    if not torch.isfinite(diff).all():
        raise ValueError("Non-finite activation")
    return f"{diff.max():.3e} {diff.square().mean().sqrt():.3e}"


@torch.inference_mode()
def compare(probe, model, image, layers):
    print(image)
    print(f"{'layer':20s} local_max local_rms total_max total_rms")
    with subprocess.Popen([probe, model, image], stdout=subprocess.PIPE) as proc:
        try:
            zig = native = read_tensor(proc.stdout)
            for name, layer in layers.named_children():
                # Local errors compare one operation on identical data. Total
                # errors also include all differences in the preceding layers.
                local, _ = layer(zig, None)
                native, _ = layer(native, None)
                zig = read_tensor(proc.stdout)
                print(f"{name:20s} {errors(zig, local)} {errors(zig, native)}")
            if proc.stdout.read(1):
                raise ValueError("Zig produced extra layers")
        finally:
            proc.stdout.close()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, proc.args)
    changed = (zig.argmax(1) != native.argmax(1))
    print(f"Frame winners changed {changed.sum().item()}/{changed.numel()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    net = RecognitionTaskModel.load_model(str(args.model)).net
    layers = net.nn.float().eval()
    for image in args.images:
        compare(args.probe.resolve(), args.model, image, layers)


if __name__ == "__main__":
    main()
