"""Reproduce the modern print checkpoint from the thermal and Antiqua stages."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


THERMAL = "a3d8510d3c5bb372a38d61301274d243c0b0f9b4df22ba7527b7c09af19e39d6"
ANTIQUA = "a8817a32711ec38f21285366e1ae73c4bbe372eba76b910c23616e867fd11d58"
OUTPUT = "43baaf580e7da8228a969e71222c5c31a1c07a5f55656d75c288ac6e943e6100"


def checkpoint(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected checkpoint {path}, expected SHA-256 {expected}")
    offset = 8 + int.from_bytes(data[:8], "little")
    header = json.loads(data[8:offset])
    metadata = json.loads(header.pop("__metadata__")["kraken_meta"])
    model, = metadata.values()
    weights = {}
    for name, spec in header.items():
        start, end = spec["data_offsets"]
        if spec["dtype"] != "F16":
            raise ValueError(f"Expected FP16 weights for {name}")
        tensor = np.frombuffer(data, dtype="<f2", count=(end - start) // 2,
                               offset=offset + start)
        weights[name] = tensor.reshape(spec["shape"])
    return data, offset, header, model["codec"], weights


def transfer(thermal, antiqua):
    _, _, _, old_codec, old = checkpoint(thermal, THERMAL)
    data, offset, header, codec, new = checkpoint(antiqua, ANTIQUA)
    # The extended output head appends labels. Never blend unrelated
    # classes, even when the two tensors have matching dimensions.
    if any(codec.get(text) != ids for text, ids in old_codec.items()):
        raise ValueError("Incompatible label IDs")
    if old.keys() != new.keys():
        raise ValueError("Incompatible layer names")

    result = bytearray(data)
    for name, src in old.items():
        dest = new[name]
        if src.shape != dest.shape:
            if not name.endswith((".lin.weight", ".lin.bias")):
                raise ValueError(f"Unexpected shape change in {name}")
            # Row zero is the CTC blank. Keep the new rows at full weight.
            dest = dest[:len(old_codec) + 1]
        if src.shape != dest.shape:
            raise ValueError(f"Incompatible dimensions for {name}")
        merged = 0.85 * src.astype(np.float32) + 0.15 * dest.astype(np.float32)
        start = offset + header[name]["data_offsets"][0]
        result[start:start + src.nbytes] = merged.astype("<f2").tobytes()
    if hashlib.sha256(result).hexdigest() != OUTPUT:
        raise ValueError("Unexpected output digest")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("thermal", type=Path)
    parser.add_argument("antiqua", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() in (args.thermal.resolve(), args.antiqua.resolve()):
        parser.error("The output path must be different from both input paths")
    args.output.write_bytes(transfer(args.thermal, args.antiqua))


if __name__ == "__main__":
    main()
