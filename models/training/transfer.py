"""Reproduce the modern print checkpoint from the thermal and Antiqua stages."""

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

import numpy as np


THERMAL = "a3d8510d3c5bb372a38d61301274d243c0b0f9b4df22ba7527b7c09af19e39d6"
ANTIQUA = "a8817a32711ec38f21285366e1ae73c4bbe372eba76b910c23616e867fd11d58"
BLENDED = "43baaf580e7da8228a969e71222c5c31a1c07a5f55656d75c288ac6e943e6100"
OUTPUT = "2a93c0c788d20a507cd0f20daaef4c4f90a2fe00726a4f7ae015c288a137ed3f"


def checkpoint(data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected checkpoint, expected SHA-256 {expected}")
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
    return combine(result, antiqua)


def combine_recurrent(print_weights, greek_weights, shared_input):
    """Place two LSTMs beside each other within each of the four gates."""
    units = print_weights.shape[0] // 4
    if print_weights.ndim == 1 or shared_input:
        # Biases and input matrices from the shared layer gain only rows.
        shape = (4, units, *print_weights.shape[1:])
        joined = np.concatenate([print_weights.reshape(shape), greek_weights.reshape(shape)], axis=1)
        return joined.reshape(-1, *print_weights.shape[1:])

    # Each recurrent matrix consumes only its own direction. The next
    # input matrix consumes both directions in forward, reverse order.
    directions = print_weights.shape[1] // units
    joined = np.zeros((4, 2, units, directions, 2, units), dtype="<f2")
    for index, matrix in enumerate((print_weights, greek_weights)):
        joined[:, index, :, :, index, :] = matrix.reshape(4, units, directions, units)
    return joined.reshape(8 * units, -1)


def combine_output(print_weights, greek_weights, greek_rows):
    """Keep a single CTC classification layer with a shared blank."""
    if print_weights.ndim == 1:
        bias = print_weights.copy()
        bias[greek_rows] = greek_weights[greek_rows]
        return bias

    # Columns are ordered by direction, then by feature group.
    rows = print_weights.shape[0]
    latin = print_weights.reshape(rows, 2, -1) * (~greek_rows)[:, None, None]
    greek = greek_weights.reshape(rows, 2, -1) * greek_rows[:, None, None]
    joined = np.stack([latin, greek], axis=2)
    return joined.reshape(rows, -1)


def combine(blended, antiqua):
    data, offset, header, codec, common = checkpoint(blended, BLENDED)
    _, _, _, extended, greek = checkpoint(antiqua, ANTIQUA)
    if codec != extended or common.keys() != greek.keys():
        raise ValueError("Mismatched model structure")
    greek_rows = np.zeros(len(codec) + 1, dtype=bool)
    for text, (index,) in codec.items():
        if "GREEK" in unicodedata.name(text, "") or unicodedata.combining(text):
            greek_rows[index] = True

    full_header = json.loads(data[8:offset])
    metadata = full_header["__metadata__"]
    model = json.loads(metadata["kraken_meta"])
    spec, = model.values()
    for layer in ("L_14", "L_16"):
        prefix = "Lbx{" + layer + "}"
        spec["vgsl"] = spec["vgsl"].replace(prefix + "200", prefix + "400")
    metadata["kraken_meta"] = json.dumps(model, ensure_ascii=False, separators=(",", ":"))

    tensors = bytearray()
    for name, tensor in common.items():
        other = greek[name]
        if tensor.shape != other.shape:
            raise ValueError(f"Unexpected dimensions for {name}")
        if ".L_14." in name or ".L_16." in name:
            shared = ".L_14." in name and "weight_ih" in name
            tensor = combine_recurrent(tensor, other, shared)
        elif ".O_18.lin." in name:
            tensor = combine_output(tensor, other, greek_rows)
        start = len(tensors)
        tensors.extend(tensor.tobytes())
        header[name]["shape"] = list(tensor.shape)
        header[name]["data_offsets"] = [start, len(tensors)]

    full_header.update(header)
    encoded = json.dumps(full_header, ensure_ascii=False, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    result = len(encoded).to_bytes(8, "little") + encoded + tensors
    if hashlib.sha256(result).hexdigest() != OUTPUT:
        raise ValueError("Unexpected combined checkpoint digest")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("thermal", type=Path)
    parser.add_argument("antiqua", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() in (args.thermal.resolve(), args.antiqua.resolve()):
        parser.error("The output path must be different from both input paths")
    args.output.write_bytes(transfer(args.thermal.read_bytes(), args.antiqua.read_bytes()))


if __name__ == "__main__":
    main()
