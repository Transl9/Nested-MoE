"""Read and stream safetensors on CPU. No pickle, imports or inference on source files."""

import hashlib
import json
import math
import struct
from pathlib import Path

CHUNK = 8 << 20
INDEX = "model.safetensors.index.json"
WIDTHS = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for data in iter(lambda: source.read(CHUNK), b""):
            h.update(data)
    return h.hexdigest()


def unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"Duplicate JSON key {k!r}.")
        result[k] = v
    return result


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def validate_header(header, names, payload_size):
    if header.keys() != names:
        raise ValueError("The index and safetensors header disagree.")
    cursor = 0
    for name, value in sorted(header.items(), key=lambda p: p[1]["data_offsets"][0]):
        shape, dtype = value["shape"], value["dtype"]
        if (
            dtype not in WIDTHS
            or not isinstance(shape, list)
            or any(type(x) is not int or x < 0 for x in shape)
        ):
            raise ValueError(f"Unsupported dtype or shape for {name}.")
        end = cursor + math.prod(shape) * WIDTHS[dtype]
        offsets = value["data_offsets"]
        if offsets != [cursor, end] or not all(type(x) is int for x in offsets):
            raise ValueError(f"Non-contiguous or invalid offsets for {name}.")
        cursor = end
    if cursor != payload_size:
        raise ValueError("File length differs from the tensor payload.")


def read_header(path, names):
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated header for {path.name}.")
        size = struct.unpack("<Q", prefix)[0]
        if not 2 <= size <= 100_000_000:
            raise ValueError(f"Invalid header length for {path.name}.")
        raw = f.read(size)
        if len(raw) != size:
            raise ValueError("Short read in safetensors header.")
    header = json.loads(raw, object_pairs_hook=unique)
    header.pop("__metadata__", None)
    base = 8 + size
    validate_header(header, names, path.stat().st_size - base)
    return header, base


def stream_shard(source, base, dest, header, spans):
    """Stream selected ranges in physical order and hash the file as it is written."""
    h = hashlib.sha256()
    raw = json.dumps(
        {"__metadata__": {"format": "pt"}, **header}, separators=(",", ":")
    ).encode()
    raw += b" " * (-len(raw) % 8)
    prefix = struct.pack("<Q", len(raw)) + raw
    with source.open("rb") as f, dest.open("xb") as g:
        g.write(prefix)
        h.update(prefix)
        for a, b in spans:
            f.seek(base + a)
            remaining = b - a
            while remaining:
                data = f.read(min(remaining, CHUNK))
                if not data:
                    raise ValueError(f"Short read from {source.name}.")
                g.write(data)
                h.update(data)
                remaining -= len(data)
    if read_header(dest, set(header))[0] != header:
        raise ValueError(f"Written header mismatch for {dest.name}.")
    return h.hexdigest()
