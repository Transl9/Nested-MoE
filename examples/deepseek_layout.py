"""Measure native DeepSeek rank tensor sizes by running the pinned converter on meta tensors.

Reads the local full checkpoint's safetensors headers. Does not read tensor values, allocate
GPU memory, write a converted checkpoint or measure total inference memory.
"""

import argparse
import contextlib
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace

import torch

from nmoe.catalog import check_widths, kept_experts, tensor_bytes
from nmoe.checkpoint import INDEX, read_header, write_json
from nmoe.deepseek import REVISION, reference_config
from nmoe.export import _source
from nmoe.layout import compact, transform

CONVERTER_SHA = "035028340479145594a81d6084a8424e57363adf83c0d5983914783d95614d76"
TYPES = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "I8": torch.int8,
    "F8_E8M0": torch.float8_e8m0fnu,
    "F8_E4M3": torch.float8_e4m3fn,
}


def project(source, count):
    _, by_file, layout, _ = _source("ds41", source)
    remap = compact(kept_experts("ds41", count))
    shards = {}
    for name, keys in by_file.items():
        header, _ = read_header(source / name, keys)
        output, _, _ = transform(header, layout, remap, 384)
        if output:
            shards[name] = output
    return shards


def rank_bytes(shards, count, mp, reference_dir):
    """Run the official conversion logic with in-memory shape-only readers and writers."""
    cfg = reference_config(reference_dir, count)
    if mp <= 0 or any(
        cfg[n] % mp
        for n in (
            "dspark_n_routed_experts",
            "n_routed_experts",
            "o_groups",
            "n_heads",
            "index_n_heads",
            "vocab_size",
        )
    ):
        raise ValueError(
            f"Incompatible tensor-parallel degree {mp} for {count} backbone experts."
        )
    path = reference_dir / "convert.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != CONVERTER_SHA:
        raise ValueError(f"Use DeepSeek-V4.1-Flash converter at {REVISION}.")
    mod = ModuleType("_nmoe_deepseek_convert")
    # Execute only the reviewed, hash-verified upstream bytes. No sibling imports.
    exec(compile(source, str(path), "exec"), mod.__dict__)  # noqa: S102
    total = sum(
        h["data_offsets"][1] - h["data_offsets"][0]
        for items in shards.values()
        for h in items.values()
    )
    if total != tensor_bytes("ds41", count):
        raise ValueError("Header payload differs from the DeepSeek-V4.1-Flash release.")
    sizes = []

    @contextlib.contextmanager
    def open_shapes(file_path, *, framework, device):
        items = shards[Path(file_path).name]

        def value(k):
            return torch.empty(items[k]["shape"], dtype=TYPES[items[k]["dtype"]], device="meta")

        yield SimpleNamespace(keys=items.keys, get_tensor=value)

    def collect(state, path):
        if not all(t.is_meta for t in state.values()):
            raise RuntimeError("Expected meta tensors only.")
        if Path(path).name != f"model{len(sizes)}-mp{mp}.safetensors":
            raise RuntimeError("Unexpected rank order.")
        sizes.append(sum(t.nbytes for t in state.values()))

    mod.safe_open = open_shapes
    mod.save_file = collect
    mod.glob = lambda pattern: sorted(shards)
    mod.tqdm = lambda x: x
    mod.trange = range
    thread_count = torch.get_num_threads()
    try:
        with TemporaryDirectory() as work, contextlib.redirect_stdout(sys.stderr):
            index = {k: name for name, values in shards.items() for k in values}
            write_json(Path(work) / INDEX, {"weight_map": index})
            mod.main(work, str(Path(work) / "out"), mp, "fp4", work)
    finally:
        torch.set_num_threads(thread_count)
    if len(sizes) != mp:
        raise RuntimeError("Missing model-parallel rank.")
    return {
        "experts": count,
        "model_parallel": mp,
        "payload_bytes": total,
        "rank_tensor_bytes": sizes,
        "max_gib": max(sizes) / 2**30,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Full recovered DeepSeek-V4.1-Flash checkpoint",
    )
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--experts", type=int, nargs="+", default=[384, 192])
    parser.add_argument("--model-parallel", type=int, nargs="+", default=[8, 4])
    args = parser.parse_args()
    out = []
    for count in check_widths("ds41", args.experts):
        shards = project(args.source, count)
        for mp in args.model_parallel:
            out.append(rank_bytes(shards, count, mp, args.reference_dir))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
