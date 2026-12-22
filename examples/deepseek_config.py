"""Prepare the native DeepSeek-V4.1 config for a verified physical export."""

import argparse
import json
from pathlib import Path

from nmoe.deepseek import reference_config
from nmoe.export import verify


def prepare(source, reference_dir, world_size):
    export = verify(source, fast=True)
    if export["model"] != "ds41":
        raise ValueError("Expected a DeepSeek-V4.1-Flash export.")
    if world_size < 1:
        raise ValueError("Model parallel degree must be positive.")
    data = reference_config(reference_dir, export["experts"])
    for key in (
        "n_routed_experts",
        "dspark_n_routed_experts",
        "n_heads",
        "o_groups",
        "index_n_heads",
        "vocab_size",
    ):
        if data[key] % world_size:
            raise ValueError(
                f"{key}={data[key]} cannot be evenly split across {world_size} ranks."
            )
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--model-parallel", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = prepare(args.source, args.reference_dir, args.model_parallel)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(cfg, handle, indent=2)
        handle.write("\n")
    print(
        f"Backbone {cfg['n_routed_experts']}, DSpark {cfg['dspark_n_routed_experts']}, "
        f"model parallel {args.model_parallel}."
    )


if __name__ == "__main__":
    main()
