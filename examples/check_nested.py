"""Trace every retained byte interval back to a full checkpoint using only headers.

Check the direct export plan against successively shorter prefixes. No tensor
data is read or written. Use 'nmoe verify' separately to check weight bytes.
"""

import argparse
import json
from pathlib import Path

from nmoe.arguments import add_model
from nmoe.catalog import MODELS, check_widths, kept_experts, model_id, tensor_bytes
from nmoe.checkpoint import INDEX, read_header, read_json
from nmoe.hub import verify_source
from nmoe.layout import compact, group_shards, routed_layout, transform


def original_ranges(parent, child):
    """Translate ordered slices of an exported shard into ranges in the original shard."""
    source = iter(parent)
    stop = 0
    result = []
    previous = 0
    for a, b in child:
        if not previous <= a < b:
            raise ValueError("Unordered or empty child range.")
        previous = b
        while a < b:
            if a >= stop:
                start, end = next(source, (0, 0))
                if start >= end:
                    raise ValueError("Child extends past its parent.")
                shift = start - stop
                stop += end - start
                if a >= stop:
                    continue
            pos = min(b, stop)
            lo, hi = a + shift, pos + shift
            if result and result[-1][1] == lo:
                result[-1] = (result[-1][0], hi)
            else:
                result.append((lo, hi))
            a = pos
    return result


def check(model, headers, counts):
    spec = MODELS[model]
    widths = check_widths(model, counts)
    if widths != sorted(widths, reverse=True):
        raise ValueError("List counts in decreasing order.")
    maximum = spec["experts"]
    names = set().union(*(h.keys() for h in headers.values()))
    routed = routed_layout(model, names, maximum)
    previous = None
    parent, parent_ids, parent_routed = {}, [], {}
    for count in widths:
        selection = kept_experts(model, count)
        direct = compact(selection)
        if previous is not None:
            slots = compact(parent_ids)
            via_parent = compact(
                [row[expert] for expert in chosen]
                for row, chosen in zip(slots, selection, strict=True)
            )
        reduced = {}
        retained = set()
        size = 0
        for shard, initial in headers.items():
            head, spans, nbytes = transform(initial, routed, direct, maximum)
            if previous is not None:
                prior, locations = parent.get(shard, ({}, []))
                nested, slices, amount = transform(prior, parent_routed, via_parent, previous)
                if (
                    list(head.items()) != list(nested.items())
                    or nbytes != amount
                    or original_ranges(locations, slices) != spans
                ):
                    raise ValueError(
                        f"Mismatch for {model_id(model)} at {previous} → {count} in {shard}."
                    )
            if head:
                reduced[shard] = head, spans
                if retained.intersection(head):
                    raise ValueError("A tensor occurs in more than one shard.")
                retained.update(head)
                size += nbytes
        if size != tensor_bytes(model, count):
            raise ValueError(f"Unexpected payload at {count} experts.")
        parent_routed = routed_layout(model, retained, count)
        parent_ids, previous, parent = selection, count, reduced
    return {
        "model": model_id(model),
        "first": widths[0],
        "last": widths[-1],
        "layouts": len(widths),
        "equal_source_range_plans": len(widths) - 1,
        "hashed_weights": False,
    }


def inspect(model, source, counts=None):
    spec = MODELS[model]
    if counts is None:
        counts = range(spec["experts"], min(spec["widths"]) - 1, -1)
    if len(counts) < 2:
        raise ValueError("Provide at least two widths to compare.")
    verify_source(model, source, fast=True)
    groups = group_shards(read_json(source / INDEX)["weight_map"])
    headers = {name: read_header(source / name, keys)[0] for name, keys in groups.items()}
    return check(model, headers, counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    add_model(cli)
    cli.add_argument("--source", required=True, type=Path, help="A full Nested-MoE checkpoint")
    cli.add_argument(
        "--experts", type=int, nargs="+", help="Descending counts. Default checks every count."
    )
    args = cli.parse_args()
    print(json.dumps(inspect(args.model, args.source.expanduser(), args.experts), indent=2))
