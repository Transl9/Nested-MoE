"""Replay the Qwen4-35B-A3B ordering or form a new one from signed interaction blocks.

The callable supplied to build() receives the current retained IDs for each layer. It must
run the corresponding subnet on the same calibration set and evaluate the original full
router on its inputs. Combine independent workers by adding the six arrays in float64.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..catalog import MODELS
from . import core

LAYERS, EXPERTS, TOP_K = 40, 256, 8
BUDGETS = tuple(MODELS["q4"]["widths"])


def empty_stats():
    matrices = {
        name: np.zeros((LAYERS, EXPERTS, EXPERTS), dtype=np.float64)
        for name in ("ga", "gc", "gr")
    }
    energies = {name: np.zeros(LAYERS, dtype=np.float64) for name in ("na", "nc", "nr")}
    return {**matrices, **energies}


def accumulate(stats, blocks, roles, closure):
    """Inputs are already on the per-shard stride-4 grid, including the closure subset.

    blocks[l] contains the per-token [N, 8, 8] signed Gram matrix of gated expert
    outputs and the original [N, 8] expert IDs. The shared expert is excluded.
    """
    masks = {
        "a": np.ones(len(roles), dtype=bool),
        "c": np.asarray(closure, dtype=bool),
        "r": np.isin(roles, (2, 3)),
    }
    for layer, (gram, indices) in zip(range(LAYERS), blocks, strict=True):
        if gram.shape != (len(roles), TOP_K, TOP_K) or indices.shape != (len(roles), TOP_K):
            raise ValueError(f"Unexpected routing geometry at layer {layer}")
        for key, mask in masks.items():
            stats["g" + key][layer] += core.scatter_gram(gram, indices, mask, EXPERTS)
            stats["n" + key][layer] += gram[mask].sum(dtype=np.float64)


def build(collect, provenance):
    history = {layer: ([], []) for layer in range(LAYERS)}
    keep = {layer: list(range(EXPERTS)) for layer in range(LAYERS)}
    saved = {EXPERTS: keep}
    orders = {}
    for step, (width, next_width) in enumerate(core.band_edges(BUDGETS)):
        matrices = collect(step, width, keep)
        if set(matrices) != {"ga", "gc", "gr", "na", "nc", "nr"}:
            raise ValueError(
                "Expected three signed Gram matrices and their three routed energies"
            )
        for name, arr in matrices.items():
            shape = (LAYERS, EXPERTS, EXPERTS) if name.startswith("g") else (LAYERS,)
            if arr.shape != shape or not np.isfinite(arr).all():
                raise ValueError(f"Invalid {name} at width {width}")
            if name.startswith("n") and np.any(arr <= 0):
                raise ValueError(f"Missing calibration energy for {name} at width {width}")
        retained = {}
        for layer in range(LAYERS):
            stats = {name: values[layer] for name, values in matrices.items()}
            state = core.band_step(stats, *history[layer], width - next_width)
            history[layer] = (list(state.deleted), list(state.fallback))
            retained[layer] = np.flatnonzero(state.alive).tolist()
            if step == 0:
                reference = core.fr_order_reference(
                    stats["ga"], stats["gc"], stats["na"], stats["nc"], stats["gr"], stats["nr"]
                )
                if reference[: width - next_width] != state.deleted:
                    raise ArithmeticError(
                        f"Initial greedy deletion does not match reference in layer {layer}"
                    )
            if next_width == BUDGETS[0]:
                orders[layer] = core.finish_order(state)
        keep = retained
        saved[next_width] = keep
    ranking = core.ranking_dict(
        orders,
        BUDGETS,
        TOP_K,
        "Nested-MoE",
        "signed Gram, closure floor and history replay",
        provenance,
    )
    if not core.validate_ranking(ranking, LAYERS, EXPERTS, BUDGETS, TOP_K)["all_pass"]:
        raise ArithmeticError("Invalid ranking")
    for budget in BUDGETS:
        expected = {str(layer): ids for layer, ids in saved[budget].items()}
        if ranking["keep_sets"][str(budget)] != expected:
            raise ArithmeticError(
                f"Frozen prefix differs from calibration subnet at width {budget}"
            )
    return ranking


def replay(directory, workers):
    """Recompute the exact order from the seven archived rounds of worker statistics."""

    def collect(step, width, keep):
        stats = empty_stats()
        for worker in range(workers):
            with np.load(directory / f"stats-{step}-{worker}.npz", allow_pickle=False) as source:
                for key, array in stats.items():
                    if source[key].shape != array.shape:
                        raise ValueError(f"Invalid {key} dimensions at width {width}")
                    array += source[key]
        return stats

    return build(collect, {"workers": workers, "source": "frozen layer statistics"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("statistics", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", required=True, type=int)
    args = parser.parse_args()
    ranking = replay(args.statistics, args.workers)
    with args.output.open("x") as handle:
        json.dump(ranking, handle, indent=2, allow_nan=False)
        handle.write("\n")
