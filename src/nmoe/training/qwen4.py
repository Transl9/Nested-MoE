"""Replay Qwen4 expert counts and learning rates, optionally with your own samples."""

import argparse
import json
import math
import random
from pathlib import Path

from ..catalog import MODELS

BUDGETS = tuple(MODELS["q4"]["widths"])
STEPS = 125
BATCH_SIZE = 128
TOTAL_VISITS = STEPS * BATCH_SIZE
WARMUP_VISITS = TOTAL_VISITS // 10


def learning_rate(visited):
    """Rate before the optimizer step, indexed by the number of samples processed."""
    if not 0 <= visited <= TOTAL_VISITS:
        raise ValueError(f"Expected a sample count between 0 and {TOTAL_VISITS:,}")
    if visited <= WARMUP_VISITS:
        return 2e-5 * visited / WARMUP_VISITS
    progress = (visited - WARMUP_VISITS) / (TOTAL_VISITS - WARMUP_VISITS)
    return 4e-6 + (2e-5 - 4e-6) * 0.5 * (1 + math.cos(math.pi * progress))


def schedule(num_examples=None):
    """Yield the recorded width pairs and rates. Supply a sample count to add row IDs."""
    if num_examples is not None:
        if type(num_examples) is not int or num_examples < BATCH_SIZE:
            raise ValueError(f"Provide at least {BATCH_SIZE} examples for one full batch")
        order = list(range(num_examples))
        random.Random(42).shuffle(order)

    rng = random.Random(20261021)
    for step in range(STEPS):
        offset = step * BATCH_SIZE
        smaller, larger = sorted(rng.sample(BUDGETS, 2))
        settings = {"P": smaller, "A": larger, "lr": learning_rate(offset)}
        if num_examples is None:
            yield settings
            continue
        yield {
            "update": step,
            "rows": [order[j % num_examples] for j in range(offset, offset + BATCH_SIZE)],
            **settings,
            "question_cursor_before": offset,
        }


def placement(lengths, replicas=32):
    """Map original positions to replicas using total prompt + frozen response lengths.

    Each simultaneous wave takes the next longest group of sequences. Assign each
    longer sequence in the wave to the replica with the smaller accumulated length.
    Returned positions are also request seeds. Never renumber after assignment.
    """
    if len(lengths) != BATCH_SIZE or replicas <= 0 or BATCH_SIZE % replicas:
        raise ValueError(f"The {BATCH_SIZE} positions must partition evenly")
    if any(length <= 0 for length in lengths):
        raise ValueError("All prompt and response lengths must be positive")
    positions = sorted(range(BATCH_SIZE), key=lambda i: (-lengths[i], i))
    assigned = [[] for _ in range(replicas)]
    load = [0] * replicas
    for begin in range(0, BATCH_SIZE, replicas):
        lanes = sorted(range(replicas), key=load.__getitem__)
        for rank, position in zip(lanes, positions[begin : begin + replicas], strict=True):
            assigned[rank].append(position)
            load[rank] += lengths[position]
    return assigned


def plan_with_lengths(dataset_lengths):
    """Return worker positions and generation groups for the measured 64-GPU layout."""
    if not isinstance(dataset_lengths, list) or any(
        type(n) is not int or n <= 0 for n in dataset_lengths
    ):
        raise ValueError("Expected a JSON list of positive integer token counts")
    for step in schedule(len(dataset_lengths)):
        batches = placement([dataset_lengths[row] for row in step["rows"]])
        engines = [
            sorted(p for replica in batches[begin : begin + 4] for p in replica)
            for begin in range(0, len(batches), 4)
        ]
        yield dict(step, student_positions=batches, probe_positions=engines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New JSON file to create")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--num-examples",
        type=int,
        help=f"Add shuffled row indices for your data (at least {BATCH_SIZE} examples)",
    )
    inputs.add_argument(
        "--lengths",
        type=Path,
        help=(
            "Add row indices and worker assignments from a JSON list of token counts "
            f"for at least {BATCH_SIZE} examples, in input order. "
            "Count both the prompt and the teacher response."
        ),
    )
    args = parser.parse_args()
    try:
        if args.lengths is None:
            plan = list(schedule(args.num_examples))
        else:
            plan = list(plan_with_lengths(json.loads(args.lengths.read_text())))
        with args.output.open("x") as stream:
            json.dump(plan, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))
