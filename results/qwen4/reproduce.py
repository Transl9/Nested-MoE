"""Verify the Qwen4 training draws and compare neighboring widths from aggregate scores."""

import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from nmoe.catalog import RESULTS, kept_experts
from nmoe.training.qwen4 import schedule

HERE = Path(__file__).resolve().parent


def verify_counts():
    with (HERE / "draws.csv").open() as f:
        pairs = [
            (int(r["step"]), int(r["smaller"]), int(r["larger"])) for r in csv.DictReader(f)
        ]
    assert pairs == [(i, s["P"], s["A"]) for i, s in enumerate(schedule(), start=1)]
    counts = Counter(b for _, lo, hi in pairs for b in (lo, hi))
    anchors = sorted(counts)
    assert sum(counts.values()) == 250 and len(anchors) == 8
    mids = [(a + b) // 2 for a, b in itertools.pairwise(anchors)]
    assert not set(mids) & counts.keys()
    widths = sorted(anchors + mids)
    with (HERE.parent / "layouts.csv").open() as f:
        layouts = {
            int(r["experts"]): r
            for r in csv.DictReader(f)
            if r["model"] == "Qwen4-35B-A3B"
        }
    for b, rec in zip(widths, RESULTS["q4"]["rows"], strict=True):
        m = layouts[b]
        assert counts[b] == rec["draws"]
        assert rec["b"] == b and rec["tensor_bytes"] == int(m["tensor_bytes"])
        ids = {str(i): v for i, v in enumerate(kept_experts("q4", b))}
        packed = json.dumps(ids, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(packed).hexdigest() == m["retained_ids_sha256"]
    return widths


def main():
    widths = verify_counts()
    recipe = json.loads((HERE / "recipe.json").read_text())
    tasks = recipe["evaluation"]["datasets"]
    with (HERE.parent / "budgets.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == recipe["model"]]
    with (HERE / "memory.csv").open() as f:
        memory = {int(r["experts"]): r for r in csv.DictReader(f)}

    if len(tasks) != 9 or len(set(tasks)) != 9 or set(memory) != set(widths):
        raise ValueError("Expected nine tasks and a memory record for each width.")
    if [int(r["experts"]) for r in rows] != widths:
        raise ValueError("Missing, duplicated or out-of-order Qwen4 results.")

    for b, row, rec in zip(widths, rows, RESULTS["q4"]["rows"], strict=True):
        m = memory[b]
        if (m["tp"], m["cpu_ngram"], m["observations"]) != ("2", "True", "8"):
            raise ValueError(f"Unexpected placement or observation count at {b} experts.")
        size = int(m["tensor_bytes"])
        if size != rec["tensor_bytes"] or row["weight_gib"] != f"{size / 2**30:.2f}":
            raise ValueError(f"Inconsistent weight size at {b} experts.")
        low, load, high, cache = (
            float(m[k])
            for k in ("min_model_gib", "model_gib_per_gpu", "max_model_gib", "startup_kv_gib")
        )
        if not (0 < low <= load <= high and cache > 0 and load == rec["gpu"]):
            raise ValueError(f"Inconsistent memory measurements at {b} experts.")
        assert (row["sampled_in_training"] == "True") == (rec["draws"] > 0)

    # Compute with the published precision. The CSV rounds each cell for display.
    scores = [rec["tasks"] for rec in RESULTS["q4"]["rows"]]
    means = [fmean(row) for row in scores]
    for row, values, mean, rec in zip(rows, scores, means, RESULTS["q4"]["rows"], strict=True):
        if (
            [row[t] for t in tasks] != [f"{v:.2f}" for v in values]
            or row["mean9"] != f"{rec['y']:.2f}"
            or abs(mean - rec["y"]) > 1e-5
        ):
            raise ValueError(f"Inconsistent scores at {row['experts']} experts.")

    midpoints = range(1, len(widths), 2)
    gains, deviations = [], []
    changes = Counter()
    inside = 0
    print("Experts    Lower    Export    Upper")
    for i in midpoints:
        left, y, right = means[i - 1 : i + 2]
        print(f"{widths[i]:7}  {left:7.2f}   {y:7.2f}  {right:7.2f}")
        inside += left <= y <= right
        gains.append(y - left)
        deviations.append(abs(y - (left + right) / 2))
        for new, old in zip(scores[i], scores[i - 1], strict=True):
            changes[(new > old) - (new < old)] += 1
    summary = {
        "inside_bracket": inside,
        "midpoint_mean": fmean(means[1::2]),
        "mean_gain_vs_lower": fmean(gains),
        "mean_absolute_deviation_from_endpoint_mean": fmean(deviations),
        "up_tied_down": [changes[1], changes[0], changes[-1]],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
