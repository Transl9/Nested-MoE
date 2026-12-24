"""Regenerate the comparison table from the published scores and exact tensor sizes."""

import csv
import json
import sys
from pathlib import Path

from nmoe.catalog import MODELS, RESULTS, tensor_bytes


def generate():
    recipe = Path(__file__).resolve().parents[1] / "results/qwen4/recipe.json"
    tasks = json.loads(recipe.read_text(encoding="utf-8"))["evaluation"]["datasets"]
    for key, model in RESULTS.items():
        full = tensor_bytes(key, model["total"])
        for point in model["rows"]:
            size = point["tensor_bytes"]
            yield {
                "model": model["name"],
                "experts": point["b"],
                "weight_gib": f"{size / 2**30:.2f}",
                "weight_saved_pct": f"{100 * (full - size) / full:.1f}",
                "mean9": f"{point['y']:.2f}",
                "score_retained_pct": f"{100 * point['y'] / model['teacher']:.1f}",
                "pretrained_mean9": f"{model['teacher']:.2f}",
                "sampled_in_training": point["b"] in MODELS[key]["widths"],
                **{task: f"{v:.2f}" for task, v in zip(tasks, point["tasks"], strict=True)},
            }


if __name__ == "__main__":
    rows = list(generate())
    output = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    output.writeheader()
    output.writerows(rows)
