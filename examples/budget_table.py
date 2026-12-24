"""Regenerate the comparison table from the published scores and exact tensor sizes."""

import csv
import json
import sys
from pathlib import Path

from nmoe.catalog import RESULTS, plan


def generate():
    recipe = Path(__file__).resolve().parents[1] / "results/qwen4/recipe.json"
    tasks = json.loads(recipe.read_text(encoding="utf-8"))["evaluation"]["datasets"]
    for key, model in RESULTS.items():
        by_width = {point["b"]: point for point in model["rows"]}
        for row in plan(key):
            point = by_width[row["experts"]]
            yield {
                "model": model["name"],
                "experts": row["experts"],
                "weight_gib": f"{row['weight_gib']:.2f}",
                "weight_saved_pct": f"{row['weight_saved_pct']:.1f}",
                "mean9": f"{row['mean']:.2f}",
                "score_retained_pct": f"{row['score_retained_pct']:.1f}",
                "pretrained_mean9": f"{row['pretrained_mean9']:.2f}",
                "sampled_in_training": row["sampled_width"],
                **{task: f"{v:.2f}" for task, v in zip(tasks, point["tasks"], strict=True)},
            }


if __name__ == "__main__":
    rows = list(generate())
    output = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    output.writeheader()
    output.writerows(rows)
