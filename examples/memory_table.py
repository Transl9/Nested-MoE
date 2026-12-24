"""Regenerate the CSV of static weight placements for all benchmarked expert counts."""

import csv
import sys

from nmoe.catalog import MODELS, plan
from nmoe.memory import GIB, placement


def generate():
    for key in MODELS:
        for row in plan(key):
            for mapped in [False, True] if key in ("q4", "q38") else [False]:
                for gpus in (1, 2, 4, 8):
                    sizes = placement(key, row["experts"], gpus, mapped)
                    yield {
                        "model": MODELS[key]["name"],
                        "experts": row["experts"],
                        "gpus": gpus,
                        "largest_gpu_gib": f"{sizes['largest_gpu_gib']:.2f}",
                        "weight_gib": f"{row['weight_gib']:.2f}",
                        "cpu_table_gib": f"{sizes['host_table_bytes'] / GIB:.2f}",
                        "cpu_ngram": mapped,
                        "mean9": f"{row['mean']:.2f}",
                        "sampled_in_training": row["sampled_width"],
                        "placement": sizes["placement"],
                    }


if __name__ == "__main__":
    rows = list(generate())
    output = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    output.writeheader()
    output.writerows(rows)
