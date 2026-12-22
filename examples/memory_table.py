"""Regenerate the CSV of static weight placements for all benchmarked expert counts."""

import csv
import sys

from nmoe.catalog import MODELS, plan
from nmoe.memory import placement


def generate():
    for key in MODELS:
        for row in plan(key):
            for mapped in [False, True] if key in ("q4", "q38") else [False]:
                for gpus in (1, 2, 4, 8):
                    sizes = placement(key, row["experts"], gpus, mapped)
                    yield {
                        "model": MODELS[key]["name"],
                        "experts_per_layer": row["experts"],
                        "sampled_width": int(row["sampled_width"]),
                        "mean_9": f"{row['mean']:.2f}",
                        "checkpoint_bytes": row["tensor_bytes"],
                        "dtype_adjustment_bytes": sizes["dtype_adjustment_bytes"],
                        "gpu_count": gpus,
                        "placement": sizes["placement"],
                        "cpu_table_bytes": sizes["host_table_bytes"],
                        "largest_gpu_weight_bytes": max(sizes["gpu_tensor_bytes"]),
                        "largest_gpu_weight_GiB": f"{sizes['largest_gpu_gib']:.2f}",
                    }


if __name__ == "__main__":
    rows = list(generate())
    output = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    output.writeheader()
    output.writerows(rows)
