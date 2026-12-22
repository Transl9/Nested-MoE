"""Check that the public measurements, planner and physical release records agree."""

import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from nmoe.catalog import MODELS, model_id, plan, tensor_bytes

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def table(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_planner_reports_only_measured_scores():
    names = {info["name"]: key for key, info in MODELS.items()}
    scores = {(names[r["model"]], int(r["experts"])): r for r in table("budgets.csv")}
    assert len(scores) == 71
    for key, model in MODELS.items():
        counts = range(min(model["widths"]), model["experts"] + 1)
        for item in plan(key, counts):
            measured = scores.get((key, item["experts"]))
            if measured is None:
                assert item["mean"] is None and item["load_gib_per_gpu"] is None
                continue
            assert item["tensor_bytes"] == int(measured["tensor_bytes"])
            assert item["mean"] == float(measured["mean9"])
            gpu = measured["model_load_gib_per_gpu_tp2_ngram_cpu"]
            assert item["load_gib_per_gpu"] == (float(gpu) if gpu else None)
            assert item["sampled_width"] == (measured["training_width"] == "True")


def test_layouts_and_export_manifests():
    rows = table("layouts.csv")
    expected = {
        (model_id(key), b): tensor_bytes(key, b)
        for key, spec in MODELS.items()
        for b in range(min(spec["widths"]), spec["experts"] + 1)
    }
    seen = {}
    for r in rows:
        name, count = r["model"], int(r["experts"])
        assert int(r["tensor_bytes"]) == expected.pop((name, count))
        assert int(r["tensor_keys"]) >= int(r["shards"]) > 0
        assert re.fullmatch("[0-9a-f]{64}", r["retained_ids_sha256"])
        if digest := r["export_manifest_sha256"]:
            assert re.fullmatch("[0-9a-f]{64}", digest)
            seen[name, count] = digest
    assert not expected
    assert len(set(seen.values())) == len(seen) == 24
    assert {name for name, _ in seen} == {spec["name"] for spec in MODELS.values()}
    sampled = {int(r[k]) for r in table("qwen4/draws.csv") for k in ("smaller", "larger")}
    unseen = {r["experts"] for r in plan("q4")} - sampled
    assert len(unseen) == 7
    assert all((model_id("q4"), n) in seen for n in unseen)


def test_qwen4_summary_without_optional_dependencies():
    # Running with -S also excludes user packages. Point solely at the source tree.
    result = subprocess.run(
        [sys.executable, "-S", RESULTS / "qwen4" / "reproduce.py"],
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(result.stdout[result.stdout.index("{") :])
    assert summary["inside_bracket"] == 7
    assert round(summary["mean_gain_vs_lower"], 2) == 2.65
    assert summary["up_tied_down"] == [54, 2, 7]
