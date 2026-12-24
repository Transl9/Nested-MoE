"""Check that the public measurements, planner and physical release records agree."""

import csv
import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

from nmoe.catalog import MODELS, RESULTS, model_id, plan, tensor_bytes

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def table(name):
    with (RESULTS_DIR / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_budget_table_matches_generator(capsys):
    runpy.run_path(str(ROOT / "examples/budget_table.py"), run_name="__main__")
    assert capsys.readouterr().out == (RESULTS_DIR / "budgets.csv").read_text(encoding="utf-8")


def test_planner_reports_only_measured_scores():
    names = {info["name"]: key for key, info in MODELS.items()}
    scores = {(names[r["model"]], int(r["experts"])): r for r in table("budgets.csv")}
    loads = {int(r["experts"]): float(r["model_gib_per_gpu"]) for r in table("qwen4/memory.csv")}
    assert len(scores) == 71
    for key, model in MODELS.items():
        full = tensor_bytes(key, model["experts"])
        teacher = RESULTS[key]["teacher"]
        counts = range(min(model["widths"]), model["experts"] + 1)
        for item in plan(key, counts):
            saved = 100 * (full - item["tensor_bytes"]) / full
            assert item["pretrained_mean9"] == teacher
            assert abs(item["weight_saved_pct"] - saved) < 1e-12
            measured = scores.get((key, item["experts"]))
            if measured is None:
                assert (
                    item["mean"] is None
                    and item["score_retained_pct"] is None
                    and item["load_gib_per_gpu"] is None
                )
                continue
            retained = 100 * item["mean"] / teacher
            assert abs(item["score_retained_pct"] - retained) < 1e-12
            assert measured["weight_saved_pct"] == f"{saved:.1f}"
            assert measured["mean9"] == f"{item['mean']:.2f}"
            assert measured["score_retained_pct"] == f"{retained:.1f}"
            assert measured["pretrained_mean9"] == f"{teacher:.2f}"
            assert measured["weight_gib"] == f"{item['weight_gib']:.2f}"
            assert item["load_gib_per_gpu"] == (loads[item["experts"]] if key == "q4" else None)
            assert measured["sampled_in_training"] == str(item["sampled_width"])


def test_display_scores_use_published_precision():
    tasks = json.loads((RESULTS_DIR / "qwen4/recipe.json").read_text())["evaluation"]["datasets"]
    rows = table("budgets.csv")
    assert len(rows) == 71
    scores = {(r["model"], int(r["experts"])): r for r in rows}
    means = {r["model"]: r for r in table("means.csv")}
    for key, model in RESULTS.items():
        teacher = model["teacher"]
        for point in model["rows"]:
            row = scores[model["name"], point["b"]]
            assert [row[t] for t in tasks] == [f"{v:.2f}" for v in point["tasks"]]
            assert point["tensor_bytes"] == tensor_bytes(key, point["b"])
            assert row["pretrained_mean9"] == f"{teacher:.2f}"
            assert row["score_retained_pct"] == f"{100 * point['y'] / teacher:.1f}"
        half = scores[model["name"], model["total"] // 2]
        summary = means[model["name"]]
        assert summary["pretrained_mean9"] == f"{teacher:.2f}"
        assert summary["frozen_stage1"] == f"{model['frozen']:.2f}"
        for col, field in (
            ("star_elastic", "star"),
            ("mose", "mose"),
            ("sandwich_kd", "sandwich"),
        ):
            expected = "" if field not in model else f"{model[field]:.2f}"
            assert summary[col] == expected
        assert summary["half_score_retained_pct"] == half["score_retained_pct"]
        assert summary["nested_moe"] == f"{model['mean']:.2f}"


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
        [sys.executable, "-S", RESULTS_DIR / "qwen4" / "reproduce.py"],
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(result.stdout[result.stdout.index("{") :])
    assert summary["inside_bracket"] == 7
    assert round(summary["mean_gain_vs_lower"], 2) == 2.65
    assert summary["up_tied_down"] == [54, 2, 7]
