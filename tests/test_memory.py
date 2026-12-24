"""Placement estimates include every tensor. Native conversion has its own layout."""

import json
import runpy
from pathlib import Path

import pytest

from nmoe.catalog import MODELS, tensor_bytes
from nmoe.cli import main
from nmoe.memory import device_map, estimates, placement


def test_split_contracts():
    for key, spec in MODELS.items():
        if key == "ds41":
            continue
        for n in range(min(spec["widths"]), spec["experts"] + 1):
            for mapped in [True, False] if key in ("q4", "q38") else [False]:
                plan = placement(key, n, 4, mapped)
                fixed = -45 * 1572864 + 42 * n * 8192 if key == "glm" else 0
                assert plan["dtype_adjustment_bytes"] == fixed
                assert sum(plan["gpu_tensor_bytes"]) + plan["host_table_bytes"] == (
                    tensor_bytes(key, n) + fixed
                )
                assert plan["layer_devices"] == sorted(plan["layer_devices"])
                assert len(plan["layer_devices"]) == spec["layers"] + spec["dense"]
                assert 0 <= max(plan["layer_devices"]) < 4
        mapping = device_map(key, spec["widths"][2], 4)
        assert mapping["model.visual"] == mapping["lm_head"] == 0


def test_glm_precision_conversion():
    # BF16 loads retain FP32 router rows. At large widths this outweighs the
    # fixed saving on the two hyper-connection projections in each decoder block.
    assert placement("glm", 288)["dtype_adjustment_bytes"] == 28_311_552
    assert placement("glm", 77)["dtype_adjustment_bytes"] == -44_285_952
    assert placement("glm", 18)["dtype_adjustment_bytes"] == -64_585_728
    bare = tensor_bytes("glm", 288) / 2**30
    with pytest.raises(ValueError, match="No supported placement"):
        estimates("glm", experts=[288], gib=bare)


def test_deepseek_native():
    for row in json.loads(
        (Path(__file__).parents[1] / "results/deepseek-placements.json").read_text()
    ):
        plan = placement("ds41", row["experts"], row["model_parallel"])
        assert plan["gpu_tensor_bytes"] == row["rank_tensor_bytes"]
    with pytest.raises(ValueError, match="divide"):
        placement("ds41", 25, 4)
    with pytest.raises(ValueError, match="DeepSeek"):
        device_map("ds41", 192, 4)


def test_vram_cli(capsys):
    main(
        [
            "memory",
            "--model",
            "q4",
            "--mmap-ngram",
            "--gib",
            "24",
            "--reserve-gib",
            "4",
            "--json",
        ]
    )
    (row,) = json.loads(capsys.readouterr().out)
    assert row["experts"] == 56 and row["largest_gpu_gib"] <= 20
    assert row["host_table_bytes"] == 40960917504
    assert estimates("q35", gib=24, reserve=4)[0]["experts"] == 48
    assert estimates("q35", gib=24, reserve=4, any_count=True)[0]["experts"] > 48
    for opts in ({"gib": 1}, {"reserve": -1}, {"gib": float("inf")}, {"mmap_ngram": True}):
        with pytest.raises(ValueError):
            estimates("q35", **opts)


def test_device_memory_table_matches_planner(capsys):
    root = Path(__file__).parents[1]
    runpy.run_path(str(root / "examples/memory_table.py"), run_name="__main__")
    expected = (root / "results/device-memory.csv").read_text(encoding="utf-8")
    assert capsys.readouterr().out == expected


def test_exact_limit_before_rounding():
    # 88.004... GiB displays as 88.00. The planner compares bytes, not the label.
    assert placement("ds41", 192, 4)["largest_gpu_gib"] > 88
    (row,) = estimates("ds41", gpus=4, gib=96, reserve=8)
    assert row["experts"] == 144
    (row,) = estimates("ds41", gpus=4, gib=96)
    assert row["experts"] == 192


def test_memory_limit_hints():
    with pytest.raises(ValueError) as q4_recoverable:
        estimates("q4", gib=24, reserve=4)
    msg = str(q4_recoverable.value)
    assert "20.00 GiB" in msg
    assert "--mmap-ngram" in msg
    assert "38.15 GiB" in msg
    assert "56 experts" in msg and "19.19 GiB" in msg

    with pytest.raises(ValueError) as q4_too_small:
        estimates("q4", gib=10, reserve=4)
    msg = str(q4_too_small.value)
    assert "Try --mmap-ngram" not in msg
    assert "6.00 GiB" in msg
    assert "47.96 GiB" in msg and "9.81 GiB" in msg and "38.15 GiB" in msg

    with pytest.raises(ValueError) as q38_recoverable:
        estimates("q38", gib=32, reserve=4)
    msg = str(q38_recoverable.value)
    assert "28.00 GiB" in msg
    assert "--mmap-ngram" in msg
    assert "95.37 GiB" in msg
    assert "32 experts" in msg and "24.00 GiB" in msg

    with pytest.raises(ValueError) as q35_small:
        estimates("q35", gib=10, reserve=4)
    msg = str(q35_small.value)
    assert "--mmap-ngram" not in msg
    assert "6.00 GiB" in msg and "9.11 GiB" in msg
