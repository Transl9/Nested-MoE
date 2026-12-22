"""Verify header-only range composition against materialized byte selections."""

import random
from pathlib import Path

import pytest


@pytest.fixture
def nested(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import check_nested

    return check_nested


def slices(ids):
    out = []
    for n in ids:
        if out and n == out[-1][1]:
            out[-1] = out[-1][0], n + 1
        else:
            out.append((n, n + 1))
    return out


def test_trace_discontinuous_ranges(nested):
    gen = random.Random(42)
    for _ in range(150):
        parent = sorted(gen.sample(range(255), gen.randint(1, 255)))
        child = sorted(gen.sample(range(len(parent)), gen.randint(0, len(parent))))
        actual = nested.original_ranges(slices(parent), slices(child))
        assert actual == slices([parent[n] for n in child])
    assert nested.original_ranges([(12, 18)], [(1, 3), (3, 6)]) == [(13, 18)]


@pytest.mark.parametrize("child", [[(0, 11)], [(1, 1)], [(4, 6), (5, 7)], [(-1, 1)]])
def test_inconsistent_ranges(nested, child):
    with pytest.raises(ValueError):
        nested.original_ranges([(3, 8), (18, 23)], child)


def test_nested_scan_uses_native_expert_positions(nested, tmp_path, monkeypatch):
    from test_export import checkpoint

    from nmoe.catalog import MODELS

    model = "q4"
    base = tmp_path / "checkpoint"
    checkpoint(base, model)
    # The fixture uses float32 scalar projections in all the real routed layers.
    monkeypatch.setattr(nested, "verify_source", lambda *args, **kwargs: None)
    monkeypatch.setattr(nested, "tensor_bytes", lambda k, n: 8 + 12 * MODELS[k]["layers"] * n)
    report = nested.inspect(model, base, [80, 77, 40, 16])
    assert report["equal_source_range_plans"] == 3
    with pytest.raises(ValueError, match="decreasing"):
        nested.inspect(model, base, [40, 77])
    with pytest.raises(ValueError, match="at least two"):
        nested.inspect(model, base, [80])
    # Prove that an equal-size, wrong choice of source bytes is detected.
    monkeypatch.setattr(nested, "original_ranges", lambda p, c: [(0, 1)])
    with pytest.raises(ValueError, match="Mismatch"):
        nested.inspect(model, base, [80, 77])
