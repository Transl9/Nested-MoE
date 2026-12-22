"""Check recovery gradients and independent evidence for the ordering."""

import csv
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from nmoe.ranking import core
from nmoe.training.qwen4 import placement, plan_with_lengths, schedule
from nmoe.training.recovery import RoutedMLP, expert_linear, paired_loss
from nmoe.training.reference_verifier import score


def test_schedule():
    rows = list(schedule())
    with (Path(__file__).resolve().parents[1] / "results/qwen4/draws.csv").open() as f:
        actual = list(csv.DictReader(f))
    assert len(rows) == len(actual) == 125
    assert all(
        [i["P"], i["A"]] == [int(j["smaller"]), int(j["larger"])]
        for i, j in zip(rows, actual, strict=True)
    )
    assert all(set(row) == {"P", "A", "lr"} for row in rows)
    assert all(n not in {24, 40, 56, 80, 112, 160, 224} for a in rows for n in (a["P"], a["A"]))
    assert sorted(x for group in placement(list(range(1, 129))) for x in group) == list(
        range(128)
    )


def test_schedule_with_local_examples():
    sizes = [1 + i % 17 for i in range(257)]
    generated = list(schedule(len(sizes)))
    visits = [i for row in generated for i in row["rows"]]
    assert len(visits) == 125 * 128
    assert sorted(visits[: len(sizes)]) == list(range(len(sizes)))
    assert visits[len(sizes) :] == visits[: -len(sizes)]
    for base, row, plan in zip(schedule(), generated, plan_with_lengths(sizes), strict=True):
        assert base.items() <= row.items()
        assert plan["rows"] == row["rows"]
        assert row["question_cursor_before"] == row["update"] * 128
        assert plan["student_positions"] == placement([sizes[i] for i in row["rows"]])
        groups = plan["probe_positions"]
        assert len(groups) == 8 and sorted(i for g in groups for i in g) == list(range(128))


def test_schedule_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="at least 128"):
        list(schedule(127))
    for invalid in (None, {}, [1] * 127, [0] * 128, [True] * 128, [1.5] * 128, ["1"] * 128):
        with pytest.raises(ValueError):
            list(plan_with_lengths(invalid))


def test_block_direct_weight_gradients_only():
    torch.manual_seed(23)
    x = torch.randn(11, 5, requires_grad=True)
    weight = torch.randn(9, 5, requires_grad=True)
    mask = torch.arange(len(x)) % 3 == 1
    y = expert_linear(x, weight, mask)
    torch.testing.assert_close(y, F.linear(x, weight))
    dy = torch.randn_like(y)
    dx, dw = torch.autograd.grad(y, (x, weight), dy)
    torch.testing.assert_close(dx, dy @ weight)
    torch.testing.assert_close(dw, dy[~mask].T @ x[~mask])


def test_shared_path_and_router_receive_gradients():
    torch.manual_seed(35)
    layer = RoutedMLP(6, 8, 4, 2)
    x = torch.randn(64, 6, requires_grad=True)

    def grads(protect):
        out = layer(x, [0, 1, 2, 3], overlap=[1, 2], verified=protect)
        return torch.autograd.grad(
            out.square().sum(),
            [x, layer.gate.weight, layer.shared[0].weight, layer.up, layer.down],
        )

    plain = grads(None)
    masked = grads(torch.ones(64, dtype=torch.bool))
    for i in range(3):
        torch.testing.assert_close(masked[i], plain[i])
        assert masked[i].abs().sum() > 0
    for i in (3, 4):
        assert torch.count_nonzero(masked[i][[1, 2]]) == 0
        assert plain[i][[1, 2]].abs().sum() > 0
        torch.testing.assert_close(masked[i][[0, 3]], plain[i][[0, 3]])


def test_full_kl_matches_pytorch():
    torch.manual_seed(101)
    shape = (2, 8, 17)
    a, b, t = [torch.randn(*shape, requires_grad=True) for _ in range(3)]
    y = torch.randint(0, 13, shape[:-1])
    y[:, ::3] = -100
    temp = 1.8

    def ref(s):
        loss = F.kl_div(
            (s[..., :13] / temp).log_softmax(-1),
            (t[..., :13].detach() / temp).softmax(-1),
            reduction="none",
        ).sum(-1)
        return loss[y != -100].mean() * temp**2

    expected = (ref(a) + ref(b)) / 2
    actual = paired_loss(a, b, t, y, vocab_size=13, temperature=temp, chunk_size=3)
    torch.testing.assert_close(expected, actual)
    g = torch.autograd.grad(actual, (a, b, t), allow_unused=True)
    assert g[-1] is None
    for v, w in zip(g[:2], torch.autograd.grad(expected, (a, b)), strict=True):
        torch.testing.assert_close(v, w)
        assert v[..., 13:].count_nonzero() == 0
    with pytest.raises(ValueError):
        paired_loss(a, b, t, torch.full_like(y, -100))


def test_replayed_order_agrees_with_independent_reference():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((52, 7, 9))
    gram = x @ x.transpose(0, 2, 1)

    def stats(data):
        matrices = [data.sum(0), data[::6].sum(0), data[::2].sum(0)]
        return dict(
            zip(
                ("ga", "gc", "gr", "na", "nc", "nr"),
                matrices + [m.sum() for m in matrices],
                strict=True,
            )
        )

    obs = stats(gram)
    direct = core.fr_order_reference(
        obs["ga"], obs["gc"], obs["na"], obs["nc"], obs["gr"], obs["nr"]
    )
    one = core.band_step(obs, [], [], 3)
    replay = core.band_step(obs, one.deleted, one.fallback, 2)
    assert replay.deleted == direct[:5]
    updated = stats(gram[::-1])
    changed = core.band_step(updated, one.deleted, one.fallback, 2)
    assert changed.deleted[:3] == one.deleted
    assert sorted(core.finish_order(changed)) == list(range(7))


def test_verifier_only_uses_valid_final_span():
    gold = {"reference_available": True, "reference_text": "5"}

    def decode(tokens):
        return "".join(map(str, tokens))

    assert score([7, 248069, 5, 248044], "stop", gold, decode)["reward"] == 1
    assert score([5, 248069, 3], "stop", gold, decode)["reward"] == 0
    assert score([248069, 5], "length", gold, decode)["reward"] == 0
    assert score([248069, 5], "stop", {"reference_available": False}, decode)[
        "status"
    ].startswith("abstain")


def test_reference_adapter():
    from nmoe.training.reference_verifier import reference, verifier_metadata

    row = {
        "reference": "B",
        "reference_status": "matched",
        "explicit_options_present": True,
        "explicit_option_labels": ["A", "B", "C"],
    }
    assert reference(verifier_metadata(row)) == ("mcq", "B", "supported")
    row["explicit_options_present"] = False
    assert reference(verifier_metadata(row))[2] == "unbound_text_options"
    row["reference"] = None
    with pytest.raises(ValueError):
        verifier_metadata(row)
    row["reference_status"] = "no_qualified_reference"
    assert reference(verifier_metadata(row))[2] == "missing_reference"
