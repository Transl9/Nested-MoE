"""Regression checks for real training primitives with small in-memory tensors."""

import csv
import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from nmoe.catalog import MODELS
from nmoe.checkpoint import sha256, write_json
from nmoe.training import data, qwen4, sources
from nmoe.training.__main__ import parser, validate
from nmoe.training.fit import SingleStep, adamw, assign, schedule
from nmoe.training.inputs import grid, messages
from nmoe.training.projection import projected_kl
from nmoe.training.reference_verifier import reference, verifier_metadata
from nmoe.training.routing import route
from nmoe.training.weights import encode4, encode8, glm_expand

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("tile", [1, 3, 64])
def test_vocab_kl_and_both_gradients(tile):
    torch.manual_seed(105)
    x = torch.randn(7, 6, requires_grad=True)
    w = torch.randn(29, 6, requires_grad=True)
    y, v = torch.randn_like(x), torch.randn_like(w)
    direct = F.kl_div((x @ w.T).log_softmax(-1), (y @ v.T).softmax(-1), reduction="sum")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = projected_kl(x, w, y, v, tile)
    torch.testing.assert_close(result, direct)
    torch.testing.assert_close(
        torch.autograd.grad(result / 14, (x, w)), torch.autograd.grad(direct / 14, (x, w))
    )
    zero = projected_kl(x, w, x.detach(), w.detach(), tile)
    assert zero.item() == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_tiled_adam(dtype):
    torch.manual_seed(168)
    start = torch.randn(37, 9, dtype=dtype)
    p = nn.Parameter(start)
    expected = nn.Parameter(start.float().clone())
    p.grad = torch.randn_like(p)
    expected.grad = p.grad.float()
    adamw([expected], lr=0.03).step()
    values = start.clone()
    update = SingleStep([p], tile=19)
    update.param_groups[0]["lr"] = 0.03
    update.step()
    assert torch.equal(values, start)
    assert torch.equal(expected.to(dtype), p)
    with pytest.raises(RuntimeError):
        update.step()


def test_training_schedule_against_reported_qwen4():
    count = 509
    rows = list(schedule(MODELS["q4"]["widths"], count, 128, 125))
    for item, record in zip(rows, qwen4.schedule(count), strict=True):
        assert (item["small"], item["large"]) == (record["P"], record["A"])
        assert item["rows"] == record["rows"]
        assert item["lr"] == pytest.approx(record["lr"], abs=1e-18)
    short = list(schedule([3, 5, 7], 3, 2, 2))
    assert short[0]["lr"] == 0 and short[1]["lr"] > 0
    assert {i for item in short for i in item["rows"]} == {0, 1, 2}
    rows = [{"prompt_tokens": i, "response_tokens": i} for i in (1, 3, 6, 8)]
    a, b = assign(rows, 2)
    assert len(a) == len(b) == 2 and sorted(a + b) == list(range(4))
    with pytest.raises(ValueError):
        assign(rows, 3)


def test_user_inputs_are_local_and_answer_is_separate(tmp_path):
    items = list(data.rows(ROOT / "examples/starter.jsonl", None, decode=True))
    assert [reference(verifier_metadata(item))[1] for _, _, item in items] == [
        "B",
        "3",
        "A",
        "2",
    ]
    fixture = tmp_path / "rows.jsonl"
    item = {
        "question": "Start <image> next <image>.",
        "images": ["a.png", "b.png"],
        "reference": "1234",
    }
    fixture.write_text(json.dumps(item))
    for name, color in zip(item["images"], ["blue", "yellow"], strict=True):
        Image.new("RGB", (32, 32), color).save(tmp_path / name)
    before = data.describe(fixture, 1)
    _, _, obj = next(data.rows(fixture, None, decode=True))
    content = messages(obj)[0]["content"]
    assert [p["type"] for p in content] == ["text", "image", "text", "image", "text"]
    assert content[1]["image"].getpixel((0, 0)) == (0, 0, 255)
    assert "1234" not in str(content)
    Image.new("RGB", (32, 32), "red").save(tmp_path / "b.png")
    assert data.describe(fixture, 1) != before
    with pytest.raises(ValueError):
        data.describe(fixture, 2)
    assert data.labels("Is A. correct?") == []
    for row in (
        {"question": "<image>", "images": ["a.png"]},
        {"question": "<image> which?", "images": ["a.png", "b.png"]},
        {"question": "Bad <|im_start|><image>", "images": ["a.png"]},
        dict(item, reference=42),
        dict(item, response="Answer"),
        dict(item, images=["https://example.org/p.png", "a.png"]),
        dict(item, images=[str(tmp_path / "a.png"), "a.png"]),
        dict(item, images=["../a.png", "b.png"]),
    ):
        fixture.write_text(json.dumps(row))
        with pytest.raises(ValueError, match="line 1"):
            data.describe(fixture, None)
    folder = tmp_path / "sub"
    folder.mkdir()
    (folder / "a.png").symlink_to(tmp_path / "a.png")
    (folder / "rows.jsonl").write_text(
        json.dumps({"question": "Which? <image>", "images": ["a.png"]})
    )
    with pytest.raises(ValueError):
        data.describe(folder / "rows.jsonl", None)


def test_continuation_boundaries():
    from types import SimpleNamespace

    codec = SimpleNamespace(open=6, close=7, eos=[2], media={9})
    pos, answer, end = grid([1, 9, 3, 2, 6, 4, 7, 5, 2], 5, codec, 0, stride=1)
    assert pos[answer].tolist() == [4, 5, 6, 7, 8]
    assert pos[end].tolist() == [2, 5, 7]


def test_real_fused_branch_hook_preserves_previous_gradients():
    from transformers import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock

    torch.manual_seed(7)
    config = Qwen3_5MoeTextConfig(
        hidden_size=8,
        moe_intermediate_size=4,
        num_experts=6,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=4,
    )
    config._experts_implementation = "eager"
    layer = Qwen3_5MoeSparseMoeBlock(config)
    for p in layer.parameters():
        nn.init.normal_(p, std=0.2)
    x = torch.randn(1, 21, 8, requires_grad=True)
    bank = layer.experts
    tracked = [x, layer.gate.weight, bank.down_proj, bank.gate_up_proj]
    keep = [list(range(5))]
    shared = [[0, 1]]
    with route("q35", [layer], keep):
        loss = layer(x).square().sum()
        loss.backward()
    original = [p.grad.clone() for p in tracked]
    with route("q35", [layer], keep, protect=shared):
        y = layer(x).square().sum()
        y.backward()
    torch.testing.assert_close(loss, y)
    for p, previous in zip(tracked[:2], original[:2], strict=True):
        torch.testing.assert_close(p.grad, previous * 2)
    for p, previous in zip(tracked[2:], original[2:], strict=True):
        assert previous[:2].abs().sum() > 0 and previous[2:5].abs().sum() > 0
        torch.testing.assert_close(p.grad[:2], previous[:2])
        torch.testing.assert_close(p.grad[2:], previous[2:] * 2)


def test_low_precision_weights():
    from nmoe.ds_kernels import expand4, expand8

    weights = (
        torch.tensor(
            [
                0,
                0.5,
                1.0,
                1.5,
                2.0,
                3.0,
                4.0,
                6.0,
                -0.0,
                -0.5,
                -1.0,
                -1.5,
                -2.0,
                -3.0,
                -4.0,
                -6.0,
            ]
        )
        .repeat(2)
        .reshape(1, 32)
    )
    scales = torch.ones(1, 1).to(torch.float8_e8m0fnu)
    torch.testing.assert_close(expand4(encode4(weights, scales), scales).float(), weights)
    codes, scale = encode8(weights.repeat(32, 1))
    torch.testing.assert_close(expand8(codes, scale).float(), weights.repeat(32, 1))
    unit = glm_expand(
        torch.ones(129, 130).to(torch.float8_e4m3fn), torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    )
    assert unit[127, 127] == 1 and unit[128, 129] == 4


def test_cli_never_implicitly_downloads_data(tmp_path):
    def args(*more):
        return parser().parse_args(["all", "--model", "q35", "--work-dir", str(tmp_path), *more])

    with pytest.raises(ValueError, match="--data"):
        validate(args("--download-base"))
    with pytest.raises(ValueError, match="--base"):
        validate(args("--data", "data.jsonl"))
    with pytest.raises(ValueError, match="--cpu-one-step"):
        validate(args("--data", "data.jsonl", "--base", "local", "--cpu-one-step"))
    assert not list(tmp_path.iterdir())


def test_memory_records(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from memory_table import generate

    with (ROOT / "results/device-memory.csv").open() as file:
        records = list(csv.DictReader(file))
    assert records == [{k: str(v) for k, v in row.items()} for row in generate()]


@pytest.mark.parametrize("model", ["q35", "q122"])
def test_prepare_from_pinned_qwen35(model, tmp_path, monkeypatch):
    base = tmp_path / "base"
    base.mkdir()
    config = base / "config.json"
    config.write_text('{"text_config":{"mtp_num_hidden_layers":1}}')
    (base / "tokenizer.json").write_text("{}")
    (base / "LICENSE").write_text("upstream")
    expected = tmp_path / "expected.json"
    write_json(expected, {"text_config": {"mtp_num_hidden_layers": 0}})
    original = sources.BASES[model]
    files = {"config.json": {"sha256": sha256(config)}}
    monkeypatch.setitem(sources.BASES, model, dict(original, files=files))
    spec = {"NOTICE": sources.processor_files(model)["NOTICE"]}
    for name, path in [
        ("config.json", expected),
        ("tokenizer.json", base / "tokenizer.json"),
        ("LICENSE", base / "LICENSE"),
    ]:
        spec[name] = {"size": path.stat().st_size, "sha256": sha256(path)}
    monkeypatch.setattr(sources, "manifest", lambda key: spec)
    dest = tmp_path / "assets"
    sources.stage_assets(model, dest, base)
    assert sha256(config) == files["config.json"]["sha256"]
    assert (dest / "config.json").read_bytes() == expected.read_bytes()
    assert (dest / "LICENSE").read_bytes() == (base / "LICENSE").read_bytes()
    (base / "tokenizer.json").write_text("[]")
    with pytest.raises(ValueError, match="tokenizer.json"):
        sources.stage_assets(model, tmp_path / "invalid", base)
    with pytest.raises(ValueError, match="separate"):
        sources.stage_assets(model, base, base)
    assert not (base / "NOTICE").exists()
