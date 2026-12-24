"""Use the real layer counts, native IDs and layouts with tiny scalar projections."""

import hashlib
import itertools
import json

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from nmoe.catalog import MODELS, kept_experts, load_order, plan
from nmoe.checkpoint import INDEX, write_json
from nmoe.cli import main
from nmoe.export import Q4_ASSETS, export, verify
from nmoe.layout import expert_field


def checkpoint(p, key):
    p.mkdir()
    spec = MODELS[key]
    n = spec["experts"]
    text = {
        "num_hidden_layers": spec["layers"] + spec["dense"],
        "num_experts_per_tok": spec["top_k"],
        "first_k_dense_replace": spec["dense"],
    }
    text[expert_field(key)] = n
    write_json(p / "config.json", {"model_type": spec["model_type"], "text_config": text})
    write_json(p / "expert_order.json", {"model": spec["name"], "order": load_order(key)})
    for name in ("tokenizer_config.json", "tokenizer.json"):
        write_json(p / name, {})
    if key == "q4":
        for name in (*Q4_ASSETS, "tiktoken.model"):
            (p / name).write_bytes(b"# never imported\n")
    (p / "private.log").write_bytes(b"do not copy")
    groups = [{"emb.weight": np.array([1000], np.int64)}, {}, {}]
    ds = key == "ds41"
    if ds:
        groups[0]["mtp.0.ffn.experts.0.w1.weight"] = np.array([42], np.int8)
    for i in range(spec["layers"]):
        prefix = (
            f"layers.{i}.ffn." if ds else f"model.language_model.layers.{i + spec['dense']}.mlp."
        )
        rows = np.arange(n, dtype=np.float32) + 1000 * i
        groups[0][prefix + "gate.weight"] = rows[:, None].copy()
        if key in ("glm", "ds41"):
            for name in ["bias", "bias_vl"] if ds else ["e_score_correction_bias"]:
                groups[0][prefix + "gate." + name] = (rows + 0.25).copy()
            suffixes = (
                [f"w{j}.{r}" for j in [1, 2, 3] for r in ["weight", "scale"]]
                if ds
                else ["gate_proj.weight", "down_proj.weight", "up_proj.weight"]
            )
            for idx in range(n):
                for suffix in suffixes:
                    groups[1 + idx % 2][f"{prefix}experts.{idx}.{suffix}"] = np.array(
                        [idx], np.int32
                    )
        else:
            groups[1][prefix + "experts.gate_up_proj"] = (rows + 0.5).reshape(-1, 1, 1)
            groups[2][prefix + "experts.down_proj"] = (rows + 0.75).reshape(-1, 1, 1)
    mapping = {}
    for j, group in enumerate(groups):
        path = p / f"weights-{j}.safetensors"
        save_file(group, str(path))
        mapping.update(dict.fromkeys(group.keys(), path.name))
    write_json(p / INDEX, {"weight_map": mapping})


def digest(p):
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in p.iterdir()}


@pytest.mark.parametrize("key", MODELS)
def test_physical_export(tmp_path, key):
    src = tmp_path / "full"
    checkpoint(src, key)
    before = digest(src)
    out = tmp_path / "out"
    spec = MODELS[key]
    b = min(spec["widths"]) + 1
    stats = export(key, src, out, [b], dry_run=True)
    assert not out.exists()
    assert stats == export(key, src, out, [b])
    folder = out / f"M{b}"
    assert not (folder / "private.log").exists()
    assert digest(src) == before
    item = verify(folder)
    assert item["tensor_bytes"] == stats[0]["tensor_bytes"]
    got = {}
    for f in folder.glob("*.safetensors"):
        got.update(load_file(str(f)))
    assert got["emb.weight"].item() == 1000
    ds = key == "ds41"
    if ds:
        assert got["mtp.0.ffn.experts.0.w1.weight"].item() == 42
    for i, keep in enumerate(kept_experts(key, b)):
        base = (
            f"layers.{i}.ffn." if ds else f"model.language_model.layers.{i + spec['dense']}.mlp."
        )
        ids = np.array(keep) + 1000 * i
        assert np.array_equal(got[base + "gate.weight"][:, 0], ids)
        if key in ("glm", "ds41"):
            for name in ["bias", "bias_vl"] if ds else ["e_score_correction_bias"]:
                assert np.array_equal(got[base + "gate." + name], ids + 0.25)
            for j, v in enumerate(keep):
                suffix = "w1.scale" if ds else "up_proj.weight"
                assert got[f"{base}experts.{j}.{suffix}"].item() == v
        else:
            assert np.array_equal(got[base + "experts.down_proj"].ravel(), ids + 0.75)
            assert np.array_equal(got[base + "experts.gate_up_proj"].ravel(), ids + 0.5)
    with pytest.raises(FileExistsError):
        export(key, src, out, [b])


def test_nested_prefixes_and_planner():
    assert plan("q4", max_gib=13, per_gpu=True)[0]["experts"] == 80
    assert plan("q4", [40])[0]["mean"] == pytest.approx(56.24, abs=0.01)
    assert plan("q4", [77])[0]["mean"] is None
    assert all(not p["sampled_width"] for p in plan("q4", [24, 40, 56, 80, 112, 160, 224]))
    assert sum(p["sampled_width"] for p in plan("q4")) == 8
    for key, s in MODELS.items():
        low = kept_experts(key, s["widths"][0])
        high = kept_experts(key, s["widths"][-2])
        assert all(set(a) < set(b) for a, b in zip(low, high, strict=True))
    for widths in ([], [15], [257], [64, 64], [1.5], [True]):
        with pytest.raises(ValueError):
            plan("q4", widths)
    for limit in (0, 0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            plan("q4", max_gib=limit)


def test_reject_wrong_model_bad_shard_and_existing_output(tmp_path):
    src = tmp_path / "full"
    out = tmp_path / "out"
    checkpoint(src, "q35")
    with pytest.raises(ValueError, match="order"):
        export("q36", src, out, [40])
    export("q35", src, out, [40, 256])
    m40 = out / "M40"
    assert verify(out / "M256", fast=True)["experts"] == 256
    with (m40 / "weights-0.safetensors").open("r+b") as f:
        f.seek(-1, 2)
        last = f.read(1)[0]
        f.seek(-1, 2)
        f.write(bytes([last ^ 1]))
    with pytest.raises(ValueError, match="SHA-256"):
        verify(m40)
    mapping = json.loads((src / INDEX).read_text())
    mapping["weight_map"]["emb.weight"] = "../outside.safetensors"
    write_json(src / INDEX, mapping)
    with pytest.raises(ValueError, match="filename"):
        export("q35", src, out, [100])
    assert not (out / "M100").exists()


def test_bad_file_cleanup(tmp_path):
    src = tmp_path / "full"
    checkpoint(src, "q4")
    (src / "weights-2.safetensors").write_bytes(b"bad")
    with pytest.raises(ValueError):
        export("q4", src, tmp_path / "out", [40])
    assert not list((tmp_path / "out").iterdir())


def test_cli(capsys):
    main(["plan", "--model", "q4", "--max-gib", "13", "--per-gpu", "--json"])
    (row,) = json.loads(capsys.readouterr().out)
    assert row["experts"] == 80
    assert round(row["weight_saved_pct"], 1) == 39.6
    assert round(row["score_retained_pct"], 1) == 86.3
    assert round(row["pretrained_mean9"], 2) == 76.73
    for argv, expected in [
        (
            ["plan", "--model", "Qwen3.5-35B-A3B", "--experts", "128"],
            ["Full weights: 65.39 GiB | Pretrained mean9: 73.11", "128", "35.37", "45.9", "70.97", "97.1", "yes"],
        ),
        (
            ["plan", "--model", "Qwen3.5-35B-A3B", "--experts", "77"],
            ["Full weights: 65.39 GiB | Pretrained mean9: 73.11", "77", "23.41", "64.2", "—", "no"],
        ),
        (
            ["plan", "--model", "Qwen4-35B-A3B", "--experts", "80"],
            ["Full weights: 104.24 GiB | Pretrained mean9: 76.73", "80", "62.97", "39.6", "66.20", "86.3", "no", "12.94"],
        ),
        (
            ["plan", "--model", "Qwen4-35B-A3B", "--experts", "77"],
            ["Full weights: 104.24 GiB | Pretrained mean9: 76.73", "77", "62.26", "40.3", "—", "no"],
        ),
    ]:
        main(argv)
        out = capsys.readouterr().out
        assert "┌" in out and "└" in out
        for token in expected:
            assert token in out
    with pytest.raises(SystemExit) as e:
        main(["export", "--model", "q4", "--source", "missing", "--experts", "40"])
    assert e.value.code == 2


def test_all_sizes_and_disk_plan():
    from nmoe.catalog import RESULTS, tensor_bytes
    from nmoe.hub import manifest

    for key, spec in MODELS.items():
        files = manifest(key)
        assert sum(v["size"] for v in files.values()) == spec["download_bytes"]
        assert max(v["size"] for v in files.values()) == spec["largest_shard_bytes"]
        for r in RESULTS[key]["rows"]:
            assert r["tensor_bytes"] == tensor_bytes(key, r["b"])
        counts = range(min(spec["widths"]), spec["experts"] + 1)
        rows = plan(key, counts)
        assert all(a["tensor_bytes"] < b["tensor_bytes"] for a, b in itertools.pairwise(rows))
        assert rows[-1]["tensor_bytes"] < rows[-1]["download_bytes"]
        assert all(
            t["mean"] is None or t["experts"] in {r["b"] for r in RESULTS[key]["rows"]}
            for t in rows
        )
    target = tensor_bytes("q4", 77)
    row = plan("q4", max_gib=target / 2**30, any_count=True)[0]
    assert row["experts"] == 77 and row["mean"] is None and row["load_gib_per_gpu"] is None
    assert plan("q4", max_gib=(target - 1) / 2**30, any_count=True)[0]["experts"] == 76
    assert plan("q4", max_gib=target / 2**30)[0]["experts"] == 64
    for kwargs in ({}, {"max_gib": 12, "per_gpu": True}, {"max_gib": 1}):
        with pytest.raises(ValueError):
            plan("q4", any_count=True, **kwargs)


def test_final_answer_needs_a_completion_boundary():
    from nmoe.inference import final_answer

    class Tokenizer:
        def convert_tokens_to_ids(self, s):
            assert s == "</think>"
            return 42

        def decode(self, ids, skip_special_tokens):
            return "".join(map(str, ids))

    t = Tokenizer()
    assert final_answer(t, [5], False) == "5"
    assert final_answer(t, [1, 2, 42, 5], True) == "5"
    for truncated in ([1, 2], [1, 2, 42]):
        with pytest.raises(ValueError, match="max-new-tokens"):
            final_answer(t, truncated, True)


@pytest.mark.parametrize("key", MODELS)
def test_shrinking_an_export_is_byte_identical(tmp_path, key):
    """Full → parent → child → leaf must agree with full → child or leaf."""
    src = tmp_path / "full"
    checkpoint(src, key)
    low = min(MODELS[key]["widths"])
    a, b, c = low + 17, low + 5, low + 1
    direct, via = tmp_path / "direct", tmp_path / "via"
    export(key, src, direct, [a, b, c])
    parent = direct / f"M{a}"
    prior = digest(parent)
    src.rename(tmp_path / "unavailable")
    stats = export(key, parent, via, [b, c], dry_run=True)
    assert not via.exists()
    assert stats == export(key, parent, via, [b, c])
    assert digest(parent) == prior
    for width in (b, c):
        assert digest(via / f"M{width}") == digest(direct / f"M{width}")
    export(key, via / f"M{b}", tmp_path / "again", [c])
    leaf = tmp_path / "again" / f"M{c}"
    assert verify(leaf)["hashed_weights"]
    assert digest(leaf) == digest(direct / f"M{c}")


def test_no_inflation_or_mixed_parent(tmp_path):
    src = tmp_path / "full"
    checkpoint(src, "q4")
    export("q4", src, tmp_path, [80])
    parent = tmp_path / "M80"
    out = tmp_path / "more"
    for sizes in ([80], [40, 81], [256]):
        with pytest.raises(ValueError, match="smaller"):
            export("q4", parent, out, sizes)
    with pytest.raises(ValueError, match="different model"):
        export("q35", parent, out, [40])
    record = parent / "export_manifest.json"
    doc = json.loads(record.read_text())
    doc["original_expert_ids"][0].reverse()
    write_json(record, doc)
    with pytest.raises(ValueError, match="order"):
        export("q4", parent, out, [40], dry_run=True)
    doc["original_expert_ids"][0].reverse()
    write_json(record, doc)
    before = (parent / "weights-1.safetensors").read_bytes()
    (parent / "weights-1.safetensors").write_bytes(before[:-1] + bytes([before[-1] ^ 1]))
    with pytest.raises(ValueError, match="SHA-256"):
        export("q4", parent, out, [40])
    assert not out.exists()


@pytest.mark.parametrize("key", MODELS)
def test_new_recovery_carries_its_own_order(tmp_path, key):
    from nmoe.checkpoint import read_json, sha256
    from nmoe.provenance import LOCAL, write_recovery

    root = tmp_path / "base"
    checkpoint(root, key)
    (root / "private.log").unlink()
    (root / "expert_order.json").unlink()
    base = MODELS[key]
    idx = read_json(root / INDEX)
    idx["metadata"] = {
        "total_size": sum(
            a.nbytes
            for f in set(idx["weight_map"].values())
            for a in load_file(root / f).values()
        )
    }
    write_json(root / INDEX, idx)
    order = [list(reversed(r)) for r in load_order(key)]
    files = {p.name: sha256(p) for p in root.iterdir()}
    write_recovery(root, key, order, {"updates": 2}, files)
    assert verify(root)["origin"] == LOCAL
    lo, mid = base["widths"][:2]
    export(key, root, tmp_path / "direct", [lo, mid])
    source = tmp_path / "direct" / f"M{mid}"
    export(key, source, tmp_path / "chain", [lo])
    out = tmp_path / "chain" / f"M{lo}"
    assert digest(out) == digest(tmp_path / "direct" / f"M{lo}")
    assert verify(out)["origin"] == LOCAL
    kept = read_json(out / "export_manifest.json")["original_expert_ids"]
    assert kept == [sorted(r[:lo]) for r in order]
    assert kept != kept_experts(key, lo)
    meta = read_json(out / "expert_order.json")
    meta["order"][0][0] = meta["order"][0][1]
    write_json(out / "expert_order.json", meta)
    with pytest.raises(ValueError, match="order"):
        verify(out, fast=True)


def test_verify_and_run_directory_errors(tmp_path):
    from nmoe.inference import generate

    full = tmp_path / "full"
    checkpoint(full, "q35")
    with pytest.raises(FileNotFoundError, match="--model MODEL"):
        verify(full)
    with pytest.raises(FileNotFoundError, match="'nmoe run' requires an exported"):
        generate(full, "hello")

    exported = tmp_path / "exports"
    export("q35", full, exported, [32])
    assert verify(exported / "M32")["experts"] == 32

    invalid = tmp_path / "plain"
    invalid.mkdir()
    with pytest.raises(FileNotFoundError, match="Not a valid Nested-MoE export directory"):
        verify(invalid)
    with pytest.raises(FileNotFoundError, match="Not a valid Nested-MoE export directory"):
        generate(invalid, "hello")

    missing = tmp_path / "does-not-exist"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        verify(missing)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        generate(missing, "hello")


def test_cli_version(capsys):
    from nmoe import __version__
    from nmoe.training.__main__ import main as train_main

    for fn, prog in ((main, "nmoe"), (train_main, "nmoe-train")):
        with pytest.raises(SystemExit) as e:
            fn(["--version"])
        assert e.value.code == 0
        assert capsys.readouterr().out.strip() == f"{prog} {__version__}"


def test_cli_exit_codes(tmp_path, capsys):
    # Argument errors return exit code 2 with usage.
    for argv in (
        ["export", "--model", "q4", "--source", "missing", "--experts", "40"],
        ["plan", "--model", "not-a-model"],
    ):
        with pytest.raises(SystemExit) as e:
            main(argv)
        assert e.value.code == 2
        assert "usage:" in capsys.readouterr().err

    # Runtime failures (missing path, failed verification) return exit code 1 without usage.
    with pytest.raises(SystemExit) as missing:
        main(["verify", str(tmp_path / "does-not-exist")])
    assert missing.value.code == 1
    err = capsys.readouterr().err
    assert "usage:" not in err and "does not exist" in err

    full = tmp_path / "full"
    checkpoint(full, "q35")
    out = tmp_path / "out"
    export("q35", full, out, [32])
    m32 = out / "M32"
    (m32 / "config.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(SystemExit) as corrupt:
        main(["verify", str(m32)])
    assert corrupt.value.code == 1
    err = capsys.readouterr().err
    assert "usage:" not in err and err.startswith("nmoe: error:")


def test_export_infers_model_only_from_verified_manifest(tmp_path, capsys):
    full = tmp_path / "full"
    checkpoint(full, "q35")
    direct = tmp_path / "direct"
    export("q35", full, direct, [32, 64])

    # Shrinking an existing export works without repeating --model and matches direct export.
    shrunk = tmp_path / "shrunk"
    main(["export", "--source", str(direct / "M64"), "--experts", "32", "--output", str(shrunk)])
    (summary,) = json.loads(capsys.readouterr().out)
    assert summary["model"] == "Qwen3.5-35B-A3B" and summary["experts"] == 32
    assert digest(shrunk / "M32") == digest(direct / "M32")

    # Explicit mismatched --model is still rejected.
    with pytest.raises(ValueError, match="different model"):
        export("q4", direct / "M64", tmp_path / "mismatch", [32])

    # Full checkpoints still require --model explicitly.
    with pytest.raises(SystemExit) as missing_model:
        main(["export", "--source", str(full), "--experts", "32", "--output", str(tmp_path / "x")])
    assert missing_model.value.code == 1
    assert "Supply --model" in capsys.readouterr().err

    # Corrupted manifest/export is still rejected before shrinking.
    (direct / "M64" / "config.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        export(None, direct / "M64", tmp_path / "corrupt", [32])
