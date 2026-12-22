"""An offline CPU exercise of the trainer and deployable exports, including restarts.

Use a small initialized Qwen3.5 with a native image processor and a local vocabulary.
Override only the fixture's geometry and input checksums inside each pytest process.
"""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from nmoe.catalog import MODELS
from nmoe.checkpoint import INDEX, read_json, sha256, write_json
from nmoe.export import export, verify
from nmoe.inference import inputs, load_model
from nmoe.training import sources
from nmoe.training.__main__ import main
from nmoe.training.routing import prefix, route, routed_layers

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def make_base(folder):
    from transformers import (
        Qwen3_5MoeConfig,
        Qwen3_5MoeForConditionalGeneration,
        Qwen3_5Tokenizer,
    )

    folder.mkdir()
    torch.manual_seed(93)
    special = [
        "[PAD]",
        "[BOS]",
        "<|im_end|>",
        "[UNK]",
        "<|im_start|>",
        "<think>",
        "</think>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ]
    pieces = special + list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.ĠĊ?")
    text = {
        "vocab_size": len(pieces),
        "hidden_size": 16,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 1,
        "max_position_embeddings": 512,
        "moe_intermediate_size": 8,
        "shared_expert_intermediate_size": 8,
        "num_experts": 16,
        "num_experts_per_tok": 2,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [1, 1, 2],
            "partial_rotary_factor": 1.0,
        },
    }
    vision = {
        "depth": 1,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_heads": 2,
        "patch_size": 4,
        "temporal_patch_size": 1,
        "spatial_merge_size": 2,
        "out_hidden_size": 16,
        "num_position_embeddings": 64,
        "deepstack_visual_indexes": [],
    }
    cfg = Qwen3_5MoeConfig(
        text_config=text,
        vision_config=vision,
        image_token_id=9,
        video_token_id=10,
        vision_start_token_id=7,
        vision_end_token_id=8,
    )
    net = Qwen3_5MoeForConditionalGeneration(cfg)
    net.config.save_pretrained(folder)
    write_json(
        folder / "generation_config.json",
        {"eos_token_id": 2, "bos_token_id": 1, "pad_token_id": 0},
    )
    template = (
        "{% for turn in messages %}<|im_start|>"
        "{% if turn.content is string %}{{ turn.content }}{% else %}"
        "{% for part in turn.content %}{% if part.type == 'image' %}"
        "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ part.text }}{% endif %}"
        "{% endfor %}{% endif %}<|im_end|>{% endfor %}<|im_start|><think>"
    )
    tokenizer = Qwen3_5Tokenizer(
        vocab={s: i for i, s in enumerate(pieces)},
        merges=[],
        unk_token=special[3],
        pad_token=special[0],
        bos_token=special[1],
        eos_token=special[2],
        chat_template=template,
        extra_special_tokens=special[4:],
    )
    tokenizer.save_pretrained(folder)
    prep = {
        "size": {"shortest_edge": 256, "longest_edge": 1024},
        "patch_size": 4,
        "temporal_patch_size": 1,
        "merge_size": 2,
        "processor_class": "Qwen3VLProcessor",
    }
    write_json(
        folder / "preprocessor_config.json",
        dict(**prep, image_processor_type="Qwen2VLImageProcessor"),
    )
    write_json(
        folder / "video_preprocessor_config.json",
        dict(**prep, video_processor_type="Qwen3VLVideoProcessor"),
    )
    filename = "seed.safetensors"
    tensors = {n: v.detach().bfloat16().contiguous() for n, v in net.state_dict().items()}
    save_file(tensors, folder / filename, metadata={"format": "pt"})
    write_json(
        folder / INDEX,
        {
            "metadata": {"total_size": sum(t.nbytes for t in tensors.values())},
            "weight_map": dict.fromkeys(tensors, filename),
        },
    )
    return {p.name: {"size": p.stat().st_size, "sha256": sha256(p)} for p in folder.iterdir()}


@pytest.fixture
def starter(tmp_path, monkeypatch):
    pytest.importorskip("torchvision")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(1)
    base = tmp_path / "pretrained"
    files = make_base(base)
    spec = dict(MODELS["q35"], layers=4, experts=16, top_k=2, widths=list(range(2, 17, 2)))
    monkeypatch.setitem(MODELS, "q35", spec)
    monkeypatch.setattr(sources, "manifest", lambda key: files)
    monkeypatch.setitem(
        sources.BASES,
        "q35",
        {
            "repo": "fixture/q35",
            "revision": "0" * 40,
            "files": {n: files[n] for n in ("config.json", INDEX, "seed.safetensors")},
        },
    )
    return [
        "--model",
        "q35",
        "--base",
        str(base),
        "--assets",
        str(base),
        "--data",
        str(EXAMPLES / "starter.jsonl"),
        "--limit",
        "2",
        "--batch-size",
        "2",
        "--teacher-tokens",
        "4",
        "--probe-tokens",
        "3",
        "--context",
        "512",
        "--stride",
        "1",
        "--chunk",
        "2",
        "--steps",
        "2",
        "--device",
        "cpu",
        "--dtype",
        "float32",
    ]


def run(root, options, stage="all", *extra):
    main([stage, "--work-dir", str(root), *options, *extra])


def check_exports(root):
    full = root / "recovered"
    order = read_json(root / "order.json")["order"]
    assert verify(full)["experts"] == 16
    export("q35", full, root / "exports", [3, 10])
    export("q35", root / "exports/M10", root / "smaller", [3])
    compact = root / "exports/M3"
    assert verify(compact) == verify(root / "smaller/M3")
    for f in compact.iterdir():
        assert sha256(f) == sha256(root / "smaller/M3" / f.name)
    teacher = load_model(full, "q35", "cpu")
    student = load_model(compact, "q35", "cpu")
    with torch.inference_mode():
        for image in (None, EXAMPLES / "chart.png"):
            _, batch = inputs(compact, "q35", "Tallest bar?", image)
            with route("q35", routed_layers("q35", teacher), prefix(order, 3)):
                a = teacher(**batch, logits_to_keep=1, use_cache=False).logits
            b = student(**batch, logits_to_keep=1, use_cache=False).logits
            assert torch.isfinite(b).all()
            torch.testing.assert_close(a, b, rtol=0.01, atol=0.01)
            assert a.argmax() == b.argmax()
            assert student.generate(**batch, max_new_tokens=2).size(1) > batch["input_ids"].size(
                1
            )
    print("Direct and chained files match. Text and image logits agree.", flush=True)


def test_recover_and_resume(starter, tmp_path):
    root = tmp_path / "run"
    run(root, starter)
    assert len(read_json(root / "order.json")["transitions"]) == 7
    assert read_json(root / "history.json")[-1]["gradient_norm"] > 0
    check_exports(root)
    resumed = tmp_path / "resume"
    for stage in ("prepare", "teacher", "rank"):
        run(resumed, starter, stage)
    run(resumed, starter, "fit", "--stop-after", "1")
    assert not (resumed / "recovered").exists()
    run(resumed, starter, "fit", "--resume")
    assert read_json(root / "history.json") == read_json(resumed / "history.json")
    for f in (root / "recovered").glob("*.safetensors"):
        assert sha256(f) == sha256(resumed / "recovered" / f.name)
    print("Resuming from the first update reproduces the weights.", flush=True)


def test_cpu_one_step(starter, tmp_path):
    root = tmp_path / "run"
    base = Path(starter[starter.index("--base") + 1]) / "seed.safetensors"
    before = sha256(base)
    run(
        root,
        starter,
        "all",
        "--steps",
        "1",
        "--dtype",
        "bfloat16",
        "--fixed-lr",
        "0.000016",
        "--cpu-one-step",
    )
    assert sha256(base) == before
    assert read_json(root / "history.json")[0]["gradient_norm"] > 0
    check_exports(root)


def test_compare_local_exports(starter, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    from compare_prefix import compare_files, pair

    root = tmp_path / "local"
    run(root, starter)
    full = root / "recovered"
    export("q35", full, root / "exports", [3, 10])
    sub = root / "exports/M3"
    for image in (None, EXAMPLES / "chart.png"):
        compare_files(full, sub, "Tallest bar?", image)
        compare_files(full, sub, "Tallest bar?", image, match_router_shape=True)
    with pytest.raises(ValueError, match="own full"):
        pair(root / "exports/M10", sub)
    with pytest.raises(ValueError, match="smaller"):
        pair(full, full)


def test_independent_calibration_and_cache_mismatch(starter, tmp_path):
    import json

    root = tmp_path / "unaided"
    chart = tmp_path / "chart.png"
    chart.write_bytes((EXAMPLES / "chart.png").read_bytes())
    calibration = tmp_path / "calibration.jsonl"

    def write(text):
        calibration.write_text(
            json.dumps({"question": "<image> B?", "images": ["chart.png"], "response": text})
        )

    write("Yes</think>\nB")
    opts = [*starter, "--calibration-data", str(calibration)]
    run(root, opts)
    assert len(read_json(root / "inputs/rows.json")) == 2
    assert len(read_json(root / "calibration/rows.json")) == 1
    assert read_json(root / "order.json")["calibration_rows"] == 1
    write("No</think>\nC")
    with pytest.raises(SystemExit, match="2"):
        run(root, opts, "rank")
    # Chat control markers from a different conversation are rejected.
    write("Wrong<|im_start|></think>\nB")
    with pytest.raises(SystemExit, match="2"):
        run(tmp_path / "invalid", opts, "prepare")


def test_rank_never_replaces_an_existing_order(starter, tmp_path, monkeypatch):
    from nmoe.training import ordering

    original = [list(range(16)) for _ in range(4)]
    monkeypatch.setattr(ordering, "load_order", lambda _: original)
    for mode, other in (("rank", "release"), ("release", "rank")):
        root = tmp_path / mode
        run(root, starter, "prepare")
        run(root, starter, "rank", "--order", mode)
        path = root / "order.json"
        before = sha256(path)
        run(root, starter, "rank", "--order", mode)
        with pytest.raises(SystemExit, match="2"):
            run(root, starter, "rank", "--order", other)
        assert sha256(path) == before
        doc = read_json(path)
        doc["order"][0].reverse()
        write_json(path, doc)
        damaged = sha256(path)
        with pytest.raises(SystemExit, match="2"):
            run(root, starter, "rank", "--order", mode)
        assert sha256(path) == damaged


def test_corrupt_restart_and_cached_target(starter, tmp_path):
    root = tmp_path / "resume"
    run(root, starter, "all", "--stop-after", "1")
    shard = next((root / "checkpoints/step-000001/0").glob("*.safetensors"))
    raw = shard.read_bytes()
    shard.write_bytes(raw[:-1])
    with pytest.raises(SystemExit, match="2"):
        run(root, starter, "fit", "--resume")
    shard.write_bytes(raw)
    with pytest.raises(SystemExit, match="2"):
        run(root, starter, "fit", "--resume", "--fixed-lr", "0.0001")
    target = root / "teacher/00000.safetensors"
    target.write_bytes(target.read_bytes()[:-2])
    with pytest.raises(SystemExit, match="2"):
        run(root, starter, "fit", "--resume")
    assert not (root / "recovered").exists()


def test_two_process_launcher(starter, tmp_path):
    """Opt-in because this test starts two independent PyTorch workers several times."""
    import os
    import shutil
    import subprocess
    import sys

    from nmoe.catalog import HERE

    if os.getenv("NMOE_TEST_DISTRIBUTED") != "1":
        pytest.skip("Set NMOE_TEST_DISTRIBUTED=1 to test the torchrun launcher.")
    base = tmp_path / "pretrained"
    fixture = tmp_path / "fixture/nmoe"
    shutil.copytree(HERE, fixture, ignore=shutil.ignore_patterns("__pycache__"))
    write_json(fixture / "catalog.json", MODELS)
    write_json(fixture / "training/bases.json", sources.BASES)
    write_json(fixture / "manifests/q35.json", sources.manifest("q35"))
    env = dict(
        os.environ,
        PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        PYTHONPATH=str(fixture.parent),
        NPROC_PER_NODE="2",
        NNODES="1",
        STRATEGY="fsdp",
        HF_HUB_OFFLINE="1",
        HF_HOME=str(tmp_path / "cache"),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        TOKENIZERS_PARALLELISM="false",
    )

    def launch_run(root, *extra):
        result = subprocess.run(
            [
                "bash",
                str(EXAMPLES / "train.sh"),
                "all",
                "--work-dir",
                str(root),
                *starter,
                "--fixed-lr",
                "0.000016",
                "--timeout-minutes",
                "3",
                *extra,
            ],
            env=env,
            cwd=tmp_path,
            text=True,
            check=False,
            timeout=360,
        )
        assert result.returncode == 0

    continuous = tmp_path / "continuous"
    resumed = tmp_path / "resumed"
    before = sha256(base / "seed.safetensors")
    launch_run(continuous)
    launch_run(resumed, "--stop-after", "1")
    assert (resumed / "checkpoints/step-000001/1/files.json").is_file()
    launch_run(resumed, "--resume")
    assert before == sha256(base / "seed.safetensors")
    assert read_json(continuous / "history.json") == read_json(resumed / "history.json")
    for f in (continuous / "recovered").glob("*.safetensors"):
        assert sha256(f) == sha256(resumed / "recovered" / f.name)
    check_exports(resumed)
