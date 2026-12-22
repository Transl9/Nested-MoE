"""Run the real download, export, verification and generation commands entirely on CPU.

The toy Hub serves a freshly initialized 40-layer Qwen3.5 with a 64-token
alphabet. Only a temporary copy of the package knows the fixture checksums.
The installed package and the checkout retain their real release manifests.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from loopback import serve

from nmoe.catalog import HERE, MODELS, kept_experts
from nmoe.checkpoint import sha256
from nmoe.inference import inputs, load_model
from nmoe.training.native_qwen import subnet


def test_offline_cli(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from compare_prefix import tiny_checkpoint

    torch.manual_seed(43)
    torch.set_num_threads(1)
    source = tmp_path / "random"
    tiny_checkpoint(source)
    files = {p.name: {"size": p.stat().st_size, "sha256": sha256(p)} for p in source.iterdir()}
    pkg = tmp_path / "fixture/nmoe"
    shutil.copytree(HERE, pkg, ignore=shutil.ignore_patterns("__pycache__"))
    (pkg / "manifests/q35.json").write_text(json.dumps(files))
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("HF_", "HUGGINGFACE_", "HUGGING_FACE_", "TRANSFORMERS_"))
    }
    env.update(
        PYTHONPATH=str(pkg.parent),
        HF_HOME=str(tmp_path / "home"),
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_XET="1",
        NO_PROXY="127.0.0.1",
        no_proxy="127.0.0.1",
        OMP_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )

    def cli(*args):
        print("nmoe", *args, flush=True)
        p = subprocess.run(
            [sys.executable, "-m", "nmoe", *args],
            check=False,
            cwd=tmp_path,
            env=env,
            timeout=150,
            text=True,
            capture_output=True,
        )
        assert p.returncode == 0, p.stderr[-1400:]
        return p.stdout.strip()

    calls = []
    with serve(MODELS["q35"]["repo"], source, files, calls, "/test") as url:
        env["HF_ENDPOINT"] = url
        receipt = cli("download", "--model", "Qwen3.5-35B-A3B", "--output", "full")
        assert json.loads(receipt)["model"] == "Qwen3.5-35B-A3B"
    assert sorted(f for method, f in calls if method == "GET") == sorted(files)
    print(f"Received and checked {len(files)} synthetic files from localhost.")
    env["HF_HUB_OFFLINE"] = "1"
    cli(
        "export",
        "--model",
        "Qwen3.5-35B-A3B",
        "--source",
        "full",
        "--experts",
        "77",
        "128",
        "--output",
        "out",
    )
    (tmp_path / "full").rename(tmp_path / "unavailable")
    cli(
        "export",
        "--model",
        "Qwen3.5-35B-A3B",
        "--source",
        "out/M128",
        "--experts",
        "77",
        "--output",
        "smaller",
    )
    for file in (tmp_path / "out/M77").iterdir():
        assert sha256(file) == sha256(tmp_path / "smaller/M77" / file.name)
    print("Direct export and 128 → 77 are byte-identical.")
    info = json.loads(cli("verify", "smaller/M77"))
    assert info["model"] == "Qwen3.5-35B-A3B"
    assert info["hashed_weights"] and info["experts"] == 77
    prompt = "mdh"
    reply = cli(
        "run",
        "--source",
        "smaller/M77",
        "--device",
        "cpu",
        "--prompt",
        prompt,
        "--max-new-tokens",
        "4",
    )

    # Compare the decoded output with the original model routed only to the chosen experts.
    tokenizer, batch = inputs(source, "q35", prompt)
    assert batch["input_ids"].tolist() == [[16, 7, 11]]
    model = load_model(source, "q35", "cpu")
    with torch.inference_mode(), subnet(model, kept_experts("q35", 77)):
        seq = model.generate(**batch, do_sample=False, max_new_tokens=4)
    expected = tokenizer.decode(seq[0, 3:], skip_special_tokens=True).strip()
    assert reply and reply == expected
    print("Greedy generation matches the restricted 40-layer model.")
