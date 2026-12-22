"""Optional CPU integration test using the actual processors, never the model weights."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from nmoe.catalog import HERE, MODELS


@pytest.mark.parametrize("key", list(MODELS))
def test_backbone(key, tmp_path):
    if not os.getenv("NMOE_TEST_ASSETS"):
        pytest.skip("Set NMOE_TEST_ASSETS to a directory of local model folders.")
    if key == "ds41" and not os.getenv("NMOE_TEST_REFERENCE"):
        pytest.skip("Set NMOE_TEST_REFERENCE to the pinned DeepSeek inference directory.")
    env = dict(
        os.environ,
        PYTHONPATH=str(HERE.parent),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HOME=str(tmp_path / "cache"),
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        TOKENIZERS_PARALLELISM="false",
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
    )
    for k in ("NMOE_TEST_ASSETS", "NMOE_TEST_REFERENCE"):
        if env.get(k):
            env[k] = str(Path(env[k]).expanduser().resolve(strict=True))
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            str(Path(__file__).resolve().with_name("backbone_fixture.py")),
            key,
            str(tmp_path),
        ],
        check=True,
        env=env,
        cwd=tmp_path,
        timeout=1200,
    )
