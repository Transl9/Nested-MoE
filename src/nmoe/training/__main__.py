"""Rebuild Nested-MoE from a pretrained base and local image questions with PyTorch or torchrun."""

import argparse
import math
import os
from pathlib import Path

from ..arguments import add_model


def parser():
    p = argparse.ArgumentParser(prog="nmoe-train", description=__doc__)
    p.add_argument("stage", choices=["prepare", "teacher", "rank", "fit", "all"])
    add_model(p)
    p.add_argument(
        "--work-dir", type=Path, required=True, help="private shared storage for this run"
    )
    base = p.add_mutually_exclusive_group()
    base.add_argument("--base", type=Path, help="original, unmodified pretrained snapshot")
    base.add_argument(
        "--download-base", action="store_true", help="fetch all pinned upstream weight files"
    )
    p.add_argument(
        "--assets",
        type=Path,
        help="Local Nested-MoE assets or a pinned Qwen3.5 snapshot. Defaults to the Hub.",
    )
    p.add_argument("--asset-revision", default="main")
    p.add_argument("--reference-dir", type=Path, help="DeepSeek upstream inference folder")
    p.add_argument("--data", type=Path, help="local JSONL file with image questions")
    p.add_argument("--limit", type=int, help="use the first N questions")
    p.add_argument(
        "--order",
        choices=["rank", "release"],
        default="rank",
        help="rank from traces or reuse the released order",
    )
    p.add_argument(
        "--calibration-data",
        type=Path,
        help="optional separate JSONL of image questions and response continuations",
    )
    p.add_argument("--calibration-rows", type=int, default=300)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--context", type=int, default=49152)
    p.add_argument("--teacher-tokens", type=int, default=32768)
    p.add_argument("--probe-tokens", type=int, default=16384)
    p.add_argument(
        "--steps", type=int, help="default is one epoch rounded up to a full global batch"
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="global number of prompts per optimizer update",
    )
    p.add_argument(
        "--fixed-lr", type=float, help="override warmup and cosine decay for a diagnostic run"
    )
    p.add_argument(
        "--chunk", type=int, default=128, help="prediction positions per full-vocabulary tile"
    )
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    p.add_argument("--attention", choices=["eager", "sdpa"], default="eager")
    p.add_argument("--strategy", choices=["replicated", "fsdp"], default="replicated")
    p.add_argument(
        "--cpu-one-step",
        action="store_true",
        help="one CPU BF16 diagnostic with tiled FP32 AdamW and no persistent moments",
    )
    p.add_argument(
        "--cpu-offload",
        action="store_true",
        help="offload FSDP parameters, gradients and optimizer state",
    )
    p.add_argument(
        "--no-checkpointing",
        dest="checkpointing",
        action="store_false",
        help="disable activation recomputation",
    )
    p.add_argument("--timeout-minutes", type=int, default=180)
    p.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="write a restart every N steps, zero disables periodic saves",
    )
    p.add_argument(
        "--stop-after", type=int, help="save a restart and exit after this absolute update"
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="reuse compatible completed data, ranking passes and latest restart",
    )
    return p


def validate(args):
    if args.stage in ("prepare", "all") and args.data is None:
        raise ValueError(
            "Provide --data with local JSONL questions, e.g. examples/starter.jsonl."
        )
    if args.calibration_data is not None and args.order == "release":
        raise ValueError("Use --order rank with --calibration-data.")
    needs_base = args.stage != "prepare" and not (
        args.stage == "rank" and args.order == "release"
    )
    if needs_base and args.base is None and not args.download_base:
        raise ValueError("Supply --base or explicitly select --download-base.")
    if args.cpu_one_step and (
        args.device != "cpu"
        or args.dtype != "bfloat16"
        or args.strategy != "replicated"
        or args.stage not in ("fit", "all")
        or args.steps != 1
        or not args.fixed_lr
        or args.save_every
        or args.stop_after
        or int(os.environ.get("WORLD_SIZE", "1")) != 1
    ):
        raise ValueError(
            "--cpu-one-step requires fit or all in a single CPU process, bfloat16, --steps 1, "
            "--fixed-lr and no restart writes."
        )
    if args.cpu_offload and (args.strategy != "fsdp" or args.device == "cpu"):
        raise ValueError("--cpu-offload requires CUDA FSDP.")
    if args.reference_dir is not None and args.model != "ds41":
        raise ValueError("--reference-dir applies to DeepSeek-V4.1-Flash only.")
    if args.model == "ds41" and args.attention != "eager":
        raise ValueError("DeepSeek uses its native sparse attention path.")
    for key in (
        "limit",
        "steps",
        "calibration_rows",
        "stride",
        "batch_size",
        "chunk",
        "context",
        "teacher_tokens",
        "probe_tokens",
        "timeout_minutes",
        "stop_after",
    ):
        value = getattr(args, key)
        if value is not None and value < 1:
            raise ValueError(f"{key} must be positive.")
    if args.fixed_lr is not None and not (math.isfinite(args.fixed_lr) and args.fixed_lr > 0):
        raise ValueError("Use a finite positive learning rate.")
    if args.save_every < 0 or args.context <= max(args.teacher_tokens, args.probe_tokens):
        raise ValueError("Check context window and checkpoint interval.")


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        validate(args)
        from .pipeline import run

        old = os.umask(0o077)
        try:
            run(args)
        finally:
            os.umask(old)
    except ImportError as e:
        p.error(f"{e}. Install the train extra in a compatible PyTorch environment.")
    except (ValueError, OSError, ArithmeticError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
