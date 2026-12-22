"""Measure the process high-water mark for one offline CPU request.

Run this as a fresh Python process for each input. RSS includes resident file
mappings. This value cannot predict GPU memory or the RAM needed by another
workload, model loader or operating system.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from nmoe.catalog import model_id
from nmoe.checkpoint import read_json, sha256
from nmoe.inference import generate

CHART = Path(__file__).resolve().with_name("chart.png")
ARITHMETIC = "What is two plus three? Answer with just the number."
CHART_REQUEST = "Which bar is tallest? Answer with A, B or C only."


def rss_bytes(value, system):
    if system == "linux":
        return value * 1024
    if system == "darwin":
        return value
    raise ValueError("Use a fresh Linux or macOS Python process to measure CPU RSS.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Verified M<count> export")
    parser.add_argument("--mmap-ngram", action="store_true", help="Map n-gram rows on demand")
    parser.add_argument("--chart", action="store_true", help="Use the bundled chart")
    parser.add_argument("--reference-dir", type=Path, help="DeepSeek reference directory")
    args = parser.parse_args()
    if sys.platform not in ("linux", "darwin"):
        parser.error("This measurement supports Linux and macOS.")
    import resource

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    path = args.folder / "export_manifest.json"
    meta = read_json(path)
    model = meta["model"]
    if model == "ds41" and args.reference_dir is None:
        parser.error("DeepSeek requires --reference-dir. See docs/INFERENCE.md.")
    prompt = CHART_REQUEST if args.chart else ARITHMETIC
    limit = 256
    if model == "ds41":
        if not args.chart:
            prompt = "What is 2+3? Only give the number."
        limit = 12 if args.chart else 8
    file = CHART if args.chart else None
    answer = generate(
        args.folder,
        prompt,
        image=file,
        device="cpu",
        max_new_tokens=limit,
        reference_dir=args.reference_dir,
        mmap_ngram=args.mmap_ngram,
    )
    peak = rss_bytes(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, sys.platform)
    output = {
        "model": model_id(model),
        "experts": meta["experts"],
        "tensor_bytes": meta["tensor_bytes"],
        "export_manifest_sha256": sha256(path),
        "device": "cpu",
        "mmap_ngram": args.mmap_ngram,
        "platform": sys.platform,
        "peak_rss_bytes": peak,
        "input": "image" if file else "text",
        "image_sha256": sha256(file) if file else None,
        "prompt": prompt,
        "max_new_tokens": limit,
        "answer": answer,
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
