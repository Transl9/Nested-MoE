"""Command line for measurement lookup, export, and integrity checks."""

import argparse
import json
import sys

from . import __version__
from .arguments import add_model
from .catalog import MODELS, get_model, model_id, plan, tensor_bytes
from .export import export, verify


def parser():
    root = argparse.ArgumentParser(prog="nmoe", description=__doc__)
    root.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    verbs = root.add_subparsers(dest="verb", required=True)
    verbs.add_parser("list", help="show model IDs, top-k and Hub repositories")
    from . import memory

    memory.register(verbs)
    show = verbs.add_parser(
        "plan",
        help="show benchmark scores and savings, or select by total weight budget",
    )
    add_model(show)
    options = show.add_mutually_exclusive_group()
    options.add_argument(
        "--experts",
        type=int,
        nargs="+",
        help="expert counts per routed layer to inspect",
    )
    options.add_argument(
        "--max-gib", type=float, help="largest measured count within this total weight budget"
    )
    show.add_argument(
        "--per-gpu", action="store_true", help="apply the limit to Qwen4 TP=2 model load"
    )
    show.add_argument(
        "--any-count",
        action="store_true",
        help="consider unmeasured counts for a total weight budget",
    )
    show.add_argument("--json", action="store_true", help="print plan entries as JSON")
    get = verbs.add_parser("download", help="verify a full model or export as it downloads")
    add_model(get)
    get.add_argument(
        "--dry-run",
        action="store_true",
        help="check remote file metadata and report transfer sizes without fetching model files",
    )
    get.add_argument(
        "--output",
        help="new directory for a full checkpoint, or parent of M<count>",
    )
    get.add_argument(
        "--experts", type=int, help="store only this subnet. Downloads all source shards."
    )
    get.add_argument("--revision", default="main")
    get.add_argument(
        "--resume",
        action="store_true",
        help="with --experts, save and recheck converted shards across interrupted runs",
    )
    build = verbs.add_parser("export", help="export from a full or wider local checkpoint")
    add_model(
        build,
        required=False,
        description="Model ID from 'nmoe list'. Optional when --source is an existing M<count> export.",
    )
    build.add_argument(
        "--source", required=True, help="full checkpoint or a wider local M<count> export"
    )
    build.add_argument("--output", help="parent folder for new M<count> folders")
    build.add_argument(
        "--experts",
        required=True,
        type=int,
        nargs="+",
        help="expert counts per routed layer to export",
    )
    build.add_argument(
        "--dry-run", action="store_true", help="validate headers and count tensor bytes only"
    )
    run = verbs.add_parser("run", help="generate from a verified local export")
    run.add_argument("--source", required=True)
    run.add_argument("--prompt", required=True)
    run.add_argument("--reference-dir", help="Verified DeepSeek-V4.1-Flash reference folder")
    run.add_argument(
        "--mmap-ngram",
        action="store_true",
        help="Map the Qwen4 or Qwen3.8 n-gram table on CPU.",
    )
    run.add_argument(
        "--gpus",
        type=int,
        choices=[1, 2, 4, 8],
        help="use the explicit CUDA layout from nmoe memory",
    )
    run.add_argument("--profile", action="store_true", help="report CUDA memory peaks to stderr")
    run.add_argument("--image", help="path to a local image")
    run.add_argument("--max-new-tokens", type=int, default=256)
    run.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:0")
    run.add_argument(
        "--reasoning", action="store_true", help="enable reasoning on supported models"
    )
    check = verbs.add_parser("verify", help="validate exported files and checksums")
    check.add_argument("directory")
    add_model(
        check,
        required=False,
        description="Verify a full source against the release checksums for this model ID.",
    )
    check.add_argument("--fast", action="store_true", help="skip re-hashing shard payloads")
    return root


def _supports_unicode():
    encoding = sys.stdout.encoding or "utf-8"
    try:
        "┌─┬┐│├┼┤└┴┘—".encode(encoding)
        return True
    except (LookupError, UnicodeEncodeError):
        return False


def _number(value, decimals=2, *, missing="—"):
    return missing if value is None else f"{value:.{decimals}f}"


def _table(headers, rows, *, unicode_box=True):
    widths = [
        max(len(title), *(len(row[i]) for row in rows)) for i, title in enumerate(headers)
    ]
    tl, hz, tm, tr, vt, ml, mm, mr, bl, bm, br = (
        "┌─┬┐│├┼┤└┴┘" if unicode_box else "+-++|++++++"
    )

    def border(left, mid, right):
        return left + mid.join(hz * (w + 2) for w in widths) + right

    def line(cells):
        return (
            vt
            + vt.join(f" {cell:>{w}} " for cell, w in zip(cells, widths, strict=True))
            + vt
        )

    return "\n".join(
        [
            border(tl, tm, tr),
            line(headers),
            border(ml, mm, mr),
            *(line(row) for row in rows),
            border(bl, bm, br),
        ]
    )


def _progress(count, index, total):
    if index in (1, total) or index % 20 == 0:
        print(f"M{count}  {index}/{total} shards", file=sys.stderr, flush=True)


def _report(result):
    """Use public IDs in CLI output without changing on-disk manifests."""

    def entry(row):
        return {**row, "model": model_id(row["model"])}

    data = [entry(row) for row in result] if isinstance(result, list) else entry(result)
    print(json.dumps(data, indent=2))


def main(argv=None):
    root = parser()
    args = root.parse_args(argv)
    try:
        if args.verb == "list":
            width = max(len(spec["name"]) for spec in MODELS.values())
            print(f"{'Model ID':<{width}}  Experts  Top-k  Hugging Face repository")
            for spec in MODELS.values():
                print(
                    f"{spec['name']:<{width}}  {spec['experts']:>7}  {spec['top_k']:>5}  "
                    f"{spec['repo']}"
                )
        elif args.verb == "memory":
            from .memory import display

            display(args)
        elif args.verb == "plan":
            rows = plan(
                args.model,
                args.experts,
                max_gib=args.max_gib,
                per_gpu=args.per_gpu,
                any_count=args.any_count,
            )
            if args.json:
                print(json.dumps(rows, indent=2))
                return
            full_gib = tensor_bytes(args.model, get_model(args.model)["experts"]) / 2**30
            teacher = rows[0]["pretrained_mean9"]
            print(model_id(args.model))
            print(f"Full weights: {full_gib:.2f} GiB | Pretrained mean9: {teacher:.2f}")
            unicode_box = _supports_unicode()
            dash = "—" if unicode_box else "-"
            is_q4 = args.model == "q4"
            headers = [
                "Experts",
                "Weights (GiB)",
                "Saved (%)",
                "Mean9",
                "Retained (%)",
                "Sampled",
                *(["Load/GPU (GiB)"] if is_q4 else []),
            ]
            body = [
                [
                    str(row["experts"]),
                    _number(row["weight_gib"], missing=dash),
                    _number(row["weight_saved_pct"], 1, missing=dash),
                    _number(row["mean"], missing=dash),
                    _number(row["score_retained_pct"], 1, missing=dash),
                    "yes" if row["sampled_width"] else "no",
                    *([_number(row["load_gib_per_gpu"], missing=dash)] if is_q4 else []),
                ]
                for row in rows
            ]
            print(_table(headers, body, unicode_box=unicode_box))
            if is_q4:
                print(
                    "Load/GPU: BF16, TP=2, CPU n-gram table. Excludes KV cache, activations and graphs."
                )
            print(
                f"Download {rows[0]['download_bytes'] / 2**30:.2f} GiB. Largest input shard "
                f"{rows[0]['largest_shard_bytes'] / 2**30:.2f} GiB. Allow runtime headroom."
            )
            print("Rounded display. Use --json for exact bytes. A dash means no measurement.")
        elif args.verb == "download":
            from .hub import download

            if not args.dry_run and not args.output:
                root.error("Supply --output or use --dry-run.")

            _report(
                download(
                    args.model,
                    args.output,
                    experts=args.experts,
                    revision=args.revision,
                    resume=args.resume,
                    dry_run=args.dry_run,
                    progress=_progress,
                )
            )
        elif args.verb == "run":
            from .inference import generate

            print(
                generate(
                    args.source,
                    args.prompt,
                    image=args.image,
                    device=args.device,
                    max_new_tokens=args.max_new_tokens,
                    reasoning=args.reasoning,
                    reference_dir=args.reference_dir,
                    mmap_ngram=args.mmap_ngram,
                    gpus=args.gpus,
                    profile=args.profile,
                )
            )
        elif args.verb == "export":
            if not args.dry_run and not args.output:
                root.error("Supply --output or use --dry-run.")
            results = export(
                args.model,
                args.source,
                args.output,
                args.experts,
                dry_run=args.dry_run,
                progress=_progress,
            )
            _report(results)
        elif args.model:
            from .hub import verify_source

            _report(verify_source(args.model, args.directory, fast=args.fast))
        else:
            _report(verify(args.directory, fast=args.fast))
    except ImportError as exc:
        print(
            f"nmoe: error: {exc}. For generation, install a compatible PyTorch build "
            "and '.[infer,vision]'.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
        print(f"nmoe: error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
