"""The same stage implementations serve single-process and multi-node runs."""

import gc
import math
from pathlib import Path

import torch

from ..checkpoint import read_json
from ..provenance import digest
from . import inputs, ordering, sources, teacher
from .distributed import launch, save_json
from .fit import fit
from .model import load
from .weights import Weights


def _stage(args, world, root):
    recipe = None
    if world.primary:
        root.mkdir(parents=True, exist_ok=True)
        previous = read_json(root / "run.json") if (root / "run.json").exists() else {}
        data = inputs.data
        recipe = {
            "model": args.model,
            "assets": digest(sources.processor_files(args.model)),
            "data": data.describe(args.data, args.limit) if args.data else previous.get("data"),
            "calibration": data.describe(
                args.calibration_data, args.calibration_rows, calibration=True
            )
            if args.calibration_data
            else previous.get("calibration"),
        }
        if previous:
            if previous != recipe:
                raise ValueError("Data selection or model changed. Use a fresh --work-dir.")
            if not args.resume and args.stage in ("prepare", "all"):
                raise ValueError(
                    "Work directory already initialized. Use --resume or a new folder."
                )
        else:
            if any(root.iterdir()) or args.stage not in ("prepare", "all"):
                raise ValueError("Start with prepare or all in an empty work directory.")
            save_json(root / "run.json", recipe)
        if (root / "recovered").exists() and args.stage in ("fit", "all"):
            raise FileExistsError(
                "Recovered weights already exist. Use them with nmoe export or nmoe run."
            )
        if not (root / "inputs" / "rows.json").exists():
            sources.stage_assets(args.model, root / "assets", args.assets, args.asset_revision)
    return world.share(recipe)


def run(args):
    torch.manual_seed(42)
    root = args.work_dir.expanduser().resolve()
    with launch(args.device, args.strategy, args.timeout_minutes) as world:
        if args.cpu_offload and world.device.type != "cuda":
            raise ValueError("FSDP CPU offload requires CUDA.")
        if args.stage in ("fit", "all") and args.batch_size % world.size:
            raise ValueError("Global batch must be divisible by the world size.")
        config = _stage(args, world, root)
        ref = sources.reference_dir(args.reference_dir) if args.model == "ds41" else None
        with inputs.codec(args.model, root / "assets", ref) as reader:
            if args.stage in ("prepare", "all"):
                for folder, path, limit, source in (
                    ("inputs", args.data, args.limit, config["data"]),
                    (
                        "calibration",
                        args.calibration_data,
                        args.calibration_rows,
                        config["calibration"],
                    ),
                ):
                    if source and not (root / folder / "rows.json").exists():
                        if not path:
                            raise ValueError(
                                "Provide the original --calibration-data to finish preparation."
                            )
                        inputs.prepare(
                            root / folder,
                            reader,
                            path,
                            limit,
                            world,
                            source,
                            calibration=folder == "calibration",
                            context=args.context,
                        )
            if args.stage == "prepare":
                return
            rows = read_json(root / "inputs" / "rows.json")
            if args.stage in ("fit", "all") and args.batch_size > len(rows):
                raise ValueError("Reduce --batch-size to the number of available rows or less.")
            steps = args.steps or math.ceil(len(rows) / args.batch_size)
            if args.stage in ("fit", "all") and steps == 1 and args.fixed_lr is None:
                raise ValueError(
                    "The first scheduled learning rate is zero. For one step supply --fixed-lr."
                )
            t0 = sources.BASES[args.model]
            target = digest(
                {
                    "inputs": config,
                    "rows": digest(rows),
                    "base": t0["revision"],
                    "limit": args.teacher_tokens,
                    "dtype": args.dtype,
                    "attention": args.attention,
                }
            )
            calibration = (
                read_json(root / "calibration" / "rows.json") if config["calibration"] else None
            )
            selection = digest(
                {
                    "teacher": target,
                    "mode": args.order,
                    "limit": args.calibration_rows,
                    "calibration": digest(calibration),
                    "stride": args.stride,
                }
            )
            if args.stage == "rank" and args.order == "release":
                if world.primary:
                    ordering.original(args.model, root, selection)
                world.wait()
                return
            world.log(f"Checking pretrained files for {t0['repo']} at {t0['revision']}")
            base = sources.pretrained(args.model, args.base) if world.primary else None
            base = Path(world.share(str(base) if base is not None else None))
            options = {
                "dtype": getattr(torch, args.dtype),
                "attention": args.attention,
                "offload": args.cpu_offload,
                "checkpointing": args.checkpointing,
                "context": args.context,
            }
            with Weights(base, args.model) as weights:
                frozen = None
                if (
                    args.stage in ("teacher", "rank", "all")
                    and not (root / "teacher" / "rows.json").is_file()
                ):
                    frozen = load(weights, root / "assets", reader, world, fit=False, **options)
                    teacher.generate(
                        root, frozen, rows, args.teacher_tokens, args.context, target
                    )
                answers = read_json(root / "teacher" / "rows.json")
                if len(answers) != len(rows) or any(
                    item["teacher"] != target or any(item[k] != v for k, v in row.items())
                    for item, row in zip(answers, rows, strict=True)
                ):
                    raise ValueError(
                        "Cached teacher does not match the data or requested settings."
                    )
                if args.stage == "teacher":
                    return
                if args.stage in ("rank", "all") and not (root / "order.json").is_file():
                    if args.order == "release":
                        if world.primary:
                            ordering.original(args.model, root, selection)
                        world.wait()
                    else:
                        if frozen is None:
                            frozen = load(
                                weights, root / "assets", reader, world, fit=False, **options
                            )
                        ordering.collect(
                            root,
                            frozen,
                            (calibration or answers)[: args.calibration_rows],
                            args.stride,
                            selection,
                        )
                ordering.check(args.model, root, selection, args.order)
                if args.stage == "rank":
                    return
                del frozen
                gc.collect()
                if world.device.type == "cuda":
                    torch.cuda.empty_cache()
                if not args.resume and (root / "history.json").exists():
                    raise FileExistsError(
                        "A recovery has started. Use --resume or a new work directory."
                    )
                network = load(
                    weights,
                    root / "assets",
                    reader,
                    world,
                    fit=True,
                    cpu_one_step=args.cpu_one_step,
                    **options,
                )
                spec = {
                    "steps": steps,
                    "batch_size": args.batch_size,
                    "context": args.context,
                    "probe_tokens": args.probe_tokens,
                    "chunk": args.chunk,
                    "fixed_lr": args.fixed_lr,
                    "dtype": args.dtype,
                    "attention": args.attention,
                    "teacher_tokens": args.teacher_tokens,
                    "base": t0["repo"],
                    "revision": t0["revision"],
                    "checkpointing": args.checkpointing,
                    "cpu_one_step": args.cpu_one_step,
                }
                fit(
                    root,
                    network,
                    weights,
                    answers,
                    digest(answers),
                    spec,
                    resume=args.resume,
                    save_every=args.save_every,
                    stop_after=args.stop_after,
                )
