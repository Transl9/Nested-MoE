"""Weight placement from native shard headers. No runtime memory is inferred."""

import math
import re

from .arguments import add_model
from .catalog import HERE, check_widths, get_model, model_id, model_key, plan, tensor_bytes
from .checkpoint import read_json

GIB = 2**30
LAYOUTS = read_json(HERE / "memory.json")


def block_sizes(model, entries):
    """Summarize full-width safetensors entries as fixed and per-block byte counts."""
    model = model_key(model)
    spec = get_model(model)
    if model == "ds41":
        raise ValueError("Use the pinned DeepSeek converter to calculate rank sizes.")
    blocks = [0] * (spec["dense"] + spec["layers"])
    extra = 0
    ngram = [0] * len(blocks)
    fixed_cast = [0] * len(blocks)
    router_cast = [0] * len(blocks)
    for name, info in entries:
        start, end = info["data_offsets"]
        layer = re.match(r"model\.language_model\.layers\.(\d+)\.", name)
        if layer is None:
            extra += end - start
            continue
        i = int(layer[1])
        blocks[i] += end - start
        # Transformers loads GLM hyper-connection projections in BF16 and routers in FP32.
        if model == "glm":
            if name.endswith((".hc_attn_fn", ".hc_ffn_fn")):
                if info["dtype"] != "F32":
                    raise ValueError("Unexpected GLM hyper-connection dtype.")
                fixed_cast[i] -= (end - start) // 2
            elif name.endswith(".mlp.gate.weight"):
                if info["dtype"] != "BF16" or info["shape"][0] != spec["experts"]:
                    raise ValueError("Unexpected GLM router representation.")
                router_cast[i] = (end - start) // spec["experts"]
        if ".ngram_embedding.shard_" in name:
            ngram[i] += end - start
    if sum(blocks) + extra != tensor_bytes(model, spec["experts"]):
        raise ValueError("Header bytes disagree with this release.")
    changes = {}
    if model == "glm":
        dense = spec["dense"]
        if (
            fixed_cast[0] >= 0
            or len(set(fixed_cast)) != 1
            or any(router_cast[:dense])
            or router_cast[dense] <= 0
            or len(set(router_cast[dense:])) != 1
        ):
            raise ValueError("Inconsistent GLM casting costs across layers.")
        changes = {"cast_per_block": fixed_cast[0], "cast_per_expert": router_cast[dense]}
    return {
        **changes,
        "outside": extra,
        "blocks": blocks,
        "ngram": {str(i): b for i, b in enumerate(ngram) if b},
    }


def _partition(blocks, outside, gpus):
    """Minimize the largest contiguous stage, keeping non-decoder tensors on card zero."""

    def split(limit):
        sizes = [outside]
        placement = []
        for size in blocks:
            if sizes[-1] + size > limit:
                sizes.append(0)
            placement.append(len(sizes) - 1)
            sizes[-1] += size
        return sizes, placement

    left, right = max(outside, *blocks), outside + sum(blocks)
    while left < right:
        middle = (left + right) // 2
        if len(split(middle)[0]) <= gpus:
            right = middle
        else:
            left = middle + 1
    sizes, placement = split(left)
    return sizes + [0] * (gpus - len(sizes)), placement


def placement(model, count, gpus=1, mmap_ngram=False):
    """Estimated tensor bytes on each GPU. No KV cache, staging or workspaces."""
    model = model_key(model)
    spec = get_model(model)
    check_widths(model, [count])
    if type(gpus) is not int or gpus not in (1, 2, 4, 8):
        raise ValueError("Choose 1, 2, 4 or 8 GPUs.")
    layout = LAYOUTS[model]
    if mmap_ngram and not layout.get("ngram"):
        raise ValueError("CPU n-gram placement applies to Qwen4 and Qwen3.8 only.")
    host = 0
    cast = 0
    if model == "ds41":
        if count % gpus:
            raise ValueError("The native DeepSeek tensor split must divide the expert count.")
        fixed, delta = layout["tp"][str(gpus)]
        stages = [fixed + count * delta] * gpus
        kind, mapping = "native-tp", None
    else:
        delta, rem = divmod(spec["bytes_per_additional_expert"], spec["layers"])
        if rem:
            raise ArithmeticError("Routed layers have unequal sizes.")
        fixed = layout.get("cast_per_block", 0)
        routers = count * layout.get("cast_per_expert", 0)
        blocks = [size + fixed for size in layout["blocks"]]
        cast = len(blocks) * fixed + spec["layers"] * routers
        for i in range(spec["dense"], len(blocks)):
            blocks[i] += routers - delta * (spec["experts"] - count)
        if mmap_ngram:
            for index, size in layout["ngram"].items():
                blocks[int(index)] -= size
                host += size
        stages, mapping = _partition(blocks, layout["outside"], gpus)
        if sum(stages) + host != tensor_bytes(model, count) + cast:
            raise ArithmeticError("Placement and header sizes disagree.")
        kind = "decoder-layers"
    return {
        "placement": kind,
        "gpu_tensor_bytes": stages,
        "dtype_adjustment_bytes": cast,
        "largest_gpu_gib": max(stages) / GIB,
        "host_table_bytes": host,
        "layer_devices": mapping,
    }


def estimates(
    model, experts=None, *, gpus=1, mmap_ngram=False, gib=None, reserve=0.0, any_count=False
):
    """Within a user-supplied allowance, prefer the widest eligible prefix."""
    if (
        not math.isfinite(reserve)
        or reserve < 0
        or (gib is not None and (not math.isfinite(gib) or gib <= reserve))
    ):
        raise ValueError("Supply finite positive capacity and a smaller nonnegative reserve.")
    model = model_key(model)
    spec = get_model(model)
    if type(gpus) is not int or gpus not in (1, 2, 4, 8):
        raise ValueError("Choose 1, 2, 4 or 8 GPUs.")
    if any_count:
        if experts is not None or gib is None:
            raise ValueError("Use --any-count with --gib and without --experts.")
        experts = [
            n
            for n in range(min(spec["widths"]), spec["experts"] + 1)
            if model != "ds41" or not n % gpus
        ]
    candidates = []
    rows = []
    for row in plan(model, experts):
        memory = placement(model, row["experts"], gpus, mmap_ngram)
        candidates.append((row, memory))
        if gib is not None and memory["largest_gpu_gib"] + reserve > gib:
            continue
        rows.append({**row, **memory, "reserve_gib": reserve})
    if not rows:
        if gib is None or not candidates:
            raise ValueError("No supported placement within this weight allowance.")
        available = gib - reserve
        min_gpu = min(m["largest_gpu_gib"] for _, m in candidates)
        if not mmap_ngram and LAYOUTS[model].get("ngram"):
            alt = [(r, placement(model, r["experts"], gpus, True)) for r, _ in candidates]
            host_gib = alt[0][1]["host_table_bytes"] / GIB
            fitting = [
                (r["experts"], m["largest_gpu_gib"])
                for r, m in alt
                if m["largest_gpu_gib"] + reserve <= gib
            ]
            if fitting:
                best_n, best_gib = max(fitting, key=lambda item: item[0])
                raise ValueError(
                    f"No supported placement fits the available {available:.2f} GiB of GPU "
                    f"memory. Try --mmap-ngram to place the {host_gib:.2f} GiB n-gram table "
                    f"in host memory (fits up to {best_n} experts, {best_gib:.2f} GiB of "
                    "GPU weights)."
                )
            min_alt = min(m["largest_gpu_gib"] for _, m in alt)
            raise ValueError(
                f"No supported placement fits the available {available:.2f} GiB of GPU "
                f"memory. Smallest candidate needs {min_gpu:.2f} GiB of GPU weights, or "
                f"{min_alt:.2f} GiB with --mmap-ngram ({host_gib:.2f} GiB host memory)."
            )
        raise ValueError(
            f"No supported placement fits the available {available:.2f} GiB of GPU memory "
            f"(smallest candidate needs {min_gpu:.2f} GiB of GPU weights)."
        )
    return [max(rows, key=lambda r: r["experts"])] if gib is not None else rows


def device_map(model, count, gpus, mmap_ngram=False):
    model = model_key(model)
    if model == "ds41":
        raise ValueError("Use the DeepSeek native converter for GPU inference.")
    stages = placement(model, count, gpus, mmap_ngram)["layer_devices"]
    language = "model.language_model."
    last = "hyper_connection_mixer" if model in ("q4", "q38") else "norm"
    return {
        "model.visual": 0,
        "lm_head": 0,
        language + "embed_tokens": 0,
        language + ("hc_head" if model == "glm" else "rotary_emb"): 0,
        language + last: 0,
        **{language + f"layers.{i}": d for i, d in enumerate(stages)},
    }


def register(verbs):
    show = verbs.add_parser(
        "memory",
        help="estimate per-GPU weight placement and select under VRAM headroom",
    )
    add_model(show)
    show.add_argument(
        "--experts",
        type=int,
        nargs="+",
        help="expert counts per routed layer to estimate (with --gib, pick the largest that fits)",
    )
    show.add_argument(
        "--gpus",
        type=int,
        default=1,
        choices=[1, 2, 4, 8],
        help="number of GPUs for static layer split or DeepSeek TP (default: 1)",
    )
    show.add_argument(
        "--mmap-ngram", action="store_true", help="keep the Qwen n-gram table on CPU"
    )
    show.add_argument(
        "--gib", type=float, help="largest eligible prefix under this per-card budget"
    )
    show.add_argument("--reserve-gib", type=float, default=0, help="per-card runtime allowance")
    show.add_argument(
        "--any-count",
        action="store_true",
        help="search all supported expert counts instead of benchmarked sizes only",
    )
    show.add_argument(
        "--json",
        action="store_true",
        help="print full placement estimates and exact byte counts as JSON",
    )


def display(args):
    import json

    rows = estimates(
        args.model,
        args.experts,
        gpus=args.gpus,
        mmap_ngram=args.mmap_ngram,
        gib=args.gib,
        reserve=args.reserve_gib,
        any_count=args.any_count,
    )
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print(f"{model_id(args.model)} • {args.gpus} GPU(s) • {rows[0]['placement']} • GiB")
    print("Experts   Checkpoint   Host table   Largest GPU   + reserve   Mean / 9")
    for row in rows:
        peak = row["largest_gpu_gib"]
        quality = "—" if row["mean"] is None else f"{row['mean']:.2f}"
        print(
            f"{row['experts']:7d}   {row['weight_gib']:10.2f}   "
            f"{row['host_table_bytes'] / GIB:10.2f}   {peak:11.2f}   "
            f"{peak + row['reserve_gib']:9.2f}   {quality:>8s}"
        )
    print("Weight estimates only. Reserve space for KV cache, activations, CUDA and workspaces.")
    if args.model == "glm":
        print("GLM includes FP32 routers and BF16 hyper-connection projections after loading.")
    if args.model == "q4":
        print(
            "For observed Qwen4 TP=2 loads with CPU lookup, use nmoe plan --model Qwen4-35B-A3B."
        )
