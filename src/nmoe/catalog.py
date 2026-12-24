"""Measured deployment points and the frozen expert orders used to export them."""

import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).parent
MODELS = json.loads((HERE / "catalog.json").read_text(encoding="utf-8"))
RESULTS = {m["id"]: m for m in json.loads((HERE / "results.json").read_text(encoding="utf-8"))}


# The short keys are part of the checksummed export and resume formats.
# Use the backbone name everywhere a human reads or selects a model.
def model_key(value):
    """Accept a model ID, the exact Hub repository, or a legacy checkpoint key."""
    if not isinstance(value, str):
        raise ValueError("A model ID must be a string.")  # noqa: TRY004
    if value in MODELS:
        return value
    for key, spec in MODELS.items():
        if value.casefold() in (spec["name"].casefold(), spec["repo"].casefold()):
            return key
    raise ValueError(f"Unknown model {value!r}. Run 'nmoe list' to see supported IDs.")


def model_id(key):
    return MODELS[model_key(key)]["name"]


def get_model(model):
    return MODELS[model_key(model)]


def check_widths(model, experts):
    spec = get_model(model)
    low, high = min(spec["widths"]), spec["experts"]
    widths = list(experts)
    if not widths or any(type(b) is not int or not low <= b <= high for b in widths):
        raise ValueError(
            f"Use integer expert counts from {low} to {high} for {model_id(model)}."
        )
    if len(set(widths)) != len(widths):
        raise ValueError("Supply each expert count once.")
    return widths


def load_order(model):
    model = model_key(model)
    spec = get_model(model)
    data = (HERE / "orders" / f"{model}.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != spec["order_sha256"]:
        raise ValueError("The expert order does not match this package.")
    order = json.loads(data)
    expected = list(range(spec["experts"]))
    if len(order) != spec["layers"] or any(sorted(r) != expected for r in order):
        raise ValueError("The release order must be a full permutation per routed layer.")
    return order


def kept_experts(model, count):
    """Native indices in compact storage order for each routed layer."""
    check_widths(model, [count])
    return [sorted(row[:count]) for row in load_order(model)]


def tensor_bytes(model, count):
    """One additional routed expert in *each* routed layer adds a fixed byte cost.

    Values come from native tensor layouts, including routing rows, scales and biases.
    This excludes file headers and does not estimate peak memory on a device.
    """
    spec = get_model(model)
    check_widths(model, [count])
    return spec["fixed_bytes"] + count * spec["bytes_per_additional_expert"]


def plan(model, experts=None, *, max_gib=None, per_gpu=False, any_count=False):
    """Look up scores and compute exact tensor payloads. Never interpolate scores."""
    model = model_key(model)
    spec = get_model(model)
    record = RESULTS[model]
    measured = {r["b"]: r for r in record["rows"]}
    if per_gpu and model != "q4":
        raise ValueError("Per-GPU load measurements are available for Qwen4-35B-A3B only.")
    if any_count and (max_gib is None or per_gpu):
        raise ValueError("Use --any-count with a total --max-gib weight limit only.")
    if max_gib is not None:
        if experts is not None:
            raise ValueError("Choose counts or a memory limit, not both.")
        if not math.isfinite(max_gib) or max_gib <= 0:
            raise ValueError("The memory limit must be finite and positive.")
        choices = [
            b
            for b, r in measured.items()
            if (r["gpu"] if per_gpu else r["tensor_bytes"] / 2**30) <= max_gib
        ]
        if any_count:
            choices = [
                n
                for n in range(min(spec["widths"]), spec["experts"] + 1)
                if tensor_bytes(model, n) / 2**30 <= max_gib
            ]
        if not choices:
            raise ValueError("No supported choice fits that limit.")
        experts = [max(choices)]
    full_bytes = tensor_bytes(model, spec["experts"])
    teacher = record["teacher"]
    widths = sorted(measured) if experts is None else check_widths(model, experts)
    rows = []
    for count in widths:
        row = measured.get(count, {})
        size = tensor_bytes(model, count)
        mean = row.get("y")
        rows.append(
            {
                "experts": count,
                "sampled_width": count in spec["widths"],
                "weight_gib": size / 2**30,
                "weight_saved_pct": 100 * (full_bytes - size) / full_bytes,
                "tensor_bytes": size,
                "download_bytes": spec["download_bytes"],
                "largest_shard_bytes": spec["largest_shard_bytes"],
                "mean": mean,
                "score_retained_pct": None if mean is None else 100 * mean / teacher,
                "pretrained_mean9": teacher,
                "load_gib_per_gpu": row.get("gpu"),
            }
        )
    return rows
