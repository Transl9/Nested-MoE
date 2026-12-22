"""An independent, checksummed lineage for locally recovered networks."""

import hashlib
import json

from .catalog import get_model
from .checkpoint import INDEX, read_json, sha256, write_json

ORDER = "expert_order.json"
LOCAL = "nested-moe/recovery-v1"


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def validate_order(model, order):
    spec = get_model(model)
    ids = list(range(spec["experts"]))
    if (
        not isinstance(order, list)
        or len(order) != spec["layers"]
        or any(
            not isinstance(row, list)
            or len(row) != len(ids)
            or any(type(i) is not int for i in row)
            or sorted(row) != ids
            for row in order
        )
    ):
        raise ValueError("Expected a complete native expert permutation per routed layer.")
    return order


def local_order(root, record):
    """Return the order only for a self-contained training checkpoint or its descendants."""
    if "origin" not in record:
        return None
    if record["origin"] != LOCAL:
        raise ValueError("Unknown checkpoint lineage.")
    path = root / ORDER
    if path.is_symlink() or sha256(path) != record["sha256"].get(ORDER):
        raise ValueError("Recovered expert order or training record changed.")
    info = read_json(path)
    if (info.get("model"), info.get("format")) != (record["model"], LOCAL):
        raise ValueError("Mismatched recovery model.")
    order = validate_order(record["model"], info["order"])
    if (
        digest(order) != record["order_sha256"]
        or info["source_index_sha256"] != record["source_index_sha256"]
        or info["order_sha256"] != record["order_sha256"]
        or not isinstance(info.get("training"), dict)
    ):
        raise ValueError("Mismatched recovery lineage, order, or source index.")
    return order


def write_recovery(root, model, order, training, files):
    """Seal a new full-width network in native ID order. Never claim a release digest."""
    spec = get_model(model)
    validate_order(model, order)
    index = read_json(root / INDEX)
    common = {
        "model": model,
        "order_sha256": digest(order),
        "source_index_sha256": sha256(root / INDEX),
    }
    write_json(root / ORDER, dict(**common, format=LOCAL, order=order, training=training))
    if {"export_manifest.json", ORDER}.intersection(files):
        raise ValueError("Reserved file in training output.")
    write_json(
        root / "export_manifest.json",
        dict(
            **common,
            origin=LOCAL,
            experts=spec["experts"],
            top_k=spec["top_k"],
            tensor_bytes=index["metadata"]["total_size"],
            shards=len(set(index["weight_map"].values())),
            first_routed_layer=spec["dense"],
            original_expert_ids=[list(range(spec["experts"])) for _ in order],
            sha256={**files, ORDER: sha256(root / ORDER)},
        ),
    )
