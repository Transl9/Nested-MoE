"""Compare an export to the released layouts, and to a real manifest when available.

Run from a source checkout. Checks are entirely offline. Only a trusted release
of this repository can serve as a reference for the hashes.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from nmoe.catalog import MODELS, kept_experts, model_id
from nmoe.checkpoint import INDEX, read_json, sha256
from nmoe.export import verify
from nmoe.hub import manifest

RESULTS = Path(__file__).resolve().parents[1] / "results"


def membership_hash(native_ids):
    # Layer indices follow the sequence of routed layers, starting at zero.
    obj = {str(i): row for i, row in enumerate(native_ids)}
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def registry():
    with (RESULTS / "layouts.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    records = {(r["model"], int(r["experts"])): r for r in rows}
    if len(records) != len(rows):
        raise ValueError("Duplicate layout in the registry.")
    return records


def cross_check(folder, *, fast=False):
    info = verify(folder, fast=fast)
    model = info["model"]
    info["model"] = model_id(model)
    if info.get("origin"):
        return {
            **info,
            "release_layout": "local recovery",
            "export_manifest_sha256": sha256(folder / "export_manifest.json"),
            "release_manifest": "local weights have no release reference",
        }
    n = info["experts"]
    spec = registry()[info["model"], n]
    index = read_json(folder / INDEX)["weight_map"]
    record_path = folder / "export_manifest.json"
    rec = read_json(record_path)
    files = manifest(model)
    if (
        info["tensor_bytes"] != int(spec["tensor_bytes"])
        or rec["shards"] != int(spec["shards"])
        or len(index) != int(spec["tensor_keys"])
        or membership_hash(rec["original_expert_ids"]) != spec["retained_ids_sha256"]
        or rec["source_index_sha256"] != files[INDEX]["sha256"]
    ):
        raise ValueError(
            "Layout, retained IDs or full checkpoint index differs from the release."
        )
    for name, digest in rec["sha256"].items():
        if (
            name not in ("config.json", INDEX)
            and not name.endswith(".safetensors")
            and files.get(name, {}).get("sha256") != digest
        ):
            raise ValueError(f"Unexpected release asset: {name}.")
    expected = spec["export_manifest_sha256"]
    fingerprint = sha256(record_path)
    if expected and fingerprint != expected:
        raise ValueError(
            "Manifest differs from the release example. Check the source and version."
        )
    return {
        **info,
        "release_layout": "matched",
        "export_manifest_sha256": fingerprint,
        "release_manifest": "matched" if expected else "no reference at this count",
    }


def audit_registry():
    """Recompute the selected expert sets using only the included orders."""
    records = registry()
    seen = 0
    for key, model in MODELS.items():
        for width in range(min(model["widths"]), model["experts"] + 1):
            r = records[model_id(key), width]
            if membership_hash(kept_experts(key, width)) != r["retained_ids_sha256"]:
                raise ValueError(
                    f"Selected experts differ at {model_id(key)} with {width} experts."
                )
            seen += 1
    if len(records) != seen:
        raise ValueError("Unexpected layouts in the registry.")
    return {"matched_selections": seen}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", help="Omit to check all layer memberships")
    cli.add_argument("--fast", action="store_true", help="Skip re-hashing large weight files")
    args = cli.parse_args()
    result = cross_check(args.folder, fast=args.fast) if args.folder else audit_registry()
    print(json.dumps(result, indent=2))
