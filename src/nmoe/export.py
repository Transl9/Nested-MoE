"""Physical export from a released or locally recovered Nested-MoE checkpoint."""

import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .catalog import check_widths, get_model, kept_experts, load_order, model_key
from .checkpoint import INDEX, read_header, read_json, sha256, stream_shard, write_json
from .layout import (
    check_config,
    compact,
    config_for_export,
    group_shards,
    routed_layout,
    transform,
)
from .provenance import LOCAL, ORDER, local_order

ASSETS = (
    "generation_config.json",
    "tokenizer_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "configuration.json",
    "chat_template.jinja",
    "chat_template.json",
    "tokenizer.json",
    "merges.txt",
    "vocab.json",
    "tiktoken.model",
    "LICENSE",
    "NOTICE",
    "README-tokenizer.md",
)
Q4_ASSETS = (
    "processing_qwen4.py",
    "encoding_qwen4.py",
    "tokenization_qwen4.py",
    "qwen4_detector.py",
)


def _source(model, src, parent_count=None):
    spec = get_model(model)
    config = read_json(src / "config.json")
    count = spec["experts"] if parent_count is None else parent_count
    check_config(model, config, count)
    if parent_count is None:
        if not (src / ORDER).is_file():
            raise ValueError(f"Missing {ORDER}. Use the full checkpoint from {spec['repo']}.")
        order = read_json(src / ORDER)
        if (order.get("model"), order.get("order")) != (spec["name"], load_order(model)):
            raise ValueError(
                "Wrong checkpoint or order. Each backbone has its own expert order."
            )
    mapping = read_json(src / INDEX)["weight_map"]
    by_file = group_shards(mapping)
    routed = routed_layout(model, mapping.keys(), count)
    assets = [a for a in ASSETS if (src / a).is_file()]
    required = ["tokenizer_config.json", "tokenizer.json"]
    if model == "q4":
        required = ["tokenizer_config.json", "tiktoken.model", *Q4_ASSETS]
        assets.extend(Q4_ASSETS)
    for name in required:
        if not (src / name).is_file():
            raise FileNotFoundError(f"Missing tokenizer asset {name}.")
    return config, by_file, routed, assets


def _convert(model, src, info, count, dest, progress, *, fetch=None, cache=None, parent=None):
    config, by_file, routed, assets = info
    spec = get_model(model)
    order = local_order(src, parent) if parent is not None else None
    if order is None:
        kept = kept_experts(model, count)
    else:
        kept = [sorted(row[:count]) for row in order]
        assets = [*assets, ORDER]
    source_count = spec["experts"] if parent is None else parent["experts"]
    if parent is None:
        remap = compact(kept)
    else:
        # A previous export stores experts in native ID order, not importance order.
        # Translate the new native prefix into the parent's compact slot numbers.
        slots = compact(parent["original_expert_ids"])
        remap = compact(
            [lookup[native] for native in row] for lookup, row in zip(slots, kept, strict=True)
        )
    output_map, checksums, total = {}, {}, 0
    for i, (filename, keys) in enumerate(by_file.items(), start=1):
        saved = cache.restore(filename, keys) if cache is not None else None
        if saved is None:
            path = src / filename if fetch is None else fetch(filename, src)
            before = path.stat()
            header, base = read_header(path, keys)
        else:
            header, checksum = saved
        out, spans, size = transform(header, routed, remap, source_count)
        if saved is not None:
            cache.reuse(filename, out, checksum)
        if out:
            if output_map.keys() & out.keys():
                raise ValueError("Duplicate keys across output shards.")
            output_map.update(dict.fromkeys(out, filename))
            total += size
            if dest is not None:
                checksums[filename] = (
                    checksum
                    if saved is not None
                    else stream_shard(path, base, dest / filename, out, spans)
                )
        if saved is None:
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError(f"Source changed during export: {filename}.")
            if cache is not None:
                cache.save(filename, header, base, checksums.get(filename))
            if fetch is not None:
                path.unlink()
        if progress:
            progress(count, i, len(by_file))
    routed_layout(model, output_map.keys(), count)
    summary = {
        "model": model,
        "experts": count,
        "top_k": spec["top_k"],
        "tensor_bytes": total,
        "shards": len(set(output_map.values())),
    }
    if dest is not None:
        write_json(dest / "config.json", config_for_export(config, model, count))
        write_json(dest / INDEX, {"metadata": {"total_size": total}, "weight_map": output_map})
        for name in assets:
            shutil.copyfile(src / name, dest / name)
        for name in ("config.json", INDEX, *assets):
            checksums[name] = sha256(dest / name)
        write_json(
            dest / "export_manifest.json",
            dict(
                **summary,
                **({"origin": LOCAL} if order is not None else {}),
                order_sha256=(spec if order is None else parent)["order_sha256"],
                source_index_sha256=(
                    sha256(src / INDEX) if parent is None else parent["source_index_sha256"]
                ),
                first_routed_layer=spec["dense"],
                original_expert_ids=kept,
                sha256=checksums,
            ),
        )
    return summary


def export(model, source, output, experts, *, dry_run=False, progress=None):
    """Build a new M<count> folder per requested width. Publish only complete folders.

    Dry runs read the index and shard headers and return exact tensor byte counts.
    Inputs may be a full checkpoint or a verified export wider than every requested count.
    When source is an existing M<count> export, model may be None to infer it from the
    verified export manifest.
    """
    if model is not None:
        model = model_key(model)
        widths = check_widths(model, experts)
    src = Path(source).resolve(strict=True)
    record = src / "export_manifest.json"
    parent = None
    if record.is_file():
        if record.is_symlink():
            raise ValueError("Unexpected linked export manifest.")
        parent = read_json(record)
        inferred = model_key(parent["model"])
        if model is None:
            model = inferred
            widths = check_widths(model, experts)
        elif inferred != model:
            raise ValueError("The source export belongs to a different model.")
        check_widths(model, [parent["experts"]])
        if max(widths) >= parent["experts"]:
            raise ValueError(
                f"Choose counts smaller than {parent['experts']}, or use a wider source. "
                "Removed experts cannot be recovered from a smaller export."
            )
        verify(src, fast=dry_run)
        if read_json(record) != parent:
            raise RuntimeError("Source manifest changed during verification.")
    elif model is None:
        raise ValueError("Supply --model when exporting from a full checkpoint.")
    info = _source(model, src, parent["experts"] if parent else None)
    if dry_run:
        return [_convert(model, src, info, b, None, progress, parent=parent) for b in widths]
    dest = Path(output).resolve()
    if src == dest or src in dest.parents:
        raise ValueError("Choose an output directory outside the source checkpoint.")
    dest.mkdir(parents=True, exist_ok=True)
    for count in widths:
        target = dest / f"M{count}"
        if os.path.lexists(target):
            raise FileExistsError(f"Refusing to replace {target}.")
    summaries = []
    for count in widths:
        target = dest / f"M{count}"
        with TemporaryDirectory(prefix=f".M{count}-", dir=dest) as temp:
            root = Path(temp) / "model"
            root.mkdir()
            summary = _convert(model, src, info, count, root, progress, parent=parent)
            if os.path.lexists(target):
                raise FileExistsError(f"Output appeared during export: {target}.")
            root.rename(target)
            summaries.append(summary)
    return summaries


def verify(directory, *, fast=False):
    """Check the layout and provenance. By default, re-hash every output file."""
    p = Path(directory)
    if not p.is_dir():
        raise FileNotFoundError(f"Export directory does not exist: {p}")
    manifest_path = p / "export_manifest.json"
    if not manifest_path.is_file():
        if (p / "config.json").is_file() and (p / ORDER).is_file():
            raise FileNotFoundError(
                f"Missing export_manifest.json in {p}. This looks like a full checkpoint; "
                "pass --model MODEL to verify a full source, or export a subnet with "
                "'nmoe export'."
            )
        raise FileNotFoundError(
            f"Not a valid Nested-MoE export directory (missing export_manifest.json): {p}"
        )
    record = read_json(manifest_path)
    model, count = record["model"], record["experts"]
    spec = get_model(model)
    check_widths(model, [count])
    order = local_order(p, record)
    if order is None:
        kept = kept_experts(model, count)
    else:
        kept = [sorted(row[:count]) for row in order]
        if count == spec["experts"] and record["source_index_sha256"] != sha256(p / INDEX):
            raise ValueError("Recovered source index changed.")
    if (
        not re.fullmatch(r"[0-9a-f]{64}", record.get("source_index_sha256", ""))
        or (order is None and record["order_sha256"] != spec["order_sha256"])
        or record["original_expert_ids"] != kept
        or record["top_k"] != spec["top_k"]
        or record["first_routed_layer"] != spec["dense"]
    ):
        raise ValueError("Manifest does not match the released order.")
    check_config(model, read_json(p / "config.json"), count)
    index = read_json(p / INDEX)
    mapping = index["weight_map"]
    by_file = group_shards(mapping)
    routed = routed_layout(model, mapping.keys(), count)
    allowed = set(by_file) | {INDEX, "config.json", *ASSETS}
    if order is not None:
        allowed.add(ORDER)
    if model == "q4":
        allowed.update(Q4_ASSETS)
    listed = set(record["sha256"])
    required = {INDEX, "config.json", "tokenizer_config.json", *by_file}
    required.update({"tiktoken.model", *Q4_ASSETS} if model == "q4" else {"tokenizer.json"})
    actual = {file.name for file in p.iterdir()} - {"export_manifest.json"}
    if listed - allowed or not required <= listed or actual != listed:
        raise ValueError("Unexpected or missing files in the export.")
    total = 0
    for name, keys in by_file.items():
        header, base = read_header(p / name, keys)
        for key in keys & routed.keys():
            if routed[key][1] is None and header[key]["shape"][:1] != [count]:
                raise ValueError(f"Wrong expert axis for {key}.")
        total += (p / name).stat().st_size - base
    if (
        total != record["tensor_bytes"]
        or total != index["metadata"]["total_size"]
        or len(by_file) != record["shards"]
    ):
        raise ValueError("Incorrect payload size or shard count.")
    for name, expected in record["sha256"].items():
        if (p / name).is_symlink():
            raise ValueError(f"Unexpected symlink in export: {name}.")
        if (not fast or name not in by_file) and sha256(p / name) != expected:
            raise ValueError(f"SHA-256 mismatch for {name}.")
    return {
        "model": model,
        "experts": count,
        "tensor_bytes": total,
        "hashed_weights": not fast,
        **(
            {"origin": LOCAL, "order_sha256": record["order_sha256"]}
            if order is not None
            else {}
        ),
    }
