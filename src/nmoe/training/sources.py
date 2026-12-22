"""Resolve a pretrained network, never silently train on a recovered one."""

import shutil
from pathlib import Path

from ..catalog import get_model
from ..checkpoint import INDEX, read_json, sha256, write_json
from ..deepseek import FILES, REVISION
from ..export import ASSETS, Q4_ASSETS
from ..hub import manifest
from ..layout import group_shards

BASES = read_json(Path(__file__).with_name("bases.json"))


def pretrained(model, folder=None):
    info = BASES[model]
    if folder is None:
        from huggingface_hub import snapshot_download

        folder = snapshot_download(
            info["repo"], revision=info["revision"], allow_patterns=list(info["files"])
        )
    root = Path(folder).expanduser().resolve(strict=True)
    for name, item in info["files"].items():
        path = root / name
        if path.stat().st_size != item["size"] or sha256(path) != item["sha256"]:
            raise ValueError(
                f"Pretrained {name} differs from {info['repo']} at {info['revision']}. "
                "Supply the original base, before recovery or quantization changes."
            )
    index = read_json(root / INDEX)
    if set(group_shards(index["weight_map"])) | {INDEX, "config.json"} != info["files"].keys():
        raise ValueError("The pinned base index and file inventory differ.")
    return root


def processor_files(model):
    """Files needed for the exact tokenizer, model shape and image policy, without weights."""
    permitted = {"config.json", *ASSETS}
    if model == "q4":
        permitted.update(Q4_ASSETS)
    return {name: v for name, v in manifest(model).items() if name in permitted}


def _qwen35_asset(model, source, target):
    """Rebuild release metadata from the pinned upstream files, leaving the base intact."""
    if source.name in {
        "config.json", "generation_config.json", "preprocessor_config.json", "tokenizer_config.json"
    }:
        data = read_json(source)
        if source.name == "config.json":
            # Recovery skips the auxiliary multi-token prediction head.
            data["text_config"]["mtp_num_hidden_layers"] = 0
        write_json(target, data)
        return
    if source.name != "NOTICE":
        shutil.copyfile(source, target)
        return
    spec = get_model(model)
    repo = BASES[model]["repo"]
    notice = f"""Nested-MoE · {spec['name']}

Base model: {repo}
Upstream: https://huggingface.co/{repo}
This distribution includes a recovered checkpoint, an expert order and
associated model assets. The language-model weights were modified by
joint distillation at nested expert counts. A derived export may also
omit experts and compact the corresponding router and expert indices.
See LICENSE for the terms of the upstream model and assets.
"""
    target.write_bytes(notice.encode())


def stage_assets(model, dest, folder=None, revision="main"):
    """Build an isolated, allowlisted directory before enabling Qwen4's custom processor."""
    files = processor_files(model)
    if folder is None:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

        repo = get_model(model)["repo"]
        try:
            folder = snapshot_download(repo, revision=revision, allow_patterns=list(files))
        except (HfHubHTTPError, LocalEntryNotFoundError) as exc:
            raise ValueError(
                f"Cannot fetch processor files from {repo} at {revision}. "
                "Check access or provide the local files with --assets."
            ) from exc
    root = Path(folder).expanduser().resolve(strict=True)
    if dest.is_symlink() or dest.resolve() == root:
        raise ValueError("Use a separate, private directory for training assets.")
    dest.mkdir(parents=True, exist_ok=True)
    if any(p.is_symlink() or not p.is_file() for p in dest.iterdir()):
        raise ValueError("Expected regular files in the training asset directory.")
    base_config = BASES[model]["files"]["config.json"]["sha256"]
    upstream_qwen35 = (
        model in ("q35", "q122")
        and files["config.json"]["sha256"] != base_config
        and sha256(root / "config.json") == base_config
    )
    for name in files:
        target = dest / name
        if target.exists():
            continue
        if upstream_qwen35:
            _qwen35_asset(model, root / name, target)
        else:
            shutil.copyfile(root / name, target)
    check_assets(model, dest)


def check_assets(model, folder):
    files = processor_files(model)
    if {p.name for p in folder.iterdir()} != files.keys():
        raise ValueError("Training assets contain missing or extra files.")
    for name, entry in files.items():
        path = folder / name
        if (
            path.is_symlink()
            or path.stat().st_size != entry["size"]
            or sha256(path) != entry["sha256"]
        ):
            raise ValueError(f"Incorrect processor file {name} for {get_model(model)['name']}.")


def reference_dir(folder):
    if folder is not None:
        return Path(folder).expanduser().resolve(strict=True)
    from huggingface_hub import snapshot_download

    return (
        Path(
            snapshot_download(
                BASES["ds41"]["repo"],
                revision=REVISION,
                allow_patterns=[f"inference/{name}" for name in FILES],
            )
        )
        / "inference"
    )
