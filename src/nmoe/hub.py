"""Download a single, verified release revision using the official Hub client."""

import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .catalog import HERE, check_widths, get_model, model_key, tensor_bytes
from .checkpoint import INDEX, read_json, sha256
from .export import _convert, _source
from .ranges import large_file


def manifest(model):
    model = model_key(model)
    return read_json(HERE / "manifests" / f"{model}.json")


def _check(path, info):
    if (
        path.is_symlink()
        or path.stat().st_size != info["size"]
        or sha256(path) != info["sha256"]
    ):
        raise ValueError(f"Checksum mismatch in {path.name}. Do not load this file.")


def verify_source(model, directory, *, fast=False):
    """Check a full local directory against the installed list. Ignore unrelated files."""
    model = model_key(model)
    src = Path(directory).expanduser().resolve(strict=True)
    files = manifest(model)
    for name, info in files.items():
        file = src / name
        if not file.is_file() or file.stat().st_size != info["size"]:
            raise ValueError(f"Missing source file or size mismatch for {name}.")
        if (not fast or not name.endswith(".safetensors")) and sha256(file) != info["sha256"]:
            raise ValueError(f"Source SHA-256 mismatch for {name}.")
    _source(model, src)
    return {"model": model, "files": len(files), "hashed_weights": not fast}


def _resolve(api, repo, revision, files):
    info = api.model_info(repo_id=repo, revision=revision, files_metadata=True)
    if not info.sha or not re.fullmatch("[0-9a-f]{40}", info.sha):
        raise ValueError("Expected a resolved Hub commit SHA.")
    if revision and re.fullmatch("[0-9a-fA-F]{40}", revision) and info.sha != revision.lower():
        raise ValueError("Resolved Hub commit differs from the requested revision.")
    upstream = {s.rfilename: s for s in (info.siblings or [])}
    for name, local in files.items():
        if name not in upstream:
            raise ValueError(
                f"Missing {name} in {repo} at {info.sha}. Check the release revision."
            )
        f = upstream[name]
        if f.size != local["size"] or (f.lfs and f.lfs.sha256 != local["sha256"]):
            raise ValueError(f"Unexpected Hub file {name}. Select the matching release.")
    return info.sha


def download(
    model,
    output=None,
    *,
    experts=None,
    revision="main",
    progress=None,
    resume=False,
    dry_run=False,
):
    """Fetch the original model, or export a single width one input shard at a time.

    Only files pinned in the installed manifest are downloaded. A failed full
    download can resume from the sibling .partial directory. Credentials use the
    standard Hub login. With resume=True a stream retains converted shards in a
    local partial folder until the complete export is ready. The Hub revision
    is resolved once before any payload I/O. A dry run reads metadata only.
    """
    try:
        from huggingface_hub import HfApi, hf_hub_download
        from huggingface_hub.errors import HfHubHTTPError
    except ImportError as e:
        raise RuntimeError(
            "Install the hub extra first: python -m pip install '.[hub]'"
        ) from e
    model = model_key(model)
    spec = get_model(model)
    if experts is None and resume:
        raise ValueError("Only streaming downloads need --resume. Supply --experts.")
    if experts is not None:
        check_widths(model, [experts])
    files = manifest(model)
    repo = spec["repo"]
    if not dry_run:
        if output is None or not str(output):
            raise ValueError("Provide an output directory or use --dry-run.")
        output = Path(output).expanduser().absolute()
        target = output if experts is None else output / f"M{experts}"
        if os.path.lexists(target):
            raise FileExistsError(f"Choose a new output. {target} already exists.")
    try:
        commit = _resolve(HfApi(), repo, revision, files)
    except HfHubHTTPError as e:
        raise RuntimeError(
            f"Cannot access {repo} at {revision}. Check availability, revision and Hub login."
        ) from e
    if dry_run:
        sizes = [m["size"] for m in files.values()]
        return {
            "model": model,
            "repo": repo,
            "revision": commit,
            "metadata_only": True,
            "input_files": len(files),
            "download_bytes": sum(sizes),
            "largest_input_bytes": max(sizes),
            "experts": experts if experts is not None else spec["experts"],
            "tensor_bytes": tensor_bytes(
                model, experts if experts is not None else spec["experts"]
            ),
        }
    target.parent.mkdir(parents=True, exist_ok=True)

    range_root = None

    def fetch(name, folder):
        if Path(name).name != name or name not in files:
            raise ValueError("Unexpected release filename.")
        path = folder / name
        if path.is_symlink():
            raise ValueError("Unexpected symlink in partial download.")
        if path.exists():
            _check(path, files[name])
            return path
        if large_file(
            repo, commit, path, files[name], partial_dir=range_root, verbose=progress is not None
        ):
            return path
        received = hf_hub_download(
            repo_id=repo, filename=name, revision=commit, local_dir=folder
        )
        if Path(received).resolve() != path.resolve():
            raise ValueError("Unexpected download destination.")
        _check(path, files[name])
        return path

    if experts is None:
        partial = target.with_name(f".{target.name}.{model}.{commit[:12]}.partial")
        if partial.is_symlink():
            raise ValueError("Unexpected partial download symlink.")
        partial.mkdir(exist_ok=True)
        extras = {p.name for p in partial.iterdir()} - set(files) - {".cache"}
        cache = partial / ".cache"
        if extras or cache.is_symlink():
            raise ValueError(f"Unexpected contents of {partial}. Use a fresh output.")
        for i, name in enumerate(files, 1):
            fetch(name, partial)
            if progress:
                progress(spec["experts"], i, len(files))
        _source(model, partial)
        # Leave the Hub client's bookkeeping separate from the model files.
        if cache.is_dir():
            for p in cache.iterdir():
                if p.name != "huggingface" or p.is_symlink():
                    raise ValueError("Unexpected cache entry in partial download.")
            shutil.rmtree(cache)
        if os.path.lexists(target):
            raise FileExistsError(target)
        partial.rename(target)
    else:
        with TemporaryDirectory(prefix=".nmoe-", dir=target.parent) as tmp:
            src, dest = Path(tmp) / "full", Path(tmp) / "subnet"
            src.mkdir()
            dest.mkdir()
            for name in files:
                if not name.endswith(".safetensors"):
                    fetch(name, src)
            info = _source(model, src)
            if resume:
                from .resume import ShardCache, progress_folder

                identity = [model, commit, experts, spec["order_sha256"]]
                with progress_folder(target, model, commit) as partial:
                    range_root = partial
                    cache = ShardCache(partial, dest, files, info[1], info[3], identity)
                    _convert(model, src, info, experts, dest, progress, fetch=fetch, cache=cache)
                    cache.finish(target)
            else:
                _convert(model, src, info, experts, dest, progress, fetch=fetch)
                if os.path.lexists(target):
                    raise FileExistsError(target)
                dest.rename(target)
    return {
        "model": model,
        "experts": experts or spec["experts"],
        "revision": commit,
        "path": str(target),
        "index_sha256": sha256(target / INDEX),
    }
