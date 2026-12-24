"""Persist complete, verified output shards while streaming from a pinned revision."""

import os
from contextlib import contextmanager

from . import ranges
from .checkpoint import INDEX, read_header, read_json, sha256, validate_header, write_json


@contextmanager
def progress_folder(target, model, commit):
    """Prevent two streams from updating the same set of receipts concurrently."""
    try:
        from filelock import FileLock, Timeout
    except ImportError as e:
        raise RuntimeError(
            "Install the hub extra first: python -m pip install '.[hub]'"
        ) from e

    root = target.with_name(f".{target.name}.{model}.{commit[:12]}.partial")
    lock = root / ".lock"
    if root.is_symlink() or lock.is_symlink():
        raise ValueError("Unexpected linked progress folder or lock.")
    root.mkdir(mode=0o700, exist_ok=True)
    try:
        with FileLock(str(lock), timeout=0):
            if os.path.lexists(target):
                raise FileExistsError(target)
            yield root
    except Timeout as e:
        raise RuntimeError(f"Another download is using {root}.") from e
    lock.unlink(missing_ok=True)
    root.rmdir()


class ShardCache:
    """A local, trusted workspace. No unverified or partial input is ever reused."""

    def __init__(self, root, scratch, files, by_file, assets, identity):
        self.root = root
        self.ready = root / "ready"
        self.scratch = scratch
        self.files = files
        self.identity = identity
        self.names = set(by_file)
        self.receipts = {n + ".json" for n in self.names}
        ranged = {n + ".ranges" for n in self.names if files[n]["size"] > ranges.HTTP_LIMIT}
        allowed_progress = self.receipts | ranged
        self.metadata = {"config.json", INDEX, "export_manifest.json", *assets}
        if self.ready.is_symlink():
            raise ValueError("Unexpected symlink in download progress.")
        self.ready.mkdir(exist_ok=True)
        for p in root.iterdir():
            if p == self.ready or p.name == ".lock":
                continue
            if p.is_symlink() or not p.is_file() or p.name not in allowed_progress:
                raise ValueError(f"Unexpected progress file: {p.name}")
        allowed = self.names | self.metadata
        for p in self.ready.iterdir():
            if p.is_symlink() or not p.is_file() or p.name not in allowed:
                raise ValueError(f"Unexpected staged file: {p.name}")
            if p.name in self.names and not (root / (p.name + ".json")).is_file():
                raise ValueError(f"Missing receipt for {p.name}.")

    def _identity(self, name):
        return [1, *self.identity, name, self.files[name]["sha256"]]

    def restore(self, name, keys):
        receipt = self.root / (name + ".json")
        if not receipt.exists():
            return None
        data = read_json(receipt)
        if data["identity"] != self._identity(name):
            raise ValueError(f"Wrong cached model, expert order or revision for {name}.")
        path = self.ready / name
        # A crash between the two renames in save() leaves a receipt without its file.
        if data["output"] and not path.exists():
            return None
        header = data["header"]
        validate_header(header, keys, self.files[name]["size"] - data["base"])
        return header, data["output"]

    def reuse(self, name, out, checksum):
        path = self.ready / name
        if bool(out) != bool(checksum) or bool(out) != path.exists():
            raise ValueError(f"Inconsistent progress for {name}.")
        if out and (read_header(path, set(out))[0] != out or sha256(path) != checksum):
            raise ValueError(f"Cached output mismatch for {name}. Use a fresh destination.")

    def save(self, name, header, base, checksum):
        receipt = self.scratch / "receipt.json"
        write_json(
            receipt,
            {
                "identity": self._identity(name),
                "header": header,
                "base": base,
                "output": checksum,
            },
        )
        receipt.replace(self.root / (name + ".json"))
        if checksum:
            (self.scratch / name).rename(self.ready / name)

    def finish(self, target):
        if {p.name for p in self.root.iterdir()} != self.receipts | {"ready", ".lock"}:
            raise ValueError("Unexpected progress files at completion.")
        if {p.name for p in self.scratch.iterdir()} != self.metadata:
            raise ValueError("Incomplete export metadata.")
        for name in self.metadata:
            (self.scratch / name).replace(self.ready / name)
        if os.path.lexists(target):
            raise FileExistsError(target)
        self.ready.rename(target)
        for name in self.names:
            (self.root / (name + ".json")).unlink()
