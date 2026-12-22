"""Transactional sharded restarts and deployment-ready native safetensors."""

import shutil
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ..catalog import model_id
from ..checkpoint import INDEX, read_json, sha256, write_json
from ..export import verify
from ..provenance import digest, write_recovery
from .distributed import full, local, save_json
from .sources import processor_files


class Writer:
    """A tensor is never split across files. Large single tables keep their native shape."""

    def __init__(self, root, limit=2**32):
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        self.limit = limit
        self.pending = {}
        self.size = 0
        self.names = {}
        self.total = 0
        self.checksums = {}

    def add(self, name, tensor):
        if name in self.pending or name in self.names:
            raise ValueError(f"Duplicate checkpoint tensor {name}.")
        if self.size + tensor.nbytes > self.limit:
            self.flush()
        self.pending[name] = tensor.detach().cpu().contiguous()
        self.size += tensor.nbytes

    def flush(self):
        if not self.pending:
            return
        filename = f"model-{len(self.checksums) + 1:05d}.safetensors"
        path = self.root / filename
        save_file(self.pending, path, metadata={"format": "pt"})
        self.checksums[filename] = sha256(path)
        self.names.update(dict.fromkeys(self.pending.keys(), filename))
        self.total += self.size
        self.pending = {}
        self.size = 0


def _state(model, optimizer):
    for key, p in model.named_parameters():
        if not p.requires_grad:
            continue
        yield key, "parameter", local(p.detach())
        for field, buf in optimizer.state.get(p, {}).items():
            if field not in ("step", "exp_avg", "exp_avg_sq"):
                raise ValueError(f"Unsupported optimizer field {field}.")
            yield key, field, local(buf.detach())


def save_restart(root, network, optimizer, contract, step, history):
    world = network.world
    folder = root / "checkpoints"
    folder.mkdir(exist_ok=True)
    target = folder / f"step-{step:06d}"
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target.name}.")
    with (
        TemporaryDirectory(dir=folder, prefix=".nmoe-")
        if world.primary
        else nullcontext() as temp
    ):
        group = Path(world.share(temp)) / "state"
        if world.primary or world.mesh is not None:
            writer = Writer(group / str(world.rank))
            for key, field, value in _state(network.net, optimizer):
                writer.add(f"{field}.{key}", value)
            writer.flush()
            write_json(writer.root / "files.json", writer.checksums)
        world.wait()
        if world.primary:
            parts = world.size if world.mesh is not None else 1
            indices = [sha256(group / str(i) / "files.json") for i in range(parts)]
            write_json(
                group / "state.json",
                {
                    "step": step,
                    "identity": digest(contract),
                    "history": history,
                    "indices": indices,
                },
            )
            if target.exists():
                raise FileExistsError(f"Refusing to overwrite {target.name}.")
            group.rename(target)
            save_json(
                folder / "latest.json", {"step": step, "sha256": sha256(target / "state.json")}
            )
            world.log(f"Restart saved after {step} updates")
    world.wait()


@torch.no_grad()
def restore(root, network, optimizer, contract):
    world = network.world
    folder = root / "checkpoints"
    pointer = folder / "latest.json"
    if not pointer.is_file():
        return []
    latest = read_json(pointer)
    directory = folder / f"step-{int(latest['step']):06d}"
    if sha256(directory / "state.json") != latest["sha256"]:
        raise ValueError("Restart metadata changed.")
    record = read_json(directory / "state.json")
    if (
        record["identity"] != digest(contract)
        or len(record["history"]) != record["step"]
        or record["step"] != latest["step"]
    ):
        raise ValueError("Restart, schedule, teacher, data, strategy or order differs.")
    idx = world.rank if world.mesh is not None else 0
    rank_dir = directory / str(idx)
    if sha256(rank_dir / "files.json") != record["indices"][idx]:
        raise ValueError("Restart inventory changed.")
    pending = {name for name, p in network.net.named_parameters() if p.requires_grad}
    params = dict(network.net.named_parameters())
    fields = {key: set() for key in pending}
    for i, (name, expected) in enumerate(read_json(rank_dir / "files.json").items(), 1):
        f = rank_dir / name
        if name != f"model-{i:05d}.safetensors" or sha256(f) != expected:
            raise ValueError("Invalid restart shard or checksum.")
        with safe_open(f, framework="pt", device="cpu") as file:
            for key in sorted(file.keys()):
                kind, _, param = key.partition(".")
                p = params[param]
                value = file.get_tensor(key)
                if kind in fields[param]:
                    raise ValueError("Repeated optimizer tensor.")
                fields[param].add(kind)
                if kind == "step":
                    optimizer.state[p][kind] = value.clone()
                else:
                    dest = local(p)
                    if value.shape != dest.shape or value.dtype != dest.dtype:
                        raise ValueError(f"Wrong local shape or precision for {key}.")
                    if kind == "parameter":
                        dest.copy_(value)
                    elif kind in ("exp_avg", "exp_avg_sq"):
                        target = torch.empty_like(p)
                        local(target).copy_(value)
                        optimizer.state[p][kind] = target
                    else:
                        raise ValueError(f"Unexpected optimizer field {kind}.")
    if any(
        names not in ({"parameter"}, {"parameter", "step", "exp_avg", "exp_avg_sq"})
        for names in fields.values()
    ):
        raise ValueError("Incomplete parameter or optimizer state.")
    world.wait()
    world.log(f"Resuming after {record['step']} updates")
    return record["history"]


@torch.no_grad()
def recover(root, network, weights, order, record):
    world = network.world
    dest = root / "recovered"
    if dest.exists():
        raise FileExistsError("A recovered network already exists. Use a fresh work directory.")
    with (
        TemporaryDirectory(dir=root, prefix=".nmoe-") if world.primary else nullcontext() as temp
    ):
        if world.primary:
            writer = Writer(Path(temp) / "model")
        # All ranks participate in the same order. Only rank zero keeps one CPU shard at a time.
        for name, p in network.net.state_dict().items():
            tensor = full(p)
            if world.primary:
                for key, item in weights.encode(name, tensor.detach().cpu()):
                    writer.add(key, item)
            del tensor
        if world.primary:
            for key in sorted(weights.frozen):
                writer.add(key, weights.raw(key))
            writer.flush()
            expected = weights.mapping.keys() - weights.skip
            if network.name == "glm":
                expected = {k for k in expected if not k.endswith("_scale_inv")}
            if writer.names.keys() != expected:
                raise ValueError("Recovered keys differ from the native release layout.")
            files = writer.checksums
            write_json(
                writer.root / INDEX,
                {"metadata": {"total_size": writer.total}, "weight_map": writer.names},
            )
            files[INDEX] = sha256(writer.root / INDEX)
            for name in processor_files(network.name):
                shutil.copyfile(root / "assets" / name, writer.root / name)
                files[name] = sha256(writer.root / name)
            write_recovery(writer.root, network.name, order, record, files)
            verify(writer.root, fast=True)
            if dest.exists():
                raise FileExistsError("Recovered output appeared during packaging.")
            writer.root.rename(dest)
            world.log(
                f"Recovered {model_id(network.name)} at full width "
                f"({writer.total:,} tensor bytes)"
            )
    world.wait()
