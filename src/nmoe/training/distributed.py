"""torchrun process groups, equal-length collective schedules and atomic file handoff."""

import os
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from safetensors.torch import save_file

from ..checkpoint import write_json


@contextmanager
def atomic(path):
    """Commit a file or directory only after its writer has returned successfully."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".nmoe-") as temp:
        part = Path(temp) / path.name
        yield part
        part.replace(path)


def save_json(path, value):
    with atomic(path) as part:
        write_json(part, value)


def save_tensors(path, values, **metadata):
    with atomic(path) as part:
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in values.items()},
            part,
            metadata=metadata,
        )


@dataclass
class World:
    device: torch.device
    rank: int = 0
    size: int = 1
    mesh: object = None

    @property
    def primary(self):
        return self.rank == 0

    def log(self, message):
        if self.primary:
            print(message, flush=True)

    def wait(self):
        if self.size > 1:
            dist.barrier()

    def share(self, value):
        # Only the trusted ranks of the current torchrun job participate.
        if self.size > 1:
            items = [value]
            dist.broadcast_object_list(items, src=0)
            value = items[0]
        return value

    def sum(self, tensor):
        if self.size > 1:
            dist.all_reduce(tensor)
        return tensor

    def work(self, count):
        """Pad final sharded inference rounds only. Dummy rows never contribute statistics."""
        for start in range(0, count, self.size):
            i = start + self.rank
            if i < count:
                yield i, True
            elif self.mesh is not None:
                yield start, False


@contextmanager
def launch(device, strategy, timeout):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    size = int(os.getenv("WORLD_SIZE", "1"))
    if device == "cuda":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device(device)
    if size > 1:
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(backend, timeout=timedelta(minutes=timeout))
    try:
        world = World(device, dist.get_rank() if size > 1 else 0, size)
        if strategy == "fsdp":
            if size < 2:
                raise ValueError("Use torchrun with at least two workers for --strategy fsdp.")
            from torch.distributed.device_mesh import init_device_mesh

            world.mesh = init_device_mesh(device.type, (size,))
        yield world
    finally:
        if size > 1:
            dist.destroy_process_group()


def local(tensor):
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def full(tensor):
    return tensor.full_tensor() if hasattr(tensor, "full_tensor") else tensor


def synchronize(model, world):
    """FSDP averages shard gradients. Average the remaining replicated parameters once."""
    if world.size == 1:
        return
    for p in model.parameters():
        if not p.requires_grad or hasattr(p, "to_local"):
            continue
        # Sparse routers can leave a whole expert untouched on a replica.
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        world.sum(p.grad).div_(world.size)


def clip_norm(model, world, maximum=1.0):
    """Sum each sharded contribution once and each replicated contribution on rank zero."""
    total = torch.zeros((), device=world.device, dtype=torch.float64)
    for p in model.parameters():
        if p.grad is not None and (world.primary or hasattr(p, "to_local")):
            grad = local(p.grad)
            total += (
                torch.linalg.vector_norm(grad, dtype=torch.float32)
                .double()
                .square()
                .to(total.device)
            )
    norm = world.sum(total).sqrt().item()
    if not 0 <= norm < float("inf"):
        raise ArithmeticError("Non-finite global gradient norm.")
    scale = min(1.0, maximum / (norm + 1e-6))
    for p in model.parameters():
        if p.grad is not None:
            local(p.grad).mul_(scale)
    return norm
