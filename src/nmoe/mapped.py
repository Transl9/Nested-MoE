"""Map the original Qwen n-gram shards on CPU, with optional CUDA compute.

Mapped tensors are private views of the export files. Keep those files in place
and unchanged for the lifetime of the model.
"""

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig, AutoModelForImageTextToText, GenerationConfig

from .checkpoint import INDEX, read_json
from .layout import group_shards


class ShardedEmbedding(nn.Module):
    """Preserve the on-disk shard names and gather only the requested rows."""

    def __init__(self, table, parts):
        super().__init__()
        rows, width = table.weight.shape
        if parts <= 0 or rows % parts:
            raise ValueError("Expected equal-sized n-gram shards.")
        self.rows = rows
        self.width = width
        self.rows_per_shard = rows // parts
        for i in range(parts):
            self.add_module(
                f"shard_{i}",
                nn.Embedding(
                    self.rows_per_shard, width, device="meta", dtype=table.weight.dtype
                ),
            )

    @property
    def weight(self):
        # The native PLE module checks weight.device before calling forward.
        return self.shard_0.weight

    def forward(self, ids):
        flat = ids.flatten()
        if (flat < 0).any() or (flat >= self.rows).any():
            raise IndexError("n-gram ID outside the mapped table.")
        part = flat // self.rows_per_shard
        out = self.weight.new_empty((flat.numel(), self.width))
        for index in torch.unique(part).tolist():
            positions = torch.where(part == index)[0]
            rows = flat[positions] - index * self.rows_per_shard
            out[positions] = self.get_submodule(f"shard_{index}")(rows)
        return out.reshape(*ids.shape, self.width)


def load_mapped(directory):
    """Use native BF16 tensors without concatenating the large n-gram table."""
    cfg = AutoConfig.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    if cfg.model_type not in ("qwen4_moe", "qwen4_exp"):
        raise ValueError("Mapped n-gram inference supports Qwen4 and Qwen3.8 only.")
    with init_empty_weights(include_buffers=False):
        net = AutoModelForImageTextToText.from_config(
            cfg,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            trust_remote_code=False,
        )
    tables = [
        (name, module)
        for name, module in net.named_modules()
        if name.endswith(".ple_embedding.ngram_embedding") and isinstance(module, nn.Embedding)
    ]
    if not tables:
        raise ValueError("The model has no supported n-gram table.")
    for name, table in tables:
        net.set_submodule(name, ShardedEmbedding(table, cfg.text_config.split_ngram_parts))

    expected = net.state_dict()
    files = group_shards(read_json(directory / INDEX)["weight_map"])
    values = {}
    for filename, keys in files.items():
        with safe_open(directory / filename, framework="pt", device="cpu") as file:
            if set(file.keys()) != keys:
                raise ValueError(f"Index and tensors differ in {filename}.")
            for key in keys:
                value = file.get_tensor(key)
                if key not in expected or value.dtype != expected[key].dtype:
                    raise ValueError(f"Unexpected tensor or dtype for {key}.")
                values[key] = value
    # assign=True keeps the file-backed storages. strict=True checks every key and shape.
    net.load_state_dict(values, strict=True, assign=True)
    if (directory / "generation_config.json").is_file():
        net.generation_config = GenerationConfig.from_pretrained(
            directory, local_files_only=True
        )
    return net.requires_grad_(False).eval()


def place_mapped(net, target):
    """Move compute off the host without ever copying the n-gram shards to CUDA."""
    tables = {k: v for k, v in net.named_modules() if isinstance(v, ShardedEmbedding)}
    if not tables:
        raise ValueError("Expected a mapped CPU table.")
    try:
        for name in tables:
            net.set_submodule(name, nn.Identity())
        if isinstance(target, dict):
            from accelerate import dispatch_model

            dispatch_model(net, target, skip_keys=net._skip_keys_device_placement)
        else:
            net.to(target)
    finally:
        for name, table in tables.items():
            net.set_submodule(name, table)
    return net
