"""Stream slices of the pinned pretrained shards, including GLM FP8 and DeepSeek FP4."""

import re
from contextlib import ExitStack

import torch
from safetensors import safe_open

from ..catalog import get_model
from ..checkpoint import INDEX, read_json
from ..layout import group_shards


def glm_expand(value, scales):
    """Decode the upstream 128 x 128 FP8 blocks, including a partial final block."""
    rows, cols = value.shape
    if tuple(scales.shape) != ((rows + 127) // 128, (cols + 127) // 128):
        raise ValueError("Wrong GLM FP8 scale shape.")
    factors = scales.float().repeat_interleave(128, 0).repeat_interleave(128, 1)
    return (value.float() * factors[:rows, :cols]).to(torch.bfloat16)


def encode4(weight, scales):
    """Use the base E8M0 scales. Each byte holds two nearest-even E2M1 values."""
    if (
        weight.ndim != 2
        or weight.shape[1] % 32
        or scales.shape != (weight.shape[0], weight.shape[1] // 32)
    ):
        raise ValueError("FP4 expert weights require one scale per 32 columns.")
    x = (weight.float().reshape(*scales.shape, 32) / scales.float().unsqueeze(-1)).clamp(-6, 6)
    absolute = x.abs()
    edges = x.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    code = torch.bucketize(absolute, edges)
    round_up = (code % 2 == 1) & (absolute == edges[code.clamp_max(6)])
    nibble = (code + round_up).byte() | (torch.signbit(x).byte() << 3)
    nibble = nibble.flatten(1)
    return (nibble[:, 0::2] | (nibble[:, 1::2] << 4)).view(torch.int8)


def encode8(weight):
    """Recompute power-of-two scales for 32 x 32 DeepSeek dense projections."""
    rows, cols = weight.shape
    groups = weight.float().view(rows // 32, 32, cols // 32, 32)
    maxima = groups.abs().amax((1, 3)).clamp_min(1e-4)
    scales = torch.exp2((maxima * (1 / 448)).log2().ceil())
    codes = (groups / scales[:, None, :, None]).clamp(-448, 448)
    return codes.reshape_as(weight).to(torch.float8_e4m3fn), scales.to(torch.float8_e8m0fnu)


def storage_key(model, key):
    if model != "glm":
        return key
    key = key.replace(".self_attn.forget_gate.", ".self_attn.")
    return re.sub(r"\.(attn|ffn)_hc\.(base|fn|scale)$", r".hc_\1_\2", key)


def conv_keys(key):
    return [key.replace(".conv1d.", f".{part}_conv1d.") for part in "qkv"]


class Weights:
    def __init__(self, folder, model):
        self.model = model
        self.folder = folder
        self.mapping = read_json(folder / INDEX)["weight_map"]
        self.stack = ExitStack()
        self.files = {}
        self.keys = set()
        self.skip = set()
        self.frozen = set()
        self.used = set()
        spec = get_model(model)
        for k in self.mapping:
            if (model != "ds41" and k.startswith("mtp.")) or (
                model == "glm"
                and k.startswith(
                    f"model.language_model.layers.{spec['layers'] + spec['dense']}."
                )
            ):
                self.skip.add(k)
            elif ".ngram_embedding.shard_" in k or (
                model == "ds41" and (k.startswith("mtp.") or ".engram.embed." in k)
            ):
                self.frozen.add(k)
            else:
                self.keys.add(k)

    def __enter__(self):
        try:
            for name, keys in group_shards(self.mapping).items():
                f = self.stack.enter_context(
                    safe_open(self.folder / name, framework="pt", device="cpu")
                )
                if set(f.keys()) != keys:
                    raise ValueError(f"Wrong tensor index for {name}.")
                self.files[name] = f
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *exc):
        self.stack.close()

    def raw(self, key):
        return self.files[self.mapping[key]].get_tensor(key)

    def decoded(self, key, start=None, end=None):
        value = self.raw(key)
        self.used.add(key)
        if self.model == "glm" and key + "_scale_inv" in self.mapping:
            scales = key + "_scale_inv"
            self.used.add(scales)
            value = glm_expand(value, self.raw(scales))
        if self.model == "ds41" and key.endswith(".weight"):
            scales = key.removesuffix("weight") + "scale"
            if scales in self.mapping:
                from ..ds_kernels import expand4, expand8

                self.used.add(scales)
                fn = expand4 if value.dtype == torch.int8 else expand8
                value = fn(value, self.raw(scales))
        return value if start is None else value[start:end]

    def local_parameter(self, key, shape, part, rank):
        """Read the dimension-zero slice that FSDP owns, never the entire expert bank."""
        if not shape or part == shape[0]:
            start, end = None, None
        else:
            size = (shape[0] + rank[1] - 1) // rank[1]
            start = rank[0] * size
            end = start + part
        if self.model == "glm" and key.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            first = 0 if start is None else start
            prefix = key.rsplit(".", 1)[0]
            result = torch.empty((part, *shape[1:]), dtype=torch.bfloat16)
            for idx in range(part):
                stem = f"{prefix}.{idx + first}."
                if key.endswith(".gate_up_proj"):
                    a = self.decoded(stem + "gate_proj.weight")
                    b = self.decoded(stem + "up_proj.weight")
                    value = torch.cat((a, b), dim=0)
                else:
                    value = self.decoded(stem + "down_proj.weight")
                if value.shape != result[idx].shape:
                    raise ValueError(f"Wrong GLM expert shape {key}.")
                result[idx].copy_(value)
            # Each process is only responsible for the slices it actually reads.
            return result
        key = storage_key(self.model, key)
        if self.model == "glm" and key.endswith(".self_attn.conv1d.weight"):
            value = torch.cat([self.decoded(n) for n in conv_keys(key)], dim=0)
            if value.shape != shape:
                raise ValueError(f"Incorrect GLM convolution shape for {key}.")
            return value[start:end]
        value = self.decoded(key, start, end)
        if (
            self.model == "vl"
            and key.endswith((".experts.gate_up_proj", ".experts.down_proj"))
            and value.shape[1:] == shape[1:][::-1]
        ):
            value = value.transpose(1, 2)
        expected = (part, *shape[1:]) if shape else ()
        if tuple(value.shape) != expected or (shape and self.raw(key).shape[0] != shape[0]):
            raise ValueError(
                f"Incorrect base tensor shape for {key}: {tuple(value.shape)} vs {expected}"
            )
        return value

    def check_used(self):
        missed = self.keys - self.used
        if self.model == "glm":
            missed = {
                k
                for k in missed
                if not re.search(
                    r"\.mlp\.experts\.\d+\.(gate|up|down)_proj\.weight(_scale_inv)?$", k
                )
            }
        if missed:
            raise ValueError(f"Unexpected pretrained tensors: {sorted(missed)[:4]}")

    def encode(self, key, value):
        """Restore native on-disk names and dtypes after an optimizer step."""
        if self.model == "glm" and key.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            prefix = key.rsplit(".", 1)[0]
            for i, x in enumerate(value):
                stem = f"{prefix}.{i}."
                if key.endswith(".gate_up_proj"):
                    a, b = x.chunk(2, 0)
                    yield stem + "gate_proj.weight", a.bfloat16()
                    yield stem + "up_proj.weight", b.bfloat16()
                else:
                    yield stem + "down_proj.weight", x.bfloat16()
            return
        key = storage_key(self.model, key)
        if self.model == "glm" and key.endswith(".self_attn.conv1d.weight"):
            keys = conv_keys(key)
            pieces = value.split([self.raw(n).size(0) for n in keys])
            for n, x in zip(keys, pieces, strict=True):
                yield n, x.to(self.raw(n).dtype)
            return
        if self.model == "vl" and key.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            value = value.transpose(1, 2)
        dtype = self.raw(key).dtype
        if self.model == "glm" and key + "_scale_inv" in self.mapping:
            dtype = torch.bfloat16
        if self.model == "ds41" and dtype in (torch.int8, torch.float8_e4m3fn):
            scales = key.removesuffix("weight") + "scale"
            if dtype == torch.int8:
                scale = self.raw(scales)
                yield key, encode4(value, scale)
            else:
                codes, scale = encode8(value)
                yield key, codes
            yield scales, scale
        else:
            yield key, value.to(dtype)
