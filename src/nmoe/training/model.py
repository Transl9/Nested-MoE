"""Initialize native models one parameter or one local FSDP shard at a time."""

from contextlib import nullcontext
from dataclasses import dataclass

import torch
from accelerate import init_empty_weights
from torch import nn

from ..catalog import get_model
from ..inference import ARCH
from ..mapped import ShardedEmbedding
from .distributed import local
from .projection import Projection
from .routing import routed_layers


class HostLookup(nn.Module):
    """The frozen table is backed by the original safetensors files, outside FSDP and Adam."""

    def __init__(self, table, dtype):
        super().__init__()
        # A plain tuple prevents .to(), FSDP and state_dict from copying this immutable module.
        self.held = (table.requires_grad_(False),)
        self.dtype = dtype

    @property
    def weight(self):
        return self.held[0].weight

    def forward(self, ids):
        return self.held[0](ids.cpu()).to(device=ids.device, dtype=self.dtype)


def skeleton(model, assets, attention="eager"):
    """Use installed Transformers code and a digest-pinned architecture configuration."""
    import transformers

    cfg = transformers.AutoConfig.from_pretrained(
        assets, local_files_only=True, trust_remote_code=False
    )
    if cfg.model_type != get_model(model)["model_type"]:
        raise ValueError("Processor assets belong to a different architecture.")
    cfg._attn_implementation = attention
    with init_empty_weights(include_buffers=False):
        net = getattr(transformers, ARCH[model])(cfg)
    net.lm_head = Projection(net.lm_head.weight)
    return net


def host_tables(net, weights, dtype):
    for name, table in list(net.named_modules()):
        if name.endswith(".ple_embedding.ngram_embedding"):
            table = ShardedEmbedding(table, net.config.text_config.split_ngram_parts)
        elif not (weights.model == "ds41" and name.endswith(".engram.embed")):
            continue
        tensors = {key: weights.raw(f"{name}.{key}") for key in table.state_dict()}
        for k, t in table.state_dict().items():
            if t.shape != tensors[k].shape:
                raise ValueError(f"Wrong host table size in {name}.{k}.")
        table.load_state_dict(tensors, strict=True, assign=True)
        net.set_submodule(name, HostLookup(table, dtype))


def trainable(model, name):
    if model == "ds41":
        return not (
            name.startswith(("vision.", "aligner.", "image_", "mtp."))
            or ".engram.embed." in name
            or ".indexer." in name
            or name.endswith((".gate.bias", ".gate.bias_vl"))
        )
    return (
        not name.startswith("model.visual.")
        and ".ngram_embedding." not in name
        and ".indexer." not in name
    )


def shard(net, model, world, dtype, offload):
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard

    policy = MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=torch.float32)
    opts = {"mesh": world.mesh, "mp_policy": policy, "reshard_after_forward": True}
    if offload:
        opts["offload_policy"] = CPUOffloadPolicy(pin_memory=False)
    if model == "ds41":
        for block in net.layers:
            fully_shard(block, **opts)
            # Different prompts activate different subsets of individual experts.
            # All ranks must reduce the same parameters in the same order.
            if not hasattr(block, "set_reduce_scatter_unused_params"):
                raise ValueError(
                    "DeepSeek FSDP requires PyTorch with set_reduce_scatter_unused_params."
                )
            block.set_reduce_scatter_unused_params(True)
        fully_shard(net.embed, **opts)
        fully_shard(net.head, **opts)
    else:
        language = net.model.language_model
        for block in language.layers:
            fully_shard(block, **opts)
        fully_shard(language.embed_tokens, **opts)
        fully_shard(net.lm_head, **opts)


def materialize(net, weights, world, dtype, offload, fit, cpu_one_step=False):
    from torch.distributed.tensor import DTensor

    # Master weights and Adam moments are FP32. Inference-only phases use the selected dtype.
    for key, param in list(net.named_parameters()):
        par = nn.Parameter(param.float(), requires_grad=fit and trainable(weights.model, key))
        name, _, attr = key.rpartition(".")
        setattr(net.get_submodule(name), attr, par)
    if world.mesh is not None:
        shard(net, weights.model, world, dtype, offload)
    for name, module in net.named_modules():
        for attr, param in list(module.named_parameters(recurse=False)):
            key = f"{name}.{attr}" if name else attr
            part = local(param)
            split = isinstance(param, DTensor)
            device = "cpu" if split and offload else world.device
            data = weights.local_parameter(
                key, param.shape, part.shape[0] if part.ndim else 1, (world.rank, world.size)
            )
            target = (
                torch.float32
                if (fit and not cpu_one_step) or split or data.dtype == torch.float32
                else dtype
            )
            # The one-step diagnostic reads the original file-backed BF16 parameters
            # and replaces them with newly allocated tensors after backward.
            data = data.to(
                device=device, dtype=target, copy=param.requires_grad and not cpu_one_step
            ).contiguous()
            if split:
                data = DTensor.from_local(
                    data,
                    device_mesh=param.device_mesh,
                    placements=param.placements,
                    shape=param.shape,
                    stride=param.stride(),
                )
            setattr(module, attr, nn.Parameter(data, requires_grad=param.requires_grad))
        for attr, buf in list(module.named_buffers(recurse=False)):
            key = f"{name}.{attr}" if name else attr
            if attr not in module._non_persistent_buffers_set:
                value = weights.decoded(key)
                if value.shape != buf.shape:
                    raise ValueError(f"Wrong buffer shape for {key}.")
                buf = value
            if (
                weights.model == "ds41"
                and buf.is_floating_point()
                and buf.dtype == torch.bfloat16
            ):
                buf = buf.to(dtype)
            module._buffers[attr] = buf.to(world.device)
    weights.check_used()


@dataclass
class Network:
    name: str
    net: nn.Module
    dtype: torch.dtype
    reader: object
    world: object
    layers: list
    head: nn.Module
    teacher_head: torch.Tensor | None
    checkpointing: bool

    def precision(self):
        if self.dtype == torch.float32:
            return nullcontext()
        return torch.autocast(self.world.device.type, dtype=self.dtype)

    def hidden(self, batch):
        if self.name == "ds41":
            from .deepseek import hidden

            return hidden(self, batch)
        return self.net.model(**batch, use_cache=False, return_dict=True).last_hidden_state

    @torch.no_grad()
    def sample(self, batch, limit, seed):
        self.net.eval()
        torch.manual_seed(seed)
        with self.precision():
            if self.name == "ds41":
                from .deepseek import sample

                return sample(self, batch, limit)
            # Clear model-specific truncation defaults from generation_config.json.
            generated = self.net.generate(
                **batch,
                do_sample=True,
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                min_p=None,
                typical_p=1.0,
                repetition_penalty=1.0,
                max_new_tokens=limit,
                use_cache=True,
                return_dict_in_generate=False,
                synced_gpus=self.world.mesh is not None,
                suppress_tokens=sorted(self.reader.media),
                eos_token_id=list(self.reader.eos),
                pad_token_id=self.reader.eos[0],
            )
        ids = generated[0, batch["input_ids"].size(1) :].clone()
        # Synchronized decoding can append pad tokens while another shard is unfinished.
        for i, token in enumerate(ids.tolist()):
            if token in self.reader.eos:
                return ids[: i + 1]
        return ids


def load(
    weights,
    assets,
    reader,
    world,
    *,
    fit,
    dtype,
    offload,
    checkpointing,
    attention,
    context,
    cpu_one_step=False,
):
    model = weights.model
    if model == "ds41":
        from .deepseek import skeleton as deepseek_skeleton

        net = deepseek_skeleton(reader, context)
        headname = "head.weight"
    else:
        net = skeleton(model, assets, attention)
        headname = "lm_head.weight"
        if checkpointing and fit:
            net.activation_checkpointing_enable(
                activation_checkpointing_kwargs={"use_reentrant": False}
            )
    host_tables(net, weights, dtype)
    materialize(net, weights, world, dtype, offload, fit, cpu_one_step)
    layers = routed_layers(model, net)
    head = net.head if model == "ds41" else net.lm_head
    teacher_head = weights.raw(headname).to(world.device, dtype=dtype) if fit else None
    net.eval()
    name = get_model(model)["name"]
    if fit:
        count = sum(p.numel() for p in net.parameters() if p.requires_grad)
        world.log(f"Training {name} with {count:,} trainable parameters")
    else:
        world.log(f"Loaded frozen {name} for teacher generation or expert ranking")
    return Network(model, net, dtype, reader, world, layers, head, teacher_head, checkpointing)
