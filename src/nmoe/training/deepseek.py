"""Differentiable, single-sequence adapter for the pinned DeepSeek-V4.1 modules.

The upstream runtime is an inference engine. Reuse its block definitions, vision
layout, n-gram hashing and indexer. The student uses expanded projections and a
differentiable full prefill with explicit cross-layer attention state.
"""

from dataclasses import replace
from types import SimpleNamespace

import torch
from accelerate import init_empty_weights
from torch.utils.checkpoint import checkpoint

from .projection import Projection


def _identity(x, *args, **kwargs):
    # No in-place low-precision round trips in the expanded student.
    return x


def _adapt(ref):
    if getattr(ref, "training_ready", False):
        return
    # The module was freshly compiled from pinned local bytes. Data parallel
    # ranks must each see the entire logical network, not native TP partitions.
    ref.dist = SimpleNamespace(is_initialized=lambda: False)
    ref.act_quant = _identity
    ref.fp4_act_quant = _identity
    ref.Indexer.forward = torch.no_grad()(ref.Indexer.forward)
    original_forward = ref.Block.forward

    def forward(layer, x, start, mix, mask, hashes):
        # Keep every parameter access within this block's FSDP all-gather.
        if layer.engram is not None:
            text = None if mask is None else ~mask
            x = layer.engram(x, hashes[:, :, layer.engram.layer_hash_index, :], text)
        return original_forward(layer, x, start, mix, mask)

    ref.Block.forward = forward
    original_rotate = ref.apply_rotary_emb
    original_window = ref.Attention._window_kv
    original_compress = ref.Attention._compress_kv

    def rotate(x, freqs, inverse=False):
        if torch.is_grad_enabled():
            return x.copy_(original_rotate(x.clone(), freqs, inverse))
        return original_rotate(x, freqs, inverse)

    def window(attn, x, freqs, start):
        if not torch.is_grad_enabled():
            values, ids = original_window(attn, x, freqs, start)
        else:
            values = attn.kv_norm(attn.wkv(x))
            rotate(values[..., -attn.rope_head_dim :], freqs)
            ids = ref.get_window_topk_idxs(attn.window_size, x.size(0), x.size(1), 0)
        return values, ids.to(x.device)

    def compress(attn, x, query, start, offset):
        if not torch.is_grad_enabled():
            return original_compress(attn, x, query, start, offset)
        if start:
            raise ValueError("Differentiable DeepSeek forward requires a full prompt.")
        count = x.size(1) // attn.compress_ratio
        latent = None
        if attn.is_kv_source:
            if attn.compress_ratio > 1:
                # Any incomplete final group belongs to the prompt-local decode cache.
                for name in ("kv_state", "score_state"):
                    setattr(attn.compressor, name, getattr(attn.compressor, name).detach())
            latent = attn.compressor(x, 0)
        indices = attn._compress_topk_idxs(x, query, latent, 0, offset, count)
        if latent is not None:
            freq = attn.freqs_cis[: count * attn.compress_ratio : attn.compress_ratio]
            rotate(latent[..., -attn.rope_head_dim :], freq)
            ref.shared_attn.compress_kv = latent
        if count == 0:
            return x.new_empty((x.size(0), 0, attn.head_dim)), indices
        return ref.shared_attn.compress_kv[:, :count], indices

    ref.apply_rotary_emb = rotate
    ref.Attention._window_kv = window
    ref.Attention._compress_kv = compress
    ref.training_ready = True


def skeleton(reader, context):
    ref, _, cfg = reader.reference
    _adapt(ref)
    args = replace(
        cfg,
        dtype="bf16",
        expert_dtype=None,
        max_batch_size=1,
        max_seq_len=context,
        dspark_block_size=0,
        n_mtp_layers=0,
    )
    with init_empty_weights(include_buffers=False):
        net = ref.Transformer(args, reader.tokenizer)
    net.head = Projection(net.head.weight)
    return net


def _media(batch, processor, dtype):
    items = []
    for i in range(sum(k.startswith("patch_") for k in batch)):
        start, h, w = batch[f"grid_{i}"].tolist()
        items.append(
            processor.ImageInput(start, batch[f"patch_{i}"].to(dtype), h, w, batch[f"types_{i}"])
        )
    return items


def _block(ref, layer, x, mix, mask, state, start, hashes):
    previous = ref.shared_attn
    shared = ref.SharedAttentionRuntime()
    shared.compress_kv, shared.index_k, shared.topk_idxs, shared.candidates = state
    ref.shared_attn = shared
    try:
        y, new_mix = layer(x, start, mix, mask, hashes)
        return (
            y,
            new_mix,
            (shared.compress_kv, shared.index_k, shared.topk_idxs, shared.candidates),
        )
    finally:
        ref.shared_attn = previous


def hidden(network, batch, start=0):
    net = network.net
    ref, images, _ = network.reader.reference
    ids = batch["input_ids"]
    mask = batch["token_types"] >= 0 if "token_types" in batch else None
    text = None if mask is None else ~mask
    hashes = net.engram_hash(ids, start, text) if net.engram_hash is not None else None
    if hashes is not None and torch.is_grad_enabled() and hashes.is_inference():
        # Upstream hash generation runs in inference_mode. Activation checkpointing
        # needs a normal (non-differentiable) copy of these integer indices.
        hashes = hashes.clone()
    x = net.embed(ids)
    if mask is not None and not start:
        with torch.no_grad(), torch.device(x.device):
            vision = torch.zeros_like(x)
            net.merge_image_embeddings([_media(batch, images, network.dtype)], vision)
        x = torch.where(mask.unsqueeze(-1), vision, x)
    x = x.unsqueeze(2).repeat(1, 1, net.hc_mult, 1)
    mix = ref.make_identity_pre_mix(x, net.hc_mult)
    state = (None, None, None, None)
    for layer in net.layers:
        args = (ref, layer, x, mix, mask, state, start, hashes)
        if network.checkpointing and torch.is_grad_enabled():
            x, mix, state = checkpoint(_block, *args, use_reentrant=False)
        else:
            x, mix, state = _block(*args)
    return net.norm(net.layers[-1].hc_pre(x, mix))


@torch.no_grad()
def sample(network, batch, limit):
    """Autoregressive rollout. Finished FSDP ranks still join every peer's forward."""
    world = network.world
    result = []
    start = 0
    finished = False
    for _ in range(limit):
        h = hidden(network, batch, start)
        logits = network.head(h[:, -1]).float()
        logits[:, list(network.reader.media)] = -torch.inf
        token = torch.multinomial(logits.softmax(-1), 1)
        if not finished:
            result.append(token.item())
            finished = result[-1] in network.reader.eos
        if world.mesh is None:
            if finished:
                break
        elif world.sum(torch.tensor(int(finished), device=world.device)).item() == world.size:
            break
        start += batch["input_ids"].size(1)
        batch = {"input_ids": token}
    return torch.tensor(result, device=world.device, dtype=torch.long)
