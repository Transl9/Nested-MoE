"""Native routing with compact top-k and per-branch gradient protection."""

from contextlib import ExitStack, contextmanager
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from ..catalog import get_model
from .native_qwen import restrict


def routed_layers(model, net, *, experts=None):
    spec = get_model(model)
    if experts is None:
        experts = spec["experts"]
    if model == "ds41":
        layers = [block.ffn for block in net.layers]
    else:
        layers = [block.mlp for block in net.model.language_model.layers[spec["dense"] :]]
    if len(layers) != spec["layers"]:
        raise ValueError("Wrong number of routed decoder blocks.")
    for layer in layers:
        gate = layer.gate
        k = gate.topk if model == "ds41" else gate.top_k
        if gate.weight.shape[0] != experts or k != spec["top_k"]:
            raise ValueError("Incompatible router geometry.")
    return layers


def prefix(order, count):
    """Physical exports store the retained IDs in increasing native order."""
    return [sorted(r[:count]) for r in order]


def select_glm(keep, router, args, result):
    if router.num_group != 1 or router.topk_group != 1:
        raise ValueError("The GLM release uses a single router group.")
    raw = result[0]
    ids = keep.to(raw.device)
    logits = raw.index_select(-1, ids)
    scores = logits.sigmoid()
    corrected = scores + router.e_score_correction_bias.index_select(0, ids)
    chosen = corrected.topk(router.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(-1, chosen)
    if router.norm_topk_prob:
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
    return logits, weights * router.routed_scaling_factor, ids[chosen]


def select_deepseek(keep, router, args, result):
    x, mask = args
    ids = keep.to(x.device)
    raw = F.linear(x.float(), router.weight.index_select(0, ids).float()) / router.gate_temp
    if router.score_func != "sqrtsoftplus":
        raise ValueError("Unexpected DeepSeek router activation.")
    scores = F.softplus(raw).sqrt()
    bias = router.bias.index_select(0, ids)
    if mask is not None and router.bias_vl is not None:
        bias = torch.where(mask[:, None], router.bias_vl.index_select(0, ids), bias)
    chosen = (scores + bias).topk(router.topk, dim=-1).indices
    weights = scores.gather(-1, chosen)
    if router.norm_topk_prob and router.topk > 1:
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
    return weights * router.route_scale, ids[chosen]


def _protect(stack, shared, block, args):
    # This hook runs inside the decoder block, after FSDP has materialized its parameters.
    # Registering on the full expert tensor also filters before reduce-scatter.
    if not torch.is_grad_enabled():
        return
    bank = block.experts
    if isinstance(bank, nn.ModuleList):
        for i in shared:
            for p in bank[i].parameters():
                if p.requires_grad:
                    stack.enter_context(p.register_hook(torch.zeros_like))
    else:
        rows = torch.as_tensor(shared, dtype=torch.long, device=bank.down_proj.device)
        for p in (bank.gate_up_proj, bank.down_proj):
            if p.requires_grad:
                stack.enter_context(p.register_hook(lambda grad: grad.index_fill(0, rows, 0)))


@contextmanager
def route(model, layers, pools, *, protect=None, observer=None):
    """Keep this context active until backward including checkpoint recomputation."""
    with ExitStack() as stack:
        for i, (block, keep) in enumerate(zip(layers, pools, strict=True)):
            gate = block.gate
            if observer is not None:
                # Statistics use the full router on the current subnet's input.
                stack.enter_context(
                    gate.register_forward_hook(partial(observer, i, block.experts))
                )
            if len(keep) < gate.weight.shape[0]:
                if model == "glm":
                    hook = partial(select_glm, torch.tensor(keep, dtype=torch.long))
                elif model == "ds41":
                    hook = partial(select_deepseek, torch.tensor(keep, dtype=torch.long))
                else:
                    hook = restrict(keep)
                stack.enter_context(gate.register_forward_hook(hook))
            if protect is not None:
                stack.enter_context(
                    block.register_forward_pre_hook(partial(_protect, stack, protect[i]))
                )
        yield
