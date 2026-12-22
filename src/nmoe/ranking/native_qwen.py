"""Collect the signed block statistics from an unsharded Transformers Qwen model."""

from contextlib import ExitStack

import numpy as np
import torch
import torch.nn.functional as F

from ..training.native_qwen import layers, subnet
from . import qwen4


@torch.no_grad()
def signed_blocks(bank, x, ids, weights, chunk_size=256):
    """Evaluate selected experts, excluding the shared path, then form per-token Grams."""
    if not len(x) or ids.shape != weights.shape or len(ids) != len(x) or chunk_size <= 0:
        raise ValueError("Expected nonempty aligned tokens and top-k scores.")
    blocks = []
    for batch, chosen, gate in zip(
        x.split(chunk_size), ids.split(chunk_size), weights.split(chunk_size), strict=True
    ):
        v = batch.new_empty((*chosen.shape, batch.shape[-1]))
        for i in torch.unique(chosen).tolist():
            rows, slots = torch.where(chosen == i)
            if isinstance(bank, torch.nn.ModuleList):
                # DeepSeek applies its router weights before the final projection.
                outputs = bank[i](batch[rows], gate[rows, slots, None])
            else:
                fused = F.linear(batch[rows], bank.gate_up_proj[i])
                if hasattr(bank, "_apply_gate"):
                    inner = bank._apply_gate(fused)
                else:
                    a, b = fused.chunk(2, dim=-1)
                    inner = bank.act_fn(a) * b
                outputs = F.linear(inner, bank.down_proj[i]) * gate[rows, slots, None]
            v[rows, slots] = outputs.to(v.dtype)
        with torch.autocast(v.device.type, enabled=False):
            y = v.float()
            blocks.append((y @ y.transpose(1, 2)).cpu())
    return torch.cat(blocks).numpy(), ids.cpu().numpy()


def collector(model, examples):
    """Return a callback for ranking.qwen4.build, also usable with matching Qwen3.5 layers.

    examples() must re-iterate the SAME teacher-forced conversations.
    Each item is (model_inputs, positions, roles, endings). Positions are
    increasing indices into the flattened non-packed forward pass, already
    selected on the calibration grid. The two remaining vectors are aligned
    to those positions. Roles 2 and 3 identify response positions.
    """
    modules = list(layers(model))
    if (
        model.training
        or len(modules) != qwen4.LAYERS
        or any(
            m.gate.num_experts != qwen4.EXPERTS or m.gate.top_k != qwen4.TOP_K for m in modules
        )
    ):
        raise ValueError("Expected 40 unsharded layers, 256 experts, top-8 and eval mode.")

    @torch.inference_mode()
    def collect(step, width, keep):
        pools = [keep[i] for i in range(len(modules))]
        if any(len(ids) != width for ids in pools):
            raise ValueError("Inconsistent calibration width.")
        stats = qwen4.empty_stats()
        for inputs, positions, roles, endings in examples():
            rows = torch.as_tensor(positions, dtype=torch.long)
            if (
                rows.ndim != 1
                or not rows.numel()
                or rows[0] < 0
                or not torch.all(rows[1:] > rows[:-1])
            ):
                raise ValueError("Expected at least one strictly increasing calibration index.")
            roles = np.asarray(roles)
            endings = np.asarray(endings, dtype=bool)
            if (
                roles.shape != (len(rows),)
                or endings.shape != roles.shape
                or np.any(endings & ~np.isin(roles, (2, 3)))
            ):
                raise ValueError("Each ending must be a selected response position.")
            blocks = []

            def observe(bank, rows, blocks):
                def read(router, args, result):
                    # Hook order matters. Inspect the original full decision first,
                    # then restrict what will be used to compute the next layer's input.
                    values, ids = result[1:]
                    take = rows.to(ids.device)
                    x = args[0].reshape(-1, router.hidden_dim)
                    blocks.append(signed_blocks(bank, x[take], ids[take], values[take]))

                return read

            with ExitStack() as stack:
                for m in modules:
                    stack.enter_context(
                        m.gate.register_forward_hook(observe(m.experts, rows, blocks))
                    )
                stack.enter_context(subnet(model, pools))
                model.model(**inputs, use_cache=False)
            qwen4.accumulate(stats, blocks, roles, endings)
        return stats

    return collect
