"""Single-process reference for the native Qwen4 and Qwen3.5 MoE modules.

Keep the original language model, attention, shared experts and vision path.
Only the routers see a different set of expert IDs. A training call consumes
one prompt and one fixed response. This makes gradient protection explicit
without duplicating the experts or changing their forward implementation.
"""

from contextlib import ExitStack, contextmanager

import torch

from .distill import full_fkl


def layers(net):
    """Access the unsharded Transformers modules used by this implementation."""
    for block in net.model.language_model.layers:
        mlp = block.mlp
        gate, bank = mlp.gate, mlp.experts
        if not (
            gate.weight.ndim == 2
            and gate.num_experts
            == gate.weight.shape[0]
            == bank.gate_up_proj.shape[0]
            == bank.down_proj.shape[0]
            and bank.gate_up_proj.ndim == bank.down_proj.ndim == 3
        ):
            raise ValueError("Expected a native Qwen router and two unsharded expert tensors.")
        yield mlp


def restrict(indices):
    """Forward hook. Do top-k in the same compact order as a physical export."""
    keep = torch.as_tensor(indices, dtype=torch.long)
    if keep.ndim != 1 or not keep.numel() or not torch.all(keep[1:] > keep[:-1]):
        raise ValueError("Supply increasing, unique native expert IDs.")

    def select(router, inputs, output):
        ids = keep.to(output[0].device)
        raw = output[0].index_select(-1, ids)
        prob, slots = raw.float().softmax(-1).topk(router.top_k, dim=-1)
        if getattr(router, "norm_topk_prob", True):
            prob = prob / prob.sum(dim=-1, keepdim=True)
        return raw, prob.to(raw.dtype), ids[slots]

    return select


@contextmanager
def subnet(net, pools):
    """Restrict routing during one forward. Remove every hook even on failure."""
    with ExitStack() as stack:
        for mlp, keep in zip(layers(net), pools, strict=True):
            if not mlp.gate.top_k <= len(keep) <= mlp.gate.num_experts:
                raise ValueError("Each pool must contain between top-k and all experts.")
            if min(keep) < 0 or max(keep) >= mlp.gate.num_experts:
                raise ValueError("Expert ID is out of range.")
            stack.enter_context(mlp.gate.register_forward_hook(restrict(keep)))
        yield


def _suppress(indices):
    def mask(grad):
        return grad.index_fill(0, torch.as_tensor(indices, device=grad.device), 0)

    return mask


@contextmanager
def protect_overlaps(net, small):
    """Apply exclusively during the larger branch's backward pass for one prompt."""
    with ExitStack() as stack:
        for mlp, shared in zip(layers(net), small, strict=True):
            for p in (mlp.experts.gate_up_proj, mlp.experts.down_proj):
                if p.requires_grad:
                    stack.enter_context(p.register_hook(_suppress(shared)))
        yield


def backward_prompt(
    student,
    batch,
    teacher_logits,
    labels,
    small,
    large,
    *,
    passed,
    response_tokens=None,
    temperature=1.0,
    chunk_size=256,
):
    """Accumulate the two student gradients, using the identical cached response.

    labels includes the prompt (masked to -100) and the unshifted response IDs.
    teacher_logits is the unshifted, detached output of the full frozen teacher
    on the identical batch. Pass the *total* response tokens across prompts in
    one optimizer step for microbatch accumulation. A verified separate probe
    controls passed. The caller owns zero_grad(), clipping and optimizer.step().
    """
    if (
        labels.ndim != 2
        or labels.shape[0] != 1
        or labels.shape[-1] < 2
        or labels.dtype != torch.long
    ):
        raise ValueError("Expected one unshifted int64 label sequence.")
    if (
        teacher_logits.shape[:2] != labels.shape
        or teacher_logits.ndim != 3
        or teacher_logits.requires_grad
    ):
        raise ValueError("Expected detached teacher logits for every input position.")
    if type(passed) is not bool:
        raise TypeError("passed must be a boolean from an independent probe.")
    if any(not set(left) < set(right) for left, right in zip(small, large, strict=True)):
        raise ValueError("Each smaller pool must be a strict subset of its larger pool.")
    aligned = labels[:, 1:]
    count = int((aligned != -100).sum().item())
    total = count if response_tokens is None else response_tokens
    if not count or type(total) is not int or total < count:
        raise ValueError("Check the number of scored response tokens.")
    losses = []
    for index, pools in enumerate((small, large)):
        with ExitStack() as stack:
            stack.enter_context(subnet(student, pools))
            if index == 1 and passed:
                stack.enter_context(protect_overlaps(student, small))
            y = student(**batch, use_cache=False).logits
            if y.shape != teacher_logits.shape:
                raise ValueError("Teacher and student tokenization or vocabularies disagree.")
            loss = full_fkl(
                y[:, :-1],
                teacher_logits[:, :-1],
                aligned.to(y.device),
                temperature=temperature,
                chunk_size=chunk_size,
            ).sum() / (2 * total)
            if not torch.isfinite(loss):
                raise ArithmeticError("Non-finite response loss.")
            loss.backward()
            losses.append(loss.detach())
            del y, loss
    return torch.stack(losses).sum()
