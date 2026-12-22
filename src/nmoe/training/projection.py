"""All-vocabulary forward KL using only a short tile of vocabulary logits at once."""

import torch
import torch.nn.functional as F
from torch import nn


class _ForwardKL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, head, target, teacher_head, chunk):
        if hidden.ndim != 2 or hidden.shape != target.shape or not len(hidden):
            raise ValueError("Empty or misaligned teacher target.")
        if (
            head.ndim != 2
            or head.shape != teacher_head.shape
            or head.shape[1] != hidden.shape[1]
        ):
            raise ValueError("Teacher and student output projections differ.")
        if target.requires_grad or teacher_head.requires_grad or chunk < 1:
            raise ValueError("Use a positive tile size and a detached teacher.")
        ctx.save_for_backward(hidden, head, target, teacher_head)
        ctx.chunk = chunk
        result = torch.zeros((), device=hidden.device, dtype=torch.float32)
        for x, y in zip(hidden.split(chunk), target.split(chunk), strict=True):
            ref = F.linear(y.to(teacher_head.dtype), teacher_head).float().log_softmax(-1)
            pred = F.linear(x.to(head.dtype), head).float().log_softmax(-1)
            # Subtract the linear term before reduction. The two normalized
            # distributions have equal mass. This avoids negative roundoff when
            # nearly identical logits produce a very small KL.
            z = pred - ref
            prob = ref.exp()
            term = torch.where(
                z.abs() < 0.25, prob * (torch.expm1(z) - z), pred.exp() - prob - prob * z
            )
            result += term.sum()
        return result

    @staticmethod
    def backward(ctx, scale):
        hidden, head, target, teacher_head = ctx.saved_tensors
        dh = torch.empty_like(hidden)
        dw = torch.zeros_like(head, dtype=torch.float32)
        for x, y, d in zip(
            hidden.split(ctx.chunk), target.split(ctx.chunk), dh.split(ctx.chunk), strict=True
        ):
            p = F.linear(x.to(head.dtype), head).float().softmax(-1)
            q = F.linear(y.to(teacher_head.dtype), teacher_head).float().softmax(-1)
            delta = (p - q) * scale.float()
            d.copy_(delta.to(head.dtype) @ head)
            dw.addmm_(delta.T, x.float())
        return dh, dw.to(head.dtype), None, None, None


def projected_kl(hidden, head, target, teacher_head, chunk=128):
    # Disable an ambient autocast so the backward recomputation uses the same precisions.
    with torch.autocast(hidden.device.type, enabled=False):
        return _ForwardKL.apply(hidden, head, target, teacher_head, chunk)


class Projection(nn.Module):
    """Keep generation and training on the same parameter, including under FSDP."""

    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, x, target=None, teacher_head=None, chunk=128):
        if target is None:
            return F.linear(x.to(self.weight.dtype), self.weight)
        return projected_kl(x, self.weight, target, teacher_head, chunk)
