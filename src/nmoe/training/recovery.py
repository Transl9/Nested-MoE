"""PyTorch reference for paired distillation with per-prompt gradient protection."""

import torch
import torch.nn.functional as F
from torch import nn

from .distill import full_fkl


class _ExpertLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, protect):
        ctx.save_for_backward(x, weight, protect)
        return F.linear(x, weight)

    @staticmethod
    def backward(ctx, dy):
        x, weight, protect = ctx.saved_tensors
        # Use unmodified dy for the input path, including upstream layers and gates.
        dx = dy @ weight
        dw = dy.masked_fill(protect[:, None], 0).T @ x
        return dx, dw, None


def expert_linear(x, weight, protect=None):
    """Bias-free expert projection. One boolean per routed token protects only dW."""
    if protect is None:
        return F.linear(x, weight)
    if protect.dtype != torch.bool or protect.shape != (x.shape[0],) or x.ndim != 2:
        raise ValueError("Expected a boolean protection flag per row of a 2-D input.")
    return _ExpertLinear.apply(x, weight, protect)


def paired_loss(smaller, larger, teacher, labels, **kwargs):
    """Average the two forward KLs over a common set of response positions."""
    n = (labels != -100).sum()
    if not n:
        raise ValueError("The batch has no response tokens.")
    losses = [full_fkl(x, teacher.detach(), labels, **kwargs).sum() for x in (smaller, larger)]
    return (losses[0] + losses[1]) / (2 * n)


class RoutedMLP(nn.Module):
    """Readable, unsharded reference layer with a shared expert and top-k softmax gates.

    Inputs are flattened to [tokens, features]. A production backbone must keep
    its native scoring, normalization, shared path and top-k rules.
    """

    def __init__(self, dim, hidden, experts, top_k):
        super().__init__()
        if not 0 < top_k <= experts:
            raise ValueError("Invalid top-k.")
        self.top_k = top_k
        self.count = experts
        self.gate = nn.Linear(dim, experts, bias=False)
        self.shared = nn.Sequential(
            nn.Linear(dim, hidden, bias=False), nn.SiLU(), nn.Linear(hidden, dim, bias=False)
        )
        self.up = nn.Parameter(torch.randn(experts, 2 * hidden, dim) / dim**0.5)
        self.down = nn.Parameter(torch.randn(experts, dim, hidden) / hidden**0.5)

    def route(self, x, keep):
        if len(keep) < self.top_k:
            raise ValueError("Expert pool is smaller than top-k.")
        ids = torch.as_tensor(keep, device=x.device)
        values, slots = self.gate(x).index_select(-1, ids).topk(self.top_k, dim=-1)
        return values.float().softmax(-1).to(x.dtype), ids[slots]

    def expert(self, i, x, mask=None):
        a, b = expert_linear(x, self.up[i], mask).chunk(2, -1)
        return expert_linear(F.silu(a) * b, self.down[i], mask)

    def forward(self, x, keep, *, overlap=(), verified=None):
        gates, chosen = self.route(x, keep)
        out = self.shared(x)
        for i in keep:
            rows, slots = torch.where(chosen == i)
            if rows.numel() == 0:
                continue
            mask = verified[rows] if verified is not None and i in overlap else None
            values = self.expert(i, x[rows], mask)
            out = out.index_add(0, rows, gates[rows, slots, None] * values)
        return out

    @torch.no_grad()
    def full_gram(self, x):
        """Original router and all experts on the current subnet's actual layer input."""
        weights, ids = self.route(x, range(self.count))
        outputs = x.new_zeros(len(x), self.top_k, x.shape[-1])
        for i in range(self.count):
            rows, slots = torch.where(ids == i)
            outputs[rows, slots] = self.expert(i, x[rows]) * weights[rows, slots, None]
        u = outputs.double()
        return (u @ u.transpose(1, 2)).cpu().numpy(), ids.cpu().numpy()
