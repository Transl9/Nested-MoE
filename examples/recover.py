"""Run both stages with two small routed layers on CPU and inspect an unseen width.

This numerical example uses generated classification data. It is intended to
test the algorithm without downloading a teacher or submitting a training job.
"""

import copy
import random

import numpy as np
import torch
from torch import nn

from nmoe.ranking import core
from nmoe.training.recovery import RoutedMLP, paired_loss

WIDTHS = (3, 6, 9, 12)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(RoutedMLP(16, 24, WIDTHS[-1], 2) for _ in range(2))
        self.head = nn.Linear(16, 13, bias=False)

    def forward(self, x, pools, *, overlap=None, passed=None):
        for i, (layer, chosen) in enumerate(zip(self.layers, pools, strict=True)):
            common = overlap[i] if overlap is not None else ()
            x = x + layer(x, chosen, overlap=common, verified=passed)
        return self.head(x)


@torch.no_grad()
def rank(model, inputs):
    """Refresh layer inputs at each budget boundary and replay past deletions."""
    all_ids = list(range(WIDTHS[-1]))
    keep = [all_ids for _ in model.layers]
    states = [None for _ in model.layers]
    token = np.arange(inputs.shape[0])
    # Four positions per prompt, with the final position marked as an ending.
    masks = {"a": token >= 0, "r": token % 4 != 0, "c": token % 4 == 3}
    for width, smaller in core.band_edges(WIDTHS):
        x = inputs
        next_keep = []
        for i, layer in enumerate(model.layers):
            blocks, indices = layer.full_gram(x)
            stats = {}
            for tag, mask in masks.items():
                stats["g" + tag] = core.scatter_gram(blocks, indices, mask, layer.count)
                stats["n" + tag] = blocks[mask].sum()
            prev = states[i]
            states[i] = core.band_step(
                stats,
                prev.deleted if prev else [],
                prev.fallback if prev else [],
                width - smaller,
            )
            next_keep.append(np.flatnonzero(states[i].alive).tolist())
            # All observations within a band use the same band-start network.
            x = x + layer(x, keep[i])
        keep = next_keep
    return [core.finish_order(state)[::-1] for state in states]


def run(steps=30):
    torch.manual_seed(8)
    rng = random.Random(17)
    teacher = Network().eval().requires_grad_(False)
    order = rank(teacher, torch.randn(512, 16))

    def pools(b):
        return [sorted(ids[:b]) for ids in order]

    student = copy.deepcopy(teacher).requires_grad_(True)
    opt = torch.optim.AdamW(student.parameters(), lr=0.002, weight_decay=0)
    tokens = torch.randn(128, 16)
    probes = torch.randn(32, 16)
    # Fixed teacher responses and an independent, per-prompt classification test.
    target = teacher(tokens, pools(12))
    answers = teacher(probes, pools(12)).argmax(-1)
    labels = target.argmax(-1)
    labels[::4] = -100
    passed_total = 0
    for _ in range(steps):
        low, high = sorted(rng.sample(WIDTHS, 2))
        common = pools(low)
        with torch.no_grad():
            passed = student(probes, common).argmax(-1).eq(answers).repeat_interleave(4)
        passed_total += int(passed[::4].sum())
        small = student(tokens, common)
        large = student(tokens, pools(high), overlap=common, passed=passed)
        loss = paired_loss(small, large, target, labels, chunk_size=19)
        if not torch.isfinite(loss):
            raise ArithmeticError("Non-finite loss.")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    # The order was fixed before training. Width 5 never appeared in WIDTHS.
    with torch.inference_mode():
        output = student(tokens, pools(5))
    assert all(
        set(a) < set(b) < set(c) for a, b, c in zip(pools(3), pools(5), pools(6), strict=True)
    )
    print(f"Last paired KL {loss.item():.6f} over {steps} updates")
    print(f"Protected {passed_total} prompt visits. Expert IDs at width 5: {pools(5)}")
    return output


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
