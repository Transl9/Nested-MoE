"""Two nested students, one fixed full teacher, one independent verifier probe."""

import math
import random

import torch

from ..catalog import get_model
from ..checkpoint import read_json
from ..provenance import digest, validate_order
from .distributed import clip_norm, save_json, synchronize
from .inputs import extend, prompt
from .routing import prefix, route
from .saving import recover, restore, save_restart
from .teacher import load_target


def adamw(params, lr):
    return torch.optim.AdamW(
        params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1, foreach=False, fused=False
    )


class SingleStep:
    """FP32 AdamW on bounded tiles after a single BF16 CPU backward and global clipping.

    This is only for a one-update integration check. It never writes to the input
    tensors or keeps momentum after the sole update.
    """

    def __init__(self, params, tile=8 * 1024 * 1024):
        self.param_groups = [{"params": params, "lr": 0.0}]
        self.tile = tile
        self.used = False

    def zero_grad(self, *, set_to_none):
        for p in self.param_groups[0]["params"]:
            p.grad = None

    @torch.no_grad()
    def step(self):
        if self.used:
            raise RuntimeError("SingleStep discards moments and cannot continue training.")
        self.used = True
        group = self.param_groups[0]
        for p in group["params"]:
            if p.grad is None:
                continue
            dst = torch.empty_like(p)
            for value, grad, out in zip(
                p.detach().view(-1).split(self.tile),
                p.grad.reshape(-1).split(self.tile),
                dst.view(-1).split(self.tile),
                strict=True,
            ):
                master = value.to(dtype=torch.float32, copy=True)
                master.grad = grad.float()
                adamw([master], group["lr"]).step()
                out.copy_(master)
                del master
            p.grad = None
            p.data = dst


def schedule(widths, count, batch, steps, *, fixed_lr=None):
    """Yield the expert counts, learning rate and training prompt indices for each update."""
    if not 1 <= batch <= count or steps < 1:
        raise ValueError(
            "Use a positive update count and a global batch no larger than the data."
        )
    indices = list(range(count))
    random.Random(42).shuffle(indices)
    rng = random.Random(20261021)
    for i in range(steps):
        lo, hi = sorted(rng.sample(widths, 2))
        progress = i / steps
        if fixed_lr is not None:
            lr = fixed_lr
        elif progress <= 0.1:
            lr = 2e-5 * (i * 10) / steps
        else:
            lr = 4e-6 + 8e-6 * (1 + math.cos(math.pi * ((10 * i - steps) / (9 * steps))))
        rows = [indices[j % count] for j in range(i * batch, (i + 1) * batch)]
        yield {"update": i, "small": lo, "large": hi, "lr": lr, "rows": rows}


def assign(rows, replicas):
    """Assign equal numbers of prompts and balance total token counts within each wave."""
    if len(rows) % replicas:
        raise ValueError("--batch-size must be divisible by WORLD_SIZE.")
    sizes = [r["prompt_tokens"] + r["response_tokens"] for r in rows]
    indices = sorted(range(len(rows)), key=lambda i: -sizes[i])
    loads = [0] * replicas
    tasks = [[] for _ in loads]
    for begin in range(0, len(rows), replicas):
        for lane, i in zip(
            sorted(range(replicas), key=loads.__getitem__),
            indices[begin : begin + replicas],
            strict=True,
        ):
            tasks[lane].append(i)
            loads[lane] += sizes[i]
    return tasks


def backward(network, batch, start, targets, small, large, *, passed, normalizer, chunk):
    """Keep outputs, router and input derivatives unchanged for protected experts."""
    network.net.train()
    losses = []
    for pools, protect in ((small, None), (large, small if passed else None)):
        with route(network.name, network.layers, pools, protect=protect):
            with network.precision():
                hidden = network.hidden(batch)[0, start - 1 : start - 1 + len(targets)]
                loss = network.head(hidden, targets, network.teacher_head, chunk) * normalizer
            if not torch.isfinite(loss):
                raise ArithmeticError("Non-finite forward KL.")
            loss.backward()
            losses.append(loss.detach())
            del loss, hidden
    return sum(losses)


def update(network, rows, order, draw, root, optimizer, *, probe_tokens, chunk, context):
    world = network.world
    selected = [rows[i] for i in draw["rows"]]
    total = sum(r["response_tokens"] for r in selected)
    if total <= 0 or max(r["prompt_tokens"] + probe_tokens for r in selected) > context:
        raise ValueError("Empty response or probe exceeds --context.")
    smaller, larger = (prefix(order, draw[k]) for k in ("small", "large"))
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group["lr"] = draw["lr"]
    counters = torch.zeros(3, device=world.device, dtype=torch.float64)
    for pos in assign(selected, world.size)[world.rank]:
        row = selected[pos]
        inputs, meta = prompt(root, row, world.device)
        reply, target = load_target(root, row)
        with route(network.name, network.layers, smaller):
            probe = network.sample(inputs, probe_tokens, pos)
        passed = network.reader.probe(probe, meta)
        # Both FSDP and replicated data parallelism average over ranks. Normalize
        # by the true *global* token count, not an average of per-question means.
        loss = backward(
            network,
            extend(inputs, reply),
            row["prompt_tokens"],
            target.to(world.device),
            smaller,
            larger,
            passed=passed,
            normalizer=world.size / (2 * total),
            chunk=chunk,
        )
        counters[0] += loss / world.size
        counters[1] += int(passed)
        counters[2] += len(probe)
        del inputs, reply, target, loss, probe
    synchronize(network.net, world)
    norm = clip_norm(network.net, world)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    value, verified, sampled = world.sum(counters).tolist()
    return {
        "update": draw["update"] + 1,
        "small": draw["small"],
        "large": draw["large"],
        "lr": draw["lr"],
        "response_tokens": total,
        "probe_tokens": int(sampled),
        "verified": int(verified),
        "loss": value,
        "gradient_norm": norm,
    }


def fit(root, network, weights, rows, identity, spec, *, resume, save_every, stop_after):
    world = network.world
    order_doc = read_json(root / "order.json")
    order = validate_order(network.name, order_doc["order"])
    if order_doc["model"] != network.name or order_doc["order_sha256"] != digest(order):
        raise ValueError("The order does not match this run.")
    widths = get_model(network.name)["widths"]
    contract = {
        "model": network.name,
        "recipe": spec,
        "inputs": identity,
        "order_sha256": digest(order),
        "world_size": world.size,
        "strategy": "fsdp" if world.mesh is not None else "replicated",
    }
    params = [p for p in network.net.parameters() if p.requires_grad]
    optimizer = SingleStep(params) if spec["cpu_one_step"] else adamw(params, 0)
    history = (
        restore(root, network, optimizer, contract)
        if resume and not spec["cpu_one_step"]
        else []
    )
    steps = spec["steps"]
    if stop_after is not None and not len(history) < stop_after < steps:
        raise ValueError("--stop-after must lie after the restart and before the final update.")
    for draw in schedule(
        widths, len(rows), spec["batch_size"], steps, fixed_lr=spec["fixed_lr"]
    ):
        if draw["update"] < len(history):
            continue
        item = update(
            network,
            rows,
            order,
            draw,
            root,
            optimizer,
            probe_tokens=spec["probe_tokens"],
            chunk=spec["chunk"],
            context=spec["context"],
        )
        history.append(item)
        step = len(history)
        if world.primary:
            save_json(root / "history.json", history)
        world.log(
            f"Update {step}/{steps}  {item['small']} + {item['large']} experts  "
            f"KL {item['loss']:.7g}  |grad| {item['gradient_norm']:.5g}  "
            f"verified {item['verified']}/{spec['batch_size']}  lr {item['lr']:.5g}"
        )
        if step == stop_after or (save_every and step % save_every == 0):
            save_restart(root, network, optimizer, contract, step, history)
        if step == stop_after:
            return False
    del optimizer
    record = dict(
        **contract,
        updates=len(history),
        order_method=order_doc["algorithm"],
        visits=spec["batch_size"] * len(history),
        unique_rows=len(rows),
    )
    recover(root, network, weights, order, record)
    return True
