"""Recompute signed interaction statistics at each boundary of the nested family."""

import numpy as np
import torch

from ..catalog import get_model, load_order
from ..checkpoint import read_json
from ..provenance import digest, validate_order
from ..ranking import core
from ..ranking.native_qwen import signed_blocks
from .distributed import save_json
from .inputs import extend, grid, prompt
from .routing import route
from .teacher import load_target


class Statistics:
    def __init__(self, spec):
        self.size = spec["experts"]
        self.grams = np.zeros((spec["layers"], 3, self.size, self.size), np.float64)
        self.counts = np.zeros(3, np.int64)
        self.visits = 0

    def observer(self, positions, response, endings):
        masks = (np.ones_like(endings), endings, response)
        self.counts += np.array([m.sum() for m in masks])
        seen = set()

        def visit(layer, bank, router, args, result):
            if layer in seen:
                raise ValueError("A routed block ran twice on one calibration input.")
            seen.add(layer)
            weights, ids = result[-2:]
            x = args[0].reshape(-1, args[0].shape[-1])
            take = torch.as_tensor(positions, dtype=torch.long, device=x.device)
            gram, selected = signed_blocks(bank, x[take], ids[take], weights[take])
            for dest, mask in zip(self.grams[layer], masks, strict=True):
                if mask.any():
                    dest += core.scatter_gram(gram, selected, mask, self.size)
            self.visits += 1

        return visit

    def combine(self, world):
        counts = world.sum(torch.as_tensor([*self.counts, self.visits], device=world.device))
        self.counts = counts[:3].cpu().numpy()
        self.visits = int(counts[3].item())
        if world.size > 1:
            for block in self.grams:
                tensor = world.sum(torch.from_numpy(block).to(world.device))
                if world.device.type != "cpu":
                    block[:] = tensor.cpu().numpy()
        if not self.counts.all():
            raise ValueError(
                "Calibration grid lacks response or ending positions. Increase --calibration-rows "
                "and the generation limit, or use --stride 1 for a short test."
            )

    def layer(self, i):
        gram = self.grams[i]
        energy = gram.sum(axis=(1, 2))
        if not np.isfinite(gram).all() or not np.all(energy > 0):
            raise ArithmeticError(
                f"Invalid or empty calibration statistics in routed layer {i}."
            )
        return {
            "ga": gram[0],
            "gc": gram[1],
            "gr": gram[2],
            "na": energy[0],
            "nc": energy[1],
            "nr": energy[2],
        }


def _rank(stats, history, width, next_width, final):
    entries = []
    for i, h in enumerate(history):
        st = core.band_step(stats.layer(i), h["deleted"], h["fallback"], width - next_width)
        if final:
            core.finish_order(st)
        entries.append({"deleted": st.deleted, "fallback": st.fallback})
    return entries


def check(model, root, identity, mode):
    record = read_json(root / "order.json")
    if record.get("identity") != identity:
        raise ValueError("Ranking settings changed. Use a new work directory.")
    order = validate_order(model, record.get("order"))
    if (
        record.get("model") != model
        or record.get("order_sha256") != digest(order)
        or record.get("algorithm") != ("release" if mode == "release" else "recalibrated")
        or (mode == "release" and order != load_order(model))
    ):
        raise ValueError("Mismatched or damaged expert order. Use a new work directory.")


def original(model, root, identity):
    if (root / "order.json").exists():
        check(model, root, identity, "release")
        return
    order = load_order(model)
    save_json(
        root / "order.json",
        {
            "model": model,
            "algorithm": "release",
            "order": order,
            "order_sha256": digest(order),
            "identity": identity,
        },
    )


@torch.no_grad()
def collect(root, network, rows, stride, identity):
    spec = get_model(network.name)
    world = network.world
    network.net.eval()
    history = [{"deleted": [], "fallback": []} for _ in network.layers]
    trace = []
    offsets = []
    offset = 0
    for row in rows:
        offsets.append(offset)
        offset += row["prompt_tokens"] + row["response_tokens"]
    for width, smaller in core.band_edges(spec["widths"]):
        path = root / "ranking" / f"M{width}-M{smaller}.json"
        parent = digest(history)
        if not path.exists():
            world.log(f"Ordering {width} → {smaller}, {len(rows)} calibration prompts")
            stats = Statistics(spec)
            pools = [sorted(set(range(spec["experts"])) - set(h["deleted"])) for h in history]
            if any(len(pool) != width for pool in pools):
                raise ValueError("Earlier deletions disagree with this boundary.")
            for i, real in world.work(len(rows)):
                row = rows[i]
                batch, _ = prompt(root, row, world.device)
                if row.get("calibration"):
                    reply = batch.pop("continuation")
                    if len(reply) != row["response_tokens"]:
                        raise ValueError("Calibration response length changed.")
                else:
                    reply, _ = load_target(root, row, hidden=False)
                full = extend(batch, reply)
                grid_info = grid(
                    full["input_ids"][0].cpu().numpy(),
                    row["prompt_tokens"],
                    network.reader,
                    offsets[i],
                    stride,
                )
                observe = stats.observer(*grid_info) if real else None
                with (
                    route(network.name, network.layers, pools, observer=observe),
                    network.precision(),
                ):
                    network.hidden(full)
            stats.combine(world)
            if stats.visits != len(rows) * spec["layers"]:
                raise ValueError("Not every routed layer saw every calibration example.")
            if world.primary:
                h = _rank(stats, history, width, smaller, smaller == spec["widths"][0])
                step = {
                    "width": width,
                    "retained": smaller,
                    "positions": stats.counts.tolist(),
                    "fallback_deletions": sum(
                        sum(e["fallback"][: spec["experts"] - smaller]) for e in h
                    ),
                }
                save_json(
                    path,
                    {
                        "identity": identity,
                        "parent": parent,
                        "history": h,
                        "checksum": digest(h),
                        "step": step,
                    },
                )
            del stats, observe
            world.wait()
        item = read_json(path)
        if (
            item["identity"] != identity
            or item["parent"] != parent
            or digest(item["history"]) != item["checksum"]
        ):
            raise ValueError("Stale or damaged ordering statistics. Use a new work directory.")
        history = item["history"]
        trace.append(item["step"])
    order = validate_order(network.name, [h["deleted"][::-1] for h in history])
    if world.primary:
        save_json(
            root / "order.json",
            {
                "model": network.name,
                "algorithm": "recalibrated",
                "order": order,
                "order_sha256": digest(order),
                "identity": identity,
                "calibration_rows": len(rows),
                "stride": stride,
                "transitions": trace,
            },
        )
    world.wait()
