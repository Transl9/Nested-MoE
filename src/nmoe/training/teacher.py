"""One offline rollout per row. Cache prediction-position hidden states, never full logits."""

import torch
from safetensors import safe_open

from ..checkpoint import read_json, sha256
from .distributed import save_json, save_tensors
from .inputs import extend, prompt


def target_file(root, row):
    return root / "teacher" / f"{row['position']:05d}.safetensors"


def load_target(root, row, *, hidden=True):
    path = target_file(root, row)
    if sha256(path) != row["target_sha256"]:
        raise ValueError(f"Incorrect teacher file for {row['id']}.")
    with safe_open(path, framework="pt", device="cpu") as file:
        if file.metadata()["prompt"] != row["sha256"]:
            raise ValueError("Teacher target belongs to another prompt.")
        ids = file.get_tensor("reply")
        if ids.shape != (row["response_tokens"],) or ids.dtype != torch.long:
            raise ValueError("Incorrect cached answer length.")
        features = file.get_tensor("hidden") if hidden else None
        if hidden and (features.ndim != 2 or len(features) != len(ids)):
            raise ValueError("Incorrect cached hidden states.")
        return ids, features


@torch.no_grad()
def generate(root, network, rows, limit, context, identity):
    out = root / "teacher"
    out.mkdir(parents=True, exist_ok=True)
    world = network.world
    network.net.eval()
    for index, real in world.work(len(rows)):
        row = rows[index]
        path = target_file(root, row)
        record = path.with_suffix(".json")
        cached = record.exists()
        if cached:
            done = read_json(record)
            if (
                done["teacher"] != identity
                or done["sha256"] != row["sha256"]
                or done["target_sha256"] != sha256(path)
            ):
                raise ValueError("Cached teacher outputs belong to a different run or changed.")
        if world.mesh is not None:
            ready = (
                world.sum(torch.tensor(int(cached), device=world.device)).item() == world.size
            )
        else:
            ready = cached
        if ready:
            continue
        batch, _ = prompt(root, row, world.device)
        length = row["prompt_tokens"]
        if length + limit > context:
            raise ValueError(f"Increase --context to at least {length + limit} for {row['id']}.")
        seed = row["position"]
        reply = network.sample(batch, limit, seed)
        with network.precision():
            # Hidden state at x[-1] predicts y[0]. Do not score the final response as an input.
            hidden = network.hidden(extend(batch, reply))[
                0, length - 1 : length + len(reply) - 1
            ].contiguous()
        if hidden.size(0) != len(reply) or not torch.isfinite(hidden).all():
            raise ArithmeticError(f"Invalid teacher states for {row['id']}.")
        if real and not cached:
            save_tensors(path, {"reply": reply, "hidden": hidden}, prompt=row["sha256"])
            save_json(
                record,
                dict(
                    **row,
                    response_tokens=len(reply),
                    stopped=reply[-1].item() in network.reader.eos,
                    teacher=identity,
                    target_sha256=sha256(path),
                ),
            )
        if index % (10 * world.size) == 0:
            world.log(f"Teacher {index + 1}/{len(rows)}")
        del batch, reply, hidden
    world.wait()
    if world.primary:
        merged = []
        for row in rows:
            item = read_json(target_file(root, row).with_suffix(".json"))
            if item["teacher"] != identity or any(item[k] != v for k, v in row.items()):
                raise ValueError("Teacher index and inputs disagree.")
            merged.append(item)
        save_json(out / "rows.json", merged)
        world.log(
            f"Cached {len(merged)} teacher responses, "
            f"{sum(item['stopped'] for item in merged)} normal stops"
        )
    world.wait()
