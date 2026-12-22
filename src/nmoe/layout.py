"""Tensor layouts for the released full checkpoints. Keep complete expert blocks."""

import re
from collections import defaultdict

from .catalog import get_model


def expert_field(model):
    return "n_routed_experts" if model in ("ds41", "glm") else "num_experts"


def check_config(model, config, count):
    spec = get_model(model)
    text = config.get("text_config", {})
    got = (
        config.get("model_type"),
        text.get("num_hidden_layers"),
        text.get(expert_field(model)),
        text.get("num_experts_per_tok"),
    )
    expected = (spec["model_type"], spec["layers"] + spec["dense"], count, spec["top_k"])
    if got != expected or text.get("first_k_dense_replace", 0) != spec["dense"]:
        raise ValueError(
            f"Wrong architecture for {spec['name']}. Expected {expected}, got {got}."
        )


def config_for_export(config, model, count):
    text = {**config["text_config"], expert_field(model): count}
    return {**config, "text_config": text}


def routed_layout(model, keys, count):
    """Map each routed tensor to (layer, native expert ID or None for an axis-0 slice)."""
    spec = get_model(model)
    if model == "ds41":
        axes = ("gate.weight", "gate.bias", "gate.bias_vl")
        blocks = [f"w{n}.{kind}" for n in (1, 2, 3) for kind in ("weight", "scale")]
    elif model == "glm":
        axes = ("gate.weight", "gate.e_score_correction_bias")
        blocks = ["gate_proj.weight", "up_proj.weight", "down_proj.weight"]
    else:
        axes = ("gate.weight", "experts.gate_up_proj", "experts.down_proj")
        blocks = []
    routed = {}
    for i in range(spec["layers"]):
        prefix = (
            f"layers.{i}.ffn."
            if model == "ds41"
            else f"model.language_model.layers.{i + spec['dense']}.mlp."
        )
        for suffix in axes:
            routed[prefix + suffix] = (i, None)
        for suffix in blocks:
            for j in range(count):
                routed[f"{prefix}experts.{j}.{suffix}"] = (i, j)
    missing = routed.keys() - keys
    if missing:
        raise ValueError(f"Missing {len(missing)} routed tensors, including {min(missing)}.")
    for name in keys:
        # The auxiliary DeepSeek prediction branch has independent routing.
        if name.startswith("mtp.") and model == "ds41":
            continue
        if name not in routed and re.search(r"(?:^|\.)(?:experts|gate|router)\.", name):
            raise ValueError(f"Unexpected routed tensor {name}.")
    return routed


def group_shards(mapping):
    by_file = defaultdict(set)
    for name, filename in mapping.items():
        if not isinstance(filename, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*\.safetensors", filename
        ):
            raise ValueError(f"Invalid checkpoint filename {filename!r}.")
        by_file[filename].add(name)
    return dict(sorted(by_file.items()))


def compact(kept):
    return [{native: j for j, native in enumerate(row)} for row in kept]


def transform(header, routed, remap, original_count):
    """Build an output header and coalesced byte spans relative to the data section."""
    out, spans = {}, []
    cursor = 0

    def add(start, end):
        nonlocal cursor
        if spans and spans[-1][1] == start:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
        cursor += end - start

    for name, entry in sorted(header.items(), key=lambda pair: pair[1]["data_offsets"][0]):
        start, end = entry["data_offsets"]
        shape = entry["shape"]
        dest, mark = name, cursor
        if name in routed:
            layer, expert = routed[name]
            selected = remap[layer]
            if expert is None:
                if not shape or shape[0] != original_count or (end - start) % original_count:
                    raise ValueError(f"Invalid expert axis for {name}: {shape}.")
                stride = (end - start) // original_count
                for native in selected:
                    add(start + stride * native, start + stride * (native + 1))
                shape = [len(selected), *shape[1:]]
            else:
                if expert not in selected:
                    continue
                dest = name.replace(f".experts.{expert}.", f".experts.{selected[expert]}.")
                add(start, end)
        else:
            add(start, end)
        if dest in out:
            raise ValueError(f"Duplicate output tensor {dest}.")
        out[dest] = {"dtype": entry["dtype"], "shape": shape, "data_offsets": [mark, cursor]}
    return out, spans, cursor
