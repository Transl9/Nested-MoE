"""Compare the standard and mapped Qwen CPU loaders on the same verified export.

The standard pass still needs enough RAM to concatenate the entire table.
Passes run sequentially. No model tensors or generated text are written to disk.
"""

import argparse
import gc
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from measure_cpu import ARITHMETIC, CHART, CHART_REQUEST

from nmoe.catalog import model_id
from nmoe.checkpoint import sha256
from nmoe.export import verify
from nmoe.inference import inputs, load_model
from nmoe.mapped import load_mapped


@torch.inference_mode()
def forward(net, batch):
    routes = []

    def record(router, args, result):
        routes.append(result[2].cpu().clone())

    layers = net.model.language_model.layers
    with ExitStack() as hooks:
        for layer in layers:
            hooks.enter_context(layer.mlp.gate.register_forward_hook(record))
        logits = net(**batch, use_cache=False).logits[0].float()
    if len(routes) != len(layers) or not torch.isfinite(logits).all():
        raise ValueError("Invalid routes or logits in this pass.")
    return torch.stack(routes), logits


def compare(folder):
    info = verify(folder, fast=True)
    model = info["model"]
    if model not in ("q4", "q38"):
        raise ValueError("Use an exported Qwen4 or Qwen3.8 checkpoint.")
    batches = {
        "text": inputs(folder, model, ARITHMETIC)[1],
        "image": inputs(folder, model, CHART_REQUEST, CHART)[1],
    }
    standard = load_model(folder, model, "cpu")
    reference = {name: forward(standard, batch) for name, batch in batches.items()}
    del standard
    gc.collect()
    mapped = load_mapped(folder)
    report = {
        "model": model_id(model),
        "experts": info["experts"],
        "export_manifest_sha256": sha256(folder / "export_manifest.json"),
        "image_sha256": sha256(CHART),
    }
    for name, batch in batches.items():
        routes, logits = forward(mapped, batch)
        ref, scores = reference[name]
        if scores.shape != logits.shape or ref.shape != routes.shape:
            raise ValueError(f"Shape mismatch on the {name} input.")
        report[name] = {
            "positions": len(logits),
            "logit_values": logits.numel(),
            "max_abs_difference": (scores - logits).abs().max().item(),
            "matching_greedy_tokens": (scores.argmax(-1) == logits.argmax(-1)).sum().item(),
            "matching_routes": (ref == routes).sum().item(),
            "routed_ids": ref.numel(),
        }
        torch.testing.assert_close(ref, routes, rtol=0, atol=0)
        torch.testing.assert_close(scores, logits, rtol=0, atol=0)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Verified M<count> export")
    print(json.dumps(compare(parser.parse_args().folder), indent=2))
