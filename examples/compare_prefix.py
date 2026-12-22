"""Offline numerical check of physical exports against a dynamically masked router.

By default run a small Qwen3.5 with the real 40-layer, 256-expert, top-8 geometry.
To compare a verified full checkpoint and an export on CPU, pass both paths.
This tests export equivalence on the given input. It does not measure accuracy.
"""

import argparse
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import (
    Qwen3_5MoeConfig,
    Qwen3_5MoeForConditionalGeneration,
    Qwen3_5Tokenizer,
)

from nmoe.catalog import MODELS, kept_experts, load_order
from nmoe.checkpoint import INDEX, write_json
from nmoe.export import export, verify
from nmoe.training.native_qwen import restrict


def tiny_checkpoint(dst):
    cfg = Qwen3_5MoeConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 16,
            "num_hidden_layers": 40,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 1,
            "max_position_embeddings": 128,
            "moe_intermediate_size": 8,
            "shared_expert_intermediate_size": 8,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "mrope_section": [1, 1, 2],
                "partial_rotary_factor": 1.0,
            },
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "patch_size": 4,
            "temporal_patch_size": 1,
            "spatial_merge_size": 2,
            "out_hidden_size": 16,
            "num_position_embeddings": 16,
        },
    )
    net = Qwen3_5MoeForConditionalGeneration(cfg).eval()
    dst.mkdir()
    net.config.save_pretrained(dst)
    # Keep all 64 IDs inside the tiny embedding table, also after AutoTokenizer reload.
    pieces = ["[PAD]", "[BOS]", "[EOS]", "[UNK]"]
    pieces += list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ01234567")
    tokenizer = Qwen3_5Tokenizer(
        vocab={piece: i for i, piece in enumerate(pieces)},
        merges=[],
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}",
    )
    tokenizer.save_pretrained(dst)
    write_json(
        dst / "expert_order.json", {"model": MODELS["q35"]["name"], "order": load_order("q35")}
    )
    tensors = net.state_dict()
    file = "example.safetensors"
    save_file(tensors, str(dst / file), metadata={"format": "pt"})
    payload = sum(t.numel() * t.element_size() for t in tensors.values())
    write_json(
        dst / INDEX,
        {"metadata": {"total_size": payload}, "weight_map": dict.fromkeys(tensors, file)},
    )
    return net


@torch.inference_mode()
def compare(widths):
    torch.manual_seed(43)
    torch.set_num_threads(1)
    ids = torch.tensor([[1, 11, 32, 6, 7, 37, 8, 39, 14, 20, 3, 55]])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model = tiny_checkpoint(root / "full")
        export("q35", root / "full", root / "out", widths)
        for b in widths:
            directory = root / "out" / f"M{b}"
            verify(directory)
            with ExitStack() as hooks:
                layers = model.model.language_model.layers
                for layer, keep in zip(layers, kept_experts("q35", b), strict=True):
                    hooks.enter_context(layer.mlp.gate.register_forward_hook(restrict(keep)))
                expected = model(input_ids=ids, use_cache=False).logits
            compact, info = Qwen3_5MoeForConditionalGeneration.from_pretrained(
                directory, dtype=torch.float32, output_loading_info=True, local_files_only=True
            )
            if any(
                info.get(k)
                for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
            ):
                raise ValueError("Strict reload failed.")
            logits = compact.eval()(input_ids=ids, use_cache=False).logits
            torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-4)
            if not torch.equal(logits.argmax(-1), expected.argmax(-1)):
                raise ValueError("Different greedy tokens.")
            print(
                f"{b:3d} experts   max |logit difference| = {(logits - expected).abs().max():.3g}"
                f"   greedy tokens match at all {ids.shape[1]} positions"
            )


def pair(full, physical):
    """Match the export to the full release or to the same local recovery."""
    from nmoe.checkpoint import read_json, sha256
    from nmoe.hub import verify_source
    from nmoe.provenance import ORDER

    info = verify(physical, fast=True)
    key, width = info["model"], info["experts"]
    total = MODELS[key]["experts"]
    if width >= total:
        raise ValueError("Choose an export smaller than the full network.")
    if info.get("origin"):
        source = verify(full, fast=True)
        if (
            source.get("origin") != info["origin"]
            or source["model"] != key
            or source["experts"] != total
            or sha256(full / ORDER) != sha256(physical / ORDER)
        ):
            raise ValueError("Pair this export with its own full recovered/ directory.")
    else:
        verify_source(key, full, fast=True)
    record = read_json(physical / "export_manifest.json")
    if record["source_index_sha256"] != sha256(full / INDEX):
        raise ValueError("Source index and export do not match.")
    return key, width, record["original_expert_ids"]


@contextmanager
def request(path, key, width, prompt, image, reference_dir):
    from nmoe.inference import inputs, load_model

    if key == "ds41":
        from nmoe.deepseek import cpu_request, load_tokenizer

        tokenizer = load_tokenizer(path)
        with cpu_request(
            path,
            tokenizer,
            prompt,
            experts=width,
            reference_dir=reference_dir,
            max_new_tokens=1,
            image=image,
            reasoning=False,
        ) as prepared:
            yield prepared
        return
    if reference_dir is not None:
        raise ValueError("--reference-dir applies to DeepSeek-V4.1-Flash only.")
    _, batch = inputs(path, key, prompt, image)
    if key in {"q4", "q38"}:
        from nmoe.mapped import load_mapped

        net = load_mapped(path)
    else:
        net = load_model(path, key, "cpu")
    yield net, batch


@contextmanager
def project_kept_rows(gate, keep):
    """Run the parent's native Qwen gate at the export width, retaining the full expert bank."""
    rows = torch.tensor(keep, device=gate.weight.device)
    weight, width = gate.weight, gate.num_experts

    def native_ids(module, args, result):
        logits, scores, slots = result
        return logits, scores, rows[slots]

    try:
        gate.weight = torch.nn.Parameter(weight.index_select(0, rows), requires_grad=False)
        gate.num_experts = len(keep)
        with gate.register_forward_hook(native_ids):
            yield
    finally:
        gate.weight, gate.num_experts = weight, width


@torch.inference_mode()
def compare_files(
    full, physical, prompt, image=None, reference_dir=None, *, match_router_shape=False
):
    """Load one model at a time. Compare original expert IDs at every input position."""
    import gc

    from nmoe.training.routing import route, routed_layers

    key, width, keep = pair(full, physical)
    if match_router_shape:
        if key not in {"q35", "q4"}:
            raise ValueError("--match-router-shape supports Qwen3.5-35B-A3B and Qwen4-35B-A3B.")
        print(f"Projecting {width} retained router rows on both sides.", flush=True)

    def forward(path, wide):
        selections = []

        def record(ids):
            def observe(router, args, result):
                chosen = result[-1]
                if ids is not None:
                    chosen = ids[chosen]
                selections.append(chosen.reshape(-1, chosen.shape[-1]).clone())

            return observe

        size = MODELS[key]["experts"] if wide else width
        with (
            request(path, key, size, prompt, image, reference_dir) as (net, batch),
            ExitStack() as hooks,
        ):
            layers = routed_layers(key, net, experts=size)
            if wide and not match_router_shape:
                hooks.enter_context(route(key, layers, keep))
            for layer, ids in zip(layers, keep, strict=True):
                if wide and match_router_shape:
                    hooks.enter_context(project_kept_rows(layer.gate, ids))
                hook = record(None if wide else torch.tensor(ids))
                hooks.enter_context(layer.gate.register_forward_hook(hook))
            if key == "ds41":
                logits = net(**batch)[1]
            else:
                logits = net(**batch, use_cache=False).logits
            logits = logits.float().reshape(-1, logits.size(-1))
            tokens = batch["input_ids"].flatten().clone()
        expected_ids = (len(keep), tokens.numel(), MODELS[key]["top_k"])
        if len(selections) != len(keep) or not torch.isfinite(logits).all():
            raise ValueError("Invalid routes or logits.")
        routes = torch.stack(selections)
        if tuple(routes.shape) != expected_ids:
            raise ValueError("Missing route choices.")
        return tokens, routes, logits

    tokens, expected, reference = forward(full, True)
    print(
        f"{MODELS[key]['name']} restricted to {width} experts at {tokens.numel()} positions.",
        flush=True,
    )
    gc.collect()
    actual_tokens, ids, logits = forward(physical, False)
    torch.testing.assert_close(tokens, actual_tokens)
    greedy = logits.argmax(-1)
    baseline = reference.argmax(-1)
    print(f"Native route IDs equal: {(ids == expected).sum().item()}/{ids.numel()}")
    print(f"Greedy tokens equal: {(baseline == greedy).sum().item()}/{len(greedy)}")
    print(f"Max logit difference: {(reference - logits).abs().max().item():.6g}")
    torch.testing.assert_close(ids, expected)
    torch.testing.assert_close(greedy, baseline)
    torch.testing.assert_close(reference, logits, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts", type=int, nargs="+", default=[16, 77, 128])
    parser.add_argument("--source", type=Path, help="Verified full release or recovered/ folder")
    parser.add_argument("--export", type=Path, help="Verified physical export from this model")
    parser.add_argument(
        "--prompt", default="What is two plus three? Answer with just the number."
    )
    parser.add_argument("--image", type=Path)
    parser.add_argument(
        "--reference-dir", type=Path, help="Pinned DeepSeek-V4.1-Flash inference folder"
    )
    parser.add_argument(
        "--match-router-shape",
        action="store_true",
        help="Select parent router rows before projection to control BF16 rounding "
        "(Qwen3.5-35B-A3B and Qwen4-35B-A3B).",
    )
    args = parser.parse_args()
    if bool(args.source) != bool(args.export) or (args.match_router_shape and not args.source):
        parser.error("Provide both --source and --export.")
    if args.source:
        compare_files(
            args.source,
            args.export,
            args.prompt,
            args.image,
            args.reference_dir,
            match_router_shape=args.match_router_shape,
        )
    else:
        compare(args.experts)
