"""A single-process DeepSeek-V4.1 Flash generation check on CPU.

The upstream reference is obtained separately. Only the pinned source files
are accepted. No TileLang, weight conversion or model server is needed here.
"""

import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

from .checkpoint import INDEX, read_header, read_json
from .layout import group_shards

REVISION = "314113f8a7dadb388215396ba5fbee2c610a04d6"
FILES = {
    "config.json": "2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809",
    "engram.py": "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897",
    "image_processor.py": "482759e3bcc4e9bb5ee582b244cc563f5d0e163d8b48dda91ebb7106e62f9272",
    "model.py": "e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d",
    "vision.py": "5d49edc196a4ef22384abe76d35a40098cbe1e74b586c8f66a2edff4f076b26c",
}


def load_tokenizer(directory):
    """Use the pinned tokenizer class without resolving an unrelated model config."""
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(directory, local_files_only=True)


def _checked(path, name):
    b = (Path(path) / name).read_bytes()
    if hashlib.sha256(b).hexdigest() != FILES[name]:
        raise ValueError(f"Incorrect DeepSeek reference file {name}. Use revision {REVISION}.")
    return b


def reference_config(path, experts):
    """Change only the main routed layers. DSpark retains its own expert count."""
    cfg = json.loads(_checked(path, "config.json"))
    cfg["n_routed_experts"] = experts
    return cfg


@contextmanager
def _reference(path):
    """Scope the upstream reference's bare imports to this single CLI invocation."""
    import torch

    from . import ds_kernels

    sources = {name: _checked(path, name) for name in FILES if name.endswith(".py")}
    names = ["_nmoe_deepseek", "engram", "vision", "image_processor", "kernel", "encoding"]
    original = {name: sys.modules.get(name) for name in names}
    original_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        sys.modules["kernel"] = ds_kernels
        placeholder = ModuleType("encoding")
        placeholder.IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"
        sys.modules["encoding"] = placeholder
        for name in ("engram", "image_processor", "vision", "model"):
            mod_name = "_nmoe_deepseek" if name == "model" else name
            mod = ModuleType(mod_name)
            filename = name + ".py"
            mod.__file__ = str(Path(path) / filename)
            sys.modules[mod_name] = mod
            # Compile the verified bytes directly. Do not import unverified
            # neighboring files, cached bytecode or code from the checkpoint.
            exec(compile(sources[filename], mod.__file__, "exec"), mod.__dict__)  # noqa: S102
        yield sys.modules["_nmoe_deepseek"], sys.modules["image_processor"]
    finally:
        torch.set_default_dtype(original_dtype)
        for name, value in original.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


def _mapped_weights(directory):
    import torch

    kinds = {
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "I8": torch.int8,
        "F8_E8M0": torch.float8_e8m0fnu,
        "F8_E4M3": torch.float8_e4m3fn,
    }
    weights = {}
    for file, keys in group_shards(read_json(directory / INDEX)["weight_map"]).items():
        p = directory / file
        meta, base = read_header(p, keys)
        raw = torch.from_file(str(p), shared=False, size=p.stat().st_size, dtype=torch.uint8)
        for name, item in meta.items():
            start, end = item["data_offsets"]
            dtype = kinds[item["dtype"]]
            data = raw[base + start : base + end]
            if data.storage_offset() % dtype.itemsize:
                data = data.clone()
            value = data.view(dtype).reshape(item["shape"])
            if ".experts." in name and value.dtype == torch.int8:
                value = value.view(torch.float4_e2m1fn_x2)
            weights[name] = value
    return weights


def _attach(model, weights):
    import torch

    from .ds_kernels import expand8

    params = dict(model.named_parameters())
    extras = weights.keys() - params.keys()
    missing = params.keys() - weights.keys()
    if missing or any(not n.endswith(".wo_a.scale") for n in extras):
        raise ValueError(
            f"Native key mismatch. Missing {sorted(missing)[:4]}, extra {sorted(extras)[:4]}."
        )
    targets = dict(model.named_modules())
    for key, param in params.items():
        value = weights.pop(key)
        if key.endswith(".wo_a.weight"):
            value = expand8(value, weights.pop(key.removesuffix("weight") + "scale"))
        elif param.dtype == torch.float32 and value.dtype == torch.bfloat16:
            # The reference promotes the attention compressor and output head
            # for accumulation. This conversion is exact for stored BF16 values.
            value = value.float()
        if param.shape != value.shape or param.dtype != value.dtype:
            raise ValueError(
                f"Wrong tensor {key}. Expected {tuple(param.shape)} {param.dtype}, "
                f"got {tuple(value.shape)} {value.dtype}."
            )
        prefix, _, attr = key.rpartition(".")
        setattr(targets[prefix], attr, torch.nn.Parameter(value, requires_grad=False))
    if weights:
        raise ValueError("Some checkpoint tensors were not used.")
    for layer in targets.values():
        if getattr(layer, "scale", None) is not None and hasattr(layer, "weight"):
            layer.weight.scale = layer.scale


@contextmanager
def cpu_request(
    directory, tokenizer, prompt, *, experts, reference_dir, max_new_tokens, image, reasoning
):
    import torch

    if not reference_dir:
        raise ValueError(
            "Point --reference-dir to the pinned DeepSeek inference folder. "
            "See docs/INFERENCE.md."
        )
    if torch.distributed.is_initialized():
        raise ValueError("Run the CPU check in one process without a distributed process group.")
    cfg = reference_config(reference_dir, experts)
    with _reference(reference_dir) as (ref, processor), torch.inference_mode():
        content = [{"type": "text", "text": prompt}]
        images = []
        if image:
            content.insert(0, {"type": "image"})
            images.append({"url": str(Path(image).resolve(strict=True))})
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=reasoning,
        )
        args = ref.ModelArgs(**cfg, max_batch_size=1, temperature=0.0)
        ids, types, media = processor.prepare_vl_inputs(formatted, images, tokenizer, args)
        if not ids or len(ids) + max_new_tokens > 4096:
            raise ValueError("The CPU reference check supports 1–4096 total tokens.")
        args.max_seq_len = max(128, len(ids) + max_new_tokens)
        net = ref.Transformer(args, tokenizer)
        _attach(net, _mapped_weights(directory))
        net.eval()
        yield (
            net,
            {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "images": [media] if media else None,
                "token_types": torch.tensor([types]) if media else None,
            },
        )


def generate(
    directory, tokenizer, prompt, *, experts, reference_dir, max_new_tokens, image, reasoning
):
    import torch

    with cpu_request(
        directory,
        tokenizer,
        prompt,
        experts=experts,
        reference_dir=reference_dir,
        max_new_tokens=max_new_tokens,
        image=image,
        reasoning=reasoning,
    ) as (net, batch):
        x = batch["input_ids"]
        at = 0
        output = []
        for _ in range(max_new_tokens):
            y, logits, _ = net(
                x,
                at,
                images=batch["images"] if not at else None,
                token_types=batch["token_types"] if not at else None,
            )
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite DeepSeek logits.")
            token = y.reshape(-1)[-1].item()
            if token == tokenizer.eos_token_id:
                break
            output.append(token)
            at += x.size(1)
            x = torch.tensor([[token]], dtype=torch.long)
        from .inference import final_answer

        return final_answer(tokenizer, output, reasoning)
