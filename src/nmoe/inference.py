"""Generation from a physical export. Custom tokenizer and reference code are checksum-pinned."""

from pathlib import Path

from .checkpoint import sha256
from .export import Q4_ASSETS, verify

ARCH = {
    "q4": "Qwen4MoeForConditionalGeneration",
    "q38": "Qwen4ExpForConditionalGeneration",
    "vl": "Qwen3VLMoeForConditionalGeneration",
    "q35": "Qwen3_5MoeForConditionalGeneration",
    "q36": "Qwen3_5MoeForConditionalGeneration",
    "q122": "Qwen3_5MoeForConditionalGeneration",
    "glm": "Glm5NextForConditionalGeneration",
}


def _trusted_files(model, directory):
    if model != "q4":
        return False
    from .hub import manifest

    files = manifest("q4")
    for name in (*Q4_ASSETS, "tokenizer_config.json", "processor_config.json"):
        if sha256(directory / name) != files[name]["sha256"]:
            raise ValueError(f"Unexpected local code or configuration: {name}.")
    return True


def inputs(directory, model, prompt, image=None, *, reasoning=False):
    """Format a user message with the model's own controls and media processor."""
    import torch
    import transformers

    directory = Path(directory)
    kwargs = {"local_files_only": True, "trust_remote_code": _trusted_files(model, directory)}
    if model == "q4":
        controls = {"reasoning_effort": "high" if reasoning else "off"}
    elif model == "glm":
        controls = {"reasoning_effort": "high" if reasoning else "low"}
    elif model == "vl":
        controls = {}
    else:
        controls = {"enable_thinking": reasoning}
    if image is not None:
        from PIL import Image

        with Image.open(image) as im:
            rgb = im.convert("RGB")
        processor = transformers.AutoProcessor.from_pretrained(directory, **kwargs)
        content = [{"type": "image", "image": rgb}, {"type": "text", "text": prompt}]
    else:
        processor = transformers.AutoTokenizer.from_pretrained(directory, **kwargs)
        content = prompt
    batch = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        **controls,
    )
    if torch.is_tensor(batch):
        batch = {"input_ids": batch}
    elif isinstance(batch, list):
        batch = {"input_ids": torch.as_tensor(batch).reshape(1, -1)}
    if not batch["input_ids"].numel():
        raise ValueError(
            "The tokenizer produced no input tokens. Check the prompt and tokenizer."
        )
    if "attention_mask" not in batch:
        batch["attention_mask"] = torch.ones_like(batch["input_ids"])
    return getattr(processor, "tokenizer", processor), batch


def load_model(directory, model, device="auto"):
    import torch
    import transformers

    cls = getattr(transformers, ARCH[model])
    options = {
        "local_files_only": True,
        "dtype": torch.bfloat16,
        "device_map": device if isinstance(device, dict) or device == "auto" else {"": device},
    }
    if device == "cpu":
        options["attn_implementation"] = "eager"
    net, info = cls.from_pretrained(directory, output_loading_info=True, **options)
    problems = {
        k: list(info[k])[:4]
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if info.get(k)
    }
    if problems:
        raise ValueError(f"Checkpoint failed strict loading: {problems}")
    return net.eval()


def final_answer(tokenizer, ids, expects_boundary):
    """Do not present a model's unfinished thinking prefix as its answer."""
    if expects_boundary:
        marker = tokenizer.convert_tokens_to_ids("</think>")
        if (
            marker is None
            or marker == getattr(tokenizer, "unk_token_id", None)
            or marker not in ids
        ):
            raise ValueError("Model did not reach its final answer. Increase --max-new-tokens.")
        ids = ids[ids.index(marker) + 1 :]
    text = tokenizer.decode(ids, skip_special_tokens=True).strip()
    if not text:
        raise ValueError(
            "Empty final answer. Increase --max-new-tokens or check the chat template."
        )
    return text


def generate(
    directory,
    prompt,
    *,
    image=None,
    device="auto",
    max_new_tokens=256,
    reasoning=False,
    reference_dir=None,
    mmap_ngram=False,
    gpus=None,
    profile=False,
):
    """Deterministic single-request example. Use a serving engine for throughput."""
    if max_new_tokens <= 0 or not prompt.strip():
        raise ValueError("Provide text and a positive token limit.")
    path = Path(directory).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"Export directory does not exist: {path}")
    directory = path.resolve(strict=True)
    if not (directory / "export_manifest.json").is_file():
        if (directory / "config.json").is_file() and (directory / "expert_order.json").is_file():
            raise FileNotFoundError(
                f"Missing export_manifest.json in {directory}. 'nmoe run' requires an "
                "exported M<count> directory; export one first with 'nmoe export'."
            )
        raise FileNotFoundError(
            f"Not a valid Nested-MoE export directory (missing export_manifest.json): {directory}"
        )
    info = verify(directory, fast=True)
    import torch

    model = info["model"]
    if mmap_ngram and (
        model not in ("q4", "q38")
        or (device not in ("cpu", "auto") and torch.device(device).type != "cuda")
    ):
        raise ValueError("--mmap-ngram supports Qwen4 and Qwen3.8 on CPU or CUDA.")
    if gpus is not None:
        from .memory import device_map

        if device != "auto":
            raise ValueError(
                "Choose --gpus for the planned split or --device for a single device."
            )
        device = device_map(model, info["experts"], gpus, mmap_ngram)
        if torch.cuda.device_count() < gpus:
            raise ValueError(
                f"Requested {gpus} CUDA devices, found {torch.cuda.device_count()}."
            )
    if profile:
        if (
            not torch.cuda.is_available()
            or model == "ds41"
            or device == "cpu"
            or (mmap_ngram and device == "auto")
        ):
            raise ValueError(
                "--profile requires CUDA generation. Select --gpus with --mmap-ngram."
            )
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)
    if model == "ds41":
        if device not in ("cpu", "auto"):
            raise ValueError(
                "For a CPU check, pass --device cpu. For GPU inference, see docs/INFERENCE.md."
            )
        from . import deepseek

        tok = deepseek.load_tokenizer(directory)
        return deepseek.generate(
            directory,
            tok,
            prompt,
            experts=info["experts"],
            reference_dir=reference_dir,
            max_new_tokens=max_new_tokens,
            image=image,
            reasoning=reasoning,
        )
    if reference_dir:
        raise ValueError("--reference-dir is specific to DeepSeek-V4.1-Flash.")
    tok, batch = inputs(directory, model, prompt, image, reasoning=reasoning)
    if mmap_ngram:
        from .mapped import load_mapped

        net = load_mapped(directory)
        if device not in ("cpu", "auto"):
            from .mapped import place_mapped

            net = place_mapped(net, device)
    else:
        net = load_model(directory, model, device)
    if profile:
        loaded = [torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())]
    encoded = {k: v.to(net.device) for k, v in batch.items() if torch.is_tensor(v)}
    with torch.inference_mode():
        seq = net.generate(**encoded, do_sample=False, max_new_tokens=max_new_tokens)
    reply = seq[0, encoded["input_ids"].shape[1] :]
    if profile:
        import json
        import sys

        for i, size in enumerate(loaded):
            if size or torch.cuda.max_memory_allocated(i):
                print(
                    json.dumps(
                        {
                            "cuda": i,
                            "loaded_bytes": size,
                            "peak_allocated_bytes": torch.cuda.max_memory_allocated(i),
                            "peak_reserved_bytes": torch.cuda.max_memory_reserved(i),
                            "input_tokens": encoded["input_ids"].size(1),
                            "generated_tokens": reply.numel(),
                        }
                    ),
                    file=sys.stderr,
                )
    return final_answer(tok, reply.tolist(), reasoning or model in ("vl", "glm"))
