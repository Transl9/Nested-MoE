"""Native multimodal prompts, model-specific verification and calibration positions."""

import io
import json
from contextlib import contextmanager

import numpy as np
import torch
from safetensors import safe_open

from .. import deepseek
from ..checkpoint import read_json, sha256
from ..inference import _trusted_files
from ..provenance import digest
from . import data
from .distributed import save_json, save_tensors
from .reference_verifier import score, verifier_metadata
from .sources import check_assets


def messages(row):
    content = []
    spans = row["question"].split("<image>")
    if len(spans) != len(row["images"]) + 1:
        raise ValueError(f"Image markers do not match {row['id']}.")
    for i, text in enumerate(spans):
        if i:
            content.append({"type": "image", "image": row["images"][i - 1]})
        if text:
            content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]


class Codec:
    def __init__(self, model, processor, config, eos, reference=None):
        self.model = model
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.reference = reference
        self.eos = tuple(eos) if isinstance(eos, list) else (eos,)
        self.open, self.close = (
            self.tokenizer.convert_tokens_to_ids(t) for t in ("<think>", "</think>")
        )
        self.media = {
            config[k] for k in ("image_token_id", "video_token_id") if config.get(k) is not None
        }
        self.forbidden = {
            "glm": {154824, 154825, 154826, 154828},
            "ds41": {0, 128799, 128803, 128804},
        }.get(model, {self.tokenizer.convert_tokens_to_ids("<|im_start|>")})
        self.forbidden.update((*self.eos, self.open, self.close))
        if (
            self.open == self.close
            or None in self.forbidden
            or self.tokenizer.unk_token_id in self.forbidden
            or not self.eos
        ):
            raise ValueError("Native reasoning or end token is missing.")

    def probe(self, reply, metadata):
        ids = reply.tolist()
        result = score(
            ids,
            "stop" if ids and ids[-1] in self.eos else "length",
            metadata,
            lambda final: self.tokenizer.decode(final, skip_special_tokens=False),
            controls=(self.eos, self.close, self.forbidden),
        )
        return result["reward"] == 1.0

    def encode(self, row):
        chat = messages(row)
        if self.reference is not None:
            _, images, cfg = self.reference
            template = self.tokenizer.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            media = []
            for image in row["images"]:
                stream = io.BytesIO()
                image.save(stream, format="PNG")
                media.append({"data": stream.getvalue()})
            ids, types, patch_list = images.prepare_vl_inputs(
                template, media, self.tokenizer, cfg
            )
            batch = {"input_ids": torch.tensor([ids]), "token_types": torch.tensor([types])}
            for j, image in enumerate(patch_list or []):
                batch[f"patch_{j}"] = image.patches
                batch[f"types_{j}"] = image.types
                batch[f"grid_{j}"] = torch.tensor([image.start, image.n_vit_h, image.n_vit_w])
            if len(patch_list or []) != len(row["images"]):
                raise ValueError(f"Image count changed in {row['id']}.")
        else:
            options = (
                {"reasoning_effort": "high"}
                if self.model in ("q4", "glm")
                else {}
                if self.model == "vl"
                else {"enable_thinking": True}
            )
            raw = self.processor.apply_chat_template(
                chat,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                **options,
            )
            batch = {k: t for k, t in raw.items() if torch.is_tensor(t)}
            if len(batch["image_grid_thw"]) != len(row["images"]):
                raise ValueError(f"Image count changed in {row['id']}.")
        ids = batch["input_ids"]
        if ids.ndim != 2 or ids.size(0) != 1 or self.open not in ids[0].tolist():
            raise ValueError(f"Missing reasoning prefix in {row['id']}.")
        return batch


@contextmanager
def codec(model, folder, reference=None):
    import transformers

    check_assets(model, folder)
    config = read_json(folder / "config.json")
    if model == "ds41":
        tokenizer = deepseek.load_tokenizer(folder)
        with deepseek._reference(reference) as (ref, processor):
            args = ref.ModelArgs(
                **deepseek.reference_config(reference, config["text_config"]["n_routed_experts"])
            )
            yield Codec(model, tokenizer, config, config["eos_token_id"], (ref, processor, args))
    else:
        processor = transformers.AutoProcessor.from_pretrained(
            folder, local_files_only=True, trust_remote_code=_trusted_files(model, folder)
        )
        generation = read_json(folder / "generation_config.json")
        yield Codec(model, processor, config, generation["eos_token_id"])


def continuation(reader, text):
    """Read the text following the native generation prefix, ending with one EOS."""
    text = text.removeprefix("<think>")
    ids = reader.tokenizer.encode(text, add_special_tokens=False)
    if not ids or any(
        token in reader.forbidden - {reader.close} or token in reader.media for token in ids
    ):
        raise ValueError(
            "Use response text following the thinking prefix, without chat or media tokens."
        )
    if ids.count(reader.close) != 1:
        raise ValueError("Include a single </think> boundary before the final answer.")
    return torch.tensor([*ids, reader.eos[0]], dtype=torch.long)


def prepare(folder, reader, path, limit, world, source, *, calibration, context):
    """Only the question and images are sent to the model."""
    stream = data.rows(
        path, limit, calibration=calibration, rank=world.rank, size=world.size, decode=True
    )
    expected = source["count"]
    folder.mkdir(parents=True, exist_ok=True)
    computed = []
    for index, fingerprint, row in stream:
        inputs = reader.encode(row)
        extra = {}
        if calibration:
            inputs["continuation"] = continuation(reader, row["response"])
            extra = {"calibration": True, "response_tokens": len(inputs["continuation"])}
        if inputs["input_ids"].size(1) + extra.get("response_tokens", 0) > context:
            raise ValueError(f"Increase --context for {row['id']}.")
        path = folder / f"{index:05d}.safetensors"
        save_tensors(path, inputs, reference=json.dumps(verifier_metadata(row)), row=row["id"])
        computed.append(
            dict(
                id=row["id"],
                position=index,
                prompt_tokens=inputs["input_ids"].size(1),
                images=len(row["images"]),
                sha256=sha256(path),
                fingerprint=fingerprint,
                **extra,
            )
        )
        if index % (100 * world.size) == 0:
            world.log(f"Prepared {index + 1}/{expected} prompts")
    save_json(folder / f"rows-{world.rank}.json", computed)
    world.wait()
    if world.primary:
        rows = [r for i in range(world.size) for r in read_json(folder / f"rows-{i}.json")]
        rows.sort(key=lambda row: row["position"])
        if [row["position"] for row in rows] != list(range(expected)):
            raise ValueError("Incomplete conversion.")
        if digest([row.pop("fingerprint") for row in rows]) != source["sha256"]:
            raise ValueError("Input records or images changed during preparation.")
        save_json(folder / "rows.json", rows)
        world.log(
            f"Prepared {len(rows)} prompts with {sum(row['images'] for row in rows)} images"
        )
    world.wait()


def prompt(root, row, device):
    folder = "calibration" if row.get("calibration") else "inputs"
    path = root / folder / f"{row['position']:05d}.safetensors"
    if sha256(path) != row["sha256"]:
        raise ValueError(f"Changed or incomplete prompt {row['id']}.")
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata()
        if meta["row"] != row["id"]:
            raise ValueError("Prompt and answer metadata disagree.")
        inputs = {k: f.get_tensor(k).to(device) for k in sorted(f.keys())}
    return inputs, json.loads(meta["reference"])


def extend(batch, reply):
    """Extend text-aligned masks only. Images and grid positions remain unchanged."""
    result = dict(batch)
    if reply.ndim != 1 or reply.dtype != torch.long or not reply.numel():
        raise ValueError("Expected a nonempty one-dimensional int64 response.")
    values = {
        "attention_mask": 1,
        "mm_token_type_ids": 0,
        "token_type_ids": 0,
        "token_types": -1,
    }
    for k, x in batch.items():
        if k == "input_ids":
            result[k] = torch.cat((x, reply.to(x.device)[None]), dim=1)
        elif k in values:
            result[k] = torch.cat((x, x.new_full((1, reply.numel()), values[k])), dim=1)
    return result


def grid(ids, prompt_length, reader, offset, stride=4):
    """Position t is an ending if t+1 closes reasoning or finishes the answer."""
    ids = np.asarray(ids, dtype=np.int64)
    positions = np.arange(-offset % stride, len(ids), stride, dtype=np.int64)
    opens = np.flatnonzero(ids[:prompt_length] == reader.open)
    if not len(opens):
        raise ValueError("Calibration prompt lacks a reasoning boundary.")
    response = (positions >= opens[-1]) & ~np.isin(ids[positions], list(reader.media))
    next_tokens = np.append(ids, -1)[positions + 1]
    # The original collector considers all sampled controls, including user-turn ends.
    endings = np.isin(next_tokens, (*reader.eos, reader.close))
    return positions, response, endings
