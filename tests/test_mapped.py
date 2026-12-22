"""Exercise on-demand embedding lookup using the native Transformers implementations."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from test_native import small_config
from transformers import AutoModelForImageTextToText, Qwen4ExpConfig, Qwen4MoeConfig

from nmoe.checkpoint import INDEX
from nmoe.mapped import ShardedEmbedding, load_mapped


def test_cross_shard_gather():
    table = torch.nn.Embedding(48, 8, dtype=torch.bfloat16)
    split = ShardedEmbedding(table, 16)
    split.load_state_dict(
        {f"shard_{i}.weight": piece for i, piece in enumerate(table.weight.chunk(16))},
        assign=True,
    )
    ids = torch.tensor([[[47, 0, 47], [1, 3, 2], [34, 45, 46]]])
    assert torch.equal(split(ids), table(ids))
    assert split(ids[:, :0]).shape == (1, 0, 3, 8)
    assert split.weight.device.type == "cpu"
    for illegal in (-1, 48):
        with pytest.raises(IndexError, match="outside"):
            split(torch.tensor([illegal]))
    with pytest.raises(ValueError, match="equal-sized"):
        ShardedEmbedding(table, 5)


@pytest.mark.parametrize("cfg_type", [Qwen4MoeConfig, Qwen4ExpConfig])
def test_mapped_native_logits_and_generation(cfg_type, tmp_path):
    torch.manual_seed(12)
    config = small_config(
        cfg_type,
        num_hidden_layers=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=32,
        indexer_compress_ratio=4,
        ple_layer_ids=[2],
        ple_embed_dim=32,
        heads_per_ngram=2,
        ngram_vocab_size_base=127,
        make_ngram_vocab_size_divisible_by=128,
        split_ngram_parts=16,
    )
    cold = AutoModelForImageTextToText.from_config(
        config, dtype=torch.bfloat16, attn_implementation="eager"
    ).eval()
    config.save_pretrained(tmp_path)
    cold.generation_config.eos_token_id = [2, 3]
    cold.generation_config.save_pretrained(tmp_path)
    values = dict(cold.state_dict())
    name = next(k for k in values if k.endswith(".ngram_embedding.weight"))
    full = values.pop(name)
    base = name.removesuffix(".weight")
    for i, part in enumerate(full.chunk(16)):
        values[f"{base}.shard_{i}.weight"] = part.contiguous()
    # A split across noncontiguous files with two-digit shard indices.
    weight_map = {}
    for i in range(3):
        filename = f"part-{i}.safetensors"
        subset = {k: values[k] for k in sorted(values, reverse=True)[i::3]}
        save_file(subset, tmp_path / filename, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(subset, filename))
    (tmp_path / INDEX).write_text(json.dumps({"weight_map": weight_map}))

    from nmoe.mapped import place_mapped

    mapped = place_mapped(load_mapped(tmp_path), "cpu")
    assert mapped.generation_config.eos_token_id == [2, 3]
    assert set(mapped.state_dict()) == set(weight_map)
    assert not any(tensor.is_meta for tensor in mapped.state_dict().values())
    ids = torch.tensor([[1, 21, 27, 6, 11, 13, 21, 9]])
    with torch.inference_mode():
        assert torch.equal(cold(input_ids=ids).logits, mapped(input_ids=ids).logits)
        opts = {"input_ids": ids, "max_new_tokens": 4, "do_sample": False}
        assert torch.equal(cold.generate(**opts), mapped.generate(**opts))

    missing = dict(weight_map)
    missing.pop(f"{base}.shard_1.weight")
    (tmp_path / INDEX).write_text(json.dumps({"weight_map": missing}))
    with pytest.raises(ValueError, match="Index and tensors"):
        load_mapped(tmp_path)


def test_peak_units(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from measure_cpu import rss_bytes

    assert rss_bytes(5, "linux") == 5120
    assert rss_bytes(5, "darwin") == 5
    with pytest.raises(ValueError):
        rss_bytes(5, "win32")


@pytest.mark.parametrize("model,device", [("q4", "mps"), ("q35", "cpu")])
def test_reject_unsupported_settings(monkeypatch, model, device):
    import nmoe.inference as runtime

    monkeypatch.setattr(runtime, "verify", lambda *a, **kw: {"model": model})
    with pytest.raises(ValueError, match="supports Qwen4 and Qwen3.8"):
        runtime.generate(".", "hello", device=device, mmap_ngram=True)
