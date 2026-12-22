"""Build reduced native architectures in a disposable worker, with no external downloads.

Use test_backbones.py. Only this process changes model dimensions and checksums.
All processors and the DeepSeek reference are checked against the real file inventory.
"""

import os
import sys
import time
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file

from nmoe import deepseek as ds
from nmoe.catalog import MODELS
from nmoe.checkpoint import INDEX, read_json, sha256, write_json
from nmoe.export import export, verify
from nmoe.inference import ARCH
from nmoe.training import sources
from nmoe.training.__main__ import main
from nmoe.training.weights import conv_keys, encode4, encode8, storage_key

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
REFERENCE_CONFIG = ds.reference_config


def shrink(key, config):
    s = MODELS[key]
    t = config["text_config"]
    v = config["vision_config"]
    layers = s["layers"] + s["dense"]
    t.update(
        hidden_size=16,
        num_hidden_layers=layers,
        num_attention_heads=2,
        num_key_value_heads=2,
        moe_intermediate_size=8,
        num_experts_per_tok=s["top_k"],
        max_position_embeddings=4096,
    )
    v.update(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=16)
    if key == "glm":
        v.update(projection_intermediate_size=32)
        t.update(
            n_routed_experts=s["experts"],
            intermediate_size=32,
            linear_num_heads=2,
            linear_head_dim=8,
            kv_lora_rank=8,
            q_lora_rank=8,
            index_n_heads=2,
            index_head_dim=8,
            index_topk=32,
            qk_nope_head_dim=8,
            qk_head_dim=8,
            v_head_dim=8,
            hc_sinkhorn_iters=3,
        )
    else:
        v.update(deepstack_visual_indexes=[], num_position_embeddings=64)
        t.update(num_experts=s["experts"], head_dim=8)
        if key == "vl":
            t.update(
                rope_scaling={
                    "rope_type": "default",
                    "mrope_section": [2, 1, 1],
                    "mrope_interleaved": True,
                },
                intermediate_size=32,
            )
        else:
            t.update(
                linear_num_key_heads=1,
                linear_num_value_heads=2,
                linear_key_head_dim=8,
                linear_value_head_dim=8,
                shared_expert_intermediate_size=8,
                partial_rotary_factor=0.5,
                rope_parameters={
                    "rope_type": "default",
                    "partial_rotary_factor": 0.5,
                    "mrope_section": [1, 1, 0],
                },
            )
            if key in ("q4", "q38"):
                t.update(
                    hc_count=2,
                    hc_lowrank=8,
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
    if "mlp_layer_types" in t:
        t["mlp_layer_types"] = t["mlp_layer_types"][:layers]
    if "layer_types" in t:
        t["layer_types"] = t["layer_types"][:layers]
    return config


def small(ref, experts):
    cfg = REFERENCE_CONFIG(ref, experts)
    cfg.update(
        dim=32,
        moe_inter_dim=32,
        n_layers=4,
        n_mtp_layers=0,
        dspark_block_size=0,
        dspark_target_layer_ids=[],
        n_heads=2,
        n_activated_experts=2,
        q_lora_rank=32,
        head_dim=32,
        rope_head_dim=8,
        o_groups=1,
        o_lora_rank=32,
        window_size=16,
        kv_source_layers=[1, 3],
        index_source_layers=[1, 3],
        index_n_heads=2,
        index_head_dim=32,
        index_topk=16,
        candidate_source_layer=-1,
        candidate_topk_blocks=0,
        candidate_block_size=0,
        hc_sinkhorn_iters=3,
        engram_layer_ids=[1],
        engram_vocab_size=127,
        engram_num_embeddings=[640],
        engram_max_ngram_size=3,
        engram_n_heads=2,
        engram_head_dim=32,
        compress_ratios=[0, 2, 2, 1],
        vision_n_layers=1,
        vision_dim=32,
        vision_n_heads=2,
        vision_inter_dim=32,
        vision_max_n_token=28,
        vision_min_pixels=784,
    )
    return cfg


def init_ds(dest, reference_dir):
    cfg = read_json(dest / "config.json")
    t = cfg["text_config"]
    t.update(num_hidden_layers=4, n_routed_experts=16, num_experts_per_tok=2)
    write_json(dest / "config.json", cfg)
    tok = ds.load_tokenizer(dest)
    with ds._reference(reference_dir) as (ref, _proc):
        net = ref.Transformer(
            ref.ModelArgs(**small(reference_dir, 16), max_seq_len=1024, max_batch_size=1), tok
        )
        tensors = {}
        for n, v in net.named_parameters():
            if n.endswith(".scale"):
                continue
            if v.dtype == torch.float4_e2m1fn_x2:
                scale = torch.full(
                    (v.shape[0], v.shape[1] // 16), 2**-6, dtype=torch.float32
                ).to(torch.float8_e8m0fnu)
                t0 = torch.randn(v.shape[0], 2 * v.shape[1], dtype=torch.float32) * 0.03
                tensors[n] = encode4(t0, scale)
                tensors[n.removesuffix("weight") + "scale"] = scale
            elif v.dtype == torch.float8_e4m3fn or n.endswith(".wo_a.weight"):
                t0 = torch.randn(v.shape, dtype=torch.float32) * 0.03
                if ".engram.embed." in n:
                    scale = torch.full(
                        (len(v), v.size(1) // 32), 2**-11, dtype=torch.float32
                    ).to(torch.float8_e8m0fnu)
                    tensors[n] = (t0 * 2048).to(torch.float8_e4m3fn)
                    tensors[n.removesuffix("weight") + "scale"] = scale
                else:
                    tensors[n], tensors[n.removesuffix("weight") + "scale"] = encode8(t0)
            else:
                w = torch.randn(v.shape, dtype=torch.float32) * 0.03
                if "norm" in n:
                    w = torch.ones_like(w)
                tensors[n] = w.to(v.dtype if n != "head.weight" else torch.bfloat16)
        # Encourage short sequences in this random model. The test makes no quality claims.
        tensors["embed.weight"][128821] = 1.0
        tensors["head.weight"][1] = 0.7
        fname = "base.safetensors"
        save_file(tensors, dest / fname, metadata={"format": "pt"})
        write_json(
            dest / INDEX,
            {
                "metadata": {"total_size": sum(v.nbytes for v in tensors.values())},
                "weight_map": dict.fromkeys(tensors, fname),
            },
        )


def native_values(key, net):
    for name, v in net.state_dict().items():
        n = storage_key(key, name)
        if key == "vl" and ".mlp.experts." in n:
            v = v.transpose(1, 2)
        if key == "glm" and n.endswith(".self_attn.conv1d.weight"):
            yield from zip(conv_keys(n), v.chunk(3))
        elif key == "glm" and n.endswith(".experts.gate_up_proj"):
            for i, e in enumerate(v):
                gate, up = e.chunk(2)
                yield n.rsplit(".", 1)[0] + f".{i}.gate_proj.weight", gate
                yield n.rsplit(".", 1)[0] + f".{i}.up_proj.weight", up
        elif key == "glm" and n.endswith(".experts.down_proj"):
            for i, e in enumerate(v):
                yield n.rsplit(".", 1)[0] + f".{i}.down_proj.weight", e
        elif n.endswith("ngram_embedding.weight"):
            for i, p in enumerate(v.chunk(net.config.text_config.split_ngram_parts)):
                yield n.removesuffix(".weight") + f".shard_{i}.weight", p
        else:
            yield n, v


def init(key, dest, assets, reference_dir):
    torch.manual_seed(82)
    dest.mkdir(parents=True)
    sources.stage_assets(key, dest, assets)
    if key == "ds41":
        return init_ds(dest, reference_dir)
    cfg = shrink(key, read_json(dest / "config.json"))
    write_json(dest / "config.json", cfg)
    config = transformers.AutoConfig.from_pretrained(dest, local_files_only=True)
    net = getattr(transformers, ARCH[key])(config)
    print(key, "parameters", sum(p.numel() for p in net.parameters()), flush=True)
    dump = {
        n: (v.detach().to(torch.bfloat16) if v.is_floating_point() else v.detach())
        .contiguous()
        .clone()
        for n, v in native_values(key, net)
    }
    filename = "base.safetensors"
    save_file(dump, dest / filename, metadata={"format": "pt"})
    write_json(
        dest / INDEX,
        {
            "metadata": {"total_size": sum(v.nbytes for v in dump.values())},
            "weight_map": dict.fromkeys(dump, filename),
        },
    )


def fileinfo(p):
    return {"size": p.stat().st_size, "sha256": sha256(p)}


def patch(key, base):
    files = {n: fileinfo(base / n) for n in ["config.json", INDEX, "base.safetensors"]}
    sources.BASES[key] = {"repo": "random/" + key, "revision": "0" * 40, "files": files}
    upstream = sources.manifest
    sources.manifest = lambda k: {**upstream(k), "config.json": fileinfo(base / "config.json")}


def run(key, tmp):
    # Each spawn has its own in-memory catalog. Production callers cannot override it.
    assets = Path(os.environ["NMOE_TEST_ASSETS"]) / MODELS[key]["repo"].split("/")[1]
    rank = int(os.environ["RANK"])
    ref = None
    MODELS[key].update(
        layers=2 if key == "glm" else 4, experts=16, top_k=2, widths=list(range(2, 17, 2))
    )
    if key == "ds41":
        ref = Path(os.environ["NMOE_TEST_REFERENCE"])
        ds.reference_config = small
    base = tmp / "base"
    root = tmp / "run"
    ready = tmp / "ready"
    if rank == 0:
        init(key, base, assets, ref)
        ready.touch()
    deadline = time.monotonic() + 120
    while not ready.is_file():
        if time.monotonic() > deadline:
            raise TimeoutError("Fixture was not created.")
        time.sleep(0.1)
    patch(key, base)
    main(
        [
            "all",
            "--model",
            key,
            "--work-dir",
            str(root),
            "--base",
            str(base),
            "--assets",
            str(base),
            "--data",
            str(EXAMPLES / "starter.jsonl"),
            "--limit",
            "2",
            "--teacher-tokens",
            "3",
            "--probe-tokens",
            "3",
            "--context",
            "1024",
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--fixed-lr",
            "0.000016",
            "--stride",
            "1",
            "--device",
            "cpu",
            "--dtype",
            "bfloat16",
            "--chunk",
            "2",
            "--strategy",
            "fsdp",
            "--timeout-minutes",
            "10",
            *(["--reference-dir", str(ref)] if ref else []),
        ]
    )
    if rank != 0:
        return
    sys.path.insert(0, str(EXAMPLES))
    from compare_prefix import compare_files

    assert len(read_json(root / "order.json")["transitions"]) == 7
    history = read_json(root / "history.json")
    assert len(history) == 2 and all(row["gradient_norm"] > 0 for row in history)
    full = root / "recovered"
    assert verify(full)["experts"] == 16
    export(key, full, root / "exports", [3, 10])
    export(key, root / "exports/M10", root / "chain", [3])
    compact = root / "exports/M3"
    chained = root / "chain/M3"
    assert verify(compact) == verify(chained)
    for p in compact.iterdir():
        assert sha256(p) == sha256(chained / p.name)
    for image, prompt in [
        (None, "What is two plus three? Answer with just the number."),
        (EXAMPLES / "chart.png", "Which bar is tallest? Answer with A, B or C only."),
    ]:
        compare_files(full, compact, prompt, image, ref)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run the test without Python optimization flags.")
    run(sys.argv[1], Path(sys.argv[2]))
