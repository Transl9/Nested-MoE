"""CPU integration test with the native Qwen4 architecture. No downloads.

This model has random, small matrices. Keep the 40-layer, 256-expert, top-8
routing geometry and test the full ranking schedule on generated token IDs.
"""

import copy
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

from nmoe.ranking import qwen4
from nmoe.ranking.native_qwen import collector
from nmoe.training.native_qwen import backward_prompt, layers, subnet


def small_qwen4():
    """Native routing geometry with small projections, a short context and integer tokens."""
    cfg = Qwen4MoeConfig(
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
            "linear_num_value_heads": 2,
            "max_position_embeddings": 192,
            "moe_intermediate_size": 8,
            "shared_expert_intermediate_size": 8,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "hc_count": 2,
            "hc_lowrank": 8,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 8,
            "indexer_budget": 32,
            "indexer_compress_ratio": 4,
            "rope_parameters": {
                "rope_type": "default",
                "partial_rotary_factor": 0.5,
                "mrope_section": [1, 1, 0],
            },
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "temporal_patch_size": 1,
            "out_hidden_size": 16,
            "num_position_embeddings": 16,
        },
    )
    return Qwen4MoeForConditionalGeneration(cfg).eval()


def calibration_examples():
    rng = torch.Generator().manual_seed(41)
    for _ in range(2):
        ids = torch.randint(4, 64, (1, 40), generator=rng)
        pos = np.arange(3, 40, 4)
        # Stand-ins for a prompt, reasoning and final span. Endings are a subset
        # of the response positions on this example's calibration grid.
        roles = np.array([1, 1, 1, 2, 2, 2, 2, 3, 3, 3])
        yield {"input_ids": ids}, pos, roles, (pos == 27) | (pos == 39)


@torch.no_grad()
def shrink_copy(student, pools):
    """Independent in-memory check. Real releases use the streaming exporter."""
    model = copy.deepcopy(student).eval()
    n = len(pools[0])
    for mlp, ids in zip(layers(model), pools, strict=True):
        for module, name in [
            (mlp.gate, "weight"),
            (mlp.experts, "gate_up_proj"),
            (mlp.experts, "down_proj"),
        ]:
            setattr(module, name, torch.nn.Parameter(getattr(module, name)[ids].contiguous()))
        mlp.gate.num_experts = mlp.experts.num_experts = len(ids)
    model.config.text_config.num_experts = n
    return model


def main():
    torch.set_num_threads(1)
    torch.manual_seed(51)
    teacher = small_qwen4().requires_grad_(False)
    print("Ranking 40 native routed layers at seven calibration boundaries.", flush=True)
    rank = qwen4.build(
        collector(teacher, calibration_examples), {"source": "generated integer sequences"}
    )
    order = rank["total_order_high_to_low"]

    def pools(width):
        return [sorted(order[str(i)][:width]) for i in range(40)]

    student = copy.deepcopy(teacher).requires_grad_(True)
    opt = torch.optim.AdamW(student.parameters(), lr=2e-5, weight_decay=0)
    small, large = pools(32), pools(128)
    prompt = torch.tensor([[1, 8, 4, 23, 32, 60, 6, 21]])
    with torch.no_grad():
        # Frozen greedy response for the two student passes.
        fixed = prompt
        for _ in range(4):
            answer = teacher(input_ids=fixed, use_cache=False).logits[:, -1:].argmax(-1)
            fixed = torch.cat([fixed, answer], dim=1)
        gold = teacher(input_ids=fixed, use_cache=False).logits
        # A one-token classification probe has no access to the fixed suffix.
        # Use the teacher's first token as the synthetic reference for this check.
        with subnet(student, small):
            pred = student(input_ids=prompt, use_cache=False).logits[:, -1].argmax(-1)
        passed = bool(pred.eq(fixed[:, prompt.shape[1]]).item())
    labels = fixed.clone()
    labels[:, : prompt.shape[1]] = -100
    opt.zero_grad(set_to_none=True)
    loss = backward_prompt(
        student, {"input_ids": fixed}, gold, labels, small, large, passed=passed
    )
    norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
    if not norm > 0:
        raise ArithmeticError("Expected a nonzero training gradient.")
    opt.step()
    print(
        f"One paired update on 32 and 128 experts, probe pass = {passed}, KL = {loss.item():.7f}."
    )
    # No new calibration or updates for 77. Save and reload a native compact
    # model to check that the outputs and every layer's shapes survive.
    unseen = pools(77)
    with torch.inference_mode(), subnet(student, unseen):
        ref = student(input_ids=fixed, use_cache=False).logits
    with tempfile.TemporaryDirectory() as tmp:
        compact = shrink_copy(student, unseen)
        compact.save_pretrained(Path(tmp), safe_serialization=True)
        loaded, info = Qwen4MoeForConditionalGeneration.from_pretrained(
            tmp, local_files_only=True, dtype=torch.float32, output_loading_info=True
        )
        if any(
            info.get(k)
            for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        ):
            raise ValueError("Compact checkpoint failed strict loading.")
        if any(m.gate.num_experts != 77 for m in layers(loaded)):
            raise ValueError("Unexpected compact expert count.")
        with torch.inference_mode():
            got = loaded.eval()(input_ids=fixed, use_cache=False).logits
        torch.testing.assert_close(ref, got, atol=1e-5, rtol=1e-4)
        if not torch.equal(ref.argmax(-1), got.argmax(-1)):
            raise ValueError("Different greedy tokens.")
        print(
            f"77 experts, {fixed.shape[1]} matching greedy predictions, maximum logit error {(ref - got).abs().max():.3g}."
        )


if __name__ == "__main__":
    main()
