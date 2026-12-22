"""Compare Qwen native recovery against two independent ordinary backward passes."""

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from nmoe.ranking.native_qwen import signed_blocks
from nmoe.training.native_qwen import backward_prompt, layers, restrict, subnet


def small_config(config_class, **text_options):
    return config_class(
        text_config={
            "vocab_size": 47,
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "moe_intermediate_size": 8,
            "shared_expert_intermediate_size": 8,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "hc_count": 2,
            "hc_lowrank": 8,
            "rope_parameters": {
                "rope_type": "default",
                "partial_rotary_factor": 0.5,
                "mrope_section": [1, 1, 0],
            },
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            **text_options,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 16,
            "num_position_embeddings": 16,
        },
    )


@pytest.fixture
def model():
    from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

    torch.manual_seed(23)
    return Qwen4MoeForConditionalGeneration(small_config(Qwen4MoeConfig)).eval()


def test_gram_matches_native_output_norms(model):
    mlp = next(layers(model))
    x = torch.randn(18, 16)
    with torch.inference_mode():
        _, prob, ids = mlp.gate(x)
        expected = mlp.experts(x, ids, prob).square().sum(dim=-1)
        gram, native = signed_blocks(mlp.experts, x, ids, prob, chunk_size=5)
        np.testing.assert_array_equal(ids.numpy(), native)
        np.testing.assert_allclose(gram.sum((1, 2)), expected.numpy(), rtol=3e-6, atol=1e-12)
        assert np.any(gram[:, 0, 1] < 0)
        np.testing.assert_allclose(gram, gram.transpose(0, 2, 1))


@pytest.mark.parametrize("passed", [True, False])
def test_native_grads(model, passed):
    small = [[0, 1, 3], [2, 4, 5]]
    large = [[0, 1, 2, 3, 4, 7], [1, 2, 3, 4, 5, 6]]
    tokens = torch.randint(4, 47, (1, 10))
    labels = tokens.clone()
    labels[:, :4] = -100
    teacher = torch.randn(1, 10, 47)
    denominator = 19  # This prompt is part of a larger update.

    def plain(keep):
        model.zero_grad(set_to_none=True)
        with subnet(model, keep):
            y = model(input_ids=tokens, use_cache=False).logits
            # Prediction at t supervises the response ID at t + 1.
            loss = F.kl_div(
                y[:, 3:-1].log_softmax(-1), teacher[:, 3:-1].softmax(-1), reduction="sum"
            ) / (2 * denominator)
            loss.backward()
        return loss.detach(), {
            k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None
        }

    a, low = plain(small)
    b, high = plain(large)
    assert set(low) == set(high)
    blocked = 0
    if passed:
        for k, g in high.items():
            if k.endswith(("experts.gate_up_proj", "experts.down_proj")):
                idx = int(k.split(".layers.")[1].split(".")[0])
                assert g[small[idx]].norm() > 0
                g[small[idx]] = 0
                blocked += 1
        assert blocked == 4
    model.zero_grad(set_to_none=True)
    actual = backward_prompt(
        model,
        {"input_ids": tokens},
        teacher,
        labels,
        small,
        large,
        passed=passed,
        response_tokens=denominator,
        chunk_size=3,
    )
    torch.testing.assert_close(actual, a + b)
    for k, p in model.named_parameters():
        if k in low:
            torch.testing.assert_close(p.grad, low[k] + high[k], rtol=1e-3, atol=2e-7, msg=k)
    assert all(not m.gate._forward_hooks for m in layers(model))


def test_invalid_pools_and_cleanup(model):
    with pytest.raises(ValueError, match="increasing"):
        restrict([1, 0])
    with pytest.raises(ValueError, match="increasing"):
        restrict([1, 1])
    pools = [[0, 3], [0, 8]]
    with pytest.raises(ValueError, match="out of range"), subnet(model, pools):
        pass
    assert all(not m.gate._forward_hooks for m in layers(model))
    with pytest.raises(ValueError, match="subset"):
        backward_prompt(
            model,
            {},
            torch.zeros(1, 4, 47),
            torch.ones(1, 4, dtype=torch.long),
            [[0, 1], [0, 1]],
            [[0, 2, 3], [0, 1, 2]],
            passed=False,
        )


def test_project_kept_rows_uses_parent_weights_and_restores_gate(model, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from compare_prefix import project_kept_rows

    gate = next(layers(model)).gate
    weight = gate.weight
    rows = [0, 3, 6]
    x = torch.randn(23, weight.shape[1])
    logits = F.linear(x, weight[rows])
    values, slots = logits.softmax(-1).topk(gate.top_k)
    with pytest.raises(RuntimeError, match="stop comparison"):
        with project_kept_rows(gate, rows):
            assert gate.num_experts == len(rows)
            raw, scores, native = gate(x)
            torch.testing.assert_close(raw, logits, atol=0, rtol=0)
            torch.testing.assert_close(native, torch.tensor(rows)[slots])
            torch.testing.assert_close(scores, values / values.sum(-1, keepdim=True))
            raise RuntimeError("stop comparison")
    assert gate.weight is weight and gate.num_experts == weight.size(0)
    assert not gate._forward_hooks
