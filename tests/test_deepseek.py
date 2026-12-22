"""Independent, tiny exact examples for the portable DeepSeek path."""

import hashlib
import json
import sys

import pytest
import torch

from nmoe import deepseek
from nmoe import ds_kernels as kernels


def test_packed_fp4_low_then_high_and_per_block_scale():
    raw = torch.tensor([[0x21, 0xBA, 0xFE, 0x73] * 4 + [0x11] * 16], dtype=torch.uint8)
    packed = raw.view(torch.float4_e2m1fn_x2)
    scales = torch.tensor([[2.0, 4.0]]).to(torch.float8_e8m0fnu)
    result = kernels.expand4(packed, scales)
    ref = torch.tensor([[1, 2, -2, -3, -8, -12, 3, 12] * 4 + [2] * 32], dtype=torch.bfloat16)
    torch.testing.assert_close(result, ref)
    x = torch.ones((1, 3, 64), dtype=torch.bfloat16)
    x_q, s = kernels.act_quant(x)
    torch.testing.assert_close(kernels.fp4_gemm(x_q, s, packed, scales), x @ ref.t())


@pytest.mark.parametrize("dtype", [torch.float8_e8m0fnu, torch.float8_e4m3fn])
def test_fp4_boundaries_ties_and_zero_groups(dtype):
    src = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0])
    dst = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0])
    x = torch.cat((src, -src, torch.zeros(16))).bfloat16()
    expected = torch.cat((dst, -dst, torch.zeros(16))).bfloat16()
    returned = kernels.fp4_act_quant(x, 16, scale_dtype=dtype)
    assert returned.data_ptr() == x.data_ptr()
    torch.testing.assert_close(x, expected)


def test_fp8_group_scales_are_not_transposed():
    tiles = torch.tensor([[1.0, 2.0, 4.0], [8.0, 16.0, 32.0]]).to(torch.float8_e8m0fnu)
    raw = torch.ones(64, 96).to(torch.float8_e4m3fn)
    expected = tiles.float().repeat_interleave(32, 0).repeat_interleave(32, 1).bfloat16()
    torch.testing.assert_close(kernels.expand8(raw, tiles), expected)
    x = torch.tensor([0.75, 2.0, -4.0]).repeat_interleave(32).reshape(1, 1, 96).bfloat16()
    a, s = kernels.act_quant(x)
    torch.testing.assert_close(kernels.fp8_gemm(a, s, raw, tiles), x @ expected.t())
    zero = torch.zeros_like(x)
    kernels.act_quant(zero, inplace=True)
    torch.testing.assert_close(zero, torch.zeros_like(zero))


def test_sparse_sink_ignores_invalid_keys_and_keeps_batch_index():
    q = torch.ones((2, 17, 2, 1))
    kv = torch.tensor([[[2.0], [8.0]], [[4.0], [12.0]]])
    ids = torch.tensor([[[1, 0, -1]]]).repeat(2, 17, 1)
    ids[:, 1, :] = -1
    sink = torch.tensor([0.0, 0.0])
    got = kernels.sparse_attn(q, kv, sink, ids, 0.0)
    ref = torch.tensor([10 / 3, 16 / 3]).reshape(2, 1, 1, 1).repeat(1, 17, 2, 1)
    ref[:, 1] = 0.0
    torch.testing.assert_close(got, ref)
    got = kernels.sparse_attn(q, kv, sink, ids, 1.0)
    probs = torch.cat((kv.squeeze(-1), torch.zeros(2, 1)), 1).softmax(1)
    ref = (probs[:, :2] * kv.squeeze(-1)).sum(1)
    torch.testing.assert_close(got[:, 0, 0, 0], ref)


def test_sinkhorn_stochastic_residual_and_gates():
    x = torch.linspace(-1, 1, 48).reshape(1, 2, 24)
    p, q, m = kernels.hc_split_sinkhorn(x, torch.tensor([1.0, 2.0, 3.0]), torch.zeros(24))
    torch.testing.assert_close(p, x[..., :4].sigmoid() + 1e-6)
    torch.testing.assert_close(q, 2 * (x[..., 4:8] * 2).sigmoid())
    for axis in [-1, -2]:
        torch.testing.assert_close(m.sum(axis), torch.ones_like(p), atol=1.1e-5, rtol=0.0)


def test_reference_rejects_untrusted_files_and_restores_process(tmp_path, monkeypatch):
    cfg = {"dspark_n_routed_experts": 128, "n_routed_experts": 384}
    data = json.dumps(cfg).encode()
    (tmp_path / "config.json").write_bytes(data)
    with pytest.raises(ValueError, match="Incorrect"):
        deepseek.reference_config(tmp_path, 192)
    files = {"config.json": hashlib.sha256(data).hexdigest()}
    for name in ("vision", "image_processor", "engram", "model"):
        source = b"raise RuntimeError('loading aborted')" if name == "model" else b""
        (tmp_path / (name + ".py")).write_bytes(source)
        files[name + ".py"] = hashlib.sha256(source).hexdigest()
    monkeypatch.setattr(deepseek, "FILES", files)
    assert deepseek.reference_config(tmp_path, 192) == {**cfg, "n_routed_experts": 192}
    dtype = torch.get_default_dtype()
    before = {
        n: sys.modules.get(n)
        for n in ("vision", "engram", "kernel", "_nmoe_deepseek", "encoding")
    }
    with pytest.raises(RuntimeError, match="loading aborted"), deepseek._reference(tmp_path):
        pytest.fail("Unreachable")
    assert torch.get_default_dtype() == dtype
    for name, old in before.items():
        assert sys.modules.get(name) is old
