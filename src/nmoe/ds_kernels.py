"""Portable PyTorch math for the DeepSeek-V4.1 reference interface.

This path prioritizes correctness and modest working memory for a short
generation check. It does not emulate the exact accumulation order of TileLang.
"""

import torch
import torch.nn.functional as F

_E4 = torch.float8_e4m3fn
_E8 = torch.float8_e8m0fnu
_E2_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def act_quant(x, block_size=32, scale_fmt="ue8m0", scale_dtype=_E8, inplace=False):
    """Blockwise FP8 activation quantization with optional round trip."""
    tile = x.float().unflatten(-1, (-1, block_size))
    scale = tile.abs().amax(-1).clamp_min(1e-4) / 448
    if scale_fmt == "ue8m0":
        scale = torch.exp2(scale.log2().ceil())
    digits = (tile / scale.unsqueeze(-1)).clamp(-448, 448).to(_E4)
    if inplace:
        x.copy_((digits.float() * scale.unsqueeze(-1)).reshape_as(x))
        return x
    return digits.reshape_as(x), scale.to(scale_dtype)


def fp4_act_quant(x, block_size=32, inplace=True, scale_dtype=_E8):
    """Simulate compressed keys and index queries. Break ties toward even codes."""
    if not inplace:
        raise ValueError("This runtime only uses the FP4 round trip for activations.")
    tile = x.float().unflatten(-1, (-1, block_size))
    peak = tile.abs().amax(-1, keepdim=True) / 6
    if scale_dtype == _E4:
        scale = peak.clamp(2.0**-9, 448).to(_E4).float()
    else:
        scale = torch.exp2(peak.clamp_min(2.0**-126).log2().ceil())
    z = tile / scale
    mag = z.abs()
    levels = mag.new_tensor(_E2_POS)
    edges = (levels[1:] + levels[:-1]) / 2
    bins = torch.bucketize(mag.contiguous(), edges)
    rounded_up = ((bins % 2) == 1) & (mag == edges[bins.clamp_max(6)]) & (bins < 7)
    projected = levels[bins + rounded_up.long()].copysign(z)
    x.copy_((projected * scale).reshape_as(x))
    return x


def expand8(weight, scales, block_size=32):
    elements = weight.float().unflatten(0, (-1, block_size)).unflatten(-1, (-1, block_size))
    return (elements * scales.float()[:, None, :, None]).reshape_as(weight).bfloat16()


def _activation(values, scales):
    res = values.float().unflatten(-1, (scales.size(-1), -1))
    return (res * scales.float().unsqueeze(-1)).reshape_as(values).bfloat16()


def fp8_gemm(a, a_s, b, b_s, scale_dtype=_E8, block_size=32):
    return F.linear(_activation(a, a_s), expand8(b, b_s, block_size))


def expand4(weight, scales, block_size=32):
    """Decode packed low then high E2M1 nibbles, one E8M0 scale per row block."""
    raw = weight.view(torch.uint8)
    lut = torch.tensor(_E2_POS + tuple(-x for x in _E2_POS), dtype=torch.bfloat16)
    pairs = torch.arange(256)
    unpack = torch.stack((lut[pairs % 16], lut[pairs // 16]), dim=-1)
    vals = unpack[raw.long()].reshape(raw.shape[0], -1, block_size)
    return (vals * scales.float().bfloat16().unsqueeze(-1)).flatten(1)


def fp4_gemm(a, a_s, b, b_s, scale_dtype=_E8, act_block_size=32):
    return F.linear(_activation(a, a_s), expand4(b, b_s))


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """Each row can attend to its selected keys plus a zero-value sink."""
    batch, length, heads, _dim = q.shape
    out = torch.empty_like(q)
    for start in range(0, length, 16):
        index = topk_idxs[:, start : start + 16].long()
        keys = kv[torch.arange(batch)[:, None, None], index.clamp_min(0)].float()
        scores = q[:, start : start + 16].float() @ keys.transpose(-1, -2)
        scores.mul_(softmax_scale).masked_fill_(index[:, :, None, :] < 0, -torch.inf)
        sink = attn_sink.float().view(1, 1, heads, 1).expand(batch, index.size(1), -1, -1)
        prob = torch.cat((scores, sink), dim=-1).softmax(-1)[..., :-1]
        out[:, start : start + 16] = prob @ keys
    return out.contiguous()


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    """Pre- and post-mixing gates with a doubly normalized residual matrix."""
    h = hc_mult
    pre, post, links = (
        v * s + b
        for v, s, b in zip(
            mixes.split([h, h, h * h], -1),
            hc_scale.unbind(),
            hc_base.split([h, h, h * h]),
            strict=True,
        )
    )
    matrix = links.unflatten(-1, (h, h)).softmax(-1) + eps
    for i in range(sinkhorn_iters):
        if i:
            matrix = matrix / (matrix.sum(-1, keepdim=True) + eps)
        matrix = matrix / (matrix.sum(-2, keepdim=True) + eps)
    return pre.sigmoid() + eps, post.sigmoid() * 2, matrix
