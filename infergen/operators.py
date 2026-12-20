"""Opaque full-sequence operators, single-document B=1 training signature."""

import torch
from types import SimpleNamespace
from torch.nn import functional as F


@torch.library.custom_op("streaming::window_attention", mutates_args=())
def window_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, left: int, scale: float
) -> torch.Tensor:
    if q.dtype == torch.float32:
        return reference_window(q, k, v, left, scale)
    try:
        import flash_attn_interface as fa
    except ImportError:
        return reference_window(q, k, v, left, scale)

    out = fa.flash_attn_func(
        q[None],
        k[None],
        v[None],
        causal=True,
        window_size=(left, 0),
        softmax_scale=scale,
    )
    return (out[0] if isinstance(out, tuple) else out)[0].contiguous()


@window_attention.register_fake
def fake(q, k, v, left, scale):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


def varlen(
    q,
    k,
    v,
    *,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    causal,
    softmax_scale,
    window_size,
):
    assert (
        causal
        and window_size[1] == 0
        and cu_seqlens_q.numel() == cu_seqlens_k.numel() == 2
    )
    return window_attention(q, k, v, window_size[0], softmax_scale)


@torch.library.custom_op("streaming::postmix", mutates_args=())
def postmix(
    base: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    scale: float,
    width: int,
) -> torch.Tensor:
    return correction(base, q, k, v, w1, w2, scale, width)


@postmix.register_fake
def fake_mix(base, q, k, v, w1, w2, scale, width):
    return torch.empty_like(base)


def correction(base, q, k, v, w1, w2, scale, width):
    # Mix local causal softmax rows across heads, then apply to the destination values.
    n = q.size(1)
    h = q.size(2)
    offset = k.size(1) - n
    ys = []
    for start in range(0, n, 128):
        end = min(n, start + 128)
        lo = max(0, offset + start - width + 1)
        hi = offset + end
        lag = torch.arange(offset + start, hi, device=q.device)[:, None] - torch.arange(
            lo, hi, device=q.device
        )
        a = q[:, start:end].transpose(1, 2).float() @ k[:, lo:hi].transpose(
            1, 2
        ).float().transpose(-1, -2)
        p = (a * scale).masked_fill((lag < 0) | (lag >= width), -torch.inf).softmax(-1)
        p = (p * w1[:, start:end].transpose(1, 2).unsqueeze(-1)).sum(
            1, keepdim=True
        ) * w2[:, start:end].transpose(1, 2).unsqueeze(-1)
        y = p.to(v.dtype) @ v[:, lo:hi].transpose(1, 2)
        ys.append(y.transpose(1, 2))
    return (base + torch.cat(ys, 1).reshape_as(base)).contiguous()


def post(base, q, k, v, weights, lse, *, scaling, window, seq_lens):
    assert lse is None and seq_lens.numel() == 2
    return postmix(base, q, k, v, *weights, scaling, window)


from . import ascend

def reference_window(q, k, v, left, scale):
    n = q.size(0)
    s = k.size(0)
    out = []
    for i in range(0, n, 192):
        hi = min(n, i + 192)
        lo = max(0, s - n + i - left)
        end = s - n + hi
        lag = torch.arange(s - n + i, end, device=q.device)[:, None] - torch.arange(
            lo, end, device=q.device
        )
        out.append(
            ascend.sdpa_compat(
                q[i:hi].transpose(0, 1).unsqueeze(0),
                k[lo:end].transpose(0, 1).unsqueeze(0),
                v[lo:end].transpose(0, 1).unsqueeze(0),
                attn_mask=(lag >= 0) & (lag <= left),
                scale=scale,
            )
            .squeeze(0)
            .transpose(0, 1)
        )
    return torch.cat(out).contiguous()
