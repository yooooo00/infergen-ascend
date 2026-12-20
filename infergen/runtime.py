"""Functional chunk updates. A tuple of producer states is committed atomically."""

import torch
from torch.nn import functional as F
from . import ascend


def history(old, x, window):
    y = x if old is None else torch.cat((old, x), -2)
    return y, y if window is None else y[..., -window:, :].clone()


def attend(q, k, v, scale, window):
    t, s = q.size(-2), k.size(-2)
    mask = None
    if (s != t and t > 1) or (window is not None and s > window + 1):
        lag = torch.arange(s - t, s, device=q.device)[:, None] - torch.arange(
            s, device=q.device
        )
        mask = lag >= 0
        if window is not None:
            mask &= lag <= window
    return ascend.sdpa_compat(
        q,
        k,
        v,
        attn_mask=mask,
        is_causal=mask is None and t == s and t > 1,
        scale=scale,
    )


def cross_attend(q, k, v, scale):
    """Non-causal cross-attention against hoisted invariant encoder K/V states."""
    return ascend.sdpa_compat(
        q,
        k,
        v,
        attn_mask=None,
        is_causal=False,
        scale=scale,
    )


def scan(old, x, axis, dtype):
    y = x.cumsum(axis, dtype=dtype)
    if old is not None:
        y = y + old
    return y, y.narrow(axis, y.size(axis) - 1, 1).clone()


def conv(old, x, w, b, groups, width):
    z = F.pad(x, (width, 0)) if old is None else torch.cat((old, x), -1)
    return F.conv1d(z, w, b, groups=groups), z[..., -width:].clone()


def contraction(old, q, k, v):
    # (Q K^T .* lower_triangle) V = Q_i sum_{j<=i} K_j^T V_j
    acc = old
    ys = []
    for a, b, c in zip(q.split(128, -2), k.split(128, -2), v.split(128, -2)):
        score = (a @ b.transpose(-1, -2)).tril()
        y = score @ c
        if acc is not None:
            y = y + a @ acc
        ys.append(y)
        delta = b.transpose(-1, -2) @ c
        acc = delta if acc is None else acc + delta
    return torch.cat(ys, -2), acc


class Engine:
    def __init__(self, gm, slots, axes, signature, cond_gm=None, n_cond=0):
        self.graph = gm
        self.slots = slots
        self.axes = axes
        self.signature = signature
        self.cond_gm = cond_gm
        self.n_cond = n_cond
        self._invariant_indices = [
            i for i, s in enumerate(slots) if s[0] == "invariant"
        ]
        self.streams = {}
        self.prefixes = {}
        self.prefix_limit = 32

    @torch.inference_mode()
    def step(self, ids, state=None, *cond_args):
        if ids.ndim != 2 or ids.size(1) == 0:
            raise ValueError("expected nonempty B,T")
        if state is None:
            cache_list = [None] * len(self.slots)
            if self.cond_gm is not None:
                if len(cond_args) != self.n_cond:
                    raise ValueError(
                        f"expected {self.n_cond} conditioning tensors on prefill, got {len(cond_args)}"
                    )
                inv_vals = self.cond_gm(*cond_args)
                for idx, val in zip(self._invariant_indices, inv_vals):
                    cache_list[idx] = val
            offset, cache = 0, tuple(cache_list)
        else:
            offset, cache = state
        args = [ids]
        if self.signature >= 2:
            args.append(
                torch.arange(offset, offset + ids.size(1), device=ids.device)[
                    None
                ].expand_as(ids)
            )
        if self.signature == 3:
            args.append(None)  # causal mask removed by lowering
        logits, new = self.graph(*args, cache)
        return logits, (offset + ids.size(1), new)

    def submit(self, key, prefix=()):
        if key in self.streams:
            raise KeyError("duplicate request")
        prefix = tuple(prefix)
        self.streams[key] = (prefix, self.prefixes[prefix] if prefix else None)

    def save(self, key):
        prefix, state = self.streams[key]
        if state is None:
            raise ValueError("empty stream")
        if self.prefix_limit <= 0:
            raise ValueError("prefix cache disabled")
        self.prefixes.pop(prefix, None)
        self.prefixes[prefix] = state
        while len(self.prefixes) > self.prefix_limit:
            del self.prefixes[next(iter(self.prefixes))]
        return prefix

    def clear_prefixes(self):
        self.prefixes.clear()

    def finish(self, key):
        del self.streams[key]

    @torch.inference_mode()
    def batch(self, chunks):
        groups = {}
        pending = {}
        out = {}
        for key, tokens in chunks.items():
            history_ids, state = self.streams[key]
            if tokens.ndim != 1:
                raise ValueError("one row per key")
            groups.setdefault((len(history_ids), tokens.numel()), []).append(key)
        for (offset, n), keys in groups.items():
            rows = torch.stack([chunks[k] for k in keys])
            cache = None
            if offset:
                tensors = [self.streams[k][1][1] for k in keys]
                cache = (offset, tuple(torch.cat(col, 0) for col in zip(*tensors)))
            logits, (end, states) = self.step(rows, cache)
            for i, k in enumerate(keys):
                out[k] = logits[i]
                pending[k] = (
                    self.streams[k][0] + tuple(chunks[k].tolist()),
                    (end, tuple(x[i : i + 1].clone() for x in states)),
                )
        self.streams.update(pending)
        return out

    @torch.inference_mode()
    def generate(self, ids, max_new_tokens=256):
        state = None
        result = []
        for _ in range(max_new_tokens):
            y, state = self.step(ids, state)
            ids = y[:, -1].argmax(-1, keepdim=True)
            result.append(ids)
        return torch.cat(result, 1)
