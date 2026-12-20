"""Benchmark small-model acceleration regimes matching user's Ascend projects.

Three representative architectures:
  1. FireRedAED-Small (mirrors FireRedASR-NPU Encoder-Decoder TransformerDecoder)
     Compares: Full-Prefix Recompute vs Handwritten KV-Step (route1) vs
               InferGen-Ascend (Eager) vs InferGen-Ascend (Graph-Captured)
  2. CosyQwen-Small (mirrors CosyVoice2-0.5B / Qwen3-0.6B GQA + SwiGLU LM)
     Compares: Full-Prefix Recompute vs InferGen-Ascend (Eager) vs
               InferGen-Ascend (Graph-Captured) across lengths & batch sizes.
  3. HybridConv-Small (mirrors LFM2.5-450M / Nemotron short-conv + attn hybrid)
     Compares: Full-Prefix Recompute vs InferGen-Ascend (Eager) and reports
               constant O(w) conv state memory vs linear O(t) KV growth.

Usage:
  python benchmarks/bench_small_models.py --preset local --device auto
  python benchmarks/bench_small_models.py --preset npu --device npu
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import torch
from torch import nn
from torch.nn import functional as F

import infergen
from infergen.ascend import StaticKVCacheDecodeRunner, empty_cache, get_device, synchronize


# ---------------------------------------------------------------------------
# 1. FireRedAED-Small (Encoder-Decoder, mirroring FireRedASR-NPU route1)
# ---------------------------------------------------------------------------
class AEDLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_dim: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n1_w = nn.Parameter(torch.ones(d_model))
        self.n2_w = nn.Parameter(torch.ones(d_model))
        self.n3_w = nn.Parameter(torch.ones(d_model))
        self.self_qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.self_o = nn.Linear(d_model, d_model, bias=False)
        self.cross_q = nn.Linear(d_model, d_model, bias=False)
        self.cross_k = nn.Linear(d_model, d_model, bias=False)
        self.cross_v = nn.Linear(d_model, d_model, bias=False)
        self.cross_o = nn.Linear(d_model, d_model, bias=False)
        self.ff1 = nn.Linear(d_model, ff_dim, bias=False)
        self.ff2 = nn.Linear(ff_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, enc_out: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        s = enc_out.size(1)
        h = F.rms_norm(x, (d,), self.n1_w, 1e-6)
        q, k, v = self.self_qkv(h).split([d, d, d], dim=-1)
        q = q.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        sa = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.self_o(sa.transpose(1, 2).reshape(b, t, d))

        h = F.rms_norm(x, (d,), self.n2_w, 1e-6)
        cq = self.cross_q(h).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        ck = self.cross_k(enc_out).view(b, s, self.n_heads, self.d_head).transpose(1, 2)
        cv = self.cross_v(enc_out).view(b, s, self.n_heads, self.d_head).transpose(1, 2)
        ca = F.scaled_dot_product_attention(cq, ck, cv, is_causal=False)
        x = x + self.cross_o(ca.transpose(1, 2).reshape(b, t, d))

        h = F.rms_norm(x, (d,), self.n3_w, 1e-6)
        x = x + self.ff2(F.gelu(self.ff1(h)))
        return x

    def forward_kv_step(
        self,
        x: torch.Tensor,
        self_k_cache: torch.Tensor | None,
        self_v_cache: torch.Tensor | None,
        enc_k: torch.Tensor,
        enc_v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Handwritten route1-style incremental step."""
        b, t, d = x.shape
        h = F.rms_norm(x, (d,), self.n1_w, 1e-6)
        q, k, v = self.self_qkv(h).split([d, d, d], dim=-1)
        q = q.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        if self_k_cache is not None:
            k = torch.cat((self_k_cache, k), dim=-2)
            v = torch.cat((self_v_cache, v), dim=-2)
        sa = F.scaled_dot_product_attention(q, k, v, is_causal=(t > 1 and self_k_cache is None))
        x = x + self.self_o(sa.transpose(1, 2).reshape(b, t, d))

        h = F.rms_norm(x, (d,), self.n2_w, 1e-6)
        cq = self.cross_q(h).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        ca = F.scaled_dot_product_attention(cq, enc_k, enc_v, is_causal=False)
        x = x + self.cross_o(ca.transpose(1, 2).reshape(b, t, d))

        h = F.rms_norm(x, (d,), self.n3_w, 1e-6)
        x = x + self.ff2(F.gelu(self.ff1(h)))
        return x, k, v


class FireRedAEDModel(nn.Module):
    def __init__(self, vocab: int, d_model: int, n_layers: int, n_heads: int, ff_dim: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList(
            [AEDLayer(d_model, n_heads, ff_dim) for _ in range(n_layers)]
        )
        self.norm_w = nn.Parameter(torch.ones(d_model))
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, tgt_ids: torch.Tensor, enc_out: torch.Tensor) -> torch.Tensor:
        x = self.emb(tgt_ids)
        for layer in self.layers:
            x = layer(x, enc_out)
        x = F.rms_norm(x, (x.size(-1),), self.norm_w, 1e-6)
        return self.head(x)

    def precompute_enc_kv(self, enc_out: torch.Tensor):
        b, s, _ = enc_out.shape
        kv = []
        for layer in self.layers:
            ck = layer.cross_k(enc_out).view(b, s, layer.n_heads, layer.d_head).transpose(1, 2)
            cv = layer.cross_v(enc_out).view(b, s, layer.n_heads, layer.d_head).transpose(1, 2)
            kv.append((ck, cv))
        return kv

    def forward_kv_step(self, tgt_ids: torch.Tensor, self_caches, enc_kv):
        x = self.emb(tgt_ids)
        new_caches = []
        for layer, (sk, sv), (ek, ev) in zip(self.layers, self_caches, enc_kv):
            x, nk, nv = layer.forward_kv_step(x, sk, sv, ek, ev)
            new_caches.append((nk, nv))
        x = F.rms_norm(x, (x.size(-1),), self.norm_w, 1e-6)
        return self.head(x), new_caches


# ---------------------------------------------------------------------------
# 2. CosyQwen-Small (GQA + SwiGLU LM, mirroring CosyVoice2-0.5B / Qwen3-0.6B)
# ---------------------------------------------------------------------------
class GQABlock(nn.Module):
    def __init__(self, d_model: int, n_q: int, n_kv: int, ff_dim: int):
        super().__init__()
        self.n_q = n_q
        self.n_kv = n_kv
        self.d_head = d_model // n_q
        self.n1_w = nn.Parameter(torch.ones(d_model))
        self.n2_w = nn.Parameter(torch.ones(d_model))
        self.wq = nn.Linear(d_model, n_q * self.d_head, bias=False)
        self.wk = nn.Linear(d_model, n_kv * self.d_head, bias=False)
        self.wv = nn.Linear(d_model, n_kv * self.d_head, bias=False)
        self.wo = nn.Linear(n_q * self.d_head, d_model, bias=False)
        self.wg = nn.Linear(d_model, ff_dim, bias=False)
        self.wu = nn.Linear(d_model, ff_dim, bias=False)
        self.wd = nn.Linear(ff_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        h = F.rms_norm(x, (x.size(-1),), self.n1_w, 1e-6)
        q = self.wq(h).view(b, t, self.n_q, self.d_head).transpose(1, 2)
        k = self.wk(h).view(b, t, self.n_kv, self.d_head).transpose(1, 2)
        v = self.wv(h).view(b, t, self.n_kv, self.d_head).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        x = x + self.wo(a.transpose(1, 2).reshape(b, t, -1))
        h = F.rms_norm(x, (x.size(-1),), self.n2_w, 1e-6)
        x = x + self.wd(F.silu(self.wg(h)) * self.wu(h))
        return x


class CosyQwenModel(nn.Module):
    def __init__(self, vocab: int, d_model: int, n_layers: int, n_q: int, n_kv: int, ff_dim: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList(
            [GQABlock(d_model, n_q, n_kv, ff_dim) for _ in range(n_layers)]
        )
        self.norm_w = nn.Parameter(torch.ones(d_model))
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        for layer in self.layers:
            x = layer(x)
        x = F.rms_norm(x, (x.size(-1),), self.norm_w, 1e-6)
        return self.head(x)


# ---------------------------------------------------------------------------
# 3. HybridConv-Small (Gated Short-Conv + Attention, mirroring LFM2.5 / Nemotron)
# ---------------------------------------------------------------------------
class HybridConvModel(nn.Module):
    def __init__(
        self,
        vocab: int,
        d_model: int,
        n_layers: int,
        n_q: int,
        n_kv: int,
        ff_dim: int,
        kernel_size: int = 4,
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.emb = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList()
        self.kinds: List[str] = []
        for i in range(n_layers):
            if i % 3 == 2:
                self.blocks.append(GQABlock(d_model, n_q, n_kv, ff_dim))
                self.kinds.append("attn")
            else:
                self.blocks.append(
                    nn.ModuleDict(
                        {
                            "in_proj": nn.Linear(d_model, d_model * 3, bias=False),
                            "conv": nn.Conv1d(
                                d_model, d_model, kernel_size, groups=d_model, bias=False
                            ),
                            "out_proj": nn.Linear(d_model, d_model, bias=False),
                            "norm": nn.RMSNorm(d_model),
                        }
                    )
                )
                self.kinds.append("conv")
        self.norm_w = nn.Parameter(torch.ones(d_model))
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        pad = self.kernel_size - 1
        for kind, blk in zip(self.kinds, self.blocks):
            if kind == "attn":
                x = blk(x)
            else:
                h = blk["norm"](x)
                b_gate, c_gate, v = blk["in_proj"](h).chunk(3, dim=-1)
                u = (b_gate * v).transpose(1, 2)
                u = blk["conv"](F.pad(u, (pad, 0))).transpose(1, 2)
                x = x + blk["out_proj"](c_gate * u)
        x = F.rms_norm(x, (x.size(-1),), self.norm_w, 1e-6)
        return self.head(x)


# ---------------------------------------------------------------------------
# Timing helper
# ---------------------------------------------------------------------------
def measure_tps(
    dev: torch.device,
    fn: Callable[[], Any],
    total_tokens: int,
    warmup: int = 1,
    iters: int = 3,
) -> Tuple[float, float]:
    for _ in range(warmup):
        fn()
        synchronize(dev)
    times = []
    for _ in range(iters):
        synchronize(dev)
        t0 = time.perf_counter()
        fn()
        synchronize(dev)
        times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    return med, total_tokens / med


@torch.inference_mode()
def bench_firered_aed(
    dev: torch.device, cfg: Dict[str, Any], dtype: torch.dtype
) -> List[Dict[str, Any]]:
    print("\n=== [1/3] FireRedAED-Small (Encoder-Decoder, mirroring FireRedASR-NPU) ===")
    m = FireRedAEDModel(**cfg["model"]).to(dev, dtype=dtype).eval()
    eng = infergen.compile(
        m,
        (
            torch.randint(cfg["model"]["vocab"], (2, 13), device=dev),
            torch.randn(2, 29, cfg["model"]["d_model"], device=dev, dtype=dtype),
        ),
        last=True,
    )
    print(
        f"  InferGen slots: history={sum(s[0]=='history' for s in eng.slots)}, "
        f"invariant={sum(s[0]=='invariant' for s in eng.slots)}"
    )

    enc = torch.randn(1, cfg["enc_len"], cfg["model"]["d_model"], device=dev, dtype=dtype)
    rows = []
    for gen_len in cfg["gen_lens"]:
        sos = torch.zeros((1, 1), dtype=torch.long, device=dev)

        def run_recompute():
            ids = sos
            for _ in range(gen_len):
                y = m(ids, enc)[:, -1:]
                tok = y.argmax(-1)
                ids = torch.cat((ids, tok), dim=1)
            return ids

        def run_handwritten():
            enc_kv = m.precompute_enc_kv(enc)
            caches = [(None, None)] * len(m.layers)
            tok = sos
            for _ in range(gen_len):
                y, caches = m.forward_kv_step(tok, caches, enc_kv)
                tok = y[:, -1].argmax(-1, keepdim=True)
            return tok

        def run_infergen_eager():
            state = None
            tok = sos
            for step in range(gen_len):
                if step == 0:
                    y, state = eng.step(tok, state, enc)
                else:
                    y, state = eng.step(tok, state)
                tok = y[:, -1].argmax(-1, keepdim=True)
            return tok

        runner = StaticKVCacheDecodeRunner(eng, max_len=gen_len + 16, use_graph=True)

        def run_infergen_graph():
            y = runner.prefill(sos, enc)
            tok = y[:, -1].argmax(-1, keepdim=True)
            if gen_len > 1:
                runner.decode_tokens(tok, gen_len - 1)
            return tok

        t_rec, tps_rec = measure_tps(dev, run_recompute, gen_len)
        t_hw, tps_hw = measure_tps(dev, run_handwritten, gen_len)
        t_ig, tps_ig = measure_tps(dev, run_infergen_eager, gen_len)
        t_gr, tps_gr = measure_tps(dev, run_infergen_graph, gen_len)

        row = {
            "model": "FireRedAED-Small",
            "enc_len": cfg["enc_len"],
            "gen_len": gen_len,
            "recompute_tps": round(tps_rec, 2),
            "handwritten_tps": round(tps_hw, 2),
            "infergen_eager_tps": round(tps_ig, 2),
            "infergen_graph_tps": round(tps_gr, 2),
            "graph_backend": runner.backend_name,
            "eager_vs_recompute": round(tps_ig / tps_rec, 2),
            "graph_vs_recompute": round(tps_gr / tps_rec, 2),
            "graph_vs_handwritten": round(tps_gr / tps_hw, 2),
        }
        rows.append(row)
        print(
            f"  gen={gen_len:4d} | Recomp {tps_rec:7.1f} tok/s | "
            f"Handwritten {tps_hw:7.1f} | "
            f"IG-Eager {tps_ig:7.1f} ({row['eager_vs_recompute']}x) | "
            f"IG-{runner.backend_name} {tps_gr:7.1f} ({row['graph_vs_recompute']}x vs recomp, {row['graph_vs_handwritten']}x vs hw)"
        )
    empty_cache(dev)
    return rows


@torch.inference_mode()
def bench_cosyqwen(
    dev: torch.device, cfg: Dict[str, Any], dtype: torch.dtype
) -> List[Dict[str, Any]]:
    print("\n=== [2/3] CosyQwen-Small (GQA + SwiGLU, mirroring CosyVoice2-0.5B / Qwen3-0.6B) ===")
    m = CosyQwenModel(**cfg["model"]).to(dev, dtype=dtype).eval()
    eng = infergen.compile(
        m, torch.randint(cfg["model"]["vocab"], (2, 13), device=dev), last=True
    )
    gen_len = cfg["gen_len"]
    rows = []
    for batch_size, prompt_len in cfg["cases"]:
        prompt = torch.randint(
            cfg["model"]["vocab"], (batch_size, prompt_len), device=dev
        )
        total_out = batch_size * gen_len

        def run_recompute():
            ids = prompt
            for _ in range(gen_len):
                y = m(ids)[:, -1:]
                tok = y.argmax(-1)
                ids = torch.cat((ids, tok), dim=1)
            return ids

        def run_infergen_eager():
            state = None
            inp = prompt
            for _ in range(gen_len):
                y, state = eng.step(inp, state)
                inp = y[:, -1].argmax(-1, keepdim=True)
            return inp

        runner = StaticKVCacheDecodeRunner(
            eng, max_len=prompt_len + gen_len + 16, use_graph=True
        )

        def run_infergen_graph():
            y = runner.prefill(prompt)
            tok = y[:, -1].argmax(-1, keepdim=True)
            if gen_len > 1:
                runner.decode_tokens(tok, gen_len - 1)
            return tok

        _, tps_rec = measure_tps(dev, run_recompute, total_out)
        _, tps_ig = measure_tps(dev, run_infergen_eager, total_out)
        _, tps_gr = measure_tps(dev, run_infergen_graph, total_out)

        row = {
            "model": "CosyQwen-Small",
            "batch": batch_size,
            "prompt_len": prompt_len,
            "gen_len": gen_len,
            "recompute_tps": round(tps_rec, 2),
            "infergen_eager_tps": round(tps_ig, 2),
            "infergen_graph_tps": round(tps_gr, 2),
            "graph_backend": runner.backend_name,
            "eager_vs_recompute": round(tps_ig / tps_rec, 2),
            "graph_vs_recompute": round(tps_gr / tps_rec, 2),
            "graph_vs_eager": round(tps_gr / tps_ig, 2),
        }
        rows.append(row)
        print(
            f"  B={batch_size:2d} prompt={prompt_len:4d} gen={gen_len} | "
            f"Recomp {tps_rec:7.1f} tok/s | "
            f"IG-Eager {tps_ig:7.1f} ({row['eager_vs_recompute']}x) | "
            f"IG-{runner.backend_name} {tps_gr:7.1f} ({row['graph_vs_recompute']}x vs recomp, {row['graph_vs_eager']}x vs eager)"
        )
    empty_cache(dev)
    return rows


@torch.inference_mode()
def bench_hybrid_conv(
    dev: torch.device, cfg: Dict[str, Any], dtype: torch.dtype
) -> List[Dict[str, Any]]:
    print("\n=== [3/3] HybridConv-Small (Short-Conv + GQA, mirroring LFM2.5 / Nemotron) ===")
    m = HybridConvModel(**cfg["model"]).to(dev, dtype=dtype).eval()
    eng = infergen.compile(
        m, torch.randint(cfg["model"]["vocab"], (2, 13), device=dev), last=True
    )
    gen_len = cfg["gen_len"]
    rows = []
    for prompt_len in cfg["prompt_lens"]:
        prompt = torch.randint(cfg["model"]["vocab"], (1, prompt_len), device=dev)

        def run_recompute():
            ids = prompt
            for _ in range(gen_len):
                y = m(ids)[:, -1:]
                tok = y.argmax(-1)
                ids = torch.cat((ids, tok), dim=1)
            return ids

        def run_infergen_eager():
            state = None
            inp = prompt
            for _ in range(gen_len):
                y, state = eng.step(inp, state)
                inp = y[:, -1].argmax(-1, keepdim=True)
            return state

        runner = StaticKVCacheDecodeRunner(
            eng, max_len=prompt_len + gen_len + 16, use_graph=True
        )

        def run_infergen_graph():
            y = runner.prefill(prompt)
            tok = y[:, -1].argmax(-1, keepdim=True)
            if gen_len > 1:
                runner.decode_tokens(tok, gen_len - 1)
            return tok

        _, tps_rec = measure_tps(dev, run_recompute, gen_len)
        _, tps_ig = measure_tps(dev, run_infergen_eager, gen_len)
        _, tps_gr = measure_tps(dev, run_infergen_graph, gen_len)

        # Measure actual persistent state bytes: O(w) conv vs O(t) KV history
        _, (_, cache) = eng.step(prompt, None)
        conv_bytes = sum(
            t.numel() * t.element_size()
            for s, t in zip(eng.slots, cache)
            if s[0] == "window"
        )
        kv_bytes = sum(
            t.numel() * t.element_size()
            for s, t in zip(eng.slots, cache)
            if s[0] == "history"
        )
        row = {
            "model": "HybridConv-Small",
            "prompt_len": prompt_len,
            "gen_len": gen_len,
            "recompute_tps": round(tps_rec, 2),
            "infergen_eager_tps": round(tps_ig, 2),
            "infergen_graph_tps": round(tps_gr, 2),
            "graph_backend": runner.backend_name,
            "eager_vs_recompute": round(tps_ig / tps_rec, 2),
            "graph_vs_recompute": round(tps_gr / tps_rec, 2),
            "graph_vs_eager": round(tps_gr / tps_ig, 2),
            "conv_state_kb": round(conv_bytes / 1024, 2),
            "kv_state_kb": round(kv_bytes / 1024, 2),
        }
        rows.append(row)
        print(
            f"  prompt={prompt_len:4d} gen={gen_len} | "
            f"Recomp {tps_rec:7.1f} tok/s | "
            f"IG-Eager {tps_ig:7.1f} ({row['eager_vs_recompute']}x) | "
            f"IG-{runner.backend_name} {tps_gr:7.1f} ({row['graph_vs_recompute']}x vs recomp, {row['graph_vs_eager']}x vs eager) | "
            f"conv_state={row['conv_state_kb']:6.2f} KB (const) | kv_state={row['kv_state_kb']:7.1f} KB"
        )
    empty_cache(dev)
    return rows


def get_preset(name: str) -> Dict[str, Any]:
    if name == "npu":
        return {
            "aed": {
                "model": dict(vocab=8192, d_model=1024, n_layers=12, n_heads=16, ff_dim=4096),
                "enc_len": 500,
                "gen_lens": [64, 256, 512],
            },
            "cosy": {
                "model": dict(vocab=16384, d_model=896, n_layers=24, n_q=14, n_kv=2, ff_dim=4864),
                "gen_len": 128,
                "cases": [(1, 128), (1, 512), (1, 2048), (8, 512)],
            },
            "hybrid": {
                "model": dict(vocab=16384, d_model=1024, n_layers=16, n_q=16, n_kv=4, ff_dim=2816, kernel_size=4),
                "gen_len": 128,
                "prompt_lens": [128, 512, 2048],
            },
        }
    return {
        "aed": {
            "model": dict(vocab=4096, d_model=256, n_layers=6, n_heads=8, ff_dim=1024),
            "enc_len": 256,
            "gen_lens": [64, 256, 512],
        },
        "cosy": {
            "model": dict(vocab=4096, d_model=256, n_layers=8, n_q=8, n_kv=2, ff_dim=1024),
            "gen_len": 64,
            "cases": [(1, 128), (1, 512), (1, 1024), (8, 512)],
        },
        "hybrid": {
            "model": dict(vocab=4096, d_model=256, n_layers=9, n_q=8, n_kv=2, ff_dim=1024, kernel_size=4),
            "gen_len": 64,
            "prompt_lens": [128, 512, 1024],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", choices=["auto", "npu", "cuda", "cpu"])
    parser.add_argument("--preset", default="local", choices=["local", "npu"])
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--out", default="benchmarks/latest_results.json")
    args = parser.parse_args()

    dev = get_device(args.device)
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]
    if dev.type == "cpu" and dtype != torch.float32:
        dtype = torch.float32

    torch.manual_seed(42)
    preset = get_preset(args.preset)
    dev_name = str(dev)
    if dev.type == "cuda":
        dev_name = f"cuda ({torch.cuda.get_device_name(dev)})"
    elif dev.type == "npu":
        try:
            dev_name = f"npu ({torch.npu.get_device_name(dev)})"
        except Exception:
            pass

    print(f"Benchmark preset={args.preset} device={dev_name} dtype={dtype}")
    results = {
        "preset": args.preset,
        "device": dev_name,
        "dtype": str(dtype),
        "pytorch": torch.__version__,
        "expand_gqa": os.environ.get("INFERGEN_EXPAND_GQA", "0"),
        "firered_aed": bench_firered_aed(dev, preset["aed"], dtype),
        "cosy_qwen": bench_cosyqwen(dev, preset["cosy"], dtype),
        "hybrid_conv": bench_hybrid_conv(dev, preset["hybrid"], dtype),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
