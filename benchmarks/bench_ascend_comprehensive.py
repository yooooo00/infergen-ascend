"""Comprehensive InferGen-Ascend benchmark suite for Ascend 950DT (and CUDA/CPU).

Covers:
  - Experiment A: Unmodified HuggingFace transformers models (Qwen3-0.6B & Qwen2-0.5B)
                  zero-code compile breakdown, greedy token exact match, and
                  long-context throughput scaling (P = 256, 1024, 2048, 4096).
  - Experiment B: Long-tail & heterogeneous architectures unsupported or removed
                  in serving engines:
                    1. Ouro-Looped-Small (6 layers x 4 loops = 24 effective layers)
                    2. Gemma3n-SharedKV-Small (cross-layer KV producer deduplication)
                    3. LinearHybrid-Small (Conv1d + separable linear attn + full attn)
                    4. FireRedAED-1.1B (Encoder-Decoder with hoisted cross-attn KV)
  - Experiment C: 6-stage Ascend ablation on CosyQwen-0.5B (B=1 & B=8) +
                  optional npugraph_ex backend probe.
  - Experiment D: Shared-prefix state reuse speedup (8 concurrent reqs, P=2048, G=64).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

import infergen
from infergen import ascend
from infergen.ascend import (
    StaticKVCacheDecodeRunner,
    empty_cache,
    fuse_ascend_engine,
    get_device,
    synchronize,
)


def measure_time(
    dev: torch.device,
    fn: Callable[[], Any],
    warmup: int = 1,
    iters: int = 3,
) -> float:
    for _ in range(warmup):
        fn()
        synchronize(dev)
    times: List[float] = []
    for _ in range(iters):
        synchronize(dev)
        t0 = time.perf_counter()
        fn()
        synchronize(dev)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


# ---------------------------------------------------------------------------
# Experiment A: Unmodified HF transformers wrapper
# ---------------------------------------------------------------------------
class HFTrainForward(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, ids: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.net(
            ids, position_ids=pos, attention_mask=mask, use_cache=False
        ).logits


def _compile_hf_with_breakdown(
    wrapper: nn.Module, dev: torch.device
) -> Tuple[Any, Any, Dict[str, Any]]:
    ids = torch.arange(17, device=dev)[None].repeat(2, 1)
    pos = ids.clone()
    mask = torch.ones(2, 1, 17, 17, device=dev, dtype=torch.bool).tril()

    synchronize(dev)
    t0 = time.perf_counter()
    exported = infergen.export(wrapper, (ids, pos, mask))
    synchronize(dev)
    t1 = time.perf_counter()
    eng = infergen.lower(exported, last=True, n_tok=3)
    synchronize(dev)
    t2 = time.perf_counter()
    fused_eng, fuse_stats = fuse_ascend_engine(eng)
    synchronize(dev)
    t3 = time.perf_counter()

    breakdown = {
        "export_sec": round(t1 - t0, 3),
        "lower_sec": round(t2 - t1, 3),
        "fuse_sec": round(t3 - t2, 3),
        "total_compile_sec": round(t3 - t0, 3),
        "num_slots": len(eng.slots),
        "slot_kinds": {
            k: sum(1 for s in eng.slots if s[0] == k)
            for k in sorted({s[0] for s in eng.slots})
        },
        "fuse_stats": fuse_stats,
    }
    return eng, fused_eng, breakdown


@torch.inference_mode()
def run_exp_a_hf(dev: torch.device, dtype: torch.dtype) -> List[Dict[str, Any]]:
    print("\n================ EXP A: Unmodified HF Transformers Models ================", flush=True)
    results: List[Dict[str, Any]] = []
    try:
        import transformers
        from transformers import Qwen2Config, Qwen2ForCausalLM
    except ImportError as exc:
        print(f"[SKIP] transformers unavailable: {exc}", flush=True)
        return [{"error": str(exc)}]

    specs: List[Tuple[str, Callable[[], Any]]] = []
    if hasattr(transformers, "Qwen3Config") and hasattr(transformers, "Qwen3ForCausalLM"):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        def _make_qwen3():
            cfg = Qwen3Config(
                vocab_size=32000,
                hidden_size=1024,
                intermediate_size=3072,
                num_hidden_layers=28,
                num_attention_heads=16,
                num_key_value_heads=8,
                head_dim=64,
                max_position_embeddings=8192,
                attn_implementation="sdpa",
                dtype=dtype,
            )
            return Qwen3ForCausalLM(cfg).to(dev, dtype=dtype).eval()

        specs.append(("HF-Qwen3-0.6B", _make_qwen3))

    def _make_qwen2():
        cfg = Qwen2Config(
            vocab_size=32000,
            hidden_size=896,
            intermediate_size=4864,
            num_hidden_layers=24,
            num_attention_heads=14,
            num_key_value_heads=2,
            max_position_embeddings=8192,
            attn_implementation="sdpa",
            dtype=dtype,
        )
        return Qwen2ForCausalLM(cfg).to(dev, dtype=dtype).eval()

    specs.append(("HF-Qwen2-0.5B", _make_qwen2))

    prompt_lens = [256, 1024, 2048, 4096]
    gen_len = 64

    for name, builder in specs:
        print(f"\n--- {name} (transformers {transformers.__version__}) ---", flush=True)
        entry: Dict[str, Any] = {"model": name, "transformers_version": transformers.__version__}
        try:
            net = builder()
            n_params = sum(p.numel() for p in net.parameters())
            entry["num_params_m"] = round(n_params / 1e6, 2)
            wrapper = HFTrainForward(net).eval()

            eng, fused_eng, breakdown = _compile_hf_with_breakdown(wrapper, dev)
            entry["compile"] = breakdown
            print(
                f"  Params={entry['num_params_m']}M | Compile={breakdown['total_compile_sec']}s "
                f"(export={breakdown['export_sec']}s, lower={breakdown['lower_sec']}s, fuse={breakdown['fuse_sec']}s) "
                f"| slots={breakdown['slot_kinds']} | fusions={breakdown['fuse_stats']}",
                flush=True,
            )

            # Greedy token exact-match check (16 steps from prompt length 64)
            test_prompt = torch.randint(32000, (1, 64), device=dev)
            chk_steps = 16

            ref_toks = []
            ids_r = test_prompt
            for _ in range(chk_steps):
                out_r = net(input_ids=ids_r, use_cache=False, logits_to_keep=1).logits
                tk = out_r[:, -1].argmax(-1, keepdim=True)
                ref_toks.append(tk)
                ids_r = torch.cat((ids_r, tk), dim=1)
            ref_seq = torch.cat(ref_toks, dim=1)

            runner_chk = StaticKVCacheDecodeRunner(fused_eng, max_len=128, use_graph=True)
            t_cap0 = time.perf_counter()
            y0 = runner_chk.prefill(test_prompt)
            synchronize(dev)
            t_cap1 = time.perf_counter()
            entry["compile"]["graph_capture_sec"] = round(t_cap1 - t_cap0, 3)
            entry["graph_backend"] = runner_chk.backend_name
            tk0 = y0[:, -1].argmax(-1, keepdim=True)
            got_rest = runner_chk.decode_tokens(tk0, chk_steps - 1)
            got_seq = torch.cat((tk0, got_rest), dim=1)
            matches = int((got_seq == ref_seq).sum().item())
            entry["exact_match_tokens"] = f"{matches}/{chk_steps}"
            entry["exact_match_rate"] = round(matches / chk_steps, 4)
            print(
                f"  Graph capture={entry['compile']['graph_capture_sec']}s ({runner_chk.backend_name}) "
                f"| Exact match={matches}/{chk_steps}",
                flush=True,
            )

            # Long-context scaling
            rows = []
            for plen in prompt_lens:
                prompt = torch.randint(32000, (1, plen), device=dev)

                def run_recomp():
                    ids_c = prompt
                    for _ in range(gen_len):
                        y = net(input_ids=ids_c, use_cache=False, logits_to_keep=1).logits
                        tk = y[:, -1].argmax(-1, keepdim=True)
                        ids_c = torch.cat((ids_c, tk), dim=1)
                    return ids_c

                def run_eager():
                    st = None
                    inp = prompt
                    for _ in range(gen_len):
                        y, st = eng.step(inp, st)
                        inp = y[:, -1].argmax(-1, keepdim=True)
                    return inp

                runner = StaticKVCacheDecodeRunner(
                    fused_eng, max_len=plen + gen_len + 16, use_graph=True
                )

                def run_graph():
                    y = runner.prefill(prompt)
                    tk = y[:, -1].argmax(-1, keepdim=True)
                    if gen_len > 1:
                        runner.decode_tokens(tk, gen_len - 1)
                    return tk

                t_rec = measure_time(dev, run_recomp, warmup=1, iters=3)
                t_eag = measure_time(dev, run_eager, warmup=1, iters=3)
                t_grp = measure_time(dev, run_graph, warmup=1, iters=3)

                row = {
                    "prompt_len": plen,
                    "gen_len": gen_len,
                    "recompute_tps": round(gen_len / t_rec, 2),
                    "infergen_eager_tps": round(gen_len / t_eag, 2),
                    "infergen_fused_graph_tps": round(gen_len / t_grp, 2),
                    "graph_backend": runner.backend_name,
                    "eager_vs_recompute": round(t_rec / t_eag, 2),
                    "graph_vs_recompute": round(t_rec / t_grp, 2),
                    "graph_vs_eager": round(t_eag / t_grp, 2),
                }
                rows.append(row)
                print(
                    f"  P={plen:4d} G={gen_len} | Recomp {row['recompute_tps']:6.1f} tok/s | "
                    f"IG-Eager {row['infergen_eager_tps']:6.1f} ({row['eager_vs_recompute']}x) | "
                    f"IG-Fused+{runner.backend_name} {row['infergen_fused_graph_tps']:6.1f} "
                    f"({row['graph_vs_recompute']}x vs recomp, {row['graph_vs_eager']}x vs eager)",
                    flush=True,
                )
            entry["scaling"] = rows
            del net, wrapper, eng, fused_eng
            empty_cache(dev)
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["traceback"] = traceback.format_exc()
            print(f"  [ERROR] {name}: {entry['error']}", flush=True)
            empty_cache(dev)
        results.append(entry)
    return results


# ---------------------------------------------------------------------------
# Experiment B: Long-tail & heterogeneous architectures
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


class OuroLoopedModel(nn.Module):
    """Looped Transformer mirroring Ouro (removed from vLLM PR #49786)."""

    def __init__(self, vocab=16384, d_model=768, n_phys_layers=6, n_loops=4, n_q=12, n_kv=4, ff_dim=2048):
        super().__init__()
        self.n_loops = n_loops
        self.emb = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([GQABlock(d_model, n_q, n_kv, ff_dim) for _ in range(n_phys_layers)])
        self.norm_w = nn.Parameter(torch.ones(d_model))
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        for _ in range(self.n_loops):
            for layer in self.layers:
                x = layer(x)
        x = F.rms_norm(x, (x.size(-1),), self.norm_w, 1e-6)
        return self.head(x)


class Gemma3nSharedKVModel(nn.Module):
    """Cross-layer KV sharing mirroring Gemma3n-E2B (latter half reuses first half K/V)."""

    def __init__(self, vocab=16384, d_model=768, n_layers=16, n_q=12, n_kv=4, ff_dim=2048):
        super().__init__()
        self.n_layers = n_layers
        self.half = n_layers // 2
        self.n_q = n_q
        self.n_kv = n_kv
        self.d_head = d_model // n_q
        self.emb = nn.Embedding(vocab, d_model)
        self.n1 = nn.ParameterList([nn.Parameter(torch.ones(d_model)) for _ in range(n_layers)])
        self.n2 = nn.ParameterList([nn.Parameter(torch.ones(d_model)) for _ in range(n_layers)])
        self.wq = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_layers)])
        self.wk = nn.ModuleList([nn.Linear(d_model, n_kv * self.d_head, bias=False) for _ in range(self.half)])
        self.wv = nn.ModuleList([nn.Linear(d_model, n_kv * self.d_head, bias=False) for _ in range(self.half)])
        self.wo = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_layers)])
        self.wg = nn.ModuleList([nn.Linear(d_model, ff_dim, bias=False) for _ in range(n_layers)])
        self.wu = nn.ModuleList([nn.Linear(d_model, ff_dim, bias=False) for _ in range(n_layers)])
        self.wd = nn.ModuleList([nn.Linear(ff_dim, d_model, bias=False) for _ in range(n_layers)])
        self.norm_w = nn.Parameter(torch.ones(d_model))
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        b, t = ids.shape
        x = self.emb(ids)
        shared_k = []
        shared_v = []
        for i in range(self.n_layers):
            h = F.rms_norm(x, (x.size(-1),), self.n1[i], 1e-6)
            q = self.wq[i](h).view(b, t, self.n_q, self.d_head).transpose(1, 2)
            if i < self.half:
                k = self.wk[i](h).view(b, t, self.n_kv, self.d_head).transpose(1, 2)
                v = self.wv[i](h).view(b, t, self.n_kv, self.d_head).transpose(1, 2)
                shared_k.append(k)
                shared_v.append(v)
            else:
                k = shared_k[i - self.half]
                v = shared_v[i - self.half]
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            x = x + self.wo[i](a.transpose(1, 2).reshape(b, t, -1))
            h = F.rms_norm(x, (x.size(-1),), self.n2[i], 1e-6)
            x = x + self.wd[i](F.silu(self.wg[i](h)) * self.wu[i](h))
        x = F.rms_norm(x, (x.size(-1),), self.norm_w, 1e-6)
        return self.head(x)


class LinearHybridModel(nn.Module):
    """Tri-hybrid: Conv1d (window) + Separable Linear Attn (summary) + GQA Full Attn (history)."""

    def __init__(self, vocab=16384, d_model=768, n_layers=12, n_q=12, n_kv=4, ff_dim=2048, k_size=4):
        super().__init__()
        self.k_size = k_size
        self.n_q = n_q
        self.d_head = d_model // n_q
        self.emb = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList()
        self.kinds: List[str] = []
        for i in range(n_layers):
            r = i % 3
            if r == 0:
                self.blocks.append(
                    nn.ModuleDict(
                        {
                            "norm": nn.RMSNorm(d_model),
                            "in_proj": nn.Linear(d_model, d_model * 3, bias=False),
                            "conv": nn.Conv1d(d_model, d_model, k_size, groups=d_model, bias=False),
                            "out_proj": nn.Linear(d_model, d_model, bias=False),
                        }
                    )
                )
                self.kinds.append("conv")
            elif r == 1:
                self.blocks.append(
                    nn.ModuleDict(
                        {
                            "norm": nn.RMSNorm(d_model),
                            "wq": nn.Linear(d_model, d_model, bias=False),
                            "wk": nn.Linear(d_model, d_model, bias=False),
                            "wv": nn.Linear(d_model, d_model, bias=False),
                            "wo": nn.Linear(d_model, d_model, bias=False),
                        }
                    )
                )
                self.kinds.append("linear_attn")
            else:
                self.blocks.append(GQABlock(d_model, n_q, n_kv, ff_dim))
                self.kinds.append("full_attn")
        self.norm_w = nn.Parameter(torch.ones(d_model))
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        b, t = ids.shape
        x = self.emb(ids)
        pad = self.k_size - 1
        for kind, blk in zip(self.kinds, self.blocks):
            if kind == "conv":
                h = blk["norm"](x)
                bg, cg, v = blk["in_proj"](h).chunk(3, dim=-1)
                u = blk["conv"](F.pad((bg * v).transpose(1, 2), (pad, 0))).transpose(1, 2)
                x = x + blk["out_proj"](cg * u)
            elif kind == "linear_attn":
                h = blk["norm"](x)
                q = F.silu(blk["wq"](h)).view(b, t, self.n_q, self.d_head).transpose(1, 2)
                k = F.silu(blk["wk"](h)).view(b, t, self.n_q, self.d_head).transpose(1, 2)
                v = blk["wv"](h).view(b, t, self.n_q, self.d_head).transpose(1, 2)
                s = (q @ k.transpose(-1, -2)).tril() @ v
                x = x + blk["wo"](s.transpose(1, 2).reshape(b, t, -1))
            else:
                x = blk(x)
        x = F.rms_norm(x, (x.size(-1),), self.norm_w, 1e-6)
        return self.head(x)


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
        return x + self.ff2(F.gelu(self.ff1(h)))

    def forward_kv_step(self, x, sk, sv, ek, ev):
        b, t, d = x.shape
        h = F.rms_norm(x, (d,), self.n1_w, 1e-6)
        q, k, v = self.self_qkv(h).split([d, d, d], dim=-1)
        q = q.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        if sk is not None:
            k = torch.cat((sk, k), dim=-2)
            v = torch.cat((sv, v), dim=-2)
        sa = F.scaled_dot_product_attention(q, k, v, is_causal=(t > 1 and sk is None))
        x = x + self.self_o(sa.transpose(1, 2).reshape(b, t, d))

        h = F.rms_norm(x, (d,), self.n2_w, 1e-6)
        cq = self.cross_q(h).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        ca = F.scaled_dot_product_attention(cq, ek, ev, is_causal=False)
        x = x + self.cross_o(ca.transpose(1, 2).reshape(b, t, d))

        h = F.rms_norm(x, (d,), self.n3_w, 1e-6)
        return x + self.ff2(F.gelu(self.ff1(h))), k, v


class FireRedAED1B(nn.Module):
    def __init__(self, vocab=8192, d_model=1024, n_layers=12, n_heads=16, ff_dim=4096):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([AEDLayer(d_model, n_heads, ff_dim) for _ in range(n_layers)])
        self.norm_w = nn.Parameter(torch.ones(d_model))
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, tgt_ids, enc_out):
        x = self.emb(tgt_ids)
        for layer in self.layers:
            x = layer(x, enc_out)
        return self.head(F.rms_norm(x, (x.size(-1),), self.norm_w, 1e-6))

    def precompute_enc_kv(self, enc_out):
        b, s, _ = enc_out.shape
        out = []
        for layer in self.layers:
            ek = layer.cross_k(enc_out).view(b, s, layer.n_heads, layer.d_head).transpose(1, 2)
            ev = layer.cross_v(enc_out).view(b, s, layer.n_heads, layer.d_head).transpose(1, 2)
            out.append((ek, ev))
        return out

    def forward_kv_step(self, tgt_ids, caches, enc_kv):
        x = self.emb(tgt_ids)
        new_c = []
        for layer, (sk, sv), (ek, ev) in zip(self.layers, caches, enc_kv):
            x, nk, nv = layer.forward_kv_step(x, sk, sv, ek, ev)
            new_c.append((nk, nv))
        return self.head(F.rms_norm(x, (x.size(-1),), self.norm_w, 1e-6)), new_c


@torch.inference_mode()
def run_exp_b_longtail(dev: torch.device, dtype: torch.dtype) -> Dict[str, Any]:
    print("\n================ EXP B: Long-Tail & Heterogeneous Architectures ================", flush=True)
    out: Dict[str, Any] = {}

    # B1: Ouro-Looped-Small
    print("\n--- B1: Ouro-Looped-Small (6 phys x 4 loops = 24 eff layers) ---", flush=True)
    ouro = OuroLoopedModel().to(dev, dtype=dtype).eval()
    eng_o = infergen.compile(ouro, torch.randint(16384, (2, 13), device=dev), last=True)
    fused_o, st_o = fuse_ascend_engine(eng_o)
    plen, glen = 512, 128
    prompt = torch.randint(16384, (1, plen), device=dev)

    def o_rec():
        ids = prompt
        for _ in range(glen):
            tk = ouro(ids)[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat((ids, tk), dim=1)
        return ids

    def o_eag():
        st = None
        inp = prompt
        for _ in range(glen):
            y, st = eng_o.step(inp, st)
            inp = y[:, -1].argmax(-1, keepdim=True)
        return inp

    ro = StaticKVCacheDecodeRunner(fused_o, max_len=plen + glen + 16, use_graph=True)

    def o_grp():
        y = ro.prefill(prompt)
        tk = y[:, -1].argmax(-1, keepdim=True)
        ro.decode_tokens(tk, glen - 1)
        return tk

    tr, te, tg = measure_time(dev, o_rec), measure_time(dev, o_eag), measure_time(dev, o_grp)
    out["ouro_looped"] = {
        "history_slots": sum(1 for s in eng_o.slots if s[0] == "history"),
        "fusion_stats": st_o,
        "prompt_len": plen,
        "gen_len": glen,
        "recompute_tps": round(glen / tr, 2),
        "infergen_eager_tps": round(glen / te, 2),
        "infergen_fused_graph_tps": round(glen / tg, 2),
        "graph_backend": ro.backend_name,
        "graph_vs_recompute": round(tr / tg, 2),
        "graph_vs_eager": round(te / tg, 2),
    }
    print(f"  {out['ouro_looped']}", flush=True)
    del ouro, eng_o, fused_o, ro
    empty_cache(dev)

    # B2: Gemma3n-SharedKV-Small
    print("\n--- B2: Gemma3n-SharedKV-Small (16 layers, 50% KV sharing) ---", flush=True)
    g3n = Gemma3nSharedKVModel().to(dev, dtype=dtype).eval()
    eng_g = infergen.compile(g3n, torch.randint(16384, (2, 13), device=dev), last=True)
    fused_g, st_g = fuse_ascend_engine(eng_g)
    g_rows = []
    for pl in (512, 2048):
        pr = torch.randint(16384, (1, pl), device=dev)
        _, (_, cache) = eng_g.step(pr, None)
        shared_kv_mb = sum(t.numel() * t.element_size() for s, t in zip(eng_g.slots, cache) if s[0] == "history") / (1024**2)

        def g_rec():
            ids = pr
            for _ in range(glen):
                tk = g3n(ids)[:, -1].argmax(-1, keepdim=True)
                ids = torch.cat((ids, tk), dim=1)
            return ids

        def g_eag():
            st = None
            inp = pr
            for _ in range(glen):
                y, st = eng_g.step(inp, st)
                inp = y[:, -1].argmax(-1, keepdim=True)
            return inp

        rg = StaticKVCacheDecodeRunner(fused_g, max_len=pl + glen + 16, use_graph=True)

        def g_grp():
            y = rg.prefill(pr)
            tk = y[:, -1].argmax(-1, keepdim=True)
            rg.decode_tokens(tk, glen - 1)
            return tk

        tr, te, tg = measure_time(dev, g_rec), measure_time(dev, g_eag), measure_time(dev, g_grp)
        g_rows.append({
            "prompt_len": pl,
            "gen_len": glen,
            "history_slots_derived": sum(1 for s in eng_g.slots if s[0] == "history"),
            "history_slots_naive": 32,
            "kv_cache_mb_shared": round(shared_kv_mb, 3),
            "kv_cache_mb_naive": round(shared_kv_mb * 2, 3),
            "recompute_tps": round(glen / tr, 2),
            "infergen_eager_tps": round(glen / te, 2),
            "infergen_fused_graph_tps": round(glen / tg, 2),
            "graph_backend": rg.backend_name,
            "graph_vs_recompute": round(tr / tg, 2),
            "graph_vs_eager": round(te / tg, 2),
        })
        print(f"  {g_rows[-1]}", flush=True)
    out["gemma3n_shared_kv"] = {"fusion_stats": st_g, "rows": g_rows}
    del g3n, eng_g, fused_g
    empty_cache(dev)

    # B3: LinearHybrid-Small (Conv1d + Separable Linear Attn + Full GQA)
    print("\n--- B3: LinearHybrid-Small (Conv1d + LinearAttn + FullAttn) ---", flush=True)
    lh = LinearHybridModel().to(dev, dtype=dtype).eval()
    eng_l = infergen.compile(lh, torch.randint(16384, (2, 13), device=dev), last=True)
    fused_l, st_l = fuse_ascend_engine(eng_l)
    l_rows = []
    for pl in (512, 2048, 4096):
        pr = torch.randint(16384, (1, pl), device=dev)
        _, (_, cache) = eng_l.step(pr, None)
        mem_by_kind: Dict[str, float] = {}
        for k in ("window", "summary", "history"):
            mem_by_kind[f"{k}_kb"] = round(
                sum(t.numel() * t.element_size() for s, t in zip(eng_l.slots, cache) if s[0] == k) / 1024, 2
            )

        def l_rec():
            ids = pr
            for _ in range(glen):
                tk = lh(ids)[:, -1].argmax(-1, keepdim=True)
                ids = torch.cat((ids, tk), dim=1)
            return ids

        def l_eag():
            st = None
            inp = pr
            for _ in range(glen):
                y, st = eng_l.step(inp, st)
                inp = y[:, -1].argmax(-1, keepdim=True)
            return inp

        rl = StaticKVCacheDecodeRunner(fused_l, max_len=pl + glen + 16, use_graph=True)

        def l_grp():
            y = rl.prefill(pr)
            tk = y[:, -1].argmax(-1, keepdim=True)
            rl.decode_tokens(tk, glen - 1)
            return tk

        tr, te, tg = measure_time(dev, l_rec), measure_time(dev, l_eag), measure_time(dev, l_grp)
        l_rows.append({
            "prompt_len": pl,
            "gen_len": glen,
            **mem_by_kind,
            "recompute_tps": round(glen / tr, 2),
            "infergen_eager_tps": round(glen / te, 2),
            "infergen_fused_graph_tps": round(glen / tg, 2),
            "graph_backend": rl.backend_name,
            "graph_vs_recompute": round(tr / tg, 2),
            "graph_vs_eager": round(te / tg, 2),
        })
        print(f"  {l_rows[-1]}", flush=True)
    out["linear_hybrid"] = {
        "slot_kinds": {k: sum(1 for s in eng_l.slots if s[0] == k) for k in sorted({s[0] for s in eng_l.slots})},
        "fusion_stats": st_l,
        "rows": l_rows,
    }
    del lh, eng_l, fused_l
    empty_cache(dev)

    # B4: FireRedAED-1.1B (Encoder-Decoder with hoisted cross-attn KV)
    print("\n--- B4: FireRedAED-1.1B (12L d=1024 Encoder-Decoder) ---", flush=True)
    aed = FireRedAED1B().to(dev, dtype=dtype).eval()
    eng_a = infergen.compile(
        aed,
        (
            torch.randint(8192, (2, 13), device=dev),
            torch.randn(2, 29, 1024, device=dev, dtype=dtype),
        ),
        last=True,
    )
    fused_a, st_a = fuse_ascend_engine(eng_a)
    enc = torch.randn(1, 500, 1024, device=dev, dtype=dtype)
    sos = torch.zeros((1, 1), dtype=torch.long, device=dev)
    g_aed = 256

    def a_rec():
        ids = sos
        for _ in range(g_aed):
            tk = aed(ids, enc)[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat((ids, tk), dim=1)
        return ids

    def a_hw():
        ekv = aed.precompute_enc_kv(enc)
        caches = [(None, None)] * len(aed.layers)
        tk = sos
        for _ in range(g_aed):
            y, caches = aed.forward_kv_step(tk, caches, ekv)
            tk = y[:, -1].argmax(-1, keepdim=True)
        return tk

    def a_eag():
        st = None
        tk = sos
        for step in range(g_aed):
            y, st = eng_a.step(tk, st, enc) if step == 0 else eng_a.step(tk, st)
            tk = y[:, -1].argmax(-1, keepdim=True)
        return tk

    ra_u = StaticKVCacheDecodeRunner(eng_a, max_len=g_aed + 16, use_graph=True)

    def a_grp_unfused():
        y = ra_u.prefill(sos, enc)
        tk = y[:, -1].argmax(-1, keepdim=True)
        ra_u.decode_tokens(tk, g_aed - 1)
        return tk

    ra_f = StaticKVCacheDecodeRunner(fused_a, max_len=g_aed + 16, use_graph=True)

    def a_grp_fused():
        y = ra_f.prefill(sos, enc)
        tk = y[:, -1].argmax(-1, keepdim=True)
        ra_f.decode_tokens(tk, g_aed - 1)
        return tk

    tr = measure_time(dev, a_rec)
    th = measure_time(dev, a_hw)
    te = measure_time(dev, a_eag)
    tu = measure_time(dev, a_grp_unfused)
    tf = measure_time(dev, a_grp_fused)
    out["firered_aed_1b"] = {
        "enc_len": 500,
        "gen_len": g_aed,
        "history_slots": sum(1 for s in eng_a.slots if s[0] == "history"),
        "invariant_slots": sum(1 for s in eng_a.slots if s[0] == "invariant"),
        "fusion_stats": st_a,
        "recompute_tps": round(g_aed / tr, 2),
        "handwritten_tps": round(g_aed / th, 2),
        "infergen_eager_tps": round(g_aed / te, 2),
        "infergen_graph_unfused_tps": round(g_aed / tu, 2),
        "infergen_graph_fused_tps": round(g_aed / tf, 2),
        "graph_backend": ra_f.backend_name,
        "fused_graph_vs_recompute": round(tr / tf, 2),
        "fused_graph_vs_handwritten": round(th / tf, 2),
        "fused_graph_vs_unfused_graph": round(tu / tf, 2),
    }
    print(f"  {out['firered_aed_1b']}", flush=True)
    del aed, eng_a, fused_a, ra_u, ra_f
    empty_cache(dev)
    return out


# ---------------------------------------------------------------------------
# Experiment C: 6-stage Ascend ablation + npugraph_ex probe
# ---------------------------------------------------------------------------
class CosyQwen05B(nn.Module):
    def __init__(self, vocab=16384, d_model=896, n_layers=24, n_q=14, n_kv=2, ff_dim=4864):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([GQABlock(d_model, n_q, n_kv, ff_dim) for _ in range(n_layers)])
        self.norm_w = nn.Parameter(torch.ones(d_model))
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        for layer in self.layers:
            x = layer(x)
        return self.head(F.rms_norm(x, (x.size(-1),), self.norm_w, 1e-6))


@torch.inference_mode()
def run_exp_c_and_d(dev: torch.device, dtype: torch.dtype) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print("\n================ EXP C: 6-Stage Ascend Ablation (CosyQwen-0.5B) ================", flush=True)
    m = CosyQwen05B().to(dev, dtype=dtype).eval()
    eng = infergen.compile(m, torch.randint(16384, (2, 13), device=dev), last=True)
    fused_eng, st_c = fuse_ascend_engine(eng)
    print(f"  Fusion stats: {st_c}", flush=True)

    ablation_rows = []
    plen, glen = 512, 128
    for bs in (1, 8):
        prompt = torch.randint(16384, (bs, plen), device=dev)
        tot = bs * glen

        def s0_recomp():
            ids = prompt
            for _ in range(glen):
                tk = m(ids)[:, -1].argmax(-1, keepdim=True)
                ids = torch.cat((ids, tk), dim=1)
            return ids

        def s1_eager():
            st = None
            inp = prompt
            for _ in range(glen):
                y, st = eng.step(inp, st)
                inp = y[:, -1].argmax(-1, keepdim=True)
            return inp

        def s2_fused_eager():
            st = None
            inp = prompt
            for _ in range(glen):
                y, st = fused_eng.step(inp, st)
                inp = y[:, -1].argmax(-1, keepdim=True)
            return inp

        r_stat = StaticKVCacheDecodeRunner(fused_eng, max_len=plen + glen + 16, use_graph=False)

        def s3_static_eager():
            y = r_stat.prefill(prompt)
            tk = y[:, -1].argmax(-1, keepdim=True)
            r_stat.decode_tokens(tk, glen - 1)
            return tk

        r_grp_u = StaticKVCacheDecodeRunner(eng, max_len=plen + glen + 16, use_graph=True)

        def s4_graph_unfused():
            y = r_grp_u.prefill(prompt)
            tk = y[:, -1].argmax(-1, keepdim=True)
            r_grp_u.decode_tokens(tk, glen - 1)
            return tk

        r_grp_f = StaticKVCacheDecodeRunner(fused_eng, max_len=plen + glen + 16, use_graph=True)

        def s5_graph_fused():
            y = r_grp_f.prefill(prompt)
            tk = y[:, -1].argmax(-1, keepdim=True)
            r_grp_f.decode_tokens(tk, glen - 1)
            return tk

        times = {
            "s0_recompute": measure_time(dev, s0_recomp),
            "s1_infergen_eager": measure_time(dev, s1_eager),
            "s2_fused_eager": measure_time(dev, s2_fused_eager),
            "s3_fused_static_eager": measure_time(dev, s3_static_eager),
            "s4_unfused_graph": measure_time(dev, s4_graph_unfused),
            "s5_fused_graph": measure_time(dev, s5_graph_fused),
        }
        row = {
            "batch": bs,
            "prompt_len": plen,
            "gen_len": glen,
            "graph_backend": r_grp_f.backend_name,
            **{f"{k}_tps": round(tot / v, 2) for k, v in times.items()},
            "s5_vs_s0": round(times["s0_recompute"] / times["s5_fused_graph"], 2),
            "s5_vs_s1": round(times["s1_infergen_eager"] / times["s5_fused_graph"], 2),
            "s5_vs_s4_fusion_gain": round(times["s4_unfused_graph"] / times["s5_fused_graph"], 2),
        }
        ablation_rows.append(row)
        print(
            f"  B={bs}: S0={row['s0_recompute_tps']} | S1={row['s1_infergen_eager_tps']} | "
            f"S2={row['s2_fused_eager_tps']} | S3={row['s3_fused_static_eager_tps']} | "
            f"S4={row['s4_unfused_graph_tps']} | S5={row['s5_fused_graph_tps']} tok/s "
            f"(S5/S0={row['s5_vs_s0']}x, S5/S1={row['s5_vs_s1']}x, S5/S4={row['s5_vs_s4_fusion_gain']}x)",
            flush=True,
        )

    # Extra probe: torch.compile backend="npugraph_ex" on Ascend NPU
    npugraph_ex_probe: Dict[str, Any] = {"available": False}
    if dev.type == "npu" and "npugraph_ex" in torch._dynamo.list_backends():
        npugraph_ex_probe["available"] = True
        try:
            r_ex = StaticKVCacheDecodeRunner(fused_eng, max_len=plen + glen + 16, use_graph=False)
            pr1 = torch.randint(16384, (1, plen), device=dev)
            r_ex.prefill(pr1)
            compiled_fn = torch.compile(r_ex.static_gm, backend="npugraph_ex", dynamic=False)
            r_ex._compiled_step = compiled_fn
            # Verify 1 warmup + timed run
            def run_ex():
                y = r_ex.prefill(pr1)
                tk = y[:, -1].argmax(-1, keepdim=True)
                r_ex.decode_tokens(tk, glen - 1)
                return tk

            t_ex = measure_time(dev, run_ex, warmup=1, iters=3)
            npugraph_ex_probe["status"] = "ok"
            npugraph_ex_probe["b1_tps"] = round(glen / t_ex, 2)
            print(f"  [Probe] npugraph_ex B=1: {npugraph_ex_probe['b1_tps']} tok/s", flush=True)
        except Exception as exc:
            npugraph_ex_probe["status"] = "error"
            npugraph_ex_probe["error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
            print(f"  [Probe] npugraph_ex failed: {npugraph_ex_probe['error']}", flush=True)

    exp_c = {"fusion_stats": st_c, "rows": ablation_rows, "npugraph_ex_probe": npugraph_ex_probe}

    # Experiment D: Shared-prefix reuse (8 concurrent requests, shared prefix=2048, suffix=64)
    print("\n================ EXP D: Shared-Prefix State Reuse (CosyQwen-0.5B) ================", flush=True)
    px_len, sf_len, n_req = 2048, 64, 8
    x_all = torch.randint(16384, (n_req, px_len + sf_len), device=dev)
    x_all[:, :px_len] = x_all[:1, :px_len].clone()

    fused_eng.clear_prefixes()
    fused_eng.submit("src")
    fused_eng.batch({"src": x_all[0, :px_len]})
    prefix_key = fused_eng.save("src")
    fused_eng.finish("src")

    def run_prefix(hit: bool):
        for i in range(n_req):
            fused_eng.submit(i, prefix_key if hit else ())
        if not hit:
            fused_eng.batch({i: x_all[i, :px_len] for i in range(n_req)})
        res = fused_eng.batch({i: x_all[i, px_len:] for i in range(n_req)})
        for i in range(n_req):
            fused_eng.finish(i)
        return res

    t_miss = measure_time(dev, lambda: run_prefix(False), warmup=1, iters=3)
    t_hit = measure_time(dev, lambda: run_prefix(True), warmup=1, iters=3)
    fused_eng.clear_prefixes()
    exp_d = {
        "num_requests": n_req,
        "shared_prefix_len": px_len,
        "suffix_len": sf_len,
        "no_cache_sec": round(t_miss, 4),
        "prefix_hit_sec": round(t_hit, 4),
        "speedup": round(t_miss / t_hit, 2),
    }
    print(f"  {exp_d}", flush=True)

    del m, eng, fused_eng
    empty_cache(dev)
    return exp_c, exp_d


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", choices=["auto", "npu", "cuda", "cpu"])
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--out", default="benchmarks/ascend950_comprehensive.json")
    args = parser.parse_args()

    dev = get_device(args.device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    if dev.type == "cpu":
        dtype = torch.float32

    torch.manual_seed(2026)
    dev_name = str(dev)
    if dev.type == "npu":
        try:
            dev_name = f"npu ({torch.npu.get_device_name(dev)})"
        except Exception:
            pass
    elif dev.type == "cuda":
        dev_name = f"cuda ({torch.cuda.get_device_name(dev)})"

    print(f"Comprehensive benchmark on {dev_name} dtype={dtype} torch={torch.__version__}", flush=True)
    exp_a = run_exp_a_hf(dev, dtype)
    exp_b = run_exp_b_longtail(dev, dtype)
    exp_c, exp_d = run_exp_c_and_d(dev, dtype)

    payload = {
        "device": dev_name,
        "dtype": str(dtype),
        "pytorch": torch.__version__,
        "exp_a_hf_models": exp_a,
        "exp_b_longtail": exp_b,
        "exp_c_ablation": exp_c,
        "exp_d_prefix_reuse": exp_d,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved comprehensive results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
