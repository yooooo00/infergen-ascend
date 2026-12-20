"""Real-checkpoint benchmark on Huawei Ascend NPU (and CUDA/CPU).

Benchmarks unmodified pretrained checkpoints against real upstream baselines:
  1. Qwen/Qwen3-0.6B (LLM backbone used in Ascend-SACT/Fun-ASR-Nano-2512-PyTorch-950DT)
     - Baselines: HF use_cache=False (recompute), HF use_cache=True (DynamicCache)
     - Ours: InferGen-Ascend (FX fusion + StaticKVCacheDecodeRunner NPUGraph)
  2. Qwen/Qwen2.5-0.5B-Instruct (0.5B Qwen2 family aligned with CosyVoice3-0.5B)
     - Baselines: HF use_cache=False (recompute), HF use_cache=True (DynamicCache)
     - Ours: InferGen-Ascend (FX fusion + StaticKVCacheDecodeRunner NPUGraph)
  3. Ascend-SACT/nanogpt_ascend (unmodified model.py + GPT-2 124M pretrained weights)
     - Baseline: original cache-free GPT forward generation
     - Ours: InferGen-Ascend (FX fusion + StaticKVCacheDecodeRunner NPUGraph)

Measures compile time, real-weight greedy token match (64 steps), step-by-step
teacher-forced logits max_abs, and end-to-end throughput across context lengths.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import torch
from torch import nn

import infergen
from infergen.ascend import (
    StaticKVCacheDecodeRunner,
    empty_cache,
    fuse_ascend_engine,
    get_device,
    synchronize,
)


def measure_median(dev: torch.device, fn: Callable[[], Any], warmup: int = 1, iters: int = 3) -> float:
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


class HFTrainForward(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, ids: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.net(ids, position_ids=pos, attention_mask=mask, use_cache=False).logits


@torch.inference_mode()
def hf_decode_recompute(net: nn.Module, prompt_ids: torch.Tensor, gen_len: int) -> torch.Tensor:
    cur = prompt_ids
    toks = []
    use_keep = "logits_to_keep" in inspect.signature(net.forward).parameters
    kw = {"logits_to_keep": 1} if use_keep else {}
    for _ in range(gen_len):
        logits = net(cur, use_cache=False, **kw).logits[:, -1]
        nxt = logits.argmax(-1, keepdim=True)
        toks.append(nxt)
        cur = torch.cat([cur, nxt], dim=1)
    return torch.cat(toks, dim=1)


@torch.inference_mode()
def hf_decode_dynamic_cache(net: nn.Module, prompt_ids: torch.Tensor, gen_len: int) -> torch.Tensor:
    use_keep = "logits_to_keep" in inspect.signature(net.forward).parameters
    kw = {"logits_to_keep": 1} if use_keep else {}
    out = net(prompt_ids, use_cache=True, **kw)
    past = out.past_key_values
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    toks = [nxt]
    for _ in range(gen_len - 1):
        out = net(nxt, past_key_values=past, use_cache=True, **kw)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        toks.append(nxt)
    return torch.cat(toks, dim=1)


@torch.inference_mode()
def bench_hf_checkpoint(
    name: str,
    model_dir: str,
    dev: torch.device,
    dtype: torch.dtype,
    prompt_lens: List[int],
    gen_len: int,
) -> Dict[str, Any]:
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n=== Benchmarking HF real checkpoint: {name} ({model_dir}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    net = AutoModelForCausalLM.from_pretrained(
        model_dir,
        attn_implementation="sdpa",
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(dev).eval()
    n_params_m = round(sum(p.numel() for p in net.parameters()) / 1e6, 2)
    wrapper = HFTrainForward(net).eval()

    ex_ids = torch.arange(17, device=dev)[None].repeat(2, 1)
    ex_pos = ex_ids.clone()
    ex_mask = torch.ones(2, 1, 17, 17, device=dev, dtype=torch.bool).tril()

    synchronize(dev)
    t0 = time.perf_counter()
    eng = infergen.compile(wrapper, (ex_ids, ex_pos, ex_mask), last=True)
    synchronize(dev)
    t1 = time.perf_counter()
    fused_eng, fuse_stats = fuse_ascend_engine(eng)
    synchronize(dev)
    t2 = time.perf_counter()

    # Real-prompt greedy accuracy check (64 tokens) vs HF DynamicCache (use_cache=True)
    sample_text = (
        "Explain in simple terms why automatic KV-cache compilation and static graph "
        "capture accelerate small autoregressive language models on AI accelerators:"
    )
    prompt_ids = tok(sample_text, return_tensors="pt").input_ids.to(dev)
    acc_steps = 64

    ref_cache_toks = hf_decode_dynamic_cache(net, prompt_ids, acc_steps)

    runner_acc = StaticKVCacheDecodeRunner(fused_eng, max_len=prompt_ids.size(1) + acc_steps + 16, use_graph=True)
    synchronize(dev)
    tc0 = time.perf_counter()
    pre_logits = runner_acc.prefill(prompt_ids)
    synchronize(dev)
    tc1 = time.perf_counter()
    first = pre_logits[:, -1].argmax(-1, keepdim=True)
    ig_toks = torch.cat([first, runner_acc.decode_tokens(first, acc_steps - 1)], dim=1)
    match_vs_hf_cache = int((ig_toks == ref_cache_toks).sum().item())

    # Teacher-forced step-by-step logits max_abs vs HF DynamicCache on the reference sequence
    ref_out = net(prompt_ids, use_cache=True)
    past = ref_out.past_key_values
    tf_diffs = [(pre_logits[:, -1].float() - ref_out.logits[:, -1].float()).abs().max().item()]
    runner_tf = StaticKVCacheDecodeRunner(fused_eng, max_len=prompt_ids.size(1) + 16, use_graph=True)
    _ = runner_tf.prefill(prompt_ids)
    for step_i in range(min(15, acc_steps - 1)):
        t_in = ref_cache_toks[:, step_i : step_i + 1].contiguous()
        ref_step = net(t_in, past_key_values=past, use_cache=True)
        past = ref_step.past_key_values
        ig_step = runner_tf.step_one(t_in)
        tf_diffs.append((ig_step[:, -1].float() - ref_step.logits[:, -1].float()).abs().max().item())

    decoded_preview = tok.decode(ig_toks[0].tolist(), skip_special_tokens=True)[:120].replace("\n", " ")
    print(
        f"  Params={n_params_m}M | Compile={t2-t0:.2f}s | Graph={runner_acc.backend_name} "
        f"| Match vs HF DynamicCache={match_vs_hf_cache}/{acc_steps} | TF max_abs={max(tf_diffs):.4f}",
        flush=True,
    )
    print(f"  Sample output: {decoded_preview!r}", flush=True)

    # Throughput across prompt lengths
    scaling = []
    vocab = int(net.config.vocab_size)
    for plen in prompt_lens:
        p_ids = torch.randint(10, min(vocab, 10000), (1, plen), device=dev)
        t_recomp = measure_median(dev, lambda: hf_decode_recompute(net, p_ids, gen_len))
        t_hf_cache = measure_median(dev, lambda: hf_decode_dynamic_cache(net, p_ids, gen_len))

        runner = StaticKVCacheDecodeRunner(fused_eng, max_len=plen + gen_len + 16, use_graph=True)
        # Warmup capture before timing
        _ = runner.prefill(p_ids)
        synchronize(dev)

        def _run_ig():
            pre = runner.prefill(p_ids)
            ft = pre[:, -1].argmax(-1, keepdim=True)
            return runner.decode_tokens(ft, gen_len - 1)

        t_ig = measure_median(dev, _run_ig)
        row = {
            "prompt_len": plen,
            "gen_len": gen_len,
            "hf_recompute_tps": round(gen_len / t_recomp, 2),
            "hf_dynamic_cache_tps": round(gen_len / t_hf_cache, 2),
            "infergen_fused_graph_tps": round(gen_len / t_ig, 2),
            "speedup_vs_hf_recompute": round(t_recomp / t_ig, 2),
            "speedup_vs_hf_dynamic_cache": round(t_hf_cache / t_ig, 2),
            "graph_backend": runner.backend_name,
        }
        scaling.append(row)
        print(
            f"  P={plen:4d}, G={gen_len}: HF-recomp={row['hf_recompute_tps']:6.2f} | "
            f"HF-DynamicCache={row['hf_dynamic_cache_tps']:6.2f} | "
            f"InferGen-Ascend={row['infergen_fused_graph_tps']:6.2f} tok/s "
            f"({row['speedup_vs_hf_dynamic_cache']:.2f}x vs HF-Cache, {row['speedup_vs_hf_recompute']:.2f}x vs Recomp)",
            flush=True,
        )

    del net, wrapper, eng, fused_eng, runner_acc, runner_tf
    empty_cache(dev)
    return {
        "model": name,
        "transformers_version": transformers.__version__,
        "num_params_m": n_params_m,
        "compile_sec": round(t2 - t0, 3),
        "first_prefill_and_capture_sec": round(tc1 - tc0, 3),
        "fuse_stats": fuse_stats,
        "graph_backend": scaling[-1]["graph_backend"],
        "real_prompt_greedy_match_vs_hf_cache": f"{match_vs_hf_cache}/{acc_steps}",
        "teacher_forced_logits_max_abs": round(max(tf_diffs), 5),
        "sample_output_preview": decoded_preview,
        "scaling": scaling,
    }


class NanoGPTWrapper(nn.Module):
    """Wrap unmodified Ascend-SACT/nanogpt_ascend GPT to accept explicit (idx, pos)."""

    def __init__(self, gpt: nn.Module):
        super().__init__()
        self.gpt = gpt

    def forward(self, idx: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        x = self.gpt.transformer.wte(idx) + self.gpt.transformer.wpe(pos)
        for block in self.gpt.transformer.h:
            x = block(x)
        return self.gpt.lm_head(self.gpt.transformer.ln_f(x))


@torch.inference_mode()
def nanogpt_orig_decode(gpt: nn.Module, prompt_ids: torch.Tensor, gen_len: int) -> torch.Tensor:
    idx = prompt_ids
    toks = []
    for _ in range(gen_len):
        idx_cond = idx if idx.size(1) <= gpt.config.block_size else idx[:, -gpt.config.block_size :]
        logits, _ = gpt(idx_cond)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        toks.append(nxt)
        idx = torch.cat([idx, nxt], dim=1)
    return torch.cat(toks, dim=1)


@torch.inference_mode()
def bench_nanogpt_ascend(
    nanogpt_model_py: str,
    gpt2_dir: str,
    dev: torch.device,
    dtype: torch.dtype,
    prompt_lens: List[int],
    gen_len: int,
) -> Dict[str, Any]:
    from transformers import AutoTokenizer, GPT2LMHeadModel

    print(f"\n=== Benchmarking Ascend-SACT/nanogpt_ascend + GPT-2 124M ({gpt2_dir}) ===", flush=True)
    spec = importlib.util.spec_from_file_location("nanogpt_ascend_model", nanogpt_model_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Load exact GPT-2 124M weights into unmodified Ascend-SACT/nanogpt_ascend GPT
    cfg = mod.GPTConfig(n_layer=12, n_head=12, n_embd=768, vocab_size=50257, block_size=1024, bias=True, dropout=0.0)
    gpt = mod.GPT(cfg)
    hf_gpt2 = GPT2LMHeadModel.from_pretrained(gpt2_dir)
    sd = gpt.state_dict()
    sd_hf = hf_gpt2.state_dict()
    transposed = ["attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight"]
    for k in sd_hf:
        if k.endswith(".attn.masked_bias") or k.endswith(".attn.bias"):
            continue
        if any(k.endswith(w) for w in transposed):
            sd[k].copy_(sd_hf[k].t())
        else:
            sd[k].copy_(sd_hf[k])
    del hf_gpt2
    gpt = gpt.to(dev, dtype=dtype).eval()
    n_params_m = round(sum(p.numel() for p in gpt.parameters()) / 1e6, 2)

    wrapper = NanoGPTWrapper(gpt).eval()
    ex_ids = torch.arange(17, device=dev)[None].repeat(2, 1)
    ex_pos = ex_ids.clone()

    synchronize(dev)
    t0 = time.perf_counter()
    eng = infergen.compile(wrapper, (ex_ids, ex_pos), last=True)
    synchronize(dev)
    fused_eng, fuse_stats = fuse_ascend_engine(eng)
    synchronize(dev)
    t1 = time.perf_counter()

    tok = AutoTokenizer.from_pretrained(gpt2_dir)
    prompt_ids = tok("In a recent systems paper on LLM inference acceleration,", return_tensors="pt").input_ids.to(dev)
    acc_steps = 64

    ref_toks = nanogpt_orig_decode(gpt, prompt_ids, acc_steps)
    runner_acc = StaticKVCacheDecodeRunner(fused_eng, max_len=1024, use_graph=True)
    pre = runner_acc.prefill(prompt_ids)
    first = pre[:, -1].argmax(-1, keepdim=True)
    ig_toks = torch.cat([first, runner_acc.decode_tokens(first, acc_steps - 1)], dim=1)
    match = int((ig_toks == ref_toks).sum().item())

    # Teacher-forced logits max_abs vs original GPT
    tf_diffs = []
    runner_tf = StaticKVCacheDecodeRunner(fused_eng, max_len=1024, use_graph=True)
    p_out = runner_tf.prefill(prompt_ids)
    ref_p, _ = gpt(prompt_ids)
    tf_diffs.append((p_out[:, -1].float() - ref_p[:, -1].float()).abs().max().item())
    cur = prompt_ids
    for step_i in range(15):
        t_in = ref_toks[:, step_i : step_i + 1].contiguous()
        cur = torch.cat([cur, t_in], dim=1)
        ref_s, _ = gpt(cur)
        ig_s = runner_tf.step_one(t_in)
        tf_diffs.append((ig_s[:, -1].float() - ref_s[:, -1].float()).abs().max().item())

    preview = tok.decode(ig_toks[0].tolist())[:120].replace("\n", " ")
    print(
        f"  Params={n_params_m}M | Compile={t1-t0:.2f}s | Graph={runner_acc.backend_name} "
        f"| Match vs orig nanogpt_ascend={match}/{acc_steps} | TF max_abs={max(tf_diffs):.4f}",
        flush=True,
    )
    print(f"  Sample output: {preview!r}", flush=True)

    scaling = []
    for plen in prompt_lens:
        p_ids = torch.randint(10, 10000, (1, plen), device=dev)
        t_orig = measure_median(dev, lambda: nanogpt_orig_decode(gpt, p_ids, gen_len))
        runner = StaticKVCacheDecodeRunner(fused_eng, max_len=1024, use_graph=True)
        _ = runner.prefill(p_ids)
        synchronize(dev)

        def _run_ig():
            pre_l = runner.prefill(p_ids)
            ft = pre_l[:, -1].argmax(-1, keepdim=True)
            return runner.decode_tokens(ft, gen_len - 1)

        t_ig = measure_median(dev, _run_ig)
        row = {
            "prompt_len": plen,
            "gen_len": gen_len,
            "orig_nanogpt_tps": round(gen_len / t_orig, 2),
            "infergen_fused_graph_tps": round(gen_len / t_ig, 2),
            "speedup_vs_orig": round(t_orig / t_ig, 2),
            "graph_backend": runner.backend_name,
        }
        scaling.append(row)
        print(
            f"  P={plen:4d}, G={gen_len}: orig-nanogpt={row['orig_nanogpt_tps']:6.2f} | "
            f"InferGen-Ascend={row['infergen_fused_graph_tps']:6.2f} tok/s ({row['speedup_vs_orig']:.2f}x)",
            flush=True,
        )

    del gpt, wrapper, eng, fused_eng
    empty_cache(dev)
    return {
        "model": "Ascend-SACT/nanogpt_ascend (GPT-2 124M)",
        "num_params_m": n_params_m,
        "compile_sec": round(t1 - t0, 3),
        "fuse_stats": fuse_stats,
        "graph_backend": scaling[-1]["graph_backend"],
        "real_prompt_greedy_match_vs_orig": f"{match}/{acc_steps}",
        "teacher_forced_logits_max_abs": round(max(tf_diffs), 5),
        "sample_output_preview": preview,
        "scaling": scaling,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--qwen3-dir", default="")
    ap.add_argument("--qwen25-dir", default="")
    ap.add_argument("--gpt2-dir", default="")
    ap.add_argument("--nanogpt-py", default="")
    ap.add_argument("--gen-len", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="benchmarks/real_models_out.json")
    args = ap.parse_args()

    if not any([args.qwen3_dir, args.qwen25_dir, (args.gpt2_dir and args.nanogpt_py)]):
        raise SystemExit(
            "Error: specify at least one model path (--qwen3-dir, --qwen25-dir, or --gpt2-dir + --nanogpt-py)."
        )

    torch.manual_seed(args.seed)
    dev = get_device(args.device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    dev_name = str(torch.npu.get_device_name(0)) if dev.type == "npu" else str(dev)
    out: Dict[str, Any] = {"device": f"{dev} ({dev_name})", "dtype": str(dtype), "results": []}

    if args.qwen3_dir:
        out["results"].append(
            bench_hf_checkpoint("Qwen/Qwen3-0.6B", args.qwen3_dir, dev, dtype, [256, 1024, 2048], args.gen_len)
        )
    if args.qwen25_dir:
        out["results"].append(
            bench_hf_checkpoint("Qwen/Qwen2.5-0.5B-Instruct", args.qwen25_dir, dev, dtype, [256, 1024, 2048], args.gen_len)
        )
    if args.gpt2_dir and args.nanogpt_py:
        out["results"].append(
            bench_nanogpt_ascend(args.nanogpt_py, args.gpt2_dir, dev, dtype, [128, 256, 512], args.gen_len)
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved real-model benchmark results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
