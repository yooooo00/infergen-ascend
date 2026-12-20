"""Side-by-side benchmark on Ascend NPU: HF DynamicCache vs InferGen-Ascend vs vLLM-Ascend.

Runs HF + InferGen in one mode (--mode infergen) and vLLM-Ascend in an isolated
process (--mode vllm) so vLLM's HBM reservation never contends with PyTorch.
Both modes use identical deterministic prompt token IDs, greedy decoding
(temperature=0.0, ignore_eos=True), and BF16 on the same Ascend 950DT card.
"""

from __future__ import annotations

import argparse
import inspect
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch import nn


def make_prompt_ids(plen: int, seed: int = 42) -> List[int]:
    g = torch.Generator().manual_seed(seed + plen)
    return torch.randint(100, 10000, (plen,), generator=g).tolist()


def run_infergen_and_hf(model_dir: str, prompt_lens: List[int], gen_len: int, out_path: str) -> None:
    import infergen
    from infergen.ascend import (
        StaticKVCacheDecodeRunner,
        empty_cache,
        fuse_ascend_engine,
        get_device,
        synchronize,
    )
    from transformers import AutoModelForCausalLM

    dev = get_device("npu")
    dtype = torch.bfloat16
    net = AutoModelForCausalLM.from_pretrained(
        model_dir, attn_implementation="sdpa", dtype=dtype, trust_remote_code=True
    ).to(dev).eval()

    class HFTrainForward(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, ids, pos, mask):
            return self.m(ids, position_ids=pos, attention_mask=mask, use_cache=False).logits

    wrapper = HFTrainForward(net).eval()
    ex_ids = torch.arange(17, device=dev)[None].repeat(2, 1)
    ex_pos = ex_ids.clone()
    ex_mask = torch.ones(2, 1, 17, 17, device=dev, dtype=torch.bool).tril()

    synchronize(dev)
    t0 = time.perf_counter()
    eng = infergen.compile(wrapper, (ex_ids, ex_pos, ex_mask), last=True)
    fused_eng, fuse_stats = fuse_ascend_engine(eng)
    synchronize(dev)
    compile_sec = round(time.perf_counter() - t0, 3)

    use_keep = "logits_to_keep" in inspect.signature(net.forward).parameters
    kw = {"logits_to_keep": 1} if use_keep else {}

    @torch.inference_mode()
    def hf_cache_gen(p_ids: torch.Tensor) -> torch.Tensor:
        out = net(p_ids, use_cache=True, **kw)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        toks = [nxt]
        for _ in range(gen_len - 1):
            out = net(nxt, past_key_values=past, use_cache=True, **kw)
            past = out.past_key_values
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            toks.append(nxt)
        return torch.cat(toks, dim=1)

    rows = []
    for plen in prompt_lens:
        ids_list = make_prompt_ids(plen)
        p_ids = torch.tensor([ids_list], dtype=torch.long, device=dev)

        # Measure HF DynamicCache (with logits_to_keep=1)
        _ = hf_cache_gen(p_ids)
        synchronize(dev)
        hf_times = []
        for _ in range(3):
            synchronize(dev)
            ts = time.perf_counter()
            _ = hf_cache_gen(p_ids)
            synchronize(dev)
            hf_times.append(time.perf_counter() - ts)
        t_hf = statistics.median(hf_times)

        # Measure InferGen-Ascend (warmup capture excluded, steady-state prefill+decode)
        runner = StaticKVCacheDecodeRunner(fused_eng, max_len=plen + gen_len + 16, use_graph=True)
        pre = runner.prefill(p_ids)
        ft = pre[:, -1].argmax(-1, keepdim=True)
        _ = runner.decode_tokens(ft, gen_len - 1)
        synchronize(dev)

        ig_times = []
        for _ in range(3):
            synchronize(dev)
            ts = time.perf_counter()
            pre = runner.prefill(p_ids)
            ft = pre[:, -1].argmax(-1, keepdim=True)
            _ = runner.decode_tokens(ft, gen_len - 1)
            synchronize(dev)
            ig_times.append(time.perf_counter() - ts)
        t_ig = statistics.median(ig_times)

        row = {
            "prompt_len": plen,
            "gen_len": gen_len,
            "hf_dynamic_cache_tps": round(gen_len / t_hf, 2),
            "infergen_ascend_tps": round(gen_len / t_ig, 2),
            "graph_backend": runner.backend_name,
        }
        rows.append(row)
        print(
            f"[InferGen/HF] P={plen:4d}, G={gen_len}: HF-Cache={row['hf_dynamic_cache_tps']:6.2f} | "
            f"InferGen-Ascend={row['infergen_ascend_tps']:6.2f} tok/s ({runner.backend_name})",
            flush=True,
        )

    del net, wrapper, eng, fused_eng
    empty_cache(dev)
    res = {
        "compile_sec": compile_sec,
        "fuse_stats": fuse_stats,
        "rows": rows,
    }
    Path(out_path).write_text(json.dumps(res, indent=2), encoding="utf-8")


def run_vllm_ascend(model_dir: str, prompt_lens: List[int], gen_len: int, out_path: str) -> None:
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    t0 = time.perf_counter()
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_model_len=max(prompt_lens) + gen_len + 128,
        gpu_memory_utilization=0.85,
        trust_remote_code=True,
        enforce_eager=False,
    )
    init_sec = round(time.perf_counter() - t0, 2)
    sp = SamplingParams(temperature=0.0, max_tokens=gen_len, ignore_eos=True)

    rows = []
    for plen in prompt_lens:
        ids_list = make_prompt_ids(plen)
        prompt = TokensPrompt(prompt_token_ids=ids_list)

        # Warmup
        _ = llm.generate([prompt], sp, use_tqdm=False)

        times = []
        for _ in range(3):
            ts = time.perf_counter()
            outs = llm.generate([prompt], sp, use_tqdm=False)
            times.append(time.perf_counter() - ts)
        t_vllm = statistics.median(times)
        n_tok = len(outs[0].outputs[0].token_ids)
        row = {
            "prompt_len": plen,
            "gen_len": n_tok,
            "vllm_ascend_tps": round(n_tok / t_vllm, 2),
        }
        rows.append(row)
        print(
            f"[vLLM-Ascend] P={plen:4d}, G={n_tok}: vLLM-Ascend={row['vllm_ascend_tps']:6.2f} tok/s",
            flush=True,
        )

    res = {
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "vllm_init_sec": init_sec,
        "rows": rows,
    }
    Path(out_path).write_text(json.dumps(res, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["infergen", "vllm"])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--prompt-lens", default="256,1024")
    ap.add_argument("--gen-len", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    plens = [int(x) for x in args.prompt_lens.split(",") if x.strip()]
    if args.mode == "infergen":
        run_infergen_and_hf(args.model_dir, plens, args.gen_len, args.out)
    else:
        run_vllm_ascend(args.model_dir, plens, args.gen_len, args.out)


if __name__ == "__main__":
    main()
