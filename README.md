<h1 align="center">InferGen-Ascend</h1>
<p align="center"><strong>Huawei Ascend NPU (Atlas A2 / A3 / A5)</strong> adaptation of InferGen — turn cache-free PyTorch models into fast incremental decoding without hand-writing KV cache</p>
<p align="center">
  <a href="https://arxiv.org/abs/2612.18018">Paper (arXiv:2612.18018)</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="./README_UPSTREAM.md">Upstream CUDA/H20 Notes</a>
</p>

**InferGen-Ascend** adapts the automatic incremental compilation ideas of [InferGen (arXiv:2612.18018)](https://arxiv.org/abs/2612.18018) (built on [Micdiane/infergen-repro](https://github.com/Micdiane/infergen-repro)) to **Huawei Ascend NPUs**. Given a plain, cache-free PyTorch `forward()` pass, it automatically:

1. **Derives incremental states** (KV cache, sliding conv windows, linear-attention summaries, and step-invariant cross-attention K/V for Encoder-Decoder models);
2. **Applies Ascend FX fusions** (packs parallel linear projections sharing the same input and lowers explicit-`eps` RMSNorm to `torch_npu.npu_rms_norm`);
3. **Captures static `T=1` decode graphs** using in-place state buffers with automatic 4-tier fallback (`npu-graph` → `npugraph-ex` → `torchair-aclgraph` → `static-eager`).

## Key Ascend Engineering Features

- **Decoupled Meta Export**: Runs `torch.export` on `meta` tensors and rebinds live NPU parameters (preserving tied weights) without weight copies, avoiding dynamic-shape specialization issues on `torch_npu`.
- **Encoder-Decoder Cross-Attention Hoisting**: Extracts step-invariant conditioning inputs (e.g., `enc_out`) into a standalone `cond_gm` subgraph computed once during prefill.
- **Ascend FX Fusions (`infergen/ascend.py`)**: Merges Q/K/V, SwiGLU gate/up, and cross-attention K/V projections sharing an input, and lowers RMSNorm to `torch_npu.npu_rms_norm`.
- **NPUGraph-Safe Static Decode**: Uses preallocated static state buffers with in-place `scatter_` and BF16/FP16-safe `-1e4` additive masks (avoiding sub-stream graph capture errors on Ascend 950DT).
- **Ascend-Native Core Path**: The Ascend compilation and execution path (`infergen/__init__.py`, `infergen/ascend.py`, `infergen/runtime.py`) requires no CUDA or FlashAttention and auto-selects `npu -> cuda -> cpu`.

## Hardware Compatibility

Requires **PyTorch / `torch_npu >= 2.5`** (for `torch.export.Dim.AUTO`).

| Platform | Chip | Recommended Stack | Container Devices | Graph Capture Chain | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Atlas A2** | Ascend 910B | CANN `8.0.RC3 ~ 8.5.x`, `torch_npu >= 2.5` | `/dev/devmm_svm` + `/dev/davinci*` | `npu-graph` → `npugraph-ex` → `torchair-aclgraph` → `static-eager` | Code-compatible (not yet hardware-tested) |
| **Atlas A3** | Ascend 910C | CANN `8.0.RC3 ~ 8.5.x`, `torch_npu >= 2.5` | `/dev/devmm_svm` + `/dev/davinci*` | `npu-graph` → `npugraph-ex` → `torchair-aclgraph` → `static-eager` | Code-compatible (not yet hardware-tested) |
| **Atlas A5** | Ascend 950DT | CANN `9.2.0`, `torch_npu 2.10` | `/dev/ummu*` + `/dev/uburma*` + `/dev/davinci*` | Native `npu-graph` | **Verified on hardware** |

## Benchmarks

![InferGen-Ascend Ascend 950DT Benchmarks](./assets/ascend950_benchmark.png)

Measured on a single **Ascend 950DT** card (`CANN 9.2.0`, `torch_npu 2.10.0.post7`, `BF16`). Compiler numerical equivalence on small FP32 test models is verified in `tests/test_ascend_adaptation.py` (`atol=1e-4`, observed `max_abs <= 1e-6`) and `tests/rules.py` (`max_abs <= 1.5e-6`).

### 1. Side-by-Side Comparison with `vLLM-Ascend` (Real Pretrained Weights)

Isolated single-card **Ascend 950DT** runs (`vLLM-Ascend v0.30.0.post2-a5` with ACL Graph replay vs. `InferGen-Ascend` pure PyTorch + `NPUGraph` vs. HF `DynamicCache` with `logits_to_keep=1`, `B=1, G=64, BF16`; full JSON in [benchmarks/ascend950_vs_vllm.json](./benchmarks/ascend950_vs_vllm.json)):

| Pretrained Model | Context | HF `DynamicCache` | **InferGen-Ascend** | **vLLM-Ascend** | % of vLLM-Ascend | Speedup vs. HF Cache |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen/Qwen3-0.6B** | `P=256` | 52.35 tok/s | **253.05 tok/s** (compile `8.8s`) | 248.49 tok/s (init `58.8s`) | **101.8%** | **4.83×** |
| **Qwen/Qwen3-0.6B** | `P=1024` | 52.83 tok/s | **221.38 tok/s** | 265.40 tok/s | **83.4%** | **4.19×** |
| **Qwen/Qwen3-4B** | `P=256` | 40.89 tok/s | **115.68 tok/s** (compile `11.3s`) | 176.83 tok/s (init `40.7s`) | **65.4%** | **2.83×** |
| **Qwen/Qwen3-4B** | `P=1024` | 40.67 tok/s | **94.64 tok/s** | 169.38 tok/s | **55.9%** | **2.33×** |

### 2. Real Non-Standard Open-Source Models (`LFM2` Hybrid & `Whisper-small`)

Measured on single-card **Ascend 950DT** (`CANN 9.2.0`, `torch_npu 2.10.0.post7`, `transformers 5.14.1`, `vLLM-Ascend v0.30.0.post2-a5`, `BF16`, `B=1, G=64`; full JSON in [benchmarks/ascend950_real_nonstd.json](./benchmarks/ascend950_real_nonstd.json)):

| Real Pretrained Model | Architecture | Compile | Baseline (tok/s) | **InferGen-Ascend** | Speedup | Highlights |
| :--- | :--- | :---: | :--- | ---: | :--- | :--- |
| **LiquidAI/LFM2-350M** (`354M`) | Short-Conv + GQA Hybrid | `4.2s` | HF hybrid cache: 120.8 / 134.0<br>`vLLM-Ascend` (eager\*): 76.7 / 67.3 | **653.9 / 619.3 tok/s** | **8.5×–9.2×** vs. vLLM<br>**4.6×–5.4×** vs. HF | Auto-derived `10` conv windows + `12` KV slots (`P=256 / 1024`) |
| **LiquidAI/LFM2.5-1.2B-Instruct** (`1.17B`) | Short-Conv + GQA Hybrid | `4.1s` | HF hybrid cache: 133.8 / 135.7<br>`vLLM-Ascend` (eager\*): 81.2 / 81.8 | **454.0 / 418.1 tok/s** | **5.1×–5.6×** vs. vLLM<br>**3.1×–3.4×** vs. HF | Auto-derived `10` conv windows + `12` KV slots (`P=256 / 1024`) |
| **openai/whisper-small** (`242M`) | Encoder-Decoder ASR | `3.9s` | HF `EncoderDecoderCache`: 181.4 (`Enc=1500`) | **541.7 tok/s** | **2.99×** vs. HF | Auto-hoisted `24` cross-attn KV slots; **64/64 exact token match** |

> \* On Ascend 950DT with `vLLM-Ascend v0.30.0.post2-a5`, graph capture init failed for LFM2 (`LocalScalarDenseNpu 107027`), so `vLLM-Ascend` ran with `enforce_eager=True`. On cache-free `Ascend-SACT/nanogpt_ascend` (GPT-2 124M), direct `torch.compile` (`inductor`/`npugraph_ex`) hits Dynamo's `recompile_limit (8)` (`252–304 tok/s`), while `InferGen-Ascend` reaches `883–894 tok/s` (**2.9×–3.4×**, [ascend950_torch_compile_probe.json](./benchmarks/ascend950_torch_compile_probe.json)).

### 3. Additional Real Pretrained Checkpoints & Upstream Baselines

Using official pretrained weights (`transformers 5.2.0`, `BF16`, `B=1`, random token prompts for throughput including prefill and excluding initial graph capture; full JSON in [benchmarks/ascend950_real_models.json](./benchmarks/ascend950_real_models.json)), comparing against unmodified HuggingFace `DynamicCache` (`use_cache=True`), HF recompute (`use_cache=False`), and unmodified [Ascend-SACT/nanogpt_ascend](https://gitcode.com/Ascend-SACT/nanogpt_ascend):

| Pretrained Model | Workload | Compile | Upstream Baseline (tok/s) | InferGen-Ascend (tok/s) | Speedup vs. Baseline | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen/Qwen3-0.6B** (`0.6B`\* ) | `P=256, G=64` | `8.16s` | 53.13 (HF `DynamicCache`) | **272.57** | **5.13×** | `64/64` greedy positions match HF cache (`5.17×` vs. recompute) |
| **Qwen/Qwen3-0.6B** (`0.6B`\* ) | `P=2048, G=64` | — | 39.97 (HF `DynamicCache`) | **180.32** | **4.51×** | `13.37×` vs. HF recompute (`13.48 tok/s`); `56` packed linears |
| **Qwen/Qwen2.5-0.5B-Instruct** (`494M`) | `P=256, G=64` | `6.04s` | 19.87 (HF `DynamicCache`) | **303.28** | **15.27×** | `16.95×` vs. HF recompute (`17.89 tok/s`); `48` packed linears |
| **Qwen/Qwen2.5-0.5B-Instruct** (`494M`) | `P=2048, G=64` | — | 19.11 (HF `DynamicCache`) | **247.19** | **12.93×** | `13.25×` vs. HF recompute (`18.66 tok/s`); `49` fused RMSNorms |
| **Ascend-SACT/nanogpt_ascend** (`GPT-2 124M`) | `P=256, G=64` | `1.61s` | 86.96 (orig `model.py`) | **844.22** | **9.71×** | Unmodified `Ascend-SACT` code + tied weights; `P=512`: **852.94 tok/s (9.55×)** |

> \* `Qwen/Qwen3-0.6B` is officially 596M with tied embeddings; when loaded under `transformers 5.2.0` in this run, `lm_head.weight` and `embed_tokens.weight` were materialized separately (`751.63M` summed parameters in JSON).
> **BF16 accuracy note**: On a single real prompt (64 greedy steps), `Qwen3-0.6B`, `Qwen2.5-0.5B-Instruct`, and `GPT-2 124M` matched their baselines at `64/64`, `17/64`, and `9/64` token positions respectively, with 16-step teacher-forced logits `max_abs` of `0.281`, `0.344`, and `1.0`. The divergence causes for the latter two under BF16 remain to be analyzed with multi-prompt and FP32 comparisons. Note also that the recorded HF baseline runs computed full-sequence logits whereas InferGen used `last=True`; `benchmarks/bench_real_models.py` now enables `logits_to_keep=1` for HF baselines on future runs.

### 4. Custom & Long-Tail Architectures (Synthetic Configs)

Synthetic weights (`transformers 5.13.0`, `BF16`, full JSON in [benchmarks/ascend950_comprehensive.json](./benchmarks/ascend950_comprehensive.json)) validating architectures that lack native serving-engine support:

| Model (Synthetic Config) | Architecture | Workload | Baseline (tok/s) | InferGen-Ascend (tok/s) | Speedup | Highlight |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **FireRedAED-style Decoder (218M)** | Encoder-Decoder (decoder-only) | `Enc=500, G=256` | 65.79 (handwritten Eager KV) | **528.09** | **8.03×** | `12.59×` vs recompute (`41.94 tok/s`); cross-attn K/V hoisted |
| **LinearHybrid-Small** | Conv1d + LinearAttn + FullAttn | `P=512, G=128` | 77.91 (recompute) | **1572.60** | **20.18×** | Constant `18 KB` conv window & `384 KB` linear state |
| **Gemma3n-SharedKV** | Cross-layer KV sharing | `P=512, G=128` | 45.49 (recompute) | **734.20** | **16.14×** | Deduplicates KV (50% lower theoretical KV buffer on this config) |
| **Ouro-Looped** | 6 layers × 4 loops (24 eff.) | `P=512, G=128` | 27.09 (recompute) | **459.41** | **16.96×** | Auto-derived `48` history slots |

### Why Graph Capture & Fusion Matter on Ascend (`CosyQwen-0.5B`-style synthetic `387M`, `P=512, G=128`)

| Batch | Full Recompute | Eager Incremental | + FX Fusion (Eager) | Static Buffer (Eager) | + `NPUGraph` (Unfused) | **FX Fusion + `NPUGraph`** | Total Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=1` | 28.00 | 27.05 | 44.46 | 29.60 | 313.04 | **403.39 tok/s** | **14.41×** |
| `B=8` | 212.22 | 209.22 | 306.75 | 212.44 | 1717.61 | **1956.34 tok/s** | **9.22×** |

- **Shared-Prefix Cache Hit** (8 concurrent requests sharing a `2048`-token cached prefix, batched `64`-token suffix prefill): `0.1148s` → `0.0486s` (**2.36×** speedup).

> **Takeaway**: On high-throughput NPUs, small-model Eager KV-cache decoding is bound by host dispatch latency. Combining automatic incremental lowering with FX fusion and `NPUGraph` capture is what unlocks `6× ~ 20×` speedups.

## Quick Start

### 0. Install Dependencies

Install `torch` / `torch_npu` (>= 2.5) matching your Ascend CANN stack, then:

```bash
pip install -r requirements.txt
```

### 1. Minimal Integration Template

```python
import torch
import infergen
from infergen.ascend import StaticKVCacheDecodeRunner, fuse_ascend_engine, get_device

device = get_device("auto")  # npu -> cuda -> cpu
model = your_cache_free_model.to(device, dtype=torch.bfloat16).eval()

# Use batch >= 2 in example inputs so torch.export keeps batch size dynamic.
ex_ids = torch.arange(17, device=device)[None].repeat(2, 1)

# 1) Compile cache-free forward into incremental step graph
engine = infergen.compile(model, (ex_ids,), last=True)

# 2) Apply Ascend FX fusions (parallel linear packing + npu_rms_norm)
fused_engine, stats = fuse_ascend_engine(engine)

# 3) Run prefill + static graph-captured decode (64 total generated tokens)
runner = StaticKVCacheDecodeRunner(fused_engine, max_len=2048, use_graph=True)
prompt_ids = torch.randint(0, 1000, (1, 128), device=device)
first_tok = runner.prefill(prompt_ids)[:, -1].argmax(-1, keepdim=True)
generated = torch.cat([first_tok, runner.decode_tokens(first_tok, num_steps=63)], dim=1)
print("graph backend:", runner.backend_name, "shape:", generated.shape)
```

For Encoder-Decoder models, pass conditioning tensors after token inputs with all non-batch dimensions distinct from the example target length (`enc_len != tgt_len`), e.g. `infergen.compile(decoder, (tgt_ids, enc_out), last=True)`. Note that cross-attention hoisting currently assumes unmasked cross-attention (no explicit padding mask), and `last=True` applies last-token projection when the output node is `aten.linear`.

### 2. One-Command Container Run (Atlas A2 / A3 / A5)

`scripts/run_ascend_container.sh` auto-detects `docker` / `nerdctl` and mounts the appropriate Ascend devices for A2/A3 or A5:

```bash
# Run unit tests
IMAGE="your-ascend-pytorch-image" NPU_ID=0 MODE=test bash scripts/run_ascend_container.sh

# Run unit tests + full benchmark suite (requires transformers for HF benchmarks)
IMAGE="your-ascend-pytorch-image" NPU_ID=0 MODE=all bash scripts/run_ascend_container.sh
```

### 3. Local Verification (CPU / CUDA / NPU)

```bash
PYTHONPATH=. python tests/rules.py
PYTHONPATH=. python tests/states.py
PYTHONPATH=. python tests/test_ascend_adaptation.py
```

## Scope & Limitations

- **Supported**: Autoregressive models with causal prefix stability (Decoder-only LLMs, Encoder-Decoder ASR/TTS/VLM decoders without explicit cross-attention padding masks, short-conv / linear-attention hybrids, looped or KV-sharing Transformers).
- **Not Applicable**: Bidirectional diffusion transformers (e.g., image/video DiT) or non-autoregressive encoders.
- **Current Scope**: `StaticKVCacheDecodeRunner` supports `history` (full length), `window`, `carry`, `summary`, and `invariant` slots on a single device; `latent` slots, multi-card TP, and paged sliding-window serving are outside this prototype's scope.

## Repository Layout

```text
infergen/
  __init__.py          # Decoupled meta export, invariant hoisting, incremental lowering
  ascend.py            # Ascend device/gen detection, FX fusions, StaticKVCacheDecodeRunner
  runtime.py           # Functional incremental operators & prefix-reusing Engine
tests/
  test_ascend_adaptation.py  # Ascend fusion, hoisting, edge-case, and graph runner tests
  rules.py, states.py        # Core incremental compiler & state management tests
benchmarks/
  bench_vs_vllm_ascend.py        # Side-by-side benchmark vs. vLLM-Ascend & HF DynamicCache
  bench_real_models.py           # Real pretrained checkpoint benchmark (HF DynamicCache & nanogpt_ascend)
  bench_ascend_comprehensive.py  # Custom/long-tail, ablation, and prefix-reuse suite
  bench_small_models.py          # Lightweight small-model benchmark
scripts/
  run_ascend_container.sh        # Cross-generation (A2/A3/A5) container launcher
benchmark.py                     # Upstream local-checkpoint & vLLM benchmark script
```

## Credits & License Notice

- Paper: *No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference* ([arXiv:2612.18018](https://arxiv.org/abs/2612.18018)).
- Upstream baseline: [Micdiane/infergen-repro](https://github.com/Micdiane/infergen-repro) (original NVIDIA H20 benchmarks archived in [README_UPSTREAM.md](./README_UPSTREAM.md)).
- **License**: This is a public source repository; upstream `Micdiane/infergen-repro` does not currently include a `LICENSE` file, so redistribution/reuse licensing terms remain pending upstream clarification.
