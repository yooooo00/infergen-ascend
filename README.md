<h1 align="center">InferGen-Ascend</h1>
<p align="center"><strong>Huawei Ascend NPU (Atlas A2 / A3 / A5)</strong> adaptation of InferGen — turning cache-free PyTorch models into fast incremental decoding with zero hand-written KV cache</p>
<p align="center">
  <a href="https://arxiv.org/abs/2612.18018">Paper (arXiv:2612.18018)</a> ·
  <a href="./README_ASCEND.md">Ascend Design Notes</a> ·
  <a href="./README_UPSTREAM.md">Upstream CUDA/H20 README</a> ·
  <a href="#benchmarks">Ascend 950DT Benchmarks</a> ·
  <a href="#quick-start">Quick Start</a>
</p>

An Ascend NPU adaptation built on top of the ideas from [InferGen (arXiv:2612.18018)](https://arxiv.org/abs/2612.18018) and the community reproduction [Micdiane/infergen-repro](https://github.com/Micdiane/infergen-repro). It automatically derives incremental KV, sliding-window, convolutional, linear-attention, and hoisted cross-attention states from a plain cache-free PyTorch forward pass, applies Ascend FX fusions (`pack_parallel_linears` + `torch_npu.npu_rms_norm`), and captures zero-allocation `T=1` decode graphs via `NPUGraph` / `npugraph_ex` / `TorchAir`.

> **Chinese Documentation**: Detailed Ascend adaptation notes are available in [README_ASCEND.md](./README_ASCEND.md).

## Key Ascend Adaptation Highlights

- **Decoupled Meta Export**: Performs `torch.export` on `meta` tensors and rebinds live NPU parameters/buffers without copying weights, bypassing silent dynamic-dimension specialization observed on `torch_npu 2.10`.
- **Encoder-Decoder Cross-Attention Hoisting**: Detects step-invariant conditioning inputs (e.g., `enc_out` in `FireRedASR-AED`), extracts them into a standalone `cond_gm` subgraph, and caches them as `("invariant", ...)` slots.
- **Ascend FX Fusions (`infergen/ascend.py`)**: Automatically packs parallel `aten.linear` projections sharing the same input (Q/K/V, gate/up, hoisted cross-attention K/V) and replaces RMSNorm subgraphs with `torch_npu.npu_rms_norm`.
- **4-Tier Static Graph Capture**: `StaticKVCacheDecodeRunner` uses preallocated static buffers, inplace `scatter_`, and BF16/FP16-safe `-1e4` additive float masks (avoiding `Ascend 950DT` `EE1017` sub-stream capture failures) with automatic fallback: `npu-graph` → `npugraph-ex` → `torchair-aclgraph` → `static-eager`.
- **No Hardcoded CUDA / FlashAttention**: Gracefully falls back when `flash_attn_interface` is absent and auto-selects `npu -> cuda -> cpu`.

## Hardware Compatibility Matrix

| Platform | Chip | Recommended Stack | Container Devices | Fallback Chain | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Atlas A2** | Ascend 910B | CANN `8.0.RC3 ~ 8.5.x`, `torch / torch_npu >= 2.5` | `/dev/devmm_svm` + `/dev/davinci*` | `npu-graph` → `npugraph-ex` → `torchair-aclgraph` → `static-eager` | Code-level compatible (ready for hardware run via script) |
| **Atlas A3** | Ascend 910C | CANN `8.0.RC3 ~ 8.5.x`, `torch / torch_npu >= 2.5` | `/dev/devmm_svm` + `/dev/davinci*` | `npu-graph` → `npugraph-ex` → `torchair-aclgraph` → `static-eager` | Code-level compatible (ready for hardware run via script) |
| **Atlas A5** | Ascend 950DT | CANN `9.2.0`, `torch / torch_npu 2.10.0.post7` | `/dev/ummu*` + `/dev/uburma*` + `/dev/davinci*` | Native `npu-graph` (also probes `npugraph_ex`) | **Verified end-to-end on real hardware** |

> `torch.export.Dim.AUTO` requires **PyTorch / `torch_npu >= 2.5`**.

## Benchmarks

All numbers below were measured on a single **Ascend 950DT (`Ascend950DT_9592`)** card (`CANN 9.2.0`, `torch_npu 2.10.0.post7`, `transformers 5.13.0`, `BF16`, synthetic inputs). Full JSON output is recorded in [benchmarks/ascend950_comprehensive.json](./benchmarks/ascend950_comprehensive.json).

### 1. Unmodified HuggingFace Models & Long-Tail Architectures

| Model | Type | Setting | Baseline (tok/s) | InferGen-Ascend `npu-graph` (tok/s) | Speedup | Notes |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **HF-Qwen3-0.6B** (`417.92M`) | Unmodified HF `transformers` | `P=256, G=64` | 49.53 (recomp) | **292.92** | **5.91×** | Compile `7.99s`; **16/16 exact token match** |
| **HF-Qwen3-0.6B** (`417.92M`) | Unmodified HF `transformers` | `P=2048, G=64` | 12.36 (recomp) | **208.51** | **16.88×** | `56` packed linears, `113` fused RMSNorms |
| **HF-Qwen3-0.6B** (`417.92M`) | Unmodified HF `transformers` | `P=4096, G=64` | 11.85 (recomp) | **164.89** | **13.91×** | Native `npu-graph` capture `0.545s` |
| **HF-Qwen2-0.5B** (`415.24M`) | Unmodified HF `transformers` | `P=256, G=64` | 19.50 (recomp) | **303.25** | **15.55×** | Compile `5.994s`; `3/16` match with random BF16 weights\* |
| **HF-Qwen2-0.5B** (`415.24M`) | Unmodified HF `transformers` | `P=2048, G=64` | 18.55 (recomp) | **252.35** | **13.61×** | `48` packed linears, `49` fused RMSNorms |
| **FireRedAED-1.1B** | Encoder-Decoder (ASR) | `Enc=500, G=256` | 41.94 (recomp) / 65.79 (handwritten) | **528.09** | **12.59× / 8.03×** | `24` history + `24` invariant slots hoisted |
| **LinearHybrid-Small** | Conv1d + LinearAttn + FullAttn | `P=512, G=128` | 77.91 (recomp) | **1572.60** | **20.18×** | `window` constant **`18.0 KB`**, `summary` constant **`384.0 KB`** |
| **Gemma3n-SharedKV-Small** | Cross-layer KV sharing | `P=512, G=128` | 45.49 (recomp) | **734.20** | **16.14×** | Derived `16` vs `32` slots (**50% KV HBM saved**) |
| **Ouro-Looped-Small** | 6 physical × 4 looped = 24 layers | `P=512, G=128` | 27.09 (recomp) | **459.41** | **16.96×** | `48` history slots automatically derived |

\* Untrained random BF16 weights in `HF-Qwen2-0.5B` exhibit near-tie argmax flips under small numerical rounding differences; `HF-Qwen3-0.6B` matched `16/16` greedy tokens strictly.

### 2. 6-Stage Ablation (`CosyQwen-0.5B`, `P=512, G=128`) & Prefix Reuse

| Batch | S0 Recompute | S1 IG-Eager | S2 IG+FX Eager | S3 Static-Eager | S4 Unfused `npu-graph` | **S5 Fused+`npu-graph`** | S5 vs S0 | Fusion Gain (S5 vs S4) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=1` | 28.00 | 27.05 | 44.46 | 29.60 | 313.04 | **403.39 tok/s** | **14.41×** | **+29%** |
| `B=8` | 212.22 | 209.22 | 306.75 | 212.44 | 1717.61 | **1956.34 tok/s** | **9.22×** | **+14%** |

- `torch.compile(backend="npugraph_ex")` probe on `B=1`: `353.53 tok/s` (custom static `npu-graph` is `+14.1%` faster).
- **Shared-Prefix Reuse** (`CosyQwen-0.5B`, 8 concurrent requests, `P=2048, G=64`): `0.1148s` → `0.0486s` (**2.36×** speedup).

> **Key takeaway on Ascend NPU**: Small-model eager KV-cache decoding is heavily bound by host dispatch latency (`0.83× ~ 0.97×` vs recompute on `Ascend 950DT`). Unlocking `5× ~ 20×` speedups requires combining automatic incremental synthesis + Ascend FX fusion + static `NPUGraph` capture.

## Quick Start

### 1. Minimal Python Integration (Cache-Free Model → Fast Decode)

```python
import torch
import infergen
from infergen.ascend import StaticKVCacheDecodeRunner, fuse_ascend_engine, get_device

device = get_device("auto")  # npu -> cuda -> cpu
model = your_cache_free_model.to(device, dtype=torch.bfloat16).eval()

# IMPORTANT: use batch >= 2 in example inputs so torch.export keeps B dynamic.
ex_ids = torch.arange(17, device=device)[None].repeat(2, 1)

# 1) Export on meta (zero NPU dynamic-shape specialization) & derive incremental states
engine = infergen.compile(model, (ex_ids,), last=True)

# 2) Pack parallel linears & fuse npu_rms_norm
fused_engine, stats = fuse_ascend_engine(engine)

# 3) Preallocate static buffers & auto-capture NPUGraph / npugraph_ex / TorchAir
runner = StaticKVCacheDecodeRunner(fused_engine, max_len=2048, use_graph=True)

prompt_ids = torch.randint(0, 1000, (1, 128), device=device)
prefill_logits = runner.prefill(prompt_ids)
first_tok = prefill_logits[:, -1].argmax(-1, keepdim=True)
generated = runner.decode_tokens(first_tok, num_steps=64)
```

For Encoder-Decoder models, pass conditioning tensors **after** token arguments and ensure example conditioning length differs from target length (`enc_len != tgt_len`), e.g. `infergen.compile(model, (tgt_ids, enc_out), last=True)`.

### 2. One-Command Container Run (Atlas A2 / A3 / A5)

`scripts/run_ascend_container.sh` auto-detects `docker` / `nerdctl` and mounts `/dev/devmm_svm` (A2/A3) or `/dev/ummu*` + `/dev/uburma*` (A5):

```bash
# Run unit tests + comprehensive benchmark
IMAGE=<your-ascend-pytorch-image> NPU_ID=0 MODE=all bash scripts/run_ascend_container.sh

# Run unit tests only
IMAGE=<your-ascend-pytorch-image> NPU_ID=0 MODE=test bash scripts/run_ascend_container.sh
```

### 3. Local Unit Tests & Synthetic Benchmarks

```bash
PYTHONPATH=. python tests/rules.py
PYTHONPATH=. python tests/states.py
PYTHONPATH=. python tests/test_ascend_adaptation.py
PYTHONPATH=. python benchmarks/bench_small_models.py --preset local --device auto
```

## Project Layout

- `infergen/ascend.py`: Ascend device abstraction, generation detection, `rms_norm` / `sdpa_compat`, FX fusion passes, and `StaticKVCacheDecodeRunner`.
- `infergen/__init__.py`: Decoupled `meta` export, Encoder-Decoder invariant subgraph hoisting, and incremental lowering rules.
- `infergen/runtime.py`: Functional state updates (`history`, `attend`, `cross_attend`, `scan`, `conv`, `contraction`) and `Engine` with prefix reuse.
- `tests/test_ascend_adaptation.py`: Ascend FX fusion, invariant hoisting, static runner, and graph fallback unit tests.
- `benchmarks/bench_ascend_comprehensive.py`: Full suite for Experiments A–D.
- `scripts/run_ascend_container.sh`: Cross-generation Ascend container launcher.

## Credits & License Notice

- Paper: *No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference* ([arXiv:2612.18018](https://arxiv.org/abs/2612.18018)).
- Upstream reproduction baseline: [Micdiane/infergen-repro](https://github.com/Micdiane/infergen-repro) (CUDA / NVIDIA H20 benchmarks archived in [README_UPSTREAM.md](./README_UPSTREAM.md)).
- **License status**: As of publication, upstream `Micdiane/infergen-repro` does not include a `LICENSE` file. This repository tracks upstream licensing status and will update its license terms accordingly once upstream clarifies them.
