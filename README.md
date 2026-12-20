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

Measured on a single **Ascend 950DT** card (`CANN 9.2.0`, `torch_npu 2.10.0.post7`, `transformers 5.13.0`, `BF16`). All benchmarks below use **synthetic configurations and randomly initialized weights** to measure throughput; numerical equivalence of the compiler and static runner is verified in FP32 unit tests (`tests/test_ascend_adaptation.py`, `atol=1e-4`, observed `max_abs <= 1e-6`). Full raw JSON output is in [benchmarks/ascend950_comprehensive.json](./benchmarks/ascend950_comprehensive.json).

### Throughput on Standard & Custom Architectures

| Model (Synthetic Config) | Architecture | Workload | Baseline (tok/s) | InferGen-Ascend (tok/s) | Speedup | Highlight |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **Qwen3-style (418M)** | Unmodified HF `Qwen3ForCausalLM` | `P=256, G=64` | 49.53 (recompute) | **292.92** | **5.91×** | `7.99s` compile, zero model edits |
| **Qwen3-style (418M)** | Unmodified HF `Qwen3ForCausalLM` | `P=2048, G=64` | 12.36 (recompute) | **208.51** | **16.88×** | `56` packed linears, `113` fused RMSNorms |
| **Qwen2-style (415M)** | Unmodified HF `Qwen2ForCausalLM` | `P=2048, G=64` | 18.55 (recompute) | **252.35** | **13.61×** | `5.99s` compile, `48` packed linears |
| **FireRedAED-style Decoder (218M)** | Encoder-Decoder (decoder-only) | `Enc=500, G=256` | 65.79 (handwritten Eager KV) | **528.09** | **8.03×** | `12.59×` vs recompute (`41.94 tok/s`); cross-attn K/V hoisted |
| **LinearHybrid-Small** | Conv1d + LinearAttn + FullAttn | `P=512, G=128` | 77.91 (recompute) | **1572.60** | **20.18×** | Constant `18 KB` conv window & `384 KB` linear state |
| **Gemma3n-SharedKV** | Cross-layer KV sharing | `P=512, G=128` | 45.49 (recompute) | **734.20** | **16.14×** | Deduplicates KV (50% lower theoretical KV buffer on this config) |
| **Ouro-Looped** | 6 layers × 4 loops (24 eff.) | `P=512, G=128` | 27.09 (recompute) | **459.41** | **16.96×** | Auto-derived `48` history slots |

### Why Graph Capture & Fusion Matter on Ascend (`CosyQwen-0.5B`, `P=512, G=128`)

| Batch | Full Recompute | Eager Incremental | + FX Fusion (Eager) | + `NPUGraph` (Unfused) | **FX Fusion + `NPUGraph`** | Total Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=1` | 28.00 | 27.05 | 44.46 | 313.04 | **403.39 tok/s** | **14.41×** |
| `B=8` | 212.22 | 209.22 | 306.75 | 1717.61 | **1956.34 tok/s** | **9.22×** |

- **Shared-Prefix Cache Hit** (8 concurrent requests sharing a `2048`-token cached prefix, batched `64`-token suffix prefill): `0.1148s` → `0.0486s` (**2.36×** speedup).

> **Takeaway**: On high-throughput NPUs, small-model Eager KV-cache decoding is bound by host dispatch latency. Combining automatic incremental lowering with FX fusion and `NPUGraph` capture is what unlocks `6× ~ 20×` speedups.

## Quick Start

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
  bench_ascend_comprehensive.py  # Full benchmark suite (HF, long-tail, ablation, prefix reuse)
  bench_small_models.py          # Lightweight small-model benchmark
scripts/
  run_ascend_container.sh        # Cross-generation (A2/A3/A5) container launcher
benchmark.py                     # Upstream local-checkpoint & vLLM benchmark script
```

## Credits & License Notice

- Paper: *No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference* ([arXiv:2612.18018](https://arxiv.org/abs/2612.18018)).
- Upstream baseline: [Micdiane/infergen-repro](https://github.com/Micdiane/infergen-repro) (original NVIDIA H20 benchmarks archived in [README_UPSTREAM.md](./README_UPSTREAM.md)).
- **License**: This is a public source repository; upstream `Micdiane/infergen-repro` does not currently include a `LICENSE` file, so redistribution/reuse licensing terms remain pending upstream clarification.
