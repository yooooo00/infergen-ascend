<h1 align="center">InferGen Reproduction</h1>
<p align="center">From a cache-free PyTorch forward pass to incremental decoding<br><strong>9 models · NVIDIA H20 · Single-GPU and TP8 benchmarks</strong></p>
<p align="center"><a href="https://arxiv.org/abs/2612.18018">Paper</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#stage-by-stage">Ablations</a> · <a href="#quick-start">Quick start</a></p>

| Qwen · Yi · CodeLlama · LFM2.5 | NanoGPT #41 / #85 v3 · 1 GPU | DeepSeek-V3 671B · 8 GPUs |
| :---: | :---: | :---: |
| **100.70% of native vLLM** | **3.77× / 5.01×** | **161.95 tokens/s** |
| 6 checkpoints · 12 comparisons · geometric mean | vs. compiled recomputation at 16K | 99.95% of native at batch 4 |
| 1,368/1,368 sequences matched | Both slower at 512 and 2K | 125/128 fixed-prefix top-1 matches |

An independent implementation of selected ideas from InferGen. The compiler derives incremental state updates from PyTorch graphs. The runtime can branch from a saved prefix, reorder requests, and dispatch supported operations to vLLM.

## Benchmarks

All results below are from NVIDIA H20 runs. The public scripts use synthetic inputs. They exercise the code paths but do not reproduce the measured workloads exactly.

### Six checkpoints against native vLLM

Each cell reports generated throughput as a percentage of native vLLM throughput. Both paths used the same pretokenized prompts, greedy decoding and up to 256 output tokens per request.

| Model | HumanEval · 164 prompts | GovReport · 64 prompts | Exact sequences |
| :--- | ---: | ---: | ---: |
| Qwen3-8B | 102.04% | 98.99% | 228/228 |
| Qwen2.5-7B-Instruct | 100.63% | 99.93% | 228/228 |
| Qwen3-0.6B | 99.27% | 100.12% | 228/228 |
| Yi-1.5-9B-Chat | 101.84% | 100.23% | 228/228 |
| CodeLlama-13B | 100.02% | 99.31% | 228/228 |
| LFM2.5-VL-450M · text backbone | 104.31% | 101.80% | 228/228 |

The context cap was 4,096 tokens for Yi and CodeLlama and 16,384 for the other four. Small deviations around 100% are consistent with throughput parity.

### NanoGPT across context lengths

These two research architectures used short training runs on Tiny Shakespeare. Both lacked a native implementation in the tested vLLM registry. Each ratio compares automatic incremental decoding with `torch.compile` full-prefix recomputation on the same 128 teacher-forced steps. Both paths project only the last position.

| Training record | 512 | 2,048 | 8,192 | 16,384 | vs. handwritten at 16K |
| :--- | ---: | ---: | ---: | ---: | ---: |
| NanoGPT #41 | 0.51× | 0.56× | 1.95× | **3.77×** | 1.06× |
| NanoGPT #85 v3 | 0.61× | 0.92× | 2.33× | **5.01×** | 1.11× |

Both models first beat compiled recomputation at 8K among the tested lengths. At 16K the advantage over a handwritten incremental decoder was much smaller.

### DeepSeek-V3 671B · FP8 · TP8

Aggregate output tokens/s across eight GPUs. Four GovReport prompts each contained 1,024 input tokens and generated 32 tokens. Serial runs processed the same four prompts one at a time. Each result uses the median elapsed time of three runs after one warmup.

| Execution | Generated · serial | Native · serial | Generated · batch 4 | Native · batch 4 |
| :--- | ---: | ---: | ---: | ---: |
| Eager | 9.94 | 10.30 | 37.29 | 37.56 |
| Compiled without CUDA Graphs | 10.69 | 10.78 | 38.06 | 40.20 |
| Compiled with CUDA Graphs | **73.79** | **74.07** | **161.95** | **162.04** |
| CUDA Graphs after restart | 73.79 | 73.54 | 162.26 | 162.15 |

> [!WARNING]
> **DeepSeek-V3 numerical equivalence remains unresolved.** With CUDA Graphs, 6/24 complete outputs matched native vLLM in the first comparison and 12/24 after restart. These counts include repeated prompts. Fixed-prefix prefill predictions agreed at 125/128 positions. The backend uses DeepSeek-specific vLLM components.

## Stage by stage

In a separate single-GPU test, each model processed four 1,024-token GovReport prompts and generated 32 tokens per prompt. The table shows **output tokens/s** including prefill and decode. Each row switches from serial to four concurrent requests at the batch column.

| Model | Full | Compiled full | Incremental | Mapped | Fused | Batch 4 | Compiled, no graph | CUDA Graph |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B | 7.48 | 8.17 | 34.76 | 28.55 | 47.31 | 124.92 | 145.07 | **195.70** |
| Qwen2.5-7B | 8.69 | 9.05 | 56.28 | 44.17 | 63.29 | 164.56 | 179.08 | **221.44** |
| Qwen3-0.6B | 51.59 | 77.20 | 51.74 | 40.27 | 74.44 | 290.42 | 361.07 | **1,227.99** |
| Yi-1.5-9B | 6.32 | 6.67 | 33.53 | 26.93 | 42.50 | 109.43 | 111.20 | **164.63** |
| CodeLlama-13B | 4.45 | 4.71 | 37.27 | 29.89 | 39.12 | 93.73 | 96.73 | **107.91** |
| LFM2.5 text | 116.67 | 152.22 | 121.86 | 81.44 | 120.10 | 469.99 | 527.27 | **1,963.99** |

- **Incremental execution** improved CodeLlama throughput by 7.91× over compiled recomputation. It fell behind on Qwen3-0.6B and LFM2.5 at this length.
- **Engine mapping** reduced throughput on all six models before additional fusion. The transition also changes scheduling and output handling.
- **CUDA Graphs** delivered the largest batch-four gains on LFM2.5 (3.73×) and Qwen3-0.6B (3.40×) relative to compiled execution without graph replay.

The final generated path matched native vLLM on 72/72 repeated outputs and full recomputation on 54/72. Timings exclude startup, compilation, tokenization and detokenization.

<details>
<summary><strong>NanoGPT free generation · batching and graph replay</strong></summary>

Four 4,096-byte inputs, 32 generated tokens each. Batch execution and serial replay are separate branches. Values are output tokens/s.

| Record | Full | Compiled full | Incremental | Handwritten | Batch 4 | Serial replay |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| #41 | 76.19 | 106.45 | 139.56 | 139.93 | 458.24 | **556.45** |
| #85 v3 | 51.13 | 83.73 | 118.66 | 112.93 | 348.80 | **443.37** |

</details>

## Quick start

### Synthetic checks

Use a CUDA-enabled PyTorch installation on Linux. Run these commands from the project root. The checks create random tensors locally and require no model downloads.

```bash
PYTHONPATH=. python tests/rules.py
PYTHONPATH=. python tests/states.py
```

### Single-GPU benchmark

Use a trusted, locally available checkpoint that fits on one GPU. The benchmark needs Transformers and Accelerate. The engine modes also need vLLM. These integrations depend on version-specific APIs. A reference combination is Python 3.12, PyTorch 2.11, Transformers 5.5 and vLLM 0.25. Optional window-attention paths use `flash_attn_interface`.

```bash
export HF_HUB_OFFLINE=1
export MODEL_DIR=/path/to/local/checkpoint
for mode in plain mapped fused nograph graph native; do
  python benchmark.py "$MODEL_DIR" "$mode" || break
done
```

The benchmark creates four synthetic 1,024-token prompts and generates 32 tokens per request. The timing includes prefill and decoding. It discards one warmup and reports the median-based throughput of three runs. The standalone mode compares full recomputation, compiled recomputation, and incremental decoding. The engine modes compare eager mapping, extra fusion, compilation with graph replay disabled, default graph execution, and the native engine. Engine transitions also change scheduling overhead. The benchmark measures throughput only. It does not check token equality or reproduce a particular dataset.

Keep checkpoints, prompts, and runtime logs outside the repository. Third-party libraries may print local configuration details during startup.

### DeepSeek-V3 on eight GPUs

The experimental backend targets the original DeepSeek-V3 configuration. `latent.py` matches shared low-rank KV projections and rotary keys. `moe.py` distinguishes routing offsets from temporal scans. `schedule.py` writes a residual program with MLA, dense and routed branches. `distributed.py` executes this plan using vLLM's DeepSeek-specific MLA, MoE, MLP and weight-loading components. This path requires architecture-specific integration. Strict numerical equivalence with native decoding remains unresolved.

Use a trusted local checkpoint. Start from the repository root. The guard and plan checks use meta tensors. The plan is generated locally and must match the checkpoint used in the next step.

```bash
export V3=/path/to/DeepSeek-V3
export HF_HUB_OFFLINE=1 PYTHONPATH="$PWD"
python tests/guards.py
python tests/v3probe.py
```

The full benchmark needs eight GPUs with sufficient memory for the FP8 checkpoint, KV cache and execution buffers. Both paths use the same four synthetic inputs. Use `eager`, `nograph` or `graph` to select the execution mode. Each invocation loads the full checkpoint.

```bash
export VLLM_ENABLE_V1_MULTIPROCESSING=0
NATIVE=0 python tests/v3run.py graph
NATIVE=1 python tests/v3run.py graph
```

The probe checks the expected counts of latent states and grouped operations. Compare timing only after checking workload and numerical behavior separately. Never run these checks with Python assertions disabled.
