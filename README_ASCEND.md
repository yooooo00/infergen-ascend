# InferGen-Ascend：昇腾 NPU 适配与小模型验证原型

基于 [arXiv:2612.18018 (InferGen)](https://arxiv.org/abs/2612.18018) 及社区独立复现 [Micdiane/infergen-repro](https://github.com/Micdiane/infergen-repro) 扩展的华为昇腾（**Atlas A2 / A3 / A5**，`torch_npu` / `NPUGraph` / `npugraph_ex` / `TorchAir` / `vllm-ascend`）适配验证版本。

> **开源许可提示**：上游基线 `Micdiane/infergen-repro` 当前未包含 `LICENSE` 文件；公开发布完整仓库前请留意协议合规性（详见项目说明）。

## 支持的昇腾硬件平台矩阵（Atlas A2 / A3 / A5）

| 平台系列 | 芯片型号 | 推荐软件栈 | 容器关键设备 | 自动图捕获回退链 | 实测状态 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Atlas A2** | Ascend 910B | CANN `8.0.RC3 ~ 8.5.x` + `torch / torch_npu >= 2.5`（如 `vllm-ascend` / `mindspeed` 镜像） | `/dev/devmm_svm` + `/dev/davinci*` | `npu-graph` → `npugraph-ex` → `torchair-aclgraph` → `static-eager` | **代码级兼容**（建议真机回归验证） |
| **Atlas A3** | Ascend 910C（含超节点） | CANN `8.0.RC3 ~ 8.5.x` + `torch / torch_npu >= 2.5` | `/dev/devmm_svm` + `/dev/davinci*` | `npu-graph` → `npugraph-ex` → `torchair-aclgraph` → `static-eager` | **代码级兼容**（建议真机回归验证） |
| **Atlas A5** | Ascend 950DT | CANN `9.2.0` + `torch / torch_npu 2.10.0.post7` | `/dev/ummu*` + `/dev/uburma*` + `/dev/davinci*` | 原生 **`npu-graph`**（另支持 `npugraph_ex`） | **已真机全量验证通过** |

**跨代兼容设计保障**：
1. 前端 `torch.export` 在纯 PyTorch `meta` 设备完成（零显存拷贝、零 NPU 动态维度特化），与硬件代际完全解耦；
2. 自动适配独立 `import torchair`（CANN 8.0～8.2）与内置 `from torch_npu.dynamo import torchair`（`torch_npu >= 2.6`）；
3. 自动检测 `F.scaled_dot_product_attention` 是否支持 `enable_gqa` 并按需显式展开 K/V head；
4. 静态捕获图统一使用 `-1e4` 浮点加性掩码（在 A2 / A3 / A5 的 BF16 与 FP16 下均安全无溢出，且规避 `Ascend 950DT` 的 `EE1017` 子流捕获异常）。

> **版本下限**：因 `torch.export.Dim.AUTO` 自 PyTorch 2.5 引入，请在 A2 / A3 上使用 **`torch` / `torch_npu >= 2.5`** 的镜像。

## 核心改动

1. **硬件抽象与昇腾算子融合层 (`infergen/ascend.py`)**
   - 自动探测 `npu -> cuda -> cpu` 及昇腾代际（`get_ascend_generation()`）；
   - `pack_parallel_linears` / `substitute_npu_rmsnorm` / `fuse_ascend_engine`：合并共享输入投影并直连 `torch_npu.npu_rms_norm`；
   - `StaticKVCacheDecodeRunner`：零分配固定容量缓冲区 + 原地 `scatter_` + 浮点加性掩码，支持四级图捕获回退。
2. **Encoder-Decoder 交叉注意力步不变状态自动外提 (`infergen/__init__.py`, `infergen/runtime.py`)**
   - 识别尾部与目标时间轴 `T` 无关的条件输入（如 `FireRedASR-AED` 的 `enc_out`），自动剥离为独立 `cond_gm` 子图并注册 `("invariant", ...)` 槽位。
3. **两阶段解耦图捕获 (`infergen/__init__.py`)**
   - NPU 上自动在 `meta` 设备导出动态 ATen 图后再原地重绑回 NPU 参数/buffer，规避 `torch_npu 2.10` 的动态维度静默特化缺陷。
4. **消除 CUDA / FlashAttention 硬编码**
   - `infergen/operators.py` 在缺少 `flash_attn_interface` 时自动回退到基于 `sdpa_compat` 的分块滑窗实现。

## 快速运行

### 使用通用容器脚本（自动适配 A2 / A3 / A5 及 `docker` / `nerdctl`）

```bash
# 运行全部单测 + 综合基准测试（A2 / A3 / A5 通用）
IMAGE=<your-ascend-pytorch-image> NPU_ID=0 MODE=all bash scripts/run_ascend_container.sh

# 仅跑单测验证
IMAGE=<your-ascend-pytorch-image> NPU_ID=0 MODE=test bash scripts/run_ascend_container.sh
```

### 本地验证（Windows / Linux CPU 或 CUDA）

```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
$env:PYTHONPATH="."
python tests/rules.py
python tests/states.py
python tests/test_ascend_adaptation.py
python benchmarks/bench_small_models.py --preset local --device auto
```

## 适用边界说明

- **`Qwen-Image` / `Qwen-Image-Edit-2511`** 主干为 20B Flow-Matching 扩散模型（固定空间长度双向全注意力），不满足 InferGen 的**因果前缀稳定性**前提（原论文 §9 明确排除扩散模型）。
- 最适合验证 InferGen 范式的昇腾小模型与研究架构：
  - `FireRedASR-AED`（1.1B Encoder-Decoder 自回归解码）
  - `CosyVoice2`（0.5B Qwen2 自回归语音 Token LM）/ `Qwen3-0.6B`
  - `LFM2.5-450M` / `Nemotron` 风格短卷积 + 线性/全注意力混合架构
  - `Ouro` 循环深度 Transformer / `Gemma3n` 跨层共享 KV 架构
