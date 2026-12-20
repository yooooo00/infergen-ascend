"""Ascend NPU (torch_npu / TorchAir / NPUGraph) adaptation layer for InferGen.

This module isolates hardware-specific concerns from the architecture-agnostic
FX incremental compiler:
  1. Device discovery and synchronization (npu -> cuda -> cpu).
  2. Ascend-compatible operator lowering (explicit GQA expansion, optional
     npu_rms_norm / npu_fusion_attention dispatch).
  3. TorchAir aclgraph compilation helper for Ascend NPU.
  4. StaticKVCacheDecodeRunner: transforms an InferGen-exported FX step graph
     into a fixed-shape, zero-allocation T=1 decode graph suitable for
     NPUGraph (Ascend) or CUDAGraph (NVIDIA) capture and replay.
"""

from __future__ import annotations

import copy
import inspect
import math
import operator
import os
from typing import Any, Callable, Optional, Sequence, Tuple

import torch
from torch.nn import functional as F

try:
    import torch_npu  # type: ignore
except ImportError:
    torch_npu = None

torchair = None
try:
    import torchair  # type: ignore  # CANN 8.0~8.2 standalone package
except ImportError:
    try:
        from torch_npu.dynamo import torchair  # type: ignore  # torch_npu >= 2.6 bundled
    except Exception:
        torchair = None

try:
    _SDPA_HAS_ENABLE_GQA = (
        "enable_gqa" in inspect.signature(F.scaled_dot_product_attention).parameters
    )
except (ValueError, TypeError):
    _SDPA_HAS_ENABLE_GQA = False

_MASK_NEG_FILL = -1e4  # Safe for both BF16 and FP16 on Atlas A2/A3/A5 (exp(-1e4) == 0).


def has_npu() -> bool:
    return bool(
        torch_npu is not None
        and hasattr(torch, "npu")
        and torch.npu.is_available()
    )


def has_cuda() -> bool:
    return bool(torch.cuda.is_available())


def get_device(prefer: Optional[str] = None) -> torch.device:
    target = (prefer or os.environ.get("INFERGEN_DEVICE", "")).strip().lower()
    if target and target != "auto":
        if target.startswith("npu") and not has_npu():
            raise RuntimeError(
                f"Requested device '{target}', but torch_npu is unavailable."
            )
        if target.startswith("cuda") and not has_cuda():
            raise RuntimeError(
                f"Requested device '{target}', but CUDA is unavailable."
            )
        return torch.device(target)
    if has_npu():
        return torch.device("npu")
    if has_cuda():
        return torch.device("cuda")
    return torch.device("cpu")


def synchronize(device: Optional[torch.device | str] = None) -> None:
    dev = get_device() if device is None else torch.device(device)
    if dev.type == "npu" and has_npu():
        torch.npu.synchronize()
    elif dev.type == "cuda" and has_cuda():
        torch.cuda.synchronize()


def empty_cache(device: Optional[torch.device | str] = None) -> None:
    dev = get_device() if device is None else torch.device(device)
    if dev.type == "npu" and has_npu():
        torch.npu.empty_cache()
    elif dev.type == "cuda" and has_cuda():
        torch.cuda.empty_cache()


def get_ascend_generation(device: Optional[torch.device | str] = None) -> str:
    """Detect Ascend hardware generation (A2/910B, A3/910C, A5/950DT, 300I)."""
    dev = get_device() if device is None else torch.device(device)
    if dev.type != "npu" or not has_npu():
        return "non-npu"
    try:
        name = str(torch.npu.get_device_name(dev)).upper()
    except Exception:
        return "NPU-Generic"
    if "950" in name:
        return "A5"
    if "910_93" in name or "910C" in name:
        return "A3"
    if "910B" in name:
        return "A2"
    if "310P" in name:
        return "300I"
    return "NPU-Generic"


def rms_norm(
    x: torch.Tensor,
    normalized_shape: Sequence[int],
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Use fused npu_rms_norm on Ascend NPU when available."""
    if (
        x.device.type == "npu"
        and weight is not None
        and torch_npu is not None
        and hasattr(torch_npu, "npu_rms_norm")
    ):
        return torch_npu.npu_rms_norm(x, weight, epsilon=eps)[0]
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, tuple(normalized_shape), weight, eps)
    # Fallback for older PyTorch (< 2.4) images on legacy A2 hosts.
    xf = x.float()
    y = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)
    return y * weight if weight is not None else y


def _expand_gqa_kv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    nq, nkv = q.size(1), k.size(1)
    if nq == nkv:
        return k, v
    if nq % nkv != 0:
        raise ValueError(f"GQA heads mismatch: num_q={nq}, num_kv={nkv}")
    rep = nq // nkv
    return k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)


def sdpa_compat(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    is_causal: bool = False,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Device-compatible SDPA wrapper for Ascend NPU / CUDA / CPU.

    On Ascend NPU (or when INFERGEN_EXPAND_GQA=1 is set for simulation),
    explicitly expands GQA K/V heads to avoid torch_npu / TorchAir GE
    issues with enable_gqa=True. When INFERGEN_NPU_FUSION_ATTN=1 on NPU
    with BF16/FP16 BNSD inputs, dispatches to torch_npu.npu_fusion_attention.
    """
    is_npu = q.device.type == "npu"
    expand_gqa = is_npu or os.environ.get("INFERGEN_EXPAND_GQA", "0") == "1"
    use_npu_fa = (
        is_npu
        and os.environ.get("INFERGEN_NPU_FUSION_ATTN", "0") == "1"
        and torch_npu is not None
        and hasattr(torch_npu, "npu_fusion_attention")
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.ndim == 4
    )

    if q.size(1) != k.size(1) and (expand_gqa or use_npu_fa or not _SDPA_HAS_ENABLE_GQA):
        k, v = _expand_gqa_kv(q, k, v)
        enable_gqa = False
    else:
        enable_gqa = q.size(1) != k.size(1)

    if use_npu_fa:
        head_num = q.size(1)
        scale_val = float(scale if scale is not None else q.size(-1) ** -0.5)
        atten_mask = None
        sparse_mode = 0
        if is_causal and attn_mask is None:
            sparse_mode = 2
            # LeftUpCausal mask for prefill / square causal attention.
            s = k.size(-2)
            atten_mask = torch.triu(
                torch.ones((s, s), device=q.device, dtype=torch.bool),
                diagonal=1,
            )
        elif attn_mask is not None:
            # npu_fusion_attention uses True = masked out (inverted vs PyTorch).
            atten_mask = ~attn_mask if attn_mask.dtype == torch.bool else attn_mask
        out = torch_npu.npu_fusion_attention(
            q,
            k,
            v,
            head_num,
            input_layout="BNSD",
            atten_mask=atten_mask,
            scale=scale_val,
            keep_prob=1.0,
            sparse_mode=sparse_mode,
        )[0]
        return out

    sdpa_kwargs: dict[str, Any] = {
        "attn_mask": attn_mask,
        "is_causal": is_causal,
        "scale": scale,
    }
    if enable_gqa and _SDPA_HAS_ENABLE_GQA:
        sdpa_kwargs["enable_gqa"] = True
    return F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)


def compile_torchair_or_inductor(
    fn: Callable[..., Any],
    device: Optional[torch.device | str] = None,
    mode: str = "reduce-overhead",
    aclgraph_limit: Optional[int] = None,
    dynamic: bool = False,
) -> Callable[..., Any]:
    """Compile a step function with TorchAir (Ascend NPU) or Inductor."""
    dev = get_device() if device is None else torch.device(device)
    if dev.type == "npu" and torchair is not None:
        config = torchair.CompilerConfig()
        config.experimental_config.frozen_parameter = True
        if mode and mode.lower() not in {"none", "default", "auto"}:
            config.mode = mode
        if aclgraph_limit is not None:
            try:
                config.debug.aclgraph.static_capture_size_limit = int(
                    aclgraph_limit
                )
            except Exception:
                pass
        backend = torchair.get_npu_backend(compiler_config=config)
        return torch.compile(fn, backend=backend, dynamic=dynamic)
    return torch.compile(fn, dynamic=dynamic)


def _static_history_write(
    buf: torch.Tensor, x: torch.Tensor, window: Optional[int], cur_pos: torch.Tensor
) -> torch.Tensor:
    # In-place scatter into preallocated (B, H, max_len, D) cache without cat/alloc.
    # Uses scatter_ for compatibility with Ascend AICore aclnnInplaceScatter and NPUGraph/CUDAGraph.
    buf.scatter_(-2, cur_pos.view(1, 1, 1, 1).expand_as(x), x)
    return buf


def _static_attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: Optional[float],
    window: Optional[int],
    valid_mask: torch.Tensor,
    float_mask: torch.Tensor,
) -> torch.Tensor:
    # On Ascend950 (CANN 9.2.0 / torch_npu 2.10), SDPA with bool mask or no mask
    # dispatches into npu_fusion_attention which emits an unjoined sub-stream task
    # and fails NPUGraph / TorchAir capture (EE1017 / 107025). Using an additive
    # float mask stays on the single-stream capture-safe path.
    mask = float_mask if q.device.type == "npu" else valid_mask
    return sdpa_compat(
        q,
        k,
        v,
        attn_mask=mask,
        is_causal=False,
        scale=scale,
    )


def _static_cross_attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: Optional[float],
    zero_mask: torch.Tensor,
) -> torch.Tensor:
    mask = zero_mask if q.device.type == "npu" else None
    return sdpa_compat(
        q,
        k,
        v,
        attn_mask=mask,
        is_causal=False,
        scale=scale,
    )


def _static_conv_update(
    buf: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    b: Optional[torch.Tensor],
    groups: int,
    width: int,
) -> torch.Tensor:
    # buf: (B, C, width), x: (B, C, 1) -> fixed-shape sliding window update.
    z = torch.cat((buf, x), dim=-1)
    y = F.conv1d(z, w, b, groups=groups)
    buf.copy_(z[..., -width:])
    return y


def _static_scan_update(
    buf: torch.Tensor,
    x: torch.Tensor,
    axis: int,
    dtype: Optional[torch.dtype],
) -> torch.Tensor:
    y = x.cumsum(axis, dtype=dtype) + buf
    buf.copy_(y.narrow(axis, y.size(axis) - 1, 1))
    return y


def _static_contraction_update(
    buf: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    # T=1 step: y = q @ (buf + k^T v)
    delta = k.transpose(-1, -2) @ v
    buf.add_(delta)
    return q @ buf


def _build_static_step_module(engine: Any) -> torch.fx.GraphModule:
    """Clone an InferGen step FX graph into a zero-allocation T=1 static step.

    The returned GraphModule expects:
      (*tok_args, state_tuple, cur_pos_1d, valid_mask_bool)
    and mutates history/window/carry/summary buffers in place so it can be
    directly captured with torch.npu.NPUGraph or torch.cuda.CUDAGraph.
    """
    from . import runtime as rt

    supported_slots = {"history", "window", "carry", "summary", "invariant"}
    for slot in engine.slots:
        kind = slot[0]
        if kind not in supported_slots:
            raise NotImplementedError(
                f"StaticKVCacheDecodeRunner does not support slot kind '{kind}' yet."
            )

    orig = engine.graph
    new_gm = copy.deepcopy(orig)
    g = new_gm.graph

    state_node = next(n for n in g.nodes if n.op == "placeholder" and n.name == "state")
    with g.inserting_after(state_node):
        cur_pos_node = g.placeholder("cur_pos")
    with g.inserting_after(cur_pos_node):
        valid_mask_node = g.placeholder("valid_mask")
    with g.inserting_after(valid_mask_node):
        float_mask_node = g.placeholder("float_mask")
    with g.inserting_after(float_mask_node):
        zero_mask_node = g.placeholder("zero_mask")

    def _replace_pair_call(node: torch.fx.Node, new_val: torch.fx.Node) -> None:
        for u in list(node.users):
            if u.target == operator.getitem and u.args[1] == 0:
                u.replace_all_uses_with(new_val)
                g.erase_node(u)
            elif u.target == operator.getitem and u.args[1] == 1:
                # In-place updates keep the same buffer object in static_state.
                u.replace_all_uses_with(node.args[0])
                g.erase_node(u)
        g.erase_node(node)

    for n in list(g.nodes):
        if n.op != "call_function":
            continue
        with g.inserting_before(n):
            if n.target == rt.history:
                old, x, window = n.args
                if window is not None:
                    raise NotImplementedError(
                        "Static buffer lowering currently supports full history slots."
                    )
                new_val = g.call_function(
                    _static_history_write, (old, x, window, cur_pos_node)
                )
                new_val.meta.update(n.meta)
                _replace_pair_call(n, new_val)
            elif n.target == rt.attend:
                q, k, v, scale, window = n.args
                new_val = g.call_function(
                    _static_attend, (q, k, v, scale, window, valid_mask_node, float_mask_node)
                )
                new_val.meta.update(n.meta)
                n.replace_all_uses_with(new_val)
                g.erase_node(n)
            elif n.target == rt.cross_attend:
                q, k, v, scale = n.args
                new_val = g.call_function(
                    _static_cross_attend, (q, k, v, scale, zero_mask_node)
                )
                new_val.meta.update(n.meta)
                n.replace_all_uses_with(new_val)
                g.erase_node(n)
            elif n.target == rt.conv:
                old, x, w, b, groups, width = n.args
                new_val = g.call_function(
                    _static_conv_update, (old, x, w, b, groups, width)
                )
                new_val.meta.update(n.meta)
                _replace_pair_call(n, new_val)
            elif n.target == rt.scan:
                old, x, axis, dtype = n.args
                new_val = g.call_function(
                    _static_scan_update, (old, x, axis, dtype)
                )
                new_val.meta.update(n.meta)
                _replace_pair_call(n, new_val)
            elif n.target == rt.contraction:
                old, q, k, v = n.args
                new_val = g.call_function(
                    _static_contraction_update, (old, q, k, v)
                )
                new_val.meta.update(n.meta)
                _replace_pair_call(n, new_val)

    # Return only logits (all states are mutated in place).
    out_node = next(n for n in g.nodes if n.op == "output")
    logits_node = out_node.args[0][0]
    out_node.args = (logits_node,)
    g.eliminate_dead_code()
    g.set_codegen(torch.fx.graph.CodeGen())
    g.lint()
    new_gm.recompile()
    return new_gm


class StaticKVCacheDecodeRunner:
    """Zero-allocation T=1 decode runner backed by NPUGraph or CUDAGraph.

    Reuses the exact FX incremental step graph emitted by infergen.compile():
      - Prefill executes normally via Engine.step(prompt, None, *cond_args).
      - Resulting states are copied into fixed-capacity static buffers.
      - Single-token decode executes inside a captured NPUGraph (Ascend) or
        CUDAGraph (NVIDIA), eliminating host-side launch overhead on small models.
    """

    def __init__(
        self,
        engine: Any,
        max_len: int,
        use_graph: bool = True,
        warmup_steps: int = 3,
    ) -> None:
        self.engine = engine
        self.max_len = int(max_len)
        self.use_graph = bool(use_graph)
        self.warmup_steps = int(warmup_steps)
        self.static_gm = _build_static_step_module(engine)

        self._buffers: Optional[Tuple[torch.Tensor, ...]] = None
        self._buf_shape_key: Optional[Tuple[Any, ...]] = None
        self._static_tok: Optional[torch.Tensor] = None
        self._static_pos: Optional[torch.Tensor] = None
        self._static_cur_pos: Optional[torch.Tensor] = None
        self._static_mask: Optional[torch.Tensor] = None
        self._static_float_mask: Optional[torch.Tensor] = None
        self._static_zero_mask: Optional[torch.Tensor] = None
        self._act_dtype: torch.dtype = torch.float32
        self._static_out: Optional[torch.Tensor] = None
        self._arange: Optional[torch.Tensor] = None
        self._graph: Any = None
        self._compiled_step: Optional[Callable[..., torch.Tensor]] = None
        self._capture_attempted: bool = False
        self._graph_type: str = "eager"
        self._cur_offset: int = 0
        self._device: Optional[torch.device] = None

    @property
    def backend_name(self) -> str:
        return self._graph_type

    def _alloc_buffers(
        self,
        batch_size: int,
        prefill_cache: Tuple[torch.Tensor, ...],
        device: torch.device,
        tok_dtype: torch.dtype,
    ) -> None:
        # Allocate static buffers matching batch_size & state dtypes/shapes.
        key = (
            batch_size,
            device,
            tok_dtype,
            tuple((slot[0], tuple(t.shape) if slot[0] != "history" else (t.shape[0], t.shape[1], self.max_len, t.shape[3]), t.dtype) for slot, t in zip(self.engine.slots, prefill_cache)),
        )
        if self._buf_shape_key == key and self._buffers is not None:
            return
        bufs = []
        for slot, t in zip(self.engine.slots, prefill_cache):
            kind = slot[0]
            if kind == "history":
                b, h, _, d = t.shape
                buf = torch.zeros((b, h, self.max_len, d), dtype=t.dtype, device=device)
            else:
                buf = torch.empty_like(t, device=device)
            bufs.append(buf)
        self._buffers = tuple(bufs)
        # Infer floating activation dtype from cache tensors (or model params).
        act_dtype = torch.float32
        for t in prefill_cache:
            if t.is_floating_point():
                act_dtype = t.dtype
                break
        self._act_dtype = act_dtype
        self._static_tok = torch.zeros((batch_size, 1), dtype=tok_dtype, device=device)
        self._static_pos = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
        self._static_cur_pos = torch.zeros((1,), dtype=torch.long, device=device)
        self._static_mask = torch.zeros(
            (1, 1, 1, self.max_len), dtype=torch.bool, device=device
        )
        self._static_float_mask = torch.zeros(
            (1, 1, 1, self.max_len), dtype=act_dtype, device=device
        )
        self._static_zero_mask = torch.zeros(
            (1, 1, 1, 1), dtype=act_dtype, device=device
        )
        self._arange = torch.arange(self.max_len, device=device, dtype=torch.long)
        self._static_out = None
        self._graph = None
        self._compiled_step = None
        self._capture_attempted = False
        self._buf_shape_key = key
        self._device = device

    def _call_static(self, fn: Optional[Callable[..., torch.Tensor]] = None) -> torch.Tensor:
        args = [self._static_tok]
        if self.engine.signature >= 2:
            args.append(self._static_pos)
        if self.engine.signature == 3:
            args.append(None)
        target = self.static_gm if fn is None else fn
        return target(
            *args,
            self._buffers,
            self._static_cur_pos,
            self._static_mask,
            self._static_float_mask,
            self._static_zero_mask,
        )

    def _capture_if_needed(self) -> None:
        if not self.use_graph or self._capture_attempted:
            return
        self._capture_attempted = True
        assert self._device is not None
        dev_type = self._device.type
        if dev_type not in ("cuda", "npu"):
            self._graph_type = "static-eager"
            return

        # Save buffers before warmup so dummy writes never corrupt prefill state.
        saved_bufs = [b.clone() for b in self._buffers]  # type: ignore[union-attr]
        saved_cur = self._static_cur_pos.clone()  # type: ignore[union-attr]
        saved_pos = self._static_pos.clone()  # type: ignore[union-attr]
        saved_mask = self._static_mask.clone()  # type: ignore[union-attr]
        saved_tok = self._static_tok.clone()  # type: ignore[union-attr]

        try:
            for _ in range(max(1, self.warmup_steps)):
                _ = self._call_static()
            synchronize(self._device)

            if dev_type == "npu" and has_npu():
                if hasattr(torch.npu, "NPUGraph"):
                    try:
                        g = torch.npu.NPUGraph()
                        with torch.npu.graph(g):
                            self._static_out = self._call_static()
                        self._graph = g
                        self._graph_type = "npu-graph"
                        return
                    except Exception as exc:
                        print(
                            f"[StaticKVCacheDecodeRunner] NPUGraph capture failed ({exc}); "
                            "falling back to npugraph_ex / TorchAir aclgraph.",
                            flush=True,
                        )
                        for dst, src in zip(self._buffers, saved_bufs):  # type: ignore[arg-type]
                            dst.copy_(src)
                        self._static_cur_pos.copy_(saved_cur)  # type: ignore[union-attr]
                        self._static_pos.copy_(saved_pos)  # type: ignore[union-attr]
                        self._static_mask.copy_(saved_mask)  # type: ignore[union-attr]
                        self._static_tok.copy_(saved_tok)  # type: ignore[union-attr]
                        synchronize(self._device)
                try:
                    dynamo_backends = torch._dynamo.list_backends()
                except Exception:
                    dynamo_backends = []
                if "npugraph_ex" in dynamo_backends:
                    try:
                        compiled_ex = torch.compile(
                            self.static_gm, backend="npugraph_ex", dynamic=False
                        )
                        _ = self._call_static(compiled_ex)
                        synchronize(self._device)
                        self._compiled_step = compiled_ex
                        self._graph_type = "npugraph-ex"
                        return
                    except Exception as exc:
                        print(
                            f"[StaticKVCacheDecodeRunner] npugraph_ex compile failed ({exc}); "
                            "falling back to TorchAir aclgraph.",
                            flush=True,
                        )
                if torchair is not None:
                    try:
                        compiled = compile_torchair_or_inductor(
                            self.static_gm,
                            device=self._device,
                            mode="reduce-overhead",
                        )
                        _ = self._call_static(compiled)
                        synchronize(self._device)
                        self._compiled_step = compiled
                        self._graph_type = "torchair-aclgraph"
                        return
                    except Exception as exc:
                        print(
                            f"[StaticKVCacheDecodeRunner] TorchAir compile failed ({exc}); "
                            "falling back to static-eager.",
                            flush=True,
                        )
                self._graph_type = "static-eager"
            elif dev_type == "cuda" and has_cuda():
                try:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        self._static_out = self._call_static()
                    self._graph = g
                    self._graph_type = "cuda-graph"
                except Exception as exc:
                    print(
                        f"[StaticKVCacheDecodeRunner] CUDAGraph capture failed ({exc}); "
                        "falling back to static-eager.",
                        flush=True,
                    )
                    self._graph_type = "static-eager"
            else:
                self._graph_type = "static-eager"
        finally:
            for dst, src in zip(self._buffers, saved_bufs):  # type: ignore[arg-type]
                dst.copy_(src)
            self._static_cur_pos.copy_(saved_cur)  # type: ignore[union-attr]
            self._static_pos.copy_(saved_pos)  # type: ignore[union-attr]
            self._static_mask.copy_(saved_mask)  # type: ignore[union-attr]
            self._static_tok.copy_(saved_tok)  # type: ignore[union-attr]
            synchronize(self._device)

    @torch.inference_mode()
    def prefill(self, prompt_ids: torch.Tensor, *cond_args: torch.Tensor) -> torch.Tensor:
        if prompt_ids.ndim != 2:
            raise ValueError("prompt_ids must be 2D (B, T)")
        b, t = prompt_ids.shape
        if t >= self.max_len:
            raise ValueError(f"prompt length {t} must be < max_len {self.max_len}")
        logits, (offset, cache) = self.engine.step(prompt_ids, None, *cond_args)
        self._alloc_buffers(b, cache, prompt_ids.device, prompt_ids.dtype)
        for slot, buf, src in zip(self.engine.slots, self._buffers, cache):  # type: ignore[arg-type]
            if slot[0] == "history":
                buf[:, :, :t, :].copy_(src)
            else:
                buf.copy_(src)
        self._cur_offset = offset
        self._static_cur_pos.fill_(offset)  # type: ignore[union-attr]
        self._static_pos.fill_(offset)  # type: ignore[union-attr]
        self._static_mask.copy_(  # type: ignore[union-attr]
            (self._arange <= offset).view(1, 1, 1, self.max_len)
        )
        self._static_float_mask.zero_().masked_fill_(  # type: ignore[union-attr]
            ~self._static_mask, _MASK_NEG_FILL
        )
        self._capture_if_needed()
        return logits

    @torch.inference_mode()
    def step_one(self, token_ids: torch.Tensor) -> torch.Tensor:
        if self._buffers is None or self._static_tok is None:
            raise RuntimeError("prefill() must be called before step_one().")
        if token_ids.ndim != 2 or token_ids.size(1) != 1:
            raise ValueError("step_one expects shape (B, 1)")
        if token_ids.size(0) != self._static_tok.size(0):
            raise ValueError(
                f"step_one batch size {token_ids.size(0)} does not match prefill batch size {self._static_tok.size(0)}"
            )
        if self._cur_offset >= self.max_len:
            raise ValueError(f"sequence exceeded max_len {self.max_len}")
        pos = self._cur_offset
        self._static_tok.copy_(token_ids)  # type: ignore[union-attr]
        self._static_pos.fill_(pos)  # type: ignore[union-attr]
        self._static_cur_pos.fill_(pos)  # type: ignore[union-attr]
        self._static_mask.copy_(  # type: ignore[union-attr]
            (self._arange <= pos).view(1, 1, 1, self.max_len)
        )
        self._static_float_mask.zero_().masked_fill_(  # type: ignore[union-attr]
            ~self._static_mask, _MASK_NEG_FILL
        )
        if self._graph is not None:
            self._graph.replay()
            out = self._static_out
            assert out is not None
        elif self._compiled_step is not None:
            out = self._call_static(self._compiled_step)
        else:
            out = self._call_static()
        self._cur_offset = pos + 1
        return out

    @torch.inference_mode()
    def decode_tokens(
        self, first_token: torch.Tensor, num_steps: int, return_logits: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        if num_steps < 0:
            raise ValueError(f"num_steps must be >= 0, got {num_steps}")
        if num_steps == 0:
            empty_toks = first_token.new_empty((first_token.size(0), 0))
            if return_logits:
                return empty_toks, torch.empty(
                    (first_token.size(0), 0, 0),
                    dtype=self._act_dtype,
                    device=first_token.device,
                )
            return empty_toks
        tok = first_token
        tokens = []
        logits_list = []
        for _ in range(num_steps):
            logits = self.step_one(tok)
            if return_logits:
                logits_list.append(logits.clone())
            tok = logits[:, -1].argmax(-1, keepdim=True)
            tokens.append(tok)
        toks = torch.cat(tokens, dim=1)
        if return_logits:
            return toks, torch.cat(logits_list, dim=1)
        return toks


def _resolve_attr(gm: torch.fx.GraphModule, target: str) -> Any:
    obj: Any = gm
    for part in target.split("."):
        obj = getattr(obj, part)
    return obj


def _register_unique_param(
    gm: torch.fx.GraphModule, base: str, tensor: torch.Tensor
) -> str:
    idx = 0
    name = f"{base}_{idx}"
    existing = set(dict(gm.named_parameters()).keys()) | set(
        dict(gm.named_buffers()).keys()
    )
    while name in existing or hasattr(gm, name):
        idx += 1
        name = f"{base}_{idx}"
    gm.register_parameter(
        name, torch.nn.Parameter(tensor.detach().contiguous(), requires_grad=False)
    )
    return name


def pack_parallel_linears(gm: torch.fx.GraphModule) -> int:
    """Fuse parallel aten.linear calls sharing the same activation input x.

    Typical matches: Q/K/V projections, SwiGLU gate/up projections, and
    cross-attention K/V projections inside hoisted cond_gm.
    """
    A = torch.ops.aten
    g = gm.graph
    groups: dict[torch.fx.Node, list[torch.fx.Node]] = {}
    for n in g.nodes:
        if n.op == "call_function" and n.target == A.linear.default:
            if len(n.args) in (2, 3) and isinstance(n.args[0], torch.fx.Node):
                if all(
                    isinstance(a, torch.fx.Node) and a.op == "get_attr"
                    for a in n.args[1:]
                ):
                    groups.setdefault(n.args[0], []).append(n)

    packed_count = 0
    for x, nodes in groups.items():
        # Bucket by signature (has_bias, dtype, device) so concatenation is safe.
        buckets: dict[Tuple[int, torch.dtype, torch.device], list[torch.fx.Node]] = {}
        for z in nodes:
            w = _resolve_attr(gm, z.args[1].target)
            if not isinstance(w, torch.Tensor) or w.ndim != 2:
                continue
            if len(z.args) == 3:
                b = _resolve_attr(gm, z.args[2].target)
                if not isinstance(b, torch.Tensor) or b.ndim != 1:
                    continue
            buckets.setdefault((len(z.args), w.dtype, w.device), []).append(z)

        for (arity, _dtype, _dev), ls in buckets.items():
            if len(ls) < 2:
                continue
            # Ensure insertion point dominates all nodes in ls (ls[0] is earliest in topo order).
            insert_pt = ls[0]
            ws = [_resolve_attr(gm, z.args[1].target) for z in ls]
            sizes = [int(w.size(0)) for w in ws]
            w_cat = torch.cat(ws, dim=0)
            w_name = _register_unique_param(gm, f"_ascend_packed_w{packed_count}", w_cat)
            with g.inserting_before(insert_pt):
                args_list: list[Any] = [x, g.get_attr(w_name)]
                if arity == 3:
                    bs = [_resolve_attr(gm, z.args[2].target) for z in ls]
                    b_cat = torch.cat(bs, dim=0)
                    b_name = _register_unique_param(
                        gm, f"_ascend_packed_b{packed_count}", b_cat
                    )
                    args_list.append(g.get_attr(b_name))
                fused = g.call_function(A.linear.default, tuple(args_list))
                parts = g.call_function(torch.split, (fused, sizes, -1))
                sliced_nodes = [
                    g.call_function(operator.getitem, (parts, i))
                    for i in range(len(ls))
                ]
            for sliced, z in zip(sliced_nodes, ls):
                sliced.meta.update(z.meta)
                z.replace_all_uses_with(sliced)
                g.erase_node(z)
            packed_count += 1

    if packed_count:
        g.eliminate_dead_code()
        g.lint()
        gm.recompile()
    return packed_count


def substitute_npu_rmsnorm(gm: torch.fx.GraphModule) -> int:
    """Replace aten.rms_norm and decomposed RMSNorm subgraphs with ascend.rms_norm.

    On Ascend NPU, ascend.rms_norm dispatches directly to torch_npu.npu_rms_norm;
    on CUDA/CPU it falls back to F.rms_norm.
    """
    A = torch.ops.aten
    g = gm.graph
    replaced = 0

    # Pass 1: Direct aten.rms_norm.default nodes.
    for n in list(g.nodes):
        if n.op == "call_function" and n.target == A.rms_norm.default:
            x = n.args[0]
            norm_shape = n.args[1]
            weight = n.args[2] if len(n.args) > 2 else None
            eps = n.args[3] if len(n.args) > 3 else None
            # Preserve exact PyTorch default semantics (eps=None -> torch.finfo(x.dtype).eps).
            if eps is None or not isinstance(eps, (int, float)):
                continue
            with g.inserting_before(n):
                new_n = g.call_function(rms_norm, (x, norm_shape, weight, float(eps)))
            new_n.meta.update(n.meta)
            n.replace_all_uses_with(new_n)
            g.erase_node(n)
            replaced += 1

    # Pass 2: Decomposed HF RMSNorm: w * (x.to(f32) * rsqrt(mean(pow(x.to(f32), 2), [-1]) + eps)).to(dtype)
    for n in list(g.nodes):
        if n.op != "call_function" or n.target != A.mul.Tensor or len(n.args) != 2:
            continue
        lhs, rhs = n.args
        if isinstance(lhs, torch.fx.Node) and lhs.op == "get_attr":
            w_node, y_node = lhs, rhs
        elif isinstance(rhs, torch.fx.Node) and rhs.op == "get_attr":
            w_node, y_node = rhs, lhs
        else:
            continue
        if not isinstance(y_node, torch.fx.Node) or y_node.target != A.to.dtype:
            continue
        u = y_node.args[0]
        if not isinstance(u, torch.fx.Node) or u.target != A.mul.Tensor or len(u.args) != 2:
            continue
        ua, ub = u.args
        if isinstance(ub, torch.fx.Node) and ub.target == A.rsqrt.default:
            a, b = ua, ub
        elif isinstance(ua, torch.fx.Node) and ua.target == A.rsqrt.default:
            a, b = ub, ua
        else:
            continue
        if not isinstance(a, torch.fx.Node) or a.target != A.to.dtype:
            continue
        plus = b.args[0]
        if not isinstance(plus, torch.fx.Node) or plus.target != A.add.Tensor or len(plus.args) != 2:
            continue
        eps_val = plus.args[1]
        if not isinstance(eps_val, (int, float)):
            continue
        avg = plus.args[0]
        if (
            not isinstance(avg, torch.fx.Node)
            or avg.target != A.mean.dim
            or len(avg.args) < 2
            or list(avg.args[1]) != [-1]
        ):
            continue
        p = avg.args[0]
        if (
            not isinstance(p, torch.fx.Node)
            or p.target != A.pow.Tensor_Scalar
            or tuple(p.args) != (a, 2)
        ):
            continue
        weight = _resolve_attr(gm, w_node.target)
        if not isinstance(weight, torch.Tensor) or weight.ndim != 1:
            continue
        with g.inserting_before(n):
            new_n = g.call_function(
                rms_norm, (a.args[0], (int(weight.numel()),), w_node, float(eps_val))
            )
        new_n.meta.update(n.meta)
        n.replace_all_uses_with(new_n)
        g.erase_node(n)
        replaced += 1

    if replaced:
        g.eliminate_dead_code()
        g.lint()
        gm.recompile()
    return replaced


def fuse_ascend_engine(engine: Any) -> Tuple[Any, dict[str, int]]:
    """Return a cloned Engine with Ascend FX fusions applied to step & cond graphs."""
    from . import runtime as rt

    fused_gm = copy.deepcopy(engine.graph)
    packed_main = pack_parallel_linears(fused_gm)
    norm_main = substitute_npu_rmsnorm(fused_gm)

    fused_cond = None
    packed_cond = 0
    norm_cond = 0
    if engine.cond_gm is not None:
        fused_cond = copy.deepcopy(engine.cond_gm)
        packed_cond = pack_parallel_linears(fused_cond)
        norm_cond = substitute_npu_rmsnorm(fused_cond)

    fused_engine = rt.Engine(
        fused_gm,
        list(engine.slots),
        dict(engine.axes),
        engine.signature,
        cond_gm=fused_cond,
        n_cond=engine.n_cond,
    )
    stats = {
        "packed_linear_groups": packed_main + packed_cond,
        "packed_linear_main": packed_main,
        "packed_linear_cond": packed_cond,
        "rmsnorm_fused": norm_main + norm_cond,
    }
    return fused_engine, stats

