"""Unit tests for Ascend NPU adaptation and cross-attention invariant hoisting."""

import os
import torch
from torch import nn
from torch.nn import functional as F

import infergen
from infergen import ascend, operators
from infergen.ascend import StaticKVCacheDecodeRunner, get_device, synchronize


class GQACausalBlock(nn.Module):
    def __init__(self, d_model=64, n_q=8, n_kv=2, ff_dim=128):
        super().__init__()
        self.n_q = n_q
        self.n_kv = n_kv
        self.d_head = d_model // n_q
        self.norm1_w = nn.Parameter(torch.ones(d_model))
        self.norm2_w = nn.Parameter(torch.ones(d_model))
        self.wq = nn.Linear(d_model, n_q * self.d_head, bias=False)
        self.wk = nn.Linear(d_model, n_kv * self.d_head, bias=False)
        self.wv = nn.Linear(d_model, n_kv * self.d_head, bias=False)
        self.wo = nn.Linear(n_q * self.d_head, d_model, bias=False)
        self.w_gate = nn.Linear(d_model, ff_dim, bias=False)
        self.w_up = nn.Linear(d_model, ff_dim, bias=False)
        self.w_down = nn.Linear(ff_dim, d_model, bias=False)

    def forward(self, x):
        b, t, _ = x.shape
        h = F.rms_norm(x, (x.size(-1),), self.norm1_w, 1e-6)
        q = self.wq(h).view(b, t, self.n_q, self.d_head).transpose(1, 2)
        k = self.wk(h).view(b, t, self.n_kv, self.d_head).transpose(1, 2)
        v = self.wv(h).view(b, t, self.n_kv, self.d_head).transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True
        )
        attn = attn.transpose(1, 2).reshape(b, t, -1)
        x = x + self.wo(attn)
        h2 = F.rms_norm(x, (x.size(-1),), self.norm2_w, 1e-6)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class CosyQwenStyleLM(nn.Module):
    def __init__(self, vocab=256, d_model=64, n_layers=2, n_q=8, n_kv=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList(
            [GQACausalBlock(d_model, n_q, n_kv, d_model * 2) for _ in range(n_layers)]
        )
        self.norm_w = nn.Parameter(torch.ones(d_model))
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, ids):
        x = self.emb(ids)
        for layer in self.layers:
            x = layer(x)
        x = F.rms_norm(x, (x.size(-1),), self.norm_w, 1e-6)
        return self.head(x)


class FireRedStyleAEDLayer(nn.Module):
    def __init__(self, d_model=64, n_heads=4, ff_dim=128):
        super().__init__()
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

    def forward(self, x, enc_out):
        b, t, d = x.shape
        s = enc_out.size(1)

        # Causal self-attention
        h = F.rms_norm(x, (d,), self.n1_w, 1e-6)
        qkv = self.self_qkv(h)
        q, k, v = qkv.split([d, d, d], dim=-1)
        q = q.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        sa = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.self_o(sa.transpose(1, 2).reshape(b, t, d))

        # Encoder-decoder cross-attention (non-causal over step-invariant enc_out)
        h = F.rms_norm(x, (d,), self.n2_w, 1e-6)
        cq = self.cross_q(h).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        ck = self.cross_k(enc_out).view(b, s, self.n_heads, self.d_head).transpose(1, 2)
        cv = self.cross_v(enc_out).view(b, s, self.n_heads, self.d_head).transpose(1, 2)
        ca = F.scaled_dot_product_attention(cq, ck, cv, is_causal=False)
        x = x + self.cross_o(ca.transpose(1, 2).reshape(b, t, d))

        # FFN
        h = F.rms_norm(x, (d,), self.n3_w, 1e-6)
        x = x + self.ff2(F.gelu(self.ff1(h)))
        return x


class FireRedStyleAEDDecoder(nn.Module):
    """Cache-free PyTorch forward mimicking FireRedASR-AED TransformerDecoder."""

    def __init__(self, vocab=256, d_model=64, n_layers=3, n_heads=4):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList(
            [FireRedStyleAEDLayer(d_model, n_heads, d_model * 2) for _ in range(n_layers)]
        )
        self.norm_w = nn.Parameter(torch.ones(d_model))
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, tgt_ids, enc_out):
        x = self.emb(tgt_ids)
        for layer in self.layers:
            x = layer(x, enc_out)
        x = F.rms_norm(x, (x.size(-1),), self.norm_w, 1e-6)
        return self.head(x)


@torch.inference_mode()
def test_gqa_expand_compat(dev):
    torch.manual_seed(7)
    old_env = os.environ.get("INFERGEN_EXPAND_GQA")
    os.environ["INFERGEN_EXPAND_GQA"] = "1"
    try:
        m = CosyQwenStyleLM().to(dev).eval()
        ids = torch.randint(256, (2, 48), device=dev)
        eng = infergen.compile(m, ids[:, :11].contiguous())
        ref = m(ids)
        state = None
        chunks = []
        for c in ids.split([15, 13] + [1] * 20, dim=1):
            y, state = eng.step(c, state)
            chunks.append(y)
        got = torch.cat(chunks, dim=1)
        max_abs = (got - ref).abs().max().item()
        torch.testing.assert_close(got, ref, atol=2e-5, rtol=2e-5)
        print(f"[PASS] GQA expand compat (NPU simulation): max_abs={max_abs:.2e}")
    finally:
        if old_env is None:
            os.environ.pop("INFERGEN_EXPAND_GQA", None)
        else:
            os.environ["INFERGEN_EXPAND_GQA"] = old_env


@torch.inference_mode()
def test_rmsnorm_and_window_fallback(dev):
    torch.manual_seed(11)
    x = torch.randn(2, 16, 64, device=dev)
    w = torch.randn(64, device=dev)
    y_compat = ascend.rms_norm(x, (64,), w, 1e-6)
    y_ref = F.rms_norm(x, (64,), w, 1e-6)
    torch.testing.assert_close(y_compat, y_ref, atol=1e-6, rtol=1e-6)

    dtype = torch.bfloat16 if dev.type in ("cuda", "npu") else torch.float32
    q = torch.randn(32, 4, 32, device=dev, dtype=dtype)
    k = torch.randn(32, 4, 32, device=dev, dtype=dtype)
    v = torch.randn(32, 4, 32, device=dev, dtype=dtype)
    out = operators.window_attention(q, k, v, left=7, scale=32**-0.5)
    ref = operators.reference_window(q, k, v, left=7, scale=32**-0.5)
    torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)
    print(f"[PASS] rms_norm & BF16/FP32 window_attention fallback on {dev}")


@torch.inference_mode()
def test_cross_attn_invariant_hoisting(dev):
    torch.manual_seed(19)
    n_layers = 3
    m = FireRedStyleAEDDecoder(n_layers=n_layers).to(dev).eval()
    # Target length 13 != enc_len 29 so torch.export keeps axes distinct.
    tgt = torch.randint(256, (2, 45), device=dev)
    enc = torch.randn(2, 29, 64, device=dev)

    # Count cross_k linear calls during prefill vs decode to prove hoisting.
    cross_k_calls = [0]

    def hook(_mod, _inp, _out):
        cross_k_calls[0] += 1

    handles = [layer.cross_k.register_forward_hook(hook) for layer in m.layers]
    eng = infergen.compile(m, (tgt[:, :13].contiguous(), enc))
    for h in handles:
        h.remove()

    # Check slots: each layer has 2 history (self K/V) + 2 invariant (cross K/V).
    kinds = [s[0] for s in eng.slots]
    assert kinds.count("history") == 2 * n_layers, kinds
    assert kinds.count("invariant") == 2 * n_layers, kinds
    assert eng.cond_gm is not None

    # Verify cond_gm only executes on prefill and decode needs no enc_out!
    cond_calls = [0]
    orig_cond = eng.cond_gm

    class _CountingCond(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, *args):
            cond_calls[0] += 1
            return self.inner(*args)

    eng.cond_gm = _CountingCond(orig_cond)

    ref = m(tgt, enc)
    state = None
    pieces = []
    # Prefill chunk with enc_out
    y, state = eng.step(tgt[:, :9].contiguous(), state, enc)
    pieces.append(y)
    # Subsequent decode chunks WITHOUT passing enc_out
    for c in tgt[:, 9:].split([7] + [1] * 29, dim=1):
        y, state = eng.step(c, state)
        pieces.append(y)
    got = torch.cat(pieces, dim=1)
    assert cond_calls[0] == 1, f"expected cond_gm called once, got {cond_calls[0]}"
    max_abs = (got - ref).abs().max().item()
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)
    print(
        f"[PASS] Cross-attention invariant hoisting: "
        f"history={kinds.count('history')}, invariant={kinds.count('invariant')}, "
        f"cond_calls={cond_calls[0]}, max_abs={max_abs:.2e}"
    )

    # Restore original cond_gm before static graph runner test.
    eng.cond_gm = orig_cond
    runner = StaticKVCacheDecodeRunner(eng, max_len=64, use_graph=True)
    y_pre = runner.prefill(tgt[:, :16].contiguous(), enc)
    outs = [y_pre]
    for pos in range(16, tgt.size(1)):
        outs.append(runner.step_one(tgt[:, pos : pos + 1].contiguous()).clone())
    got_static = torch.cat(outs, dim=1)
    static_abs = (got_static - ref).abs().max().item()
    torch.testing.assert_close(got_static, ref, atol=1e-4, rtol=1e-4)
    print(
        f"[PASS] StaticKVCacheDecodeRunner ({runner.backend_name}) on AED: "
        f"max_abs={static_abs:.2e}"
    )


@torch.inference_mode()
def test_static_runner_gqa(dev):
    torch.manual_seed(23)
    m = CosyQwenStyleLM().to(dev).eval()
    ids = torch.randint(256, (2, 48), device=dev)
    eng = infergen.compile(m, ids[:, :11].contiguous())
    ref = m(ids)
    runner = StaticKVCacheDecodeRunner(eng, max_len=64, use_graph=True)
    y_pre = runner.prefill(ids[:, :16].contiguous())
    outs = [y_pre]
    for pos in range(16, ids.size(1)):
        outs.append(runner.step_one(ids[:, pos : pos + 1].contiguous()).clone())
    got = torch.cat(outs, dim=1)
    max_abs = (got - ref).abs().max().item()
    torch.testing.assert_close(got, ref, atol=2e-5, rtol=2e-5)
    synchronize(dev)
    print(
        f"[PASS] StaticKVCacheDecodeRunner ({runner.backend_name}) on GQA LM: "
        f"max_abs={max_abs:.2e}"
    )


@torch.inference_mode()
def test_ascend_fx_fusions(dev):
    torch.manual_seed(31)
    # 1) GQA LM: packs Q/K/V and gate/up linears, substitutes RMSNorm.
    m = CosyQwenStyleLM(n_layers=2).to(dev).eval()
    ids = torch.randint(256, (2, 32), device=dev)
    eng = infergen.compile(m, ids[:, :11].contiguous())
    before_lin = sum(
        1 for n in eng.graph.graph.nodes if n.target == torch.ops.aten.linear.default
    )
    fused_eng, stats = ascend.fuse_ascend_engine(eng)
    after_lin = sum(
        1 for n in fused_eng.graph.graph.nodes if n.target == torch.ops.aten.linear.default
    )
    assert stats["packed_linear_groups"] == 4, stats
    assert after_lin < before_lin, (before_lin, after_lin)
    assert stats["rmsnorm_fused"] >= 5, stats

    ref = m(ids)
    state = None
    chunks = []
    for c in ids.split([12] + [1] * 20, dim=1):
        y, state = fused_eng.step(c, state)
        chunks.append(y)
    got = torch.cat(chunks, dim=1)
    max_abs = (got - ref).abs().max().item()
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)

    # Verify fused engine also runs through StaticKVCacheDecodeRunner.
    runner = StaticKVCacheDecodeRunner(fused_eng, max_len=64, use_graph=True)
    y_pre = runner.prefill(ids[:, :12].contiguous())
    outs = [y_pre]
    for pos in range(12, ids.size(1)):
        outs.append(runner.step_one(ids[:, pos : pos + 1].contiguous()).clone())
    got_g = torch.cat(outs, dim=1)
    g_abs = (got_g - ref).abs().max().item()
    torch.testing.assert_close(got_g, ref, atol=1e-4, rtol=1e-4)

    # 2) AED: packs cross_k / cross_v inside hoisted cond_gm.
    aed = FireRedStyleAEDDecoder(n_layers=2).to(dev).eval()
    tgt = torch.randint(256, (2, 24), device=dev)
    enc = torch.randn(2, 19, 64, device=dev)
    aed_eng = infergen.compile(aed, (tgt[:, :11].contiguous(), enc))
    fused_aed, aed_stats = ascend.fuse_ascend_engine(aed_eng)
    # All 2 layers' cross_k/cross_v share enc_out, so all 4 pack into 1 giant linear!
    assert aed_stats["packed_linear_cond"] == 1, aed_stats
    cond_lin_after = sum(
        1 for n in fused_aed.cond_gm.graph.nodes if n.target == torch.ops.aten.linear.default
    )
    assert cond_lin_after == 1, cond_lin_after
    ref_aed = aed(tgt, enc)
    y0, st = fused_aed.step(tgt[:, :8].contiguous(), None, enc)
    ys = [y0]
    for pos in range(8, tgt.size(1)):
        yi, st = fused_aed.step(tgt[:, pos : pos + 1].contiguous(), st)
        ys.append(yi)
    aed_abs = (torch.cat(ys, dim=1) - ref_aed).abs().max().item()
    torch.testing.assert_close(torch.cat(ys, dim=1), ref_aed, atol=1e-4, rtol=1e-4)
    print(
        f"[PASS] Ascend FX fusions: lin {before_lin}->{after_lin}, "
        f"rmsnorm={stats['rmsnorm_fused']}, max_abs={max_abs:.2e}, "
        f"graph_abs={g_abs:.2e}, aed_cond_packed={aed_stats['packed_linear_cond']}, "
        f"aed_abs={aed_abs:.2e}"
    )


def test_review_edge_cases(dev):
    torch.manual_seed(7)

    # 1) RMSNorm with eps=None must NOT be rewritten to eps=1e-6.
    class DefaultEpsRMSNormLM(nn.Module):
        def __init__(self, vocab=64, d=32):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.norm = nn.RMSNorm(d)  # eps=None by default
            self.head = nn.Linear(d, vocab, bias=False)

        def forward(self, ids):
            return self.head(self.norm(self.emb(ids)))

    m_eps = DefaultEpsRMSNormLM().to(dev).eval()
    ex = torch.randint(64, (2, 11), device=dev)
    eng_eps = infergen.compile(m_eps, (ex,))
    fused_eps, eps_stats = ascend.fuse_ascend_engine(eng_eps)
    assert eps_stats["rmsnorm_fused"] == 0, eps_stats

    # 2) StaticKVCacheDecodeRunner must reject unsupported slot kinds (e.g. latent).
    class _DummyEngine:
        slots = [("latent", "k_latent")]
        graph = eng_eps.graph

    try:
        StaticKVCacheDecodeRunner(_DummyEngine(), max_len=32, use_graph=False)
        raise AssertionError("Expected NotImplementedError for latent slot")
    except NotImplementedError:
        pass

    # 3) StaticKVCacheDecodeRunner input validation (prefill order, batch check, num_steps=0).
    lm = CosyQwenStyleLM(vocab=64, d_model=32, n_layers=1, n_q=4, n_kv=2).to(dev).eval()
    eng = infergen.compile(lm, (ex,))
    runner = StaticKVCacheDecodeRunner(eng, max_len=32, use_graph=False)
    try:
        runner.step_one(torch.zeros((2, 1), dtype=torch.long, device=dev))
        raise AssertionError("Expected RuntimeError when step_one called before prefill")
    except RuntimeError:
        pass

    pre = runner.prefill(ex[:, :6].contiguous())
    first = pre[:, -1].argmax(-1, keepdim=True)
    empty = runner.decode_tokens(first, num_steps=0)
    assert empty.shape == (2, 0), empty.shape
    try:
        runner.step_one(torch.zeros((1, 1), dtype=torch.long, device=dev))
        raise AssertionError("Expected ValueError on batch size mismatch")
    except ValueError:
        pass

    print("[PASS] Edge-case regressions (eps=None, latent rejection, runner guards)")

    # 4) LayerNorm, split, and eval-dropout positive/negative compiler rules.
    class LayerNormSplitDropoutLM(nn.Module):
        def __init__(self, vocab=64, d=32):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.ln = nn.LayerNorm(d)
            self.proj = nn.Linear(d, d * 2, bias=False)
            self.drop = nn.Dropout(0.1)
            self.head = nn.Linear(d, vocab, bias=False)

        def forward(self, ids):
            x = self.drop(self.ln(self.emb(ids)))
            a, b = self.proj(x).split(32, dim=-1)
            return self.head(a + b)

    m_ok = LayerNormSplitDropoutLM().to(dev).eval()
    eng_ok = infergen.compile(m_ok, (ex,))
    ref_ok = m_ok(ex)
    got_ok, _ = eng_ok.step(ex)
    torch.testing.assert_close(got_ok, ref_ok, atol=1e-4, rtol=1e-4)

    # Negative: split along time axis must be rejected.
    class BadTimeSplit(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(64, 16)

        def forward(self, ids):
            a, _ = self.emb(ids).split(4, dim=1)
            return a

    try:
        infergen.compile(BadTimeSplit().to(dev).eval(), (torch.randint(64, (2, 8), device=dev),))
        raise AssertionError("Expected Unsupported for time-axis split")
    except infergen.Unsupported:
        pass

    # Negative: training-mode dropout must be rejected.
    class BadTrainDropout(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(64, 16)

        def forward(self, ids):
            return F.dropout(self.emb(ids), p=0.1, training=True)

    try:
        infergen.compile(BadTrainDropout().to(dev).eval(), (ex,))
        raise AssertionError("Expected Unsupported for training-mode dropout")
    except infergen.Unsupported:
        pass

    print("[PASS] Compiler rules (layer_norm, split, eval-dropout positive & negative)")


def main():
    dev = get_device()
    print(f"Running Ascend adaptation tests on device: {dev}")
    test_gqa_expand_compat(dev)
    test_rmsnorm_and_window_fallback(dev)
    test_cross_attn_invariant_hoisting(dev)
    test_static_runner_gqa(dev)
    test_ascend_fx_fusions(dev)
    test_review_edge_cases(dev)
    print("ALL ASCEND ADAPTATION TESTS PASSED")


if __name__ == "__main__":
    main()
