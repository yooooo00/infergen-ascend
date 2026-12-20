"""Lower a functional producer plan to paged engine attention. TP=1."""

import operator, time, torch, os
from torch import nn
from . import compile, runtime, shape, A, require, Unsupported
from .ascend import get_device
from vllm.compilation.decorators import support_torch_compile
from vllm.model_executor.layers.attention.attention import Attention
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.layernorm import RMSNorm
from transformers import AutoModelForCausalLM


class Source(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, ids, pos, mask):
        return self.net(
            ids, position_ids=pos, attention_mask=mask, use_cache=False
        ).logits


class Paged(nn.Module):
    def __init__(self, index, q, k, scale, config):
        super().__init__()
        h, d = map(int, (shape(q)[1], shape(q)[3]))
        kv = int(shape(k)[1])
        self.d = d
        self.h = h
        self.op = Attention(
            h,
            d,
            scale or d**-0.5,
            num_kv_heads=kv,
            cache_config=config.cache_config,
            prefix=f"graph.layers.{index}.attn",
        )

    def forward(self, q, k, v, pos=None):
        def flat(x):
            return x.transpose(1, 2).flatten(2).squeeze(0)

        q, k = flat(q), flat(k)
        if pos is not None:
            q, k = self.rotary(pos[0], q, k)
        return self.op(q, k, flat(v)).view(1, -1, self.h, self.d).transpose(1, 2)


def pack(gm):
    g = gm.graph
    groups = {}
    for n in g.nodes:
        if n.target == A.linear.default:
            groups.setdefault(n.args[0], []).append(n)
    count = 0
    for x, ls in groups.items():
        if len(ls) < 2 or len(set(len(z.args) for z in ls)) != 1:
            continue
        if not all(all(a.op == "get_attr" for a in z.args[1:]) for z in ls):
            continue
        args = [x]
        sizes = []
        with g.inserting_before(ls[0]):
            for i in range(1, len(ls[0].args)):
                vs = [gm.get_parameter(z.args[i].target) for z in ls]
                sizes = [v.size(0) for v in vs]
                name = f"packed_{count}_{i}"
                gm.register_parameter(
                    name, nn.Parameter(torch.cat(vs, 0), requires_grad=False)
                )
                args.append(g.get_attr(name))
            fused = g.call_function(A.linear.default, tuple(args))
            parts = g.call_function(torch.split, (fused, sizes, -1))
            for i, z in enumerate(ls):
                z.replace_all_uses_with(g.call_function(operator.getitem, (parts, i)))
        count += 1
    g.eliminate_dead_code()
    return count


def norms(gm):
    g = gm.graph
    count = 0
    for n in list(g.nodes):
        if n.target != A.mul.Tensor:
            continue
        w, y = n.args
        if (
            not isinstance(w, torch.fx.Node)
            or w.op != "get_attr"
            or not isinstance(y, torch.fx.Node)
            or y.target != A.to.dtype
        ):
            continue
        u = y.args[0]
        if u.target != A.mul.Tensor:
            continue
        a, b = u.args
        if a.target != A.to.dtype or b.target != A.rsqrt.default:
            continue
        plus = b.args[0]
        avg = plus.args[0]
        p = avg.args[0]
        if (
            plus.target != A.add.Tensor
            or avg.target != A.mean.dim
            or list(avg.args[1]) != [-1]
            or p.target != A.pow.Tensor_Scalar
            or p.args != (a, 2)
        ):
            continue
        weight = gm.get_parameter(w.target)
        name = f"norm_{count}"
        mod = RMSNorm(weight.numel(), eps=plus.args[1])
        mod.weight = weight
        gm.add_module(name, mod)
        with g.inserting_before(n):
            n.replace_all_uses_with(g.call_module(name, (a.args[0],)))
        count += 1
    g.eliminate_dead_code()
    return count


from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.activation import SiluAndMul


def half_rotate(n):
    # Match x*cos + concat(-x[half:],x[:half])*sin.
    while n.target == A.slice.Tensor and n.args[2:] == (0, 9223372036854775807):
        n = n.args[0]
    if n.target != A.add.Tensor:
        return None
    l, r = n.args
    if l.target != A.mul.Tensor or r.target != A.mul.Tensor:
        return None
    x, cos = l.args
    cat, sin = r.args
    if cat.target != A.cat.default or cat.args[1] != -1 or len(cat.args[0]) != 2:
        return None
    neg, lo = cat.args[0]
    hi = neg.args[0]
    if (
        neg.target != A.neg.default
        or lo.target != A.slice.Tensor
        or hi.target != A.slice.Tensor
    ):
        return None
    d = int(shape(x)[-1])
    if lo.args != (x, 3, 0, d // 2) or hi.args != (x, 3, d // 2, 9223372036854775807):
        return None

    def trig(z, op):
        if z.target != A.unsqueeze.default or z.args[1] != 1:
            return None
        z = z.args[0]
        while z.target in (A.to.dtype, A.to.dtype_layout):
            z = z.args[0]
        if z.target == A.mul.Tensor and z.args[1] == 1.0:
            z = z.args[0]
        return z.args[0] if z.target == op else None

    orig = trig(cos, A.cos.default)
    if orig is None or orig != trig(sin, A.sin.default):
        return None
    return x, orig


def fuse_ops(gm, config):
    g = gm.graph
    counts = [0, 0, 0]
    pos = [n for n in g.nodes if n.op == "placeholder"][1]
    for n in list(g.nodes):
        if n.op == "call_module" and isinstance(gm.get_submodule(n.target), Paged):
            q, k, v = n.args
            qa, ka = half_rotate(q), half_rotate(k)
            if not qa or not ka or qa[1] != ka[1]:
                continue
            mod = gm.get_submodule(n.target)
            cfg = config.model_config.hf_config
            mod.rotary = get_rope(
                mod.d, cfg.max_position_embeddings, rope_parameters=cfg.rope_parameters
            )
            n.args = (qa[0], ka[0], v, pos)
            counts[0] += 1
        if (
            n.target == A.mul.Tensor
            and getattr(n.args[0], "target", None) == A.silu.default
        ):
            gate, up = n.args[0].args[0], n.args[1]
            if (
                gate.target != operator.getitem
                or up.target != operator.getitem
                or gate.args[0] != up.args[0]
            ):
                continue
            parts = gate.args[0]
            sizes = parts.args[1]
            if (
                gate.args[1] != 0
                or up.args[1] != 1
                or len(sizes) != 2
                or sizes[0] != sizes[1]
            ):
                continue
            name = f"act_{counts[1]}"
            gm.add_module(name, SiluAndMul())
            with g.inserting_before(n):
                n.replace_all_uses_with(g.call_module(name, (parts.args[0],)))
            counts[1] += 1
    g.eliminate_dead_code()
    for n in list(g.nodes):
        if n.op != "call_module" or not isinstance(gm.get_submodule(n.target), RMSNorm):
            continue
        a = n.args[0]
        if (
            a.target != A.add.Tensor
            or len(a.users) != 2
            or a.args[1].target != A.linear.default
        ):
            continue
        (other,) = [x for x in a.users if x != n]
        if other.target != A.add.Tensor:
            continue
        with g.inserting_before(n):
            pair = g.call_module(n.target, (a.args[1], a.args[0]))
            y = g.call_function(operator.getitem, (pair, 0))
            res = g.call_function(operator.getitem, (pair, 1))
        n.replace_all_uses_with(y)
        other.replace_input_with(a, res)
        g.erase_node(n)
        counts[2] += 1
    g.eliminate_dead_code()
    print("FUSIONS", counts, flush=True)


def paged(plan, config):
    gm = plan.graph
    g = gm.graph
    count = 0
    out = next(n for n in g.nodes if n.op == "output")
    head = out.args[0][0]
    require(head.target == A.linear.default and len(head.args) == 2, head)
    weight = gm.get_parameter(head.args[1].target)
    out.args = (head.args[0],)
    for n in list(g.nodes):
        if n.target != runtime.attend:
            continue
        q, k, v, scale, w = n.args
        require(w is None, n)
        k, v = [z.args[0].args[1] for z in (k, v)]
        name = f"paged_{count}"
        gm.add_module(name, Paged(count, q, k, scale, config))
        with g.inserting_before(n):
            new = g.call_module(name, (q, k, v))
        n.replace_all_uses_with(new)
        g.erase_node(n)
        count += 1
    g.eliminate_dead_code()
    if not count or any(
        n.target in (runtime.history, runtime.scan, runtime.conv, runtime.contraction)
        for n in g.nodes
    ):
        raise Unsupported("unmapped states")
    fused = rms = 0
    if os.getenv("FUSIONS", "1") == "1":
        fused = pack(gm)
        rms = norms(gm)
        fuse_ops(gm, config)
    g.lint()
    print("MAPPED", count, fused, rms, flush=True)
    return torch.fx.GraphModule(gm, g), weight


@support_torch_compile(dynamic_arg_dims={"input_ids": 0, "positions": 0})
class Execute(nn.Module):
    def __init__(self, *, vllm_config, graph):
        super().__init__()
        self.graph = graph

    def forward(self, input_ids, positions):
        return self.graph(input_ids[None], positions[None], None, None)[0]


class Generated(nn.Module):
    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        path = vllm_config.model_config.model
        dev = get_device()
        net = AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        ).to(dev).eval()
        self.embedding = net.get_input_embeddings()
        ids = torch.arange(17, device=dev)[None].repeat(2, 1)
        mask = torch.ones(2, 1, 17, 17, device=dev, dtype=torch.bool).tril()
        start = time.monotonic()
        plan = compile(Source(net), (ids, ids.clone(), mask))
        graph, w = paged(plan, vllm_config)
        print("LOWERING_SECONDS", time.monotonic() - start, flush=True)
        self.model = Execute(vllm_config=vllm_config, graph=graph)
        vocab, width = w.shape
        self.lm_head = ParallelLMHead(vocab, width)
        self.lm_head.weight[:vocab].copy_(w)
        self.logits_processor = LogitsProcessor(vocab)

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        return self.model(input_ids, positions)

    def embed_input_ids(self, input_ids):
        return self.embedding(input_ids)

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights):
        # Graph parameters are bound to materialized checkpoint tensors during export.
        return set(dict(self.named_parameters()))
