import threading
import torch, operator, math
from . import runtime as rt

A = torch.ops.aten
_META_EXPORT_LOCK = threading.Lock()


class Unsupported(ValueError):
    pass


def require(ok, n):
    if not ok:
        raise Unsupported(n.format_node())


def shape(n):
    return tuple(getattr(n.meta.get("val"), "shape", ()))


def _rebind_module_tensors(gm, orig_params, orig_buffers, orig_device):
    """Rebind meta-exported parameters/buffers back to original device tensors."""
    for name, _ in list(gm.named_parameters(remove_duplicate=False)):
        if name in orig_params:
            parent_name, _, attr = name.rpartition(".")
            parent = gm.get_submodule(parent_name) if parent_name else gm
            parent._parameters[attr] = orig_params[name]
    for name, _ in list(gm.named_buffers(remove_duplicate=False)):
        if name in orig_buffers:
            parent_name, _, attr = name.rpartition(".")
            parent = gm.get_submodule(parent_name) if parent_name else gm
            parent._buffers[attr] = orig_buffers[name]
    # Handle any lifted constant attributes created during export.
    for n in gm.graph.nodes:
        if n.op == "get_attr":
            parts = n.target.split(".")
            obj = gm
            for pt in parts[:-1]:
                obj = getattr(obj, pt)
            val = getattr(obj, parts[-1])
            if isinstance(val, torch.Tensor) and val.device.type == "meta":
                if n.target in orig_params:
                    setattr(obj, parts[-1], orig_params[n.target])
                elif n.target in orig_buffers:
                    setattr(obj, parts[-1], orig_buffers[n.target])
                else:
                    raise Unsupported(
                        f"meta-exported get_attr '{n.target}' could not be rebound to {orig_device}"
                    )


def export(source, args):
    """Capture ATen graph with dynamic shapes.

    On Ascend NPU (torch_npu 2.10+), exporting directly on NPU tensors can
    cause torch.export to silently specialize dynamic dimensions (e.g. B, T)
    to constants. We therefore perform decoupled capture on meta tensors
    (zero memory copy) and rebind the resulting GraphModule back to the
    original NPU parameters and buffers.
    """
    if not hasattr(torch.export.Dim, "AUTO"):
        raise Unsupported(
            "InferGen requires PyTorch >= 2.5 (torch.export.Dim.AUTO); "
            "on Atlas A2/A3 please use torch & torch_npu >= 2.5 (e.g. CANN >= 8.0.RC3 / 8.5)."
        )
    def _dyn_spec(a):
        if a.ndim == 4:
            return {0: torch.export.Dim.AUTO, 2: torch.export.Dim.AUTO, 3: torch.export.Dim.AUTO}
        if a.ndim == 3 and a.is_floating_point():
            # Keep hidden/channel dim static for (B, S, D) conditioning tensors (e.g. Whisper enc_out).
            return {0: torch.export.Dim.AUTO, 1: torch.export.Dim.AUTO}
        return {i: torch.export.Dim.AUTO for i in range(a.ndim)}

    dims = tuple(_dyn_spec(a) for a in args)
    use_meta = any(a.device.type == "npu" for a in args) or any(
        p.device.type == "npu" for p in source.parameters()
    )
    if not use_meta:
        with torch.no_grad():
            return torch.export.export(
                source.eval(), args, dynamic_shapes=dims, strict=False
            ).module()

    orig_device = args[0].device
    orig_params = dict(source.named_parameters(remove_duplicate=False))
    orig_buffers = dict(source.named_buffers(remove_duplicate=False))
    saved_p, saved_b = {}, {}
    meta_p_map, meta_b_map = {}, {}
    orig_is_autocast = getattr(torch, "is_autocast_enabled", None)
    orig_autocast = getattr(torch, "autocast", None)

    def _safe_is_autocast_enabled(device_type=None):
        if device_type == "meta":
            return False
        if device_type is None:
            return orig_is_autocast()
        return orig_is_autocast(device_type)

    class _NoopCtx:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def _safe_autocast(device_type, *a, **kw):
        if device_type == "meta":
            enabled = kw.get("enabled", True if len(a) < 2 else a[1])
            if enabled:
                raise Unsupported(
                    "torch.autocast(device_type='meta', enabled=True) is not supported during meta export."
                )
            return _NoopCtx()
        return orig_autocast(device_type, *a, **kw)

    with _META_EXPORT_LOCK:
        try:
            for mod in source.modules():
                for k, v in list(mod._parameters.items()):
                    if v is not None:
                        saved_p[(mod, k)] = v
                        vid = id(v)
                        if vid not in meta_p_map:
                            meta_p_map[vid] = torch.nn.Parameter(
                                torch.empty(v.shape, dtype=v.dtype, device="meta"),
                                requires_grad=False,
                            )
                        mod._parameters[k] = meta_p_map[vid]
                for k, v in list(mod._buffers.items()):
                    if v is not None:
                        saved_b[(mod, k)] = v
                        vid = id(v)
                        if vid not in meta_b_map:
                            meta_b_map[vid] = torch.empty(
                                v.shape, dtype=v.dtype, device="meta"
                            )
                        mod._buffers[k] = meta_b_map[vid]
            meta_args = tuple(
                torch.empty(a.shape, dtype=a.dtype, device="meta") for a in args
            )
            if orig_is_autocast is not None:
                torch.is_autocast_enabled = _safe_is_autocast_enabled
            if orig_autocast is not None:
                torch.autocast = _safe_autocast
            with torch.no_grad():
                gm = torch.export.export(
                    source.eval(), meta_args, dynamic_shapes=dims, strict=False
                ).module()
        finally:
            if orig_is_autocast is not None:
                torch.is_autocast_enabled = orig_is_autocast
            if orig_autocast is not None:
                torch.autocast = orig_autocast
            for (mod, k), v in saved_p.items():
                mod._parameters[k] = v
            for (mod, k), v in saved_b.items():
                mod._buffers[k] = v
    _rebind_module_tensors(gm, orig_params, orig_buffers, orig_device)
    # Rewrite any device='meta' literal kwargs captured during meta export back to orig_device.
    for n in gm.graph.nodes:
        if "device" in n.kwargs and isinstance(n.kwargs["device"], torch.device) and n.kwargs["device"].type == "meta":
            new_kw = dict(n.kwargs)
            new_kw["device"] = orig_device
            n.kwargs = new_kw
    gm.recompile()
    return gm


def _extract_invariant_subgraph(root, cond_placeholders, invariant_nodes, tok_placeholders=()):
    """Build a standalone FX GraphModule computing step-invariant states once."""
    if not invariant_nodes:
        return None
    tok_set = set(tok_placeholders)
    cond_set = set(cond_placeholders)
    # Track which nodes transitively depend on token-time inputs (e.g. batch sym_size from tgt_ids).
    needed = set()
    batch_size_nodes = set()
    stack = list(invariant_nodes)
    while stack:
        node = stack.pop()
        if node in needed:
            continue
        if (
            node.op == "call_function"
            and node.target == A.sym_size.int
            and len(node.args) >= 2
            and node.args[1] == 0
            and node.args[0] not in cond_set
        ):
            # Rewrite batch-dim sym_size sourced from target tokens to read from cond_placeholders[0].
            batch_size_nodes.add(node)
            needed.add(node)
            continue
        needed.add(node)
        for inp in node.all_input_nodes:
            if inp in tok_set:
                raise Unsupported(
                    f"invariant state depends on token input {inp.name} via {node.format_node()}"
                )
            if inp not in needed:
                stack.append(inp)

    cond_g = torch.fx.Graph()
    env = {}
    for p in cond_placeholders:
        env[p] = cond_g.placeholder(p.name)
    for n in root.graph.nodes:
        if n in batch_size_nodes:
            env[n] = cond_g.call_function(
                A.sym_size.int, (env[cond_placeholders[0]], 0)
            )
        elif n in needed and n.op != "placeholder":
            env[n] = cond_g.node_copy(n, lambda x: env[x])
    cond_g.output(tuple(env[n] for n in invariant_nodes))
    cond_g.set_codegen(torch.fx.graph.CodeGen())
    cond_g.lint()
    return torch.fx.GraphModule(root, cond_g)


def compile(source, example, *, last=False):
    args = (example,) if isinstance(example, torch.Tensor) else tuple(example)
    if len(args) < 1 or args[0].ndim != 2:
        raise Unsupported("expected B,T token IDs")
    ids = args[0]
    t_len = ids.size(1)
    n_tok = 1
    if len(args) > n_tok:
        nxt = args[n_tok]
        if (
            nxt.dtype in (torch.int32, torch.int64)
            and nxt.shape == ids.shape
            and torch.equal(
                nxt, torch.arange(t_len, device=ids.device)[None].expand_as(ids)
            )
        ):
            n_tok += 1
    if len(args) > n_tok:
        nxt = args[n_tok]
        if (
            nxt.dtype == torch.bool
            and nxt.ndim == 4
            and nxt.shape == (ids.size(0), 1, t_len, t_len)
            and torch.equal(nxt, torch.ones_like(nxt).tril())
        ):
            n_tok += 1
    cond_args = args[n_tok:]
    for ci, c in enumerate(cond_args):
        if any(d == t_len for d in c.shape[1:]):
            raise Unsupported(
                f"conditioning arg {ci} shape {tuple(c.shape)} collides with target length T={t_len}; "
                "use a distinct example length for conditioning tensors"
            )
    if n_tok > 3:
        raise Unsupported("expected at most 3 token-time inputs (ids, pos, mask)")
    return lower(export(source, args), last, n_tok=n_tok)


def lower(root, last=False, n_tok=None):
    # Input ABI: token ids, optional absolute positions, optional dense causal mask,
    # and optional trailing step-invariant conditioning tensors (e.g. encoder outputs).
    g = root.graph
    inputs = [n for n in g.nodes if n.op == "placeholder"]
    if n_tok is None:
        n_tok = len(inputs)
    tok_inputs = inputs[:n_tok]
    cond_inputs = inputs[n_tok:]
    if n_tok == 3:
        for user in tok_inputs[2].users:
            require(
                user.target
                in (
                    A.scaled_dot_product_attention.default,
                    "_guards_fn",
                    A._assert_tensor_metadata.default,
                ),
                user,
            )
    from .latent import packed, reference
    from .moe import recognize

    local = set()
    for n in g.nodes:
        if n.target == A.cumsum.default and n.args[0].target == A.histc.default:
            try:
                local.update(recognize(n, tok_inputs))
            except (IndexError, TypeError, AttributeError, ValueError) as err:
                raise Unsupported(n.format_node()) from err
    t = str(shape(tok_inputs[0])[1])
    require(not t.isdigit(), tok_inputs[0])
    axes = {n.name: [i for i, d in enumerate(shape(n)) if str(d) == t] for n in g.nodes}
    out = next(n for n in g.nodes if n.op == "output")
    (result,) = out.args[0]
    for n in list(g.nodes):
        if n.target in ("_guards_fn", A._assert_tensor_metadata.default):
            g.erase_node(n)
    with g.inserting_after(inputs[-1]):
        state = g.placeholder("state")
    slots = []
    updates = []
    histories = {}
    invariants = {}
    invariant_nodes = []

    def call(fn, *a):
        return g.call_function(fn, a)

    def store(key, fn, *a):
        old = call(operator.getitem, state, len(slots))
        slots.append(key)
        pair = call(fn, old, *a)
        updates.append(call(operator.getitem, pair, 1))
        return call(operator.getitem, pair, 0)

    def hoist_invariant(n):
        if n not in invariants:
            old = call(operator.getitem, state, len(slots))
            slots.append(("invariant", n.name))
            updates.append(old)
            invariants[n] = old
            invariant_nodes.append(n)
        return invariants[n]

    def axis(n):
        ax = axes[n.name]
        require(len(ax) == 1, n)
        return ax[0]

    def kv(n, w):
        require(axis(n) == 2 and len(shape(n)) == 4, n)
        key = (n, w)
        if key not in histories:
            histories[key] = store(("history", n.name, w), rt.history, n, w)
        return histories[key]

    def unwrap(n):
        if n.target != A.reshape.default or n.args[0].target != A.expand.default:
            return n
        x = n.args[0]
        s = shape(x)
        if len(s) != 5 or axis(x) != 3:
            return n
        y = x.args[0]
        while (
            y.target == A.slice.Tensor
            and len(y.args) >= 4
            and y.args[2:4] == (0, 9223372036854775807)
        ):
            y = y.args[0]
        if (
            y.target == A.unsqueeze.default
            and y.args[1] == 2
            and shape(n)[1] == s[1] * s[2]
        ):
            return y.args[0]
        return n

    for n in list(g.nodes):
        if n in local:
            continue
        a = n.args
        fn = n.target
        with g.inserting_before(n):
            if fn == A.scaled_dot_product_attention.default:
                q, k, v = a[:3]
                mask = a[3] if len(a) > 3 else None
                is_causal_flag = len(a) > 5 and bool(a[5])
                if not axes[k.name] and not axes[v.name]:
                    # Encoder-decoder cross-attention: K/V are independent of target time axis T.
                    require(
                        (len(a) < 5 or a[4] == 0)
                        and mask is None
                        and not is_causal_flag,
                        n,
                    )
                    require(axis(q) == 2 and len(shape(q)) == 4, q)
                    ku = unwrap(k)
                    vu = unwrap(v)
                    k_cached = hoist_invariant(ku)
                    v_cached = hoist_invariant(vu)
                    y = call(
                        rt.cross_attend,
                        q,
                        k_cached,
                        v_cached,
                        n.kwargs.get("scale"),
                    )
                else:
                    require(
                        (len(a) < 5 or a[4] == 0)
                        and (
                            (is_causal_flag and mask is None)
                            or (n_tok == 3 and mask is tok_inputs[2])
                        ),
                        n,
                    )
                    require(axis(q) == 2 and len(shape(q)) == 4, q)
                    from .latent import match, packed, reference

                    rule = match(k, v)
                    if rule:
                        x, r, w, h, dk, dv = rule
                        require(axis(x) == 1 and axis(r) == 2, n)
                        z = store(
                            ("latent", x.name, shape(x)[-1] + shape(r)[-1]),
                            packed,
                            x,
                            r,
                        )
                        y = call(
                            reference, q, z, w, h, dk, dv, n.kwargs.get("scale")
                        )
                    else:
                        y = call(
                            rt.attend,
                            q,
                            kv(unwrap(k), None),
                            kv(unwrap(v), None),
                            n.kwargs.get("scale"),
                            None,
                        )
            elif fn == A.matmul.default and a[0].target == A.tril.default:
                tri, v = a
                score = tri.args[0]
                require(len(tri.args) == 1 and score.target == A.matmul.default, n)
                q, kt = score.args
                require(kt.target == A.transpose.int and kt.args[1:] == (-1, -2), n)
                k = kt.args[0]
                require(all(axis(z) == len(shape(z)) - 2 for z in (q, k, v)), n)
                y = store(("summary", n.name), rt.contraction, q, k, v)
            elif fn == A.conv1d.default:
                x, w = a[:2]
                width = shape(w)[-1] - 1
                pad = x.args[1] if x.target == A.pad.default else ()
                if (
                    len(pad) == 2
                    and pad[0] == width > 0
                    and pad[1] == 0
                    and len(x.args) == 2
                    and axis(x.args[0]) == 2
                    and all(list(i) == [j] for i, j in zip(a[3:6], [1, 0, 1]))
                ):
                    y = store(
                        ("window", x.name, pad[0]),
                        rt.conv,
                        x.args[0],
                        w,
                        a[2] if len(a) > 2 else None,
                        a[6] if len(a) > 6 else 1,
                        pad[0],
                    )
                else:
                    # Pattern 2 (HF Lfm2ShortConv / Mamba): conv1d(x, padding=[K-1]) + slice(dim=2, 0, T)
                    users = list(n.users)
                    u = users[0] if len(users) == 1 else None
                    require(
                        width > 0
                        and axis(x) == 2
                        and all(list(i) == [j] for i, j in zip(a[3:6], [1, width, 1]))
                        and u is not None
                        and u.target == A.slice.Tensor
                        and len(u.args) >= 4
                        and u.args[1] % len(shape(n)) == 2
                        and u.args[2] in (0, None)
                        and str(shape(u)[2]) == str(shape(x)[2]),
                        n,
                    )
                    y = store(
                        ("window", n.name, width),
                        rt.conv,
                        x,
                        w,
                        a[2] if len(a) > 2 else None,
                        a[6] if len(a) > 6 else 1,
                        width,
                    )
                    y.meta.update(u.meta)
                    axes[y.name] = axes[u.name]
                    u.replace_all_uses_with(y)
                    g.erase_node(u)
                    g.erase_node(n)
                    if result is u:
                        result = y
                    continue
            elif fn == A.cumsum.default and a[1] % len(shape(a[0])) == axis(a[0]):
                y = store(("carry", n.name), rt.scan, a[0], a[1], n.kwargs.get("dtype"))
            else:
                continue
        y.meta.update(n.meta)
        axes[y.name] = axes[n.name]
        n.replace_all_uses_with(y)
        g.erase_node(n)
        if result is n:
            result = y
    if last and result.target == A.linear.default:
        with g.inserting_before(result):
            z = call(A.slice.Tensor, result.args[0], 1, -1, 9223372036854775807)
            z.meta.update(result.args[0].meta)
            axes[z.name] = [1]
            result.args = (z,) + result.args[1:]
    out.args = ((result, tuple(updates)),)
    cond_gm = None
    if invariant_nodes:
        # Must extract before DCE, since hoisting detached these nodes from output.
        cond_gm = _extract_invariant_subgraph(
            root, cond_inputs, invariant_nodes, tok_inputs
        )
    g.eliminate_dead_code()
    if invariant_nodes:
        for p in cond_inputs:
            require(len(p.users) == 0, p)
            g.erase_node(p)
        g.eliminate_dead_code()
    for n in g.nodes:
        if (
            n in local
            or n.op != "call_function"
            or n.target
            in (
                operator.getitem,
                operator.add,
                operator.sub,
                operator.mul,
                operator.floordiv,
                operator.truediv,
                operator.mod,
                rt.attend,
                rt.cross_attend,
                rt.history,
                packed,
                reference,
                rt.scan,
                rt.conv,
                rt.contraction,
            )
        ):
            continue
        parts = str(n.target).split(".")
        op = parts[1] if len(parts) > 1 else parts[0]
        a = n.args
        if op == "sym_size":
            dim_idx = a[1] % len(shape(a[0])) if shape(a[0]) else a[1]
            if dim_idx not in axes[a[0].name]:
                continue
            require(
                all(
                    u in local
                    or u.target in (A.view.default, A.reshape.default, A.expand.default)
                    for u in n.users
                ),
                n,
            )
            continue
        if (
            op
            in "embedding add mul sub pow rsqrt silu relu gelu tanh sigmoid neg to cos sin unsqueeze transpose contiguous clone".split()
        ):
            continue
        if op in ("view", "reshape", "expand", "flatten"):
            require(
                (
                    op == "expand"
                    and len(shape(a[0])) == len(shape(n))
                    and len(axes[n.name]) == 1
                    and axes[a[0].name] == axes[n.name]
                )
                or (
                    len(axes[a[0].name]) == len(axes[n.name]) == 1
                    and str(math.prod(shape(a[0])[: axis(a[0])]))
                    == str(math.prod(shape(n)[: axis(n)]))
                    and op in ("view", "reshape")
                )
                or (len(shape(a[0])) == 5 and axis(a[0]) == 3 and axis(n) == 2)
                or axes[a[0].name] == axes[n.name]
                and (
                    not axes[n.name]
                    or tuple(map(str, shape(n)[: axis(n)]))
                    == tuple(map(str, shape(a[0])[: axis(n)]))
                    or len(shape(a[0])) == 5
                ),
                n,
            )
        elif op in ("split_with_sizes", "split", "chunk"):
            dim = a[2] if len(a) > 2 else 0
            require(dim % len(shape(a[0])) != axis(a[0]), n)
        elif op in ("rms_norm", "layer_norm"):
            require(axis(a[0]) < len(shape(a[0])) - len(a[1]), n)
        elif op == "dropout":
            require(len(a) >= 3 and a[2] is False, n)
        elif op == "linear":
            require(axis(a[0]) != len(shape(a[0])) - 1, n)
        elif op == "mean":
            require(axis(a[0]) not in [d % len(shape(a[0])) for d in a[1]], n)
        elif op == "cat":
            require((a[1] if len(a) > 1 else 0) % len(shape(n)) != axis(n), n)
        elif op == "slice":
            require(
                n.name not in axes
                or tuple(map(str, shape(n))) == tuple(map(str, shape(a[0])))
                or (axes[a[0].name] and a[1] % len(shape(a[0])) != axis(a[0])),
                n,
            )
        elif op == "matmul":
            require(not axes[a[0].name] and axis(a[1]) == len(shape(a[1])) - 1, n)
        else:
            raise Unsupported(n.format_node())
    g.set_codegen(torch.fx.graph.CodeGen())
    g.lint()
    gm = torch.fx.GraphModule(root, g)
    return rt.Engine(gm, slots, axes, n_tok, cond_gm=cond_gm, n_cond=len(cond_inputs))
