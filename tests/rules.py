import infergen, torch
from torch import nn
from torch.nn import functional as F
from infergen.ascend import get_device


class Mixed(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(97, 16)
        self.conv = nn.Conv1d(16, 16, 4, groups=16)
        self.head = nn.Linear(16, 97)

    def forward(self, ids):
        x = self.emb(ids)
        u = self.conv(F.pad(x.transpose(1, 2), (3, 0))).transpose(1, 2)
        x = x + u + 0.001 * torch.cumsum(u, 1)
        k = x.unsqueeze(1)
        v = u.unsqueeze(1)
        q = k * 0.125
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        b = F.scaled_dot_product_attention(a, k, v, is_causal=True)
        c = (q @ k.transpose(-1, -2)).tril() @ v
        return self.head((a + b + c * 0.01).transpose(1, 2).flatten(2))


class Unsafe(nn.Module):
    def forward(self, x):
        return x.float().mean(1, keepdim=True)


@torch.no_grad()
def test():
    torch.manual_seed(101)
    torch.set_num_threads(1)
    dev = get_device()
    m = Mixed().to(dev).eval()
    x = torch.randint(97, (3, 364), device=dev)
    e = infergen.compile(m, x[:, :17].contiguous())
    print(e.slots)
    assert len(e.slots) == 5
    ref = m(x)
    s = None
    pieces = []
    for t in x.split([11, 97] + 256 * [1], 1):
        out, s = e.step(t, s)
        pieces.append(out)
    y = torch.cat(pieces, 1)
    torch.testing.assert_close(y, ref, atol=2e-5, rtol=2e-5)
    print(
        "max_abs", (y - ref).abs().max().item(), "states", [list(u.shape) for u in s[1]]
    )
    e.submit("a")
    e.batch({"a": x[0, :80]})
    prefix = e.save("a")
    e.submit("b", prefix)
    e.submit("c")
    e.batch({"c": x[2, :80]})
    o = e.batch({"b": x[1, 80:140], "c": x[2, 80:140], "a": x[0, 80:140]})
    e.finish("c")
    e.submit("c", prefix)
    o["repeat"] = e.batch({"c": x[1, 80:140]})["c"]
    for key, i in [("a", 0), ("b", 1), ("repeat", 1), ("c", 2)]:
        seq = torch.cat([x[2 if i == 2 else 0, :80], x[i, 80:140]])
        torch.testing.assert_close(o[key], m(seq[None])[0, 80:], atol=2e-5, rtol=2e-5)
    try:
        infergen.compile(Unsafe(), x)
    except infergen.Unsupported:
        pass
    else:
        raise AssertionError("unsafe reduction accepted")
    print("PASS mixed restore, reorder, reuse, shared KV, unsafe reduction")


test()
