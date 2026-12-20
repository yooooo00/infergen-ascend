import os, torch, time, statistics, infergen
from torch import nn
from torch.nn import functional as F
from infergen.ascend import get_device, synchronize


class Loops(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(257, 32)
        self.proj = nn.Linear(32, 32)
        self.conv = nn.Conv1d(32, 32, 5, groups=32)
        self.out = nn.Linear(32, 257)

    def forward(self, ids):
        x = self.emb(ids)
        for _ in range(2):
            u = self.conv(F.pad(x.transpose(1, 2), (4, 0))).transpose(1, 2)
            k = self.proj(u)[:, None]
            v = x[:, None]
            q = k * 0.2
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            b = F.scaled_dot_product_attention(a, k, v, is_causal=True)
            s = (q @ k.transpose(-1, -2)).tril() @ v
            x = x + 0.01 * u.cumsum(1) + (a + b + s * 0.001).transpose(1, 2).flatten(2)
            if not os.getenv("RAW"):
                x = F.rms_norm(x, (32,))
        return self.out(x)


@torch.inference_mode()
def main():
    torch.manual_seed(321)
    dev = get_device()
    prefix_len = int(os.getenv("INFERGEN_TEST_PREFIX_LEN", "4096"))
    total_len = prefix_len + 64
    batch = int(os.getenv("INFERGEN_TEST_BATCH", "8"))
    if dev.type == "cuda" and "INFERGEN_TEST_PREFIX_LEN" not in os.environ:
        vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024**3)
        if vram_gb < 6.0:
            prefix_len = 1024
            total_len = prefix_len + 64
    m = Loops().to(dev).eval()
    x = torch.randint(257, (batch, total_len), device=dev)
    x[:, :prefix_len] = x[:1, :prefix_len].clone()
    if os.getenv("DOUBLE"):
        m = m.double()
    e = infergen.compile(m, x[:3, :23].contiguous())
    print(e.slots)
    assert len(e.slots) == 10

    def once(hit):
        for i in range(batch):
            e.submit(i, prefix if hit else ())
        if not hit:
            e.batch({i: x[i, :prefix_len] for i in range(batch)})
        out = e.batch({i: x[i, prefix_len:] for i in reversed(range(batch))})
        for i in range(batch):
            e.finish(i)
        return torch.stack([out[i] for i in range(batch)])

    for length in [min(512, prefix_len), prefix_len]:
        e.submit("src")
        e.batch({"src": x[0, :length]})
        prefix = e.save("src")
        e.finish("src")
        cache = e.prefixes[prefix][1]
        print(
            "bytes",
            length,
            [(key[0], t.numel() * t.element_size()) for key, t in zip(e.slots, cache)],
        )
        assert cache[2].data_ptr() != cache[7].data_ptr()
    ref = m(x)[:, prefix_len:]
    times = {}
    print("max logits", float(ref.abs().max()))
    baseline = once(False)
    restored = once(True)
    print("prefix delta", float((baseline - restored).abs().max()))
    torch.testing.assert_close(restored, baseline, atol=1e-5, rtol=1e-5)
    for hit in (False, True):
        durations = []
        for _ in range(6):
            synchronize(dev)
            start = time.perf_counter()
            y = once(hit)
            synchronize(dev)
            durations.append(time.perf_counter() - start)
        print("hit", hit, "seconds", durations, "max", float((ref - y).abs().max()))
        torch.testing.assert_close(ref, y, rtol=1e-4, atol=1e-4)
        times[hit] = statistics.median(durations[1:])
    e.submit("live", prefix)
    e.clear_prefixes()
    assert not e.prefixes
    torch.testing.assert_close(
        e.batch({"live": x[0, prefix_len:]})["live"], ref[0], atol=1e-4, rtol=1e-4
    )
    e.finish("live")
    assert not e.streams
    print("PASS prefix speedup", times[False] / times[True])


main()
