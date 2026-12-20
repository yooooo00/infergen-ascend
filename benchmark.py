"""Single-device benchmark with deterministic synthetic input and timing-only output."""

import argparse, os, time, statistics, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
import infergen
from infergen.ascend import get_device, has_npu, synchronize

DEV = get_device()
DEV_STR = str(DEV)

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", type=Path)
parser.add_argument(
    "mode", choices=["plain", "mapped", "fused", "nograph", "graph", "native"]
)
args = parser.parse_args()
if not args.checkpoint.is_dir():
    parser.error("Provide a local checkpoint directory")
path = str(args.checkpoint.resolve())
mode = args.mode
os.environ["FUSIONS"] = "0" if mode == "mapped" else "1"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
torch.manual_seed(73)
N = 32
tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
rows = [
    tok.encode((f"Synthetic sequence {i}. " * 1024), add_special_tokens=False)[:1024]
    for i in range(4)
]
assert all(len(x) == 1024 for x in rows)


class Train(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.net = m

    def forward(self, ids, pos, mask):
        return self.net(
            ids, position_ids=pos, attention_mask=mask, use_cache=False
        ).logits


class NoCache(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.net = m

    def forward(self, ids, pos):
        return self.net(ids, position_ids=pos, use_cache=False).logits


def measure(stage, run):
    times = []
    for i in range(4):
        synchronize(DEV)
        t = time.perf_counter()
        out = run()
        synchronize(DEV)
        dt = time.perf_counter() - t
        if isinstance(out, torch.Tensor):
            out = out.tolist()
        assert len(out) == 4 and all(len(v) == N for v in out)
        times.append(dt)
    print(stage, "seconds", times[1:], "tokens/s", 128 / statistics.median(times[1:]))


def engine():
    from vllm import LLM, SamplingParams

    if mode == "nograph":
        opts = {"compilation_config": {"cudagraph_mode": "NONE"}}
        if has_npu():
            opts = {"enforce_eager": True}
    else:
        opts = {}
    if mode != "native":
        from infergen.engine import register

        opts["hf_overrides"] = register(path)
    llm = LLM(
        model=path,
        dtype="bfloat16",
        max_model_len=4096,
        max_num_seqs=4,
        max_num_batched_tokens=4096,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        enforce_eager=mode in ["mapped", "fused"] or opts.pop("enforce_eager", False),
        gpu_memory_utilization=0.85,
        seed=0,
        generation_config="vllm",
        **opts,
    )
    sp = SamplingParams(temperature=0, max_tokens=N, ignore_eos=True, detokenize=False)
    prompts = [dict(prompt_token_ids=x) for x in rows]

    def run(b):
        return [
            list(o.outputs[0].token_ids)
            for i in range(0, 4, b)
            for o in llm.generate(prompts[i : i + b], sp, use_tqdm=False)
        ]

    for b in [1, 4]:
        measure(mode + str(b), lambda: run(b))


if mode in ["mapped", "fused", "graph", "nograph", "native"]:
    engine()


@torch.inference_mode()
def plain():
    from infergen import normalize

    m = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(DEV).eval()
    x = torch.tensor(rows, device=DEV)

    def read(ids):
        return m(input_ids=ids, use_cache=False, logits_to_keep=1).logits

    def run(stage, b):
        results = []
        for z in x.split(b):
            state = None
            out = []
            for j in range(N):
                if stage.startswith("auto"):
                    y, state = e.step(z, state)
                else:
                    y = fn(z)
                tok = y[:, -1].argmax(-1, keepdim=True)
                out.append(tok)
                z = tok if stage.startswith("auto") else torch.cat([z, tok], 1)
            results.append(torch.cat(out, 1))
        return torch.cat(results)

    if mode == "plain":
        sample = torch.arange(17, device=DEV)[None].repeat(2, 1)
        if any(isinstance(a, torch.nn.Conv1d) for a in m.modules()):
            e = normalize.compile(NoCache(m), (sample, sample.clone()), last=True)
        else:
            mask = torch.ones(2, 1, 17, 17, device=DEV, dtype=torch.bool).tril()
            e = infergen.compile(Train(m), (sample, sample.clone(), mask), last=True)
        measure("auto1", lambda: run("auto1", 1))
        measure("auto4", lambda: run("auto4", 4))
        fn = read
        measure("full", lambda: run("full", 1))
    fn = torch.compile(read, dynamic=True, fullgraph=True)
    measure("compiled", lambda: run("compiled", 1))


if mode == "plain":
    plain()
