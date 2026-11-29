"""does the routing ladder's energy change on a real model's router logits instead of random ones?

run from the repo root (kernels built: uv run python -m scripts.build_kernels), default clocks:
    uv run python experiments/moe_model/real_logits.py dump      # ~1 min: router logits of real text -> data/
    uv run python experiments/moe_model/real_logits.py ladder    # ~30 min: the ladder on 3 inputs, as run_all does

dump: real-text prefills (wikitext-2 test) through the model, with a hook on every MoE layer's router linear;
every layer's logits are kept, as fp32 (the model computes them in bf16, so they are bf16 values).

ladder: the MoE routing ladder (the same variants as the clock sweeps, keb.runner.run_sweep, CUDA graphs,
heat soak, rounds) at a 256 MB and a 16 MB shape with E = the model's experts, on these inputs:
  random         randn, as in the whole study
  random_scaled  randn with the real logits' mean and standard deviation (separates scale from structure)
  real           rows drawn at random from the dumped logits
  random_bf16    random_scaled rounded to bf16 (so the low 16 bits of each fp32 are zero, as in real)
  real_fullbits  real with its low 16 bits filled with random bits (real values to within a bf16 step)
the last two separate the bits from the values: real logits were cheaper than random ones (run_all's default
inputs, the first three), and they differ both in their values and in having the low 16 bits zero. if
random_bf16 is as cheap as real and real_fullbits as dear as random, it is the bits:
    uv run python experiments/moe_model/real_logits.py ladder --inputs random,random_bf16,real,real_fullbits
one CSV per input in experiments/moe_model/results/, in the study's CSV format (scripts/report.py can't group
them, so compare them with the summary this prints).
"""

import argparse
import datetime
import fnmatch
import statistics
from collections import defaultdict

import torch

from common import DATA, DEFAULT_MODEL, RESULTS, describe, load_model, moe_info, prompts
from keb.energy import GpuEnergyMeter
from keb.results import ResultsWriter, git_version
from keb.runner import run_sweep
from keb.workloads.moe import MoeWorkload, topk


def logits_file(model_name):
    return DATA / f"router_logits_{model_name.split('/')[-1]}.pt"


def dump(a):
    model, tok = load_model(a.model)
    info = moe_info(model)
    print(describe(model, info))
    got = defaultdict(list)

    def keep(i):
        # the router's input is the hidden states; recompute its logits with its linear layer, since what a
        # router returns differs between models and transformers versions (logits, or a tuple)
        lin = info["linears"][i]
        return lambda m, inp, out: got[i].append(
            lin(inp[0].reshape(-1, inp[0].shape[-1])).detach().reshape(-1, info["E"]).float().cpu())
    hooks = [r.register_forward_hook(keep(i)) for i, r in enumerate(info["routers"])]
    B, P = (int(v) for v in a.prefill.lower().split("x"))
    with torch.inference_mode():
        for b in range(a.batches):
            model(input_ids=prompts(tok, B, P, a.text, offset=b * B * P), use_cache=False)
    for h in hooks:
        h.remove()
    layers = sorted(got)
    logits = torch.cat([torch.cat(got[i]) for i in layers])
    layer = torch.cat([torch.full((sum(len(t) for t in got[i]),), i, dtype=torch.int16) for i in layers])
    DATA.mkdir(parents=True, exist_ok=True)
    path = logits_file(a.model)
    torch.save({"model": a.model, "E": info["E"], "k": info["k"], "logits": logits, "layer": layer}, path)
    print(f"wrote {path}: {logits.shape[0]} rows ({len(layers)} layers x {B * P * a.batches} tokens) x {info['E']}")
    stats(logits, info["E"])


def stats(logits, E):
    """how peaked routing is: top-1 probability, entropy, and the share of probability in the top-k."""
    k = topk(E)
    for name, x in (("real", logits), ("random", torch.randn_like(logits))):
        p = torch.softmax(x.double(), dim=1)
        ent = -(p * p.clamp_min(1e-30).log()).sum(1) / torch.log(torch.tensor(float(E)))
        print(f"  {name:7} logits mean {x.mean():+.3f} std {x.std():.3f} | top-1 prob {p.max(1).values.mean():.3f} | "
              f"top-{k} mass {p.topk(k, dim=1).values.sum(1).mean():.3f} | entropy {ent.mean():.3f} of max")


INPUTS = ("random", "random_scaled", "real", "random_bf16", "real_fullbits")
LOW16 = 0xFFFF  # the fp32 bits below bf16's mantissa


class Input(MoeWorkload):
    """the MoE workload with its input replaced by one of INPUTS other than 'random' (see the module docstring)."""

    def __init__(self, kind, logits, **kw):
        super().__init__(**kw)
        self.kind, self.logits = kind, logits
        self.mean, self.std = logits.mean().item(), logits.std().item()

    def make_input(self, shape, seed):
        M, E = shape
        if self.kind in ("random_scaled", "random_bf16"):
            x = super().make_input(shape, seed) * self.std + self.mean
            return x.bfloat16().float() if self.kind == "random_bf16" else x
        gen = torch.Generator().manual_seed(seed)
        rows = torch.randint(0, self.logits.shape[0], (M,), generator=gen)
        x = self.logits[rows].cuda().contiguous()
        if self.kind == "real_fullbits":
            cuda_gen = torch.Generator(device="cuda").manual_seed(seed + 1)
            low = torch.randint(0, LOW16 + 1, x.shape, generator=cuda_gen, device="cuda", dtype=torch.int32)
            x = ((x.view(torch.int32) & ~LOW16) | low).view(torch.float32)
        return x


def ladder(a):
    saved = torch.load(logits_file(a.model))
    logits, E = saved["logits"], saved["E"]
    print(f"{logits.shape[0]} real router logit rows from {saved['model']}, E = {E} "
          f"(model top-{saved['k']}, kernels top-{topk(E)})")
    stats(logits, E)
    shapes = [(256 * 2**20 // (4 * E), E), (16 * 2**20 // (4 * E), E)]  # fp32 logits: 256 MB (DRAM), 16 MB (L2)

    meter = GpuEnergyMeter()
    meter.check_matches_torch()
    patterns = MoeWorkload.ladder_variants.split(",")
    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = {}
    for kind in a.inputs.split(","):
        wl = MoeWorkload(kernels=True) if kind == "random" else Input(kind, logits, kernels=True)
        wl.variants = [v for v in wl.variants if any(fnmatch.fnmatchcase(v.name, p) for p in patterns)]
        info = {"run_id": run_id, "gpu": meter.name, "git": git_version(), "kernel_build": wl.kernel_build,
                "driver": meter.driver_version(), "torch": torch.__version__, "sm_lock_mhz": ""}
        out = RESULTS / f"ladder_{kind}_{saved['model'].split('/')[-1]}_{run_id}.csv"
        print(f"\n######## input: {kind} -> {out}")
        writer = ResultsWriter(out)
        try:
            run_sweep(wl, shapes, meter, writer, info, window_s=a.window, warmup_s=a.warmup, repeats=a.repeats,
                      seed=a.seed, order_seed=a.seed * 1000 + len(rows), soak_s=a.soak)
        finally:
            writer.close()
        rows[kind] = writer.rows
    summarize(rows, shapes)


def summarize(rows, shapes):
    print("\nmedian energy per call (mJ), and the change from random inputs:")
    kinds = list(rows)
    print("| Shape | Variant | " + " | ".join(kinds) + " |")
    print("|---|---|" + "---:|" * len(kinds))
    for M, E in shapes:
        med = {}
        for kind, rs in rows.items():
            groups = defaultdict(list)
            for r in rs:
                if r["status"] == "ok" and (int(r["M"]), int(r["N"])) == (M, E):
                    groups[r["variant"]].append(r["energy_per_call_j"])
            med[kind] = {v: statistics.median(es) for v, es in groups.items()}
        base = med.get("random", {})
        for v in sorted(base, key=base.get):
            cells = []
            for kind in kinds:
                e = med[kind].get(v)
                if e is None:
                    cells.append("-")
                elif kind == "random":
                    cells.append(f"{e * 1e3:.3f}")
                else:
                    cells.append(f"{e * 1e3:.3f} ({100 * (e / base[v] - 1):+.1f}%)")
            print(f"| {M}x{E} | {v} | " + " | ".join(cells) + " |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["dump", "ladder"])
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--prefill", default="16x1024", help="dump: B x P tokens per prefill")
    p.add_argument("--batches", type=int, default=2, help="dump: prefills (different text each)")
    p.add_argument("--text", help="dump: text file (default: wikitext-2 test, needs `datasets`)")
    p.add_argument("--inputs", default="random,random_scaled,real",
                   help=f"ladder: which inputs, comma-separated, from {', '.join(INPUTS)}")
    p.add_argument("--window", type=float, default=5.0)
    p.add_argument("--warmup", type=float, default=2.0)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--soak", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    bad = set(a.inputs.split(",")) - set(INPUTS)
    if bad:
        p.error(f"unknown --inputs {', '.join(sorted(bad))}; choose from {', '.join(INPUTS)}")
    dump(a) if a.step == "dump" else ladder(a)


if __name__ == "__main__":
    main()
