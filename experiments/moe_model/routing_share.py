"""how much of a real MoE model's energy is routing, and what our routing kernels would save end to end.

run from the repo root (kernels built: uv run python -m scripts.build_kernels), default clocks, ~10 min:
    uv run python experiments/moe_model/routing_share.py
    uv run python experiments/moe_model/routing_share.py --prefill 32x512 --decode 32

one MoE layer (the middle one) is taken apart, with the hidden states it really sees: a real-text prefill of
B x P tokens, and a decode step of B tokens. each part is measured alone, many calls back to back (eager, as the
model runs it), energy from NVML:
  model      the whole model: one prefill, or one decode step (averaged over --decode-steps steps)
  block      the MoE block: router + experts
  router     the router module (granite: linear + top-k + softmax + sorting tokens by expert)
  linear     the router's linear layer alone (hidden -> E logits)
  routing    top-k + softmax on the router's real logits: pytorch (both orders of steps) and our R5 / R6 kernels
per forward pass, a part's share = its energy x MoE layers / the model's energy. the saving from swapping
pytorch's routing for our kernel is an upper bound: the router's sorting for expert dispatch stays.
"""

import argparse
import csv
import datetime
import fnmatch

import torch

from common import DEFAULT_MODEL, RESULTS, describe, load_model, moe_info, prompts, versions
from keb.energy import GpuEnergyMeter
from keb.measure import measure
from keb.results import git_version
from keb.runner import calls_for
from keb.workloads.moe import MoeWorkload, topk

ROUTING = ["torch", "torch_logit_topk", "torch_fp16", "torch_logit_topk_fp16", "R5_group*", "R6*"]


def energy(fn, meter, seconds):
    n = calls_for(fn, meter, seconds)
    measure(fn, max(1, n // 5), meter, sample=False)  # warm-up
    r = measure(fn, n, meter)
    return {"energy_j": r["energy_per_call_j"], "time_s": r["time_per_call_s"], "calls": n,
            "avg_power_w": r["avg_power_w"], "sm_mhz_mean": r.get("sm_mhz_mean", ""),
            "flags": ";".join(r.get("flags", []))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--prefill", default="32x512", help="B x P prompt tokens")
    p.add_argument("--decode", type=int, default=32, help="B sequences, one new token each")
    p.add_argument("--decode-steps", type=int, default=64, help="decode steps averaged for the model's decode step")
    p.add_argument("--window", type=float, default=3.0, help="seconds per measurement")
    p.add_argument("--layer", type=int, help="which MoE layer (default: the middle one)")
    p.add_argument("--text", help="text file for prompts (default: wikitext-2 test, needs `datasets`)")
    p.add_argument("--out", help="default: experiments/moe_model/results/routing_share_<model>_<run id>.csv")
    a = p.parse_args()

    meter = GpuEnergyMeter()
    meter.check_matches_torch()
    model, tok = load_model(a.model)
    info = moe_info(model)
    print(describe(model, info))
    if topk(info["E"]) != info["k"]:
        print(f"note: the model routes to top-{info['k']}, our kernels to top-{topk(info['E'])} for "
              f"{info['E']} experts; the routing rows still compare like with like (same k for all of them)")
    li = a.layer if a.layer is not None else len(info["blocks"]) // 2
    block, router, linear = info["blocks"][li], info["routers"][li], info["linears"][li]
    n_layers = len(info["blocks"])

    # the hidden states the block really sees, from a real prefill and a decode step
    seen = {}
    hook = block.register_forward_pre_hook(lambda m, args: seen.__setitem__("x", args[0].detach().clone()))
    B, P = (int(v) for v in a.prefill.lower().split("x"))
    ids = prompts(tok, B, P, a.text)
    with torch.inference_mode():
        out = model(input_ids=ids, use_cache=True)
        x_pre = seen["x"]
        dec_ids = prompts(tok, a.decode, P, a.text, offset=B * P)
        dout = model(input_ids=dec_ids, use_cache=True)
        nxt = dout.logits[:, -1:].argmax(-1)
        model(input_ids=nxt, past_key_values=dout.past_key_values, use_cache=True)
        x_dec = seen["x"]
    hook.remove()
    del out

    wl = MoeWorkload(kernels=True)
    variants = [v for v in wl.variants if any(fnmatch.fnmatchcase(v.name.split("/")[0], pat) for pat in ROUTING)]

    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path = a.out or RESULTS / f"routing_share_{a.model.split('/')[-1]}_{run_id}.csv"
    common = {"run_id": run_id, "gpu": meter.name, "driver": meter.driver_version(), "git": git_version(),
              "model": a.model, **versions(), "layer": li, "moe_layers": n_layers, "E": info["E"], "k": info["k"]}
    rows = []

    def record(phase, tokens, part, r):
        rows.append({**common, "phase": phase, "tokens": tokens, "part": part, **r})
        print(f"  {phase:7} {part:26} {r['energy_j'] * 1e3:10.4f} mJ {r['time_s'] * 1e6:10.1f} us "
              f"{r['avg_power_w']:6.1f} W  {r['flags']}")

    with torch.inference_mode():
        # the whole model
        record("prefill", B * P, "model", energy(lambda: model(input_ids=ids, use_cache=True, **logits_kw(model)),
                                                 meter, a.window))
        dout = model(input_ids=dec_ids, use_cache=True)

        def decode_steps():
            cache, nxt = dout.past_key_values, dout.logits[:, -1:].argmax(-1)
            for _ in range(a.decode_steps):
                nxt = model(input_ids=nxt, past_key_values=cache, use_cache=True).logits[:, -1:].argmax(-1)
            # drop the decoded tokens, so every call decodes from the same length. a negative count works
            # on old and new transformers (new ones refuse a positive max length)
            cache.crop(-a.decode_steps)
        r = energy(decode_steps, meter, a.window)
        r = {**r, "energy_j": r["energy_j"] / a.decode_steps, "time_s": r["time_s"] / a.decode_steps}
        record("decode", a.decode, "model", r)

        for phase, x in (("prefill", x_pre), ("decode", x_dec)):
            x2 = x.reshape(-1, x.shape[-1])
            tokens = x2.shape[0]
            record(phase, tokens, "block", energy(lambda: block(x), meter, a.window))
            record(phase, tokens, "router", energy(lambda: router(x2), meter, a.window))
            record(phase, tokens, "linear", energy(lambda: linear(x2), meter, a.window))
            logits = linear(x2).float().contiguous()
            for v in variants:
                if v.supported(tuple(logits.shape)):
                    continue
                record(phase, tokens, f"routing:{v.name}", energy(v.prepare(logits.clone()), meter, a.window))

    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out_path}")
    summarize(rows, n_layers)


def logits_kw(model):
    import inspect

    params = inspect.signature(model.forward).parameters
    return next(({n: 1} for n in ("logits_to_keep", "num_logits_to_keep") if n in params), {})


def summarize(rows, n_layers):
    get = lambda phase, part: next((r for r in rows if r["phase"] == phase and r["part"] == part), None)
    print(f"\nshare of one forward pass (part energy x {n_layers} MoE layers / model energy):")
    print("| Phase | MoE blocks | Routers | Router linears | Routing (cheapest pytorch) | "
          "Routing (our best kernel) | Saving if swapped |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for phase in ("prefill", "decode"):
        m = get(phase, "model")
        if not m:
            continue
        share = lambda part: 100 * n_layers * get(phase, part)["energy_j"] / m["energy_j"] if get(phase, part) else float("nan")
        routing = [r for r in rows if r["phase"] == phase and r["part"].startswith("routing:")]
        torch_rows = [r for r in routing if r["part"].startswith("routing:torch")]
        ours = [r for r in routing if not r["part"].startswith("routing:torch")]
        if not torch_rows or not ours:
            continue
        # the cheapest pytorch order of steps, so the saving is not overstated
        t = min(torch_rows, key=lambda r: r["energy_j"])
        o = min(ours, key=lambda r: r["energy_j"])
        pct = lambda r: 100 * n_layers * r["energy_j"] / m["energy_j"]
        print(f"| {phase} | {share('block'):.1f}% | {share('router'):.1f}% | {share('linear'):.1f}% | "
              f"{pct(t):.2f}% ({t['part'][8:]}) | {pct(o):.2f}% ({o['part'][8:]}) | {pct(t) - pct(o):.2f}% |")


if __name__ == "__main__":
    main()
