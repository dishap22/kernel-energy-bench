"""energy per token of a real MoE model (Hugging Face, eager), prefill and decode, at several SM clock settings.

run from the repo root, inside tmux (needs passwordless sudo nvidia-smi unless --settings default):
    uv run python experiments/moe_model/serve_energy.py                       # ~30-40 min on the L40S
    uv run python experiments/moe_model/serve_energy.py --settings default --mixes chat:8x256x32 --repeats 1 --soak 0

a mix B x P x G is B sequences of P real-text prompt tokens (wikitext-2), then G generated tokens (greedy).
a setting is one clock for both phases ("1800", "default"), or prefill/decode ("1800/900"): the per-phase
policy the energy model suggests (scripts/energy_model.py picked 1800 MHz for prefill and 900 for decode on
the transformer layer). per-phase runs switch the clock between the phases, and the time each switch takes is
recorded; with prefill and decode on separate GPUs (disaggregated serving) there would be no switching.

per (mix, setting, round), shuffled each round:
  prefill  the prompt batch k times back to back (k fills --prefill-s seconds), energy and time per prefill
  decode   G-1 decode steps from a fresh cache (the first token comes from prefill), once
energy is NVML's energy counter (keb.measure), so it is the whole board, like every other result here.
"""

import argparse
import contextlib
import csv
import datetime
import inspect
import random
import statistics

import torch

from common import DEFAULT_MODEL, RESULTS, Clock, describe, load_model, moe_info, prompts, versions
from keb.energy import GpuEnergyMeter
from keb.gpu_settings import GpuSettings
from keb.measure import measure
from keb.results import git_version


def parse_setting(s):
    """'1800' -> (1800, 1800), 'default' -> (None, None), '1800/900' -> (1800, 900)"""
    clk = lambda x: None if x == "default" else int(x)
    a, _, b = s.partition("/")
    return clk(a), clk(b or a)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--mixes", default="prompt:16x2048x16,chat:32x512x128,gen:32x128x512",
                   help="name:BxPxG, comma-separated (B sequences, P prompt tokens, G generated tokens)")
    p.add_argument("--settings", default="default,1800,1500,1200,900,1800/900,default/900",
                   help="SM clock per setting: MHz, 'default', or prefill/decode like 1800/900")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--prefill-s", type=float, default=1.0, help="min seconds per prefill window")
    p.add_argument("--soak", type=float, default=60.0, help="seconds of heat soak at the start")
    p.add_argument("--text", help="text file for prompts (default: wikitext-2 test, needs `datasets`)")
    p.add_argument("--out", help="default: experiments/moe_model/results/serve_<model>_<run id>.csv")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    meter = GpuEnergyMeter()
    meter.check_matches_torch()
    settings = [(s, *parse_setting(s)) for s in a.settings.split(",")]
    mixes = []
    for m in a.mixes.split(","):
        name, _, shape = m.partition(":")
        B, P, G = (int(x) for x in shape.lower().split("x"))
        mixes.append((name, B, P, G))
    changes_gpu = any(c is not None for _, *cs in settings for c in cs)

    model, tok = load_model(a.model)
    info = moe_info(model)
    print(describe(model, info))
    kw = {}
    params = inspect.signature(model.forward).parameters
    for name in ("logits_to_keep", "num_logits_to_keep"):  # only the last position's logits: B x P x vocab is GBs
        if name in params:
            kw[name] = 1
            break

    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = a.out or RESULTS / f"serve_{a.model.split('/')[-1]}_{run_id}.csv"
    common = {"run_id": run_id, "gpu": meter.name, "driver": meter.driver_version(), "git": git_version(),
              "model": a.model, **versions()}
    fields = ["run_id", "gpu", "driver", "git", "torch", "transformers", "model", "mix", "B", "P", "G", "setting",
              "prefill_mhz", "decode_mhz", "repeat", "phase", "tokens", "calls", "energy_j", "time_s",
              "energy_per_token_j", "avg_power_w", "sm_mhz_mean", "capped", "switch_s", "temp_c", "flags"]
    f = open(out, "w", newline="")
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    w.writeheader()

    @torch.inference_mode()
    def prefill(ids):
        return model(input_ids=ids, use_cache=True, **kw)

    @torch.inference_mode()
    def decode(out0, steps):
        cache, nxt = out0.past_key_values, out0.logits[:, -1:].argmax(-1)
        for _ in range(steps):
            o = model(input_ids=nxt, past_key_values=cache, use_cache=True)
            nxt = o.logits[:, -1:].argmax(-1)
        return nxt

    inputs = {name: prompts(tok, B, P, a.text, offset=i * 100_000) for i, (name, B, P, G) in enumerate(mixes)}
    # prefill calls per window, from a timed run at default clocks (also loads every kernel once)
    k_prefill = {}
    for name, B, P, G in mixes:
        decode(prefill(inputs[name]), 2)
        r = measure(lambda: prefill(inputs[name]), 3, meter, sample=False)
        k_prefill[name] = max(1, round(a.prefill_s / r["time_per_call_s"]))
        print(f"  {name}: B={B} P={P} G={G}, prefill {r['time_per_call_s'] * 1e3:.1f} ms -> "
              f"{k_prefill[name]} per window")

    rows = []
    gpu = GpuSettings(meter) if changes_gpu else None
    clock = Clock(meter) if changes_gpu else None
    rng = random.Random(a.seed)
    try:
        with gpu or contextlib.nullcontext():  # GpuSettings resets clocks and power limit on any exit
            if gpu:
                gpu.apply()  # defaults, so the run starts from a known state
            if a.soak > 0:
                biggest = max(mixes, key=lambda m: m[1] * m[2])[0]
                n = max(1, round(a.soak / (a.prefill_s / k_prefill[biggest])))
                print(f"heat soak: {n} prefills (~{a.soak:.0f} s)")
                measure(lambda: prefill(inputs[biggest]), n, meter, sample=False)
            for rep in range(a.repeats):
                order = [(m, s) for m in mixes for s in settings]
                rng.shuffle(order)
                for (name, B, P, G), (sname, f_pre, f_dec) in order:
                    base = {**common, "mix": name, "B": B, "P": P, "G": G, "setting": sname,
                            "prefill_mhz": f_pre or "", "decode_mhz": f_dec or "", "repeat": rep}
                    sw_pre = clock.set(f_pre) if clock else 0.0
                    prefill(inputs[name])  # warm-up at this clock
                    r = measure(lambda: prefill(inputs[name]), k_prefill[name], meter)
                    o0 = prefill(inputs[name])
                    sw_dec = clock.set(f_dec) if clock and f_dec != f_pre else 0.0
                    if f_dec == f_pre:
                        sw_pre = 0.0  # one clock for both phases: a one-off lock, not a cost per request
                    d = measure(lambda: decode(o0, G - 1), 1, meter)
                    for phase, m, tokens, calls, sw in (("prefill", r, B * P, k_prefill[name], sw_pre),
                                                        ("decode", d, B * (G - 1), 1, sw_dec)):
                        e, t = m["energy_per_call_j"], m["wall_s"] / calls
                        row = {**base, "phase": phase, "tokens": tokens, "calls": calls, "energy_j": e,
                               "time_s": t, "energy_per_token_j": e / tokens, "avg_power_w": m["avg_power_w"],
                               "sm_mhz_mean": m.get("sm_mhz_mean", ""),
                               "capped": m.get("reason_frac", {}).get("SwPowerCap", 0.0), "switch_s": sw,
                               "temp_c": meter.temp_c(), "flags": ";".join(m.get("flags", []))}
                        w.writerow(row)
                        rows.append(row)
                    f.flush()
                    print(f"  rep {rep} {name:7} {sname:12} prefill {r['energy_per_call_j']:7.2f} J "
                          f"{r['wall_s'] / k_prefill[name] * 1e3:8.1f} ms {r.get('sm_mhz_mean', 0):5.0f} MHz | "
                          f"decode {d['energy_per_call_j']:7.2f} J {d['wall_s']:6.2f} s "
                          f"{d.get('sm_mhz_mean', 0):5.0f} MHz | switch {sw_pre + sw_dec:.3f} s")
    finally:
        f.close()
    print(f"\nwrote {out}")
    summarize(rows, mixes, settings)


def summarize(rows, mixes, settings):
    """per mix: one request batch (prefill once + decode), medians over rounds, against default clocks."""
    med = lambda rs, key: statistics.median(float(r[key]) for r in rs)
    print("\n| Mix | Setting | Energy / request batch (J) | vs default | Latency (s) | vs default | "
          "J per prompt token | J per generated token | Clock switches (s) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, B, P, G in mixes:
        res = {}
        for sname, *_ in settings:
            pre = [r for r in rows if (r["mix"], r["setting"], r["phase"]) == (name, sname, "prefill")]
            dec = [r for r in rows if (r["mix"], r["setting"], r["phase"]) == (name, sname, "decode")]
            if pre and dec:
                res[sname] = (med(pre, "energy_j") + med(dec, "energy_j"), med(pre, "time_s") + med(dec, "time_s"),
                              med(pre, "energy_per_token_j"), med(dec, "energy_per_token_j"),
                              med(pre, "switch_s") + med(dec, "switch_s"))
        e0, t0 = res.get("default", (None, None))[:2] if "default" in res else (None, None)
        for sname, (e, t, jp, jd, sw) in res.items():
            vs = lambda x, x0: f"{100 * (x / x0 - 1):+.1f}%" if x0 else "-"
            print(f"| {name} {B}x{P}x{G} | {sname} | {e:.2f} | {vs(e, e0)} | {t:.2f} | {vs(t, t0)} | "
                  f"{jp * 1e3:.3f} mJ | {jd * 1e3:.2f} mJ | {sw:.3f} |")


if __name__ == "__main__":
    main()
