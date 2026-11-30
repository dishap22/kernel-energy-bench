"""Nsight Compute profiles of a real MoE model's prefill and decode, for predict_serve.py (the energy model's
end-to-end test: pick the serving clock from profiles alone, then compare with serve_energy.py's measurements).

two steps, both driven by profile_phases.sh (run that, not this):
  run      under ncu: one prefill, or one decode step, of a serve_energy.py mix, inside one profiler range.
           the same model, prompts (wikitext-2, the same offsets) and calls as serve_energy.py. decode is profiled
           at the middle of the generation (context P + G/2), standing for the average step.
  compact  ncu's raw csv -> a small csv for git: one row per distinct kernel (name and counts the same to 3
           significant figures) with how many times it ran, its counts, busy shares, clock and duration.
"""

import argparse
import collections
import csv
import math
import pathlib

# serve_energy.py's default mixes, in its order (the order sets each mix's prompt offset in the text)
MIXES = {"prompt": (16, 2048, 16), "chat": (32, 512, 128), "gen": (32, 128, 512)}

# ncu raw column -> compact column; counts are summed over a group, the rest averaged (time-weighted)
COUNTS = {
    "dram_B": ["dram__bytes_read.sum", "dram__bytes_write.sum"],
    "l2_B": ["lts__t_bytes.sum"],
    "warp_inst": ["smsp__inst_executed.sum"],
    "fma_warp_inst": ["smsp__inst_executed_pipe_fma.sum"],
    "xu_warp_inst": ["smsp__inst_executed_pipe_xu.sum"],
    "smem_wavefronts": ["l1tex__data_pipe_lsu_wavefronts_mem_shared.sum"],
    "tensor_ops": ["sm__ops_path_tensor_src_bf16_dst_fp32_sparsity_off.sum",
                   "sm__ops_path_tensor_src_fp16_dst_fp32_sparsity_off.sum",
                   "sm__ops_path_tensor_src_fp16_dst_fp16_sparsity_off.sum"],
}
SHARES = {
    "dram_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "l2_pct": "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm_hz": "gpc__cycles_elapsed.avg.per_second",
}
TIME = "gpu__time_duration.sum"


def run(a):
    import inspect

    import torch

    from common import load_model, prompts

    B, P, G = MIXES[a.mix]
    offset = list(MIXES).index(a.mix) * 100_000  # as serve_energy.py
    model, tok = load_model(a.model)
    kw = {}
    for name in ("logits_to_keep", "num_logits_to_keep"):
        if name in inspect.signature(model.forward).parameters:
            kw[name] = 1
            break

    @torch.inference_mode()
    def prefill(ids):
        return model(input_ids=ids, use_cache=True, **kw)

    @torch.inference_mode()
    def step(cache, nxt):
        o = model(input_ids=nxt, past_key_values=cache, use_cache=True)
        return o.logits[:, -1:].argmax(-1)

    if a.phase == "prefill":
        ids = prompts(tok, B, P, a.text, offset=offset)
        for _ in range(a.warmup):
            prefill(ids)
        call = lambda: prefill(ids)
    else:
        ctx = P + G // 2  # the middle of the generation
        out = prefill(prompts(tok, B, ctx, a.text, offset=offset))
        cache, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
        for _ in range(a.warmup):
            nxt = step(cache, nxt)
        call = lambda: step(cache, nxt)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    call()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    print(f"profiled {a.model} {a.phase} {a.mix} (B={B}, "
          f"{'P=' + str(P) if a.phase == 'prefill' else 'context ' + str(P + G // 2)})")


def num(x):
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return math.nan


def sig(x, n=3):
    return 0.0 if not x or not math.isfinite(x) else round(x, n - 1 - int(math.floor(math.log10(abs(x)))))


def compact(a):
    lines = pathlib.Path(a.raw).read_text(errors="ignore").splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith('"ID"')), None)
    if start is None:
        raise SystemExit(f"no ncu table in {a.raw} (ncu's messages are in that file)")
    rows = list(csv.reader(lines[start:]))
    idx = {name: i for i, name in enumerate(rows[0])}
    data = [r for r in rows[1:] if r and r[0].strip().isdigit()]  # skips the units row
    missing = sorted({m for ms in COUNTS.values() for m in ms} - set(idx)) + \
        sorted(m for m in [*SHARES.values(), TIME] if m not in idx)
    if missing:
        print("not in the ncu output (counted as 0 / nan):", ", ".join(missing))
    get = lambda r, m: num(r[idx[m]]) if m in idx else math.nan
    groups = collections.OrderedDict()
    for r in data:
        rec = {k: sum(v for m in ms if math.isfinite(v := get(r, m))) for k, ms in COUNTS.items()}
        key = (r[idx["Kernel Name"]], *(sig(v) for v in rec.values()))
        g = groups.setdefault(key, {"kernel": r[idx["Kernel Name"]], "count": 0, "time_s": 0.0,
                                    **{k: 0.0 for k in COUNTS}, **{k: 0.0 for k in SHARES}})
        t = get(r, TIME) * 1e-9
        g["count"] += 1
        g["time_s"] += t
        for k in COUNTS:
            g[k] += rec[k]
        for k, m in SHARES.items():
            g[k] += get(r, m) * t
    out = []
    for g in groups.values():
        n, t = g["count"], g["time_s"]
        out.append({"kernel": g["kernel"][:200], "count": n, "time_s": t / n,
                    **{k: g[k] / n for k in COUNTS}, **{k: g[k] / t if t > 0 else math.nan for k in SHARES}})
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    total = sum(r["count"] * r["time_s"] for r in out)
    print(f"{len(data)} kernels ({len(out)} distinct), {total * 1e3:.2f} ms of GPU time -> {a.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--phase", choices=["prefill", "decode"], required=True)
    r.add_argument("--mix", choices=list(MIXES), required=True)
    r.add_argument("--warmup", type=int, default=2)
    r.add_argument("--text", help="text file for prompts (default: wikitext-2 test, as serve_energy.py)")
    c = sub.add_parser("compact")
    c.add_argument("--raw", required=True)
    c.add_argument("--out", required=True)
    a = p.parse_args()
    run(a) if a.step == "run" else compact(a)


if __name__ == "__main__":
    main()
