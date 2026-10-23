"""compare two variants from a results csv, round by round.

run from the repo root:
    python -m scripts.compare results/NVIDIA_L40S/softmax_clocks.csv S8_fp16_io torch_fp16
    python -m scripts.compare results/NVIDIA_L40S/softmax_clocks.csv S2_block_smem S3_block_shfl --shape 16384x4096

why round by round: every round measures each variant once, so in the same round
two variants ran minutes apart at about the same temperature. the ratio a/b inside a
round cancels slow drift, and comparing rounds shows how repeatable the difference is.

for each gpu setting and shape it prints:
  - energy and time ratio a/b per round (below 1 = a is cheaper / faster)
  - the energy ratio corrected for the two windows' start temperatures, using the
    energy vs temperature slope from the whole file
  - the mean ratio with a 95% confidence interval (t-interval on log ratios)
  - how many rounds agree on the direction, and the sign test p-value. 5 out of 5
    is p = 0.06 and 3 out of 3 only p = 0.25, so a few rounds isn't proof on its own
"""

import argparse
import csv
import math
import statistics
from collections import defaultdict

# two-sided 95% t quantiles by degrees of freedom, so we don't need scipy
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26,
       10: 2.23, 12: 2.18, 15: 2.13, 20: 2.09, 30: 2.04}


def t95(df):
    return T95[max(d for d in T95 if d <= df)]


def variant_matches(name, wanted):
    return name == wanted or name.split("/")[0] == wanted


def temperature_slope(rows):
    """d ln(energy) / d temperature, pooled within (setting, shape, variant) groups.

    each variant is only compared with its own rounds, so the slope comes from the same
    work at different temperatures, not from hot and cool variants doing different work.
    """
    groups = defaultdict(list)
    for r in rows:
        groups[(r["setting"], r["M"], r["N"], r["variant"])].append(r)
    sxy = sxx = 0.0
    for rs in groups.values():
        if len(rs) < 2:
            continue
        temps = [float(r["temp_c_start"]) for r in rs]
        logs = [math.log(float(r["energy_per_call_j"])) for r in rs]
        mt, ml = statistics.mean(temps), statistics.mean(logs)
        sxy += sum((t - mt) * (e - ml) for t, e in zip(temps, logs))
        sxx += sum((t - mt) ** 2 for t in temps)
    return sxy / sxx if sxx else 0.0


def sign_test_p(k, n):
    """two-sided exact binomial p-value for k of n rounds going one way."""
    k = max(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("a", help="variant name, with or without the /b<block> suffix")
    p.add_argument("b")
    p.add_argument("--shape", help="only this shape, e.g. 16384x4096")
    args = p.parse_args()

    rows = [r for r in csv.DictReader(open(args.csv, newline="")) if r["status"] == "ok"]
    for r in rows:
        r["setting"] = (f"SM {r['sm_lock_mhz']} MHz" if r.get("sm_lock_mhz") else "SM unlocked") + \
                       (f", {float(r['power_limit_w']):g} W" if r.get("power_limit_w") else "")
    if args.shape:
        M, N = args.shape.lower().split("x")
        rows = [r for r in rows if (r["M"], r["N"]) == (M, N)]
    slope = temperature_slope(rows)
    print(f"Energy vs temperature in this file: {100 * slope:+.2f}% per degree C\n")

    pairs = defaultdict(dict)  # (setting, M, N) -> repeat -> {"a": row, "b": row}
    for r in rows:
        for side in ("a", "b"):
            if variant_matches(r["variant"], getattr(args, side)):
                pairs[(r["setting"], r["M"], r["N"])].setdefault(r["repeat"], {})[side] = r

    for (setting, M, N), rounds in pairs.items():
        rounds = {rep: ab for rep, ab in rounds.items() if len(ab) == 2}
        if not rounds:
            continue
        print(f"{setting}, {M} x {N}: {args.a} / {args.b}")
        print(f"  {'round':>5} {'energy':>8} {'T-adj':>8} {'time':>8} {'start C (a, b)':>15}  flags")
        log_e, log_adj, log_t = [], [], []
        for rep in sorted(rounds, key=int):
            a, b = rounds[rep]["a"], rounds[rep]["b"]
            ea, eb = float(a["energy_per_call_j"]), float(b["energy_per_call_j"])
            ta, tb = float(a["temp_c_start"]), float(b["temp_c_start"])
            le = math.log(ea / eb)
            la = le - slope * (ta - tb)  # as if a had started at b's temperature
            lt = math.log(float(a["time_per_call_s"]) / float(b["time_per_call_s"]))
            log_e.append(le), log_adj.append(la), log_t.append(lt)
            flags = sorted({f for r in (a, b) for f in r["flags"].split(";") if f})
            print(f"  {rep:>5} {math.exp(le):8.3f} {math.exp(la):8.3f} {math.exp(lt):8.3f} "
                  f"{ta:7.0f},{tb:>4.0f}     {', '.join(flags)}")

        n = len(log_adj)
        for label, logs in (("energy", log_e), ("energy, T-adjusted", log_adj), ("time", log_t)):
            mean = statistics.mean(logs)
            if n > 1:
                half = t95(n - 1) * statistics.stdev(logs) / math.sqrt(n)
                ci = f"95% CI {math.exp(mean - half):.3f}-{math.exp(mean + half):.3f}"
            else:
                ci = "no CI with 1 round"
            lower = sum(1 for x in logs if x < 0)
            print(f"  {label:>19}: mean ratio {math.exp(mean):.3f}, {ci}, "
                  f"a lower in {lower}/{n} rounds (sign test p = {sign_test_p(lower, n):.3g})")
        print()


if __name__ == "__main__":
    main()
