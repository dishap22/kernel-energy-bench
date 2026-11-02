"""join the ncu profiles (scripts/profile.py) with the energy results, and look for relations.

reads results/<gpu>/profile_*.csv and the energy csvs next to them (<workload>_dram,
_l2, _clocks). nothing is measured. run from the repo root:
    python -m scripts.profile_report                        # every results/<gpu>/ folder
    python -m scripts.profile_report results/NVIDIA_L40S

writes results/<gpu>/profile_energy.csv: one row per energy measurement setting
(workload, variant, shape, sm clock) with the median energy, time and power over its
rounds, plus the profile's counters. rates use the energy run's time, since the
profiled kernel ran alone and never hit the power cap.

then prints, per sm clock setting, for uncapped rows only (a capped row's energy is
just 350 W x time, so it says nothing about the counters):
  1. a fit  power = P_static + e_dram x DRAM bytes/s + e_l2 x L2 bytes/s + e_inst x thread instructions/s
     i.e. what one byte from DRAM, one byte through L2 and one instruction cost, and how much is just
     being on. it fits power, not energy: energies span 1000x, so an energy fit only sees the slowest
     kernels. kernels with uncoalesced loads (S0, S1, L0) are left out: their scattered accesses cost
     more per byte, and with a handful of busy SMs the static power is lower
  2. spearman rank correlations of power and energy with each counter
"""

import csv
import json
import math
import pathlib
import statistics
import sys
from collections import defaultdict

import numpy as np

KEY = ("workload", "variant", "M", "N", "sm_lock_mhz")
# a window with the power cap active for more than this share is "capped"
CAPPED = 0.05

# (rate column, label, scale to print) for the power fit, and the counters to correlate
FIT = [("dram_gbps_energy", "DRAM (pJ/B)", 1e3), ("l2_gbps_energy", "L2 (pJ/B)", 1e3),
       ("ginst_per_s_energy", "instr (pJ/thread inst)", 1e3)]
# more sectors per load request than a 16-byte-per-thread load needs: uncoalesced
UNCOALESCED = 16
CORRELATE = ["dram_bytes", "l2_bytes", "l1_bytes", "thread_inst", "flops", "xu_warp_inst",
             "dram_gbps_energy", "l2_gbps_energy", "ginst_per_s_energy",
             "achieved_occupancy_pct", "sm_active_pct", "sms_with_work", "warp_exec_eff_pct",
             "issue_active_pct", "dram_x_min", "l2_x_min", "smem_bank_conflicts"]


def num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return math.nan
    return x


def energy_rows(folder):
    """(key, energy file) -> median energy, time, power over rounds, and the capped share."""
    groups = defaultdict(list)
    for path in sorted(folder.glob("*.csv")):
        if path.name.startswith("profile_") or path.stem.endswith(".partial"):
            continue
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("status") == "ok" and "energy_per_call_j" in r:
                    groups[(tuple(r[k] for k in KEY), path.stem)].append(r)
    out = {}
    for (key, source), rs in groups.items():
        med = lambda k: statistics.median(float(r[k]) for r in rs)
        out[(key, source)] = {
            "energy_source": source, "rounds": len(rs),
            "energy_j": med("energy_per_call_j"), "time_s_energy": med("time_per_call_s"),
            "power_w": med("avg_power_w"), "sm_mhz_energy": med("sm_mhz_mean"),
            "capped": statistics.mean(json.loads(r["reason_frac"] or "{}").get("SwPowerCap", 0.0) for r in rs),
        }
    return out


def profile_rows(folder):
    """key -> the profile row (main is preferred where several experiments profiled the same thing)."""
    out = {}
    files = sorted(folder.glob("profile_*.csv"), key=lambda p: ("_main" not in p.stem, p.name))
    for path in files:
        if path.name == "profile_energy.csv":
            continue
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r["status"] == "ok":
                    out.setdefault(tuple(r[k] for k in KEY), {**r, "profile_source": path.stem})
    return out


def ranks(x):
    """ranks with ties averaged."""
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):
        same = x == v
        r[same] = r[same].mean()
    return r


def spearman(x, y):
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 5 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return math.nan, int(ok.sum())
    return float(np.corrcoef(ranks(x[ok]), ranks(y[ok]))[0, 1]), int(ok.sum())


def fit(rows):
    """least squares power = P_static + rates x costs. returns (coefs, R^2, median and worst error, n)."""
    rows = [r for r in rows if num(r.get("gld_sectors_per_request")) <= UNCOALESCED]
    X = np.array([[1.0] + [num(r[c]) for c, _, _ in FIT] for r in rows])
    y = np.array([r["power_w"] for r in rows])
    ok = ~np.isnan(X).any(axis=1)
    X, y = X[ok], y[ok]
    if len(y) < len(FIT) + 4:
        return None
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    err = np.abs(X @ coef - y) / y
    r2 = 1 - ((X @ coef - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return coef, r2, float(np.median(err)), float(err.max()), len(y)


def report(folder):
    energy, profiles = energy_rows(folder), profile_rows(folder)
    joined = []
    for (key, source), e in energy.items():
        p = profiles.get(key)
        if not p:
            continue
        r = {**dict(zip(KEY, key)), **e, **{k: v for k, v in p.items() if k not in KEY}}
        t = e["time_s_energy"]
        r["dram_gbps_energy"] = num(p.get("dram_bytes")) / t / 1e9
        r["l2_gbps_energy"] = num(p.get("l2_bytes")) / t / 1e9
        r["ginst_per_s_energy"] = num(p.get("thread_inst")) / t / 1e9
        r["profile_time_x_energy_time"] = num(p.get("time_s")) / t
        joined.append(r)
    if not joined:
        print(f"{folder}: no profile rows match an energy row yet")
        return

    first = [*KEY, "energy_source", "profile_source", "rounds", "energy_j", "time_s_energy", "power_w",
             "sm_mhz_energy", "capped", "dram_gbps_energy", "l2_gbps_energy", "ginst_per_s_energy",
             "profile_time_x_energy_time"]
    columns = first + sorted({k for r in joined for k in r} - set(first))
    out = folder / "profile_energy.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, columns, restval="")
        w.writeheader()
        w.writerows(joined)
    print(f"{out}: {len(joined)} rows ({sum(r['capped'] > CAPPED for r in joined)} capped)")

    by_setting = defaultdict(list)
    for r in joined:
        if r["capped"] <= CAPPED:
            by_setting[r["sm_lock_mhz"] or "default"].append(r)
    for setting, rows in sorted(by_setting.items(), key=lambda s: (s[0] != "default", str(s[0]))):
        print(f"\n##### SM clock {setting}{'' if setting == 'default' else ' MHz'}: {len(rows)} uncapped rows")
        res = fit(rows)
        if res:
            coef, r2, median, worst, n = res
            print(f"power fit over {n} coalesced rows: R^2 = {r2:.3f}, "
                  f"error median {100 * median:.1f}%, worst {100 * worst:.0f}%")
            print(f"  {'P_static (W)':24} {coef[0]:10.1f}")
            for (_, label, scale), c in zip(FIT, coef[1:]):
                print(f"  {label:24} {c * scale:10.1f}")
        else:
            print("too few rows for the power fit")
        print(f"\n  {'counter':28} {'rho(power)':>11} {'rho(energy)':>12}   n")
        power = np.array([r["power_w"] for r in rows])
        energy_j = np.array([r["energy_j"] for r in rows])
        found = []
        for c in CORRELATE:
            x = np.array([num(r.get(c)) for r in rows])
            rp, n = spearman(x, power)
            re_, _ = spearman(x, energy_j)
            found.append((c, rp, re_, n))
        for c, rp, re_, n in sorted(found, key=lambda f: -abs(f[1]) if not math.isnan(f[1]) else 0):
            print(f"  {c:28} {rp:11.2f} {re_:12.2f}   {n}")


def main():
    folders = [pathlib.Path(a) for a in sys.argv[1:]] or sorted(p for p in pathlib.Path("results").iterdir()
                                                                if p.is_dir())
    for folder in folders:
        print(f"\n======== {folder}")
        report(folder)


if __name__ == "__main__":
    main()
