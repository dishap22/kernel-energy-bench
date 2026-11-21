"""run the whole study: every experiment in results/<gpu>/.

run from the repo root, inside tmux (~6 hours on the L40S):
    python -m scripts.run_all                      # everything not done yet
    python -m scripts.run_all softmax_l2           # just these
    python -m scripts.report                       # then rebuild results/<gpu>/README.md

each experiment writes <name>.partial.csv and renames it to <name>.csv when it
finishes, so a <name>.csv is always complete. finished experiments are skipped,
so after a crash just run this again. to redo one, delete its csv.

refuses to run with uncommitted changes, since every row records the commit that
made it and that's only true if the commit is what actually ran.
"""

import argparse
import csv
import pathlib
import re
import subprocess
import sys

from keb.energy import GpuEnergyMeter
from keb.results import COLUMNS, git_version
from keb.workloads import WORKLOADS

ROUNDS = "5"
# shapes are each workload's own (Workload.shapes): 256 MB inputs, way over the 96 MB L2 ("dram"),
# 16 MB inputs that stay in L2 ("l2"), and one of each for the clock sweep ("clocks")
CLOCKS = "default,2100,1800,1500,1200,900"


def _experiments():
    """name -> arguments to python -m scripts.<script>. the ones that don't need sudo go first."""
    runs = {"linearity": ["check_linearity"]}
    for w, cls in WORKLOADS.items():
        runs[f"{w}_dram"] = ["run", w, "--shapes", cls.shapes["dram"], "--repeats", ROUNDS]
        runs[f"{w}_l2"] = ["run", w, "--shapes", cls.shapes["l2"], "--repeats", ROUNDS]
    for w, cls in WORKLOADS.items():
        runs[f"{w}_clocks"] = ["run", w, "--shapes", cls.shapes["clocks"], "--sm-clocks", CLOCKS,
                               "--window", "5", "--repeats", ROUNDS]
    # moe follow-ups from eval 2. the clock sweep at the other expert counts (is the L2 gain at 2100 MHz
    # general?), one experiment each so they can run separately (~1.5 h each on the L40S)
    moe = WORKLOADS["moe"]
    for e in (8, 16, 256):
        runs[f"moe_clocks_e{e}"] = ["run", "moe", "--shapes", moe.shapes[f"clocks_e{e}"], "--sm-clocks", CLOCKS,
                                    "--window", "5", "--repeats", ROUNDS, "--variants", moe.ladder_variants]
    # fusion ablation: R5 vs R5 split into two kernels, with a tiny (M x k) or input-sized (M x E) intermediate,
    # at the default clock (power cap) and at 900 MHz (below it), every expert count, DRAM and L2
    runs["moe_fusion"] = ["run", "moe", "--shapes", f"{moe.shapes['dram']},{moe.shapes['l2']}",
                          "--sm-clocks", "default,900", "--repeats", ROUNDS, "--variants", "R5*"]
    return runs


EXPERIMENTS = _experiments()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", help=f"experiments to run (default: all): {', '.join(EXPERIMENTS)}")
    p.add_argument("--allow-dirty", action="store_true", help="run with uncommitted changes (for testing only)")
    args = p.parse_args()

    names = args.names or list(EXPERIMENTS)
    unknown = [n for n in names if n not in EXPERIMENTS]
    if unknown:
        sys.exit(f"unknown experiment(s): {', '.join(unknown)}")

    version = git_version()
    if version.endswith("-dirty") and not args.allow_dirty:
        sys.exit(f"uncommitted changes ({version}); commit them first so the results record the code that ran")

    gpu = GpuEnergyMeter().name
    out_dir = pathlib.Path("results") / re.sub(r"[^A-Za-z0-9]+", "_", gpu)
    out_dir.mkdir(parents=True, exist_ok=True)

    # a csv from an older version of the harness has different columns, and shouldn't count as done.
    # only this script's own csvs: profile_*.csv (scripts/profile.py) have their own columns
    for f in (out_dir / f"{n}.csv" for n in EXPERIMENTS):
        if not f.exists():
            continue
        with open(f, newline="") as fh:
            if next(csv.reader(fh), None) != COLUMNS:
                sys.exit(f"{f} was made by an older version of the harness; delete it (it's in git history)")
    todo = [n for n in names if not (out_dir / f"{n}.csv").exists() and not (out_dir / f"{n}.txt").exists()]
    for n in names:
        if n not in todo:
            print(f"skip {n}: already done")
    # the clock sweeps need `sudo -n nvidia-smi`, so find out now and not hours in
    if any("--sm-clocks" in EXPERIMENTS[n] for n in todo):
        if subprocess.run(["sudo", "-n", "nvidia-smi", "-L"], capture_output=True).returncode != 0:
            sys.exit("the clock sweeps need passwordless `sudo nvidia-smi`; run the others by name")

    print(f"GPU: {gpu}   code: {version}   running: {', '.join(todo) or 'nothing'}")
    for n in todo:
        script, *rest = EXPERIMENTS[n]
        cmd = [sys.executable, "-m", f"scripts.{script}", *rest]
        print(f"\n######## {n}: {' '.join(cmd[1:])}", flush=True)
        if script == "run":
            partial = out_dir / f"{n}.partial.csv"
            partial.unlink(missing_ok=True)  # left over from a crashed attempt
            subprocess.run([*cmd, "--out", str(partial)], check=True)
            partial.rename(out_dir / f"{n}.csv")
        else:
            # checks just print their results, so keep a copy
            r = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(r.stdout)
            (out_dir / f"{n}.txt").write_text(f"code: {version}\n\n{r.stdout}")
    print("\nAll done. Now: python -m scripts.report")


if __name__ == "__main__":
    main()
