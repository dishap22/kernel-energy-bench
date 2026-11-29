"""run Disha's kernel-energy-bench command line (keb.cli.main, unchanged) on our workloads.

run it from the kernel-energy-bench repo root with the keb venv, exactly like keb's own scripts/run.py:
    cd ~/kernel-energy-bench
    .venv/bin/python ~/final/keb_ours/run.py attn_d64 --shapes 4x4096 --out ~/final/out_keb/attn_d64.csv
every option is hers (--window --warmup --repeats --soak --variants --no-graph --sm-clocks --power-limits --out).
the only thing added is our workloads, put into keb's WORKLOADS dict in memory; no keb file is touched.
"""
import os
import sys

sys.path.insert(0, os.getcwd())  # the kernel-energy-bench repo root -> import keb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from keb.workloads import WORKLOADS
except ImportError:
    raise SystemExit("run this from the kernel-energy-bench folder (cd ~/kernel-energy-bench) with its .venv/bin/python")
import ours

WORKLOADS.update(ours.workloads())

from keb.cli import main  # noqa: E402  (after the update: argparse reads WORKLOADS for its choices)

if __name__ == "__main__":
    main(__doc__)
