"""Write benchmark results to CSV, one row per measurement.

Rows are written and flushed immediately, so a crash or a stopped run keeps
everything measured so far. Skipped and failed variants get rows too, with the
reason, so the CSV shows what was *not* measured as well as what was.
"""

import csv
import json
import pathlib
import subprocess

COLUMNS = [
    # what was run
    "run_id", "gpu", "git", "workload", "variant", "dtype", "M", "N",
    "status", "reason", "repeat",
    # results
    "n", "time_per_call_s", "energy_per_call_j", "avg_power_w", "achieved_gbps",
    "energy_j", "gpu_s", "wall_s",
    # correctness (each workload fills its own; see its check())
    "max_rel_err", "max_sum_err", "max_abs_err", "max_row_mean",
    # GPU settings for the window: SM clock lock requested with --sm-clocks
    # (empty = unlocked) and the power limit actually enforced
    "sm_lock_mhz", "power_limit_w",
    # GPU conditions during the window (from keb/sampler.py)
    "n_samples", "sm_mhz_mean", "sm_mhz_min", "sm_mhz_max",
    "mem_mhz_mean", "mem_mhz_min", "mem_mhz_max",
    "temp_c_start", "temp_c_max", "power_w_max",
    "reasons_seen", "reason_frac", "flags",
]


def git_version():
    """Short commit hash of the code being run, with "-dirty" if there are uncommitted changes."""
    root = pathlib.Path(__file__).resolve().parent.parent
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                             capture_output=True, text=True, check=True).stdout.strip()
        # Only modified tracked files count: untracked ones (like the results
        # CSV this run is writing) don't change the code being run.
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


class ResultsWriter:
    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        if not new:
            with open(self.path, newline="") as f:
                header = next(csv.reader(f), None)
            if header != COLUMNS:
                raise ValueError(f"{self.path} was written with different columns; use a new file")
        self._file = open(self.path, "a", newline="")
        self._csv = csv.DictWriter(self._file, COLUMNS, extrasaction="ignore")
        if new:
            self._csv.writeheader()
        self.rows = []  # everything written this run, for printing a summary

    def write(self, row):
        self.rows.append(row)
        flat = {}
        for key, value in row.items():
            if isinstance(value, list):
                value = ";".join(value)
            elif isinstance(value, dict):
                value = json.dumps(value)
            flat[key] = value
        self._csv.writerow(flat)
        self._file.flush()

    def close(self):
        self._file.close()
