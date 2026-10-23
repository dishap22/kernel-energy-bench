"""write results to csv, one row per measurement.

rows are flushed as they're written, so a crash or a stopped run keeps everything
so far. skipped and failed variants get rows too, with the reason, so the csv shows
what wasn't measured as well as what was.
"""

import csv
import json
import pathlib
import subprocess

COLUMNS = [
    # what was run, and the code / compiled kernels / software that ran it
    "run_id", "gpu", "git", "kernel_build", "driver", "torch",
    "workload", "variant", "dtype", "M", "N",
    "status", "reason", "repeat",
    # cpu seconds to launch one call, and calls per cuda graph replay (empty = no graph)
    "host_s_per_call", "graph_calls",
    # results
    "n", "time_per_call_s", "energy_per_call_j", "avg_power_w", "achieved_gbps",
    "energy_j", "gpu_s", "wall_s",
    # worst errors against the fp64 reference, as json (each workload has its own, see its errors())
    "errors",
    # sm clock locked with --sm-clocks (empty = unlocked) and the power limit in force
    "sm_lock_mhz", "power_limit_w",
    # what the gpu was doing during the window (keb/sampler.py)
    "n_samples", "sm_mhz_mean", "sm_mhz_min", "sm_mhz_max",
    "mem_mhz_mean", "mem_mhz_min", "mem_mhz_max",
    "temp_c_start", "temp_c_max", "power_w_max",
    "reasons_seen", "reason_frac", "other_pids", "flags",
]


def git_version():
    """short hash of the commit being run, with "-dirty" if there are uncommitted changes."""
    root = pathlib.Path(__file__).resolve().parent.parent
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                             capture_output=True, text=True, check=True).stdout.strip()
        # only changes to tracked files count, untracked ones (like the csv being written) aren't code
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
        self.rows = []  # everything written this run, for the summary at the end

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
