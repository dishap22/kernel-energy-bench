"""ncu's target process: register our workloads, then run Disha's scripts.profile --target code unchanged."""
import os
import sys

args = sys.argv[1:]
if args[:2] == ["-m", "scripts.profile"]:
    args = args[2:]
sys.argv = ["scripts.profile"] + args
sys.path.insert(0, os.getcwd())  # her repo root (profile_config runs us there)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["OURS_FORCE_KERNELS"] = "1"  # her target asks for kernels=False when a name has no /bNNN

import ours  # noqa: E402
from keb.workloads import WORKLOADS  # noqa: E402

WORKLOADS.update(ours.workloads())
import scripts.profile as P  # noqa: E402

P.main()
