"""Measure every softmax variant over a set of shapes and save the results to CSV.

Run from the repo root:
    python -m scripts.run_softmax                          # full run
    python -m scripts.run_softmax --window 2 --repeats 1   # quick check
    python -m scripts.run_softmax --no-kernels             # PyTorch only, no build needed
    python -m scripts.run_softmax --sm-clocks default,1800,1200    # clock sweep (needs sudo for nvidia-smi)
    python -m scripts.run_softmax --power-limits 350,250,150       # power-limit sweep (same)

Results go to results/<gpu>/softmax_<run id>.csv unless --out is given.
"""

from keb.cli import main
from keb.workloads.softmax import SoftmaxWorkload

# Every shape is 64 Mi elements (256 MB in fp32), far bigger than the L40S's
# 96 MB L2, so each call reads from DRAM. Only the row length changes.
DEFAULT_SHAPES = "65536x1024,16384x4096,4096x16384,2048x32768"


if __name__ == "__main__":
    main(SoftmaxWorkload, DEFAULT_SHAPES, __doc__)
