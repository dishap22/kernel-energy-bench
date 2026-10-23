"""measure every variant of a workload over a set of shapes and save the results to csv.

run from the repo root:
    python -m scripts.run softmax                              # full run
    python -m scripts.run softmax --window 2 --repeats 1       # quick check
    python -m scripts.run layernorm --no-kernels               # pytorch only, no build needed
    python -m scripts.run softmax --sm-clocks default,1800     # clock sweep (needs sudo for nvidia-smi)

results go to results/<gpu>/<workload>_<run id>.csv unless --out is given.
"""

from keb.cli import main

if __name__ == "__main__":
    main(__doc__)
