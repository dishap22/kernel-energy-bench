"""Compile the softmax kernels in csrc/softmax into a shared library for Python.

Run from the repo root:  python -m scripts.build_kernels
Extra arguments are passed straight to nvcc, e.g.
    python -m scripts.build_kernels -allow-unsupported-compiler

Builds for the GPU in this machine, so rebuild on each machine you run on.
"""

import subprocess
import sys

import torch

from keb.softmax_lib import LIB_PATH, REPO_ROOT

SOURCES = ["csrc/softmax/kernels.cu", "csrc/softmax/softmax_api.cu"]


def main():
    major, minor = torch.cuda.get_device_capability()
    LIB_PATH.parent.mkdir(exist_ok=True)

    cmd = ["nvcc", "-O3", f"-arch=sm_{major}{minor}", "-shared", "-o", str(LIB_PATH), *SOURCES]
    if sys.platform != "win32":
        cmd += ["-Xcompiler", "-fPIC"]  # required for shared libraries on Linux
    cmd += sys.argv[1:]

    print(" ".join(cmd))
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    print(f"Built {LIB_PATH.relative_to(REPO_ROOT)} for sm_{major}{minor}")


if __name__ == "__main__":
    main()
