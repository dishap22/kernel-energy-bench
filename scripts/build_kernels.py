"""compile the cuda kernels in csrc/<op> into one shared library per op, for python.

run from the repo root:  python -m scripts.build_kernels
extra arguments go straight to nvcc, e.g.
    python -m scripts.build_kernels -allow-unsupported-compiler

builds for the gpu in this machine, so rebuild on each machine you run on.
"""

import subprocess
import sys

import torch

from keb.kernel_lib import OPS, REPO_ROOT, lib_path


def main():
    major, minor = torch.cuda.get_device_capability()
    for op in OPS:
        path = lib_path(op)
        path.parent.mkdir(exist_ok=True)
        sources = [f"csrc/{op}/kernels.cu", f"csrc/{op}/{op}_api.cu"]

        cmd = ["nvcc", "-O3", f"-arch=sm_{major}{minor}", "-shared", "-o", str(path), *sources]
        if sys.platform != "win32":
            cmd += ["-Xcompiler", "-fPIC"]  # linux needs this for shared libraries
        cmd += sys.argv[1:]

        print(" ".join(cmd))
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)
        print(f"Built {path.relative_to(REPO_ROOT)} for sm_{major}{minor}")


if __name__ == "__main__":
    main()
