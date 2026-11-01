"""launch ONE softmax variant at ONE shape, for Nsight Compute.

warms up (so L2-resident shapes really are in L2 and clocks have ramped), then
opens a cudaProfilerStart/Stop range around exactly one call. run it under
`ncu --profile-from-start off` and ncu profiles only the kernel(s) of that call,
whatever they are named (handy for PyTorch, whose kernel we don't choose).

input is the same as the energy runs: torch.randn(M, N) on the gpu, generator seed 0.
reads kernel-energy-bench through KEB_REPO (default: current directory); changes nothing in it.

  KEB_REPO=~/kernel-energy-bench python ncu_one.py --variant S8_fp16_io --shape 128x32768
  python ncu_one.py --variant torch_fp16 --shape 16384x4096 --warmup 50
"""

import argparse
import os
import pathlib
import sys

import torch

repo = pathlib.Path(os.environ.get("KEB_REPO", ".")).expanduser().resolve()
sys.path.insert(0, str(repo))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, help="torch, torch_fp16, or a kernel name like S3_block_shfl")
    p.add_argument("--shape", required=True, help="MxN, e.g. 16384x4096")
    p.add_argument("--block", type=int, default=256)
    p.add_argument("--warmup", type=int, default=20, help="untraced calls before the profiled one")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    M, N = (int(s) for s in a.shape.lower().split("x"))
    gen = torch.Generator(device="cuda").manual_seed(a.seed)
    x = torch.randn(M, N, device="cuda", generator=gen)

    if a.variant in ("torch", "torch_fp16"):
        xin = x if a.variant == "torch" else x.to(torch.float16)
        # like TorchVariant: a fresh output every call
        fn = lambda: torch.softmax(xin, dim=-1)
    else:
        from keb.kernel_lib import KernelLib

        lib = KernelLib("softmax")
        if a.variant not in lib.variants:
            sys.exit(f"unknown variant {a.variant}; have {', '.join(lib.variants)}")
        if not lib.supported(a.variant, M, N, a.block):
            sys.exit(f"{a.variant} can't run {M}x{N} with block {a.block}")
        xin = x.to(lib.dtype(a.variant))
        out = torch.empty_like(xin)
        fn = lib.launcher(a.variant, xin, out, a.block)

    del x  # keep only the variant's own input around, as in the energy runs
    for _ in range(a.warmup):
        fn()
    torch.cuda.synchronize()

    torch.cuda.cudart().cudaProfilerStart()
    fn()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
