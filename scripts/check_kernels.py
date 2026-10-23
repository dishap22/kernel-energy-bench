"""check every cuda kernel against the fp64 reference, on awkward shapes and block sizes.

uses the same check as the benchmark, so a kernel that passes here passes there.

run from the repo root after building:
    python -m scripts.check_kernels              # every workload
    python -m scripts.check_kernels softmax
"""

import sys

import torch

from keb.kernel_lib import KernelLib
from keb.workloads import WORKLOADS

# N=1001 is odd, so the vectorised variants (float4, half2) must refuse it, and the rest
# get tested on a row length that isn't a power of two
SHAPES = [(64, 256), (64, 1001), (32, 4096), (8, 32768)]
BLOCKS = [32, 256, 1024]


def check_workload(workload):
    lib = KernelLib(workload.name)
    workload.check_lib(lib)
    torch.manual_seed(0)
    failures = 0
    header = None

    for variant in [*lib.variants, None]:  # None = pytorch's own, as a reference point
        dtype = lib.dtype(variant) if variant else torch.float32
        checked = skipped = bad = 0
        worst = {}
        for M, N in SHAPES:
            x = torch.randn(M, N, device="cuda")
            ref = workload.reference(x)  # from the fp32 input, so fp16 rounding counts as error
            xin = x.to(dtype)
            for block in BLOCKS if variant else [None]:
                if variant and not lib.supported(variant, M, N, block):
                    skipped += 1
                    continue
                if variant:
                    out = torch.full_like(xin, float("nan"))  # anything left unwritten shows up as NaN
                    lib.launch(variant, xin, out, block)
                else:
                    out = workload.torch_op(xin)
                torch.cuda.synchronize()
                ok, err = workload.check(out, ref)
                worst = {k: max(worst.get(k, 0.0), v) for k, v in err.items()}
                checked += 1
                if not ok:
                    bad += 1
                    print(f"  FAIL {variant} M={M} N={N} block={block}: {err}")
        if header is None:
            header = list(worst)
            print(f"{'variant':18} {'checked':>7} {'skipped':>7} " + " ".join(f"{k:>13}" for k in header) + "  result")
        result = "reference point" if variant is None else ("ok" if checked and not bad else "FAIL")
        print(f"{variant or 'pytorch':18} {checked:7} {skipped:7} "
              + " ".join(f"{worst.get(k, 0):13.2e}" for k in header) + f"  {result}")
        failures += bad
    return failures


if __name__ == "__main__":
    names = sys.argv[1:] or list(WORKLOADS)
    failures = 0
    for name in names:
        print(f"\n== {name}")
        failures += check_workload(WORKLOADS[name](kernels=False))
    print("\nAll variants correct." if failures == 0 else f"\n{failures} failing configs.")
