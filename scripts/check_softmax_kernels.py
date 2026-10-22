"""Check every softmax kernel in csrc/softmax against an FP64 reference.

Uses the same correctness rule as the benchmark runner (SoftmaxWorkload.check),
so a kernel that passes here also passes the runner's check.

Run from the repo root after building:  python -m scripts.check_softmax_kernels
"""

import torch

from keb.kernel_lib import KernelLib
from keb.workloads.softmax import SoftmaxWorkload

# (M rows, N columns). N=1001 is odd: the float4 (S4) and half2 (S8) variants
# must refuse it, and the rest are tested on a row length that isn't a power of two.
SHAPES = [(64, 256), (64, 1001), (32, 4096), (8, 32768)]
BLOCKS = [32, 256, 1024]


def main():
    lib = KernelLib("softmax")
    check = SoftmaxWorkload(kernels=False).check
    torch.manual_seed(0)
    failures = 0

    print(f"{'variant':18} {'checked':>7} {'skipped':>7} {'worst rel err':>14} {'worst sum err':>14}  result")
    for variant in lib.variants:
        dtype = lib.dtype(variant)
        checked = skipped = 0
        worst_rel = worst_sum = 0.0
        variant_ok = True
        for M, N in SHAPES:
            x = torch.randn(M, N, device="cuda")
            ref = torch.softmax(x.double(), dim=-1)  # from the fp32 input, so fp16 rounding counts
            xin = x.to(dtype)
            for block in BLOCKS:
                if not lib.supported(variant, M, N, block):
                    skipped += 1
                    continue
                out = torch.full_like(xin, float("nan"))  # NaN shows up if anything is left unwritten
                lib.launch(variant, xin, out, block)
                torch.cuda.synchronize()
                ok, err = check(out, ref)
                worst_rel = max(worst_rel, err["max_rel_err"])
                worst_sum = max(worst_sum, err["max_sum_err"])
                checked += 1
                if not ok:
                    variant_ok = False
                    failures += 1
                    print(f"  FAIL {variant} M={M} N={N} block={block}: {err}")
        result = "ok" if checked and variant_ok else "FAIL"
        print(f"{variant:18} {checked:7} {skipped:7} {worst_rel:14.2e} {worst_sum:14.2e}  {result}")

    # PyTorch's own softmax on the same shapes, for comparison.
    worst = 0.0
    for M, N in SHAPES:
        x = torch.randn(M, N, device="cuda")
        worst = max(worst, check(torch.softmax(x, dim=-1), torch.softmax(x.double(), dim=-1))[1]["max_rel_err"])
    print(f"{'torch.softmax':18} {len(SHAPES):7} {0:7} {worst:14.2e} {'':>14}  reference point")

    print("\nAll variants correct." if failures == 0 else f"\n{failures} failing configs.")


if __name__ == "__main__":
    main()
