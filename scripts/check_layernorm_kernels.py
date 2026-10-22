"""Check every LayerNorm kernel in csrc/layernorm against an FP64 reference.

Uses the same correctness rule as the benchmark runner (LayerNormWorkload.check),
so a kernel that passes here also passes the runner's check.

Run from the repo root after building:  python -m scripts.check_layernorm_kernels
"""

import ctypes

import torch
import torch.nn.functional as F

from keb.kernel_lib import KernelLib, lib_path
from keb.workloads.layernorm import EPS, LayerNormWorkload

# (M rows, N columns). L3 (float4) must refuse N=1001.
SHAPES = [(64, 256), (64, 1001), (32, 4096), (8, 32768)]
BLOCKS = [32, 256, 1024]


def main():
    lib = KernelLib("layernorm")
    workload = LayerNormWorkload(kernels=False)
    torch.manual_seed(0)
    failures = 0

    raw = ctypes.CDLL(str(lib_path("layernorm")))
    raw.keb_layernorm_eps.restype = ctypes.c_float
    if abs(raw.keb_layernorm_eps() - EPS) > 1e-12:
        print(f"FAIL kernels use eps={raw.keb_layernorm_eps()}, keb/workloads/layernorm.py uses {EPS}")
        failures += 1

    print(f"{'variant':18} {'checked':>7} {'skipped':>7} {'worst abs err':>14} {'worst rel err':>14} "
          f"{'worst |mean|':>13}  result")
    for variant in lib.variants:
        dtype = lib.dtype(variant)
        checked = skipped = 0
        worst = {"max_abs_err": 0.0, "max_rel_err": 0.0, "max_row_mean": 0.0}
        variant_ok = True
        for M, N in SHAPES:
            x = torch.randn(M, N, device="cuda")
            ref = workload.reference(x)  # from the fp32 input, so fp16 rounding counts
            xin = x.to(dtype)
            for block in BLOCKS:
                if not lib.supported(variant, M, N, block):
                    skipped += 1
                    continue
                out = torch.full_like(xin, float("nan"))  # NaN shows up if anything is left unwritten
                lib.launch(variant, xin, out, block)
                torch.cuda.synchronize()
                ok, err = workload.check(out, ref)
                worst = {k: max(worst[k], err[k]) for k in worst}
                checked += 1
                if not ok:
                    variant_ok = False
                    failures += 1
                    print(f"  FAIL {variant} M={M} N={N} block={block}: {err}")
        result = "ok" if checked and variant_ok else "FAIL"
        print(f"{variant:18} {checked:7} {skipped:7} {worst['max_abs_err']:14.2e} "
              f"{worst['max_rel_err']:14.2e} {worst['max_row_mean']:13.2e}  {result}")

    # PyTorch's own layer_norm on the same shapes, for comparison.
    worst = 0.0
    for M, N in SHAPES:
        x = torch.randn(M, N, device="cuda")
        out = F.layer_norm(x, (N,), eps=EPS)
        worst = max(worst, workload.check(out, workload.reference(x))[1]["max_abs_err"])
    print(f"{'F.layer_norm':18} {len(SHAPES):7} {0:7} {worst:14.2e} {'':>14} {'':>13}  reference point")

    print("\nAll variants correct." if failures == 0 else f"\n{failures} failing configs.")


if __name__ == "__main__":
    main()
