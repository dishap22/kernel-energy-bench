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

# shapes come from each workload's check_shapes
BLOCKS = [32, 256, 1024]


def poisoned_output(workload, x):
    """the kernel's output tensor(s), filled so anything left unwritten shows up: NaN, or -1 for integers."""
    out = workload.make_output(x)
    for t in out if isinstance(out, tuple) else (out,):
        t.fill_(float("nan") if t.is_floating_point() else -1)
    return out


def check_workload(workload):
    lib = KernelLib(workload.name, outputs=workload.kernel_outputs)
    workload.check_lib(lib)
    torch.manual_seed(0)
    failures = 0
    header = None

    torch_ops = workload.torch_ops()
    for variant in [*lib.variants, *torch_ops]:  # pytorch's own last, as reference points
        op = torch_ops.get(variant)
        dtype = torch.float32 if op else lib.dtype(variant)
        checked = skipped = bad = 0
        worst = {}
        for M, N in workload.check_shapes:
            x = torch.randn(M, N, device="cuda")
            ref = workload.reference(x)  # from the fp32 input, so fp16 rounding counts as error
            xin = x.to(dtype)
            for block in [None] if op else BLOCKS:
                if not op and not lib.supported(variant, M, N, block):
                    skipped += 1
                    continue
                if op:
                    out = op(xin)
                else:
                    out = poisoned_output(workload, xin)
                    lib.launch(variant, xin, out, block)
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
        result = "reference point" if op else ("ok" if checked and not bad else "FAIL")
        print(f"{variant:18} {checked:7} {skipped:7} "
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
