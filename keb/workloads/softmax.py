"""Softmax over the last dimension of an M x N matrix.

Variants: PyTorch's softmax (fp32 and fp16) as baselines, plus every CUDA
kernel in csrc/softmax at each requested block size.
"""

import torch

from keb.workload import Variant, Workload

# Max relative error allowed. fp16 storage rounds to ~3 significant digits.
TOLERANCE = {torch.float32: 1e-4, torch.float16: 1e-2}

# Rows are checked in chunks of about this many elements, so the FP64
# comparison doesn't need several GB of temporary memory on large inputs.
CHECK_CHUNK_ELEMS = 1 << 22


class TorchVariant(Variant):
    """torch.softmax, the baseline. Allocates its output on every call, as normal PyTorch code does."""

    def __init__(self, dtype):
        self.dtype = dtype
        self.name = "torch" if dtype == torch.float32 else "torch_fp16"

    def prepare(self, x):
        xin = x.to(self.dtype)
        return lambda: torch.softmax(xin, dim=-1)


class KernelVariant(Variant):
    """One CUDA kernel from csrc/softmax, run at one block size."""

    def __init__(self, lib, kernel, block):
        self.lib = lib
        self.kernel = kernel
        self.block = block
        self.name = f"{kernel}/b{block}"
        self.dtype = lib.dtype(kernel)

    def supported(self, shape):
        M, N = shape
        if self.lib.supported(self.kernel, M, N, self.block):
            return None
        return f"kernel can't run N={N} with block={self.block}"

    def prepare(self, x):
        xin = x.to(self.dtype)
        out = torch.empty_like(xin)

        def fn():
            self.lib.launch(self.kernel, xin, out, self.block)
            return out

        return fn


class SoftmaxWorkload(Workload):
    name = "softmax"

    def __init__(self, blocks=(256,), kernels=True):
        """kernels=False leaves out the CUDA kernels (e.g. before they're built)."""
        self.variants = [TorchVariant(torch.float32), TorchVariant(torch.float16)]
        if kernels:
            from keb.kernel_lib import KernelLib

            lib = KernelLib("softmax")
            self.variants += [KernelVariant(lib, k, b) for k in lib.variants for b in blocks]

    def make_input(self, shape, seed):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        return torch.randn(*shape, device="cuda", generator=gen)

    def reference(self, x):
        return torch.softmax(x.double(), dim=-1)

    def check(self, out, ref):
        """Max relative error over non-negligible elements, and worst row-sum error.

        An element counts for relative error if it's at least 1e-3 of 1/N (same
        rule as Pragnya's C++ check); tiny probabilities would dominate otherwise.
        It must also be a normal number in the output dtype: below that (6.1e-5
        for fp16) numbers are "subnormal" with fewer significant digits, so large
        relative errors there are expected rounding, not a bug.
        A NaN anywhere makes the errors NaN, which fails the check.
        """
        N = ref.shape[1]
        threshold = max(1e-3 / N, torch.finfo(out.dtype).tiny)
        rows = max(1, CHECK_CHUNK_ELEMS // N)
        max_rel = max_sum = 0.0
        for i in range(0, ref.shape[0], rows):
            got, r = out[i:i + rows].double(), ref[i:i + rows]
            big = r >= threshold
            max_rel = max(max_rel, ((got - r).abs()[big] / r[big]).max().item())
            max_sum = max(max_sum, (got.sum(dim=1) - 1).abs().max().item())
        # max() drops NaN, so check for it explicitly.
        if torch.isnan(out).any():
            max_rel = max_sum = float("nan")
        ok = max_rel <= TOLERANCE[out.dtype]
        return ok, {"max_rel_err": max_rel, "max_sum_err": max_sum}

    def min_bytes(self, shape, dtype):
        """Read the input once and write the output once."""
        M, N = shape
        return 2 * M * N * (torch.finfo(dtype).bits // 8)
