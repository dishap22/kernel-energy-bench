"""LayerNorm (no gamma/beta) over the last dimension of an M x N matrix.

Variants: PyTorch's layer_norm (fp32 and fp16) as baselines, plus every CUDA
kernel in csrc/layernorm at each requested block size.
"""

import torch
import torch.nn.functional as F

from keb.workload import Variant, Workload

# The kernels' epsilon (PyTorch's default is 1e-5).
EPS = 1e-6

# Max absolute error allowed.
TOLERANCE = {torch.float32: 1e-4, torch.float16: 1e-2}

# Relative error ignores elements with |ref| below this: it's meaningless near zero.
REL_THRESHOLD = 1e-2

# Rows are checked in chunks of about this many elements, so the FP64 comparison doesn't need several GB of temporary memory on large inputs.
CHECK_CHUNK_ELEMS = 1 << 22


class TorchVariant(Variant):
    """F.layer_norm without weight/bias, the baseline. Allocates its output on every call."""

    def __init__(self, dtype):
        self.dtype = dtype
        self.name = "torch" if dtype == torch.float32 else "torch_fp16"

    def prepare(self, x):
        xin = x.to(self.dtype)
        return lambda: F.layer_norm(xin, xin.shape[-1:], eps=EPS)


class KernelVariant(Variant):
    """One CUDA kernel from csrc/layernorm, run at one block size."""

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


class LayerNormWorkload(Workload):
    name = "layernorm"

    def __init__(self, blocks=(256,), kernels=True):
        """kernels=False leaves out the CUDA kernels (e.g. before they're built)."""
        self.variants = [TorchVariant(torch.float32), TorchVariant(torch.float16)]
        if kernels:
            from keb.kernel_lib import KernelLib

            lib = KernelLib("layernorm")
            self.variants += [KernelVariant(lib, k, b) for k in lib.variants for b in blocks]

    def make_input(self, shape, seed):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        return torch.randn(*shape, device="cuda", generator=gen)

    def reference(self, x):
        return F.layer_norm(x.double(), x.shape[-1:], eps=EPS)

    def check(self, out, ref):
        """Pass/fail on max absolute error; also report relative error and worst |row mean|.

        A NaN anywhere makes the errors NaN, which fails the check.
        """
        N = ref.shape[1]
        rows = max(1, CHECK_CHUNK_ELEMS // N)
        max_abs = max_rel = max_mean = 0.0
        for i in range(0, ref.shape[0], rows):
            got, r = out[i:i + rows].double(), ref[i:i + rows]
            diff = (got - r).abs()
            big = r.abs() >= REL_THRESHOLD
            max_abs = max(max_abs, diff.max().item())
            max_rel = max(max_rel, (diff[big] / r[big].abs()).max().item())
            max_mean = max(max_mean, got.mean(dim=1).abs().max().item())
        # max() drops NaN, so check for it explicitly.
        if torch.isnan(out).any():
            max_abs = max_rel = max_mean = float("nan")
        ok = max_abs <= TOLERANCE[out.dtype]
        return ok, {"max_abs_err": max_abs, "max_rel_err": max_rel, "max_row_mean": max_mean}

    def min_bytes(self, shape, dtype):
        """Read the input once and write the output once."""
        M, N = shape
        return 2 * M * N * (torch.finfo(dtype).bits // 8)
