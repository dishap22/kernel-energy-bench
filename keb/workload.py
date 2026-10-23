"""workloads and variants: the only things the runner knows about.

a workload is one operation (softmax, layernorm, ...). each way of computing it
(pytorch, one of our cuda kernels at some block size) is a variant.

to add a workload:
  1. write csrc/<name>/kernels.cu and a <name>_api.cu wrapper (copy csrc/softmax/softmax_api.cu)
  2. subclass Workload in keb/workloads/<name>.py: name, torch_op, errors, pass_metric
  3. add it to WORKLOADS in keb/workloads/__init__.py
"""

import torch

# outputs are compared to the fp64 reference this many elements at a time,
# so big inputs don't need GBs of temporary memory
CHECK_CHUNK_ELEMS = 1 << 22


class Variant:
    name = "variant"
    dtype = None  # dtype the variant reads and writes

    def supported(self, shape):
        """None if this variant can run the shape, otherwise the reason it can't."""
        return None

    def prepare(self, x):
        """do the slow one-off setup for input x, and return fn() that launches one call."""
        raise NotImplementedError


class TorchVariant(Variant):
    """pytorch's own implementation, the baseline. allocates its output every call like normal pytorch code."""

    def __init__(self, op, dtype):
        self.op = op
        self.dtype = dtype
        self.name = "torch" if dtype == torch.float32 else "torch_fp16"

    def prepare(self, x):
        xin = x.to(self.dtype)
        return lambda: self.op(xin)


class KernelVariant(Variant):
    """one of our cuda kernels at one block size."""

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
        launch = self.lib.launcher(self.kernel, xin, out, self.block)

        def fn():
            launch()
            return out

        return fn


class Workload:
    name = "workload"  # also the csrc/<name> folder its kernels are in
    pass_metric = None  # the error from errors() that decides pass / fail
    tolerance = {torch.float32: 1e-4, torch.float16: 1e-2}  # fp16 keeps ~3 significant digits

    def __init__(self, blocks=(256,), kernels=True):
        """kernels=False leaves out the cuda kernels, e.g. before they're built."""
        self.variants = [TorchVariant(self.torch_op, dtype) for dtype in (torch.float32, torch.float16)]
        self.kernel_build = ""  # fingerprint of the compiled kernels, saved with every result
        if kernels:
            from keb.kernel_lib import KernelLib

            lib = KernelLib(self.name)
            self.check_lib(lib)
            self.kernel_build = lib.build_id
            self.variants += [KernelVariant(lib, k, b) for k in lib.variants for b in blocks]

    def torch_op(self, x):
        """the operation in pytorch, over the last dimension of x."""
        raise NotImplementedError

    def errors(self, got, ref, dtype):
        """error metrics for a chunk of rows: got and ref are fp64, dtype is what the variant output."""
        raise NotImplementedError

    def check_lib(self, lib):
        """raise if the compiled kernels disagree with this file (e.g. a constant); nothing by default."""

    def make_input(self, shape, seed):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        return torch.randn(*shape, device="cuda", generator=gen)

    def reference(self, x):
        return self.torch_op(x.double())

    def check(self, out, ref):
        """compare an output with the reference. returns (ok, dict of worst errors)."""
        rows = max(1, CHECK_CHUNK_ELEMS // ref.shape[1])
        worst = {}
        for i in range(0, ref.shape[0], rows):
            for k, v in self.errors(out[i:i + rows].double(), ref[i:i + rows], out.dtype).items():
                worst[k] = max(worst.get(k, 0.0), v)
        # max() skips NaN, so check for it separately
        if torch.isnan(out).any():
            worst = {k: float("nan") for k in worst}
        return worst[self.pass_metric] <= self.tolerance[out.dtype], worst

    def min_bytes(self, shape, dtype):
        """the least any implementation has to move: read the input once, write the output once."""
        M, N = shape
        return 2 * M * N * (torch.finfo(dtype).bits // 8)
