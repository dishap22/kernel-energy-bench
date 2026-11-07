"""workloads and variants: the only things the runner knows about.

a workload is one operation (softmax, layernorm, ...). each way of computing it
(pytorch, one of our cuda kernels at some block size) is a variant.

to add a workload:
  1. write csrc/<name>/kernels.cu and a <name>_api.cu wrapper (copy csrc/softmax/softmax_api.cu)
  2. subclass Workload in keb/workloads/<name>.py: name, torch_op, errors, pass_metric
     (and shapes / check_shapes if the default M x N shapes don't suit it, torch_ops for more
     than one pytorch baseline)
  3. add it to WORKLOADS in keb/workloads/__init__.py

an op with more than one output (moe routing: weights and expert ids) sets
kernel_outputs and make_output(); its kernels then take one pointer per output.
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

    def __init__(self, op, dtype, name="torch"):
        self.op = op
        self.dtype = dtype
        self.name = name if dtype == torch.float32 else f"{name}_fp16"

    def prepare(self, x):
        xin = x.to(self.dtype)
        return lambda: self.op(xin)


class KernelVariant(Variant):
    """one of our cuda kernels at one block size."""

    def __init__(self, lib, kernel, block, make_output):
        self.lib = lib
        self.kernel = kernel
        self.block = block
        self.make_output = make_output
        self.name = f"{kernel}/b{block}"
        self.dtype = lib.dtype(kernel)

    def supported(self, shape):
        M, N = shape
        if self.lib.supported(self.kernel, M, N, self.block):
            return None
        return f"kernel can't run N={N} with block={self.block}"

    def prepare(self, x):
        xin = x.to(self.dtype)
        out = self.make_output(xin)
        launch = self.lib.launcher(self.kernel, xin, out, self.block)

        def fn():
            launch()
            return out

        return fn


class Workload:
    name = "workload"  # also the csrc/<name> folder its kernels are in
    pass_metric = None  # the error from errors() that decides pass / fail, or a tuple of them that all must pass
    tolerance = {torch.float32: 1e-4, torch.float16: 1e-2}  # fp16 keeps ~3 significant digits
    kernel_outputs = 1  # output tensors each kernel writes (see make_output)
    # shapes for each experiment in scripts/run_all.py, as comma-separated MxN
    shapes = {
        "dram": "65536x1024,16384x4096,4096x16384,2048x32768",  # 256 MB each in fp32, way over the 96 MB L2
        "l2": "4096x1024,1024x4096,256x16384,128x32768",  # 16 MB each in fp32, so it stays in L2
        "clocks": "16384x4096,128x32768",  # one DRAM-bound, one L2-resident
    }
    # awkward shapes for scripts/check_kernels. N=1001 is odd, so the vectorised variants (float4, half2)
    # must refuse it, and the rest get tested on a row length that isn't a power of two
    check_shapes = [(64, 256), (64, 1001), (32, 4096), (8, 32768)]

    def __init__(self, blocks=(256,), kernels=True):
        """kernels=False leaves out the cuda kernels, e.g. before they're built."""
        self.variants = [TorchVariant(op, dtype, name) for name, op in self.torch_ops().items()
                         for dtype in (torch.float32, torch.float16)]
        self.kernel_build = ""  # fingerprint of the compiled kernels, saved with every result
        if kernels:
            from keb.kernel_lib import KernelLib

            lib = KernelLib(self.name, outputs=self.kernel_outputs)
            self.check_lib(lib)
            self.kernel_build = lib.build_id
            self.variants += [KernelVariant(lib, k, b, self.make_output) for k in lib.variants for b in blocks]

    def torch_op(self, x):
        """the operation in pytorch, over the last dimension of x."""
        raise NotImplementedError

    def torch_ops(self):
        """every pytorch baseline, {variant name: fn}; each also runs in fp16 as <name>_fp16. override to add
        another way of writing the op in pytorch. reference() always uses torch_op."""
        return {"torch": self.torch_op}

    def make_output(self, x):
        """the output tensor(s) a kernel writes for input x: one, or a tuple of kernel_outputs."""
        return torch.empty_like(x)

    def errors(self, got, ref, dtype):
        """error metrics for a chunk of rows: got (a tuple if there are several outputs) and ref are fp64,
        dtype is what the variant output (the first output's dtype)."""
        raise NotImplementedError

    def check_lib(self, lib):
        """raise if the compiled kernels disagree with this file (e.g. a constant); nothing by default."""

    def make_input(self, shape, seed):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        return torch.randn(*shape, device="cuda", generator=gen)

    def reference(self, x):
        return self.torch_op(x.double())

    def check(self, out, ref):
        """compare an output (or a tuple of outputs) with the reference. returns (ok, dict of worst errors)."""
        outs = out if isinstance(out, tuple) else (out,)
        dtype = outs[0].dtype
        rows = max(1, CHECK_CHUNK_ELEMS // ref.shape[1])
        worst = {}
        for i in range(0, ref.shape[0], rows):
            got = tuple(o[i:i + rows].double() for o in outs)
            for k, v in self.errors(got if isinstance(out, tuple) else got[0], ref[i:i + rows], dtype).items():
                worst[k] = max(worst.get(k, 0.0), v)
        # max() skips NaN, so check for it separately
        if any(torch.isnan(o).any() for o in outs if o.is_floating_point()):
            worst = {k: float("nan") for k in worst}
        metrics = self.pass_metric if isinstance(self.pass_metric, tuple) else (self.pass_metric,)
        return all(worst[m] <= self.tolerance[dtype] for m in metrics), worst

    def min_bytes(self, shape, dtype):
        """the least any implementation has to move: read the input once, write the output once."""
        M, N = shape
        return 2 * M * N * (torch.finfo(dtype).bits // 8)
