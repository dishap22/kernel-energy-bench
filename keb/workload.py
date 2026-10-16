"""The two interfaces the harness uses: Workload and Variant.

A workload is one operation (softmax, LayerNorm, ...): it makes inputs, computes
an FP64 reference and checks outputs. Each way of computing it (a CUDA kernel,
PyTorch, ...) is a Variant. The runner only talks to these interfaces, so it
never needs kernel-specific knowledge like vector widths or alignment: each
variant says for itself whether it can run a given shape.
"""


class Variant:
    """One implementation of a workload."""

    name = "variant"
    dtype = None  # torch dtype the variant reads and writes

    def supported(self, shape):
        """None if this variant can run the shape, otherwise the reason it can't."""
        return None

    def prepare(self, x):
        """Get ready to run on input x and return fn.

        fn() launches one call on the current CUDA stream and returns the output
        tensor. Slow one-off work (dtype conversion, allocating outputs) happens
        here, so fn() itself is cheap to call thousands of times.
        """
        raise NotImplementedError


class Workload:
    name = "workload"
    variants = []

    def make_input(self, shape, seed):
        """A deterministic fp32 input on the GPU."""
        raise NotImplementedError

    def reference(self, x):
        """The FP64 ground truth for input x."""
        raise NotImplementedError

    def check(self, out, ref):
        """Compare an output with the reference. Returns (ok, dict of error metrics)."""
        raise NotImplementedError

    def min_bytes(self, shape, dtype):
        """The fewest bytes any implementation must read and write, for bandwidth numbers."""
        raise NotImplementedError
