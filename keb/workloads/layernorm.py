"""layernorm (no gamma / beta) over the last dimension of an M x N matrix. kernels: csrc/layernorm (L0-L3)."""

import ctypes

from baseline.reference_impl import torch_reference
from keb.workload import Workload

# the kernels' epsilon (pytorch's default is 1e-5)
EPS = 1e-6

# relative error skips elements closer to zero than this, where it means nothing
REL_THRESHOLD = 1e-2


class LayerNormWorkload(Workload):
    name = "layernorm"
    # outputs cross zero, so pass / fail goes on absolute error
    pass_metric = "max_abs_err"

    def torch_op(self, x):
        return torch_reference.layer_norm(x, EPS)

    def errors(self, got, ref, dtype):
        diff = (got - ref).abs()
        big = ref.abs() >= REL_THRESHOLD
        return {
            "max_abs_err": diff.max().item(),
            "max_rel_err": (diff[big] / ref[big].abs()).max().item(),
            "max_row_mean": got.mean(dim=1).abs().max().item(),  # each row should average 0
        }

    def check_lib(self, lib):
        eps = lib.function("eps", restype=ctypes.c_float)()
        if abs(eps - EPS) > 1e-12:
            raise RuntimeError(f"the kernels use eps={eps} but keb/workloads/layernorm.py uses {EPS}")
