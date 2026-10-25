"""softmax over the last dimension of an M x N matrix. kernels: csrc/softmax (S0-S8)."""

import torch

from baseline.reference_impl import torch_reference
from keb.workload import Workload


class SoftmaxWorkload(Workload):
    name = "softmax"
    pass_metric = "max_rel_err"

    def torch_op(self, x):
        return torch_reference.softmax(x)

    def errors(self, got, ref, dtype):
        # relative error only counts elements >= 1e-3 of 1/N otherwise tiny probabilities dominate. 
        # it also skips fp16 below 6.1e-5 as they have fewer digits, so big relative errors there are just rounding
        big = ref >= max(1e-3 / ref.shape[1], torch.finfo(dtype).tiny)
        return {
            "max_rel_err": ((got - ref).abs()[big] / ref[big]).max().item(),
            "max_sum_err": (got.sum(dim=1) - 1).abs().max().item(),  # each row should sum to 1
        }
