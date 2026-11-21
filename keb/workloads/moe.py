"""moe routing (top-k gating) over router logits, M tokens x N experts. kernels: csrc/moe (R0-R6, plus
R5_split_norm and R5_split_softmax: R5 split into two kernels, for the fusion ablation).

for each token: p = softmax(logits), keep the k largest p, renormalise them to sum to 1
(Mixtral, Qwen3-MoE). two outputs: weights [M, k] in the input dtype and expert ids [M, k],
largest weight first. k comes from the number of experts, see topk().
"""

import ctypes

import torch

from baseline.reference_impl import torch_reference
from keb.workload import Workload


def topk(n_experts):
    """k for E experts: 2 for 8 (Mixtral), 4 for 16 (DBRX), 8 from 32 up (OLMoE, Qwen3-MoE, DeepSeek-V3).
    the kernels use the same rule (moe_topk in csrc/moe/kernels.cuh); check_lib makes sure."""
    return min(8, max(1, n_experts // 4))


class MoeWorkload(Workload):
    name = "moe"
    # right weights, and the right experts (a different expert only passes if it ties with the right one)
    pass_metric = ("max_weight_err", "max_id_err")
    kernel_outputs = 2
    # 256 MB / 16 MB of fp32 logits like the other workloads, at the expert counts of real models:
    # 8 (Mixtral), 16 (DBRX), 64 (OLMoE), 256 (DeepSeek-V3). only the expert count changes
    shapes = {
        "dram": "8388608x8,4194304x16,1048576x64,262144x256",
        "l2": "524288x8,262144x16,65536x64,16384x256",
        "clocks": "1048576x64,65536x64",  # one DRAM-bound, one L2-resident
        # the same clock sweep at the other expert counts (scripts/run_all.py: moe_clocks_e8, ...)
        "clocks_e8": "8388608x8,524288x8",
        "clocks_e16": "4194304x16,262144x16",
        "clocks_e256": "262144x256,16384x256",
    }
    # the ladder without the fusion-ablation variants (R5_split_*), for the clock sweeps
    ladder_variants = "torch*,R0*,R1*,R2*,R3*,R4*,R5_group*,R6*"
    # E = 6 and 1000 aren't multiples of 4, so R5/R6 must refuse them; 60 leaves part of a lane's slots
    # empty; 1000 is too many experts for R3-R6; row counts don't fill the last block
    check_shapes = [(1000, 8), (513, 6), (257, 60), (100, 64), (37, 256), (16, 512), (8, 1000)]

    def torch_op(self, x):
        return torch_reference.moe_route(x, topk(x.shape[1]))

    def torch_ops(self):
        # torch: hugging face's softmax -> top-k -> renormalise (R0's order of steps).
        # torch_logit_topk: top-k -> softmax of the k winners (R1's), so the gap from torch is the algebra
        # inside pytorch, and the gap to R1 is fusion alone
        return {"torch": self.torch_op,
                "torch_logit_topk": lambda x: torch_reference.moe_route_logit_topk(x, topk(x.shape[1]))}

    def reference(self, x):
        # the full fp64 softmax. errors() takes its top-k, and uses all of it to judge the expert ids
        return torch.softmax(x.double(), dim=-1)

    def make_output(self, x):
        M, E = x.shape
        k = topk(E)
        return (torch.empty(M, k, dtype=x.dtype, device=x.device),
                torch.empty(M, k, dtype=torch.int32, device=x.device))

    def errors(self, got, ref, dtype):
        weights, ids = got
        E, k = ref.shape[1], weights.shape[1]
        top = ref.topk(k, dim=1).values  # the true top-k probabilities, largest first
        ids = ids.long()
        valid = ((ids >= 0) & (ids < E)).all() and (ids.sort(dim=1).values.diff(dim=1) != 0).all()
        return {
            "max_weight_err": (weights - top / top.sum(dim=1, keepdim=True)).abs().max().item(),
            # the probability of the expert picked at each rank minus the true one at that rank:
            # 0 for the right experts (or one that ties), inf for out of range or repeated ids
            "max_id_err": (ref.gather(1, ids) - top).abs().max().item() if valid else float("inf"),
        }

    def check_lib(self, lib):
        kernel_k = lib.function("topk", [ctypes.c_int], ctypes.c_int)
        wrong = [E for E in range(1, 1025) if kernel_k(E) != topk(E)]
        if wrong:
            raise RuntimeError(f"the kernels pick a different k from keb/workloads/moe.py for E = {wrong[:5]}...")

    def min_bytes(self, shape, dtype):
        """read the logits once, write the weights and int32 ids once."""
        M, E = shape
        size = torch.finfo(dtype).bits // 8
        return M * E * size + M * topk(E) * (size + 4)
