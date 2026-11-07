from keb.workloads.layernorm import LayerNormWorkload
from keb.workloads.moe import MoeWorkload
from keb.workloads.softmax import SoftmaxWorkload

# every workload the scripts can run, by name
WORKLOADS = {w.name: w for w in (SoftmaxWorkload, LayerNormWorkload, MoeWorkload)}
