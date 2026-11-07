"""the baseline: pytorch's own softmax and layer_norm, called as-is, and moe routing as hugging face's mixtral
does it (plus the cheaper top-k-first way of writing it in pytorch)."""

import torch
import torch.nn.functional as F


def softmax(x):
    """softmax over the last dimension of x."""
    return torch.softmax(x, dim=-1)


def layer_norm(x, eps):
    """layernorm (no gamma / beta) over the last dimension of x. eps must match the kernels'."""
    return F.layer_norm(x, x.shape[-1:], eps=eps)


def moe_route(logits, k):
    """moe top-k gating over the last dimension (experts) of logits, as in hugging face's MixtralSparseMoeBlock:
    softmax in fp32, top-k, renormalise the k weights to sum to 1, back to the input dtype.
    returns (weights, expert ids), largest weight first."""
    weights = torch.softmax(logits, dim=-1, dtype=torch.float)
    weights, ids = torch.topk(weights, k, dim=-1)
    weights /= weights.sum(dim=-1, keepdim=True)
    return weights.to(logits.dtype), ids


def moe_route_logit_topk(logits, k):
    """the same routing with top-k first, as in mistral's reference implementation: softmax is monotonic, so
    the top-k logits are the top-k probabilities, and renormalising cancels the full softmax's denominator.
    softmax over just the k winners (in fp32). same algorithm as kernel R1, so torch_logit_topk vs R1 is fusion alone."""
    top, ids = torch.topk(logits, k, dim=-1)
    return torch.softmax(top, dim=-1, dtype=torch.float).to(logits.dtype), ids
