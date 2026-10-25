"""the baseline: pytorch's own softmax and layer_norm, called as-is."""

import torch
import torch.nn.functional as F


def softmax(x):
    """softmax over the last dimension of x."""
    return torch.softmax(x, dim=-1)


def layer_norm(x, eps):
    """layernorm (no gamma / beta) over the last dimension of x. eps must match the kernels'."""
    return F.layer_norm(x, x.shape[-1:], eps=eps)
