"""PyTorch eager references used by correctness tests and benchmarks."""

from __future__ import annotations

from ._imports import optional_import

_TORCH = optional_import("torch")


def _torch():
    return _TORCH.require()


def rms_norm_reference(x, weight, eps: float = 1e-6):
    """RMSNorm over the last dimension with fp32 accumulation semantics."""

    torch = _torch()
    x_f32 = x.float()
    weight_f32 = weight.float()
    rstd = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f32 * rstd * weight_f32).to(dtype=x.dtype)


def rms_norm_backward_reference(dy, x, weight, eps: float = 1e-6):
    """Autograd reference for RMSNorm backward on the same input values."""

    x_ref = x.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    y_ref = rms_norm_reference(x_ref, weight_ref, eps)
    y_ref.backward(dy.detach().clone())
    return x_ref.grad, weight_ref.grad


def safe_softmax_reference(x):
    """Numerically stable softmax over the final dimension."""

    torch = _torch()
    x_f32 = x.float()
    shifted = x_f32 - torch.amax(x_f32, dim=-1, keepdim=True)
    numerator = torch.exp(shifted)
    denominator = torch.sum(numerator, dim=-1, keepdim=True)
    return (numerator / denominator).to(dtype=x.dtype)
