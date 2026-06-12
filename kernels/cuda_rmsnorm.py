"""CUDA C++ RMSNorm baseline extension."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from .triton_utils import flatten_last_dim, require_cuda_tensor

_EXTENSION = None


def _load_extension():
    global _EXTENSION
    if _EXTENSION is None:
        source_dir = Path(__file__).resolve().parents[1] / "cuda"
        _EXTENSION = load(
            name="rmsnorm_cuda_ext",
            sources=[
                str(source_dir / "rmsnorm_cuda.cpp"),
                str(source_dir / "rmsnorm_cuda_kernel.cu"),
            ],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            with_cuda=True,
            verbose=os.environ.get("CUDA_EXT_VERBOSE", "0") == "1",
        )
    return _EXTENSION


def rms_norm_cuda_forward(x, weight, eps: float = 1e-6):
    """Run the hand-written CUDA C++ RMSNorm forward baseline."""

    require_cuda_tensor(x, "x")
    require_cuda_tensor(weight, "weight")
    if weight.ndim != 1:
        raise ValueError("weight must be one-dimensional")
    if x.shape[-1] != weight.numel():
        raise ValueError("x.shape[-1] must match weight.numel()")
    if x.dtype != weight.dtype:
        raise TypeError("CUDA C++ RMSNorm baseline requires x and weight to share dtype")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("x and weight must be fp16, bf16, or fp32")

    x_2d, _ = flatten_last_dim(x)
    y_2d = _load_extension().rmsnorm_forward(x_2d, weight.contiguous(), float(eps))
    return y_2d.view_as(x)
