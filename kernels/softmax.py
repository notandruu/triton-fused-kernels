"""Safe softmax kernels over the final dimension."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .triton_utils import choose_block_size, choose_num_warps, flatten_last_dim, require_cuda_tensor


@triton.jit
def _safe_softmax_fwd_kernel(
    x_ptr,
    y_ptr,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    row_start = row * n_cols
    offsets = tl.arange(0, BLOCK_SIZE)
    row_max = tl.full((), -float("inf"), tl.float32)

    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + offsets
        mask = cols < n_cols
        x = tl.load(x_ptr + row_start + cols, mask=mask, other=-float("inf")).to(tl.float32)
        row_max = tl.maximum(row_max, tl.max(x, axis=0))

    denom = tl.full((), 0.0, tl.float32)
    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + offsets
        mask = cols < n_cols
        x = tl.load(x_ptr + row_start + cols, mask=mask, other=-float("inf")).to(tl.float32)
        numerator = tl.exp(x - row_max)
        denom += tl.sum(numerator, axis=0)

    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + offsets
        mask = cols < n_cols
        x = tl.load(x_ptr + row_start + cols, mask=mask, other=-float("inf")).to(tl.float32)
        y = tl.exp(x - row_max) / denom
        tl.store(y_ptr + row_start + cols, y, mask=mask)


@triton.jit
def _safe_softmax_bwd_kernel(
    dy_ptr,
    y_ptr,
    dx_ptr,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    row_start = row * n_cols
    offsets = tl.arange(0, BLOCK_SIZE)
    dot = tl.full((), 0.0, tl.float32)

    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + offsets
        mask = cols < n_cols
        dy = tl.load(dy_ptr + row_start + cols, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + row_start + cols, mask=mask, other=0.0).to(tl.float32)
        dot += tl.sum(dy * y, axis=0)

    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + offsets
        mask = cols < n_cols
        dy = tl.load(dy_ptr + row_start + cols, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + row_start + cols, mask=mask, other=0.0).to(tl.float32)
        dx = y * (dy - dot)
        tl.store(dx_ptr + row_start + cols, dx, mask=mask)


def _validate_softmax_input(x) -> None:
    require_cuda_tensor(x, "x")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("x must be fp16, bf16, or fp32")


def safe_softmax_forward(x, *, max_block_size: int = 1024):
    """Run numerically stable softmax over the final dimension."""

    _validate_softmax_input(x)
    x_2d, n_cols = flatten_last_dim(x)
    y_2d = torch.empty_like(x_2d)
    block_size = choose_block_size(n_cols, max_block_size)
    _safe_softmax_fwd_kernel[(x_2d.shape[0],)](
        x_2d,
        y_2d,
        n_cols,
        BLOCK_SIZE=block_size,
        num_warps=choose_num_warps(block_size),
    )
    return y_2d.view_as(x)


def safe_softmax_backward(dy, y, *, max_block_size: int = 1024):
    """Run softmax backward using saved forward output."""

    require_cuda_tensor(dy, "dy")
    require_cuda_tensor(y, "y")
    if dy.shape != y.shape:
        raise ValueError("dy shape must match y shape")
    dy_2d, n_cols = flatten_last_dim(dy)
    y_2d, _ = flatten_last_dim(y)
    dx_2d = torch.empty_like(dy_2d)
    block_size = choose_block_size(n_cols, max_block_size)
    _safe_softmax_bwd_kernel[(dy_2d.shape[0],)](
        dy_2d,
        y_2d,
        dx_2d,
        n_cols,
        BLOCK_SIZE=block_size,
        num_warps=choose_num_warps(block_size),
    )
    return dx_2d.view_as(dy)


class _SafeSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, max_block_size: int):
        y = safe_softmax_forward(x, max_block_size=max_block_size)
        ctx.save_for_backward(y)
        ctx.max_block_size = int(max_block_size)
        return y

    @staticmethod
    def backward(ctx, dy):
        (y,) = ctx.saved_tensors
        dx = safe_softmax_backward(dy.contiguous(), y, max_block_size=ctx.max_block_size)
        return dx, None


def safe_softmax(x, *, max_block_size: int = 1024):
    """Autograd-enabled safe softmax over the final dimension."""

    return _SafeSoftmax.apply(x, int(max_block_size))
