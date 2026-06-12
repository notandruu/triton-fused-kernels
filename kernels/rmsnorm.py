"""Fused RMSNorm forward and backward kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .triton_utils import (
    ceil_div,
    choose_block_size,
    choose_num_warps,
    flatten_last_dim,
    require_cuda_tensor,
)


@triton.jit
def _rmsnorm_stats_kernel(
    x_ptr,
    rstd_ptr,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    row_start = row * n_cols
    offsets = tl.arange(0, BLOCK_SIZE)
    ss = tl.full((), 0.0, tl.float32)

    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + offsets
        mask = cols < n_cols
        x = tl.load(x_ptr + row_start + cols, mask=mask, other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=0)

    tl.store(rstd_ptr + row, tl.rsqrt(ss / n_cols + eps))


@triton.jit
def _rmsnorm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    row_start = row * n_cols
    offsets = tl.arange(0, BLOCK_SIZE)
    ss = tl.full((), 0.0, tl.float32)

    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + offsets
        mask = cols < n_cols
        x = tl.load(x_ptr + row_start + cols, mask=mask, other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=0)

    rstd = tl.rsqrt(ss / n_cols + eps)
    tl.store(rstd_ptr + row, rstd)

    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + offsets
        mask = cols < n_cols
        x = tl.load(x_ptr + row_start + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = x * rstd * w
        tl.store(y_ptr + row_start + cols, y, mask=mask)


@triton.jit
def _rmsnorm_bwd_dx_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    row_start = row * n_cols
    offsets = tl.arange(0, BLOCK_SIZE)
    dot = tl.full((), 0.0, tl.float32)
    rstd = tl.load(rstd_ptr + row).to(tl.float32)

    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + offsets
        mask = cols < n_cols
        x = tl.load(x_ptr + row_start + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row_start + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dot += tl.sum(dy * w * x, axis=0)

    coeff = (rstd * rstd * rstd / n_cols) * dot

    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + offsets
        mask = cols < n_cols
        x = tl.load(x_ptr + row_start + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row_start + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dx = rstd * dy * w - coeff * x
        tl.store(dx_ptr + row_start + cols, dx, mask=mask)


@triton.jit
def _rmsnorm_bwd_dw_kernel(
    dy_ptr,
    x_ptr,
    rstd_ptr,
    dw_ptr,
    n_rows: tl.constexpr,
    n_cols: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < n_rows) & (cols[None, :] < n_cols)
    offsets = rows[:, None] * n_cols + cols[None, :]

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + rows, mask=rows < n_rows, other=0.0).to(tl.float32)
    partial = tl.sum(dy * x * rstd[:, None], axis=0)
    tl.atomic_add(dw_ptr + cols, partial, sem="relaxed", mask=cols < n_cols)


def _validate_rmsnorm_inputs(x, weight) -> None:
    require_cuda_tensor(x, "x")
    require_cuda_tensor(weight, "weight")
    if weight.ndim != 1:
        raise ValueError("weight must be one-dimensional")
    if x.shape[-1] != weight.numel():
        raise ValueError("x.shape[-1] must match weight.numel()")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("x must be fp16, bf16, or fp32")
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("weight must be fp16, bf16, or fp32")


def _compute_rstd(x_2d, n_cols: int, eps: float, block_size: int):
    rstd = torch.empty((x_2d.shape[0],), device=x_2d.device, dtype=torch.float32)
    _rmsnorm_stats_kernel[(x_2d.shape[0],)](
        x_2d,
        rstd,
        n_cols,
        eps,
        BLOCK_SIZE=block_size,
        num_warps=choose_num_warps(block_size),
    )
    return rstd


def rms_norm_forward(
    x,
    weight,
    eps: float = 1e-6,
    *,
    max_block_size: int = 1024,
    return_rstd: bool = False,
):
    """Run fused RMSNorm forward over the final dimension."""

    _validate_rmsnorm_inputs(x, weight)
    x_2d, n_cols = flatten_last_dim(x)
    weight_c = weight.contiguous()
    y_2d = torch.empty_like(x_2d)
    rstd = torch.empty((x_2d.shape[0],), device=x.device, dtype=torch.float32)
    block_size = choose_block_size(n_cols, max_block_size)

    _rmsnorm_fwd_kernel[(x_2d.shape[0],)](
        x_2d,
        weight_c,
        y_2d,
        rstd,
        n_cols,
        float(eps),
        BLOCK_SIZE=block_size,
        num_warps=choose_num_warps(block_size),
    )

    y = y_2d.view_as(x)
    return (y, rstd) if return_rstd else y


def rms_norm_backward(
    dy,
    x,
    weight,
    eps: float = 1e-6,
    *,
    rstd=None,
    max_block_size: int = 1024,
):
    """Run fused RMSNorm backward and return ``dx, dweight``."""

    _validate_rmsnorm_inputs(x, weight)
    require_cuda_tensor(dy, "dy")
    if dy.shape != x.shape:
        raise ValueError("dy shape must match x shape")

    x_2d, n_cols = flatten_last_dim(x)
    dy_2d, _ = flatten_last_dim(dy)
    weight_c = weight.contiguous()
    block_size = choose_block_size(n_cols, max_block_size)
    if rstd is None:
        rstd = _compute_rstd(x_2d, n_cols, float(eps), block_size)

    dx_2d = torch.empty_like(x_2d)
    _rmsnorm_bwd_dx_kernel[(x_2d.shape[0],)](
        dy_2d,
        x_2d,
        weight_c,
        rstd,
        dx_2d,
        n_cols,
        BLOCK_SIZE=block_size,
        num_warps=choose_num_warps(block_size),
    )

    dw_acc = torch.zeros((n_cols,), device=x.device, dtype=torch.float32)
    block_n = min(1024, choose_block_size(n_cols, 1024))
    block_m = 16
    _rmsnorm_bwd_dw_kernel[(ceil_div(n_cols, block_n), ceil_div(x_2d.shape[0], block_m))](
        dy_2d,
        x_2d,
        rstd,
        dw_acc,
        x_2d.shape[0],
        n_cols,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=choose_num_warps(block_n),
    )

    return dx_2d.view_as(x), dw_acc.to(dtype=weight.dtype)


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps: float, max_block_size: int):
        y, rstd = rms_norm_forward(
            x,
            weight,
            eps,
            max_block_size=max_block_size,
            return_rstd=True,
        )
        ctx.save_for_backward(x.contiguous(), weight.contiguous(), rstd)
        ctx.eps = float(eps)
        ctx.max_block_size = int(max_block_size)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, rstd = ctx.saved_tensors
        dx, dw = rms_norm_backward(
            dy.contiguous(),
            x,
            weight,
            ctx.eps,
            rstd=rstd,
            max_block_size=ctx.max_block_size,
        )
        return dx, dw, None, None


def rms_norm(x, weight, eps: float = 1e-6, *, max_block_size: int = 1024):
    """Autograd-enabled RMSNorm using the fused Triton kernels."""

    return _RMSNorm.apply(x, weight, float(eps), int(max_block_size))
