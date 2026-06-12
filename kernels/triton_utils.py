"""Shared launch helpers for Triton kernels."""

from __future__ import annotations


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def next_power_of_2(value: int) -> int:
    if value < 1:
        raise ValueError("value must be positive")
    return 1 << (value - 1).bit_length()


def choose_block_size(n_cols: int, max_block_size: int = 1024) -> int:
    """Choose a power-of-two tile while allowing multi-tile rows."""

    return min(max_block_size, max(16, next_power_of_2(min(n_cols, max_block_size))))


def choose_num_warps(block_size: int) -> int:
    if block_size >= 1024:
        return 8
    if block_size >= 256:
        return 4
    return 1


def require_cuda_tensor(tensor, name: str) -> None:
    if not getattr(tensor, "is_cuda", False):
        raise ValueError(f"{name} must be a CUDA tensor")


def flatten_last_dim(tensor):
    if tensor.ndim < 1:
        raise ValueError("expected at least one dimension")
    n_cols = tensor.shape[-1]
    return tensor.contiguous().view(-1, n_cols), n_cols
