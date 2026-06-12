"""Byte movement estimates for memory-bound fused kernels."""

from __future__ import annotations

DTYPE_BYTES = {
    "fp32": 4,
    "fp16": 2,
    "bf16": 2,
}


def tensor_numel(shape: tuple[int, ...]) -> int:
    product = 1
    for dim in shape:
        product *= dim
    return product


def rmsnorm_forward_bytes(shape: tuple[int, ...], dtype: str) -> int:
    elem_bytes = DTYPE_BYTES[dtype]
    numel = tensor_numel(shape)
    n_cols = shape[-1]
    n_rows = numel // n_cols
    x_first_pass = numel * elem_bytes
    x_second_pass = numel * elem_bytes
    weight_read = n_cols * elem_bytes
    y_write = numel * elem_bytes
    rstd_write = n_rows * 4
    return x_first_pass + x_second_pass + weight_read + y_write + rstd_write


def softmax_forward_bytes(shape: tuple[int, ...], dtype: str) -> int:
    elem_bytes = DTYPE_BYTES[dtype]
    numel = tensor_numel(shape)
    x_max_pass = numel * elem_bytes
    x_denom_pass = numel * elem_bytes
    x_store_pass = numel * elem_bytes
    y_write = numel * elem_bytes
    return x_max_pass + x_denom_pass + x_store_pass + y_write


def bytes_for_case(op: str, shape: tuple[int, ...], dtype: str) -> int:
    if op == "rmsnorm":
        return rmsnorm_forward_bytes(shape, dtype)
    if op == "softmax":
        return softmax_forward_bytes(shape, dtype)
    raise ValueError(f"unknown op: {op}")


def gbs(bytes_moved: int, median_ms: float) -> float:
    seconds = median_ms / 1_000.0
    return bytes_moved / seconds / 1_000_000_000.0
