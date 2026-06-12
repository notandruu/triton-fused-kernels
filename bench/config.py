"""Benchmark shape and dtype configuration."""

from __future__ import annotations

from dataclasses import dataclass


DEFAULT_SHAPES = [
    (1024, 1024),
    (2048, 2049),
    (4096, 4096),
    (8192, 8193),
]

DEFAULT_DTYPES = ["fp32", "fp16", "bf16"]


@dataclass(frozen=True)
class BenchCase:
    op: str
    shape: tuple[int, ...]
    dtype: str

    @property
    def rows(self) -> int:
        product = 1
        for dim in self.shape[:-1]:
            product *= dim
        return product

    @property
    def cols(self) -> int:
        return self.shape[-1]


def parse_shape(text: str) -> tuple[int, ...]:
    dims = tuple(int(part) for part in text.lower().replace(",", "x").split("x") if part)
    if len(dims) < 2:
        raise ValueError(f"shape must include rows and columns: {text}")
    if any(dim <= 0 for dim in dims):
        raise ValueError(f"shape dimensions must be positive: {text}")
    return dims


def parse_shapes(text: str | None) -> list[tuple[int, ...]]:
    if not text:
        return list(DEFAULT_SHAPES)
    return [parse_shape(part.strip()) for part in text.split(",") if part.strip()]


def expand_cases(ops: list[str], dtypes: list[str], shapes: list[tuple[int, ...]]) -> list[BenchCase]:
    return [BenchCase(op=op, shape=shape, dtype=dtype) for op in ops for dtype in dtypes for shape in shapes]
