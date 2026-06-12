from __future__ import annotations

import pytest

from kernels.triton_utils import ceil_div, choose_block_size, choose_num_warps, next_power_of_2


@pytest.mark.parametrize(
    ("value", "expected"),
    [(1, 1), (2, 2), (3, 4), (17, 32), (1025, 2048)],
)
def test_next_power_of_2(value, expected):
    assert next_power_of_2(value) == expected


def test_next_power_of_2_rejects_zero():
    with pytest.raises(ValueError):
        next_power_of_2(0)


@pytest.mark.parametrize(
    ("n_cols", "expected"),
    [(7, 16), (128, 128), (513, 1024), (2049, 1024), (8192, 1024)],
)
def test_choose_block_size_caps_tiles(n_cols, expected):
    assert choose_block_size(n_cols) == expected


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [(1, 16, 1), (16, 16, 1), (17, 16, 2), (4097, 1024, 5)],
)
def test_ceil_div(a, b, expected):
    assert ceil_div(a, b) == expected


@pytest.mark.parametrize(
    ("block_size", "expected"),
    [(16, 1), (128, 1), (256, 4), (1024, 8)],
)
def test_choose_num_warps(block_size, expected):
    assert choose_num_warps(block_size) == expected
