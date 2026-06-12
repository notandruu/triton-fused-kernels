from __future__ import annotations

from bench.bytes import bytes_for_case, gbs, rmsnorm_forward_bytes, softmax_forward_bytes
from bench.config import BenchCase, expand_cases, parse_shape, parse_shapes


def test_parse_shape_accepts_multi_dim_rows():
    assert parse_shape("2x3x4096") == (2, 3, 4096)


def test_parse_shapes_accepts_comma_separated_values():
    assert parse_shapes("1024x1024, 2x3x777") == [(1024, 1024), (2, 3, 777)]


def test_expand_cases_orders_ops_dtypes_and_shapes():
    cases = expand_cases(["rmsnorm", "softmax"], ["fp16"], [(4, 128)])
    assert cases == [
        BenchCase(op="rmsnorm", dtype="fp16", shape=(4, 128)),
        BenchCase(op="softmax", dtype="fp16", shape=(4, 128)),
    ]


def test_rmsnorm_byte_model_counts_two_x_reads_and_one_write():
    assert rmsnorm_forward_bytes((4, 8), "fp16") == (32 * 2) + (32 * 2) + (8 * 2) + (32 * 2) + (4 * 4)


def test_softmax_byte_model_counts_three_x_reads_and_one_write():
    assert softmax_forward_bytes((4, 8), "bf16") == 4 * 8 * 2 * 4


def test_gbs_uses_decimal_units():
    assert gbs(bytes_for_case("softmax", (1024, 1024), "fp32"), median_ms=1.0) == 16.777216
