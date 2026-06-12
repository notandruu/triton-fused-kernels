from __future__ import annotations

import pytest

from kernels.references import safe_softmax_reference
from kernels.softmax import safe_softmax, safe_softmax_forward
from tests.conftest import available_dtypes, cuda_randn, dtype_ids, tolerances, torch
from tests.shapes import SOFTMAX_SHAPES


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", available_dtypes(), ids=dtype_ids)
@pytest.mark.parametrize("shape", SOFTMAX_SHAPES)
def test_safe_softmax_forward_matches_eager(dtype, shape):
    n_cols = shape[-1]
    x = cuda_randn(shape, dtype, seed=7000 + n_cols)

    got = safe_softmax_forward(x)
    expected = safe_softmax_reference(x)

    torch.testing.assert_close(got, expected, **tolerances(dtype))


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", available_dtypes(), ids=dtype_ids)
@pytest.mark.parametrize("shape", SOFTMAX_SHAPES)
def test_safe_softmax_rows_sum_to_one(dtype, shape):
    n_cols = shape[-1]
    x = cuda_randn(shape, dtype, seed=8000 + n_cols)

    got = safe_softmax_forward(x)
    row_sums = got.float().sum(dim=-1)

    torch.testing.assert_close(row_sums, torch.ones_like(row_sums), rtol=1e-3, atol=1e-3)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", available_dtypes(), ids=dtype_ids)
@pytest.mark.parametrize("shape", SOFTMAX_SHAPES)
def test_safe_softmax_backward_matches_autograd(dtype, shape):
    n_cols = shape[-1]
    x = cuda_randn(shape, dtype, seed=9000 + n_cols).requires_grad_(True)
    dy = cuda_randn(shape, dtype, seed=10000 + n_cols)

    got = safe_softmax(x)
    got.backward(dy)

    x_ref = x.detach().clone().requires_grad_(True)
    expected = safe_softmax_reference(x_ref)
    expected.backward(dy.detach().clone())

    torch.testing.assert_close(x.grad, x_ref.grad, **tolerances(dtype))
