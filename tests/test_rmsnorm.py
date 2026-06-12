from __future__ import annotations

import pytest

from kernels.references import rms_norm_backward_reference, rms_norm_reference
from kernels.cuda_rmsnorm import rms_norm_cuda_forward
from kernels.rmsnorm import rms_norm, rms_norm_forward
from tests.conftest import available_dtypes, cuda_randn, dtype_ids, tolerances, torch
from tests.shapes import RMSNORM_SHAPES


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", available_dtypes(), ids=dtype_ids)
@pytest.mark.parametrize("shape", RMSNORM_SHAPES)
def test_rmsnorm_forward_matches_eager(dtype, shape):
    n_cols = shape[-1]
    x = cuda_randn(shape, dtype, seed=2000 + n_cols)
    weight = cuda_randn((n_cols,), dtype, seed=3000 + n_cols)

    got = rms_norm_forward(x, weight, eps=1e-6)
    expected = rms_norm_reference(x, weight, eps=1e-6)

    torch.testing.assert_close(got, expected, **tolerances(dtype))


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", available_dtypes(), ids=dtype_ids)
@pytest.mark.parametrize("shape", RMSNORM_SHAPES)
def test_cuda_cpp_rmsnorm_forward_matches_eager(dtype, shape):
    n_cols = shape[-1]
    x = cuda_randn(shape, dtype, seed=2500 + n_cols)
    weight = cuda_randn((n_cols,), dtype, seed=3500 + n_cols)

    got = rms_norm_cuda_forward(x, weight, eps=1e-6)
    expected = rms_norm_reference(x, weight, eps=1e-6)

    torch.testing.assert_close(got, expected, **tolerances(dtype))


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", available_dtypes(), ids=dtype_ids)
@pytest.mark.parametrize("shape", RMSNORM_SHAPES)
def test_rmsnorm_backward_matches_autograd(dtype, shape):
    n_cols = shape[-1]
    x = cuda_randn(shape, dtype, seed=4000 + n_cols).requires_grad_(True)
    weight = cuda_randn((n_cols,), dtype, seed=5000 + n_cols).requires_grad_(True)
    dy = cuda_randn(shape, dtype, seed=6000 + n_cols)

    got = rms_norm(x, weight, eps=1e-6)
    got.backward(dy)
    expected_dx, expected_dw = rms_norm_backward_reference(dy, x.detach(), weight.detach(), eps=1e-6)

    torch.testing.assert_close(x.grad, expected_dx, **tolerances(dtype))
    torch.testing.assert_close(weight.grad, expected_dw, **tolerances(dtype))
