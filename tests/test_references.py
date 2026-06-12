from __future__ import annotations

import pytest

from kernels.references import rms_norm_reference, safe_softmax_reference
from tests.conftest import available_dtypes, cuda_randn, dtype_ids, tolerances, torch


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", available_dtypes(), ids=dtype_ids)
def test_rmsnorm_reference_matches_direct_formula(dtype):
    x = cuda_randn((3, 257), dtype, seed=1001)
    weight = cuda_randn((257,), dtype, seed=1002)

    got = rms_norm_reference(x, weight, eps=1e-6)
    x_f32 = x.float()
    expected = (
        x_f32
        * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        * weight.float()
    ).to(dtype)

    torch.testing.assert_close(got, expected, **tolerances(dtype))


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", available_dtypes(), ids=dtype_ids)
def test_safe_softmax_reference_matches_torch_softmax(dtype):
    x = cuda_randn((4, 333), dtype, seed=1003)

    got = safe_softmax_reference(x)
    expected = torch.softmax(x.float(), dim=-1).to(dtype)

    torch.testing.assert_close(got, expected, **tolerances(dtype))
