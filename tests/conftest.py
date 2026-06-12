from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


def pytest_configure(config):
    config.addinivalue_line("markers", "cuda: tests that require a CUDA GPU")


def require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is required", allow_module_level=True)


def dtype_ids(dtype):
    return str(dtype).replace("torch.", "")


def available_dtypes():
    require_cuda()
    dtypes = [torch.float32, torch.float16]
    if torch.cuda.is_bf16_supported():
        dtypes.append(torch.bfloat16)
    return dtypes


def tolerances(dtype):
    if dtype is torch.float32:
        return {"rtol": 1e-5, "atol": 1e-5}
    return {"rtol": 1e-2, "atol": 1e-2}


def cuda_randn(shape, dtype, seed):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    return torch.randn(shape, device="cuda", dtype=dtype, generator=generator)
