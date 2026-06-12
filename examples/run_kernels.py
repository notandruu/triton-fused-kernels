from __future__ import annotations

import torch

from kernels import rms_norm, safe_softmax


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")

    x = torch.randn((8, 2049), device="cuda", dtype=torch.float16, requires_grad=True)
    weight = torch.randn((2049,), device="cuda", dtype=torch.float16, requires_grad=True)

    y_norm = rms_norm(x, weight)
    y_softmax = safe_softmax(x)
    loss = y_norm.float().sum() + y_softmax.float().sum()
    loss.backward()

    torch.cuda.synchronize()
    print({"rmsnorm": tuple(y_norm.shape), "softmax": tuple(y_softmax.shape)})


if __name__ == "__main__":
    main()
