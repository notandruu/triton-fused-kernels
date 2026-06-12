from __future__ import annotations

import torch


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    x = torch.randn((4096, 4096), device="cuda", dtype=torch.float16)
    y = torch.empty_like(x)
    for _ in range(8):
        y.copy_(x * 1.125)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
