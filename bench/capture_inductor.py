from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("TORCH_LOGS", "output_code")
os.environ.setdefault("TORCH_COMPILE_DEBUG", "1")

import torch

from bench.config import parse_shape
from bench.run_bench import DTYPE_MAP, eager_rmsnorm, eager_softmax


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one compiled eager op and emit TorchInductor codegen logs.")
    parser.add_argument("--op", choices=["rmsnorm", "softmax"], required=True)
    parser.add_argument("--shape", required=True, help="Shape such as 4096x4097.")
    parser.add_argument("--dtype", choices=sorted(DTYPE_MAP), default="fp16")
    parser.add_argument("--output-dir", type=Path, default=Path("bench/results/inductor"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to capture Inductor code")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch._inductor.config.trace.enabled = True
    torch._inductor.config.trace.debug_dir = str(args.output_dir)

    shape = parse_shape(args.shape)
    dtype = DTYPE_MAP[args.dtype]
    generator = torch.Generator(device="cuda")
    generator.manual_seed(186818 + shape[-1])
    x = torch.randn(shape, device="cuda", dtype=dtype, generator=generator)

    if args.op == "rmsnorm":
        weight = torch.randn((shape[-1],), device="cuda", dtype=dtype, generator=generator)
        compiled = torch.compile(eager_rmsnorm, fullgraph=True, dynamic=False)
        compiled(x, weight)
    else:
        compiled = torch.compile(eager_softmax, fullgraph=True, dynamic=False)
        compiled(x)

    torch.cuda.synchronize()
    print(f"Inductor debug artifacts written under {args.output_dir}")


if __name__ == "__main__":
    main()
