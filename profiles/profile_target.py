from __future__ import annotations

import argparse

import torch

from bench.config import parse_shape
from bench.run_bench import DTYPE_MAP, eager_rmsnorm, eager_softmax
from kernels.cuda_rmsnorm import rms_norm_cuda_forward
from kernels.rmsnorm import rms_norm_forward
from kernels.softmax import safe_softmax_forward


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Target workload for Nsight Compute.")
    parser.add_argument("--op", choices=["rmsnorm", "softmax"], required=True)
    parser.add_argument("--backend", choices=["triton", "inductor", "cuda_cpp"], required=True)
    parser.add_argument("--shape", required=True)
    parser.add_argument("--dtype", choices=sorted(DTYPE_MAP), default="fp16")
    parser.add_argument("--iters", type=int, default=25)
    return parser.parse_args()


def make_inputs(args):
    shape = parse_shape(args.shape)
    dtype = DTYPE_MAP[args.dtype]
    generator = torch.Generator(device="cuda")
    generator.manual_seed(4242 + shape[-1])
    x = torch.randn(shape, device="cuda", dtype=dtype, generator=generator)
    if args.op == "rmsnorm":
        weight = torch.randn((shape[-1],), device="cuda", dtype=dtype, generator=generator)
        return x, weight
    return (x,)


def make_workload(args, inputs):
    if args.op == "rmsnorm" and args.backend == "triton":
        return lambda: rms_norm_forward(inputs[0], inputs[1])
    if args.op == "rmsnorm" and args.backend == "cuda_cpp":
        return lambda: rms_norm_cuda_forward(inputs[0], inputs[1])
    if args.op == "softmax" and args.backend == "triton":
        return lambda: safe_softmax_forward(inputs[0])
    if args.op == "rmsnorm" and args.backend == "inductor":
        compiled = torch.compile(eager_rmsnorm, fullgraph=True, dynamic=False)
        compiled(inputs[0], inputs[1])
        torch.cuda.synchronize()
        return lambda: compiled(inputs[0], inputs[1])
    if args.op == "softmax" and args.backend == "inductor":
        compiled = torch.compile(eager_softmax, fullgraph=True, dynamic=False)
        compiled(inputs[0])
        torch.cuda.synchronize()
        return lambda: compiled(inputs[0])
    raise ValueError(f"unsupported target: {args.op} {args.backend}")


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for profiling")

    inputs = make_inputs(args)
    workload = make_workload(args, inputs)
    for _ in range(5):
        workload()
    torch.cuda.synchronize()

    torch.cuda.nvtx.range_push(f"{args.op}:{args.backend}:{args.shape}:{args.dtype}")
    for _ in range(args.iters):
        workload()
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
