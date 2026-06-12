from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Callable

import torch
import triton

from bench.bytes import bytes_for_case, gbs
from bench.config import DEFAULT_DTYPES, BenchCase, expand_cases, parse_shapes
from kernels.cuda_rmsnorm import rms_norm_cuda_forward
from kernels.rmsnorm import rms_norm_forward
from kernels.softmax import safe_softmax_forward


DTYPE_MAP = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def backends_for_case(case: BenchCase) -> tuple[str, ...]:
    if case.op == "rmsnorm":
        return ("eager", "inductor", "triton", "cuda_cpp")
    return ("eager", "inductor", "triton")


def eager_rmsnorm(x, weight):
    x_f32 = x.float()
    rstd = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return (x_f32 * rstd * weight.float()).to(dtype=x.dtype)


def eager_softmax(x):
    return torch.softmax(x.float(), dim=-1).to(dtype=x.dtype)


def make_inputs(case: BenchCase):
    dtype = DTYPE_MAP[case.dtype]
    generator = torch.Generator(device="cuda")
    generator.manual_seed(1234 + case.cols + case.rows)
    x = torch.randn(case.shape, device="cuda", dtype=dtype, generator=generator)
    if case.op == "rmsnorm":
        weight = torch.randn((case.cols,), device="cuda", dtype=dtype, generator=generator)
        return (x, weight)
    if case.op == "softmax":
        return (x,)
    raise ValueError(f"unknown op: {case.op}")


def make_callable(case: BenchCase, backend: str, inputs: tuple[torch.Tensor, ...]) -> Callable[[], torch.Tensor]:
    if case.op == "rmsnorm":
        if backend == "triton":
            return lambda: rms_norm_forward(inputs[0], inputs[1])
        if backend == "cuda_cpp":
            return lambda: rms_norm_cuda_forward(inputs[0], inputs[1])
        if backend == "eager":
            return lambda: eager_rmsnorm(inputs[0], inputs[1])
        if backend == "inductor":
            compiled = torch.compile(eager_rmsnorm, fullgraph=True, dynamic=False)
            compiled(inputs[0], inputs[1])
            torch.cuda.synchronize()
            return lambda: compiled(inputs[0], inputs[1])
    if case.op == "softmax":
        if backend == "triton":
            return lambda: safe_softmax_forward(inputs[0])
        if backend == "eager":
            return lambda: eager_softmax(inputs[0])
        if backend == "inductor":
            compiled = torch.compile(eager_softmax, fullgraph=True, dynamic=False)
            compiled(inputs[0])
            torch.cuda.synchronize()
            return lambda: compiled(inputs[0])
    raise ValueError(f"unsupported backend {backend} for op {case.op}")


def bench_callable(fn: Callable[[], torch.Tensor], warmup: int, rep: int):
    result = triton.testing.do_bench(
        fn,
        warmup=warmup,
        rep=rep,
        quantiles=[0.5, 0.2, 0.8],
    )
    if isinstance(result, (tuple, list)):
        return float(result[0]), float(result[1]), float(result[2])
    median = float(result)
    return median, median, median


def run_case(case: BenchCase, args) -> list[dict[str, object]]:
    if case.dtype == "bf16" and not torch.cuda.is_bf16_supported():
        return []

    inputs = make_inputs(case)
    bytes_moved = bytes_for_case(case.op, case.shape, case.dtype)
    records = []
    eager_ms = None

    for backend in backends_for_case(case):
        fn = make_callable(case, backend, inputs)
        median_ms, p20_ms, p80_ms = bench_callable(fn, args.warmup, args.rep)
        dram_gbs = gbs(bytes_moved, median_ms)
        if backend == "eager":
            eager_ms = median_ms
        records.append(
            {
                "gpu_name": args.gpu_name,
                "torch_device_name": torch.cuda.get_device_name(),
                "peak_bandwidth_tb_s": args.peak_bandwidth_tb_s,
                "op": case.op,
                "backend": backend,
                "dtype": case.dtype,
                "shape": "x".join(str(dim) for dim in case.shape),
                "rows": case.rows,
                "cols": case.cols,
                "bytes_moved": bytes_moved,
                "median_ms": median_ms,
                "p20_ms": p20_ms,
                "p80_ms": p80_ms,
                "dram_gbs": dram_gbs,
                "dram_peak_pct": 100.0 * dram_gbs / (args.peak_bandwidth_tb_s * 1000.0),
                "speedup_vs_eager": None,
            }
        )

    for record in records:
        record["speedup_vs_eager"] = eager_ms / float(record["median_ms"])
    return records


def write_csv(records: list[dict[str, object]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "gpu_name",
        "torch_device_name",
        "peak_bandwidth_tb_s",
        "op",
        "backend",
        "dtype",
        "shape",
        "rows",
        "cols",
        "bytes_moved",
        "median_ms",
        "p20_ms",
        "p80_ms",
        "dram_gbs",
        "dram_peak_pct",
        "speedup_vs_eager",
    ]
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark fused Triton kernels against eager and TorchInductor.")
    parser.add_argument("--gpu-name", required=True, help="Pinned GPU model used for the run.")
    parser.add_argument("--peak-bandwidth-tb-s", required=True, type=float, help="Spec DRAM bandwidth in TB/s.")
    parser.add_argument("--ops", default="rmsnorm,softmax", help="Comma-separated ops: rmsnorm,softmax.")
    parser.add_argument("--dtypes", default=",".join(DEFAULT_DTYPES), help="Comma-separated dtypes: fp32,fp16,bf16.")
    parser.add_argument("--shapes", default=None, help="Comma-separated shapes such as 1024x1024,4096x4097.")
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--rep", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("bench/results/bench.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run benchmarks")

    ops = [op.strip() for op in args.ops.split(",") if op.strip()]
    dtypes = [dtype.strip() for dtype in args.dtypes.split(",") if dtype.strip()]
    shapes = parse_shapes(args.shapes)
    cases = expand_cases(ops, dtypes, shapes)
    records = []
    for case in cases:
        records.extend(run_case(case, args))
    write_csv(records, args.output)
    print(f"wrote {len(records)} rows to {args.output}")


if __name__ == "__main__":
    main()
