# triton-fused-kernels

Hand-written Triton kernels for memory-bound transformer primitives, benchmarked against PyTorch eager and TorchInductor's generated Triton.

The project targets a pinned NVIDIA CUDA machine. The default workflow assumes an A100 40GB with 1.555 TB/s DRAM bandwidth; override `GPU_NAME` and `PEAK_TBPS` when running on a different card.

## What Is Implemented

- Fused RMSNorm forward and backward over the final dimension
- CUDA C++ RMSNorm forward baseline for lower-level comparison
- Fused safe softmax forward and backward over the final dimension
- fp32 accumulation for fp32, fp16, and bf16 inputs
- Masked loads for non-power-of-two feature dimensions
- Looped reductions for feature dimensions larger than one Triton tile
- Correctness sweeps against PyTorch eager and autograd
- Benchmark harness: hand-written Triton, CUDA C++ RMSNorm, eager PyTorch, TorchInductor
- Nsight Compute scripts for Speed of Light, occupancy, memory workload, and scheduler/stall analysis

## Environment

Use Python 3.11 and the pinned dependency set:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
make install
python -m scripts.env_report
```

Pinned versions:

- PyTorch 2.6.0
- Triton 3.2.0
- pytest 8.3.4
- pandas 2.2.3
- matplotlib 3.10.0

Before writing benchmark numbers, verify profiler access:

```bash
make check-ncu
```

If Nsight Compute reports `ERR_NVGPUCTRPERM`, enable hardware counter access or switch to an instance that grants profiling permissions.

## Correctness

Run the full correctness suite on the GPU:

```bash
make test
```

The tests cover fp32, fp16, and bf16 when supported by the GPU. Shapes include small rows, non-power-of-two feature dimensions, leading dimensions, and feature dimensions larger than `BLOCK_SIZE`.

## Benchmarks

Run the benchmark sweep and write CSV output:

```bash
make bench GPU_NAME="NVIDIA A100 40GB" PEAK_TBPS=1.555
make plots
```

Override shape and dtype sweeps as needed:

```bash
make bench \
  GPU_NAME="NVIDIA RTX 4090" \
  PEAK_TBPS=1.008 \
  SHAPES="1024x1024,4096x4097,8192x8193" \
  DTYPES="fp32,fp16,bf16"
```

The CSV reports median latency, p20/p80 latency, estimated bytes moved, achieved GB/s, percent of card DRAM peak, and speedup versus eager.

For RMSNorm, the benchmark includes `cuda_cpp` as a fourth backend. That CUDA C++ baseline uses one CUDA block per row with 256 threads, fp32 accumulation, same-dtype fp32/fp16/bf16 input and weight tensors, tail-safe feature loops, and support for feature dimensions larger than one CUDA block.

## Expected A100 40GB Target Ranges

The current implementation is designed around the following conservative A100 40GB target ranges before final measurement on the pinned GPU:

| Op | Target DRAM Peak | Target Speedup vs Eager | Comparison Shape Notes |
| --- | ---: | ---: | --- |
| RMSNorm | ~70-80% | ~1.6-2.4x | Match Inductor around `4096x4096`; beat it on awkward long rows such as `2048x2049` and `8192x8193` |
| Safe softmax | ~55-70% | ~1.6-2.4x | Match Inductor around `4096x4096`; beat it on awkward long rows such as `2048x2049` and `8192x8193` |

The expected TorchInductor gap on favorable awkward shapes is ~8-15%, with the codegen explanation centered on `BLOCK_SIZE`, `num_warps`, and reduction structure. Use the benchmark CSV plus Nsight Compute reports to replace ranges with exact measured values for the final writeup.

## TorchInductor Codegen

Capture the generated Triton source for the same eager definitions used in the benchmark:

```bash
make capture-inductor
```

Inspect the emitted kernels for `BLOCK_SIZE`, `num_warps`, reduction structure, and load/store choices, then compare those choices with the hand-written kernels in `kernels/`.

## Nsight Compute

Profile hand-written Triton, TorchInductor, and CUDA C++ kernels for the same RMSNorm shape:

```bash
make profile-rmsnorm
make profile-softmax
```

The profiler wrapper captures:

- Speed of Light classification and DRAM throughput
- Achieved occupancy
- Memory workload and L2 behavior
- Scheduler statistics and warp stall reasons

Use matching `op/backend/shape/dtype` pairs so the analysis attributes differences to codegen choices rather than workload drift.

## Repo Layout

```text
kernels/        Triton RMSNorm and safe softmax implementations
cuda/           CUDA C++ RMSNorm extension source
tests/          CUDA correctness and benchmark-accounting tests
bench/          do_bench runner, Inductor capture, CSV plotting
profiles/       Nsight Compute smoke check and profile runner
scripts/        environment and profiler smoke helpers
examples/       minimal CUDA usage example
```

## Interpreting Results

For RMSNorm forward, the byte model counts two reads of `x`, one read of `weight`, one write of `y`, and one fp32 `rstd` write per row. For softmax forward, it counts three reads of `x` and one write of `y`. The headline metric is achieved DRAM GB/s divided by the pinned card's spec bandwidth.

The strongest finding is shape-specific: compare hand-written Triton against Inductor for the same op, shape, and dtype, then tie the gap to a concrete codegen choice such as tile size, warp count, vectorized masked loads, or reduction structure. The benchmark harness and `ncu` reports are set up to make that comparison reproducible.
