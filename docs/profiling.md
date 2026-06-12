# Profiling Checklist

Profile a hand-written kernel and the matching TorchInductor kernel for the same op, shape, dtype, GPU, driver, and dependency set.

## Setup

```bash
python -m scripts.env_report
make check-ncu
```

Keep the environment report with the benchmark CSV and Nsight Compute exports.

## RMSNorm Pair

```bash
python -m profiles.run_ncu --op rmsnorm --backend triton --shape 4096x4096 --dtype fp16
python -m profiles.run_ncu --op rmsnorm --backend inductor --shape 4096x4096 --dtype fp16
python -m profiles.run_ncu --op rmsnorm --backend cuda_cpp --shape 4096x4096 --dtype fp16
```

## Softmax Pair

```bash
python -m profiles.run_ncu --op softmax --backend triton --shape 4096x4096 --dtype fp16
python -m profiles.run_ncu --op softmax --backend inductor --shape 4096x4096 --dtype fp16
```

## Sections To Read

- Speed of Light: memory-bound versus compute-bound classification and DRAM throughput
- Occupancy: achieved occupancy and limiting factors
- Memory Workload Analysis: L2 hit rate and DRAM sector behavior
- Scheduler Stats: top warp stall reasons

## Comparison Paragraph Structure

Use one paragraph per op and shape:

1. Name the GPU, dtype, and shape.
2. Report hand-written Triton and Inductor DRAM peak percentages.
3. Report median latency and speedup from the CSV.
4. Attribute the gap to a specific codegen choice observed in the generated Triton and Nsight report.
5. Mention where Inductor matches or wins if the data shows it.

The goal is to explain bandwidth use, not to claim a blanket win.
