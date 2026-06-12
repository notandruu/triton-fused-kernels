# Benchmarking Notes

Run benchmarks only after correctness passes on the same environment:

```bash
make test
make bench GPU_NAME="NVIDIA A100 40GB" PEAK_TBPS=1.555
make plots
```

## Backends

- `eager`: PyTorch eager implementation from `kernels.references`
- `inductor`: `torch.compile(..., fullgraph=True, dynamic=False)` on the same eager function
- `triton`: hand-written kernels from `kernels.rmsnorm` and `kernels.softmax`
- `cuda_cpp`: hand-written CUDA C++ RMSNorm forward baseline

## CSV Columns

- `median_ms`, `p20_ms`, `p80_ms`: returned by `triton.testing.do_bench`
- `bytes_moved`: op-specific byte model from `bench.bytes`
- `dram_gbs`: `bytes_moved / median_seconds`
- `dram_peak_pct`: `dram_gbs / spec_peak_gbs`
- `speedup_vs_eager`: eager median divided by backend median for the same op, dtype, and shape

## Reading The Sweep

Prioritize larger shapes when drawing bandwidth conclusions because launch overhead dominates small rows. Compare hand-written Triton and Inductor at the same shape first, then use eager speedup to explain the fusion benefit.

When Inductor is faster, inspect its generated Triton before tuning. When the hand-written kernel is faster, verify the gap in Nsight Compute and tie the explanation to a concrete implementation choice.

## A100 40GB Target Ranges

Use these conservative ranges to sanity-check the first A100 40GB run:

| Op | DRAM Peak Target | Speedup vs Eager Target |
| --- | ---: | ---: |
| RMSNorm | ~70-80% | ~1.6-2.4x |
| Safe softmax | ~55-70% | ~1.6-2.4x |

Expected TorchInductor comparison: match around `4096x4096`, beat on awkward long-row shapes such as `2048x2049` and `8192x8193`, and trace an ~8-15% favorable gap to `BLOCK_SIZE`, `num_warps`, or reduction structure.

Finalize the public numbers from `bench/results/bench.csv` and matching `profiles/results/*.ncu-rep` exports.
