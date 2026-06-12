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

## CSV Columns

- `median_ms`, `p20_ms`, `p80_ms`: returned by `triton.testing.do_bench`
- `bytes_moved`: op-specific byte model from `bench.bytes`
- `dram_gbs`: `bytes_moved / median_seconds`
- `dram_peak_pct`: `dram_gbs / spec_peak_gbs`
- `speedup_vs_eager`: eager median divided by backend median for the same op, dtype, and shape

## Reading The Sweep

Prioritize larger shapes when drawing bandwidth conclusions because launch overhead dominates small rows. Compare hand-written Triton and Inductor at the same shape first, then use eager speedup to explain the fusion benefit.

When Inductor is faster, inspect its generated Triton before tuning. When the hand-written kernel is faster, verify the gap in Nsight Compute and tie the explanation to a concrete implementation choice.
