# Kernel Notes

## RMSNorm

RMSNorm is computed over the final dimension:

```text
rstd = rsqrt(mean(x^2) + eps)
y = x * rstd * weight
```

The Triton forward kernel does one loop over feature tiles to accumulate `sum(x^2)` in fp32, stores one fp32 `rstd` per row, then does a second loop to write normalized output in the input dtype.

The backward path uses:

```text
dot = sum(dy * weight * x)
dx = rstd * dy * weight - x * (rstd^3 / N) * dot
dweight = sum_rows(dy * x * rstd)
```

`dx` is computed per row. `dweight` is reduced across row blocks with fp32 atomics, then cast to the weight dtype returned to autograd.

The CUDA C++ RMSNorm baseline implements forward only. It uses one CUDA block per row, 256 threads, a warp/block reduction for `sum(x^2)`, fp32 accumulation, and a second loop to write normalized output. The wrapper flattens leading dimensions so the CUDA baseline is benchmarked over the same logical rows as the Triton kernel.

## Safe Softmax

Softmax is computed over the final dimension with a max-subtracted denominator:

```text
m = max(x)
denom = sum(exp(x - m))
y = exp(x - m) / denom
```

The forward kernel uses three passes over `x`: row max, denominator, and final store. The backward kernel uses the saved softmax output:

```text
dot = sum(dy * y)
dx = y * (dy - dot)
```

## Tile Policy

`choose_block_size` caps feature tiles at 1024 elements. Feature dimensions larger than that are handled by explicit loops inside the Triton program. That keeps non-power-of-two and long rows on the same code path while preserving masked loads for tail elements.
