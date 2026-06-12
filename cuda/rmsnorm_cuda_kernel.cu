#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cuda.h>
#include <cuda_runtime.h>

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) \
  CHECK_CUDA(x);       \
  CHECK_CONTIGUOUS(x)

template <int BLOCK_SIZE>
__inline__ __device__ float warp_reduce_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

template <int BLOCK_SIZE>
__inline__ __device__ float block_reduce_sum(float value) {
  static __shared__ float shared[32];
  const int lane = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;
  constexpr int num_warps = (BLOCK_SIZE + 31) / 32;

  value = warp_reduce_sum<BLOCK_SIZE>(value);
  if (lane == 0) {
    shared[warp_id] = value;
  }
  __syncthreads();

  value = threadIdx.x < num_warps ? shared[lane] : 0.0f;
  if (warp_id == 0) {
    value = warp_reduce_sum<BLOCK_SIZE>(value);
  }
  return value;
}

template <typename scalar_t, int BLOCK_SIZE>
__global__ __launch_bounds__(BLOCK_SIZE) void rmsnorm_forward_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ weight,
    scalar_t* __restrict__ y,
    int64_t n_rows,
    int64_t n_cols,
    float eps) {
  const int64_t row = blockIdx.x;
  if (row >= n_rows) {
    return;
  }

  const int64_t row_offset = row * n_cols;
  float ss = 0.0f;

  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK_SIZE) {
    const float x_val = static_cast<float>(x[row_offset + col]);
    ss += x_val * x_val;
  }

  const float row_ss = block_reduce_sum<BLOCK_SIZE>(ss);

  __shared__ float row_rstd;
  if (threadIdx.x == 0) {
    row_rstd = rsqrtf(row_ss / static_cast<float>(n_cols) + eps);
  }
  __syncthreads();

  const float rstd = row_rstd;
  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK_SIZE) {
    const float x_val = static_cast<float>(x[row_offset + col]);
    const float w_val = static_cast<float>(weight[col]);
    y[row_offset + col] = static_cast<scalar_t>(x_val * rstd * w_val);
  }
}

torch::Tensor rmsnorm_forward_cuda(torch::Tensor x, torch::Tensor weight, double eps) {
  CHECK_INPUT(x);
  CHECK_INPUT(weight);
  TORCH_CHECK(x.dim() == 2, "x must be a contiguous 2D tensor");
  TORCH_CHECK(weight.dim() == 1, "weight must be a contiguous 1D tensor");
  TORCH_CHECK(x.size(1) == weight.numel(), "x.size(1) must match weight.numel()");
  TORCH_CHECK(x.scalar_type() == weight.scalar_type(), "x and weight must have the same dtype");
  TORCH_CHECK(
      x.scalar_type() == at::ScalarType::Float ||
          x.scalar_type() == at::ScalarType::Half ||
          x.scalar_type() == at::ScalarType::BFloat16,
      "x and weight must be fp32, fp16, or bf16");

  auto y = torch::empty_like(x);
  const int64_t n_rows = x.size(0);
  const int64_t n_cols = x.size(1);
  constexpr int block_size = 256;
  const dim3 grid(n_rows);
  const dim3 block(block_size);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      x.scalar_type(),
      "rmsnorm_forward_cuda",
      [&] {
        rmsnorm_forward_kernel<scalar_t, block_size><<<grid, block, 0, stream>>>(
            x.data_ptr<scalar_t>(),
            weight.data_ptr<scalar_t>(),
            y.data_ptr<scalar_t>(),
            n_rows,
            n_cols,
            static_cast<float>(eps));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
