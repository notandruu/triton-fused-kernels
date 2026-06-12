#include <torch/extension.h>

torch::Tensor rmsnorm_forward_cuda(torch::Tensor x, torch::Tensor weight, double eps);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "rmsnorm_forward",
      &rmsnorm_forward_cuda,
      "RMSNorm forward CUDA C++ baseline");
}
