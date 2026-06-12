PYTHON ?= python
GPU_NAME ?= NVIDIA A100 40GB
PEAK_TBPS ?= 1.555
SHAPES ?= 1024x1024,2048x2049,4096x4096,8192x8193
DTYPES ?= fp32,fp16,bf16

.PHONY: install test bench plots check-ncu capture-inductor profile-rmsnorm profile-softmax

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest

bench:
	$(PYTHON) -m bench.run_bench --gpu-name "$(GPU_NAME)" --peak-bandwidth-tb-s $(PEAK_TBPS) --shapes "$(SHAPES)" --dtypes "$(DTYPES)"

plots:
	$(PYTHON) -m bench.plot_results

check-ncu:
	$(PYTHON) -m profiles.check_ncu

capture-inductor:
	$(PYTHON) -m bench.capture_inductor --op rmsnorm --shape 4096x4096 --dtype fp16
	$(PYTHON) -m bench.capture_inductor --op softmax --shape 4096x4096 --dtype fp16

profile-rmsnorm:
	$(PYTHON) -m profiles.run_ncu --op rmsnorm --backend triton --shape 4096x4096 --dtype fp16
	$(PYTHON) -m profiles.run_ncu --op rmsnorm --backend inductor --shape 4096x4096 --dtype fp16
	$(PYTHON) -m profiles.run_ncu --op rmsnorm --backend cuda_cpp --shape 4096x4096 --dtype fp16

profile-softmax:
	$(PYTHON) -m profiles.run_ncu --op softmax --backend triton --shape 4096x4096 --dtype fp16
	$(PYTHON) -m profiles.run_ncu --op softmax --backend inductor --shape 4096x4096 --dtype fp16
