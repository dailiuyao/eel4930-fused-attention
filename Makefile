# Fused attention, EEL 4930 Project 5.
# Build on HiPerGator:  module load cuda/13.2.1 gcc/14.2.0 && make
#
# Precision: FP32 storage and FP32 arithmetic on the GPU, FP64 CPU reference.
# Flags: -O3 -arch=sm_89 (NVIDIA L4) -std=c++17 -lineinfo (source lines for Nsight Compute;
# no effect on the generated code). No --use_fast_math: expf is the accurate library version
# in every kernel. The host code uses OpenMP for the reference.
NVCC ?= nvcc
ARCH ?= sm_89
NVFLAGS := -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Xcompiler -fopenmp
SRC := src/main.cu src/unfused.cu src/fused.cu src/registry.cu src/reference.cpp
HDR := src/common.h src/kernels.h

all: attn

attn: $(SRC) $(HDR)
	$(NVCC) $(NVFLAGS) $(SRC) -o $@

# The check-can-fail experiment: v3 and v4 built without the rescale of the partial output.
bug: attn_bug
attn_bug: $(SRC) $(HDR)
	$(NVCC) $(NVFLAGS) -DINJECT_BUG $(SRC) -o $@

# Registers, spills and shared memory of every kernel, as reported by ptxas.
ptxas:
	$(NVCC) $(NVFLAGS) -Xptxas -v -c src/unfused.cu -o /dev/null
	$(NVCC) $(NVFLAGS) -Xptxas -v -c src/fused.cu -o /dev/null

clean:
	rm -f attn attn_bug

.PHONY: all bug ptxas clean
