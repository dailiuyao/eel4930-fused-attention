// kernels.h - constants and declarations shared by the kernel files and the registry.
#pragma once

#include <vector>

#include "common.h"

constexpr int SOFTMAX_THREADS = 256;  // softmax_rows block size (v0, v1)
constexpr int TILE = 16;              // tile edge of the v1 matrix products

extern const Version kV0, kV1;        // unfused.cu
extern const Version kV2, kV3, kV4, kV5, kV6;   // fused.cu

void unfused_kernel_descs(std::vector<KernelDesc>& out);
void fused_kernel_descs(int d, std::vector<KernelDesc>& out);
