// common.h - shared types for the attention project.
//
// Q, K, V and O are FP32 tensors laid out [B][H][N][d], row-major. One (b, h) pair is a
// "head": an N x d block of Q, K, V, and the N x d output O = softmax(Q K^T / sqrt(d)) V.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                              \
  do {                                                                                \
    cudaError_t err_ = (call);                                                        \
    if (err_ != cudaSuccess) {                                                        \
      fprintf(stderr, "CUDA error: %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, \
              __LINE__);                                                              \
      exit(1);                                                                        \
    }                                                                                 \
  } while (0)

struct Shape {
  int B, H, N, d;
  long heads() const { return (long)B * H; }
  size_t elems() const { return (size_t)B * H * N * d; }         // Q, K, V or O
  size_t score_elems() const { return (size_t)B * H * N * N; }   // S = Q K^T (unfused only)
  // Useful FLOPs of attention: two matmuls of N x N x d per head, 2 FLOPs per multiply-add.
  // The softmax is not counted (same convention as the FlashAttention paper).
  double flops() const { return 4.0 * (double)B * H * N * N * d; }
};

// Everything one version needs for one call.
struct AttnArgs {
  const float* Q;
  const float* K;
  const float* V;
  float* O;
  float* work;  // B*H*N*N floats for the unfused versions, nullptr otherwise
  Shape s;
  float scale;  // 1 / sqrt(d)
  cudaStream_t stream;
};

// A version is one or more stages (kernel launches). The harness times the whole version and,
// separately, each stage.
typedef void (*StageFn)(const AttnArgs&);

struct Version {
  const char* name;
  const char* summary;
  bool needs_scores;  // needs the O(N^2) score buffer
  int nstages;
  const char* stage_names[3];
  StageFn stages[3];
};

// Kernel description for the occupancy report.
struct KernelDesc {
  const char* version;
  const char* name;
  const void* func;
  int threads;           // threads per block
  size_t dynamic_smem;   // bytes of dynamic shared memory per block
};

std::vector<const Version*> all_versions();     // v0 .. v6, in order
std::vector<KernelDesc> kernel_descs(int d);   // every kernel used at head dimension d
int max_head_dim();                            // largest d the fused kernels support

// CPU reference (reference.cpp): FP64 accumulation, numerically stable softmax.
void attention_reference(const float* Q, const float* K, const float* V, double* O,
                         const Shape& s, int threads);

// Deterministic inputs: splitmix64 + Box-Muller, identical on every platform.
void fill_normal(std::vector<float>& x, uint64_t seed, uint64_t stream);
