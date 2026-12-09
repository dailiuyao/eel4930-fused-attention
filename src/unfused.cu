// unfused.cu - "standard attention" (Dao et al. 2022, Algorithm 0): three kernels with the
// N x N score matrix S, and then P = softmax(S), stored in global memory.
//
//   v0  baseline. One thread per output element for both matrix products (Chapter 3 style),
//       one block per row for the softmax.
//   v1  the two matrix products use 16 x 16 shared-memory tiles (Chapter 5). The softmax is
//       the same kernel as v0, so v1 differs from v0 only in the matrix products.
#include "common.h"
#include "kernels.h"

// ---------------------------------------------------------------- shared softmax (v0, v1)
__device__ __forceinline__ float warp_max(float v) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Block-wide reduction through shared memory. The leading barrier makes `red` safe to reuse.
template <bool IS_MAX>
__device__ float block_reduce(float v, float* red) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;
  v = IS_MAX ? warp_max(v) : warp_sum(v);
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = (lane < nwarps) ? red[lane] : (IS_MAX ? -INFINITY : 0.f);
    v = IS_MAX ? warp_max(v) : warp_sum(v);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  return red[0];
}

// In place: one block per row of S, three passes (max, exp and sum, normalize).
__global__ void softmax_rows(float* S, int N) {
  __shared__ float red[32];
  float* s = S + (size_t)blockIdx.x * N;
  float m = -INFINITY;
  for (int j = threadIdx.x; j < N; j += blockDim.x) m = fmaxf(m, s[j]);
  m = block_reduce<true>(m, red);
  float sum = 0.f;
  for (int j = threadIdx.x; j < N; j += blockDim.x) {
    float e = expf(s[j] - m);
    s[j] = e;
    sum += e;
  }
  sum = block_reduce<false>(sum, red);
  const float inv = 1.f / sum;
  for (int j = threadIdx.x; j < N; j += blockDim.x) s[j] *= inv;
}

static void softmax_stage(const AttnArgs& a) {
  const long rows = a.s.heads() * a.s.N;
  softmax_rows<<<(unsigned)rows, SOFTMAX_THREADS, 0, a.stream>>>(a.work, a.s.N);
  CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------- v0: naive products
// S[i][j] = scale * sum_c Q[i][c] K[j][c]. One thread per (i, j); blockIdx.z is the head.
__global__ void scores_naive(const float* __restrict__ Q, const float* __restrict__ K,
                             float* __restrict__ S, int N, int d, float scale) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = blockIdx.y * blockDim.y + threadIdx.y;
  const long bh = blockIdx.z;
  if (i >= N || j >= N) return;
  const float* q = Q + (bh * N + i) * (long)d;
  const float* k = K + (bh * N + j) * (long)d;
  float acc = 0.f;
  for (int c = 0; c < d; ++c) acc += q[c] * k[c];
  S[(bh * N + i) * (long)N + j] = acc * scale;
}

// O[i][c] = sum_j P[i][j] V[j][c]. One thread per (i, c).
__global__ void pv_naive(const float* __restrict__ P, const float* __restrict__ V,
                         float* __restrict__ O, int N, int d) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = blockIdx.y * blockDim.y + threadIdx.y;
  const long bh = blockIdx.z;
  if (i >= N || c >= d) return;
  const float* p = P + (bh * N + i) * (long)N;
  const float* v = V + bh * (long)N * d + c;
  float acc = 0.f;
  for (int j = 0; j < N; ++j) acc += p[j] * v[(long)j * d];
  O[(bh * N + i) * (long)d + c] = acc;
}

static void v0_scores(const AttnArgs& a) {
  dim3 block(16, 16), grid((a.s.N + 15) / 16, (a.s.N + 15) / 16, (unsigned)a.s.heads());
  scores_naive<<<grid, block, 0, a.stream>>>(a.Q, a.K, a.work, a.s.N, a.s.d, a.scale);
  CUDA_CHECK(cudaGetLastError());
}
static void v0_pv(const AttnArgs& a) {
  dim3 block(16, 16), grid((a.s.d + 15) / 16, (a.s.N + 15) / 16, (unsigned)a.s.heads());
  pv_naive<<<grid, block, 0, a.stream>>>(a.work, a.V, a.O, a.s.N, a.s.d);
  CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------- v1: tiled products
// Rows of the K tile are padded to 17 floats: thread tx reads Ks[tx][c], and the odd stride
// puts the 16 rows in 16 different banks.
__global__ void scores_tiled(const float* __restrict__ Q, const float* __restrict__ K,
                             float* __restrict__ S, int N, int d, float scale) {
  __shared__ float Qs[TILE][TILE + 1];
  __shared__ float Ks[TILE][TILE + 1];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int i = blockIdx.y * TILE + ty;   // query row of this thread's output
  const int j = blockIdx.x * TILE + tx;   // key row of this thread's output
  const int jl = blockIdx.x * TILE + ty;  // key row this thread loads
  const long bh = blockIdx.z;
  const float* Qh = Q + bh * (long)N * d;
  const float* Kh = K + bh * (long)N * d;
  float acc = 0.f;
  for (int c0 = 0; c0 < d; c0 += TILE) {
    Qs[ty][tx] = (i < N && c0 + tx < d) ? Qh[(long)i * d + c0 + tx] : 0.f;
    Ks[ty][tx] = (jl < N && c0 + tx < d) ? Kh[(long)jl * d + c0 + tx] : 0.f;
    __syncthreads();
#pragma unroll
    for (int c = 0; c < TILE; ++c) acc += Qs[ty][c] * Ks[tx][c];
    __syncthreads();
  }
  if (i < N && j < N) S[(bh * N + i) * (long)N + j] = acc * scale;
}

__global__ void pv_tiled(const float* __restrict__ P, const float* __restrict__ V,
                         float* __restrict__ O, int N, int d) {
  __shared__ float Ps[TILE][TILE + 1];
  __shared__ float Vs[TILE][TILE + 1];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int i = blockIdx.y * TILE + ty;
  const int c = blockIdx.x * TILE + tx;
  const long bh = blockIdx.z;
  const float* Ph = P + bh * (long)N * N;
  const float* Vh = V + bh * (long)N * d;
  float acc = 0.f;
  for (int j0 = 0; j0 < N; j0 += TILE) {
    Ps[ty][tx] = (i < N && j0 + tx < N) ? Ph[(long)i * N + j0 + tx] : 0.f;
    Vs[ty][tx] = (j0 + ty < N && c < d) ? Vh[(long)(j0 + ty) * d + c] : 0.f;
    __syncthreads();
#pragma unroll
    for (int jj = 0; jj < TILE; ++jj) acc += Ps[ty][jj] * Vs[jj][tx];
    __syncthreads();
  }
  if (i < N && c < d) O[(bh * N + i) * (long)d + c] = acc;
}

static void v1_scores(const AttnArgs& a) {
  dim3 block(TILE, TILE), grid((a.s.N + TILE - 1) / TILE, (a.s.N + TILE - 1) / TILE,
                               (unsigned)a.s.heads());
  scores_tiled<<<grid, block, 0, a.stream>>>(a.Q, a.K, a.work, a.s.N, a.s.d, a.scale);
  CUDA_CHECK(cudaGetLastError());
}
static void v1_pv(const AttnArgs& a) {
  dim3 block(TILE, TILE), grid((a.s.d + TILE - 1) / TILE, (a.s.N + TILE - 1) / TILE,
                               (unsigned)a.s.heads());
  pv_tiled<<<grid, block, 0, a.stream>>>(a.work, a.V, a.O, a.s.N, a.s.d);
  CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------- registry entries
const Version kV0 = {"v0", "unfused baseline: naive QK^T, row softmax, naive PV", true, 3,
                     {"scores", "softmax", "pv"}, {v0_scores, softmax_stage, v0_pv}};
const Version kV1 = {"v1", "unfused, 16x16 shared-memory tiled QK^T and PV", true, 3,
                     {"scores", "softmax", "pv"}, {v1_scores, softmax_stage, v1_pv}};

void unfused_kernel_descs(std::vector<KernelDesc>& out) {
  out.push_back({"v0", "scores_naive", (const void*)scores_naive, 256, 0});
  out.push_back({"v0,v1", "softmax_rows", (const void*)softmax_rows, SOFTMAX_THREADS, 0});
  out.push_back({"v0", "pv_naive", (const void*)pv_naive, 256, 0});
  out.push_back({"v1", "scores_tiled", (const void*)scores_tiled, TILE * TILE, 0});
  out.push_back({"v1", "pv_tiled", (const void*)pv_tiled, TILE * TILE, 0});
}
