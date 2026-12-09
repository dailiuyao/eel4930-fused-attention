// fused.cu - attention in one kernel, with the softmax computed online (Milakov and
// Gimelshein 2018; Dao et al. 2022). S and P never reach global memory: each block keeps a
// running row maximum m and row sum l, and rescales its partial output when m grows.
//
//   v2  one thread per query row. q and o live in registers; K and V are staged through shared
//       memory in tiles of BK keys and read by every thread of the block (broadcast).
//   v3  a block of 256 threads owns 64 query rows; each thread computes a 4 x (BC/16) micro-tile
//       of S and a 4 x (D/16) micro-tile of O in registers (thread coarsening, Chapter 6).
//   v4  the v3 kernel with half as many keys per tile, so the shared memory of a block drops
//       below half of the SM and two blocks fit per SM (occupancy, Chapter 4).
//   v5  v2 with the q . k dot product split into ACC independent partial sums. In v2 the 64
//       multiply-adds of one dot product form a single dependency chain; with only 3 warps per
//       scheduler (168 registers per thread) the 4-cycle FMA latency is not hidden.
//   v6  final version: v5 for d <= 64, v3 for d > 64. At d = 128 the row-wise kernel needs
//       q[128] and o[128] in registers and spills (255 registers), while the 2D-tiled kernel
//       keeps 80 registers; the timings in results/ show the switch (README, report Sec. III-F).
//
// The head dimension is a template parameter D (64 or 128). Any runtime d <= D works: columns
// beyond d are zero-padded on load and skipped on store.
#include <algorithm>

#include "common.h"
#include "kernels.h"

// ---------------------------------------------------------------- v2
template <int D, int BQ, int BK, int ACC>
__global__ void __launch_bounds__(BQ)
    attn_rowwise(const float* __restrict__ Q, const float* __restrict__ K,
                 const float* __restrict__ V, float* __restrict__ O, int N, int d, float scale) {
  extern __shared__ float sm[];
  float* Ks = sm;           // [BK][D]
  float* Vs = sm + BK * D;  // [BK][D]
  const long bh = blockIdx.y;
  const int i = blockIdx.x * BQ + threadIdx.x;
  const bool active = i < N;
  const float* Kh = K + bh * (long)N * d;
  const float* Vh = V + bh * (long)N * d;

  float q[D], o[D];
#pragma unroll
  for (int c = 0; c < D; ++c) {
    q[c] = (active && c < d) ? Q[(bh * N + i) * (long)d + c] * scale : 0.f;
    o[c] = 0.f;
  }
  float m = -INFINITY, l = 0.f;

  for (int j0 = 0; j0 < N; j0 += BK) {
    __syncthreads();  // the previous tile is no longer being read
    for (int idx = threadIdx.x; idx < BK * D; idx += BQ) {
      const int jj = idx / D, c = idx % D, j = j0 + jj;
      const bool ok = j < N && c < d;
      Ks[idx] = ok ? Kh[(long)j * d + c] : 0.f;
      Vs[idx] = ok ? Vh[(long)j * d + c] : 0.f;
    }
    __syncthreads();
    const int kn = min(BK, N - j0);
    for (int jj = 0; jj < kn; ++jj) {
      const float* k = Ks + jj * D;
      const float* v = Vs + jj * D;
      float part[ACC];  // ACC independent accumulation chains (ACC = 1 is one chain)
#pragma unroll
      for (int u = 0; u < ACC; ++u) part[u] = 0.f;
#pragma unroll
      for (int c = 0; c < D; ++c) part[c % ACC] = fmaf(q[c], k[c], part[c % ACC]);
      float s = part[0];
#pragma unroll
      for (int u = 1; u < ACC; ++u) s += part[u];
      if (s > m) {  // the running maximum grew: rescale what has been accumulated so far
        const float corr = expf(m - s);  // 0 for the first key (m = -inf)
        l *= corr;
#pragma unroll
        for (int c = 0; c < D; ++c) o[c] *= corr;
        m = s;
      }
      const float p = expf(s - m);
      l += p;
#pragma unroll
      for (int c = 0; c < D; ++c) o[c] = fmaf(p, v[c], o[c]);
    }
  }
  if (active) {
    const float inv = 1.f / l;
#pragma unroll
    for (int c = 0; c < D; ++c)
      if (c < d) O[(bh * N + i) * (long)d + c] = o[c] * inv;
  }
}

template <int D>
constexpr int rowwise_bk() { return D <= 64 ? 64 : 32; }
constexpr int ROWWISE_THREADS = 128;

template <int D, int ACC>
static void launch_rowwise(const AttnArgs& a) {
  constexpr int BK = rowwise_bk<D>();
  constexpr size_t smem = 2u * BK * D * sizeof(float);
  dim3 grid((a.s.N + ROWWISE_THREADS - 1) / ROWWISE_THREADS, (unsigned)a.s.heads());
  attn_rowwise<D, ROWWISE_THREADS, BK, ACC><<<grid, ROWWISE_THREADS, smem, a.stream>>>(
      a.Q, a.K, a.V, a.O, a.s.N, a.s.d, a.scale);
  CUDA_CHECK(cudaGetLastError());
}

static void v2_run(const AttnArgs& a) {
  if (a.s.d <= 64) launch_rowwise<64, 1>(a);
  else launch_rowwise<128, 1>(a);
}
constexpr int V5_ACC = 4;
static void v5_run(const AttnArgs& a) {
  if (a.s.d <= 64) launch_rowwise<64, V5_ACC>(a);
  else launch_rowwise<128, V5_ACC>(a);
}

// ---------------------------------------------------------------- v3 and v4
// Thread (ty, tx) = (tid / 16, tid % 16) owns query rows ty*4 .. ty*4+3 of the block. Inside a
// key tile it owns key columns tx, tx+16, ...; in the output it owns head-dim columns tx,
// tx+16, ... The 16 threads that share rows are 16 consecutive lanes of one warp, so the row
// max and row sum of a tile are reduced with four xor-shuffles and need no shared memory.
//
// Shared-memory row strides are padded against bank conflicts:
//   Qs, Ks: D + 1 (odd), so the 16 different rows read by one half-warp hit 16 banks.
//   Ps:     BC + 4, so the two half-warps of a warp (rows 4 apart) start 16 banks apart.
constexpr int TILED_THREADS = 256;
constexpr int BR = 64;  // query rows per block
constexpr int RA = 4;   // query rows per thread

template <int D, int BC>
constexpr size_t tiled_smem_floats() {
  return (size_t)BR * (D + 1) + (size_t)BC * (D + 1) + (size_t)BC * D + (size_t)BR * (BC + 4);
}

template <int D, int BC>
__global__ void __launch_bounds__(TILED_THREADS)
    attn_tiled(const float* __restrict__ Q, const float* __restrict__ K,
               const float* __restrict__ V, float* __restrict__ O, int N, int d, float scale) {
  constexpr int CB = BC / 16;  // key columns per thread in a tile
  constexpr int OB = D / 16;   // output columns per thread
  constexpr int QS = D + 1, KS = D + 1, PS = BC + 4;
  static_assert(BC % 16 == 0 && D % 16 == 0, "tile shape");

  extern __shared__ float sm[];
  float* Qs = sm;             // [BR][QS]
  float* Ks = Qs + BR * QS;   // [BC][KS]
  float* Vs = Ks + BC * KS;   // [BC][D]
  float* Ps = Vs + BC * D;    // [BR][PS]

  const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
  const long bh = blockIdx.y;
  const int i0 = blockIdx.x * BR;
  const float* Qh = Q + bh * (long)N * d;
  const float* Kh = K + bh * (long)N * d;
  const float* Vh = V + bh * (long)N * d;

  // The block's Q rows, pre-scaled by 1/sqrt(d), zero beyond row N and column d.
  for (int idx = tid; idx < BR * D; idx += TILED_THREADS) {
    const int r = idx / D, c = idx % D, i = i0 + r;
    Qs[r * QS + c] = (i < N && c < d) ? Qh[(long)i * d + c] * scale : 0.f;
  }

  float o[RA][OB], m[RA], l[RA];
#pragma unroll
  for (int a = 0; a < RA; ++a) {
    m[a] = -INFINITY;
    l[a] = 0.f;
#pragma unroll
    for (int b = 0; b < OB; ++b) o[a][b] = 0.f;
  }

  for (int j0 = 0; j0 < N; j0 += BC) {
    __syncthreads();  // Qs is complete; the previous tile's Ks, Vs, Ps are no longer read
    for (int idx = tid; idx < BC * D; idx += TILED_THREADS) {
      const int jj = idx / D, c = idx % D, j = j0 + jj;
      const bool ok = j < N && c < d;
      Ks[jj * KS + c] = ok ? Kh[(long)j * d + c] : 0.f;
      Vs[jj * D + c] = ok ? Vh[(long)j * d + c] : 0.f;
    }
    __syncthreads();

    // S micro-tile: rows ty*4 + a, key columns tx + 16*b.
    float s[RA][CB];
#pragma unroll
    for (int a = 0; a < RA; ++a)
#pragma unroll
      for (int b = 0; b < CB; ++b) s[a][b] = 0.f;
#pragma unroll 8
    for (int c = 0; c < D; ++c) {
      float qa[RA], kb[CB];
#pragma unroll
      for (int a = 0; a < RA; ++a) qa[a] = Qs[(ty * RA + a) * QS + c];
#pragma unroll
      for (int b = 0; b < CB; ++b) kb[b] = Ks[(tx + 16 * b) * KS + c];
#pragma unroll
      for (int a = 0; a < RA; ++a)
#pragma unroll
        for (int b = 0; b < CB; ++b) s[a][b] = fmaf(qa[a], kb[b], s[a][b]);
    }

    // Online softmax for this tile. Keys beyond N get -inf, so their p is 0.
#pragma unroll
    for (int a = 0; a < RA; ++a) {
      float mt = -INFINITY;
#pragma unroll
      for (int b = 0; b < CB; ++b) {
        if (j0 + tx + 16 * b >= N) s[a][b] = -INFINITY;
        mt = fmaxf(mt, s[a][b]);
      }
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
      const float mnew = fmaxf(m[a], mt);  // finite: key column j0 is always valid
      const float corr = expf(m[a] - mnew);
      float rs = 0.f;
#pragma unroll
      for (int b = 0; b < CB; ++b) {
        s[a][b] = expf(s[a][b] - mnew);
        rs += s[a][b];
      }
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) rs += __shfl_xor_sync(0xffffffffu, rs, off);
      l[a] = l[a] * corr + rs;
      m[a] = mnew;
#ifndef INJECT_BUG  // the injected bug: forget to rescale the partial output (`make bug`)
#pragma unroll
      for (int b = 0; b < OB; ++b) o[a][b] *= corr;
#endif
#pragma unroll
      for (int b = 0; b < CB; ++b) Ps[(ty * RA + a) * PS + tx + 16 * b] = s[a][b];
    }
    __syncthreads();

    // O micro-tile += P V: rows ty*4 + a, head-dim columns tx + 16*b.
#pragma unroll 4
    for (int jj = 0; jj < BC; ++jj) {
      float pa[RA], vb[OB];
#pragma unroll
      for (int a = 0; a < RA; ++a) pa[a] = Ps[(ty * RA + a) * PS + jj];
#pragma unroll
      for (int b = 0; b < OB; ++b) vb[b] = Vs[jj * D + tx + 16 * b];
#pragma unroll
      for (int a = 0; a < RA; ++a)
#pragma unroll
        for (int b = 0; b < OB; ++b) o[a][b] = fmaf(pa[a], vb[b], o[a][b]);
    }
  }

#pragma unroll
  for (int a = 0; a < RA; ++a) {
    const int i = i0 + ty * RA + a;
    if (i >= N) continue;
    const float inv = 1.f / l[a];
#pragma unroll
    for (int b = 0; b < OB; ++b) {
      const int c = tx + 16 * b;
      if (c < d) O[(bh * N + i) * (long)d + c] = o[a][b] * inv;
    }
  }
}

// Key-tile width per version and head dimension. The shared memory per block is
//   v3: D=64, BC=64 -> 67,072 B (1 block/SM)   D=128, BC=32 -> 75,136 B (1 block/SM)
//   v4: D=64, BC=32 -> 42,368 B (2 blocks/SM)  D=128, BC=16 -> 54,592 B (1 block/SM)
template <int D> constexpr int v3_bc() { return D <= 64 ? 64 : 32; }
template <int D> constexpr int v4_bc() { return D <= 64 ? 32 : 16; }

template <int D, int BC>
static void launch_tiled(const AttnArgs& a) {
  constexpr size_t smem = tiled_smem_floats<D, BC>() * sizeof(float);
  static bool configured[64] = {false};  // per device: the opt-in is a per-device setting
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  if (!configured[dev]) {
    CUDA_CHECK(cudaFuncSetAttribute(attn_tiled<D, BC>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    configured[dev] = true;
  }
  dim3 grid((a.s.N + BR - 1) / BR, (unsigned)a.s.heads());
  attn_tiled<D, BC><<<grid, TILED_THREADS, smem, a.stream>>>(a.Q, a.K, a.V, a.O, a.s.N,
                                                             a.s.d, a.scale);
  CUDA_CHECK(cudaGetLastError());
}

static void v3_run(const AttnArgs& a) {
  if (a.s.d <= 64) launch_tiled<64, v3_bc<64>()>(a);
  else launch_tiled<128, v3_bc<128>()>(a);
}
static void v4_run(const AttnArgs& a) {
  if (a.s.d <= 64) launch_tiled<64, v4_bc<64>()>(a);
  else launch_tiled<128, v4_bc<128>()>(a);
}

// ---------------------------------------------------------------- registry entries
const Version kV2 = {"v2", "fused, one thread per query row, online softmax", false, 1,
                     {"fused"}, {v2_run}};
const Version kV3 = {"v3", "fused, 64-row blocks with 4 x n register micro-tiles", false, 1,
                     {"fused"}, {v3_run}};
const Version kV4 = {"v4", "v3 with half-width key tiles (2 blocks/SM at d<=64)", false, 1,
                     {"fused"}, {v4_run}};
const Version kV5 = {"v5", "v2 with 4 independent partial sums in q.k (ILP)", false, 1,
                     {"fused"}, {v5_run}};

static void v6_run(const AttnArgs& a) {
  if (a.s.d <= 64) v5_run(a);
  else v3_run(a);
}
const Version kV6 = {"v6", "final: v5 for d <= 64, v3 for d > 64", false, 1, {"fused"}, {v6_run}};

template <int D>
static void descs_for(std::vector<KernelDesc>& out) {
  out.push_back({"v2", "attn_rowwise(ACC=1)",
                 (const void*)attn_rowwise<D, ROWWISE_THREADS, rowwise_bk<D>(), 1>,
                 ROWWISE_THREADS, 2u * rowwise_bk<D>() * D * sizeof(float)});
  out.push_back({"v5", "attn_rowwise(ACC=4)",
                 (const void*)attn_rowwise<D, ROWWISE_THREADS, rowwise_bk<D>(), V5_ACC>,
                 ROWWISE_THREADS, 2u * rowwise_bk<D>() * D * sizeof(float)});
  out.push_back({"v3", "attn_tiled(BC=v3)", (const void*)attn_tiled<D, v3_bc<D>()>, TILED_THREADS,
                 tiled_smem_floats<D, v3_bc<D>()>() * sizeof(float)});
  out.push_back({"v4", "attn_tiled(BC=v4)", (const void*)attn_tiled<D, v4_bc<D>()>, TILED_THREADS,
                 tiled_smem_floats<D, v4_bc<D>()>() * sizeof(float)});
}

void fused_kernel_descs(int d, std::vector<KernelDesc>& out) {
  if (d <= 64) descs_for<64>(out);
  else descs_for<128>(out);
}
