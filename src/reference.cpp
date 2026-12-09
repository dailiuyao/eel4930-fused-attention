// reference.cpp - CPU reference attention and deterministic input generation.
//
// The reference is the textbook algorithm in double precision: for each query row,
// scores s_j = (q . k_j) / sqrt(d), p = softmax(s) computed with the row maximum subtracted,
// and o = sum_j p_j v_j. Rows are independent, so they are split across OpenMP threads.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "common.h"

void attention_reference(const float* Q, const float* K, const float* V, double* O,
                         const Shape& s, int threads) {
  const int N = s.N, d = s.d;
  const double scale = 1.0 / std::sqrt((double)d);
  const long rows = s.heads() * (long)N;
#ifdef _OPENMP
  if (threads > 0) omp_set_num_threads(threads);
#pragma omp parallel
#endif
  {
    std::vector<double> p(N), o(d);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (long row = 0; row < rows; ++row) {
      const long bh = row / N;
      const float* q = Q + row * d;
      const float* Kh = K + bh * (long)N * d;
      const float* Vh = V + bh * (long)N * d;
      double m = -std::numeric_limits<double>::infinity();
      for (int j = 0; j < N; ++j) {
        double acc = 0.0;
        const float* k = Kh + (long)j * d;
        for (int c = 0; c < d; ++c) acc += (double)q[c] * (double)k[c];
        p[j] = acc * scale;
        m = std::max(m, p[j]);
      }
      double sum = 0.0;
      for (int j = 0; j < N; ++j) {
        p[j] = std::exp(p[j] - m);
        sum += p[j];
      }
      std::fill(o.begin(), o.end(), 0.0);
      for (int j = 0; j < N; ++j) {
        const float* v = Vh + (long)j * d;
        for (int c = 0; c < d; ++c) o[c] += p[j] * (double)v[c];
      }
      for (int c = 0; c < d; ++c) O[row * d + c] = o[c] / sum;
    }
  }
}

static inline uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// Standard normal values. `stream` separates Q, K and V for the same seed.
void fill_normal(std::vector<float>& x, uint64_t seed, uint64_t stream) {
  uint64_t state = seed * 0xD1B54A32D192ED03ull + stream * 0x9E3779B97F4A7C15ull + 1;
  const double two_pi = 6.283185307179586476925;
  for (size_t i = 0; i < x.size(); i += 2) {
    // 53-bit uniforms in (0, 1]; the +1 keeps log() finite.
    double u1 = ((splitmix64(state) >> 11) + 1) * (1.0 / 9007199254740992.0);
    double u2 = ((splitmix64(state) >> 11) + 1) * (1.0 / 9007199254740992.0);
    double r = std::sqrt(-2.0 * std::log(u1));
    x[i] = (float)(r * std::cos(two_pi * u2));
    if (i + 1 < x.size()) x[i + 1] = (float)(r * std::sin(two_pi * u2));
  }
}
