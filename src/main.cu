// main.cu - driver for the attention versions.
//
// For one problem size and seed it: generates Q, K, V; computes the CPU FP64 reference;
// runs each selected version, checks it against the reference, and times it with CUDA events
// (warm-up, then --reps timed runs; median, quartiles, min, max). Optional modes report kernel
// occupancy (--info), measure a device copy ceiling (--copybw), time the end-to-end path with
// host-device copies (--e2e), and split the heads across several GPUs (--gpus).
//
// Every result is one line "KEY name=value ..." so the scripts can parse it.
#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "common.h"

struct Options {
  Shape s{2, 8, 1024, 64};
  unsigned long long seed = 1;
  std::string versions = "all";
  int reps = 20, warmup = 3;
  bool check = true;
  double tol = 1e-4;
  int cpu_threads = 0;
  bool info = false, copybw = false;
  std::string e2e;  // version name for the end-to-end timing
  int gpus = 0;     // > 0: also run the multi-GPU measurement with 1..gpus devices
};

static void usage(const char* prog) {
  printf(
      "usage: %s [options]\n"
      "  --batch B --heads H --seq N --dim d   problem size (default 2 8 1024 64), d <= %d\n"
      "  --seed S                              input seed (default 1)\n"
      "  --versions v0,v3|all                  versions to run (default all)\n"
      "  --reps R --warmup W                   timed and untimed runs (default 20, 3)\n"
      "  --no-check                            skip the CPU reference and the check\n"
      "  --tol T                               relative L2 tolerance (default 1e-4)\n"
      "  --cpu-threads T                       reference threads (default SLURM_CPUS_PER_TASK)\n"
      "  --e2e vX                              time copies + kernel for version vX\n"
      "  --gpus G                              split heads over 1..G GPUs for each version\n"
      "  --info                                kernel registers, shared memory, occupancy\n"
      "  --copybw                              device copy ceiling (2 x 1 GiB buffers)\n",
      prog, max_head_dim());
}

static Options parse(int argc, char** argv) {
  Options o;
  for (int k = 1; k < argc; ++k) {
    std::string a = argv[k];
    auto next = [&]() -> const char* {
      if (k + 1 >= argc) { fprintf(stderr, "missing value after %s\n", a.c_str()); exit(2); }
      return argv[++k];
    };
    if (a == "--batch") o.s.B = atoi(next());
    else if (a == "--heads") o.s.H = atoi(next());
    else if (a == "--seq") o.s.N = atoi(next());
    else if (a == "--dim") o.s.d = atoi(next());
    else if (a == "--seed") o.seed = strtoull(next(), nullptr, 10);
    else if (a == "--versions") o.versions = next();
    else if (a == "--reps") o.reps = atoi(next());
    else if (a == "--warmup") o.warmup = atoi(next());
    else if (a == "--no-check") o.check = false;
    else if (a == "--tol") o.tol = atof(next());
    else if (a == "--cpu-threads") o.cpu_threads = atoi(next());
    else if (a == "--e2e") o.e2e = next();
    else if (a == "--gpus") o.gpus = atoi(next());
    else if (a == "--info") o.info = true;
    else if (a == "--copybw") o.copybw = true;
    else if (a == "-h" || a == "--help") { usage(argv[0]); exit(0); }
    else { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(argv[0]); exit(2); }
  }
  const Shape& s = o.s;
  if (s.B < 1 || s.H < 1 || s.N < 1 || s.d < 1 || s.d > max_head_dim() || o.reps < 1 ||
      o.warmup < 0) {
    fprintf(stderr, "invalid size or repetition count (need B,H,N >= 1, 1 <= d <= %d)\n",
            max_head_dim());
    exit(2);
  }
  if (o.cpu_threads <= 0) {
    const char* env = getenv("SLURM_CPUS_PER_TASK");
    o.cpu_threads = env ? atoi(env) : (int)std::thread::hardware_concurrency();
    if (o.cpu_threads <= 0) o.cpu_threads = 1;
  }
  return o;
}

// ---------------------------------------------------------------- statistics and checks
struct Stats { double median, p25, p75, min, max; };

static Stats stats(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  auto q = [&](double f) {
    double pos = f * (v.size() - 1);
    size_t lo = (size_t)pos, hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (pos - lo);
  };
  return {q(0.5), q(0.25), q(0.75), v.front(), v.back()};
}

struct Err { double rel_l2, max_abs; size_t nonfinite; };

static Err compare(const std::vector<float>& g, const std::vector<double>& r) {
  double num = 0, den = 0, mx = 0;
  size_t bad = 0;
  for (size_t i = 0; i < g.size(); ++i) {
    if (!std::isfinite(g[i])) { ++bad; continue; }
    double e = (double)g[i] - r[i];
    num += e * e;
    den += r[i] * r[i];
    mx = std::max(mx, std::fabs(e));
  }
  return {std::sqrt(num) / std::sqrt(den), mx, bad};
}

static void run_version(const Version* v, const AttnArgs& a) {
  for (int st = 0; st < v->nstages; ++st) v->stages[st](a);
}

static std::vector<const Version*> select_versions(const std::string& list) {
  std::vector<const Version*> all = all_versions(), out;
  if (list == "all") return all;
  size_t start = 0;
  while (start <= list.size()) {
    size_t end = list.find(',', start);
    std::string name = list.substr(start, end == std::string::npos ? std::string::npos : end - start);
    bool found = false;
    for (auto* v : all)
      if (name == v->name) { out.push_back(v); found = true; }
    if (!found) { fprintf(stderr, "unknown version %s\n", name.c_str()); exit(2); }
    if (end == std::string::npos) break;
    start = end + 1;
  }
  return out;
}

// ---------------------------------------------------------------- copy ceiling
__global__ void copy_kernel(const float4* __restrict__ in, float4* __restrict__ out, size_t n4) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4;
       i += (size_t)gridDim.x * blockDim.x)
    out[i] = in[i];
}

static void copy_ceiling(const cudaDeviceProp& p, int reps) {
  const size_t bytes = 1ull << 30;  // 1 GiB per buffer, ~21x the 48 MB L2
  float *a, *b;
  CUDA_CHECK(cudaMalloc(&a, bytes));
  CUDA_CHECK(cudaMalloc(&b, bytes));
  CUDA_CHECK(cudaMemset(a, 0, bytes));
  CUDA_CHECK(cudaMemset(b, 0, bytes));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  const size_t n4 = bytes / sizeof(float4);
  const int grid = p.multiProcessorCount * 16;
  std::vector<float> tk, tm;
  for (int r = 0; r < reps + 2; ++r) {
    CUDA_CHECK(cudaEventRecord(e0));
    copy_kernel<<<grid, 256>>>((const float4*)a, (float4*)b, n4);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    if (r >= 2) tk.push_back(ms);
    CUDA_CHECK(cudaEventRecord(e0));
    CUDA_CHECK(cudaMemcpyAsync(b, a, bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    if (r >= 2) tm.push_back(ms);
  }
  Stats sk = stats(tk), smc = stats(tm);
  // A copy reads and writes every byte once.
  printf("COPY bytes=%zu kernel_gbs_median=%.1f kernel_gbs_max=%.1f memcpy_gbs_median=%.1f "
         "memcpy_gbs_max=%.1f reps=%d\n",
         bytes, 2.0 * bytes / (sk.median * 1e6), 2.0 * bytes / (sk.min * 1e6),
         2.0 * bytes / (smc.median * 1e6), 2.0 * bytes / (smc.min * 1e6), reps);
  CUDA_CHECK(cudaFree(a));
  CUDA_CHECK(cudaFree(b));
}

// ---------------------------------------------------------------- occupancy report
static void occupancy_report(int d, const cudaDeviceProp& p) {
  const int max_warps = p.maxThreadsPerMultiProcessor / 32;
  printf("DEVICE_LIMITS max_threads_per_sm=%d max_warps_per_sm=%d regs_per_sm=%d "
         "smem_per_sm=%zu smem_per_block_optin=%zu max_blocks_per_sm=%d\n",
         p.maxThreadsPerMultiProcessor, max_warps, p.regsPerMultiprocessor,
         p.sharedMemPerMultiprocessor, p.sharedMemPerBlockOptin, p.maxBlocksPerMultiProcessor);
  for (const KernelDesc& k : kernel_descs(d)) {
    cudaFuncAttributes fa;
    CUDA_CHECK(cudaFuncGetAttributes(&fa, k.func));
    if (k.dynamic_smem > 48 * 1024)
      CUDA_CHECK(cudaFuncSetAttribute(k.func, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      (int)k.dynamic_smem));
    int blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k.func, k.threads,
                                                             k.dynamic_smem));
    const size_t smem = fa.sharedSizeBytes + k.dynamic_smem;
    // Per-resource bounds (registers are allocated per warp in units of 256).
    const int regs_per_warp = ((fa.numRegs * 32 + 255) / 256) * 256;
    const int warps_per_block = k.threads / 32;
    const int by_threads = p.maxThreadsPerMultiProcessor / k.threads;
    const int by_regs = regs_per_warp ? p.regsPerMultiprocessor / (regs_per_warp * warps_per_block) : 99;
    const int by_smem = smem ? (int)(p.sharedMemPerMultiprocessor / (smem + p.reservedSharedMemPerBlock)) : 99;
    printf("KERNEL version=%s name=%s d=%d threads=%d regs=%d spill_bytes=%zu smem_bytes=%zu "
           "blocks_per_sm=%d limit_threads=%d limit_regs=%d limit_smem=%d occupancy=%.3f\n",
           k.version, k.name, d, k.threads, fa.numRegs, (size_t)fa.localSizeBytes, smem, blocks,
           by_threads, by_regs, by_smem, (double)blocks * warps_per_block / max_warps);
  }
}

// ---------------------------------------------------------------- multi-GPU
// Heads are independent, so G GPUs each take a contiguous range of heads (the first
// heads % G GPUs take one extra). Communication is the scatter of Q, K, V and the gather of O.
static bool multi_gpu(const Version* v, const Options& o, const float* hQ, const float* hK,
                      const float* hV, const std::vector<double>* ref, int G) {
  const Shape& s = o.s;
  const long BH = s.heads();
  const size_t head = (size_t)s.N * s.d;
  float *pQ, *pK, *pV, *pO;  // pinned copies so that the copies are asynchronous
  CUDA_CHECK(cudaMallocHost(&pQ, s.elems() * 4));
  CUDA_CHECK(cudaMallocHost(&pK, s.elems() * 4));
  CUDA_CHECK(cudaMallocHost(&pV, s.elems() * 4));
  CUDA_CHECK(cudaMallocHost(&pO, s.elems() * 4));
  memcpy(pQ, hQ, s.elems() * 4);
  memcpy(pK, hK, s.elems() * 4);
  memcpy(pV, hV, s.elems() * 4);

  struct Dev { long h0 = 0, nh = 0; float *Q, *K, *V, *O, *W = nullptr; cudaStream_t st;
               cudaEvent_t e0, e1; };
  std::vector<Dev> dv(G);
  long h = 0;
  for (int g = 0; g < G; ++g) {
    Dev& D = dv[g];
    D.h0 = h;
    D.nh = BH / G + (g < BH % G ? 1 : 0);
    h += D.nh;
    if (D.nh == 0) continue;
    CUDA_CHECK(cudaSetDevice(g));
    const size_t n = D.nh * head;
    CUDA_CHECK(cudaMalloc(&D.Q, n * 4));
    CUDA_CHECK(cudaMalloc(&D.K, n * 4));
    CUDA_CHECK(cudaMalloc(&D.V, n * 4));
    CUDA_CHECK(cudaMalloc(&D.O, n * 4));
    if (v->needs_scores) CUDA_CHECK(cudaMalloc(&D.W, (size_t)D.nh * s.N * s.N * 4));
    CUDA_CHECK(cudaStreamCreate(&D.st));
    CUDA_CHECK(cudaEventCreate(&D.e0));
    CUDA_CHECK(cudaEventCreate(&D.e1));
  }
  auto args_for = [&](const Dev& D) {
    Shape sg{1, (int)D.nh, s.N, s.d};
    return AttnArgs{D.Q, D.K, D.V, D.O, D.W, sg, 1.0f / std::sqrt((float)s.d), D.st};
  };
  auto e2e_once = [&]() {
    for (auto& D : dv) {
      if (!D.nh) continue;
      CUDA_CHECK(cudaSetDevice((int)(&D - dv.data())));
      const size_t off = D.h0 * head, n = D.nh * head * 4;
      CUDA_CHECK(cudaMemcpyAsync(D.Q, pQ + off, n, cudaMemcpyHostToDevice, D.st));
      CUDA_CHECK(cudaMemcpyAsync(D.K, pK + off, n, cudaMemcpyHostToDevice, D.st));
      CUDA_CHECK(cudaMemcpyAsync(D.V, pV + off, n, cudaMemcpyHostToDevice, D.st));
      run_version(v, args_for(D));
      CUDA_CHECK(cudaMemcpyAsync(pO + off, D.O, n, cudaMemcpyDeviceToHost, D.st));
    }
    for (auto& D : dv)
      if (D.nh) CUDA_CHECK(cudaStreamSynchronize(D.st));
  };
  auto kernel_once = [&](float* per_dev_max) {
    for (auto& D : dv) {
      if (!D.nh) continue;
      CUDA_CHECK(cudaSetDevice((int)(&D - dv.data())));
      CUDA_CHECK(cudaEventRecord(D.e0, D.st));
      run_version(v, args_for(D));
      CUDA_CHECK(cudaEventRecord(D.e1, D.st));
    }
    float mx = 0;
    for (auto& D : dv) {
      if (!D.nh) continue;
      CUDA_CHECK(cudaEventSynchronize(D.e1));
      float ms;
      CUDA_CHECK(cudaEventElapsedTime(&ms, D.e0, D.e1));
      mx = std::max(mx, ms);
    }
    *per_dev_max = mx;
  };

  e2e_once();  // also the correctness run
  bool pass = true;
  if (ref) {
    std::vector<float> got(pO, pO + s.elems());
    Err e = compare(got, *ref);
    pass = e.nonfinite == 0 && e.rel_l2 <= o.tol;
    printf("MGPU_RESULT version=%s gpus=%d rel_l2=%.3e max_abs=%.3e tol=%.1e check=%s\n",
           v->name, G, e.rel_l2, e.max_abs, o.tol, pass ? "PASS" : "FAIL");
  }
  for (int w = 0; w < o.warmup; ++w) { float t; kernel_once(&t); }
  std::vector<float> tk, tw, te;
  for (int r = 0; r < o.reps; ++r) {
    float t;
    auto w0 = std::chrono::steady_clock::now();
    kernel_once(&t);
    auto w1 = std::chrono::steady_clock::now();
    tk.push_back(t);
    tw.push_back(std::chrono::duration<float, std::milli>(w1 - w0).count());
    auto t0 = std::chrono::steady_clock::now();
    e2e_once();
    auto t1 = std::chrono::steady_clock::now();
    te.push_back(std::chrono::duration<float, std::milli>(t1 - t0).count());
  }
  Stats sk = stats(tk), sw = stats(tw), se = stats(te);
  printf("MGPU version=%s gpus=%d heads=%ld kernel_ms_median=%.4f kernel_ms_p25=%.4f "
         "kernel_ms_p75=%.4f wall_kernel_ms_median=%.4f e2e_ms_median=%.4f e2e_ms_p25=%.4f "
         "e2e_ms_p75=%.4f reps=%d\n",
         v->name, G, BH, sk.median, sk.p25, sk.p75, sw.median, se.median, se.p25, se.p75, o.reps);
  for (int g = 0; g < G; ++g) {
    Dev& D = dv[g];
    if (!D.nh) continue;
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaFree(D.Q)); CUDA_CHECK(cudaFree(D.K)); CUDA_CHECK(cudaFree(D.V));
    CUDA_CHECK(cudaFree(D.O));
    if (D.W) CUDA_CHECK(cudaFree(D.W));
    CUDA_CHECK(cudaStreamDestroy(D.st));
  }
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaFreeHost(pQ)); CUDA_CHECK(cudaFreeHost(pK)); CUDA_CHECK(cudaFreeHost(pV));
  CUDA_CHECK(cudaFreeHost(pO));
  return pass;
}

// ---------------------------------------------------------------- main
int main(int argc, char** argv) {
  Options o = parse(argc, argv);
  const Shape& s = o.s;
  int ndev = 0, rt = 0, drv = 0;
  CUDA_CHECK(cudaGetDeviceCount(&ndev));
  CUDA_CHECK(cudaRuntimeGetVersion(&rt));
  CUDA_CHECK(cudaDriverGetVersion(&drv));
  cudaDeviceProp p;
  CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
  printf("DEVICE name=\"%s\" cc=%d.%d sms=%d l2_bytes=%d global_mem_gb=%.1f runtime=%d "
         "driver=%d visible_devices=%d\n",
         p.name, p.major, p.minor, p.multiProcessorCount, p.l2CacheSize,
         p.totalGlobalMem / 1073741824.0, rt, drv, ndev);
  printf("CONFIG B=%d H=%d N=%d d=%d seed=%llu reps=%d warmup=%d check=%s tol=%.1e "
         "cpu_threads=%d gflop=%.3f\n",
         s.B, s.H, s.N, s.d, o.seed, o.reps, o.warmup, o.check ? "cpu_fp64" : "none", o.tol,
         o.cpu_threads, s.flops() / 1e9);
  if (o.copybw) copy_ceiling(p, o.reps);
  if (o.info) occupancy_report(s.d, p);

  std::vector<const Version*> vers = select_versions(o.versions);
  std::vector<float> hQ(s.elems()), hK(s.elems()), hV(s.elems()), hO(s.elems());
  fill_normal(hQ, o.seed, 1);
  fill_normal(hK, o.seed, 2);
  fill_normal(hV, o.seed, 3);

  std::vector<double> ref;
  double ref_ms = 0;
  if (o.check) {
    ref.resize(s.elems());
    auto t0 = std::chrono::steady_clock::now();
    attention_reference(hQ.data(), hK.data(), hV.data(), ref.data(), s, o.cpu_threads);
    auto t1 = std::chrono::steady_clock::now();
    ref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("REFERENCE cpu_ms=%.1f threads=%d precision=fp64\n", ref_ms, o.cpu_threads);
  }

  const size_t bytes = s.elems() * sizeof(float);
  float *dQ, *dK, *dV, *dO, *dW = nullptr;
  CUDA_CHECK(cudaMalloc(&dQ, bytes));
  CUDA_CHECK(cudaMalloc(&dK, bytes));
  CUDA_CHECK(cudaMalloc(&dV, bytes));
  CUDA_CHECK(cudaMalloc(&dO, bytes));
  CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dK, hK.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dV, hV.data(), bytes, cudaMemcpyHostToDevice));

  // The O(N^2) score buffer, only if a selected unfused version needs it and it fits.
  const size_t wbytes = s.score_elems() * sizeof(float);
  bool want_w = false;
  for (auto* v : vers) want_w |= v->needs_scores;
  if (want_w) {
    size_t free_b, total_b;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    if (wbytes + (512ull << 20) < free_b) CUDA_CHECK(cudaMalloc(&dW, wbytes));
  }

  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));
  const AttnArgs a{dQ, dK, dV, dO, dW, s, 1.0f / std::sqrt((float)s.d), st};
  cudaEvent_t ev[4];
  for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));

  bool all_pass = true;
  for (const Version* v : vers) {
    if (v->needs_scores && !dW) {
      printf("SKIP version=%s reason=score_buffer_%.2f_GB_does_not_fit\n", v->name, wbytes / 1e9);
      continue;
    }
    // Correctness run on a poisoned output buffer (0xFF bytes are NaN), so an output element
    // that no thread writes fails the finiteness check.
    CUDA_CHECK(cudaMemsetAsync(dO, 0xFF, bytes, st));
    run_version(v, a);
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaMemcpy(hO.data(), dO, bytes, cudaMemcpyDeviceToHost));
    if (o.check) {
      Err e = compare(hO, ref);
      bool pass = e.nonfinite == 0 && e.rel_l2 <= o.tol;
      all_pass &= pass;
      printf("RESULT version=%s rel_l2=%.3e max_abs=%.3e nonfinite=%zu tol=%.1e check=%s\n",
             v->name, e.rel_l2, e.max_abs, e.nonfinite, o.tol, pass ? "PASS" : "FAIL");
    }

    for (int w = 0; w < o.warmup; ++w) run_version(v, a);
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<float> t;
    for (int r = 0; r < o.reps; ++r) {
      CUDA_CHECK(cudaEventRecord(ev[0], st));
      run_version(v, a);
      CUDA_CHECK(cudaEventRecord(ev[1], st));
      CUDA_CHECK(cudaEventSynchronize(ev[1]));
      float ms;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev[0], ev[1]));
      t.push_back(ms);
    }
    Stats sv = stats(t);
    printf("TIME version=%s median_ms=%.4f p25_ms=%.4f p75_ms=%.4f min_ms=%.4f max_ms=%.4f "
           "reps=%d gflops=%.1f\n",
           v->name, sv.median, sv.p25, sv.p75, sv.min, sv.max, o.reps,
           s.flops() / (sv.median * 1e6));

    if (v->nstages > 1) {  // per-stage breakdown, separate runs
      std::vector<std::vector<float>> ts(v->nstages);
      for (int r = 0; r < o.reps; ++r) {
        CUDA_CHECK(cudaEventRecord(ev[0], st));
        for (int k = 0; k < v->nstages; ++k) {
          v->stages[k](a);
          CUDA_CHECK(cudaEventRecord(ev[k + 1], st));
        }
        CUDA_CHECK(cudaEventSynchronize(ev[v->nstages]));
        for (int k = 0; k < v->nstages; ++k) {
          float ms;
          CUDA_CHECK(cudaEventElapsedTime(&ms, ev[k], ev[k + 1]));
          ts[k].push_back(ms);
        }
      }
      for (int k = 0; k < v->nstages; ++k)
        printf("STAGE version=%s stage=%s median_ms=%.4f\n", v->name, v->stage_names[k],
               stats(ts[k]).median);
    }
  }

  // End-to-end: pinned inputs, H2D, kernel(s), D2H, against the CPU reference time.
  if (!o.e2e.empty()) {
    const Version* v = select_versions(o.e2e)[0];
    if (v->needs_scores && !dW) {
      printf("SKIP e2e version=%s reason=score_buffer\n", v->name);
    } else {
      float *pQ, *pK, *pV, *pO;
      CUDA_CHECK(cudaMallocHost(&pQ, bytes));
      CUDA_CHECK(cudaMallocHost(&pK, bytes));
      CUDA_CHECK(cudaMallocHost(&pV, bytes));
      CUDA_CHECK(cudaMallocHost(&pO, bytes));
      memcpy(pQ, hQ.data(), bytes);
      memcpy(pK, hK.data(), bytes);
      memcpy(pV, hV.data(), bytes);
      std::vector<float> th, tk, td, tt;
      for (int r = 0; r < o.reps + o.warmup; ++r) {
        CUDA_CHECK(cudaEventRecord(ev[0], st));
        CUDA_CHECK(cudaMemcpyAsync(dQ, pQ, bytes, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(dK, pK, bytes, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(dV, pV, bytes, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaEventRecord(ev[1], st));
        run_version(v, a);
        CUDA_CHECK(cudaEventRecord(ev[2], st));
        CUDA_CHECK(cudaMemcpyAsync(pO, dO, bytes, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaEventRecord(ev[3], st));
        CUDA_CHECK(cudaEventSynchronize(ev[3]));
        if (r < o.warmup) continue;
        float h2d, k, d2h, tot;
        CUDA_CHECK(cudaEventElapsedTime(&h2d, ev[0], ev[1]));
        CUDA_CHECK(cudaEventElapsedTime(&k, ev[1], ev[2]));
        CUDA_CHECK(cudaEventElapsedTime(&d2h, ev[2], ev[3]));
        CUDA_CHECK(cudaEventElapsedTime(&tot, ev[0], ev[3]));
        th.push_back(h2d); tk.push_back(k); td.push_back(d2h); tt.push_back(tot);
      }
      const double tot = stats(tt).median;
      printf("E2E version=%s h2d_ms=%.4f kernel_ms=%.4f d2h_ms=%.4f total_ms=%.4f cpu_ref_ms=%.1f "
             "cpu_threads=%d speedup_vs_cpu=%.1f\n",
             v->name, stats(th).median, stats(tk).median, stats(td).median, tot, ref_ms,
             o.cpu_threads, ref_ms > 0 ? ref_ms / tot : 0.0);
      CUDA_CHECK(cudaFreeHost(pQ)); CUDA_CHECK(cudaFreeHost(pK)); CUDA_CHECK(cudaFreeHost(pV));
      CUDA_CHECK(cudaFreeHost(pO));
    }
  }

  if (o.gpus > 0) {
    if (o.gpus > ndev) {
      printf("SKIP mgpu reason=only_%d_visible_devices\n", ndev);
    } else {
      for (const Version* v : vers) {
        if (v->needs_scores) continue;  // the fused versions only
        for (int G = 1; G <= o.gpus; ++G)
          all_pass &= multi_gpu(v, o, hQ.data(), hK.data(), hV.data(), o.check ? &ref : nullptr, G);
      }
    }
  }

  printf("DONE all_checks=%s\n", o.check ? (all_pass ? "PASS" : "FAIL") : "skipped");
  return o.check && !all_pass ? 1 : 0;
}
