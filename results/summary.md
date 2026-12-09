# Results summary

Sources: `results/check_54757213`, `results/bench_54757214`, `results/mgpu_54757215`.

## 1. Correctness (CPU FP64 reference, relative L2 error, tolerance 1e-4)

| B | H | N | d | seed | v0 | v1 | v2 | v3 | v4 | v5 | v6 | all |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 64 | 1 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | PASS |
| 1 | 1 | 1 | 64 | 2 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | PASS |
| 1 | 2 | 64 | 64 | 1 | 2.8e-07 | 2.8e-07 | 3.0e-07 | 2.8e-07 | 2.9e-07 | 2.3e-07 | 2.3e-07 | PASS |
| 1 | 2 | 64 | 64 | 2 | 2.8e-07 | 2.8e-07 | 3.0e-07 | 2.8e-07 | 2.8e-07 | 2.2e-07 | 2.2e-07 | PASS |
| 1 | 2 | 1531 | 128 | 1 | 8.1e-07 | 8.1e-07 | 9.8e-07 | 8.1e-07 | 8.1e-07 | 9.2e-07 | 8.1e-07 | PASS |
| 1 | 2 | 1531 | 128 | 2 | 8.2e-07 | 8.2e-07 | 1.0e-06 | 8.2e-07 | 8.3e-07 | 9.3e-07 | 8.2e-07 | PASS |
| 1 | 3 | 17 | 32 | 1 | 1.5e-07 | 1.5e-07 | 1.5e-07 | 1.4e-07 | 1.4e-07 | 1.3e-07 | 1.3e-07 | PASS |
| 1 | 3 | 17 | 32 | 2 | 1.6e-07 | 1.6e-07 | 1.7e-07 | 1.5e-07 | 1.5e-07 | 1.4e-07 | 1.4e-07 | PASS |
| 1 | 4 | 777 | 40 | 1 | 5.6e-07 | 5.6e-07 | 6.8e-07 | 5.5e-07 | 5.6e-07 | 6.6e-07 | 6.6e-07 | PASS |
| 1 | 4 | 777 | 40 | 2 | 5.6e-07 | 5.6e-07 | 6.8e-07 | 5.5e-07 | 5.5e-07 | 6.6e-07 | 6.6e-07 | PASS |
| 2 | 3 | 1000 | 64 | 1 | 6.3e-07 | 6.3e-07 | 7.8e-07 | 6.3e-07 | 6.3e-07 | 7.4e-07 | 7.4e-07 | PASS |
| 2 | 3 | 1000 | 64 | 2 | 6.3e-07 | 6.3e-07 | 7.8e-07 | 6.3e-07 | 6.3e-07 | 7.4e-07 | 7.4e-07 | PASS |
| 2 | 8 | 4096 | 64 | 1 | 1.2e-06 | 1.2e-06 | 1.5e-06 | 1.2e-06 | 1.2e-06 | 1.5e-06 | 1.5e-06 | PASS |
| 2 | 8 | 4096 | 64 | 2 | 1.2e-06 | 1.2e-06 | 1.5e-06 | 1.2e-06 | 1.2e-06 | 1.5e-06 | 1.5e-06 | PASS |

98/98 version-size-seed checks pass; largest relative L2 error 1.50e-06.

### compute-sanitizer (ragged sizes)

- `initcheck_N777_d40`: ========= ERROR SUMMARY: 0 errors
- `memcheck_N333_d100`: ========= ERROR SUMMARY: 0 errors
- `memcheck_N777_d40`: ========= ERROR SUMMARY: 0 errors
- `racecheck_N150_d100`: ========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
- `racecheck_N200_d40`: ========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
- `synccheck_N200_d40`: ========= ERROR SUMMARY: 0 errors

### Injected bug (v3/v4 without the rescale of the partial output)

- `bug_N1000_multi_tile` v3: rel_l2 = 8.29e-01, check = **FAIL**
- `bug_N1000_multi_tile` v4: rel_l2 = 9.15e-01, check = **FAIL**
- `bug_N64_single_tile` v3: rel_l2 = 2.83e-07, check = **PASS**
- `bug_N64_single_tile` v4: rel_l2 = 4.24e-01, check = **FAIL**

## 2. Device and ceilings

- GPU: NVIDIA L4, compute capability 8.9, 58 SMs, L2 48 MiB, CUDA runtime 13020, driver 13020
- Measured copy ceiling (2 x 1 GiB buffers, median of 20): copy kernel **229.8 GB/s**, cudaMemcpy D2D 232.5 GB/s (datasheet 300 GB/s)

### Theoretical occupancy, d = 64 (cudaOccupancyMaxActiveBlocksPerMultiprocessor)

| version | kernel | threads | regs | spill B | smem B | blocks/SM | limited by | occupancy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| v0 | scores_naive | 256 | 39 | 0 | 0 | 6 | threads, registers | 100% |
| v0,v1 | softmax_rows | 256 | 18 | 0 | 128 | 6 | threads | 100% |
| v0 | pv_naive | 256 | 40 | 0 | 0 | 6 | threads, registers | 100% |
| v1 | scores_tiled | 256 | 38 | 0 | 2176 | 6 | threads, registers | 100% |
| v1 | pv_tiled | 256 | 38 | 0 | 2176 | 6 | threads, registers | 100% |
| v2 | attn_rowwise(ACC=1) | 128 | 168 | 0 | 32768 | 3 | registers, shared memory | 25% |
| v5 | attn_rowwise(ACC=4) | 128 | 168 | 0 | 32768 | 3 | registers, shared memory | 25% |
| v3 | attn_tiled(BC=v3) | 256 | 64 | 8 | 67072 | 1 | shared memory | 17% |
| v4 | attn_tiled(BC=v4) | 256 | 64 | 0 | 42368 | 2 | shared memory | 33% |

### Theoretical occupancy, d = 128 (cudaOccupancyMaxActiveBlocksPerMultiprocessor)

| version | kernel | threads | regs | spill B | smem B | blocks/SM | limited by | occupancy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| v0 | scores_naive | 256 | 39 | 0 | 0 | 6 | threads, registers | 100% |
| v0,v1 | softmax_rows | 256 | 18 | 0 | 128 | 6 | threads | 100% |
| v0 | pv_naive | 256 | 40 | 0 | 0 | 6 | threads, registers | 100% |
| v1 | scores_tiled | 256 | 38 | 0 | 2176 | 6 | threads, registers | 100% |
| v1 | pv_tiled | 256 | 38 | 0 | 2176 | 6 | threads, registers | 100% |
| v2 | attn_rowwise(ACC=1) | 128 | 255 | 136 | 32768 | 2 | registers | 17% |
| v5 | attn_rowwise(ACC=4) | 128 | 255 | 136 | 32768 | 2 | registers | 17% |
| v3 | attn_tiled(BC=v3) | 256 | 80 | 0 | 75136 | 1 | shared memory | 17% |
| v4 | attn_tiled(BC=v4) | 256 | 75 | 0 | 54592 | 1 | shared memory | 17% |

## 3. Timing size B=2 H=8 N=4096 d=64 (68.7 GFLOP), 3 rounds x 20 reps after 3 warm-ups

| version | round medians (ms) | median of rounds (ms) | IQR range (ms) | TFLOP/s | % of 30.3 TFLOP/s | speedup vs v0 | speedup vs previous |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| v0 | 126.247 / 126.304 / 127.131 | **126.304** | 125.459–129.331 | 0.54 | 2% | 1.0x | — |
| v1 | 61.859 / 61.713 / 62.305 | **61.859** | 61.617–63.380 | 1.11 | 4% | 2.0x | 2.04x |
| v2 | 9.454 / 9.377 / 9.443 | **9.443** | 9.345–9.527 | 7.28 | 24% | 13.4x | 6.55x |
| v3 | 11.808 / 11.903 / 11.952 | **11.903** | 11.776–12.011 | 5.77 | 19% | 10.6x | 0.79x |
| v4 | 12.022 / 12.057 / 12.053 | **12.053** | 11.968–12.135 | 5.70 | 19% | 10.5x | 0.99x |
| v5 | 9.258 / 9.310 / 9.289 | **9.289** | 9.144–9.365 | 7.40 | 24% | 13.6x | 1.30x |
| v6 | 9.497 / 9.416 / 9.503 | **9.497** | 9.403–9.517 | 7.24 | 24% | 13.3x | 0.98x |

Stage breakdown of the unfused versions (round medians, then their median, ms):

- v0 scores: 95.439 / 96.123 / 96.430 -> **96.123**
- v0 softmax: 9.151 / 9.149 / 9.144 -> **9.149**
- v0 pv: 21.824 / 21.788 / 22.008 -> **21.824**
- v1 scores: 27.080 / 27.142 / 27.152 -> **27.142**
- v1 softmax: 9.133 / 9.132 / 9.129 -> **9.132**
- v1 pv: 26.128 / 26.169 / 26.120 -> **26.128**

## 4. End-to-end (pinned host buffers; H2D of Q, K, V + kernel + D2H of O)

- v2: H2D 1.8808 ms + kernel 8.1771 ms + D2H 0.7001 ms = **10.7616 ms**; CPU FP64 reference 1536.1 ms on 8 threads; end-to-end speedup **142.7x**; copies are 24% of the end-to-end time
- v6: H2D 1.8807 ms + kernel 8.2337 ms + D2H 0.7014 ms = **10.8212 ms**; CPU FP64 reference 1540.9 ms on 8 threads; end-to-end speedup **142.4x**; copies are 24% of the end-to-end time

GPU while busy during the 3 rounds (287 samples at 100 ms, utilization >= 90%): SM clock 1275–2040 MHz (median 1635), memory clock 6251 MHz, power median 63.4 W, max 71.2 W, max temperature 44 C.

## 5. Sequence-length sweep (B=2, H=8, d=64; median of 10, ms)

| N | GFLOP | v0 | v1 | v2 | v3 | v4 | v5 | v6 | v0 / v6 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1.1 | 1.647 | 0.720 | 0.243 | 0.208 | 0.205 | 0.247 | 0.246 | 6.7x |
| 1024 | 4.3 | 7.127 | 3.477 | 0.706 | 0.808 | 0.763 | 0.694 | 0.693 | 10.3x |
| 2048 | 17.2 | 30.005 | 15.188 | 2.410 | 2.946 | 2.810 | 2.649 | 2.620 | 11.5x |
| 4096 | 68.7 | 127.213 | 61.789 | 8.970 | 11.905 | 12.303 | 9.492 | 9.320 | 13.6x |
| 8192 | 274.9 | 498.014 | 250.826 | 36.800 | 46.753 | 47.694 | 36.354 | 36.792 | 13.5x |

d = 128 (B=2, H=8, N=4096), median ms: v0 235.622, v1 107.431, v2 36.682, v3 24.027, v4 28.793, v5 36.476, v6 24.108

## 6. Nsight Compute (B=1, H=8, N=2048, d=64; first launch of each kernel; SM clock during profiling 1.65-2.04 GHz)

| version | kernel | time (us) | DRAM MB | DRAM GB/s | DRAM % peak | L2 MB | SM % | memory % | achieved occ. % | FMA per shared load | stall wait | stall short sb | stall long sb | stall MIO | stall barrier |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0 | scores_naive | 10300 | 155.6 | 15 | 5.0 | 875 | 22.6 | 99.7 | 93.1 | — | 2.16 | 0.88 | 5.36 | 3.43 | 0.00 |
| v0 | softmax_rows | 1010 | 276.4 | 274 | 91.6 | 429 | 12.8 | 91.6 | 98.6 | 51.1 | 2.32 | 2.01 | 87.46 | 0.36 | 10.31 |
| v0 | pv_naive | 2860 | 280.4 | 98 | 32.7 | 1080 | 98.2 | 98.2 | 96.2 | — | 1.23 | 0.01 | 7.26 | 0.03 | 0.00 |
| v1 | scores_tiled | 2660 | 148.5 | 56 | 18.6 | 922 | 98.0 | 98.0 | 98.2 | 0.7 | 2.11 | 0.34 | 3.13 | 24.63 | 6.10 |
| v1 | softmax_rows | 998 | 275.8 | 276 | 92.2 | 429 | 12.8 | 92.2 | 99.1 | 51.1 | 2.32 | 2.08 | 87.54 | 0.36 | 10.65 |
| v1 | pv_tiled | 2690 | 212.5 | 79 | 26.4 | 1070 | 97.2 | 97.2 | 96.8 | 0.6 | 1.80 | 0.45 | 5.78 | 26.80 | 5.85 |
| v2 | attn_rowwise | 1170 | 16.8 | 14 | 4.8 | 175 | 54.8 | 54.8 | 18.4 | 4.6 | 1.38 | 1.14 | 0.40 | 0.02 | 0.04 |
| v3 | attn_tiled | 1400 | 14.5 | 10 | 3.5 | 288 | 62.9 | 62.9 | 16.7 | 3.5 | 0.62 | 1.10 | 0.64 | 0.63 | 0.14 |
| v4 | attn_tiled | 1350 | 14.7 | 11 | 3.6 | 276 | 78.1 | 78.1 | 30.4 | 3.3 | 0.68 | 0.43 | 0.46 | 2.34 | 0.36 |
| v5 | attn_rowwise | 1180 | 16.7 | 14 | 4.7 | 175 | 54.0 | 54.0 | 18.5 | 4.7 | 0.53 | 2.04 | 0.40 | 0.02 | 0.04 |
| v6 | attn_rowwise | 1180 | 16.7 | 14 | 4.7 | 175 | 53.9 | 53.9 | 18.4 | 4.7 | 0.53 | 2.04 | 0.40 | 0.03 | 0.04 |

## 7. Multi-GPU (heads split across GPUs; optional stretch)

### B=1 H=15 N=2048 d=64

| version | GPUs | kernel ms (max over GPUs) | e2e ms (copies included) | kernel efficiency T1/(p Tp) | e2e efficiency | copy share of e2e | check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| v5 | 1 | 2.305 | 3.509 | 100% | 100% | 34% | PASS |
| v5 | 2 | 1.161 | 1.806 | 99% | 97% | 36% | PASS |

### B=2 H=16 N=8192 d=64

| version | GPUs | kernel ms (max over GPUs) | e2e ms (copies included) | kernel efficiency T1/(p Tp) | e2e efficiency | copy share of e2e | check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| v5 | 1 | 71.872 | 80.628 | 100% | 100% | 11% | not checked |
| v5 | 2 | 35.563 | 40.840 | 101% | 99% | 13% | not checked |

### B=2 H=8 N=4096 d=64

| version | GPUs | kernel ms (max over GPUs) | e2e ms (copies included) | kernel efficiency T1/(p Tp) | e2e efficiency | copy share of e2e | check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| v2 | 1 | 9.007 | 11.557 | 100% | 100% | 22% | PASS |
| v2 | 2 | 4.701 | 5.982 | 96% | 97% | 21% | PASS |
| v6 | 1 | 9.011 | 11.559 | 100% | 100% | 22% | PASS |
| v6 | 2 | 4.998 | 6.316 | 90% | 92% | 21% | PASS |

