# Fused attention on the NVIDIA L4 — EEL 4930 Project 5

Group: Liuyao Dai, Zhonghao Chen, Hao Qi · University of Florida · Fall 2026

This project computes the attention of a Transformer layer, `O = softmax(Q Kᵀ / √d) V`, for
every head of a batch. It starts from the standard three-kernel GPU implementation and works up to
a single fused kernel that computes the softmax online and never writes the N × N score matrix to
memory. Every version is checked against a CPU FP64 reference and timed on one NVIDIA L4.

The report is [report/report.pdf](report/report.pdf): 5 pages in IEEE conference format, built from
`report/report.tex` with the `IEEEtran` class (`cd report && pdflatex report.tex && pdflatex report.tex`). All of its numbers are copied from
[results/summary.md](results/summary.md), which `scripts/summarize.py` builds from the raw logs
in `results/`.

## Results

Measured on one NVIDIA L4 (Slurm jobs 54757213, 54757214 and 54757215). The size is B=2, H=8, N=4096, d=64, which is
68.7 GFLOP. Times are the median of 3 rounds of 20 runs after 3 warm-ups.

| version | median ms | speedup vs v0 | note |
| --- | ---: | ---: | --- |
| v0 baseline | 126.30 | 1.0× | the naive QKᵀ is 76% of the time |
| v1 tiled | 61.86 | 2.0× | QKᵀ 3.5× faster, PV 20% slower |
| v2 fused | 9.443 | 13.4× | S and P never reach DRAM |
| v3 register tiles | 11.903 | 10.6× | slower than v2 (miss) |
| v4 more occupancy | 12.053 | 10.5× | no gain over v3 (miss) |
| v5 ILP | 9.289 | 13.6× | stall moved, time unchanged within noise |
| **v6 final** | **9.497** | **13.3×** | v5 for d ≤ 64, v3 for d > 64 |

- **Correctness:** 98/98 checks pass (7 shapes × 2 seeds × 7 versions; the largest relative L2 error is 1.5e-6 against
  a tolerance of 1e-4). compute-sanitizer reports 0 errors and 0 races. The injected bug fails the check.
- **Other sizes:** v6 is 6.7× to 13.5× faster than v0 over N = 512 … 8192, and 9.8× at d = 128.
- **End to end (copies included):** v6 takes 10.82 ms against 1541 ms for the 8-thread FP64 CPU reference, 142×.
- **Two GPUs:** 90–101% strong-scaling efficiency.

The full tables are in [results/summary.md](results/summary.md) and the analysis in the report.


## Build and run

Platform: HiPerGator, partition `hpg-turin`, one NVIDIA L4 (sm_89, 24 GB). Modules
`cuda/13.2.1` (nvcc 13.2) and `gcc/14.2.0`.

```bash
module load cuda/13.2.1 gcc/14.2.0
make                     # builds ./attn
./attn --help
./attn --batch 2 --heads 8 --seq 4096 --dim 64 --seed 1          # check + time every version
./attn --batch 1 --heads 4 --seq 777 --dim 40 --seed 2 --versions v0,v5
```

**Precision and flags, declared up front.** Q, K, V and O are FP32 on the GPU, and all GPU
arithmetic is FP32. The CPU reference accumulates in FP64. The compile flags are
`-O3 -std=c++17 -arch=sm_89 -lineinfo`, with no `--use_fast_math`: every kernel uses the accurate
`expf`. `-lineinfo` only adds source-line tables for Nsight Compute.

**Inputs.** Q, K and V are standard-normal values from a seeded generator (splitmix64 and
Box–Muller, the same on every machine). The size (`--batch --heads --seq --dim`) and the seed
(`--seed`) are read at run time and nothing is hard-coded. Any `N ≥ 1` and `1 ≤ d ≤ 128` work.

**What one run prints.**
- `RESULT`: relative L2 error against the CPU FP64 reference, PASS/FAIL at tolerance 1e-4.
- `TIME`: CUDA-event time of the whole version after `--warmup` untimed runs, as the median,
  quartiles, minimum and maximum over `--reps` runs (default 3 and 20).
- `STAGE`: the same, per kernel, for the unfused versions.

The exit status is non-zero if any check fails. Optional modes:
- `--e2e vX`: copies plus kernel, against the CPU time.
- `--info`: registers, shared memory and occupancy of every kernel.
- `--copybw`: the device copy ceiling.
- `--gpus G`: split the heads over 1..G GPUs.

**Reproduce everything** (from the repository root, on HiPerGator):

```bash
mkdir -p results
sbatch slurm/check.slurm   # 7 shapes x 2 seeds x 6 versions, compute-sanitizer, injected bug
sbatch slurm/bench.slurm   # occupancy, copy ceiling, 3 timing rounds, e2e, N sweep, ncu
sbatch slurm/mgpu.slurm    # optional: heads split over 2 GPUs
python3 scripts/summarize.py results/check_<id> results/bench_<id> results/mgpu_<id>
python3 scripts/plots.py results/bench_<id>      # report/fig_versions.png, report/fig_sweep.png
```

Each job builds its own copy in node-local scratch, so the jobs can run at the same time and no
binary is written into the repository. Each job records the modules, `nvidia-smi`, the GPU
topology and the SHA-256 of every source file next to its logs. `Makefile`, `slurm/*` and every file in `src/`
except `src/fused.cu` match those hashes. `src/fused.cu` differs only in one comment, the report section it cites,
corrected after the jobs without changing the line count. `scripts/summarize.py` was edited after the jobs, to change
its table formatting and to give the per-kernel stage times as the median of the three rounds instead of round 1.
It only reads the logs, so the measurements do not depend on it.

## The versions

| version | what changes | course link |
| --- | --- | --- |
| v0 | **Baseline.** The standard algorithm (Dao et al. 2022, Alg. 0): `S = QKᵀ` written to memory, row softmax in place, `O = PV`. One thread per output element for both products, one block per row for the softmax. | Ch. 3 |
| v1 | The two products use 16 × 16 shared-memory tiles. The softmax is unchanged. | Ch. 5 tiling |
| v2 | One fused kernel with an online softmax. S and P never reach global memory. One thread per query row, with q and o in registers; K and V tiles are staged in shared memory. | fusion (FlashAttention) |
| v3 | The fused kernel as 64-row blocks of 256 threads, each thread computing 4 × 4 register micro-tiles of S and O. | Ch. 6 coarsening |
| v4 | v3 with half-width key tiles, so two blocks fit per SM instead of one. | Ch. 4 occupancy |
| v5 | v2 with the `q·k` dot product split into 4 independent partial sums. | instruction-level parallelism |

Source layout:
- `src/main.cu`: driver, check, timing, occupancy, copy ceiling, multi-GPU.
- `src/unfused.cu`: v0 and v1.
- `src/fused.cu`: v2–v5.
- `src/reference.cpp`: CPU reference and input generator.
- `src/registry.cu`: the version list.

The injected-bug build is `make bug`: v3 and v4 without the rescale of the partial output.

## Repository layout

```
Makefile  README.md
src/       the program
slurm/     check.slurm, bench.slurm, mgpu.slurm, common.sh
scripts/   summarize.py (tables), plots.py (figures)
results/   raw logs per job (check_*, bench_*, mgpu_*), slurm-*.out, summary.md
report/    report.pdf, report.tex (IEEEtran main file), sections/*.tex (one file per section), fig_*.png
proposal/  the one-page proposal
```

## Contribution statement and AI disclosure

The contribution statement and the AI disclosure of each member are the two unnumbered sections at the end of the report. The
contribution statement must agree with the repository history.

