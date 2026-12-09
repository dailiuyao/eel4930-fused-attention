#!/bin/bash
# Performance: occupancy, copy ceiling, 3 rounds of every version at the timing size (with
# GPU clock/power sampling), end-to-end timing, a sequence-length sweep, d = 128, and Nsight
# Compute profiles. Submit from the repository root:   sbatch slurm/bench.slurm
#SBATCH --job-name=p5_bench
#SBATCH --account=eel4930
#SBATCH --qos=eel4930
#SBATCH --partition=hpg-turin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=48G
#SBATCH --time=01:15:00
#SBATCH --output=results/slurm-bench-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
OUT="results/bench_${SLURM_JOB_ID}"
source slurm/common.sh attn
mkdir -p "$OUT"/{main,sweep,ncu}
MAIN=(--batch 2 --heads 8 --seq 4096 --dim 64)

"$ATTN" --info --dim 64 --seq 64 --versions v5 --reps 1 --no-check > "$OUT/occupancy_d64.txt" 2>&1
"$ATTN" --info --dim 128 --seq 64 --versions v5 --reps 1 --no-check > "$OUT/occupancy_d128.txt" 2>&1
"$ATTN" --copybw --reps 20 --seq 64 --versions v5 --no-check > "$OUT/copy_ceiling.txt" 2>&1
echo "copy ceiling: $(grep ^COPY "$OUT/copy_ceiling.txt")"

# Timing size: 3 rounds, all versions each round. Round 1 also checks every version.
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,clocks.sm,clocks.mem,power.draw,temperature.gpu \
           --format=csv,noheader,nounits -lms 100 > "$OUT/main/gpu_samples.csv" 2>&1 &
SMI=$!
for r in 1 2 3; do
  chk=(); [[ $r == 1 ]] || chk=(--no-check)
  "$ATTN" "${MAIN[@]}" --seed 1 --reps 20 --warmup 3 "${chk[@]}" > "$OUT/main/round$r.txt" 2>&1
  echo "round $r: $(grep ^TIME "$OUT/main/round$r.txt" | awk '{print $2, $3}' | tr '\n' ' ')"
done
kill $SMI 2>/dev/null; wait $SMI 2>/dev/null

# End-to-end (pinned host buffers, copies included) against the CPU reference.
for v in v2 v6; do
  "$ATTN" "${MAIN[@]}" --versions "$v" --e2e "$v" --reps 20 --warmup 3 > "$OUT/main/e2e_$v.txt" 2>&1
  echo "e2e: $(grep ^E2E "$OUT/main/e2e_$v.txt")"
done

# Sequence-length sweep and d = 128.
for N in 512 1024 2048 4096 8192; do
  "$ATTN" --batch 2 --heads 8 --seq "$N" --dim 64 --reps 10 --warmup 2 --no-check > "$OUT/sweep/N${N}_d64.txt" 2>&1
  echo "sweep N=$N d=64: $(grep -E '^(TIME|SKIP)' "$OUT/sweep/N${N}_d64.txt" | awk '{print $2, $3}' | tr '\n' ' ')"
done
"$ATTN" --batch 2 --heads 8 --seq 4096 --dim 128 --reps 10 --warmup 2 --no-check > "$OUT/sweep/N4096_d128.txt" 2>&1
echo "d=128: $(grep ^TIME "$OUT/sweep/N4096_d128.txt" | awk '{print $2, $3}' | tr '\n' ' ')"

# Nsight Compute: the first launches of each version (the unfused versions have 3 kernels).
METRICS=dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,l1tex__t_bytes.sum,smsp__inst_executed_op_shared_ld.sum,smsp__inst_executed_pipe_fma.sum,sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,smsp__issue_active.avg.pct_of_peak_sustained_active,smsp__average_warps_issue_stalled_wait_per_issue_active.ratio,smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio,smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum
for v in v0 v1 v2 v3 v4 v5 v6; do
  n=1; [[ $v == v0 || $v == v1 ]] && n=3
  ncu --launch-count $n --section SpeedOfLight --section Occupancy --section LaunchStats \
      --metrics "$METRICS" "$ATTN" --batch 1 --heads 8 --seq 2048 --dim 64 --versions $v \
      --reps 1 --warmup 0 --no-check > "$OUT/ncu/$v.txt" 2>&1
  echo "ncu $v: exit $?"
done
echo "JOB DONE $(date +%T)"
