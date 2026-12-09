#!/bin/bash
# Correctness: every version on 7 shapes x 2 seeds against the CPU FP64 reference,
# compute-sanitizer on ragged sizes, and the injected-bug experiment.
# Submit from the repository root:   sbatch slurm/check.slurm
#SBATCH --job-name=p5_check
#SBATCH --account=eel4930
#SBATCH --qos=eel4930
#SBATCH --partition=hpg-turin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=results/slurm-check-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
OUT="results/check_${SLURM_JOB_ID}"
source slurm/common.sh attn attn_bug
mkdir -p "$OUT"/{matrix,sanitizer,bug}

# (B H N d): one key tile, N = 1, tiny odd N with d = 32, ragged N with d = 40, ragged N,
# prime N with d = 128, and the timing size.
shapes=("1 2 64 64" "1 1 1 64" "1 3 17 32" "1 4 777 40" "2 3 1000 64" "1 2 1531 128" "2 8 4096 64")
for sh in "${shapes[@]}"; do
  read -r B H N D <<< "$sh"
  for seed in 1 2; do
    f="$OUT/matrix/B${B}_H${H}_N${N}_d${D}_seed${seed}.txt"
    "$ATTN" --batch "$B" --heads "$H" --seq "$N" --dim "$D" --seed "$seed" --reps 1 --warmup 0 > "$f" 2>&1
    echo "check B=$B H=$H N=$N d=$D seed=$seed: $(grep -c 'check=PASS' "$f") PASS, $(grep -c 'check=FAIL' "$f") FAIL"
  done
done

# compute-sanitizer: 0 errors expected. Ragged sizes so that every boundary guard is exercised.
san() {  # san TOOL NAME ARGS...
  local tool=$1 name=$2; shift 2
  compute-sanitizer --tool "$tool" --error-exitcode 9 "$ATTN" "$@" --reps 1 --warmup 0 \
    > "$OUT/sanitizer/${tool}_${name}.txt" 2>&1
  echo "sanitizer $tool $name: exit $? | $(grep -E 'ERROR SUMMARY|RACECHECK SUMMARY' "$OUT/sanitizer/${tool}_${name}.txt" | tr '\n' ' ')"
}
san memcheck  N777_d40  --batch 1 --heads 2 --seq 777 --dim 40
san memcheck  N333_d100 --batch 1 --heads 2 --seq 333 --dim 100
san initcheck N777_d40  --batch 1 --heads 2 --seq 777 --dim 40
san racecheck N200_d40  --batch 1 --heads 1 --seq 200 --dim 40 --versions v1,v2,v3,v4,v5,v6
san synccheck N200_d40  --batch 1 --heads 1 --seq 200 --dim 40 --versions v1,v2,v3,v4,v5,v6
san racecheck N150_d100 --batch 1 --heads 1 --seq 150 --dim 100 --versions v6

# Injected bug (built with -DINJECT_BUG): v3 and v4 do not rescale the partial output when the
# running maximum grows. With several key tiles the check must fail; with a single key tile
# there is nothing to rescale, so the same bug passes - which is why the shape list has both.
"$BUILD/attn_bug" --batch 2 --heads 3 --seq 1000 --dim 64 --versions v3,v4 --reps 1 --warmup 0 \
  > "$OUT/bug/bug_N1000_multi_tile.txt" 2>&1
echo "bug N=1000 (16 key tiles): $(grep -E '^RESULT' "$OUT/bug/bug_N1000_multi_tile.txt" | awk '{print $2, $3, $NF}' | tr '\n' ' ')"
"$BUILD/attn_bug" --batch 1 --heads 2 --seq 64 --dim 64 --versions v3,v4 --reps 1 --warmup 0 \
  > "$OUT/bug/bug_N64_single_tile.txt" 2>&1
echo "bug N=64 (1 key tile): $(grep -E '^RESULT' "$OUT/bug/bug_N64_single_tile.txt" | awk '{print $2, $3, $NF}' | tr '\n' ' ')"
echo "JOB DONE $(date +%T)"
