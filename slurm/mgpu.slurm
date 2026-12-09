#!/bin/bash
# Optional stretch: the heads split across 1 and 2 L4 GPUs on one node (strong scaling).
# Submit from the repository root:   sbatch slurm/mgpu.slurm
#SBATCH --job-name=p5_mgpu
#SBATCH --account=eel4930
#SBATCH --qos=eel4930
#SBATCH --partition=hpg-turin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l4:2
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=results/slurm-mgpu-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
OUT="results/mgpu_${SLURM_JOB_ID}"
source slurm/common.sh attn
# Timing size (16 heads: 8 + 8), an uneven split (15 heads: 8 + 7), and a larger problem.
"$ATTN" --batch 2 --heads 8 --seq 4096 --dim 64 --versions v2,v6 --gpus 2 --reps 20 --warmup 3 > "$OUT/mgpu_B2_H8_N4096.txt" 2>&1
"$ATTN" --batch 1 --heads 15 --seq 2048 --dim 64 --versions v5 --gpus 2 --reps 20 --warmup 3 > "$OUT/mgpu_B1_H15_N2048.txt" 2>&1
"$ATTN" --batch 2 --heads 16 --seq 8192 --dim 64 --versions v5 --gpus 2 --reps 10 --warmup 2 --no-check > "$OUT/mgpu_B2_H16_N8192.txt" 2>&1
grep -hE "^(MGPU|MGPU_RESULT|DONE)" "$OUT"/mgpu_*.txt
echo "JOB DONE $(date +%T)"
