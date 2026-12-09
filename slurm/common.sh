# slurm/common.sh - sourced by every job: modules, environment record, private build.
# Each job builds in its own node-local directory, so jobs can run at the same time and no
# binary is written into the repository.
module purge
module load cuda/13.2.1 gcc/14.2.0
mkdir -p "$OUT"
{
  echo "job ${SLURM_JOB_ID} on $(hostname), $(date)"
  echo "partition ${SLURM_JOB_PARTITION}, account ${SLURM_JOB_ACCOUNT}, cpus/task ${SLURM_CPUS_PER_TASK}"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
  module list 2>&1
  nvcc --version | tail -2
  nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,memory.total,power.limit,clocks.max.sm,clocks.max.mem --format=csv
  nvidia-smi topo -m
} > "$OUT/environment.txt" 2>&1
BUILD=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/p5.XXXXXX")
trap 'rm -rf "$BUILD"' EXIT
cp -r Makefile src "$BUILD"/
sha256sum Makefile src/* slurm/* scripts/* > "$OUT/sources.sha256" 2>/dev/null
make -C "$BUILD" "$@" > "$OUT/build.txt" 2>&1 || { echo "BUILD FAILED"; cat "$OUT/build.txt"; exit 1; }
ATTN="$BUILD/attn"
