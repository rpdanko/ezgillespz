#!/bin/bash
# Purdue Anvil AI, partition "ai": NVIDIA H100 SXM 80 GB (4 per node, 2x Xeon Platinum 8468, 96 cores, 1 TB).
# Allocated in H100 GPU-hours. Per GPU: 24 cores and a quarter of the memory. Limit 48 h; no AI debug partition.
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=240G
#SBATCH --output=results/hpc/slurm-%x-%j.out
export HPC_SITE=anvil HPC_GPU=h100 HPC_TAG=anvil_h100 HPC_CREDITS_PER_GPU_HOUR=134.61

# Submit with hpc/submit.sh (adds -A, the time limit and the suite); by hand, from the repository folder:
#   sbatch -A <account> --time 03:00:00 hpc/slurm/anvil_ai.sbatch A 1
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository folder}" || exit 2
source hpc/env.sh
echo "job $SLURM_JOB_ID on $(hostname) ($HPC_TAG), suite $*"
exec bash hpc/run_suite.sh "$@"
