#!/bin/bash
# Purdue Anvil, GPU partition: NVIDIA A100 40 GB (4 per node, 2x AMD EPYC 7763, 128 cores, 512 GB).
# Charged per GPU-hour (1 SU = one A100 using up to ~120 GB of host memory); cores are not charged.
# Per GPU: 32 cores and a quarter of the memory. Limits: 48 h; gpu-debug partition: 30 min, 2 GPUs.
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=110G
#SBATCH --output=results/hpc/slurm-%x-%j.out
export HPC_SITE=anvil HPC_GPU=a100 HPC_TAG=anvil_a100 HPC_CREDITS_PER_GPU_HOUR=67.31

# Submit with hpc/submit.sh (adds -A, the time limit and the suite); by hand, from the repository folder:
#   sbatch -A <account> --time 03:00:00 hpc/slurm/anvil_gpu.sbatch A 1
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository folder}" || exit 2
source hpc/env.sh
echo "job $SLURM_JOB_ID on $(hostname) ($HPC_TAG), suite $*"
exec bash hpc/run_suite.sh "$@"
