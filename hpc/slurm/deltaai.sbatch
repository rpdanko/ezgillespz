#!/bin/bash
# NCSA DeltaAI, partition ghx4: NVIDIA GH200 (H100 96 GB + 72-core Grace, aarch64), 4 per node.
# Charged in GH200-hours by whichever is largest: GPUs, cores / 72, or memory / 110 GB. One GPU with 72 cores and
# up to 110 GB is one GH200-hour; asking for more memory or cores is billed as more GPUs.
# Limit 48 h; ghx4-interactive (2 h) is charged double. The environment must be the aarch64 one (setup_env.sh there).
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH --gpu-bind=closest
#SBATCH --output=results/hpc/slurm-%x-%j.out
export HPC_SITE=deltaai HPC_GPU=gh200 HPC_TAG=deltaai_gh200 HPC_CREDITS_PER_GPU_HOUR=133.34

# Submit with hpc/submit.sh (adds -A, the time limit and the suite); by hand, from the repository folder:
#   sbatch -A <account> --time 03:00:00 hpc/slurm/deltaai.sbatch A 1
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository folder}" || exit 2
source hpc/env.sh
echo "job $SLURM_JOB_ID on $(hostname) ($HPC_TAG), suite $*"
exec bash hpc/run_suite.sh "$@"
