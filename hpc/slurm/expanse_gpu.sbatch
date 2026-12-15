#!/bin/bash
# SDSC Expanse, partition gpu-shared: NVIDIA V100 SXM2 32 GB (4 per node, 2x Xeon Gold 6248, 40 cores, 384 GB).
# One GPU SU = 1 GPU with fewer than 10 cores and 92 GB; the default is 1 core and 1 GB, so both are set here.
# Limit 48 h; gpu-debug: 30 min. If the store is on /expanse/lustre, uncomment the constraint (jobs fail otherwise).
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=92G
#SBATCH --no-requeue
##SBATCH --constraint="lustre"
#SBATCH --output=results/hpc/slurm-%x-%j.out
export HPC_SITE=expanse HPC_GPU=v100 HPC_TAG=expanse_v100 HPC_CREDITS_PER_GPU_HOUR=53.85
module purge >/dev/null 2>&1; module load gpu >/dev/null 2>&1 || true     # Expanse: the GPU node software stack

# Submit with hpc/submit.sh (adds -A, the time limit and the suite); by hand, from the repository folder:
#   sbatch -A <account> --time 03:00:00 hpc/slurm/expanse_gpu.sbatch A 1
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository folder}" || exit 2
source hpc/env.sh
echo "job $SLURM_JOB_ID on $(hostname) ($HPC_TAG), suite $*"
exec bash hpc/run_suite.sh "$@"
