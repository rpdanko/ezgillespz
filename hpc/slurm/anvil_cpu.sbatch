#!/bin/bash
# Purdue Anvil, CPU partition wholenode: 2x AMD EPYC 7763, 128 cores, 256 GB; the whole node is charged
# (128 core-hours per hour, 1 ACCESS credit per core-hour). Suite F only. Limit 96 h.
#SBATCH --partition=wholenode
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --output=results/hpc/slurm-%x-%j.out
export HPC_SITE=anvil HPC_GPU=none HPC_TAG=anvil_cpu HPC_CREDITS_PER_CORE_HOUR=1.0

# Submit with hpc/submit.sh (adds -A, the time limit and the suite); by hand, from the repository folder:
#   sbatch -A <account> --time 03:00:00 hpc/slurm/anvil_cpu.sbatch A 1
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository folder}" || exit 2
source hpc/env.sh
echo "job $SLURM_JOB_ID on $(hostname) ($HPC_TAG), suite $*"
exec bash hpc/run_suite.sh "$@"
