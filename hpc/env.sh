# Sourced (not run) by hpc/setup_env.sh, hpc/run_suite.sh and the job scripts:  source hpc/env.sh
# Sets EZG_ROOT (this repository), EZG_STORE (environment and kernel cache), EZG_VENV, the Numba cache and thread
# count, and activates the environment if it exists. Works on a login node and inside a job.

if [ -z "${EZG_ROOT:-}" ]; then
    if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "$SLURM_SUBMIT_DIR/hpc/env.sh" ]; then
        EZG_ROOT="$SLURM_SUBMIT_DIR"                     # inside a job the script itself runs from Slurm's spool
    else
        EZG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    fi
fi
export EZG_ROOT

# which system this is, unless the job script said so
if [ -z "${HPC_SITE:-}" ]; then
    case "$(hostname -f 2>/dev/null || hostname)" in
        *anvil*)   HPC_SITE=anvil ;;
        *delta*|gh-*|dtai*) HPC_SITE=deltaai ;;
        *expanse*|exp-*)  HPC_SITE=expanse ;;
        *)         HPC_SITE=other ;;
    esac
fi
export HPC_SITE

[ -f "$EZG_ROOT/hpc/sites.env" ] && . "$EZG_ROOT/hpc/sites.env"

if [ -z "${EZG_STORE:-}" ]; then
    case "$HPC_SITE" in
        anvil*)   EZG_STORE="$ANVIL_STORE" ;;
        deltaai)  EZG_STORE="$DELTAAI_STORE" ;;
        expanse)  EZG_STORE="$EXPANSE_STORE" ;;
        *)        EZG_STORE="$OTHER_STORE" ;;
    esac
fi
export EZG_STORE
mkdir -p "$EZG_STORE" 2>/dev/null

EZG_ARCH="$(uname -m)"                                   # x86_64 or aarch64 (DeltaAI): separate environments
export EZG_ARCH
export EZG_VENV="${EZG_VENV:-$EZG_STORE/venv-py313-$EZG_ARCH}"
export UV_CACHE_DIR="$EZG_STORE/uv-cache"
export UV_PYTHON_INSTALL_DIR="$EZG_STORE/python"
export PATH="$EZG_STORE/bin:$PATH"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$EZG_STORE/numba-cache/${HPC_TAG:-$HPC_SITE}-$EZG_ARCH}"
export NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS=0
export PYTHONNOUSERSITE=1                                # DeltaAI sets this too: no ~/.local packages leaking in
export HPC_MAX_LAUNCH_SECONDS

# Numba's thread pool defaults to every core of the node, not the cores Slurm gave the job: on a shared GPU node
# that oversubscribes. Use what this process may actually run on.
if [ -z "${NUMBA_NUM_THREADS:-}" ]; then
    NUMBA_NUM_THREADS="$(nproc 2>/dev/null || echo 1)"
fi
export NUMBA_NUM_THREADS
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

if [ -f "$EZG_VENV/bin/activate" ]; then
    . "$EZG_VENV/bin/activate"
fi
