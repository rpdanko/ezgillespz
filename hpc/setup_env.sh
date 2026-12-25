#!/bin/bash
# Build the Python environment for ezgillespz on one system. Run once per system, on a LOGIN node (login nodes have
# internet; compute nodes may not), from the repository folder:
#
#   bash hpc/setup_env.sh --site anvil            # Anvil (GPU, AI and CPU partitions share one environment)
#   bash hpc/setup_env.sh --site deltaai          # DeltaAI: aarch64, built separately
#   bash hpc/setup_env.sh --site expanse
#   options:  --extras westpa,nfsim,rebop          WESTPA (suite F), NFsim's own program (tools_bench), rebop
#             --rbe-wheel PATH                     the Rust rule engine's wheel (network-free engine; CI artifact)
#             --rebuild                            delete and rebuild the environment
#
# It installs uv into the store if needed, Python 3.13 through uv (no module needed), and the versions every
# recorded result used (requirements.txt): numpy 2.4, numba 0.68, numba-cuda[cu12] 0.30 (which brings the CUDA 12
# compiler and runtime from pip; the system's NVIDIA driver is all that is used from the node), bngsim 0.16, pytest.
# bngsim has no wheel for aarch64: on DeltaAI it is built from source if a compiler is available, otherwise skipped
# (DeltaAI then runs the GPU suites only; CPU references come from the x86 systems).
set -euo pipefail

EXTRAS=""; RBE_WHEEL=""; REBUILD=0
while [ $# -gt 0 ]; do
    case "$1" in
        --site) export HPC_SITE="$2"; shift 2 ;;
        --extras) EXTRAS="$2"; shift 2 ;;
        --rbe-wheel) RBE_WHEEL="$2"; shift 2 ;;
        --rebuild) REBUILD=1; shift ;;
        -h|--help) sed -n 2,18p "$0"; exit 0 ;;
        *) echo "unknown option $1"; exit 2 ;;
    esac
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export EZG_ROOT="$(dirname "$HERE")"
# shellcheck source=/dev/null
. "$HERE/env.sh"
deactivate 2>/dev/null || true

echo "site     $HPC_SITE ($EZG_ARCH)"
echo "repo     $EZG_ROOT"
echo "store    $EZG_STORE"
echo "venv     $EZG_VENV"

if ! command -v uv >/dev/null 2>&1; then
    echo "-- installing uv into $EZG_STORE/bin"
    mkdir -p "$EZG_STORE/bin"
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$EZG_STORE/bin" UV_NO_MODIFY_PATH=1 sh
    else
        python3 -m pip install --target "$EZG_STORE/uvpkg" uv && ln -sf "$EZG_STORE/uvpkg/bin/uv" "$EZG_STORE/bin/uv"
    fi
fi
uv --version

if [ "$REBUILD" = 1 ] && [ -d "$EZG_VENV" ]; then
    echo "-- removing $EZG_VENV"; rm -rf "$EZG_VENV"
fi
if [ ! -x "$EZG_VENV/bin/python" ]; then
    echo "-- Python 3.13 and the environment"
    uv python install 3.13
    uv venv --python 3.13 "$EZG_VENV"
fi
# shellcheck source=/dev/null
. "$EZG_VENV/bin/activate"

echo "-- core packages (the versions of every recorded result)"
uv pip install "numpy==2.4.*" "numba==0.68.*" "numba-cuda[cu12]==0.30.*" pytest scipy h5py

echo "-- bngsim (CPU reference simulator)"
if ! uv pip install "bngsim==0.16.*"; then
    echo "!! bngsim could not be installed here ($EZG_ARCH). Benchmarks that need it will run without it or skip it."
fi

echo "-- ezgillespz itself (editable, so the scripts and the package are the same checkout)"
uv pip install --no-deps -e "$EZG_ROOT"

IFS=',' read -ra XS <<< "$EXTRAS"
for x in "${XS[@]:-}"; do
    case "$x" in
        westpa) uv pip install westpa ;;
        nfsim)  uv pip install --no-deps bionetgen ;;           # NFsim's own program, as tools_bench uses it
        rebop)  uv pip install rebop ;;
        "") ;;
        *) echo "!! unknown extra $x" ;;
    esac
done
if [ -n "$RBE_WHEEL" ]; then
    uv pip install "$RBE_WHEEL" "antlr4-python3-runtime==4.13.2"
fi

echo "-- check"
python - <<'PY'
import importlib
for m in ("numpy", "numba", "numba_cuda", "bngsim", "ezgillespz", "westpa", "rbe"):
    try:
        v = getattr(importlib.import_module(m), "__version__", "ok")
    except Exception as e:
        v = "not installed (%s)" % type(e).__name__
    print("  %-11s %s" % (m, v))
PY
python "$EZG_ROOT/benchmarks/env_report.py" --no-gpu --out "$EZG_STORE/env_login_$EZG_ARCH.json" >/dev/null
echo
echo "Environment ready. The GPU is checked by the first job (suite A): no GPU on a login node."
echo "Next:  hpc/submit.sh <anvil_gpu|anvil_ai|deltaai|expanse_gpu|anvil_cpu> A"
