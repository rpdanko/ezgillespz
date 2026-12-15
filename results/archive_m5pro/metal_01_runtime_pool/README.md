# Metal port step 1 Recorded Results — Metal Foundation: Runtime MTLBuffer Pool, Dispatch Batching, Soft-FP64 Compiler & Thinning (1/9)

Archived raw performance benchmarks, Metal API Validation logs, branch-isolated pytest logs, and the full 9-step series 3-way parity + NVIDIA CUDA RTX 2080 Ti verification artifacts for **Metal port step 1** (Metal step 1 → `main`).

## Hardware & Software Environments

- **Apple Silicon (Metal & CPU):** Apple M5 Pro (16 GPU cores, Metal 4), `macOS-27.0.1-arm64`, Python 3.14.6, NumPy 2.4.6, Numba 0.68.0, pytest 9.1.1
- **NVIDIA CUDA Verification Cluster:** NVIDIA GeForce RTX 2080 Ti (CC 7.5, 68 SMs, 11 GiB), Linux, Python 3.11.10, NumPy 2.4.6, Numba 0.68.1, numba-cuda 0.30.4, pytest 9.2.0
- **Measured commits:** `main` (`d4dc306`) vs Metal step 1 (`9251742`); full series L3 verification at `643a6b9` (byte-identical engine sources across steps 1-9)

## File Index

| File | Produced By | What It Contains & What It Means |
|---|---|---|
| `bench_pool_and_rss.json` / `.txt` | Paired AB/BA `reuse_workspace=False` benchmark (`main` vs Metal step 1) + 500-cycle RSS/pool-stats loop | Measures end-to-end wall-time speedup from the bounded LRU `MTLBuffer` pool across 5 models/kernels (`fceri_gamma/compact`, `fceri_ji/RC`, `egfr_net/RC`, `fceri_ji/compact`, `erk_activation/species`) with SHA-256 parity checks, plus 500-cycle pool hit rate (`7500/7500 = 100%`) and `release_pool()` zero-leak check. |
| `mtl_debug_layer_validation.txt` | `METAL_DEVICE_WRAPPER_TYPE=1 MTL_DEBUG_LAYER=1 pytest -v -rs tests/test_metal_L3_rt.py tests/test_metal_runtime_pool.py` | Full verbose pytest log under Apple's Metal API Validation & Debug Layer (**21 passed, 0 failed**, exit code 0), covering `n = 0` zero-count dispatch guards, read-only/strided memoryviews, LRU pool eviction, thread safety, and Soft-FP64 rounding. |
| `pytest_metal_01_m5pro.txt` | `pytest -v -rs tests/test_metal_L3_rt.py tests/test_metal_runtime_pool.py tests/test_thinning.py tests/test_backend.py tests/test_metal_runtime_info.py tests/test_metal_scalar_abi.py tests/test_clock.py tests/test_gpu.py -k "not we_max_launch_events"` | Branch-isolated local pytest output on Apple M5 Pro (**98 passed, 12 skipped** [CUDA-only / later steps], **3 deselected, 0 failed**), including `test_thinning.py` Metal parity. |
| `fp_L3_cpu.json`, `fp_L3_metal.json`, `fp_L3_cuda.json` | 85-case 3-way SHA-256 fingerprint harness (`ezg_L3_parity.py`) | Raw SHA-256 digests (`X_sha` / `N_sha` / `SID_sha` / `CNT_sha`, `events_sha`, `max_total_sha`, `flag`, `events_sum`) across all 85 cases covering every engine in the 9-step series on CPU, Apple M5 Pro Metal, and NVIDIA RTX 2080 Ti CUDA. |
| `parity_3way_summary.txt` | Cross-comparison of the three `fp_L3_*.json` files | Human-readable table confirming **85/85 (100%) 3-way CPU == Metal == CUDA SHA-256 bit-exact parity (0 mismatches)**. |
| `cuda_rtx2080ti_regs_audit.json` / `cuda_rtx2080ti_audit_parity.out` | Slurm job `58112990` on RTX 2080 Ti (`g004`) | Register & local-memory spill audit across all 46 compiled CUDA kernels (0-byte spill delta vs `main`) plus the raw log of all 85 CUDA parity runs (0 errors). |
| `cuda_rtx2080ti_pytest_part1a.out`, `part1b.out`, `part2.out`, `part3.out` | Slurm jobs `58112987`, `58114087`, `58112988`, `58112989` on RTX 2080 Ti | Complete NVIDIA CUDA regression logs across the full test suite: **250+ CUDA tests passed** (incl. 29/29 `test_gpu.py`, 160 passed in Part 2 incl. 42/42 `test_ptx.py`, 46 passed in Part 3A incl. 23/23 `test_gstore.py`, and `test_gpu_we_max_launch_events[compact]`). |

## Summary of Fresh M5 Pro Pool Results (`main` `d4dc306` vs Metal step 1 `9251742`, `reuse_workspace=False`, `n=4096`)

| Model / Kernel | `main` Median (ms) | Metal step 1 Pool Median (ms) | Speedup | Bit-Exact Parity |
|---|---:|---:|---:|---|
| `fceri_gamma/compact` | 226.64 | 149.32 | **1.52×** | **EXACT** |
| `fceri_ji/reaction-centred` | 45.93 | 35.47 | **1.29×** | **EXACT** |
| `egfr_net/reaction-centred` | 17.84 | 10.58 | **1.69×** | **EXACT** |
| `fceri_ji/compact` | 19.96 | 15.92 | **1.25×** | **EXACT** |
| `erk_activation/species-centred` | 5.48 | 4.27 | **1.29×** | **EXACT** |

- **500-Cycle Pool Stability (`erk_activation/compact`, `n=2048`, `reuse_workspace=False`):** `7,500` pool hits / `0` misses (**100.00% hit rate** after 10 warm-up cycles), `2.88 MiB` peak RSS delta over 500 segments, `0 B` pooled bytes remaining after `_metal.release_pool()`. (Larger ensembles such as `fceri_gamma` at higher walker counts see up to 4.27× wall-time speedup as OS page-fault overhead dominates buffer creation.)

## Reproduction Commands

```bash
# Metal API Validation & Debug Layer check
METAL_DEVICE_WRAPPER_TYPE=1 MTL_DEBUG_LAYER=1 \
    .venv/bin/pytest -v -rs tests/test_metal_L3_rt.py tests/test_metal_runtime_pool.py

# Branch-isolated Metal + thinning suite
.venv/bin/pytest -v -rs tests/test_metal_L3_rt.py tests/test_metal_runtime_pool.py \
    tests/test_thinning.py tests/test_backend.py tests/test_metal_runtime_info.py \
    tests/test_metal_scalar_abi.py tests/test_clock.py tests/test_gpu.py \
    -k "not we_max_launch_events"
```
