# Metal port step 4 Recorded Results — Rebuilt Cross-Platform Compact Kernel (`compact_kernel.py` + `_metal_compact.py`)

Archived paired AB/BA benchmarks, branch-isolated pytest logs, 3-way parity extracts, and NVIDIA CUDA PTX/register/spill audit data for **Metal port step 4** (Metal step 4).

## Rebuild Summary

`ezgillespz/compact_kernel.py`, `ezgillespz/thinning.py`, and `tests/test_backend.py` were reverted to `origin/main` and the shared compact kernel optimizations were rebuilt from scratch so that **CPU, Apple Metal, and NVIDIA CUDA all gain throughput with 100% SHA-256 bit-exact parity** (leaving `thinning.py` and `test_backend.py` untouched):

- **Preserved `origin/main` GPU/CPU memory layout:** Kept the interleaved `BX` array, species-indexed reverse-bitmap `ps_b`/`pw_m`, and 15-array workspace for CUDA and CPU (eliminating the `ru_ptr`/`B`/`X` indirection that caused the earlier CUDA slowdown).
- **Compile-time model-structure specialization** (`HASZ`, `HASGEN`, `HASGRP`, `HASOBS`, `HASPAIR`, `HASSH`, `NSW1`) across both CUDA and CPU.
- **Hardware CUDA intrinsics:** `cuda.popc` (`popc.b64`), `cuda.clz` (`clz.b64`), and `cuda.libdevice.umul64hi` (`mul.hi.u64`).
- **CUDA on-chip shared memory (`[k, tid]` bank-conflict-free):** Resident `P` (pair bitmap, `<= 8` words), `S1` (block sums, `<= 24` blocks within 16 KB budget), and `G` (small-`C <= 16` models such as `exmisa`), plus an `NB1` single-block fast path with exact exit flushes.
- **Shared algorithmic wins (CUDA + CPU):** Phase 1 → Phase 2 64-bit `chg_mask` filter with early `break`, `any_zero` Phase-4 guard, `op[c] != op[c + 1]` guard, cached `uc = Uc[leaf]`, register-cached `psum`, and Numba `_pack_into_nb`/`_unpack_nb`.
- **Direct MSL Metal engine (`_metal_compact.py`)** cleanly isolated under `if use_direct_metal:`.

## Hardware & Software Environments

- **Apple Silicon (Metal & CPU):** Apple M5 Pro (16 GPU cores, 15 CPU cores, Metal 4), `macOS-27.0.1-arm64`, Python 3.14.6, NumPy 2.4.6, Numba 0.68.0, pytest 9.1.1
- **CSB Cluster NVIDIA CUDA (Ampere):** NVIDIA RTX A4500 (CC 8.6, 56 SMs, 20 GB), Linux, Python 3.11.10, NumPy 2.4.6, Numba 0.68.1, numba-cuda 0.30.4
- **CSB Cluster NVIDIA CUDA (Turing):** NVIDIA GeForce RTX 2080 Ti (CC 7.5, 68 SMs, 11 GB), Linux, Python 3.11.10, NumPy 2.4.6, Numba 0.68.1, numba-cuda 0.30.4
- **CSB Cluster CPU:** Intel Xeon Gold 5218 (16 threads), Linux, Python 3.11.10, NumPy 2.4.6, Numba 0.68.1
- **Measured commits:** `origin/main` vs Metal step 4 (`fb137c6`)

## File Index

| File | Produced By | What It Contains |
|---|---|---|
| `bench_3platform_csb_cuda_2080ti.json` / `.txt` | Paired 64,000-walker, 3,000-event CUDA benchmark on CSB RTX 2080 Ti (23 variants across 9 evolved models) | **1.226× geomean** (`0.980×–2.416×`), `fceri_ji/u` **1.469×**, `exmisa/u` **2.416×**, 23/23 SHA-256 **EXACT**. |
| `bench_3platform_csb_cuda_a4500.json` / `.txt` | Paired AB/BA 64,000-walker, 3,000-event CUDA benchmark on CSB RTX A4500 (23 variants across 9 evolved models) | **1.157× geomean** (`0.996×–1.503×`), `fceri_ji/u` **1.330×**, `exmisa/u` **1.503×**, 23/23 SHA-256 **EXACT**. |
| `bench_3platform_m5_metal.json` / `.txt` | Paired AB/BA 16,384-walker, 3,000-event Metal benchmark on Apple M5 Pro (23 variants across 9 evolved models) | **1.727× geomean** (`1.244×–2.965×`), 23/23 wins, 23/23 SHA-256 **EXACT**. |
| `bench_3platform_csb_cpu.json` / `.txt` | Paired AB/BA 16,000-walker, 3,000-event CPU benchmark on CSB Intel Xeon (9 evolved models) | **1.174× geomean** (`1.014×–1.318×`), 9/9 wins, 9/9 SHA-256 **EXACT**. |
| `bench_3platform_m5_cpu.json` / `.txt` | Paired AB/BA 8,000-walker, 3,000-event CPU benchmark on Apple M5 Pro (9 evolved models) | **1.134× geomean** (`1.082×–1.184×`), 9/9 wins, 9/9 SHA-256 **EXACT**. |
| `cuda_ptx_regs_audit.json` / `.txt` | CUDA PTX & register audit (`origin/main` vs `fb137c6` across 21 kernels) | **0 `.local` spills**, hardware `mul.hi.u64` (`0→2`), `popc.b64` (`0→12`), `clz.b64` (`0→1`), fewer registers across all variants (`exmisa` `93→72`/`76→58`/`72→56`, `fceri_ji` `93→88`/`76→72`/`72→70`). |
| `pytest_cuda_rtx2080ti.txt` | CUDA pytest + RTX 2080 Ti benchmark job log (`58197310`) | **33/33 CUDA tests PASSED** (`test_backend.py` 8/8, `test_netobs.py` 3/3, `test_thinning.py -k compact` 7/7, `test_ptx.py -k "reader or compact"` 15/15). |
| `pytest_metal_04_m5pro.txt` | Local M5 Pro pytest log (`test_metal_compact.py`, `test_backend.py`, `test_netobs.py`, `test_thinning.py`) | **27 passed, 1 skipped** (CUDA-only), **0 failed**. |
| `parity_3way.json` / `.txt` | L3 3-way parity suite (`compact/*`) | **15/15 (100%) 3-way CPU == Metal == CUDA SHA-256 bit-exact parity**. |

## Summary of Paired 3-Platform Throughput Speedups (Metal step 4 vs `origin/main`, 3,000 events/walker)

| Model / Variant | CSB RTX 2080 Ti CUDA (64k) | CSB RTX A4500 CUDA (64k) | Apple M5 Pro Metal (16k) | CSB Xeon CPU (16k) | Apple M5 Pro CPU (8k) | SHA-256 Parity |
|---|---:|---:|---:|---:|---:|---|
| `exmisa/rows` | **1.931×** (`556 → 1073 M/s`) | **1.436×** (`861 → 1236 M/s`) | **1.327×** (`875 → 1161 M/s`) | — | — | **EXACT** |
| `exmisa/u` | **2.416×** (`460 → 1111 M/s`) | **1.503×** (`859 → 1290 M/s`) | **1.336×** (`874 → 1168 M/s`) | **1.220×** (`62.8 → 76.6 M/s`) | **1.184×** (`467 → 553 M/s`) | **EXACT** |
| `Motivating_example/rows` | **1.199×** (`89.3 → 107.0 M/s`) | **1.147×** (`143 → 164 M/s`) | **1.582×** (`224 → 354 M/s`) | — | — | **EXACT** |
| `Motivating_example/u` | **1.318×** (`81.2 → 107.0 M/s`) | **1.091×** (`139 → 151 M/s`) | **1.580×** (`223 → 353 M/s`) | **1.259×** (`37.6 → 47.4 M/s`) | **1.135×** (`187 → 212 M/s`) | **EXACT** |
| `Motivating_example/core+u` | **1.189×** (`89.6 → 106.6 M/s`) | **1.132×** (`151 → 172 M/s`) | **1.810×** (`215 → 388 M/s`) | — | — | **EXACT** |
| `egfr_net/rows` | **1.068×** (`66.6 → 71.2 M/s`) | **1.093×** (`102 → 112 M/s`) | **2.023×** (`152 → 307 M/s`) | — | — | **EXACT** |
| `egfr_net/u` | **1.011×** (`58.9 → 59.5 M/s`) | **1.011×** (`99.3 → 100.5 M/s`) | **2.020×** (`152 → 307 M/s`) | **1.318×** (`38.1 → 50.2 M/s`) | **1.150×** (`205 → 235 M/s`) | **EXACT** |
| `egfr_net/core+u` | **1.058×** (`104 → 110 M/s`) | **1.092×** (`175 → 191 M/s`) | **1.896×** (`219 → 414 M/s`) | — | — | **EXACT** |
| `fceri_ji/rows` | **1.365×** (`107 → 145 M/s`) | **1.298×** (`164 → 213 M/s`) | **1.432×** (`314 → 450 M/s`) | — | — | **EXACT** |
| `fceri_ji/u` | **1.469×** (`98.4 → 144.6 M/s`) | **1.330×** (`160 → 213 M/s`) | **1.437×** (`312 → 448 M/s`) | **1.211×** (`46.7 → 56.5 M/s`) | **1.131×** (`246 → 278 M/s`) | **EXACT** |
| `fceri_ji/core+u` | **1.355×** (`161 → 219 M/s`) | **1.323×** (`283 → 375 M/s`) | **1.736×** (`443 → 769 M/s`) | — | — | **EXACT** |
| `metapop_sir_100/rows` | **1.192×** (`143 → 171 M/s`) | **1.134×** (`235 → 267 M/s`) | **1.419×** (`377 → 535 M/s`) | — | — | **EXACT** |
| `metapop_sir_100/u` | **1.116×** (`133 → 148 M/s`) | **1.064×** (`224 → 239 M/s`) | **1.415×** (`379 → 536 M/s`) | **1.014×** (`65.5 → 66.5 M/s`) | **1.158×** (`353 → 409 M/s`) | **EXACT** |
| `metapop_sir_100/scan+u` | **1.081×** (`144 → 156 M/s`) | **1.115×** (`231 → 258 M/s`) | **1.273×** (`399 → 508 M/s`) | — | — | **EXACT** |
| `multisite_phos/rows` | **1.093×** (`56.4 → 61.7 M/s`) | **1.032×** (`88.1 → 90.9 M/s`) | **2.953×** (`115 → 339 M/s`) | — | — | **EXACT** |
| `multisite_phos/u` | **1.011×** (`54.1 → 54.7 M/s`) | **1.022×** (`82.9 → 84.7 M/s`) | **2.965×** (`115 → 341 M/s`) | **1.045×** (`31.3 → 32.7 M/s`) | **1.144×** (`147 → 168 M/s`) | **EXACT** |
| `multisite_phos/scan+u` | **1.009×** (`58.2 → 58.7 M/s`) | **0.998×** (`85.2 → 85.1 M/s`) | **2.747×** (`127 → 349 M/s`) | — | — | **EXACT** |
| `rules:egfr:1/rows` | **1.046×** (`64.4 → 67.4 M/s`) | **1.075×** (`95.2 → 102.4 M/s`) | **2.196×** (`123 → 270 M/s`) | — | — | **EXACT** |
| `rules:egfr:1/u` | **0.980×** (`55.1 → 54.0 M/s`) | **0.996×** (`90.7 → 90.4 M/s`) | **2.198×** (`123 → 270 M/s`) | **1.218×** (`35.1 → 42.8 M/s`) | **1.125×** (`198 → 223 M/s`) | **EXACT** |
| `fceri_ji_fn/rows` | **1.292×** (`87.3 → 112.8 M/s`) | **1.274×** (`134 → 171 M/s`) | **1.244×** (`184 → 229 M/s`) | — | — | **EXACT** |
| `fceri_ji_fn/u` | **1.323×** (`85.3 → 112.9 M/s`) | **1.312×** (`131 → 172 M/s`) | **1.259×** (`182 → 230 M/s`) | **1.084×** (`20.5 → 22.2 M/s`) | **1.082×** (`141 → 153 M/s`) | **EXACT** |
| `fceri_gamma/rows` | **1.225×** (`79.5 → 97.4 M/s`) | **1.177×** (`120 → 141 M/s`) | **1.667×** (`245 → 409 M/s`) | — | — | **EXACT** |
| `fceri_gamma/u` | **1.167×** (`75.6 → 88.3 M/s`) | **1.136×** (`118 → 134 M/s`) | **1.674×** (`244 → 408 M/s`) | **1.230×** (`39.6 → 48.7 M/s`) | **1.100×** (`202 → 222 M/s`) | **EXACT** |
| **Geomean** | **1.226×** | **1.157×** | **1.727×** | **1.174×** | **1.134×** | **100% EXACT** |

## Reproduction Commands

```bash
# Apple Silicon (Metal + CPU)
.venv/bin/pytest -v -rs tests/test_metal_compact.py tests/test_backend.py \
    tests/test_netobs.py tests/test_thinning.py \
    -k "not slow and (metal_compact or backend or netobs or compact)"

# NVIDIA CUDA
pytest -v tests/test_backend.py tests/test_netobs.py
pytest -v tests/test_thinning.py -k compact
pytest -v tests/test_ptx.py -k "reader or compact"
```
