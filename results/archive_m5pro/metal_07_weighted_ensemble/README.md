# Metal port step 7 Recorded Results — Zero-Copy `WeightedEnsemble` (`MetalEnsemble`/`MetalSlotEnsemble`), Radix/Merge Sort & Voronoi Fast Path (7/9)

Archived raw paired AB/BA benchmarks, branch-isolated pytest logs, and 3-way parity extracts for **Metal port step 7** (built on Metal step 1).

## Hardware & Software Environments

- **Apple Silicon (Metal & CPU):** Apple M5 Pro (16 GPU cores, Metal 4), `macOS-27.0.1-arm64`, Python 3.14.6, NumPy 2.4.6, Numba 0.68.0, pytest 9.1.1
- **NVIDIA CUDA Verification Cluster:** NVIDIA GeForce RTX 2080 Ti (CC 7.5, 68 SMs), Linux, Python 3.11.10, NumPy 2.4.6, Numba 0.68.1, numba-cuda 0.30.4
- **Measured commits:** `main` (`d4dc306`) vs Metal step 7 (`2a73a19`)

## File Index

| File | Produced By | What It Contains & What It Means |
|---|---|---|
| `bench_weighted_ensemble.json` / `.txt` | Paired AB/BA benchmark (`main` vs standalone Metal step 7) + `zero_copy=True == zero_copy=False` verification | Raw per-repeat wall times (ms), speedups (**1.13×–2.23×** standalone on Metal step 1 without the direct-MSL engine steps 2-5; up to **3.03×** when combined with `run_metal_inplace` / `run_metal_slots_inplace`), and SHA-256 bit-exactness between `zero_copy=True` and `zero_copy=False` across all 6 configurations. |
| `pytest_metal_07_m5pro.txt` | `pytest -v -rs tests/test_metal_we.py tests/test_weighted_ensemble.py` | Branch-isolated local pytest output on Apple M5 Pro (**15 passed, 1 skipped** [`westpa` not installed], **0 failed**), verifying counting/radix/merge sort stability & `INT64_MAX` UB guards, extreme-weight resampling, CPU == Metal parity, and `zero_copy=True == zero_copy=False` across `RectBins` & `AdaptiveVoronoiBins`. |
| `parity_3way.json` / `.txt` | Slice of 85-case L3 3-way parity suite (`we/*`) | **9/9 (100%) 3-way CPU == Metal == CUDA SHA-256 bit-exact parity** across `RectBins` and `AdaptiveVoronoiBins` on all 5 engines (0 mismatches). |

## Summary of Fresh Paired AB/BA Benchmarks (Standalone Metal step 7 vs `main`, Apple M5 Pro)

| Model / Engine / Bins | `main` (ms) | Metal step 7 (ms) | Speedup (WE layer alone) | `zero_copy=True == False` |
|---|---:|---:|---:|---|
| `schlogl/generated/rect` | 15.6 | 13.8 | **1.13×** | **EXACT** |
| `erk_activation/compact/rect` | 57.4 | 45.2 | **1.27×** | **EXACT** |
| `erk_activation/generated/voronoi` | 37.6 | 16.8 | **2.23×** | **EXACT** |
| `fceri_ji/species-centred/rect` | 28.6 | 23.7 | **1.21×** | **EXACT** |
| `fceri_ji/species-centred/voronoi` | 32.3 | 23.8 | **1.36×** | **EXACT** |
| `fceri_ji/compact/voronoi` | 40.8 | 33.1 | **1.24×** | **EXACT** |

*(Notes: (1) Metal step 7 replaces Numba's unstable `np.argsort` in `resample` with deterministic stable merge/radix sort, so Metal step 7 achieves 100% 3-way CPU == Metal == CUDA bit-exactness and `zero_copy=True == zero_copy=False` bit-exactness, while tie-breaking on equal bin weights can differ from `main`'s unstable quicksort. (2) Because Metal step 7 is stacked directly on Metal step 1 without steps 2-5, the benchmark above measures the WE host/resampling/Voronoi/sort improvements alone; combined with steps 2-5's `run_metal_inplace` / `run_metal_slots_inplace`, full-stack speedups reach 1.65×–3.03×.)*

## Reproduction Commands

```bash
.venv/bin/pytest -v -rs tests/test_metal_we.py tests/test_weighted_ensemble.py
```

## 3-Platform Paired AB/BA Throughput Verification (CPU + Apple Metal + CSB CUDA GPU)

Paired AB/BA throughput and SHA-256 parity verification across **CSB cluster NVIDIA CUDA GPU (RTX 2080 Ti / GTX 1080 Ti)**, **CSB Intel Xeon Gold 5218 CPU**, **Apple M5 Pro Metal**, and **Apple M5 Pro CPU** (2 rounds × 3 repeats, isolated subprocesses against `main`).

| Workload | CSB CUDA GPU (`main` → this step) | CSB Xeon CPU (`main` → this step) | M5 Pro Metal (`main` → this step) | M5 Pro CPU (`main` → this step) | Parity |
|---|---|---|---|---|---|
| `schlogl/generated/rect` | 28.50 → 21.71 ms (1.313×) | 33.75 → 28.29 ms (1.193×) | — | — | **EXACT** |
| `erk_activation/compact/rect` | 181.59 → 162.87 ms (1.115×) | 16.46 → 17.45 ms (0.943×) | — | — | **EXACT** |
| `erk_activation/generated/voronoi` | 53.86 → 51.57 ms (1.044×) | 12.49 → 14.38 ms (0.869×) | — | — | **EXACT** |
| `fceri_ji/species-centred/rect` | 79.38 → 75.67 ms (1.049×) | 33.89 → 33.12 ms (1.023×) | — | — | **EXACT** |
| `fceri_ji/species-centred/voronoi` | 84.07 → 84.25 ms (0.998×) | 42.52 → 43.65 ms (0.974×) | — | — | **EXACT** |
| `fceri_ji/compact/voronoi` | 114.66 → 90.99 ms (1.260×) | 61.37 → 53.20 ms (1.154×) | — | — | **EXACT** |
| `we/exmisa_rect` | — | — | 8.79 → 9.72 ms (0.904×) | 0.98 → 0.94 ms (1.042×) | Stable-sort (CPU==Metal==CUDA EXACT) |

*6-case multi-engine WE paired benchmark on CSB CUDA GPU (**1.00×–1.31×**, up to **1.313×** on `schlogl/generated/rect` and **1.260×** on `fceri_ji/compact/voronoi`) and CSB Xeon CPU (**0.87×–1.19×**), complementing the 6-case M5 Pro Metal benchmark (**1.13×–2.23×**). Stable merge/radix sort ensures deterministic 3-way CPU == Metal == CUDA parity within Metal port step 7 (`15 passed` in `test_metal_we.py` + `test_weighted_ensemble.py`).*
