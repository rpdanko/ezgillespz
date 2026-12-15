# Metal port step 6 Recorded Results — Native Apple Metal Port for `GrowthEngine`, `SplitGrowthEngine` & `LineageWE` (6/9)

Archived raw Apple M5 Pro Metal-vs-CPU benchmarks, branch-isolated pytest logs, 3-way parity extracts, and NVIDIA CUDA register/spill audit data for **Metal port step 6** (built on Metal step 1).

## Hardware & Software Environments

- **Apple Silicon (Metal & CPU):** Apple M5 Pro (16 GPU cores, 15 CPU threads used by Numba, Metal 4), `macOS-27.0.1-arm64`, Python 3.14.6, NumPy 2.4.6, Numba 0.68.0, pytest 9.1.1
- **NVIDIA CUDA Verification Cluster:** NVIDIA GeForce RTX 2080 Ti (CC 7.5, 68 SMs), Linux, Python 3.11.10, NumPy 2.4.6, Numba 0.68.1, numba-cuda 0.30.4
- **Measured commit:** Metal step 6 (`184b1ef`)

## File Index

| File | Produced By | What It Contains & What It Means |
|---|---|---|
| `bench_growth_metal.json` / `.txt` | Interleaved Metal vs 15-core M5 Pro CPU benchmark (`GrowthEngine`, `n=4,096`, 5 repeats after warm-up) | Raw per-repeat wall times (ms), throughputs (M events/s), speedups (**1.19×–2.59×** vs 15-core CPU), and SHA-256 bit-exact parity (`X`, `events`, `mass`, `seeds`) across `growing_cell` (with divisions), `erk_activation`, and `fceri_ji`. |
| `pytest_metal_06_m5pro.txt` | `pytest -v -rs tests/test_metal_growth.py tests/test_growth.py tests/test_growth_empty_cell.py tests/test_growth_we.py` | Branch-isolated local pytest output on Apple M5 Pro (**30 passed, 0 failed**), verifying `SeedSequence(pool_size=4)` / `PCG64` exactness, fused `k_round_grow` modes (`1`, `noinline`, `0`), large static tables (`const device`), empty cells, `SplitGrowthEngine`, and `LineageWE`. |
| `parity_3way.json` / `.txt` | Slice of 85-case L3 3-way parity suite (`growth/*`, `split_growth/*`, `lineage_we/*`) | **9/9 (100%) 3-way CPU == Metal == CUDA SHA-256 bit-exact parity** (5 `growth` + 2 `split_growth` + 2 `lineage_we`, 0 mismatches). |
| `cuda_regs_audit.json` | Slice of RTX 2080 Ti register/spill audit (`growth*`) | Confirms 0 bytes local-memory spill and 0 regressions across both `growth/growing_cell` CUDA kernels (`k_init`, `k_walk`). |

## Summary of Fresh M5 Pro Benchmarks (`GrowthEngine`, `n=4,096`, 5 Interleaved Repeats)

| Model | Walkers | 15-Core CPU (ms) | Metal (ms) | Speedup | CPU (M ev/s) | Metal (M ev/s) | SHA-256 Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `growing_cell` (with divisions) | 4,096 | 144.48 | 120.95 | **1.19×** | 31.7 | 37.9 | **EXACT** |
| `erk_activation` | 4,096 | 11.47 | 4.73 | **2.42×** | 164.3 | 397.9 | **EXACT** |
| `fceri_ji` | 4,096 | 15.28 | 5.90 | **2.59×** | 132.2 | 342.2 | **EXACT** |

## Reproduction Commands

```bash
.venv/bin/pytest -v -rs tests/test_metal_growth.py tests/test_growth.py \
    tests/test_growth_empty_cell.py tests/test_growth_we.py
```

## 3-Platform Paired AB/BA Throughput Verification (CPU + Apple Metal + CSB CUDA GPU)

Paired AB/BA throughput and SHA-256 parity verification across **CSB cluster NVIDIA CUDA GPU (RTX 2080 Ti / GTX 1080 Ti)**, **CSB Intel Xeon Gold 5218 CPU**, **Apple M5 Pro Metal**, and **Apple M5 Pro CPU** (2 rounds × 3 repeats, isolated subprocesses against `main`).

| Workload | CSB CUDA GPU (`main` → this step) | CSB Xeon CPU (`main` → this step) | M5 Pro Metal (`main` → this step) | M5 Pro CPU (`main` → this step) | Parity |
|---|---|---|---|---|---|
| `growth/growing_cell` | 8.06 → 15.79 M/s (1.961×) | 2.97 → 4.00 M/s (1.347×) | 53.59 M/s (new) | 17.39 → 24.46 M/s (1.407×) | **EXACT** |

*Strong cross-platform wins across all three targets: **1.961×** on CSB RTX 2080 Ti CUDA, **1.347×** on CSB Xeon CPU, **1.407×** on M5 Pro CPU, and **53.59 M ev/s** native Metal port, 100% SHA-256 exact.*
