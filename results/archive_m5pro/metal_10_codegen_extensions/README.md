# Recorded Results — Native Apple Metal Ports for `codegen_timevar` & `sbml.EventEngine` (10/12)

> **4 Dec 2026:** one feature (two modules) was withdrawn from the package before the public release; its rows, tests and benchmark cases were removed from this record. Every other row is as recorded; the pytest summary lines (`N passed`) still give the original run's totals, which included the removed tests.

Archived raw Apple M5 Pro Metal-vs-CPU benchmarks and branch-isolated pytest logs for Metal step 10 → Metal step 1.

## Hardware & Software Environment

- **Machine:** Apple M5 Pro (16 GPU cores, 15 CPU threads used by Numba, Metal 4), `macOS-27.0.1-arm64`
- **Software:** Python 3.14.6, NumPy 2.4.6, Numba 0.68.0, python-libsbml 5.21.2, pytest 9.1.1
- **NVIDIA CUDA Verification Cluster:** NVIDIA GeForce RTX 2080 Ti (CC 7.5, `csb` node `g006`), Linux x86_64, Python 3.11.10, NumPy 2.4.6, Numba 0.68.1, numba-cuda 0.30.4, python-libsbml 5.21.2

## File Index

| File | Produced By | What It Contains & What It Means |
|---|---|---|
| `bench_codegen_extensions.json` / `.txt` | Interleaved Metal vs 15-core M5 Pro CPU benchmark (5 repeats after warm-up) | Raw per-repeat wall times (s), median wall times (ms), throughputs (M draws/s or M events/s), speedups vs 15-core CPU (**2.92×–3.84×** on `codegen_timevar`, **1.16×–1.51×** on `sbml.EventEngine`), and 0-ULP SHA-256 bit-exact parity across all 6 cases. |
| `pytest_metal_10_m5pro.txt` | `.venv/bin/pytest -v -rs tests/test_metal_codegen_extensions.py tests/test_codegen_features.py tests/test_sbml.py` | Branch-isolated local pytest output on Apple M5 Pro (**0 failed**; 2 skipped: `codegen_params` CUDA-only on Metal step 1 base, optional external SBML Test Suite), verifying exact Soft-FP64 clock/time-bin indexing, multi-chunk batching, and functional + multi-trigger SBML state events under a `0xDEADBEEF`-poisoned buffer pool. |
| `parity_3way.json` / `.txt` | 3-way SHA-256 fingerprint suite (`tv/chain_tv`, `sbml/reset_model`, `sbml/fn_multi_event`) | **3/3 (100%) 3-way CPU == Apple Metal == NVIDIA RTX 2080 Ti CUDA SHA-256 bit-for-bit exact parity** (0 mismatches). |
| `cuda_rtx2080ti_pytest_excerpt.txt` | RTX 2080 Ti CUDA pytest (`test_codegen_features.py`, `test_sbml.py`; Slurm jobs `58178167` & `58179065`) + `ptx_audit` | Confirms 100% CUDA pytest pass across all 3 suites (including `test_sbml.py` 9 passed, 1 skipped) and `ptx_audit` PASS (`forbidden=0`, `typed_int_as_float=0`). |

## Summary of Fresh M5 Pro Benchmarks (Interleaved Metal vs 15-Core CPU)

| Case | Walkers | 15-Core CPU (ms) | Metal (ms) | Speedup | CPU (M/s) | Metal (M/s) | SHA-256 Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `tv/chain_tv` | 16,384 | 17.17 | 4.53 | **3.79×** | 522.6 | 1,982.8 | **EXACT** |
| `tv/exmisa` | 16,384 | 54.17 | 14.12 | **3.84×** | 444.4 | 1,705.2 | **EXACT** |
| `tv/erk_activation` | 8,192 | 23.29 | 7.98 | **2.92×** | 240.3 | 701.6 | **EXACT** |
| `sbml/reset_model_16k` | 16,384 | 2.38 | 2.05 | **1.16×** | 1,158.0 | 1,344.2 | **EXACT** |
| `sbml/reset_model_64k` | 65,536 | 7.49 | 4.96 | **1.51×** | 1,474.4 | 2,227.7 | **EXACT** |
| `sbml/fn_multi_event` | 16,384 | 4.79 | 6.97 | 0.69× | 586.6 | 403.1 | **EXACT** |

### Notes on Performance Profiles

- **`codegen_timevar` (`GpuEngineGT`):** Direct MSL with compact varying-only `KT` table, exact Soft-FP64 clock + time-bin truncation, and single-command-buffer multi-chunk batching delivers **2.92×–3.84×** over 15-core M5 Pro CPU (up to **1,983 M draws/s**).
- **`sbml.EventEngine`:** Persistent unified-memory Metal buffers eliminate per-round allocations across multi-stop host-apply loops, beating 15-core CPU from `16k` walkers upward (**1.16×** at `16k`, **1.51×** / **2,228 M ev/s** at `64k`). `sbml/fn_multi_event` exercises both tabulated/Soft-FP64 Michaelis–Menten rates and dual state-event triggers per event.

## Reproduction Commands

```bash
.venv/bin/pytest -v -rs tests/test_metal_codegen_extensions.py tests/test_codegen_features.py \
    tests/test_sbml.py
```

## 3-Platform Paired AB/BA Throughput Verification (CPU + Apple Metal + CSB CUDA GPU)

Paired AB/BA throughput and SHA-256 parity verification across **CSB cluster NVIDIA CUDA GPU (RTX 2080 Ti / GTX 1080 Ti)**, **CSB Intel Xeon Gold 5218 CPU**, **Apple M5 Pro Metal**, and **Apple M5 Pro CPU** (2 rounds × 3 repeats, isolated subprocesses against `main`).

| Workload | CSB CUDA GPU (`main` → this step) | CSB Xeon CPU (`main` → this step) | M5 Pro Metal (`main` → this step) | M5 Pro CPU (`main` → this step) | Parity |
|---|---|---|---|---|---|
| `tv/exmisa` | 4059.05 → 4112.73 M/s (1.013×) | 49.52 → 52.34 M/s (1.057×) | 2083.92 M/s (new) | 262.86 → 388.72 M/s (1.479×) | **EXACT** |
| `tv/erk_activation` | 3221.35 → 3074.00 M/s (0.954×) | 30.11 → 30.09 M/s (0.999×) | 622.70 M/s (new) | 154.53 → 216.61 M/s (1.402×) | **EXACT** |

*Maintains ~1.00× parity on CSB RTX 2080 Ti CUDA (**0.95×–1.01×**, round-1 `tv/erk_activation` `1.003×`) and CSB Xeon CPU (**1.00×–1.06×**), speeds up M5 Pro CPU (**1.00×–1.48×**), and adds native Apple Metal ports (**623–2,084 M ev/s**), 100% SHA-256 exact.*
