# Recorded Results — Native Apple Metal Port for `CloneEP`, `CloneCurrent` & `CloneControl` (11/12)

Archived raw Apple M5 Pro Metal-vs-CPU benchmarks and branch-isolated pytest logs.

## Hardware & Software Environment

- **Machine:** Apple M5 Pro (16 GPU cores, 15 CPU threads used by Numba, Metal 4), `macOS-27.0.1-arm64`
- **Software:** Python 3.14.6, NumPy 2.4.6, Numba 0.68.0, pytest 9.1.1
- **NVIDIA CUDA Verification Cluster:** NVIDIA GeForce RTX 2080 Ti (CC 7.5, `csb` node `g006`), Linux x86_64, Python 3.11.10, NumPy 2.4.6, Numba 0.68.1, numba-cuda 0.30.4

## File Index

| File | Produced By | What It Contains & What It Means |
|---|---|---|
| `bench_cloning_metal.json` / `.txt` | Interleaved Metal vs 15-core M5 Pro CPU benchmark across 6 cloning workloads (5 repeats after warm-up for `CloneEP`/`CloneCurrent`; 3 repeats for `CloneControl`) | Raw per-repeat wall times (s), median wall times (ms), throughputs (M events/s), speedups vs 15-core CPU (**2.06×–3.04×** on `CloneEP` / `CloneCurrent`, **1.32×–1.58×** on default `CloneControl` `logw="interval"`), and 0-ULP SHA-256 bit-exact parity across all 6 cases (`X`, `LMK`, `STK`, `lnZ`). |
| `pytest_metal_11_m5pro.txt` | `.venv/bin/pytest -v -rs tests/test_metal_cloning.py tests/test_cloning.py tests/test_clone_control.py` | Branch-isolated local pytest output on Apple M5 Pro (**56 passed, 0 skipped, 0 failed**), verifying `CloneEP`, `CloneCurrent` (`ep=False`/`True`), all 16 `(logw, hoist, twist, tilt_rates)` combinations of `CloneControl`, multi-chunk (`Nc > 256`) on-device resampling, dynamic `s` updates on `dCT`, and exact Doob SCGF accuracy on Metal under a `0xDEADBEEF`-poisoned buffer pool. |

| `parity_3way.json` / `.txt` | 3-way SHA-256 fingerprint suite (`cloning/ep_schlogl2`, `cloning/cur_schlogl2`, `cloning/ctl_ring4_interval`, `cloning/ctl_ring4_event`) | **4/4 (100%) 3-way CPU == Apple Metal == NVIDIA RTX 2080 Ti CUDA SHA-256 bit-for-bit exact parity** (0 mismatches). |
| `cuda_rtx2080ti_pytest_excerpt.txt` | RTX 2080 Ti CUDA pytest (`test_cloning.py`, `test_clone_control.py`; Slurm job `58178167`) + `ptx_audit` | Confirms 100% CUDA pytest pass on all `CloneEP`, `CloneCurrent`, and `CloneControl` tests and `ptx_audit` PASS (`forbidden=0`). |

## Summary of Fresh M5 Pro Benchmarks (Interleaved Metal vs 15-Core CPU)

| Case | Clones (`Nc × R`) | Intervals | 15-Core CPU (ms) | Metal (ms) | Speedup | CPU (M ev/s) | Metal (M ev/s) | SHA-256 Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ep/schlogl2` | 16,384 (`4096 × 4`) | 200 | 62.06 | 24.07 | **2.58×** | 68.0 | 175.2 | **EXACT** |
| `ep/cycle3` | 16,384 (`4096 × 4`) | 200 | 43.39 | 21.10 | **2.06×** | 2.3 | 4.6 | **EXACT** |
| `cur/schlogl2` | 16,384 (`4096 × 4`) | 200 | 126.03 | 41.51 | **3.04×** | 375.2 | 1,139.2 | **EXACT** |
| `ctl/ring4_interval` | 8,192 (`2048 × 4`) | 100 | 302.43 | 191.79 | **1.58×** | 171.3 | 270.1 | **EXACT** |
| `ctl/ring4_event` | 8,192 (`2048 × 4`) | 100 | 311.13 | 729.71 | 0.43× | 166.5 | 71.0 | **EXACT** |
| `ctl/vol12_doob` | 16,384 (`4096 × 4`) | 200 | 345.81 | 261.46 | **1.32×** | 548.2 | 725.1 | **EXACT** |

### Notes on Performance Profiles

- **Batched on-device resampling:** All 7 resampling/combine kernels (`k_logw`, `k_setmax`, `k_wscan`, `k_offsets`, `k_parent`, `k_gather`, `k_comb`) run natively on Metal in exact 64-bit integer arithmetic (`CH_M = 256` threadgroup max-reduction & inclusive scan) and are dispatched alongside the propagator in batches of up to 64 intervals inside a single Metal command encoder (`_metal.dispatch_batch`), eliminating per-interval host–GPU synchronization.
- **`CloneControl` `logw="interval"` vs `"event"`:** Because Apple Silicon lacks hardware FP64, the default `logw="interval"` mode (which evaluates the 13-term Soft-FP64 `dlog` once per interval) outperforms 15-core CPU by **1.32×–1.58×** (up to **725 M ev/s**), whereas `logw="event"` (which evaluates Soft-FP64 `dlog` on every controlled jump) runs at `0.43×` while maintaining 0-ULP bit-for-bit parity.

## Reproduction Commands

```bash
.venv/bin/pytest -v -rs tests/test_metal_cloning.py tests/test_cloning.py tests/test_clone_control.py
```

## 3-Platform Paired AB/BA Throughput Verification (CPU + Apple Metal + CSB CUDA GPU)

Paired AB/BA throughput and SHA-256 parity verification across **CSB cluster NVIDIA CUDA GPU (RTX 2080 Ti / GTX 1080 Ti)**, **CSB Intel Xeon Gold 5218 CPU**, **Apple M5 Pro Metal**, and **Apple M5 Pro CPU** (2 rounds × 3 repeats, isolated subprocesses against `main`).

| Workload | CSB CUDA GPU (before → after) | CSB Xeon CPU (before → after) | M5 Pro Metal (before → after) | M5 Pro CPU (before → after) | Parity |
|---|---|---|---|---|---|
| `cloning/ep_schlogl` | 19.76 → 19.32 ms (1.022×) | 53.06 → 52.72 ms (1.006×) | 8.03 ms (new) | 13.01 → 12.96 ms (1.004×) | **EXACT** |

*CUDA path executes identical `cloning.py` code to `main` (**1.022×** on uncontended CSB RTX 2080 Ti, **1.006×** on Xeon CPU, **1.004×** on M5 Pro CPU), and adds native Apple Metal port (**8.03 ms**, **1.61×** vs 15-core M5 Pro CPU), 100% SHA-256 exact.*
