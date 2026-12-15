# Metal port step 5 Recorded Results — Direct MSL Reaction-Centred (`GpuEngine2` BM2L) & Rule-Level (`GpuEngineR` AoSoA + `n_hi`) Engines (5/9)

Archived raw paired AB/BA benchmarks, branch-isolated pytest logs, 3-way parity extracts, and NVIDIA CUDA register/spill audit data for **Metal port step 5** (built on Metal step 1).

## Hardware & Software Environments

- **Apple Silicon (Metal & CPU):** Apple M5 Pro (16 GPU cores, Metal 4), `macOS-27.0.1-arm64`, Python 3.14.6, NumPy 2.4.6, Numba 0.68.0, pytest 9.1.1
- **NVIDIA CUDA Verification Cluster:** NVIDIA GeForce RTX 2080 Ti (CC 7.5, 68 SMs), Linux, Python 3.11.10, NumPy 2.4.6, Numba 0.68.1, numba-cuda 0.30.4
- **Measured commits:** `main` (`d4dc306`) vs Metal step 5 (`e665e6d`)

## File Index

| File | Produced By | What It Contains & What It Means |
|---|---|---|
| `bench_reaction_and_rule.json` / `.txt` | Paired AB/BA benchmark (`main` vs Metal step 5, `reuse_workspace=True`) | Raw per-repeat timings, throughputs (M events/s), speedups, and bit-exact SHA-256 parity across 5 `GpuEngine2` networks (**1.36×–20.53×**) and 4 `GpuEngineR` rule-level configurations (**1.68×–5.36×**). |
| `pytest_metal_05_m5pro.txt` | `pytest -v -rs tests/test_metal_reaction_rule.py tests/test_reaction_workspace.py tests/test_gpu_reaction_workspace.py tests/test_rc_zero_registers.py tests/test_rule_kernel.py tests/test_metal_rule_qualification.py` | Branch-isolated local pytest output on Apple M5 Pro (**35 passed, 5 skipped** [1 CUDA-only, 4 opt-in qualification], **0 failed**), covering `BM2L`, `reg32` `p1`-shadowing, `n_hi` high-water-mark, and chained `segment_slots()` under poisoned pool. |
| `parity_3way.json` / `.txt` | Slice of 85-case L3 3-way parity suite (`rc/*` + `rule/*`) | **17/17 (100%) 3-way CPU == Metal == CUDA SHA-256 bit-exact parity** (8 `reaction-centred` + 9 `rule-level`, 0 mismatches). |
| `cuda_regs_audit.json` | Slice of RTX 2080 Ti register/spill audit (`rc*`, `rule*`) | Confirms 0 bytes local-memory spill and 0 regressions across all 14 audited `rc` and `rule` CUDA kernels. |

## Summary of Fresh Paired AB/BA Benchmarks (Apple M5 Pro, `reuse_workspace=True`)

### `GpuEngine2` (Reaction-Centred, `main` vs Metal step 5)

| Model | Walkers | `main` (M ev/s) | Metal step 5 (M ev/s) | Speedup | SHA-256 Parity |
|---|---:|---:|---:|---:|---|
| `exmisa` | 16,384 | 801.5 | 1,088.7 | **1.36×** | **EXACT** |
| `erk_activation` | 16,384 | 1,096.1 | 1,888.8 | **1.72×** | **EXACT** |
| `egfr_net` | 16,384 | 310.9 | 1,155.0 | **3.72×** | **EXACT** |
| `fceri_ji` | 16,384 | 88.2 | 953.0 | **10.81×** | **EXACT** |
| `fceri_gamma` | 4,096 | 4.6 | 94.3 | **20.53×** | **EXACT** |

### `GpuEngineR` (Rule-Level, `main` vs Metal step 5)

| Model (Mode) | Walkers | `main` (M ev/s) | Metal step 5 (M ev/s) | Speedup | SHA-256 Parity |
|---|---:|---:|---:|---:|---|
| `fceri (incr/bitmap)` | 4,096 | 52.3 | 264.6 | **5.06×** | **EXACT** |
| `egfr (incr/bitmap)` | 4,096 | 566.3 | 1,182.0 | **2.09×** | **EXACT** |
| `bcr (incr/bitmap)` | 4,096 | 233.5 | 392.0 | **1.68×** | **EXACT** |
| `fceri (generated/scan)` | 4,096 | 50.9 | 273.3 | **5.36×** | **EXACT** |

## Reproduction Commands

```bash
.venv/bin/pytest -v -rs tests/test_metal_reaction_rule.py tests/test_reaction_workspace.py \
    tests/test_gpu_reaction_workspace.py tests/test_rc_zero_registers.py \
    tests/test_rule_kernel.py tests/test_metal_rule_qualification.py
```

## 3-Platform Paired AB/BA Throughput Verification (CPU + Apple Metal + CSB CUDA GPU)

Paired AB/BA throughput and SHA-256 parity verification across **CSB cluster NVIDIA CUDA GPU (RTX 2080 Ti / GTX 1080 Ti)**, **CSB Intel Xeon Gold 5218 CPU**, **Apple M5 Pro Metal**, and **Apple M5 Pro CPU** (2 rounds × 3 repeats, isolated subprocesses against `main`).

| Workload | CSB CUDA GPU (`main` → this step) | CSB Xeon CPU (`main` → this step) | M5 Pro Metal (`main` → this step) | M5 Pro CPU (`main` → this step) | Parity |
|---|---|---|---|---|---|
| `rc/exmisa` | 801.06 → 810.76 M/s (1.012×) | 39.56 → 40.81 M/s (1.032×) | 1179.99 → 1296.25 M/s (1.099×) | 327.59 → 320.90 M/s (0.980×) | **EXACT** |
| `rc/erk_activation` | 425.14 → 416.53 M/s (0.980×) | 34.22 → 34.36 M/s (1.004×) | 1541.54 → 2129.88 M/s (1.382×) | 326.63 → 389.92 M/s (1.194×) | **EXACT** |
| `rc/egfr_net` | 41.05 → 40.67 M/s (0.991×) | 8.04 → 7.85 M/s (0.977×) | 40.54 → 41.48 M/s (1.023×) | 62.30 → 61.25 M/s (0.983×) | **EXACT** |
| `rc/fceri_ji` | 57.46 → 57.51 M/s (1.001×) | 5.72 → 5.71 M/s (0.999×) | 54.71 → 59.88 M/s (1.094×) | 49.00 → 49.85 M/s (1.017×) | **EXACT** |
| `rule/egfr` | 744.19 → 754.22 M/s (1.013×) | 24.82 → 24.97 M/s (1.006×) | 316.83 → 631.01 M/s (1.992×) | 198.54 → 221.43 M/s (1.115×) | **EXACT** |
| `rule/fceri` | 234.44 → 224.92 M/s (0.959×) | 23.86 → 23.89 M/s (1.001×) | 296.55 → 577.66 M/s (1.948×) | 152.47 → 172.71 M/s (1.133×) | **EXACT** |

*All 6 reaction-centred and rule-level workloads maintain ~1.00x parity on CSB RTX 2080 Ti CUDA and Xeon CPU while speeding up Apple M5 Pro Metal (**1.02×–1.99×**) and M5 Pro CPU (**0.98×–1.19×**), 100% SHA-256 exact.*
