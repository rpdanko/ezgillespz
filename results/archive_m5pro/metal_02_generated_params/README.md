# Metal port step 2 Recorded Results — Direct MSL `GpuEngineG` & `GpuEngineGP` + Native `guard=True` (2/9)

Archived raw paired AB/BA benchmarks, branch-isolated pytest logs, 3-way parity extracts, and NVIDIA CUDA register/spill audit data for **Metal port step 2** (built on Metal step 1).

## Hardware & Software Environments

- **Apple Silicon (Metal & CPU):** Apple M5 Pro (16 GPU cores, Metal 4), `macOS-27.0.1-arm64`, Python 3.14.6, NumPy 2.4.6, Numba 0.68.0, pytest 9.1.1
- **NVIDIA CUDA Verification Cluster:** NVIDIA GeForce RTX 2080 Ti (CC 7.5, 68 SMs), Linux, Python 3.11.10, NumPy 2.4.6, Numba 0.68.1, numba-cuda 0.30.4
- **Measured commits:** `main` (`d4dc306`) & the earlier parameter-set port vs Metal step 2 (`cc933a1`)

## File Index

| File | Produced By | What It Contains & What It Means |
|---|---|---|
| `bench_generated_and_params.json` / `.txt` | Paired AB/BA benchmark (`GpuEngineG` vs `main`, native `guard=True`, and `GpuEngineGP` vs earlier port) | Raw per-repeat timings, throughputs (M events/s), speedups, and SHA-256 bit-exact parity across 8 `GpuEngineG` models (up to 24.1× at `n=2k` and >100× at full walker counts on `metapop_sir_100`), 2 native `guard=True` cases, and 4 `GpuEngineGP` parameter-sweep models (up to 14.7× at 16 parameter sets / `n=2k`). |
| `pytest_metal_02_m5pro.txt` | `pytest -v -rs tests/test_metal_generated_params.py tests/test_codegen_features.py tests/test_generated_workspace.py tests/test_wrapguard.py tests/test_gpu.py -k "not we_max_launch_events"` | Branch-isolated local pytest output on Apple M5 Pro (**71 passed, 11 skipped** [CUDA-only / later steps], **3 deselected, 0 failed**), including unskipped `test_gpu_wrap_guard_equals_cpu` on Metal. |
| `parity_3way.json` / `.txt` | Slice of 85-case L3 3-way parity suite (`generated/*` + `gp/*`) | **21/21 (100%) 3-way CPU == Metal == CUDA SHA-256 bit-exact parity** (13 `generated` + 8 `gp`, 0 mismatches). |
| `cuda_regs_audit.json` | Slice of RTX 2080 Ti register/spill audit (`generated*`, `codegen_params*`) | Confirms 0 PTX/spill regressions on NVIDIA CUDA across all 6 audited `generated` and `codegen_params` kernels. |

## Summary of Fresh Paired AB/BA Benchmarks (Apple M5 Pro, `reuse_workspace=True`)

### `GpuEngineG` (`main` `d4dc306` vs Metal step 2 `cc933a1`)

| Model | Walkers | `main` (M ev/s) | Metal step 2 (M ev/s) | Speedup | SHA-256 Parity |
|---|---:|---:|---:|---:|---|
| `schlogl` | 16,384 | 4,765.1 | 6,679.3 | **1.40×** | **EXACT** |
| `toggle2_fn` | 16,384 | 6,023.9 | 6,154.7 | **1.02×** | **EXACT** |
| `exmisa` | 16,384 | 3,236.8 | 4,876.0 | **1.51×** | **EXACT** |
| `erk_activation` | 8,192 | 1,211.9 | 2,208.7 | **1.82×** | **EXACT** |
| `sir_ring_20` | 8,192 | 167.4 | 1,327.3 | **7.93×** | **EXACT** |
| `sir_ring_40` | 4,096 | 34.0 | 719.8 | **21.14×** | **EXACT** |
| `Motivating_example` | 4,096 | 53.6 | 513.9 | **9.60×** | **EXACT** |
| `metapop_sir_100` | 2,048 | 5.0 | 121.3 | **24.09×** | **EXACT** |

- **Native Metal `guard=True` (`n=16,384`):** `exmisa` = **3,309.8 M ev/s**, `toggle2_fn` = **3,734.0 M ev/s** (previously refused on Metal).

### `GpuEngineGP` (earlier port vs Metal step 2 `cc933a1`, 16 parameter sets)

| Model | Walkers | earlier port (M ev/s) | Metal step 2 (M ev/s) | Speedup | SHA-256 Parity |
|---|---:|---:|---:|---:|---|
| `toggle2_fn` | 8,192 | 2,362.1 | 1,997.9 | 0.85× | **EXACT** |
| `erk_activation` | 4,096 | 346.5 | 706.4 | **2.04×** | **EXACT** |
| `sir_ring_20` | 4,096 | 80.3 | 655.5 | **8.16×** | **EXACT** |
| `Motivating_example` | 2,048 | 12.4 | 181.9 | **14.66×** | **EXACT** |

*(Note: Direct MSL gains on `GpuEngineG` and `GpuEngineGP` scale even further at larger walker counts — e.g. 118× on `metapop_sir_100` and 70–81× on `Motivating_example` GP at 32k walkers — where the GPU is fully saturated.)*

## Reproduction Commands

```bash
.venv/bin/pytest -v -rs tests/test_metal_generated_params.py tests/test_codegen_features.py \
    tests/test_generated_workspace.py tests/test_wrapguard.py tests/test_gpu.py \
    -k "not we_max_launch_events"
```

## 3-Platform Paired AB/BA Throughput Verification (CPU + Apple Metal + CSB CUDA GPU)

Paired AB/BA throughput and SHA-256 parity verification across **CSB cluster NVIDIA CUDA GPU (RTX 2080 Ti / GTX 1080 Ti)**, **CSB Intel Xeon Gold 5218 CPU**, **Apple M5 Pro Metal**, and **Apple M5 Pro CPU** (2 rounds × 3 repeats, isolated subprocesses against `main`).

| Workload | CSB CUDA GPU (`main` → this step) | CSB Xeon CPU (`main` → this step) | M5 Pro Metal (`main` → this step) | M5 Pro CPU (`main` → this step) | Parity |
|---|---|---|---|---|---|
| `gen/schlogl` | 8637.22 → 8637.22 M/s (1.000×) | 143.41 → 142.84 M/s (0.996×) | 4318.24 M/s (new) | 1263.92 → 1129.99 M/s (0.894×) | **EXACT** |
| `gen/toggle2_fn` | 9558.39 → 9758.98 M/s (1.021×) | 134.64 → 134.68 M/s (1.000×) | 4445.14 M/s (new) | 993.69 → 1055.70 M/s (1.062×) | **EXACT** |
| `gen/exmisa` | 5022.53 → 4878.72 M/s (0.971×) | 99.14 → 99.12 M/s (1.000×) | 5109.04 M/s (new) | 580.24 → 631.81 M/s (1.089×) | **EXACT** |
| `gen/erk_activation` | 4430.73 → 4427.62 M/s (0.999×) | 54.13 → 54.14 M/s (1.000×) | 3788.96 M/s (new) | 324.89 → 358.31 M/s (1.103×) | **EXACT** |
| `gen/Motivating_example` | 133.03 → 132.61 M/s (0.997×) | 18.95 → 18.95 M/s (1.000×) | 737.46 M/s (new) | 75.47 → 76.84 M/s (1.018×) | **EXACT** |
| `gp/exmisa` | 0.20 → 0.19 ms (1.010×) | 0.06 → 0.07 ms (0.954×) | 0.58 ms (new) | 0.12 → 0.11 ms (1.079×) | **EXACT** |
| `gp/erk_activation` | 0.44 → 0.22 ms (1.984×) | 0.18 → 0.20 ms (0.929×) | 0.51 ms (new) | 0.11 → 0.11 ms (0.960×) | **EXACT** |
| `gp/toggle2_fn` | 4732.28 → 4926.73 M/s (1.041×) | 61.85 → 61.31 M/s (0.991×) | 2829.21 M/s (new) | 774.38 → 827.40 M/s (1.068×) | **EXACT** |

*Also includes skeptic-report `_py2msl.py` fixes **M1–M4** (`tests/test_py2msl_fixes.py`, 5/5 passed): M1 integer-clock tick-to-seconds read conversion, M2 chained comparison verification + OOB table fallback regression test, M3 `inf`/`nan`/`pi`/`e`/`tau` constants + refusal of unknown attributes, M4 full `math.*` lowering + `NotImplementedError` refusal of unsupported calls.*
