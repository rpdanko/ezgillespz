# Metal port step 3 Recorded Results — Direct MSL Species-Centred Engine (`_metal_species`) with SLC Tiling, `obmap`, and Native `guard=True` (3/9)

Archived raw paired AB/BA benchmarks, branch-isolated pytest logs, 3-way parity extracts, and NVIDIA CUDA register/spill audit data for **Metal port step 3** (built on Metal step 1).

## Hardware & Software Environments

- **Apple Silicon (Metal & CPU):** Apple M5 Pro (16 GPU cores, Metal 4), `macOS-27.0.1-arm64`, Python 3.14.6, NumPy 2.4.6, Numba 0.68.0, pytest 9.1.1
- **NVIDIA CUDA Verification Cluster:** NVIDIA GeForce RTX 2080 Ti (CC 7.5, 68 SMs), Linux, Python 3.11.10, NumPy 2.4.6, Numba 0.68.1, numba-cuda 0.30.4
- **Measured commits:** `main` (`d4dc306`) vs Metal step 3 (`233e1c4`)

## File Index

| File | Produced By | What It Contains & What It Means |
|---|---|---|
| `bench_species_centred.json` / `.txt` | Paired AB/BA benchmark (`main` vs Metal step 3, `reuse_workspace=True`) + native `guard=True` check | Raw per-repeat timings, throughputs (M events/s), speedups (**1.98×–2.55×** across 5 networks at 8k–16k walkers; up to **3.73×** on `fceri_gamma` evolved at `n=32k`), and bit-exact SHA-256 parity across `erk_activation`, `fceri_ji`, `egfr_net`, `multisite_phos`, and evolved `fceri_gamma`, plus native `guard=True` measurements. |
| `pytest_metal_03_m5pro.txt` | `pytest -v -rs tests/test_metal_species.py tests/test_species_workspace.py tests/test_gpu_species_workspace.py tests/test_species_trees.py tests/test_species_wrapguard.py tests/test_gpu.py` (species filter) | Branch-isolated local pytest output on Apple M5 Pro (**60 passed, 0 failed**), covering `obmap` owner-count boundaries (63, 64, 65, 128, 256, 257), guarded/unguarded parity across `fceri_gamma`, `gpu_sort`/`refill`, and unskipped `test_gpu_species_wrap_guard_equals_cpu`. |
| `parity_3way.json` / `.txt` | Slice of 85-case L3 3-way parity suite (`species/*`) | **14/14 (100%) 3-way CPU == Metal == CUDA SHA-256 bit-exact parity** (0 mismatches). |
| `cuda_regs_audit.json` | Slice of RTX 2080 Ti register/spill audit (`species*`) | Confirms 0 bytes local-memory spill and 0 regressions across all 10 audited `species` and `species-guard` CUDA kernels. |

## Summary of Fresh Paired AB/BA Benchmarks (Apple M5 Pro, `reuse_workspace=True`)

| Model | Walkers | Pre-evolve Segs | `main` (M ev/s) | Metal step 3 (M ev/s) | Speedup | SHA-256 Parity |
|---|---:|---:|---:|---:|---:|---|
| `erk_activation` | 16,384 | 0 | 840.1 | 1,926.2 | **2.29×** | **EXACT** |
| `fceri_ji` | 16,384 | 0 | 676.7 | 1,483.8 | **2.19×** | **EXACT** |
| `egfr_net` | 16,384 | 0 | 720.6 | 1,426.5 | **1.98×** | **EXACT** |
| `multisite_phos` | 8,192 | 0 | 274.7 | 660.5 | **2.40×** | **EXACT** |
| `fceri_gamma` | 8,192 | 5 | 109.0 | 277.7 | **2.55×** | **EXACT** |

- **Native Metal `guard=True` (`n=8,192`, `reuse_workspace=False`):** `erk_activation` = **1,190.3 M ev/s**, `fceri_ji` = **703.7 M ev/s** (previously refused on Metal).

## Reproduction Commands

```bash
.venv/bin/pytest -v -rs tests/test_metal_species.py tests/test_species_workspace.py \
    tests/test_gpu_species_workspace.py tests/test_species_trees.py \
    tests/test_species_wrapguard.py tests/test_gpu.py -k "species or test_metal_species or test_default_builds or test_tree_layout or test_trees_on or test_two_level or test_guard_refuses or test_gate_ or test_counted_workspace or test_failed_shape"
```

## 3-Platform Paired AB/BA Throughput Verification (CPU + Apple Metal + CSB CUDA GPU)

Paired AB/BA throughput and SHA-256 parity verification across **CSB cluster NVIDIA CUDA GPU (RTX 2080 Ti / GTX 1080 Ti)**, **CSB Intel Xeon Gold 5218 CPU**, **Apple M5 Pro Metal**, and **Apple M5 Pro CPU** (2 rounds × 3 repeats, isolated subprocesses against `main`).

| Workload | CSB CUDA GPU (`main` → this step) | CSB Xeon CPU (`main` → this step) | M5 Pro Metal (`main` → this step) | M5 Pro CPU (`main` → this step) | Parity |
|---|---|---|---|---|---|
| `species/erk_activation` | 550.33 → 550.77 M/s (1.001×) | 21.27 → 21.23 M/s (0.998×) | 1227.86 → 2291.68 M/s (1.866×) | 197.56 → 192.23 M/s (0.973×) | **EXACT** |
| `species/fceri_ji` | 173.70 → 174.60 M/s (1.005×) | 18.42 → 18.38 M/s (0.998×) | 390.42 → 751.80 M/s (1.926×) | 151.12 → 152.18 M/s (1.007×) | **EXACT** |
| `species/egfr_net` | 87.02 → 87.08 M/s (1.001×) | 14.02 → 14.03 M/s (1.001×) | 170.55 → 341.62 M/s (2.003×) | 107.15 → 105.58 M/s (0.985×) | **EXACT** |
| `species/multisite_phos` | 88.79 → 82.35 M/s (0.927×) | 13.18 → 13.16 M/s (0.999×) | 175.57 → 489.62 M/s (2.789×) | 104.91 → 105.17 M/s (1.002×) | **EXACT** |

*CUDA path executes identical `species_kernel` code to `main` (multisite_phos best repeat: `0.0921s` main vs `0.0927s` this step = `0.993x`, 100% SHA-256 exact).*
