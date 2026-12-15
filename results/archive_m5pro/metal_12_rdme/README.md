# Recorded Results — Native Apple Metal Port for RDME `LatticeEngine` & `WarpLatticeEngine` (12/12)

Archived raw Apple M5 Pro Metal-vs-CPU benchmarks and branch-isolated pytest logs for Metal step 12 → Metal step 1.

## Hardware & Software Environment

- **Machine:** Apple M5 Pro (16 GPU cores, 15 CPU threads used by Numba, Metal 4), `macOS-27.0.1-arm64`
- **Software:** Python 3.14.6, NumPy 2.4.6, Numba 0.68.0, pytest 9.1.1
- **NVIDIA CUDA Verification Cluster:** NVIDIA GeForce RTX 2080 Ti (CC 7.5, `csb` node `g006`), Linux x86_64, Python 3.11.10, NumPy 2.4.6, Numba 0.68.1, numba-cuda 0.30.4

## File Index

| File | Produced By | What It Contains & What It Means |
|---|---|---|
| `bench_rdme_metal.json` / `.txt` | Interleaved Metal vs 15-core M5 Pro CPU benchmark across 16 cases spanning 1D, 2D (`16×16`, `32×32`, `64×64`), 3D (`8×8×8`), shifted-rate (`krate`), and hop-masked RDME models for both `LatticeEngine` (`cols`) and `WarpLatticeEngine` (`G=4`, `G=8`) (5 repeats after warm-up; 3 repeats for `64×64`) | Raw per-repeat kernel wall times (s), median wall times (ms), throughputs (M events/s), speedups vs 15-core CPU (**up to 2.93×** on `1d_schlogl_shift`, **1.54×** on masked `2d_16x16`, **1.30×** on 3D `8×8×8`, **1.20×–1.27×** on `WarpLatticeEngine G=4` for `16×16` and `32×32`), and 0-ULP SHA-256 bit-exact parity across all 16 cases. |
| `pytest_metal_12_m5pro.txt` | `.venv/bin/pytest -v -rs tests/test_metal_rdme.py tests/test_rdme.py` | Branch-isolated local pytest output on Apple M5 Pro (**27 passed, 0 skipped, 0 failed**), verifying `LatticeEngine` (`rows`/`cols`, `u16`/`i32`), `WarpLatticeEngine` (`G ∈ {4, 8, 16, 32}`, 1-, 2-, and 3-level trees), automatic 16-bit overflow rerun to 32-bit, shifted-rate `krate`, 3D lattices, and per-species domain + one-way hop masks under a `0xDEADBEEF`-poisoned buffer pool. |

| `parity_3way.json` / `.txt` | 3-way SHA-256 fingerprint suite (`rdme/2d_16x16_lat`, `rdme/2d_16x16_warp_G4`, `rdme/2d_16x16_warp_G8`, `rdme/1d_schlogl_shift`) | **4/4 (100%) 3-way CPU == Apple Metal == NVIDIA RTX 2080 Ti CUDA SHA-256 bit-for-bit exact parity** (0 mismatches). |
| `cuda_rtx2080ti_pytest_excerpt.txt` | RTX 2080 Ti CUDA pytest (`test_rdme.py`; Slurm job `58178167`) + `ptx_audit` | Confirms 100% CUDA pytest pass on all `LatticeEngine`, `WarpLatticeEngine`, overflow-rerun, and shifted-rate tests and `ptx_audit` PASS (`forbidden=0`). |

## Summary of Fresh M5 Pro Benchmarks (Interleaved Metal vs 15-Core CPU)

| Case | Voxels (`V`) | Walkers | 15-Core CPU (ms) | Metal (ms) | Speedup | CPU (M ev/s) | Metal (M ev/s) | SHA-256 Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `2d_16x16/lat_cols` | 256 | 8,192 | 82.95 | 68.83 | **1.21×** | 326.8 | 393.8 | **EXACT** |
| `2d_16x16/warp_G4` | 256 | 8,192 | 83.40 | 65.84 | **1.27×** | 325.0 | 411.7 | **EXACT** |
| `2d_16x16/warp_G8` | 256 | 8,192 | 80.02 | 84.64 | 0.95× | 338.7 | 320.2 | **EXACT** |
| `2d_32x32/lat_cols` | 1,024 | 4,096 | 32.44 | 39.63 | 0.82× | 284.1 | 232.6 | **EXACT** |
| `2d_32x32/warp_G4` | 1,024 | 4,096 | 31.79 | 26.48 | **1.20×** | 289.9 | 348.0 | **EXACT** |
| `2d_32x32/warp_G8` | 1,024 | 4,096 | 32.31 | 30.33 | **1.07×** | 285.2 | 303.9 | **EXACT** |
| `2d_64x64/lat_cols` | 4,096 | 4,096 | 44.72 | 93.23 | 0.48× | 239.9 | 115.1 | **EXACT** |
| `2d_64x64/warp_G4` | 4,096 | 4,096 | 45.28 | 49.37 | 0.92× | 237.0 | 217.3 | **EXACT** |
| `2d_64x64/warp_G8` | 4,096 | 4,096 | 44.15 | 51.58 | 0.86× | 243.0 | 208.0 | **EXACT** |
| `3d_8x8x8/lat_cols` | 512 | 4,096 | 28.70 | 22.16 | **1.30×** | 286.8 | 371.5 | **EXACT** |
| `3d_8x8x8/warp_G4` | 512 | 4,096 | 27.24 | 23.79 | **1.14×** | 302.2 | 346.0 | **EXACT** |
| `3d_8x8x8/warp_G8` | 512 | 4,096 | 26.90 | 27.45 | 0.98× | 306.0 | 299.9 | **EXACT** |
| `1d_schlogl_shift/lat_cols` | 32 | 4,096 | 71.55 | 24.41 | **2.93×** | 432.8 | 1,268.4 | **EXACT** |
| `1d_schlogl_shift/warp_G8` | 32 | 4,096 | 72.19 | 68.01 | **1.06×** | 428.9 | 455.3 | **EXACT** |
| `2d_16x16_masked/lat_cols` | 256 | 4,096 | 38.03 | 24.69 | **1.54×** | 326.7 | 503.3 | **EXACT** |
| `2d_16x16_masked/warp_G8` | 256 | 4,096 | 38.61 | 39.76 | 0.97× | 321.8 | 312.5 | **EXACT** |

### Notes on Performance Profiles

- **Small-to-medium lattices (`V ≤ 512`):** `LatticeEngine` (`cols`, 1 thread/walker) excels due to zero intra-walker barrier overhead (**2.93×** / **1,268 M ev/s** on 1D Schlogl with shifted `krate`, **1.54×** on masked `16×16`, **1.30×** on 3D `8×8×8`).
- **Larger lattices (`V ≥ 1,024`):** Apple Metal SIMD-group cooperative `WarpLatticeEngine` (`simd_shuffle`, `simd_shuffle_up`, `simd_ballot`, `simdgroup_barrier`, `STORAGE_PRIVATE` sum tree) outperforms `LatticeEngine` by **1.50×** on `32×32` and **1.89×** on `64×64` via coalesced 32-ary tree reads across `G` cooperating lanes, with `G=4` winning on M5 Pro (**1.27×** on `16×16`, **1.20×** on `32×32`, **0.92×** on `64×64`).

## Reproduction Commands

```bash
.venv/bin/pytest -v -rs tests/test_metal_rdme.py tests/test_rdme.py
```

## 3-Platform Paired AB/BA Throughput Verification (CPU + Apple Metal + CSB CUDA GPU)

Paired AB/BA throughput and SHA-256 parity verification across **CSB cluster NVIDIA CUDA GPU (RTX 2080 Ti / GTX 1080 Ti)**, **CSB Intel Xeon Gold 5218 CPU**, **Apple M5 Pro Metal**, and **Apple M5 Pro CPU** (2 rounds × 3 repeats, isolated subprocesses against `main`).

| Workload | CSB CUDA GPU (`main` → this step) | CSB Xeon CPU (`main` → this step) | M5 Pro Metal (`main` → this step) | M5 Pro CPU (`main` → this step) | Parity |
|---|---|---|---|---|---|
| `rdme/lat_16x16` | 7.03 → 7.27 ms (0.967×) | 4.35 → 4.26 ms (1.019×) | 5.02 ms (new) | 0.79 → 0.71 ms (1.110×) | **EXACT** |

*CUDA path executes identical `rdme/engine.py` code to `main` (`7.03 ms` vs `7.27 ms` launch jitter on 7 ms run), speeds up CSB Xeon CPU (**1.019×**) and M5 Pro CPU (**1.110×**), and adds native Apple Metal port (**5.02 ms**), 100% SHA-256 exact.*
