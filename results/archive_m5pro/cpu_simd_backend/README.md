# CPU SIMD backend Recorded Results — Native CPU Integer Backend & SIMD Walker Engine

> **4 Dec 2026:** one feature (two modules) was withdrawn from the package before the public release; its rows, tests and benchmark cases were removed from this record. Every other row is as recorded; the pytest summary lines (`N passed`) still give the original run's totals, which included the removed tests.

Archived raw benchmark, ablation, and test results for the CPU SIMD backend, covering `ezgillespz/_cpu.py` (LLVM CPU integer intrinsics), `ezgillespz/_simd.py` (llvmlite 8-wide SIMD walker), generated-kernel style selection (`style="auto"` with `AUTO_CACHED_EDGES = 256`), compact-kernel partner-delta pre-aggregation, unsigned indices, chunked CPU scheduling, and parallel bin resampling.

## Hardware & Software Environment

- **Machine:** Apple M5 Pro (16 GPU cores, 15 CPU threads used by Numba), `macOS-27.0.1-arm64`
- **Software:** Python 3.14.6, NumPy 2.4.6, Numba 0.68.0, pytest 9.1.1
- **Measured commits:** `main` at `d4dc306` vs the SIMD backend branch at `c7dd4b5`

## File Index

| File | Produced By | What It Contains & What It Means |
|---|---|---|
| `cross_bench_main_cpu.json` / `.txt` | `benchmarks/cross_bench.py --no-gpu` on `main` (`d4dc306`) | Baseline CPU-only crossover benchmark (15 threads, evolved ensembles after 20 pre-segments, ~4,100–6,000 events/walker) across 6 networks (`exmisa` through `metapop_sir_100`). |
| `cross_bench_branch_cpu.json` / `.txt` | `benchmarks/cross_bench.py --no-gpu` on the SIMD backend branch (`c7dd4b5`) | Identical CPU crossover benchmark on this branch (`style="auto"` for generated kernels). |
| `cross_bench_comparison.txt` | Derived from the two raw JSON files above | Side-by-side table comparing `main` vs the SIMD backend branch throughput (M events/s) and speedup ratio for every model and kernel. |
| `ablation_native_cpu.json` / `.txt` | Subprocess ablation (`EZG_NATIVE=1` vs `EZG_NATIVE=0`, 4,096 walkers, best of 3 after warm-up) | Isolates the effect of LLVM CPU integer intrinsics (`_cpu.py`) from the algorithmic/scheduling improvements. Confirms that intrinsics alone are roughly neutral (0.94–1.07×) and the headline gains come from kernel styles, pre-aggregated compact updates, and chunked scheduling. |
| `pytest_simd_m5pro.txt` | `.venv/bin/pytest -v -rs tests/test_backend.py tests/test_clock.py tests/test_engines_cpu.py tests/test_cache_key.py tests/test_growth_we.py tests/test_weighted_ensemble.py tests/test_thinning.py tests/test_gpu.py -k "not we_max_launch_events"` | Full verbose regression log on Apple M5 Pro (CPU + Metal): **136 passed, 31 skipped** (CUDA-only / westpa / Metal-skipped rule tests), **3 deselected, 0 failed**. |

## Summary of Fresh Head-to-Head Results (`d4dc306` vs `c7dd4b5`, 15 CPU threads)

| Model | Rxns | Kernel | `main` (M ev/s) | the SIMD backend branch (M ev/s) | Speedup |
|---|---:|---|---:|---:|---:|
| `exmisa` | 16 | generated | 489.8 | 691.6 | **1.41×** |
| `exmisa` | 16 | compact | 365.9 | 362.8 | 0.99× |
| `exmisa` | 16 | reaction-centred | 308.5 | 375.2 | **1.22×** |
| `erk_activation` | 65 | generated | 348.7 | 463.2 | **1.33×** |
| `erk_activation` | 65 | compact | 240.2 | 429.0 | **1.79×** |
| `erk_activation` | 65 | reaction-centred | 253.2 | 358.9 | **1.42×** |
| `sir_ring_20` | 120 | generated | 199.5 | 317.1 | **1.59×** |
| `sir_ring_20` | 120 | compact | 392.7 | 424.4 | **1.08×** |
| `sir_ring_20` | 120 | reaction-centred | 256.6 | 354.0 | **1.38×** |
| `sir_ring_40` | 240 | generated | 105.0 | 196.4 | **1.87×** |
| `sir_ring_40` | 240 | compact | 335.3 | 310.3 | 0.93× |
| `sir_ring_40` | 240 | reaction-centred | 236.4 | 279.0 | **1.18×** |
| `Motivating_example` | 354 | generated | 69.3 | 140.0 | **2.02×** |
| `Motivating_example` | 354 | compact | 159.9 | 283.3 | **1.77×** |
| `Motivating_example` | 354 | reaction-centred | 120.8 | 142.2 | **1.18×** |
| `metapop_sir_100` | 600 | compact | 323.6 | 296.4 | 0.92× |
| `metapop_sir_100` | 600 | reaction-centred | 210.4 | 205.4 | 0.98× |

### `EZG_NATIVE` Ablation (4,096 walkers, best of 3 after warm-up)

| Model / Kernel | `EZG_NATIVE=1` (M ev/s) | `EZG_NATIVE=0` (M ev/s) | Ratio (ON / OFF) |
|---|---:|---:|---:|
| `fceri_ji/compact` | 165.5 | 167.9 | 0.985× |
| `exmisa/compact` | 346.4 | 369.3 | 0.938× |
| `schlogl/compact` | 551.8 | 554.4 | 0.995× |
| `erk_activation/generated` | 545.2 | 508.7 | 1.072× |

## Reproduction Commands

```bash
# Crossover CPU benchmark (run on main and on the SIMD backend branch)
.venv/bin/python benchmarks/cross_bench.py --no-gpu --out results/cross_bench_branch_cpu.json

# Focused CPU + Metal regression suite
.venv/bin/pytest -v -rs tests/test_backend.py tests/test_clock.py \
    tests/test_engines_cpu.py tests/test_cache_key.py tests/test_growth_we.py \
    tests/test_weighted_ensemble.py tests/test_thinning.py \
    tests/test_gpu.py -k "not we_max_launch_events"
```
