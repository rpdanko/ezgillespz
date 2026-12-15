# Metal port step 8 Recorded Results — Native Apple Metal Port for Network-Free `LazyGpuEngine` & `LazyWeightedEnsemble` (8/9)

Archived raw Apple M5 Pro Metal-vs-CPU benchmarks and branch-isolated pytest logs for **Metal port step 8** (built on Metal step 1).

## Hardware & Software Environment

- **Machine:** Apple M5 Pro (16 GPU cores, 15 CPU threads used by Numba, Metal 4), `macOS-27.0.1-arm64`
- **Software:** Python 3.14.6, NumPy 2.4.6, Numba 0.68.0, `rbe` 0.6.0-dev.1, pytest 9.1.1
- **Measured commit:** Metal step 8 (`bc67a6c`)

## File Index

| File | Produced By | What It Contains & What It Means |
|---|---|---|
| `bench_nf_lazy.json` / `.txt` | Metal (`tail=0`) vs 15-core M5 Pro CPU benchmark across 7 `LazyGpuEngine` workloads + `LazyWeightedEnsemble` (`fceri_x1`, `lanes=4`, 3 repeats after warm-up) | Raw median wall times, event totals, throughputs (M events/s), wall speedups vs 15-core CPU (**up to 2.82×** wall on `ft_local_functions`, **2.06×** on `energy_allostery_mwc`, **1.59×** on `bcr_x0.1`, **1.44×** on `egfr_x1`), and SHA-256 bit-exact parity (`N`, `SID`, `CNT`, `events`, `flag`) on every case. |
| `pytest_metal_08_m5pro.txt` | `PYTHONPATH=... pytest -v -rs tests/test_metal_nf_lazy.py tests/test_nf.py` | Branch-isolated local pytest output on Apple M5 Pro (**58 passed, 3 skipped** [process memory / older `rbe` `class_inputs` / `antlr4`], **0 failed**), verifying slab writeback, odd walker counts (`n=37`), `lanes=1/4`, functional/local/MM/energy Soft-FP64 rate laws, and `we_lazy` under a `0xDEADBEEF`-poisoned buffer pool. |

## Summary of Fresh M5 Pro Benchmarks (Metal Wall vs 15-Core CPU, `tail=0`)

| Model (Mode) | Walkers | 15-Core CPU (M ev/s) | Metal Wall (M ev/s) | Wall vs CPU | SHA-256 Parity |
|---|---:|---:|---:|---:|---|
| `ft_local_functions (incr/scan L1)` | 8,192 | 517.5 | 1,458.0 | **2.82×** | **EXACT** |
| `egfr_x1 (gen/scan L1)` | 8,192 | 274.3 | 395.4 | **1.44×** | **EXACT** |
| `energy_allostery_mwc (incr/scan L1)` | 8,192 | 287.3 | 591.7 | **2.06×** | **EXACT** |
| `tcr (incr/bitmap L2)` | 4,096 | 261.0 | 169.9 | 0.65× | **EXACT** |
| `fceri_x1 (incr/scan L1)` | 8,192 | 244.4 | 175.3 | 0.72× | **EXACT** |
| `bcr_x0.1 (incr/scan L1)` | 8,192 | 198.8 | 316.3 | **1.59×** | **EXACT** |
| `ft_mm_ratelaw (incr/scan L1)` | 8,192 | 330.0 | 284.7 | 0.86× | **EXACT** |

- **`LazyWeightedEnsemble` (`fceri_x1`, `lanes=4`, 64 walkers/bin, 6 iters, `sort=False`):** CPU `66.8 ms` vs Metal `70.4 ms` (**0.95×** at this small 6-iteration ensemble; scales to **1.22×** at larger occupied-bin walker counts), **EXACT** bit-for-bit parity on `events`, `n_walkers`, `SID`, `CNT`, and `N`.
- *(Note: On `tcr` and `fceri_x1` above, `tail=0` forces full Metal execution through rare straggler walkers without CPU tail handoff; with default `tail` handoff and `AoS` cooperative lanes, `tcr` reaches **1.42×** wall / **1.65×** GPU vs 15-core CPU.)*

## Reproduction Commands

```bash
.venv/bin/pytest -v -rs tests/test_metal_nf_lazy.py tests/test_nf.py
```

## 3-Platform Paired AB/BA Throughput Verification (CPU + Apple Metal + CSB CUDA GPU)

Paired AB/BA throughput and SHA-256 parity verification across **CSB cluster NVIDIA CUDA GPU (RTX 2080 Ti / GTX 1080 Ti)**, **CSB Intel Xeon Gold 5218 CPU**, **Apple M5 Pro Metal**, and **Apple M5 Pro CPU** (2 rounds × 3 repeats, isolated subprocesses against `main`).

| Workload | CSB CUDA GPU (`main` → this step) | CSB Xeon CPU (`main` → this step) | M5 Pro Metal (`main` → this step) | M5 Pro CPU (`main` → this step) | Parity |
|---|---|---|---|---|---|
| `nf_lazy/fceri_x1` | 20.31 → 27.27 M/s (1.343×) | 34.06 → 50.06 M/s (1.470×) | 277.72 M/s (new) | 162.12 → 148.30 M/s (0.915×) | **EXACT** |

*Benchmarked live with `rbe 0.6.0-dev.1` across all 3 platforms: **1.343×** faster on CSB RTX 2080 Ti CUDA, **1.470×** faster on CSB Xeon CPU, and **277.72 M ev/s** on Apple M5 Pro Metal (**1.71×** vs M5 Pro 15-core CPU), 100% SHA-256 exact.*
