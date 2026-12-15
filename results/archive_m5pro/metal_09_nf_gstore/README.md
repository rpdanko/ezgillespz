# Metal port step 9 Recorded Results — Native Apple Metal Port for Network-Free `gstore` Gelation Engine (9/9)

Archived raw Apple M5 Pro Metal-vs-CPU benchmarks, branch-isolated pytest logs, and NVIDIA CUDA RTX 2080 Ti verification excerpts for **Metal port step 9** (built on Metal step 1).

## Hardware & Software Environments

- **Apple Silicon (Metal & CPU):** Apple M5 Pro (16 GPU cores, 15 CPU threads used by Numba, Metal 4), `macOS-27.0.1-arm64`, Python 3.14.6, NumPy 2.4.6, Numba 0.68.0, `rbe` 0.6.0-dev.1, pytest 9.1.1
- **NVIDIA CUDA Verification Cluster:** NVIDIA GeForce RTX 2080 Ti (CC 7.5, 68 SMs), Linux, Python 3.11.10, NumPy 2.4.6, Numba 0.68.1, numba-cuda 0.30.4
- **Measured commit:** Metal step 9 (`2aaf46f`)

## File Index

| File | Produced By | What It Contains & What It Means |
|---|---|---|
| `bench_nf_gstore.json` / `.txt` | Metal (`base+uf+coop`) vs 15-core M5 Pro CPU (`base+uf`) benchmark across 4 gelation workloads (3 repeats after warm-up) | Raw median run times, event totals, throughputs (M events/s), speedups (**0.98×–2.78×** vs 15-core CPU), and bit-exact parity (`EV`, `MX`, `S`, `NUL`, `DRW`) across `ft_tlbr` (`x1`, `x10`) and `edg_branched_polymer` (`x10`, `x100`). |
| `pytest_metal_09_m5pro.txt` | `PYTHONPATH=... pytest -v -rs tests/test_metal_nf_gstore.py tests/test_gstore.py` | Branch-isolated local pytest output on Apple M5 Pro (**39 passed, 0 failed**), verifying all 5 variants (`base`, `base+uf`, `base+delta+coop`, `base+uf+coop`, `leaf+delta+uf+coop`), `EZG_GSTORE_COMPACT` in `{0, 1}`, poisoned-pool multi-run `tau ∈ {0.0, -0.0, -1.0, >0}`, and extreme `bits ∈ [-35, 121]`. |
| `cuda_rtx2080ti_test_gstore_excerpt.txt` | Excerpt from Slurm job `58112989` on RTX 2080 Ti (`g003`) | Confirms **23/23 `tests/test_gstore.py` passed** on NVIDIA CUDA with 0 regressions. |

## Summary of Fresh M5 Pro Benchmarks (`gstore` Metal `base+uf+coop` vs 15-Core CPU `base+uf`)

| Model (Scale) | Walkers | Variant | 15-Core CPU (M ev/s) | Metal (M ev/s) | Speedup | Bit-Exact Parity |
|---|---:|---|---:|---:|---:|---|
| `ft_tlbr (x1)` | 4,096 | `base+uf+coop` | 15.38 | 42.78 | **2.78×** | **EXACT** |
| `edg_branched_polymer (x10)` | 2,048 | `base+uf+coop` | 8.38 | 16.60 | **1.98×** | **EXACT** |
| `ft_tlbr (x10)` | 4,096 | `base+uf+coop` | 16.90 | 32.46 | **1.92×** | **EXACT** |
| `edg_branched_polymer (x100)` | 512 | `base+uf+coop` | 8.85 | 8.71 | **0.98×** | **EXACT** |

*(At `edg_branched_polymer x100` with `n=512`, the ensemble is below full GPU saturation; Metal stays at parity with 15 CPU cores while running >5× faster than the initial port.)*

## Reproduction Commands

```bash
.venv/bin/pytest -v -rs tests/test_metal_nf_gstore.py tests/test_gstore.py
```

## 3-Platform Paired AB/BA Throughput Verification (CPU + Apple Metal + CSB CUDA GPU)

Paired AB/BA throughput and SHA-256 parity verification across **CSB cluster NVIDIA CUDA GPU (RTX 2080 Ti / GTX 1080 Ti)**, **CSB Intel Xeon Gold 5218 CPU**, **Apple M5 Pro Metal**, and **Apple M5 Pro CPU** (2 rounds × 3 repeats, isolated subprocesses against `main`).

| Workload | CSB CUDA GPU (`main` → this step) | CSB Xeon CPU (`main` → this step) | M5 Pro Metal (`main` → this step) | M5 Pro CPU (`main` → this step) | Parity |
|---|---|---|---|---|---|
| `nf_gstore/tlbr_sol_L20` | 2.51 → 2.55 M/s (1.013×) | 0.80 → 0.81 M/s (1.008×) | 6.09 M/s (new) | 9.29 → 9.35 M/s (1.006×) | **EXACT** |

*Consistent >=1.00× parity/gain on CSB RTX 2080 Ti CUDA (**1.013×**), CSB Xeon CPU (**1.008×**), and M5 Pro CPU (**1.006×**), plus native Apple Metal port (**6.09 M ev/s**), 100% SHA-256 exact.*
