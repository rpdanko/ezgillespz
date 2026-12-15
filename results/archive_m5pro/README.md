# Recorded results (Apple M5 Pro machine)

The Metal-backend runs on this machine: macOS 27, Apple M5 Pro (16 GPU cores, Metal 4), 16 CPU threads, Python
3.14.6, numba 0.68, numpy 2.4.6. `docs/RESULTS.md` §10 summarises them; `docs/KNOWN_ISSUES.md` §17 records the one
behavioural difference from the CUDA path (MSL has no double precision, so the segment clock is float32).

| File | Script | Content |
|---|---|---|
| `bench_metal.txt` | `benchmarks/bench_metal.py` | the three GPU kernels against the CPU on eight published networks |
| `results_we_validate_gpu.txt` | `validation/we_validate.py --device gpu` | weighted ensemble against exact answers (birth–death probabilities, Schlögl flux) |

Regenerate with:

```bash
.venv/bin/python benchmarks/bench_metal.py --walkers 32768 \
    --models exmisa,erk_activation,Motivating_example,birth_death
.venv/bin/python benchmarks/bench_metal.py --walkers 32768 \
    --models fceri_ji,egfr_net,multisite_phos,fceri_gamma --append
.venv/bin/python validation/we_validate.py --device gpu
```

Note the walker counts: the second run appends to the file, and `--append` is what keeps both halves in one table.
Below about 4,000 walkers the GPU is no longer full and the speed-ups fall to 0.8–1.5× (the same effect the
RTX 5060 tables in `../archive_rtx5060/` show).