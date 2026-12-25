# Recorded results: the network-free engine (frozen v1)

The outputs behind the frozen v1 of the network-free engine (6 October 2026), copied unchanged from the frozen folder
(`<project>\gpu\frozen\kernels_v1_2026-10-06`, its root and `feat/`) and, for two files, from the development repository.
docs/RESULTS.md §19 summarises them; validation/nf/README.md says how to rerun each.

Where they ran. **Desktop**: Windows 11, NVIDIA GeForce RTX 5060 (8 GB), 16 CPU threads, Python 3.13, numba 0.68,
numba-cuda 0.30.4, rbe 0.5.2. **Cloud**: the Linux session that built the corpus (BioNetGen 2 and BNG3 installed).

| File | Script (validation/nf/) | Where | Content |
|---|---|---|---|
| `results_feature_check.txt` | `feature_check.py` | desktop | CPU = GPU on the feature models; icore regression; GPU against exact SSA (rbe 0.5.2) |
| `results_ssa_check.txt` | `ssa_check.py --gpu` | desktop | every run of the day, appended; the last three blocks (13:34–13:35) are the frozen v1 |
| `results_lazy_scan.txt`, `lazy_scan.json` | `lazy_scan.py` | desktop | the lazy model on 751 corpus models |
| `results_speed_bench.txt`, `speed_bench.json` | `speed_bench.py` | desktop | GPU and CPU against NFsim, 100 largest models |
| `results_icore_check.txt` | `icore_check.py --parts 1` | desktop, 5 October | dense core, linear and indexed pick: identity (development repository) |
| `results_we_lazy_validate.txt` | `we_lazy_validate.py --device gpu` | desktop, 4 October | lazy weighted ensemble against plain simulation (development repository) |
| `net_check.json` | `net_check.py --corpus` | cloud | the Rust engine against BioNetGen 2's network, 803 models (parameters from `expr`) |
| `results_net_check_20261017.txt`, `net_check_20261017_features.json`, `net_check_20261017_energy.json` | `net_check.py --corpus`; `net_check.check(..., by_value=True)` on `nf_energy.zip` | cloud, 17 October (main 37bf490, rbe 0.6.0-dev.2) | recount with energy patterns: 758 of 803 exact (the 88 networks kept in the repository rerun, the rest carried from `net_check.json`) |
| `front_check_bng2.json`, `front_check_bng3.json`, `front_check_bng3fix.json` | `front_check.py` (frozen folder, not ported: needs the original BNGL corpus) | cloud | the BNGL front end: XML from BioNetGen 2, BNG3, BNG3 with its deletion fix, each through the network check |
| `features.json`, `support.json` | corpus survey scripts (frozen folder) | — | the BioNetGen features each corpus model uses; which the engine supports |
| `t_end.json`, `t_end_corpus.json` | — | — | each model's first `simulate` t_end (feature models; whole corpus), read by the scripts |
| `results_nf_speed_current.txt`, `results_nf_speed_current.json` | `nf_speed_current.py` (development repository `gpu/nfengine`, not ported) | desktop, 29 October (package c5719a9 + fn-auto-layout, since merged; RTX 5070 Ti, NFsim 1.14.3) | the v2 manuscript's reading of the speed benchmark against NFsim, 86 models: GPU / NFsim on NFsim's own time, geometric mean 315.3x, median 318.2x, range 14-4,505x; CPU / NFsim 62.5x (VERDICT PASS). The .json is the per-model table behind SI Figure S1 |
