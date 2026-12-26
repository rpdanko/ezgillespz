# Sources for the manuscript, December 2026

Files the manuscript cites that were not yet in the repository. Copied as recorded; no new measurement.

## egfr_nfsim_slowdown/

Why NFsim's time per event on EGFR rises from x0.01 to x1 (manuscript introduction, SI S5.11).

- `results_egfr_nfsim_slowdown.txt`, `.json`: run 5 Dec 2026, desktop (AMD, 16 threads),
  NFsim 1.14.3 as distributed with BioNetGen 0.8.7, one NFsim process at a time, seeds 101 and 202.
- `egfr_nfsim_slowdown.py`: the script, with the pre-registered decision rules in its docstring.

## speed_bench_rtx5070ti_c5719a9_fnlayout/

Per-model speed bench behind Section 4.1's events-per-trajectory sentence (Q14): run
`rtx5070ti_c5719a99a88c+fnlayout`, 20-21 Oct 2026, RTX 5070 Ti, package c5719a9 with the functional-rate layout patch.

- `speed_bench.json`: per model, the engine's `events_per_traj` and NFsim's `reactions_per_run` over simulated time `T`
  (NFsim runs cut to about 2e7 events; extrapolated rows are flagged).
- `results_speed_bench.txt`: the run's summary table.
- `19oct_speed_bench.json`, `quiet_speed_bench.json`: the 19 Oct run of the same commit and the quiet rerun of 22 Oct,
  read by `benchmarks/paper_v2/nf_speed_current.py` to rebuild `../archive_nf/results_nf_speed_current.txt`.

## Files behind the review questions


These are copies of the results files behind J. R. Faeder's review questions (Q9, Q12, Q16, Section 6). Each was copied unchanged on 4 Dec 2026 (two on 5 Dec)
from the project's folders on the desktop (Ryzen 7 9700X + RTX 5070 Ti, Windows 11). The one exception is
`sbml/results_dsmts_n1000000_cpu_m1pro.json`, which was renamed. Each header names the package commit and the machine
it ran on.

| File | Backs | Package | Origin (under `<project>\gillespie`) |
|---|---|---|---|
| `stimulus/results_net_stim.txt`, `.json` | Q9 from-stimulus throughput, eight networks (VERDICT PASS) | afb31c4 | `jim1203/stimulus/` |
| `cpubisect/results_cpubisect.txt` | Q9 compact CPU throughput at c5719a9 / cf4d240 / afb31c4 on the same evolved pools, 3 rounds interleaved (VERDICT JUDGE by the letter: afb31c4 does not reproduce net_stim's CPU rows; no copy is slower) | c5719a9, cf4d240, afb31c4 | `jim1203/cpubisect/` (script `cpubisect.py`, pre-registration in its docstring) |
| `gpubisect/results_gpubisect.txt` | Q9 GPU compact and species-centred throughput at c5719a9 / cf4d240 / afb31c4, and afb31c4 with c5719a9's compact defaults, same evolved pools, 1,000-256,000 walkers, 3 rounds interleaved (VERDICT H-REAL: afb31c4 / c5719a9 >= 1.10 on 6 of 8 networks; added 5 Dec 2026) | c5719a9, cf4d240, afb31c4 | `jim1203/gpubisect/` (script `gpubisect.py`, pre-registration in its docstring) |
| `net5_rtx5070ti_c5719a9/results_net5.txt`, `.json` | the SI table's run (start and evolved, CPU, bngsim, GPU on the RTX 5070 Ti); added 4 Dec 2026 | c5719a9 | `bench_suite/runs/rtx5070ti_c5719a99a88c/` (run 19 Oct 2026) |
| `speed_pr92/results_speed_pr92.txt` | release check of 3 Dec 2026: 2448e01 vs the proposed change, CPU 16,384 and GPU 64,000 evolved walkers, ~1 s windows (3 Dec 2026) | 2448e01, 83dca1b | `speed_pr92_20261203/` |
| `fig5/results_fig5_walkers.txt`, `.json` | Figure 5, Schlögl, GPU vs CPU from 768 walkers to the memory limit (262,144,000 walkers, stopped by host RAM) | afb31c4 | `jim1203/fig5/` (script `fig5_walkers.py`) |
| `layout7/results_layout7.txt`, `.json` | Q12 rule-level vs compact at every layout, amendment 1 (VERDICT JUDGE H70) | afb31c4 | `jim1203/layout7/` |
| `layout7/results_check_chunks.txt` | Q12 cause of the first run's FAIL I1: launch count, not layout (PASS) | afb31c4 | same |
| `layout7/results_layout7_run202724_FAIL.txt`, `.json` | Q12 first run, FAIL I1; its numbers are not the rule's numbers | afb31c4 | same |
| `c4b_control/results_rule_vs_compact_layout.txt`, `_time.json` | the C4b control whose 70.0 M events/s figure is withdrawn (Q12) | fcb0695 | `gpu/nfengine/` |
| `tlbr/results_tlbr_subgel.txt` | Q16 sub-gel TLBR, network-free engine vs NFsim on the desktop (PASS) | afb31c4 | `jim1203/tlbr/` |
| `tlbr/results_tlbr_gstore.txt` | Q16 sub-gel TLBR, graph store vs NFsim, J. R. Faeder's protocol (PASS) | afb31c4 | same |
| `tlbr/results_tlbr_nfsim_long.txt` | Q16 sub-gel TLBR, NFsim with -sim 12,000 / 2,000 instead of 40, engine side from `results_tlbr_subgel.txt` (PASS; added 5 Dec 2026) | afb31c4 | `jim1203/tlbr/` (script `tlbr_nfsim_long.py`) |
| `gstore_h2h/results_h2h_nfsim.txt` | Q16 graph store vs NFsim on the gel models, 1 Nov 2026 (PASS) | gstore 6 (before merge) | `gstore/` |
| `sbml/results_dsmts_n1000000_gpu.txt`, `.json` | §6 item 1, DSMTS 1–39 on the GPU, n = 10^6 | cf4d240 | `jim1203/sbml_env/` |
| `sbml/results_dsmts_n1000000_cpu_m1pro.json` | §6 item 1, the M1 Pro CPU run that the GPU run matches case by case | 014c7a6 | `benchmarks/dsmts/results_dsmts_n1000000_cpu.json` on cf4d240 |
| `sbml/results_biomodels_compare_desktop.txt`, `.json` | §6 item 2, curated SBML set, all tools | cf4d240 | `jim1203/sbml_env/` |
| `sbml/results_biomodels_compare_desktop_gpufill.txt`, `.json` | §6 item 2, GPU re-time of Kholodenko, Markevich, Schoeberl | cf4d240 | same |
| `rulemonkey/results_rulemonkey_bench_rerun4_partial.txt`, `.json` | RuleMonkey 3.13.0 (bngsim 0.19.0) vs NFsim and ezgillespz on the C6(a) subset: 10 of 31 models before the run was stopped, 9 timed (VERDICT PARTIAL; RuleMonkey / NFsim geo 0.28, GPU / RuleMonkey ~1,000x, CPU / RuleMonkey ~220x; added 9 Dec 2026) | c5719a9 (reference rows) | `external_bench/` |
| `rulemonkey/results_rm_testset_0.19.0.txt`, `_trunc.txt` | RuleMonkey's own NFsim test set with the same setup: 53 of 70 PASS, 16 of the 17 FAILs on zero-variance references; second file reruns the 17 with truncated seeds (added 9 Dec 2026) | - | `external_bench/` (script `rm_testset.py`) |
