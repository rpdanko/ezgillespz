# Recorded results (RTX 5060 machine)

The outputs of the original runs, copied unchanged from the development repository. Machine: Windows 11, NVIDIA GeForce
RTX 5060 (8 GB), 16 CPU threads; Python 3.13 (3.14 for `results.*` and `results_precise.*`), numba 0.68,
numba-cuda 0.30.4, numpy 2.4.6, bngsim 0.16.0. docs/RESULTS.md summarises them.

| File | Script | Content |
|---|---|---|
| `results.txt/.json` | ssa_bench v1 | single-precision register kernel, ExMISA |
| `results_precise.json` | ssa_bench v2 | precision study (the `.txt` holds only the first lines of a later aborted run) |
| `results_net.txt/.json` | net_bench v3 | reaction-centred kernel (bngsim port) vs bngsim |
| `results_net2.*` | net_bench | optimised reaction-centred kernel |
| `results_net3.*` | net_bench | first species-centred kernel |
| `results_net4.*` | net_bench v4 | species-centred kernel before/after the bitmap-scan change; start vs evolved |
| `results_net5.*` | net_bench v5 | reaction-centred, species-centred and compact kernels vs bngsim, 8 networks |
| `results_diag.*` | diag_bench | diversity vs evolved state |
| `results_cost.*` | cost_bench | stages of an event; lockstep waiting |
| `results_cross.*` | cross_bench | generated-code kernel crossover |
| `results_we_validate_gpu.txt` | we_validate | weighted ensemble vs exact answers |
| `results_we_bench_gpu/cpu.*` | we_bench | time per part of a WE iteration |
| `results_functions*_gpu/cpu.txt` | fn_validate | functional rate laws, four rounds (4 = final) |
| `results_fast.txt` | fast_bench | launch-time model |
| `results_index.txt`, `results_index2.txt` | index_bench | unsigned indices (index2: rerun of three models on an idle machine) |
| `results_rule.txt` | rule_bench | rule-level kernel as first ported |
| `results_rule_cost.txt` | rule_cost | stages and candidate fixes |
| `results_rule_gpu.txt`, `results_rule_gpu2.txt` | rule_gpu | step-by-step GPU review |
| `results_coop.txt` | coop_bench (development repository) | a group of lanes per walker |
| `results_rssa_check.txt` | rssa_check (development repository) | partner-update work by copy number; measured on a CPU (operation counts, not times) |
| `results_refill.txt`, `results_refill2.txt` | refill_bench (development repository) | scheduling walkers: lane refill and sort order |
| `results_compact_variants.txt`, `results_compact_variants2.txt` | compact_variants_bench (scratch version) | compact kernel options: layouts, unsigned indices, sorted slots |
| `results_we_rule.txt` | we_rule_bench | weighted-ensemble loop with the rule-level engine vs compact |
| `results_tools.txt` | tools_bench | NFsim (1.14.3, from bionetgen 0.8.7), bngsim and our kernels on the same models and window |
| `results_westpa_compare.txt` | westpa_compare (wecmp_run, summarise, wecmp_ours, we_rule_bench, wecmp_check) | the whole loop: WESTPA + bngsim / NFsim against ours, same 2 cores (Linux sandbox on this machine, Python 3.10, WESTPA 2022.16); same-answer checks |
| `results_voronoi.txt` | westpa_compare (voronoi_ours, voronoi_compare) | adaptive Voronoi bins: 96 GPU runs against 240,000 plain trajectories; time per iteration to 300 centres, GPU and CPU |
| `results_voronoi_replay.txt` | westpa_compare (voronoi_replay) | 16 WESTPA runs replayed through our adaptive Voronoi bins (in the development repository: `westpa_compare/voronoi_runs/replay_desktop.txt`) |
| `error_log.txt` | — | numba-cuda / numpy 2.5 failure (docs/KNOWN_ISSUES.md #1) |
| `install_log.txt`, `install_net_log.txt` | — | environment set-up logs |
