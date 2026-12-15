# Results files cited by the v2 manuscript and SI

Copies of the results files that `manuscript/ezgillespz_v2.tex` and `ezgillespz_v2_si.tex` cite in their `% src:`
notes and that were not yet in the repository (EDITING_POINTS.md, Release). Each file is copied unchanged from the
project's research folders on 29 Nov 2026; each header names the kernel copy it ran and the machine. Where several
runs left a file of the same name, the copy is from the paper's suite run `rtx5070ti_c5719a99a88c` (package c5719a9,
desktop Ryzen 7 9700X + RTX 5070 Ti). The two `repro_hash` files are renamed by their run.

Files from the Apple M5 Pro (the raw Metal benchmark output) are not here; they belong in `../archive_m5pro`.

| File | Backs | Origin (under the project folder) |
|---|---|---|
| `repro_hash_rtx5070ti_c5719a99a88c-smoke.txt` | trajectory fingerprints, suite smoke run at c5719a9 (Methods, versions) | `bench_suite/runs/rtx5070ti_c5719a99a88c-smoke/repro_hash.txt` |
| `repro_hash_rtx5070ti_f89284f4605d-smoke.txt` | same fingerprints at f89284f (default kernels unchanged) | `bench_suite/runs/rtx5070ti_f89284f4605d-smoke/repro_hash.txt` |
| `results_bng_referee_cloud.txt` | BioNetGen SSA as referee against NFsim (SI si:referee) | `bench_suite/results_bng_referee_cloud.txt` |
| `results_c97_we_tail_r4096_gpu.txt` | weighted-ensemble tail probabilities (Discussion) | `c97_we_tail/results_c97_we_tail_r4096_gpu.txt` |
| `results_check_coop.txt` | graph store identity/law checks | `gstore/results_check_coop.txt` |
| `results_check_fallback.txt` | graph store identity/law checks | `gstore/results_check_fallback.txt` |
| `results_check_gstore.txt` | graph store identity/law checks | `gstore/results_check_gstore.txt` |
| `results_check_netexact.txt` | rate-constant rounding / thinning | `c80_rounding/results_check_netexact.txt` |
| `results_check_thinport_v2.txt` | thinning laws B1-B4 | `c80_rounding/results_check_thinport_v2.txt` |
| `results_ci_overlap.txt` | which network-free speed rows are current | `bench_suite/runs/rtx5070ti_c5719a99a88c+fnlayout/results_ci_overlap.txt` |
| `results_coop_rule_bench.txt` | TCR species per walker (note in Results) | `gpu/results_coop_rule_bench.txt` |
| `results_e1_choice_check_cloud.txt` | fixed-point reaction choice | `theory/ref/results_e1_choice_check_cloud.txt` |
| `results_e1_size_cloud.txt` | fixed-point rounding sizes | `theory/ref/results_e1_size_cloud.txt` |
| `results_e2_size_cloud.txt` | fixed-point rounding sizes | `theory/ref/results_e2_size_cloud.txt` |
| `results_egfr_lanes_check.txt` | per-rule scale, EGFR x1 rerun | `c80_rounding/results_egfr_lanes_check.txt` |
| `results_fast_small.txt` | GPU/CPU crossing on small ensembles | `bench_suite/runs/rtx5070ti_c5719a99a88c/results_fast_small.txt` |
| `results_functions10_cpu.txt` | functional rate laws | `bench_suite/runs/rtx5070ti_c5719a99a88c/results_functions10_cpu.txt` |
| `results_gpu_swap_check.txt` | GPU = CPU after the GPU swap | `gpu/results_gpu_swap_check.txt` |
| `results_h2h_nfsim.txt` | graph store against NFsim (Table gel) | `gstore/results_h2h_nfsim.txt` |
| `results_nf_corpus_check.txt` | network-free engine against NFsim in law, 84 models | `bench_suite/runs/rtx5070ti_c5719a99a88c/results_nf_corpus_check.txt` |
| `results_nf_miss_fraction.txt` | first miss-fraction run (undercounted; not quoted) | `gpu/nfengine/results_nf_miss_fraction.txt` |
| `results_nf_miss_fraction_fresh.txt` | dictionary miss fractions (Results, SI si:tcrdict) | `gpu/nfengine/results_nf_miss_fraction_fresh.txt` |
| `results_nfsim_profile.txt` | NFsim profile (SI si:profile) | `external_bench/results_nfsim_profile.txt` |
| `results_profile_cost_reread.txt` | GPU event cost split | `bench_suite/runs/rtx5070ti_c5719a99a88c/results_profile_cost_reread.txt` |
| `results_pssalib_pinned_full.txt` | Table pssalib | `external_bench/results_pssalib_pinned_full.txt` |
| `results_pysb_gpu_ssa.txt` | PySB GPU_SSA does not compile | `external_bench/results_pysb_gpu_ssa.txt` |
| `results_rate_shift.txt` | per-rule scale (SI si:perrule) | `gpu/results_rate_shift.txt` |
| `results_speed_thinport_table.txt` | thinning speed | `c80_rounding/results_speed_thinport_table.txt` |
| `results_tcr_bench.txt` | TCR against NFsim | `bench_suite/runs/rtx5070ti_c5719a99a88c/results_tcr_bench.txt` |
| `results_tcr_bench_lanes8.txt` | TCR with 8 GPU threads per trajectory | `bench_suite/runs/rtx5070ti_c5719a99a88c/results_tcr_bench_lanes8.txt` |
| `results_tcr_vs_nfsim.txt` | TCR: 897,627 species | `gpu/results_tcr_vs_nfsim.txt` |
