# Results behind the paper's comparisons, November 2026

Results files the paper cites, as recorded. Each header names the kernel version and the machine; unless it says
otherwise the machine is a Ryzen 7 9700X (16 threads) with an RTX 5070 Ti, Windows 11. The scripts are in
`benchmarks/paper_v2/` except where noted.

| File | Question | Verdict | Script |
|---|---|---|---|
| `results_exmisa_flip_rate.txt` | Does single precision change ExMISA's switching rate? 1,000,000 trajectories | PASS: single precision x1.121 (95% CI 1.107-1.136), 64-bit fixed point x0.9999 | `exmisa_flip_rate.py` |
| `results_jump_bench.txt` | JumpProcesses 9.31 (DirectCR, RSSACR, SortingDirect, GPU kernel) against our CPU kernel | PASS; Motivating_example did not import | `jump_bench.py` |
| `results_pssalib_pssacr.txt` | pSSAlib's PSSA-CR and SPDM against the compact kernel | conversion check passed on every model; PSSA-CR slower than SPDM throughout | `pssalib_bench.py` |
| `results_kappa_native_check.txt`, `results_kappa_native_speed.txt` | KaSim's own example models: law first, then speed | law PASS on all 47 groups; 39 timed: GPU / KaSim geometric mean 237, CPU / KaSim 36 | `kappa_native.py` |
| `results_kappa_bench_tools.txt` | KaSim on the FceRI, EGFR, BCR and TCR models | FAIL only on BCR x0.1 (did not run) | `kappa_bench.py` |
| `results_kasim_h2h_check.txt` | Do this package, KaSim and NFsim agree in law? | TCR and BRAF V600E agree (largest z 1.87); VERDICT FAIL on coverage: 3 models did not run or translate | `kasim_h2h.py` |
| `results_nfsim_throughput.txt` | NFsim's trajectories per hour, measured against those computed from its CPU time | measured / computed geometric mean 0.915 on 29 models; VERDICT FAIL on coverage: 2 models failed, 3 outside 0.5-2 | `nfsim_throughput.py` |
| `results_rule_vs_compact_layout.txt` | Rule-level against compact kernel with only the memory layout changed | PASS: the layout is the cause | not included |
| `results_tcr_dict_growth.txt` | How large does the TCR species dictionary grow? | a measurement, no pass rule | not included |
| `results_e1_span.txt` | The waiting time across a segment boundary | PASS | not included |
