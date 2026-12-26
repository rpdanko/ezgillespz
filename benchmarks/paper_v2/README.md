# Scripts behind the paper's comparisons

These scripts produced the comparisons in `manuscript/ezgillespz_v2.tex` that the other folders of `benchmarks/` do not
cover. They import the package and the models of this repository and write to `results/` (or `EZGILLESPZ_RESULTS`).

The recorded results were taken in November and December 2026 with the versions named in each file's header, some of them
with the development copy of the kernels. The scripts here are the same measurements with their imports, paths and
headers changed to run from this repository, so a new run times the current package, not the recorded version.

| Script | Question | Recorded result | Needs |
|---|---|---|---|
| `pssalib_bench.py` | pSSAlib (SPDM, PSSA-CR) against the compact kernel on eight networks | `archive_paper_v2/results_pssalib_pinned_full.txt`, `archive_review_2026-11/results_pssalib_pssacr.txt` | pSSAlib 2.0.0 (`--pssalib`; `--wsl` on Windows) |
| `jump_bench.py` | JumpProcesses.jl (CPU aggregators and its GPU kernel) on the same networks | `archive_review_2026-11/results_jump_bench.txt` | Julia; `julia --project=jp jp/setup.jl` once |
| `kappa_native.py` | KaSim's own example models, written into BNGL by `ka2bngl.py`: same law first, then speed | `archive_review_2026-11/results_kappa_native_check.txt`, `..._speed.txt` | KaSim 4.1.3.1 (`KASIM`), the `examples/` folder of KappaTools v4.1.3.1 (`KAPPA_EXAMPLES`), BioNetGen, perl |
| `kappa_bench.py` | KaSim on the FceRI, EGFR, BCR and TCR models | `archive_review_2026-11/results_kappa_bench_tools.txt` | KaSim; `ka_translate.py`'s needs |
| `kasim_h2h.py` | Do this package, KaSim and NFsim agree in law? | `archive_review_2026-11/results_kasim_h2h_check.txt` | KaSim, NFsim; `ka_translate.py`'s needs |
| `h2h_nfsim.py` | The graph store against NFsim on gelation models, outputs compared as well as speed | `archive_paper_v2/results_h2h_nfsim.txt` | NFsim, GPU |
| `nfsim_throughput.py` | NFsim's trajectories per hour, measured to the end time instead of extrapolated | `archive_review_2026-11/results_nfsim_throughput.txt` | NFsim |
| `nf_speed_current.py` | The network-free engine against NFsim on the corpus: the summary over recorded runs (no simulation) | `archive_nf/results_nf_speed_current.txt` | none |
| `rulemonkey_bench.py` | RuleMonkey on the same corpus models | `archive_jrf_2026-12/rulemonkey/` | bngsim 0.19.0, NFsim |
| `exmisa_flip_rate.py` | Does single precision change the ExMISA switching rate? | `archive_review_2026-11/results_exmisa_flip_rate.txt` | GPU |
| `fig5_walkers.py` | Throughput against the number of trajectories, to the memory limit | `archive_jrf_2026-12/fig5/` | GPU |

NFsim is found in the `bionetgen` Python package, or set `NFSIM` to its path. RuleMonkey's environment usually
needs `NFSIM` set. Each script's docstring gives the protocol,
the checks and the pass rule; most take `--smoke`.

Helpers: `_common.py` (paths), `nfsim_gel.py` (NFsim on the scaled gelation models), `ka2bngl.py` (Kappa to BNGL),
`ka_translate.py` (BioNetGen XML to Kappa, with `bng_referee.py` and `nf_corpus_check.py`), `jp/` (the Julia project).
`ka_translate.py` calls `truml_py3/`, a modified copy of [TRuML](https://github.com/lanl/TRuML) (commit 32906bf, ported to
Python 3; BSD-3, see its `LICENSE.md`), in an environment with pyparsing 3.3.3, networkx 3.7 and deepdiff 9.2.1. On
Windows it runs under WSL (`KAPPA_WSL_PY`: the Python to use there).
