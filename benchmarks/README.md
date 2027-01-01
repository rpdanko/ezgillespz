# Benchmarks

Every measurement in [docs/RESULTS.md](../docs/RESULTS.md) comes from a script here (or in `../validation/`). Run them
from the repository root; each writes `results/<name>.txt` (and usually `.json`) and, on failure,
`results/error_log.txt`. Set `EZGILLESPZ_RESULTS` to write somewhere else.

Most scripts take `--quick` (smaller sizes) or `--smoke` (tiny sizes, for testing the script itself), `--device` /
`--gpu` (GPU index or part of its name; default: a name containing "5060", else GPU 0) and `--max-launch-seconds`
(default 1: keeps each GPU launch under the Windows display watchdog). Keep the machine idle during GPU runs.

| Script | Question it answers | Typical time (RTX 5060) | Needs |
|---|---|---|---|
| `ssa_bench.py` | Is single precision good enough to choose the reaction? (ExMISA; f64 / int64 / f32 variants) | 5 min | GPU |
| `net_bench.py` | Network-aware kernels vs bngsim on 8 networks, from the start and from evolved states | 30–60 min | GPU, bngsim |
| `diag_bench.py` | Why are evolved states slower on the GPU — diversity or the state itself? | 5–10 min | GPU |
| `cost_bench.py` | Where does the compact kernel spend an event; how much is lost to lockstep waiting? | 5–10 min | GPU |
| `cross_bench.py` | Up to what size does the generated-code kernel beat the general ones? | 10–15 min | GPU |
| `fast_bench.py` | How long does a launch take when walkers fire at different rates? | 5 min | GPU |
| `index_bench.py` | What do unsigned array indices gain (compact kernel, CPU and GPU)? | 10 min | — |
| `we_bench.py` | Where does a weighted-ensemble iteration spend its time at 30,000 walkers? | 5 min | — |
| `we_rule_bench.py` | The weighted-ensemble loop with the rule-level engine vs the compact engine, 1,000–30,000 walkers, two segment lengths | 30–60 min | — |
| `rule_bench.py` | Rule-level kernel vs compact kernel on FcεRI / EGFR / BCR | 10 min | — |
| `rule_cost.py` | Where does the rule-level kernel spend an event; what do the candidate fixes change? | 20 min | — |
| `rule_gpu.py` | The rule-level kernel's GPU port changed one step at a time | 15–20 min | GPU |
| `rebop_bench.py` (+ `rebop_rust.py`) | rebop (Rust SSA), interpreted and compiled, vs our CPU kernels and bngsim | 30 min | rebop, optionally cargo |
| `tools_bench.py` | NFsim, bngsim and our compact and rule-level kernels on FcεRI / EGFR / BCR and the T-cell receptor model, same window | 30 min | bngsim; NFsim from `pip install --no-deps bionetgen` (else only bngsim's built-in copy) |
| `westpa_compare/` | The whole weighted-ensemble loop against WESTPA driving bngsim or NFsim, on the same cores; adaptive Voronoi bins against WESTPA's (see its README) | minutes per WESTPA run; the plain reference (240,000 bngsim trajectories) takes longest | WESTPA, bngsim, h5py, scipy; Linux for the WESTPA runs |
| `tlbr_gel/` | How does the network-free engine handle TLBR below and above the gel point, against NFsim? Results, raw logs and commands in its README | sol benchmark 20–70 min; gel runs hit their time limits | NFsim; caffeinate on macOS |
| `paper_v2/` | The paper's comparisons with pSSAlib, JumpProcesses.jl, KaSim, NFsim and RuleMonkey, and two of its figures' runs (see its README) | minutes to hours each | the tool compared; see its README |
| `compact_variants_bench.py` | The compact kernel's options (item-major layouts, unsigned indices, sorted slots) on evolved ensembles, with exactness and distribution checks | 25–50 min | GPU for the layouts |
| `repro_hash.py` | Does every device produce the same walkers, bit for bit? Fingerprints (SHA-256 of final counts and events) of every model × kernel on CPU and GPU; `--reference` compares with another machine's run, `--compare` compares saved runs; `--gstore` adds the graph store's cases (default ft_tlbr, edg_branched_polymer) | minutes | GPU for the GPU column |
| `scaling_bench.py` | Throughput against ensemble size up to the GPU's memory: saturation, break-even against all CPU threads, largest ensemble; with and without the launch cap | 1–3 h | GPU |
| `env_report.py` | What produced a result: commit, packages, CPU, GPU, driver, Slurm job, ACCESS credits per hour (`env.json`; used by the four ACCESS suites in `hpc/`) | seconds | — |
| `collate.py` | Results from several machines in one set of tables, including M events per ACCESS credit and the fingerprints compared across platforms | seconds | — |
| `../validation/we_validate.py` | Weighted ensemble vs exact answers (birth–death tails, Schlögl flux) | 10 min | — |
| `../validation/we_rule_validate.py` | Weighted means with the rule-level and compact engines vs plain simulation (FcεRI, EGFR) | 10–20 min | — |
| `../validation/codegen_params_check.py` | Per-walker parameter tables against the literal generated kernel, CPU and GPU | 1 min | — |
| `../validation/codegen_timevar_check.py` | Time-varying rates by thinning against the exact solution of a forced chain; GPU = CPU | 1 min | — |
| `../validation/moving_check.py` | Walkers moving through a field against the exact law, with a planted time-step fault; GPU = CPU | 3 min | — |
| `../validation/fn_validate.py` | Functional rate laws: 10 checks (exact chains, bngsim, stored state, GPU = CPU, WE, speed, tables) | 10–20 min | bngsim for 1, 3, 7, 10 |

"—" in the last column: runs on the CPU; uses the GPU too when `--devices`/`--device` includes it.

## The original batch files

The development repository had one batch file per experiment. Each is one or more of these commands
(`windows\run.bat` runs a command with the repository's environment):

| Old batch file | Command(s) |
|---|---|
| `run_benchmark.bat` | `benchmarks/ssa_bench.py` (add `--quick`, `--net FILE`, `--semantics bng`, `--rate-cap V`, `--no-gpu`) |
| `run_net_benchmark.bat` | `benchmarks/net_bench.py` (`--no-bngsim` if bngsim is not installed) |
| `run_diag.bat` | `benchmarks/diag_bench.py` |
| `run_cost.bat` | `benchmarks/cost_bench.py` |
| `run_cross.bat` | `benchmarks/cross_bench.py` |
| `run_we.bat` | `validation/we_validate.py --device gpu --out results/results_we_validate_gpu.txt`; `benchmarks/we_bench.py --device gpu --out results/results_we_bench_gpu.json`; `benchmarks/we_bench.py --device cpu --iterations 10 --out results/results_we_bench_cpu.json` |
| `run_functions.bat` | `validation/fn_validate.py --device gpu --out results/results_functions_gpu.txt` |
| `run_functions_cpu.bat` | `validation/fn_validate.py --device cpu --tests 7 --walkers 64000 --no-bngsim` |
| `run_functions2.bat` … `run_functions4.bat` | `validation/fn_validate.py --device gpu`, then the CPU line above (`run_functions3`: `--tests 7,8 --no-bngsim` on the GPU; `run_functions4` also runs `benchmarks/fast_bench.py`) |
| `run_index.bat`, `run_index2.bat` | `benchmarks/index_bench.py` (`run_index2`: `--models exmisa,Motivating_example,metapop_sir_100`) |
| `run_rebop.bat` | `pip install rebop`; `benchmarks/rebop_bench.py`; `validation/fn_validate.py --device cpu --tests 10` |
| `run_rule.bat`, `run_rule_final.bat` | `benchmarks/rule_bench.py` |
| `run_rule_cost.bat` | `benchmarks/rule_cost.py` |
| `run_rule_cost2.bat` | `benchmarks/rule_cost.py --no-stages --compact --variants table:scan,generated:scan,generated:bitmap --cases fceri:1,fceri:10,fceri:100,egfr:0.01,egfr:1,bcr:0.1 --out results/results_rule_cost2.txt` |
| `run_rule_gpu.bat` | `benchmarks/rule_gpu.py` |
| `run_rule_gpu2.bat` | `benchmarks/rule_gpu.py --devices gpu --steps FGHIJKLM --cases fceri:1,fceri:10,fceri:100,egfr:0.01,egfr:1,bcr:0.1 --out results/results_rule_gpu2.txt` |
| `run_tools.bat` | `pip install --no-deps bionetgen` (once, for NFsim's own program); `benchmarks/tools_bench.py` |
| `run_we_rule.bat` | `validation/we_rule_validate.py --device gpu`; `benchmarks/we_rule_bench.py` |
| `run_compact_variants.bat` | `benchmarks/compact_variants_bench.py` |
| `run_voronoi.bat` | `benchmarks/westpa_compare/wecmp_prep.py exmisa:1`; `benchmarks/westpa_compare/voronoi_ours.py --device gpu --runs 96 --iters 30 --out results/westpa_compare/ours_vor_gpu.npz`; `benchmarks/westpa_compare/voronoi_compare.py --ours results/westpa_compare/ours_vor_gpu.npz --plain results/westpa_compare/plain/plain_ab_0.npy results/westpa_compare/plain/plain_ab_1.npy` (the plain files from `plain_ab.py`); `benchmarks/westpa_compare/voronoi_ours.py --device gpu --runs 1 --iters 330 --timing --out results/westpa_compare/ours_vor_timing_gpu.npz`; the same with `--device cpu` (`ours_vor_timing_cpu.npz`) |
| `run_compact_variants2.bat` | `benchmarks/compact_variants_bench.py --devices gpu --models rules:egfr:1,rules:fceri:100,rules:fceri:1,egfr_net,multisite_phos,fceri_ji_fn --gpu-variants base,all,core,sort+u+all,sort+u+core,sort+u+scan,sort+u+slots --out results/results_compact_variants2.txt` |

## ssa_bench.py in brief (the original README)

Model: WEBNG's ExMISA gene switch, embedded in the script; `--net FILE.net` for another network with constant rate
laws. The starting ensemble is `data/ensemble_iter40.npy` (3,400 walker states from iteration 40 of a real WEBNG run).
Kernels: `f64`; `int64` (64-bit fixed-point rates, 64-bit random integer: exact choice); `f32fine` (single precision
with a full-precision random number, smallest rates summed first); `f32lattice` (version 1, known to mis-weight the
slowest reactions); each with a branching or table-driven state update. Measures (1) bulk statistics against a
double-precision CPU reference, (2) per-reaction firing counts with the same random numbers in every run, GPU against
CPU walker by walker, (3) throughput from 10,000 to 1,000,000 walkers and the CPU baseline. `--semantics bng` uses
BioNetGen's `x(x−1)` propensity instead of libRoadRunner's `x·x`.
