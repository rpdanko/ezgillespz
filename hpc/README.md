# ezgillespz on ACCESS: benchmarking kit

Runs the cross-GPU benchmarking campaign (the ACCESS plan, kept in the research folder as `ACCESS_BENCHMARK_PLAN.md`)
on ACCESS systems: one Slurm job script per system, an environment built the same way everywhere, suites A–F that
wrap the repository's benchmarks and validations, and four scripts that make results from different machines
comparable.

```
hpc/
  sites.env             the one file to edit: Slurm accounts and where the environment lives on each system
  env.sh                sourced by everything: paths, Numba cache and thread count, activates the environment
  setup_env.sh          builds the environment on a login node (uv, Python 3.13, the pinned packages)
  submit.sh             submits suites: correctness gate first, timed passes on different days
  run_suite.sh          runs one suite (A–F) inside a job; restartable; logs, status table, GPU monitor
  slurm/                one job script per system: anvil_gpu (A100), anvil_ai (H100), deltaai (GH200),
                        expanse_gpu (V100), anvil_cpu (CPU node)
  reference/            repro_rtx5060.json: the reference fingerprints from the RTX 5060 (step 2)
benchmarks/
  env_report.py         what produced a result: commit, packages, CPU, GPU, driver, Slurm job, credits per hour
  repro_hash.py         reproducibility fingerprints: every model × kernel, CPU and GPU, compared across machines
  scaling_bench.py      throughput from 512 walkers up to the GPU's memory; saturation, break-even, largest ensemble
  collate.py            every platform's results in one set of tables, including M events per ACCESS credit
windows/
  record_reference.bat  records the reference fingerprints on the RTX 5060
```

`repro_hash.py` found two GPU kernel-cache bugs on its first run (docs/KNOWN_ISSUES.md #26, #27, fixed in the same
branch). Record the reference only with those fixes in place.

## Steps

### Before the award, on the RTX 5060 machine (no credits)

1. **Check the fixes on the GPU.** `windows\run.bat -m pytest tests\test_gpu.py tests\test_backend.py tests\test_cache_key.py`
   (or `python -m pytest ...` from the repository folder, in the environment `windows\setup.bat` made).
2. **Record the reference.** Run `windows\record_reference.bat`.
   * It writes `hpc\reference\repro_rtx5060.json` (a few minutes): 11 models × up to 4 kernels, CPU and GPU, 4,096
     walkers, 3 chained segments.
   * Its summary must say *0 differ* between CPU and GPU. If it does not, stop there: that is a bug on the 5060
     itself.
3. **Commit and pin.** Commit the reference, merge, and note the merge commit's hash. Every system runs that commit.

### On each system (Anvil, DeltaAI, Expanse)

```bash
git clone https://github.com/rpdanko/ezgillespz && cd ezgillespz && git checkout <commit>   # the hash from step 3
nano hpc/sites.env                         # accounts (mybalance / accounts / expanse-client) and store path
bash hpc/setup_env.sh --site anvil         # login node, ~5 min; --site deltaai on DeltaAI (aarch64), expanse on Expanse
hpc/submit.sh anvil_gpu A --smoke          # ~1 SU: the whole pipeline at tiny sizes
cat results/hpc/anvil_a100/A1-smoke/status.tsv
```

Once the smoke run is clean:

```bash
hpc/submit.sh anvil_gpu ABCD --passes 3    # A gates the rest; B, C, D three times, 24 h apart
hpc/submit.sh anvil_gpu E                  # long validations (A100 only, per the plan)
hpc/submit.sh anvil_cpu F                  # CPU-node baselines (setup_env.sh --extras westpa,nfsim first)
```

Use the same commands on the other systems, with `anvil_ai`, `deltaai` and `expanse_gpu`. On DeltaAI and Expanse,
run `setup_env.sh` there first. Their accounts in sites.env have different names.

* `hpc/submit.sh SITE SUITES --dry-run` shows the sbatch commands without submitting.
* `hpc/run_suite.sh B --list` shows a suite's steps.
* A resubmitted suite skips the steps that already finished. To redo one, delete `results/hpc/<tag>/<suite><pass>/.done_<step>`.

### Bring the results together

Copy (or `git add`) each system's `results/hpc/<tag>/`, then run:

```bash
python benchmarks/collate.py results/hpc results/archive_rtx5060 --out results/collated
```

It writes `results/collated/collated.md` and `collated.csv`:
* the platform table
* net_bench, cross_bench and ssa_bench across GPUs, with the RTX 5060 alongside
* the weighted-ensemble loop and the scaling sweep
* billions of events per ACCESS credit
* every reproducibility fingerprint compared across all platforms and devices

Repeated passes are shown as median [min–max].

## What a suite costs

These are rough figures. Walltime limits are set by submit.sh. Most suites take a fraction of their limit on a
datacenter GPU.

| Suite | Contents | Limit | Expected use |
|---|---|---|---|
| A | pytest, GPU = CPU, fingerprints, fn_validate, we_validate | 3 h | ~1 GPU-h |
| B | ssa, net, cross, diag, cost, fast, index, compact variants ×2, rule_gpu, rule_bench | 8 h | 3–4 GPU-h |
| C | we_bench GPU and CPU, we_rule_bench, Voronoi timing (330 iterations), wecmp_ours | 6 h | ~1.5 GPU-h |
| D | scaling sweep, 4 networks, with and without the 1 s launch cap | 6 h | 2–3 GPU-h |
| E | we_rule_validate 192 runs, birth–death 128 runs, Voronoi 96 runs, network-free checks | 36 h | 10–30 GPU-h |
| F | CPU node: bngsim/our kernels on 128 cores, tools_bench, fn_validate 10, 240,000 plain trajectories, WESTPA | 36 h | ~10–30 node-h |

**Credits per hour:** Anvil A100 67.3, Anvil H100 134.6, DeltaAI GH200 133.3, Expanse V100 53.9, Anvil CPU 1.0 per
core-hour (128 per node-hour). For example, ABCD × 3 passes on the A100 ≈ 25 GPU-h ≈ 1,700 credits.

## Choices made here that differ from the plan

* **No container by default.** `setup_env.sh` builds a uv environment with Python 3.13 and the pinned packages,
  instead of an Apptainer image:
  * Anvil documents only Singularity, with root needed to build.
  * Expanse has `singularitypro`.
  * DeltaAI needs arm64 images.
  * Building images on login nodes is undocumented at all three sites.

  The pip CUDA 12 toolkit from numba-cuda makes the environment the same on every system; only the node's driver
  comes from the system. If a site's driver is too old for CUDA 12 (Suite A stops with "No CUDA GPU visible"), look
  at `env.json` → `gpu.numba_error`.
* **Results go into the repository folder** (`results/hpc/`), not scratch, so purge policies cannot delete them. The
  environment and Numba's cache, which are large, go in the store.
* **The 1 s launch cap stays on** for suites B and C (`HPC_MAX_LAUNCH_SECONDS=1`), so the numbers compare with the
  RTX 5060. Suite D measures what lifting it is worth.

## What has and has not been tested

* **Tested here**, on Linux (2 cores) with the pinned packages and Numba's CUDA simulator:
  * `repro_hash.py`: reference run, `--reference` run, `--compare`, CPU = simulated GPU. This is what found the bugs.
  * `scaling_bench.py --smoke`, `env_report.py` and `collate.py`, the latter on the RTX 5060 archive plus the smoke
    outputs.
  * `run_suite.sh` in smoke form for steps of suites A, C, D and F.
  * All shell scripts pass `bash -n`. shellcheck reports only intended word splitting.
* **Not tested:** the Slurm job scripts and `setup_env.sh` on the actual systems; there is no access from here. The
  partition names, billing rules and storage paths come from each site's documentation as of 8 October 2026. The
  `--smoke` submission (step 4 above) exists to catch whatever differs, for about one SU per system.
* **Not automated:**
  * The many-run gene-switch check at 10,000 walkers (KNOWN_ISSUES #18: 32 of our runs and 8 of WESTPA's). Suite F
    produces its pieces: the 240,000-trajectory plain reference and single WESTPA runs on a full node.
  * The cross-run comparison (`westpa_compare/wecmp_check.py`, `voronoi_compare.py`) is run by hand.
  * The network-free speed comparison (`validation/nf/speed_bench.py`) runs in Suite E only if the rule engine `rbe`
    is installed (`setup_env.sh --rbe-wheel ...`).
