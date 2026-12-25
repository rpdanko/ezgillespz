# The loop against WESTPA

Scripts behind docs/RESULTS.md §16 (the whole weighted-ensemble loop: WESTPA driving bngsim or NFsim, against this
repository's loop on the same cores) and §17 (WEBNG's adaptive Voronoi bins in this loop, checked against WESTPA's and
against plain simulation). Recorded outputs: `results/archive_rtx5060/results_westpa_compare.txt`,
`results_voronoi.txt`, `results_voronoi_replay.txt`.

Needs, besides the package: WESTPA (recorded with 2022.16), bngsim 0.16, h5py and scipy. The WESTPA runs were made on
Linux. Cases, plain trajectories and our runs go to `results/westpa_compare/` (or `$EZGILLESPZ_RESULTS/westpa_compare/`).

| File | What it does |
|---|---|
| `wecmp_prep.py` | One case: starting state, segment length, model files (`exmisa:1`, `fceri:1`, `fceri:100`, `egfr:1`, `bcr:0.1`) |
| `wecmp_run.py` | Sets up and runs WESTPA on a case (bngsim or NFsim; artificial bins or `--voronoi Atot,Btot`) and reports where each iteration's time went |
| `sim/` | Copied into each WESTPA run folder: the system (artificial or WEBNG's Voronoi), the bngsim propagator (WEBNG's libRoadRunner propagator with bngsim), the NFsim propagator (one snapshot per walker), WEBNG's restart plugin, a timing plugin |
| `summarise.py` | One line per WESTPA run folder (the first table of `results_westpa_compare.txt`) |
| `wecmp_ours.py` | Our loop on the gene switch with the same artificial bins (the rule-based cases: `../we_rule_bench.py --devices cpu`, limited to 2 threads, e.g. `NUMBA_NUM_THREADS=2`) |
| `wecmp_check.py` | Weighted means per iteration: one WESTPA run against several of ours |
| `plain_ab.py` | Plain bngsim trajectories of the gene switch (A and B every segment), the reference for §16–17 |
| `voronoi_ours.py` | Our loop with adaptive Voronoi bins: many runs (distributions) or one long run (time per iteration) |
| `voronoi_compare.py` | Weighted distributions of A and B (means and tails) from WESTPA runs and/or ours against plain simulation |
| `voronoi_replay.py` | Replays a finished WESTPA Voronoi run through our bins: centres and bins must be identical |

`results_voronoi.txt` is `run_voronoi.bat` from the development repository; benchmarks/README.md lists its commands. For
`results_voronoi_replay.txt`: WESTPA runs made with `wecmp_run.py --case …/exmisa_x1.npz --voronoi Atot,Btot --iters 30`,
then `voronoi_replay.py RUN_DIR …`. The repeated same-answer check in §16 (8 WESTPA runs, 32 of ours, 30,000 plain
trajectories) was made from these pieces; its own script is not in the development repository.

WESTPA run folders for `summarise.py` are named `<case>_<anything>`, case one of `f1`, `f100`, `e1`, `b01`, `x`
(bngsim) and `nf1` (NFsim).
