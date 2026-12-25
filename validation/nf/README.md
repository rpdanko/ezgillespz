# Validation of the network-free engine

The checks behind the network-free engine (`ezgillespz.nf`), from the frozen v1 of 6 October 2026. Each writes its
report to `results/` (or `EZGILLESPZ_RESULTS`); the recorded runs are in `results/archive_nf/` and summarised in
docs/RESULTS.md §19. All need the Rust engine `rbe` (nfengine/README.md).

| Script | What it checks | Needs | Recorded |
|---|---|---|---|
| `net_check.py` | Every rule applied to every species and every pair of species of BioNetGen 2's network: the reactions, their factors, closure, observables' weights must be exactly the network's | BioNetGen 2 networks (in the corpus for the 64 feature models) | `net_check.json`: 751 of 803 models exact, 52 refused (unsupported features) |
| `bngl_reader_check.py` | The package's BNGL reader (`nf.bngl_reader`) against BioNetGen 2's XML: types, rules, operations, reaction centres, observables, amounts, parameters, functions | a folder of `.bngl` files; BioNetGen 2 (Perl) for models without usable XML | 21 December 2026, 748 models: 645 the same, 0 differ, 103 left to BioNetGen |
| `bngl_net_check.py` | Networks made by the package (`nf.bngl_net`) against BioNetGen 2's: species, amounts, fixed species, observables, and the propensity of every reaction in random states | the same | 21 December 2026, 748 models: 643 the same, 0 differ, 104 left to BioNetGen, 1 refused by the loader either way |
| `lazy_scan.py` | A short CPU run of the lazy model, from the seed species, on every model `net_check` passed: dictionary weights, kernel tables, rate evaluation | — | `results_lazy_scan.txt`, `lazy_scan.json`: 717 ran, 28 refused cleanly, 6 over the time limit |
| `ssa_check.py` | Every observable's mean at five times against exact network SSA (bngsim), feature models; `--nfsim`: against NFsim (TotalRate); `--energy`: the energy models | bngsim; NFsim for `--nfsim` | `results_ssa_check.txt`: 61 pass, 0 fail, 3 skipped (last runs of the file) |
| `feature_check.py` | 1. CPU = GPU walker for walker on the feature models (8 lanes; core on and off; both update modes); 2. `icore_check` part 1; 3. `ssa_check --gpu`; 4. energy patterns: `net_check` on every energy model, CPU = GPU, `ssa_check --energy --gpu` | a CUDA GPU (part 4a: none) | `results_feature_check.txt`: all identical, all pass; `results_energy_check.txt` (part 4, rbe 0.6.0.dev1): 22 of 22 exact, all identical, 22 pass; the same with 0.6.0.dev2 (`results_energy_dev2.txt`) |
| `icore_check.py` | Dense core with linear and indexed pick, CPU and GPU: identical walkers and dictionaries (FcεRI, EGFR, BCR, TCR). Part 2 (whole-cell speed) needs the development repository's `gpu_audit.py` | a CUDA GPU, or `--cpu-only` | `results_icore_check.txt` |
| `we_lazy_validate.py` | The lazy weighted-ensemble loop: weighted means against plain simulation of BioNetGen's network (FcεRI, EGFR) | — | `results_we_lazy_validate.txt` (4 October, before the frozen v1) |
| `speed_bench.py` | Throughput on the 100 largest corpus models: GPU and CPU against NFsim, trajectories to t_end per hour | a CUDA GPU, NFsim | `results_speed_bench.txt`, `speed_bench.json` |
| `parse_check.py` | BNG3's grammar on the 68 BNGL feature models (`models/features_bngl.zip`): each model's protocol | antlr4-python3-runtime | — |
| `fill_identity.py` | One engine version against another: walkers, event counts and every dictionary table on the 36 models with local rate laws or energy patterns (`--save` with one, `--compare` with the other) | — | `fill_identity_0.6.0.dev1.json` (the development repository's engine; this repository's build gives it exactly) |
| `energy_speed.py` | Energy models, GPU and CPU against bngsim on BioNetGen's network: trajectories to t_end per hour | a CUDA GPU, bngsim | `results_energy_speed.txt`: 4.6–28× on the GPU |
| `energy_profile.py` | Where the time goes on an energy model and its mass-action twin: kernel, dictionary fill, the rest; cold and warm passes | — | — |
| `gen_feature_nets.py` | XML and BioNetGen 2 network for new feature models, in the layout `models/nf_energy.zip` uses | BioNetGen 2 (Perl) | — |

## The energy models

`models/nf_energy.zip` (140 KB) holds the energy-pattern models in the corpus layout: 24 folders
`<model>_<first 8 hex digits of the md5 of its BNGL text>` with the XML, the BNGL and BioNetGen 2's network
(`net/<model>.net`): BNG3's energy test fixtures (`en_bng3_*`), harder cases of ours (`en_*`), and the energy models of
the corpus survey (`energy_*`, `genetic_bistability_energy`, `isingspin_localfcn`, `ft_energy_patterns`; two of them,
with compartments or a three-reactant rule, are refused). `speed/` holds the models of `energy_speed.py` and
`profile/` those of `energy_profile.py`. Unpacked on first use like the corpus (`EZGILLESPZ_ENERGY` to use another
folder).

## The corpus

`models/nf_corpus.zip` (2.5 MB; 31 MB unpacked) holds 766 BioNetGen models as XML (`writeXML`), one folder each,
named `<model>_<first 8 hex digits of the md5 of its BNGL text>`; 64 of them (the feature models) also hold
BioNetGen 2's network (`net/<model>.net`). The scripts unpack it on first use into the user's cache folder
(`~/.cache/ezgillespz/nf_corpus_<hash>`, `%LOCALAPPDATA%` on Windows; `EZGILLESPZ_CORPUS` to use another folder).

Where it comes from: the models of bngsim's BioNetGen parity suite and the feature models (`models/features_bngl.zip`),
each written as XML by BioNetGen 2 after removing its actions. The networks for the other models (to rerun
`net_check.py --corpus` on all 803) were generated with BioNetGen 2 (`generate_network`, 60 s per model) in the
cloud session that built the corpus and are not kept. The scripts that read the recorded model lists (`lazy_scan`, `speed_bench`)
take them from `results/archive_nf/` (`net_check.json`, `lazy_scan.json`, `t_end.json`, `t_end_corpus.json`).

## Rerun here (October 2026, cloud, 2 CPU cores, the package rather than the frozen folder)

- `net_check.py --corpus`: the 64 feature models with networks give the recorded result exactly (62 exact, the same
  2 refused: energy patterns, a mixed-scope local function).
- `icore_check.py --parts 1 --cpu-only`: all identical, and the same dictionary sizes and event counts as the RTX 5060
  run, case for case.
- `ssa_check.py` (CPU, 4,000 walkers against 2,000 bngsim runs): 53 pass, 0 fail, 2 skipped, as recorded.
- `lazy_scan.py`: the same 717 ran / 28 refused / 6 over time, the same species counts, and the same mean events on 694
  of 717; the other 23 come from parameters now taken from their expressions (docs/RESULTS.md §19).
- `we_lazy_validate.py --device cpu --runs 48`: every weighted mean agrees with plain simulation (largest |z| 2.9).
