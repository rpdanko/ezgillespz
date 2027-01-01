# ezgillespz

ezgillespz runs Gillespie's stochastic simulation algorithm (SSA) for large ensembles of independent trajectories, on
GPUs and on every CPU core. It reads BioNetGen models, either as a generated reaction network or, when the network is
too large to generate, from the rules themselves. Each trajectory is exact, so the only error in a result is
statistical.

The code calls one trajectory a *walker*.

## Why ezgillespz

Many uses of the SSA need large ensembles. Fitting rate constants to single-cell data, estimating distributions of
molecule counts and sampling rare transitions all need thousands to millions of trajectories. For realistic models of
cell signalling, two things limit how large an ensemble can be. First, a rule-based model can generate tens of
thousands of reactions, and most simulators keep a state per trajectory that grows with the network. Second, some
models generate networks too large to write out at all.

ezgillespz addresses both limits.

- **A small state per walker.** The compact kernel builds on the partial-propensity method of Ramaswamy et al. (2009).
  It stores only the species a walker currently holds. On the FcεRI-γ model (58,276 reactions), a walker needs 6.8 KB,
  where a reaction-centred state needs 479 KB. That is why 256,000 walkers of this model fit on an 8 GB GPU.
- **Integer arithmetic.** Propensities are 64-bit fixed-point integers, and the reaction is chosen by an exact integer
  comparison. Single precision, which consumer GPUs run fast, fired the slowest reaction of a gene switch up to 25 %
  too often. Fixed point is more precise than single precision and does not drift, and on those GPUs it is also faster than single precision.
- **The same walker on CPU and GPU.** One Python source compiles for both devices. Random numbers come from a
  counter-based generator seeded per walker. On an NVIDIA GPU, each walker is identical to the one the CPU computes
  from the same seed, and every GPU kernel here was tested this way.
- **Network-free simulation.** For a model whose network cannot be generated, `ezgillespz.nf` works from the rules. It
  identifies each species, and each combination of species a rule can act on, when that species or combination first
  appears in the simulation. Graph matching is needed only for something new. Every other event just updates counts.

A GPU pays off once it has tens of thousands of walkers to run. Below about 4,000 walkers, the CPU is faster. The
numbers below come from one machine (Windows 11, an RTX 5060 with 8 GB, 16 CPU threads) unless the table says
otherwise. [docs/RESULTS.md](docs/RESULTS.md) holds every measurement and the protocol behind it.

| Comparison | Models | Speed-up | RESULTS.md |
|---|---|---:|---|
| One CPU thread of ezgillespz against one process of bngsim, per event | FcεRI, EGFR, BCR (3,749 to 58,276 reactions) | 8–45× | §10 |
| One CPU thread of ezgillespz against one process of NFsim, per event | the same three | 23–142× | §10 |
| Compact kernel on the GPU against bngsim on 16 CPU threads, from evolved states | FcεRI-γ (58,276 reactions) | 138× | §2 |
| Network-free engine on the GPU against NFsim on 16 CPU threads, trajectories per hour | the 28 of the 100 largest corpus models that NFsim could run | 56.7× (geometric mean) | §19 |
| Weighted-ensemble loop against WESTPA driving bngsim, both on 2 CPU cores | FcεRI, EGFR, BCR, the ExMISA gene switch | 18–163× | §16 |

Correctness is checked against exact answers and against other simulators. The checks include a Poisson
birth–death process, the Schlögl model's matrix exponential, a rare-transition rate of 1 in 50,000 time units and
bngsim on eight networks. The network-free engine reproduces BioNetGen 2's networks exactly on 758 of 803 BioNetGen
models from public repositories. It refuses the other 45 when they are loaded, each with the reason.

## What it simulates

Everything in this table runs on the CPU. The GPU column says where else: NVIDIA GPUs (CUDA), Apple GPUs (Metal) and
AMD GPUs (HIP, opt-in, Linux; [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md) #72 lists what it covers).

How each backend is tested: the whole test suite runs on NVIDIA cards for every release. The HIP tests run on one
card, an RX 9070 XT. The Metal tests run on Apple hardware when a Mac is at hand, not in the release run; the Metal
records in `results/archive_m5pro` are from an M5 Pro. The network-free and graph-store work for HIP changed host code
that the Metal path shares (the Metal kernel text is unchanged); the Metal network-free and graph-store tests were
re-run on Apple Silicon after that change and pass (113 passed, 7 skipped).

| To simulate | Use | GPU |
|---|---|---|
| A BioNetGen network (`.net` file), including functional rate laws | `ezgillespz.make_engine`: the generated, compact, species-centred and reaction-centred kernels | CUDA, Metal, HIP |
| A rule-based model whose network is too large to generate, from BioNetGen XML or BNGL | `ezgillespz.nf` | CUDA, Metal, HIP |
| Multivalent binding through the gel point, where one complex changes at every event | `ezgillespz.nf.gstore`, the graph store | CUDA, Metal, HIP |
| The same models with a different set of rate constants per walker, or rates that change in time (washout, pulses), exactly by thinning | `ezgillespz.nf.gstore_params` | CUDA, Metal |
| Rule-based molecules with rings, and on a crowded 2-D or 3-D lattice with one molecule per site (experimental; [docs/GSTORE_LATTICE.md](docs/GSTORE_LATTICE.md)) | `ezgillespz.nf.gstore_rings`, `ezgillespz.nf.gstore_lattice` | CUDA |
| Many parameter sets in one launch, each walker with its own rate constants (sweeps, likelihood-free inference) | `ezgillespz.codegen_params` | CUDA, Metal |
| Rate constants that change in time, such as a dosing schedule or periodic forcing, exactly by thinning | `ezgillespz.codegen_timevar` | CUDA, Metal |
| Walkers that swim through a field (bacteria in a food gradient): rates that follow each walker's own path, exactly by thinning | `ezgillespz.moving` | CUDA |
| Every rate constant exactly, where the fixed-point scale would round a slow one | `make_engine(..., thin=True)` | CUDA, Metal |
| Rare events by weighted ensemble, with WESTPA's resampling rules and adaptive Voronoi bins | `ezgillespz.weighted_ensemble` | CUDA, Metal |
| The gradient of a rare-event rate in every rate constant, from the same weighted-ensemble run | `ezgillespz.we_score` | CUDA, Metal |
| Large deviations of a current or of the entropy production, by cloning | `ezgillespz.cloning`, `ezgillespz.cloning_control` | CUDA, Metal |
| Cells that grow and divide, following one lineage or keeping both daughters | `ezgillespz.growth`, `ezgillespz.growth_we` | CUDA, Metal |
| Reaction and diffusion on a 1-, 2- or 3-D lattice | `ezgillespz.rdme` | CUDA, Metal, HIP |
| An SBML model with time events and state events | `ezgillespz.sbml` | CUDA, Metal |
| A check that any sampler draws from the exact law, against 20 random models with known answers | `ezgillespz.testing.gate` | none (CPU) |

Which network kernel to use depends on the network.

| Network | Kernel |
|---|---|
| Up to about 350 reactions | `"generated"`: one function compiled for the model, its counts held in registers. On the CPU, up to about 130 reactions. |
| Larger | `"compact"`, which handles functional rate laws. Time `"species-centred"` too, since it won on one large network. |
| Fewer than about 4,000 walkers | the CPU, since the GPU is not full |

`make_engine` refuses `"generated"` above 1,000 reactions, because its compile time grows faster than the network.
`WeightedEnsemble(engine="auto")` times the candidate kernels on the real ensemble and keeps the fastest.
[examples/03_choose_a_kernel.py](examples/03_choose_a_kernel.py) does the same by hand. Time kernels from evolved
walkers, because their cost per event differs from that at the initial state.

On Metal, about 1 walker in 1,000 ends a segment one event away from the CPU. Apple GPUs have no double precision, so
the segment clock is kept as a 64-bit integer there ([docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md) #19). The reaction
choice is the same integer arithmetic on every device.

## Install

ezgillespz needs Python 3.10 to 3.13. An NVIDIA GPU needs only its driver, since pip installs the CUDA 12 toolkit.

From a clone of this repository:

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install .                                       # CPU only: numpy and numba
pip install ".[gpu]"                                # and an NVIDIA GPU: numba-cuda with the CUDA 12 runtime
```

The installed package carries the example models (`ezgillespz.list_models()`), so the quick start below runs from any
folder. To work on the code, `pip install -e ".[gpu,test]"`. `pip install -r requirements.txt` gives the exact
versions every recorded result was produced with (numpy 2.4, numba, numba-cuda[cu12], bngsim, pytest).

Keep numpy below 2.5. numpy 2.5 removed `np.row_stack`, which numba-cuda 0.30 calls, so the GPU kernels then fail to
compile ([docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md)).

- **Windows.** `windows\setup.bat` builds the same environment, and fetches Python 3.13 with uv if needed.
  `windows\run.bat <script> [args]` runs any script in the repository with it.
- **macOS with an Apple GPU.** Nothing else is needed. The first Metal launch compiles a small Objective-C shim
  (`ezgillespz/_metal_rt.m`) with `xcrun clang`.
- **Linux with an AMD GPU (ROCm).** Set `EZG_BACKEND=hip` (or pass `device="hip"`): the species-centred, compact,
  generated and reaction-centred kernels then run through ROCm's own `libhiprtc` / `libamdhip64` (nothing to pip
  install), walker for walker equal to the CPU, and so do the RDME engine `rdme.WarpLatticeEngine`, the
  network-free engine and the graph store (RDNA GPUs). The other GPU engines refuse it for now; see
  [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md) #72.
- **Network-free simulation.** `ezgillespz.nf` also needs `rbe`, the Rust rule engine in `nfengine/rust`. Download
  its wheel from a CI run (artifact `rbe-wheel-<os>`) or build it with maturin, as
  [nfengine/README.md](nfengine/README.md) describes. BNGL input also needs `pip install ".[nf]"`.
- **`.bngl` input.** Most models need only `rbe`, the rule engine above. The others, and all of them without `rbe`, need
  BioNetGen 2: `pip install ".[bngl]"` installs the `bionetgen` package, which carries it. It needs Perl: Linux and
  macOS have it, and on Windows the one that comes with Git is found.
- **SBML input.** `pip install ".[sbml]"` installs python-libsbml.
- **No GPU.** Everything but the GPU engines works. `NUMBA_ENABLE_CUDASIM=1` runs the CUDA code paths slowly on
  Numba's simulator.

## Quick start

A time course of 10,000 walkers of the Schlögl model, on the CPU:

```python
import ezgillespz as gg

tc = gg.simulate("schlogl", n=10_000, times=[0, 1, 2, 5, 10], seed=1)   # an example model, or a path to a .net or .bngl file
tc.names          # the species the time course holds (or the species and groups asked for with observe=[...])
tc["X"]           # counts of X at each time: an array (5 times, 10,000 walkers)
tc.mean("X"), tc.std("X")
```

`simulate` takes a BioNetGen network (a `.net` file) or a BioNetGen model (a `.bngl` file). For a `.bngl` file it makes
the network from the rules, with the rule engine `rbe`. Models with compartments, energy patterns, local functions,
`TotalRate` or the rate laws `MM`, `Sat` and `Hill` go to BioNetGen 2 instead, and so does every model where `rbe` is not
installed; that needs BioNetGen (`pip install bionetgen`, or set `BNG2` to the path of `BNG2.pl`) and Perl, and its
network is kept in a cache folder. Both make the same network but number its species and reactions differently, so the
same seed gives different walkers of the same law. The file's actions
(`simulate`, `setConcentration`, ...) are not run: the walkers start from the seed species. The limits in the model's own
`generate_network` are kept. A model whose complexes grow without limit has no finite network; use `ezgillespz.nf`.

`device="gpu"` runs it on an NVIDIA or Apple GPU, and `gg.why_no_gpu()` says why none is found. The same
`seed` gives the same walkers again, on the CPU and on an NVIDIA GPU. A walker whose count would pass 2^31 - 1, or
whose total rate leaves the fixed-point range, stops the run with an error instead of returning a wrong count.

Underneath, `simulate` runs segments of an engine. Calling them yourself lets you choose the kernel, keep only what
you need, or change the walkers between segments:

```python
model = gg.load_net("exmisa")                      # a .net file path, or an example model's name
tau = gg.prepare(model, target_events=2000)        # segment length, and the fixed-point scale from a CPU pilot
eng = gg.make_engine(model, "compact", "cpu")      # "generated" | "compact" | "species-centred" | "reaction-centred"
out = eng.segment(gg.tile(model.x0, 100_000), seed=1, tau=tau)
out["flag"]     # None, or what stopped some walker (its events < 0): check it before reading X
out["X"]        # final species counts, one row per walker, columns in the order of model.species
out["events"]   # reaction events per walker (negative = flagged, see docs/KNOWN_ISSUES.md #68)
```

A time course is a loop of segments. Give each call its own seed: the same seed replays the same random numbers
every step, which gives the wrong distribution without any error. (`simulate` does this for you.)

```python
X = gg.tile(model.x0, 100_000)
for step in range(40):
    out = eng.segment(X, seed=1000 + step, tau=tau)   # a new seed each step
    assert out["flag"] is None
    X = out["X"]
```

`device="gpu"` picks CUDA or Metal, whichever the machine has, and `gg.gpu_backend()` reports which. `EZG_BACKEND`
(`cuda`, `metal`, `hip`, `cpu`) overrides the choice; the AMD backend is reached only this way (or `device="hip"`).
`device="cpu"` runs on every CPU thread.

A weighted-ensemble run on the same model:

```python
from ezgillespz import weighted_ensemble as we
import numpy as np

sim = we.WeightedEnsemble(model, pcoord=["Atot", "Btot"],                # groups from the .net file, or a weight matrix
                          bins=we.RectBins([np.arange(2, 40, 2.0)] * 2), target_count=10, tau=tau,
                          target=lambda pc: pc[:, 0] > 30,               # recycled walkers; their weight is the flux
                          engine="auto", device="gpu")
sim.run(200)
sim.flux        # weight recycled per iteration
```

## Worked examples

| | Shows |
|---|---|
| [examples/01_first_simulation.py](examples/01_first_simulation.py) | load a network, choose the scale, run a segment, read the results |
| [examples/02_gpu_matches_cpu.py](examples/02_gpu_matches_cpu.py) | every kernel on the GPU produces the same walkers as on the CPU |
| [examples/03_choose_a_kernel.py](examples/03_choose_a_kernel.py) | time the kernels on your network from an evolved ensemble |
| [examples/04_weighted_ensemble_schlogl.py](examples/04_weighted_ensemble_schlogl.py) | rare-transition flux by weighted ensemble vs. the exact answer |
| [examples/05_functional_rates.py](examples/05_functional_rates.py) | BioNetGen functions as rate laws, with lookup tables against in-kernel evaluation |
| [examples/06_bring_your_own_model.py](examples/06_bring_your_own_model.py) | your own network (inline .net), a 2-D progress coordinate |
| [examples/07_growing_cell.py](examples/07_growing_cell.py) | a cell that grows and divides, exactly (`ezgillespz.growth`) |
| [examples/08_reaction_diffusion.py](examples/08_reaction_diffusion.py) | exact reaction-diffusion on a 2-D lattice against its exact Poisson answer (`ezgillespz.rdme`) |
| [examples/09_sbml_events.py](examples/09_sbml_events.py) | an SBML model with a state event and a time event, exactly, against the master equation (`ezgillespz.sbml`) |
| [examples/10_population_growth.py](examples/10_population_growth.py) | a growing population with both daughters kept, its growth rate against the exact answer (`ezgillespz.growth_we`) |
| [examples/11_gelation_tlbr.py](examples/11_gelation_tlbr.py) | multivalent binding through the gel point, exactly, with the graph store (`ezgillespz.nf.gstore`) |
| [examples/12_colony_quorum.py](examples/12_colony_quorum.py) | a quorum-sensing colony of interacting cells as one exact walker (`ezgillespz.colony`) |
| [examples/13_scgf_entropy_production.py](examples/13_scgf_entropy_production.py) | large deviations of the entropy production by cloning, against the exact tilted eigenvalue (`ezgillespz.cloning`) |
| [examples/14_controlled_cloning.py](examples/14_controlled_cloning.py) | controlled cloning: the same estimator target with a smaller spread of clone weights (`ezgillespz.cloning.CloneControl`) |
| [examples/15_score_gradient.py](examples/15_score_gradient.py) | a rare-event flux's gradient in every rate constant from the same weighted-ensemble run, path scores carried by the walkers (`ezgillespz.we_score`) |

Each runs in under a minute on a CPU. Add `--device gpu` to run it on the GPU. Example 02 runs on both devices by
itself. [examples/README.md](examples/README.md) lists each example's options and sample output.

## Testing

```bash
pytest                                              # CPU engines, exact answers, WE bookkeeping; GPU tests when a GPU is present
NUMBA_ENABLE_CUDASIM=1 pytest tests/test_gpu.py     # GPU code paths on Numba's simulator
pytest tests/test_nf.py                             # network-free engine (needs rbe installed; skipped otherwise)
python validation/we_validate.py --device gpu       # weighted ensemble vs exact answers (minutes)
python validation/fn_validate.py --device gpu       # functional rate laws, 9 checks (needs bngsim for 1, 3, 7)
python validation/nf/feature_check.py               # network-free: CPU = GPU and exact SSA (validation/nf/README.md)
python -m ezgillespz.testing.lawfuzz_gate --sampler pkg            # law check vs 20 exact random models (~15 s; scipy)
python -m ezgillespz.testing.lawfuzz_gate --sampler mine.py:run    # the same check on your own sampler
```

`ezgillespz.testing.gate(f)` checks that a sampler `f(spec, N, seed) -> int array (N, 2, K)` draws from the exact law
of 20 frozen random mass-action models. It also plants faults in the sampler's own input and output, such as a swapped
1/ν! convention or a count read one event late, and checks that it catches them.
[ezgillespz/testing/lawfuzz_gate.py](ezgillespz/testing/lawfuzz_gate.py) describes the sampler contract.

Continuous integration (`.github/workflows/tests.yml`) runs on GitHub-hosted machines: the CPU suite and the
network-free engine (built from `nfengine/rust`, GPU = CPU on the CUDA simulator) on Linux for every pull request and
every push to `main`; Actions > tests > Run workflow with the "full" option adds Windows, macOS and Python 3.10. A
change only to Markdown, `docs/` or `results/` skips it. Hosted machines have no GPU: the GPU tests run where a CUDA
card is, with `python -m pytest -q tests`.

## A Claude Code skill for choosing the engine

[skills/ezg-route/](skills/ezg-route/) is a [Claude Code](https://claude.com/claude-code) skill, made of instructions
only. Copy the folder into your project's `.claude/skills/` (or `~/.claude/skills/`). Claude then reads it before it
writes or runs a model with ezgillespz. The skill picks how to write the model and which engine to run it on, sets the
fixed-point scale, and checks the choice with a small run. `refusals.md` lists what each engine refuses and why.
`cases/tasep.md` works through one case, a ribosome model rewritten from rules to a flat network.

## Repository layout

```
ezgillespz/             the library
  _backend.py           the GPU backend interface: KernelSpec, and the CUDA and Metal implementations
  _cuda.py              numba.cuda imported once, so the CPU engines work where the CUDA runtime cannot load
  _metal_rt.m           Metal host shim (Objective-C), compiled to build/libmetalrt.dylib on first use
  _metal.py             Metal runtime: buffers, pipelines, dispatch (the same surface numba.cuda offers)
  _py2msl.py            transpiler: the kernels' Python sources -> Metal Shading Language
  _hip.py               AMD backend: the transpiler's output as HIP C++, entry kernels, launches
  _hiprt.py             ROCm's hiprtc and HIP module API through ctypes
  _hip_msl.py           the hand-written Metal kernels (lanes per walker) as HIP C++
  _cpu.py               native CPU integer instructions (LLVM intrinsics), checked against the portable helpers
  _simd.py              the generated-code walker 8 walkers per core in SIMD lanes (LLVM IR through llvmlite)
  network.py            NetModel (.net reader, fixed-point scale), reaction-centred kernels, bngsim helpers
  codegen_kernel.py     generated-code kernel (one function per model, state in registers)
  codegen_params.py     the generated kernel with per-walker parameter sets: a rate table, one row per walker (CPU, CUDA)
  codegen_timevar.py    the generated kernel with time-varying rate constants, exact by thinning (CPU, CUDA)
  moving.py             walkers with a position that move between events and read a field there; exact (CPU, CUDA)
  species_kernel.py     species-centred kernel (partial-propensity direct method)
  _species_guard.py     the species-centred kernel's exact uint64-wrap guard (guard=True)
  compact_kernel.py     species-centred kernel storing only the species present; functional rate laws
  thinning.py           exact rate constants by thinning, and an exactly uniform reaction choice (make_engine options)
  growth.py             cells that grow and divide, exactly (volume from an integer mass, thinning, division at the
                        triggering event); species-centred kernel, CPU and CUDA
  growth_we.py          division as the split: both daughters kept (segment_split), and a weighted ensemble over lineage
                        trees (LineageWE: population growth rate, population or lineage measure)
  cloning.py            cloning (population dynamics) of the medium entropy production on the generated walker: SCGF
                        of a reversible mass-action network, resampling on the device (CPU and CUDA)
  cloning_control.py    controlled cloning: rates tilted by a control, with the exact reweighting (CloneControl)
  rule_kernel.py        rule-level population kernel (prototype)
  rdme/                 exact reaction-diffusion (RDME) on 1-3-D lattices: sum-tree lattice engine (CPU, CUDA; 16-bit
                        counts, hop masks) and a lanes-per-walker GPU engine; constant rate laws
  sbml/                 SBML models (libsbml) on the exact kernels: time events, and state events fired at the reaction
                        that sets them off; optional dependency (pip install ezgillespz[sbml])
  score_kernel.py       the generated walker with per-group float64 path-score columns (CPU, CUDA, Metal)
  we_score.py           ScoreWeightedEnsemble: WE walkers that carry the score; the flux's gradient from the same run
  weighted_ensemble.py  weighted-ensemble loop (WESTPA resampling rules, recycling, bins, engine auto-selection;
                        rule-level engines when the model is also supplied as rules)
  bng_expr.py           BioNetGen expression parser / evaluator / code generator
  ptx_audit.py          reads the PTX the GPU runs for instructions that would break GPU = CPU (FMA, flush-to-zero)
  kernel_variant.py     signed vs unsigned indices, for the before/after benchmark (unsigned is now the CPU default)
  legacy/               earlier kernel versions, kept for the before/after benchmark
  nf/                   network-free: the rule-level kernel filled on demand by the Rust rule engine (lazy_model),
                        lanes per walker, functional rates and local functions, weighted ensemble, BNGL front end,
                        and the graph store for gelation (gstore); gstore_params: rates per walker or in time
  testing/              the lawfuzz law gate: any sampler against the exact laws of 20 random models
nfengine/               the Rust rule engine rbe (source; CI builds the wheels) and BNG3's BNGL grammar
examples/               worked examples (start here)
skills/ezg-route/       a Claude Code skill: picks the formulation and the engine, sets the scale, checks with a small run
tests/                  pytest suite: CPU engines, exact answers, WE bookkeeping; GPU-vs-CPU tests when a GPU is present
validation/             long validation runs: functional rate laws, weighted ensemble against exact answers,
                        parameter sets and time-varying rates; nf/: the network-free engine against BioNetGen 2's
                        networks, exact SSA and NFsim
benchmarks/             every benchmark behind docs/RESULTS.md (see benchmarks/README.md);
                        westpa_compare/: the loop against WESTPA; tlbr_gel/: the graph store against NFsim
models/                 BioNetGen networks used throughout (8 published models, test chains, rule-level exports);
                        nfsim/ and features/: XML models for the network-free engine; kpr/, features_bngl.zip: BNGL;
                        nf_corpus.zip: 766 models for the network-free validation
data/                   3,400 walker states from a real WEBNG run (ExMISA, iteration 40)
results/archive_rtx5060 the recorded outputs on the RTX 5060 machine, unmodified
results/archive_m5pro   the recorded outputs on an Apple M5 Pro (Metal)
results/archive_nf      the network-free engine's recorded validation (frozen v1)
hpc/                    the benchmarking kit for ACCESS clusters: Slurm job scripts, environment, suites
manuscript/             the paper's source
docs/                   implementation guide, results, known issues
windows/                setup.bat / run.bat
```

## Documentation

* [docs/IMPLEMENTATION_GUIDE.md](docs/IMPLEMENTATION_GUIDE.md): how the kernels work, how to use them in your own
  pipeline (including inside WESTPA and WEBNG), how to choose and tune a kernel, and how to extend the code.
* [docs/RESULTS.md](docs/RESULTS.md): every measurement, and what it shows.
* [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md): bugs found and fixed, open questions and limits.

## Acknowledgements and references

* bngsim (LANL, MIT licence): the CPU SSA whose dependency-graph and sum-tree scheme the reaction-centred kernel
  ports, and the reference simulator for the statistical comparisons here.
* NFsim (Sneddon, Faeder & Emonet 2011): the network-free simulator the network-free engine is compared with.
* WESTPA (Zwier et al. 2015; Russo et al. 2022) and WEBNG (Saglam & Faeder): the weighted-ensemble setting the package
  was first built for.
* Gillespie 1977 (direct method); Ramaswamy, González-Segredo & Sbalzarini 2009 (partial-propensity methods);
  Huber & Kim 1996 (weighted ensemble); Gupta & Mendes 2018 (FcεRI, EGFR and BCR benchmark models).

The code, tests and documentation were written with the help of AI assistants (Claude, Anthropic; Gemini, Google;
ChatGPT, OpenAI) working under the authors' direction. [CONTRIBUTORS.md](CONTRIBUTORS.md) says who contributed what.

## Licence

ezgillespz is © 2026 University of Pittsburgh and is licensed under the University's academic-use end user licence
agreement: free for non-commercial, educational or research use at not-for-profit educational institutions; no
redistribution, modification or commercial use without a separate agreement with the University; and
subject to the export control and sanctions terms of its Section 10. See [LICENSE](LICENSE)
for the full terms and the required citation. Commercial-use requests go to the University of Pittsburgh.

**382 model files in `models/` are licensed under CC BY 4.0, not under the University's licence**: they are adapted
from Bill Hlavacek's BNGL-Models, and may be shared and adapted under CC BY 4.0 with its attribution.
[models/LICENSES.md](models/LICENSES.md) lists them and gives the attribution.

Other material from other projects also keeps its own licence and is not covered by the University's: BNG3's BNGL grammar
(MIT), the models in `models/` taken from RuleHub, RuleMonkey and bngsim (MIT) and from BNGL-Models (CC BY 4.0), and
the Rust crates in the `rbe` wheel. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and, model by model,
[models/PROVENANCE.csv](models/PROVENANCE.csv). bngsim, used as an optional reference, is installed separately.
