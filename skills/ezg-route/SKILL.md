---
name: ezg-route
description: Use before writing or running any model with ezgillespz (exact Gillespie simulation on CPU/GPU) - when the user describes a model in words, hands over BNGL / .net / SBML / rules, asks "which engine", wants a time course, a parameter sweep or inference batch, time-varying rates or a colony of cells, reports that a run is slow, runs out of memory, is refused, or flags overflow. Picks the engine AND the formulation of the model, sets the fixed-point scale correctly, and proves the choice with a small run before answering.
---

# Pick the formulation first, then the engine, then prove it

Using the API correctly is not enough. The same stochastic process can be written several ways, and each engine is
fast on one way of writing it and useless or refused on another. The worked case in `cases/tasep.md` is the pattern:
a ribosome model written as rules made every arrangement of ribosomes a new species (3.0 M species at 90 codons) in
one engine and was refused by the other; rewritten as a flat network of occupied / free site species it ran at about
0.012 microseconds per event, flat in length. Nothing in the API docs says so. This skill is that knowledge.

## 1. Procedure

1. **Say what the process is Markov on**, in one sentence, before choosing anything: integer counts of a known,
   finite species list? counts per site of a lattice? a graph of molecules whose complexes cannot be listed? a
   colony of cells, each with its own counts?
2. **Ask whether the state can be flattened to counts.** If each "site" (a codon, a lattice position, a receptor's
   modification level, a cell-cycle phase) can be a species with count 0/1 or a small integer, and each move is a
   reaction among a few such species, write a flat reaction network. Flat networks run on the fastest kernels and
   cost per event does not grow with the size of the structure. Rules are for models whose species set truly cannot
   be listed (section 2, last rows).
3. **Route** with the table in section 2. Check the refusals in `refusals.md` for the engine you picked before you
   write code for it.
4. **Set the fixed-point scale from a pilot that covers the whole run** (section 3). This is the most common way
   a correct model fails.
5. **Run a small case and check it** before you answer: `out["flag"] is None` (and no negative `out["events"]`), and
   one quantity you can verify (an exact mean, an event count from a second engine, a conservation law). Report the
   number. An untested recommendation is a guess; say so if you could not run it. To check a sampler you wrote or
   wrapped yourself (an adapter, an outside simulator), `ezgillespz.testing.gate(f)` tests it against the exact laws
   of 20 random models in seconds.
6. If nothing fits, say exactly which refusal blocks it (quote the message) and give the nearest model that does
   run and what it loses. Do not silently simulate a different model.

## 2. Routing table

`import ezgillespz as gg`; kinds for `gg.make_engine(model, kind, device)` are `"auto"`, `"generated"`, `"compact"`
(the default), `"species-centred"`, `"reaction-centred"`; device `"cpu"`, `"gpu"` (CUDA, else Metal), `"cuda"`,
`"metal"`. `gg.load_net("exmisa")` loads a bundled model by name (`gg.list_models()`); `gg.why_no_gpu()` says why
`device="gpu"` finds none.

| The model is | Use | Notes |
|---|---|---|
| A .net network and you only want a time course | `gg.simulate(model, n, times, seed)` -> `TimeCourse` (`tc["X"]`, `tc.mean("X")`, `tc.std`) | Picks `"generated"` up to 130 reactions, `"compact"` above, the same on every device; seeds each step; raises on a flagged walker. Sets the scale with `prepare()` if none is set: see section 3 before using it on a growing model |
| A reaction network (.net), up to ~400 reactions | `kind="auto"`: `"generated"` up to 130 reactions on the CPU and 400 on the GPU, `"compact"` above | `"generated"` is refused above 1,000 reactions (compile time explodes) |
| A larger network, constant rates | `"compact"`; time `"species-centred"` too | Pass `capacity=` for big networks (section 3) |
| A larger network with functional rate laws | `"compact"` (the only one) | `"species-centred"` / `"reaction-centred"` refuse functions |
| Fewer than ~4,000 walkers, or one long trajectory | the CPU | The GPU needs ~50,000-250,000 walkers to fill |
| The same network under many parameter vectors (sweeps, likelihood-free inference, cell-to-cell heterogeneity) | up to a few hundred reactions `codegen_params` (`rate_table`, `scale_for`, `CpuEngineGP` / `GpuEngineGP`); larger `compact_params` (`CpuEngineCP` / `GpuEngineCP`, size batches with `table_bytes`) | One launch, `segment(X, PI, seed, tau)` with `PI` the set index per walker. Constant-rate reactions vary per set; functional laws stay model-level. Pick the scale with the module's `scale_for` (fastest set) |
| Rate constants that change in time (dosing, periodic forcing, a tabulated input) | `codegen_timevar` (`Schedule` on a uniform grid with a bound, `CpuEngineGT` / `GpuEngineGT`, `segment(X, seed, tau, t0=...)`) | Exact by thinning. The .net reader refuses `time()`: write the schedule instead. Scale must hold the bound total: `prepare_bounded`. Null events come back as `out["nulls"]`, not in `events` |
| Slow rate constants that the scale rounds (a `RateRoundingWarning`) | `make_engine(..., thin=True)` | Exact to ~1e-19. On `"compact"` it also thins functional-rate groups; other kinds thin constants only; `"generated"` refuses functional thinning |
| Sites on a line or lattice with exclusion (TASEP, a polymer track, a small spatial model) | **flatten**: one occupied and one free species per site, mass action; then the rows above | `cases/tasep.md`. Exact while the pool feeding it never empties and each structure is its own trajectory |
| Reaction-diffusion on a 1-3-D lattice, constant rates | `ezgillespz.rdme` (`LatticeEngine`; `WarpLatticeEngine` on a GPU) | No functional rates |
| Cells that grow and divide | `ezgillespz.growth` (`GrowthEngine`); both daughters kept: `growth_we.SplitGrowthEngine`, `LineageWE` | Constant rates |
| A colony of interacting cells on a shared pool (quorum sensing, washout, division, persisters) | `ezgillespz.colony` (`ColonyModel`): one walker = one colony | Cell reactions are families with per-cell propensities 1, x_a, x_a x_b or x_a(x_a-1)/2, optional cell / pool / pool x live-cell tables; CPU and CUDA (not Metal). `examples/12_colony_quorum.py` |
| SBML with time or state events | `ezgillespz.sbml` (`load_sbml`, `prepare(sm, T)`, `simulate`) | `pip install ezgillespz[sbml]`; `simulate` picks the kind as `kind="auto"` does; see refusals |
| A rare event (once per ~1e4+ time units) | `weighted_ensemble.WeightedEnsemble(..., engine="auto")` | Never brute force; `"auto"` times the candidate kernels on the real ensemble |
| Large deviations of entropy production or a current | `ezgillespz.cloning` (`CloneEP`, `CloneControl`) | Reversible mass action only |
| Rules whose network cannot be generated, complexes stay small or few distinct species are reached | `ezgillespz.nf.lazy_model` (needs the Rust engine `rbe`) | Every distinct complex is a species: **do not use it where one molecule carries many independent occupants** (a long mRNA with ribosomes, a polymer with many sites) - the dictionary grows combinatorially |
| Rules that gel (multivalent binding past the gel point), each rule local | `ezgillespz.nf.gstore` | Narrow class: patterns of 1 molecule, or 2 joined by one bond; elementary rates; static molecule pool. Read `refusals.md` first |

Which of these run on Metal: section 4, last line.

To choose between the count kernels by measurement rather than by table: `examples/03_choose_a_kernel.py`.
Always time from an **evolved** ensemble, never the initial state: the ranking changes.

## 3. The fixed-point scale (read this even if you read nothing else)

Rates are stored as integers `round(k * 2^bits)` and the total rate must stay below 2^62 at every event. The scale
is chosen from a CPU pilot, and **the pilot only protects the time it ran for**.

- `tau = gg.prepare(model, target_events=2000)` picks a segment length and pilots **that segment**. Fine for a
  weighted-ensemble loop of short segments from a typical state.
- For one long run to time `T`: `from ezgillespz import network as nw; nw.choose_scale(model, T)` - pass the whole
  run time. If the total rate grows during the run (a track loading with ribosomes, a population growing, a
  cascade switching on), a short pilot sets too fine a scale and every walker flags overflow later. That happened
  at 512 codons with a 5-second pilot (`cases/tasep.md`).
- `gg.simulate` calls `prepare()` when the model has no scale, so it has the same short-pilot risk: on a growing
  model call `nw.choose_scale(model, times[-1])` first, then `simulate`.
- `sbml.prepare(sm, T)` pilots to `T`. `LazyRuleModel.auto_scale()` uses the initial total rate only: same risk.
- Parameter tables: `codegen_params.scale_for` / `compact_params.scale_for` pilot the fastest set. Time-varying
  rates: `codegen_timevar.prepare_bounded` (the scale must hold the bound total).
- Engines read the scale when built. **Rebuild the engine after changing the scale.**

After every segment check `out["flag"]` (`None` when every walker finished). A flagged walker has a negative
`out["events"]` and its row of `X` is meaningless:

| `out["flag"]` | events value | Do |
|---|---|---|
| `"overflow"` | -2^40 | re-choose the scale with more headroom or a longer pilot, rebuild the engine, repeat the segment |
| `"count"` | -2^56 | a copy number passed 2^31 - 1: no scale clears it. The model runs away (check it), or rescale its units |
| `"capacity"` | -2^42 (`OVERCAP`) | compact kernel out of slots: larger `capacity` (`compact_kernel.capacity_for(present_max, ns, margin=1.5)`), repeat |
| `"badsel"` | -2^41 | an internal invariant broke: report it with the model and seed |
| (rule kernel) `MISS` | -2^43 | rule kernel with an incomplete dictionary |

`WeightedEnsemble` retries with more headroom by itself; your own loop must do it.

Other things the scale does: a constant rounded by more than 1e-6 raises `RateRoundingWarning` and is **not**
corrected (use `make_engine(..., thin=True)`, a finer scale, or rescaled time units); rate constants spanning more
than ~2^50 cannot share a scale (rescale units or split the model).

## 4. Before you blame the engine

- `AttributeError: module 'numpy' has no attribute 'row_stack'` on every GPU kernel: numpy >= 2.5. Pin `numpy<2.5`
  (the package's own pin; a separate install can still pull 2.5).
- `ImportError` naming a missing CUDA piece: `pip install "numba-cuda[cu12]"`. The CPU engines still work.
  `gg.why_no_gpu()` says what is missing.
- A .net must come from BioNetGen's `generate_network`. The propensity for `A + A` is `k*x*(x-1)` (BioNetGen's
  convention), not `k*x*x`. Parameter lines are read with BioNetGen's expression grammar, not Python.
- The reader refuses `time()` in rate laws (use `codegen_timevar`), local functions with arguments, Arrhenius laws,
  `inst_*` rates and starting amounts >= 2^31, each with a `ValueError` that names it.
- Seeds: the same seed gives the same walkers on the CPU and on a CUDA GPU. Use that to test: run the small case on
  both. Never reuse one seed for consecutive segments (it replays the same random numbers): `gg.simulate` derives one
  per step; in your own loop vary it per segment.
- Metal (Apple GPUs) runs everything above except `colony` (CPU and CUDA only: it builds for the GPU only on
  `device="gpu"` with CUDA, and any other device runs the CPU without a word). `thin` and `exact_choice` work there;
  `guard` works on species-centred and, for generated, only on the direct-MSL kernel (small networks). The clock is
  a 64-bit integer, so a few walkers can end a segment one event from the CPU's: compare laws across CPU and Metal,
  not walkers. Metal fixes are checked on the emitted kernel text, not on a Mac, in the package's gate.

## 5. What to hand back

State: the formulation (what the species are), the engine and why the alternatives fail for this model, the scale
call you used, the check you ran with its number, and the conditions under which the formulation stays exact (for
example "one mRNA per trajectory, pool never empties"). If the user's next step breaks a condition (several mRNAs
sharing a limiting pool), say what changes: copy the species per mRNA; a limiting pool needs a functional
initiation rate and therefore `"compact"` or `"generated"`.
