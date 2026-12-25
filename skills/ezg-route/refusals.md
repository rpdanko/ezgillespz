# What each engine refuses (read before writing code for it)

Messages are quoted from the code so that a refusal you hit can be matched here (`%d` / `%s` stand for the values).
Checked against the package at commit e3e29ee (8 Dec 2026); if a message you hit is not here, the code has moved
on: trust the message.

## Every engine: inputs and flags

- `segment` raises `ValueError` unless X is (n, model.ns) of whole numbers 0 <= x < 2^31, tau >= 0 and chunks >= 1.
- `out["flag"]` is None, `"count"` (a copy number passed 2^31 - 1; no scale clears it), `"overflow"`, `"badsel"`
  or, on the compact kernel, `"capacity"`. A flagged walker's row of X is not a count. `choose_scale` / `prepare`
  raise `OverflowError` naming the count when a pilot walker passes 2^31 - 1.
- "device must be 'cpu', 'gpu' (CUDA if present, Metal otherwise), 'cuda' or 'metal'"; `gg.why_no_gpu()` says why
  `"gpu"` finds nothing.

## make_engine (count kernels)

- `"generated"` above 1,000 reactions: refused ("kind='generated' compiles one function for the whole network, and
  that compile grows faster than the network (about 7 minutes on a CPU at 600 reactions; ...)"), pointing to
  `"compact"` / `"species-centred"` and, for rules, `ezgillespz.nf`. `codegen_kernel.CpuEngineG` / `GpuEngineG`
  still compile it if you mean to wait. `kind="auto"` stops at 130 reactions on the CPU, 400 on the GPU.
- No scale set: "set the fixed-point scale first (ezgillespz.prepare or model.set_scale)".
- Functional rate laws on the wrong kernel: "the species-centred kernel does not handle functional rate laws; use
  the generated or the compact kernel"; "the reaction-centred kernels do not handle functional rate laws; ...".
  The incremental generated styles refuse them too ("incremental generated style does not support functional rate
  laws").
- "fixed-point scale 2^%d cannot hold the smallest rate constant": constants span more than ~2^50. `set_scale`
  also refuses scales outside 2^-66..2^149 and a scale where the zero-order constants sum to 2^62 or more.
- `OverflowError("pilot run overflowed the fixed-point range (first pilot at 2^%d, last at 2^%d; no coarser scale
  holds the smallest rate constant)")` from `choose_scale`. It now retries coarser scales before raising, so a
  growing model that outgrows the first pilot is handled; this message means even the coarsest scale failed.
- `kind="auto"`: "make_engine(kind='auto'): no engine takes the option(s) %s" (an option only the unchosen engine
  takes is dropped with a warning instead).
- "reuse_workspace is a GPU engine option"; "the CPU reaction-centred engine takes no options (got %s)".
- Compact: "compact kernel: capacity C = %s slots per walker exceeds the 2^32 - 1 slot-index ceiling".

## thin= / exact_choice=

- Runs on the CPU, CUDA and Metal. On `"compact"` functional-rate groups are thinned too; other kinds thin constants.
- "generated kernel does not support thinning functional rate laws; use kind='compact' or kind='auto' with
  thin=True"
- "species-centred: guard=True cannot be combined with thin= or exact_choice=True (the guarded walker has no
  thinning step); use guard=True with thin=False". Generated + thin + guard raises a bare `TypeError`.
- "the plan was made at scale 2^%d, the model is at 2^%d: plan() again" (re-plan after changing the scale).

## Parameter tables: codegen_params (GP) and compact_params (CP)

- Constant-rate reactions only vary per set. CP: "rate table: functional-rate reactions are model-level and must be
  0 in rates_per_set".
- "rate table has %d columns, the network %d reactions"; "rate table: every rate constant must be finite and >= 0";
  "fixed-point scale 2^%d cannot hold the smallest rate constant of the table".
- "PI must have one parameter-set index per walker ..."; "a parameter-set index is outside the table".
- CP: `OverflowError` "rate table row %d: the constant of reaction %d (%s) is at or above 2^62 on scale 2^%s, ...
  use a coarser scale (fewer bits)"; "a copy number is %d; the GPU slot tables hold at most 2^31 - 1".
- GPU engines: "GpuEngineGP supports CUDA and Metal backends only", same for `GpuEngineCP`.

## codegen_timevar (time-varying rates)

- "time-varying rates handle constant-rate networks plus the schedule (no functional rate laws)"
- "the schedule needs a uniform grid (bin = floor((t - t0) / dt))"; "edges must be at least two increasing times";
  "reaction %d: need %d finite non-negative rates".
- "scale 2^%d cannot hold the smallest rate of reaction %d"; "segment: t0 must be a finite time, got %r".

## gg.simulate

- "times must be non-decreasing and >= 0"; "n: give at least one walker".
- `MemoryError` "this time course would take %.1f GiB (...); keep fewer columns with observe=[...], or fewer times or
  walkers" (limit 2 GiB).
- `RuntimeError` "simulate: %s between t = %g and t = %g (flag %r); no time course is returned": a walker was
  flagged. For `"overflow"`, set the scale over the whole run first (`network.choose_scale(model, times[-1])`).

## nf.lazy_model (rules, species dictionary; needs rbe)

- "model uses features the engine does not support yet: [...]": compartments, population maps, a rule with more
  than 2 reactant patterns. Functional, MM, Sat, Hill, Arrhenius laws and `TotalRate` are accepted now; refused
  still: "rule %s: TotalRate with %s" (with MM / Sat / Hill) and "rule %s: local function rate law: not supported
  yet".
- "component with more than one bond: ..." / "species %s: a component with more than one bond (not supported)".
- "%s has no BioNetGen reaction rules: the lazy engine reads BNG-XML (an SBML file goes through ezgillespz.sbml)"
- "a pattern matches one species more than 65,535 times"; "a seed species has %d copies; the kernels hold copy
  numbers below 2^32"; "rate constants from %.3g to %.3g (initial total rate %.3g) do not fit the 64-bit fixed
  point (%s)".
- The dictionary is never pruned by itself. `LazyWeightedEnsemble` and `nf.machine` compact it automatically;
  hand-chained `segment` calls need `lazy_model.compact(lm, states)` between segments. Past the memory limit (or with
  too little memory free) `fill()` raises `DictionaryMemoryError` (`EZ_LAZY_MAX_GB` overrides the limit of half of
  physical memory).
- **Not a refusal but a wall:** a model in which one molecule holds many independent occupants makes a new species
  at nearly every event. Measured: 1,040 species at 32 codons, 3.0 M at 90 (TASEP); ~0.3 GB per walker on a
  whole-cell ribosome template. Flatten the model instead (`cases/tasep.md`).
- CPU, CUDA and Metal. A copy number past 2^32 - 1 (or a product of two past 2^64) flags `"count"`.

## nf.gstore (rules, graph store; local rules only)

Raises `gstore.Refused` (a `ValueError`), every message prefixed "graph store: rule %s - ". The class it accepts
today ("v1a"): bond / unbond / state change, a static pool of molecules, elementary rates. CPU, CUDA and Metal.

- "a reactant pattern with %d molecules (v1a: 1, or 2 joined by one bond)"
- "a reactant pattern with %d bonds (v1a: at most one)"
- "a one-molecule pattern whose reaction centre is %d components (v1a: one)"
- "a bond pattern whose reaction centre is not the bond's two ends"
- "a disconnected reactant pattern (ring closure is v1b ...)"; "a bond rule with one reactant pattern (ring
  closure): v1b ..."; "an unbond rule with %d product patterns (ring opening is v1b ...)"
- "rate law %s (elementary only; ...)" - no functional rates, no `TotalRate` (from BioNetGen XML usually caught
  earlier: "graph store: %s is outside the local-rules class: %s")
- "include / exclude / product checks / DeleteMolecules"; "symmetry factor %s (1 only)"
- "makes a molecule (`new`)", "synthesis from nothing", "deletes a molecule or a species": the pool is static
- "bonds a site outside its reaction centre", "unbonds a site outside its reaction centre", "changes the state of a
  site outside its reaction centre"; "%d bond and %d unbond operations (v1a: one, or neither)"
- Seeds must be single free molecules listing every component: "seed %s is a complex of %d molecules", "has a bonded
  component", "is fixed", "seed %s must list every component of %s"
- "component %s of %s has more than 63 states"

So: a rule that tests a third molecule, moves a bond along a track, or needs two components of one molecule in its
centre is outside the class. "Moving a bond" is not a small extension.

## rdme

- "functional rate laws are not supported by the RDME engines"
- "hop masks hold up to 15 hopping species and 15 directions per voxel"
- Counts are 16-bit with an automatic 32-bit rerun; "x0 holds a count >= 2^31 (%r); the lattice keeps counts below
  2^31".
- "a walker overflowed its fixed-point total; lower the scale"; "no fixed-point scale found for this model over
  tau = %g"; "engine flagged %s; raise the capacity or lower the scale".
- "D names species that are not in the model: %s"; WarpLatticeEngine: "lanes per walker G in 4, 8, 16, 32; arity a
  multiple of G".
- CPU, CUDA and Metal (LatticeEngine and WarpLatticeEngine; `rdme/warp.py`'s header still says CUDA only).

## growth / growth_we

- Constant-rate reactions only; three-molecule reactions need an explicit `vc`: "reaction %d has %d reactants: its
  rate scales as V^%d, which is not handled; pass vc= with 0 for it if it should not scale".
- Both `GrowthEngine` and `SplitGrowthEngine`: "walker %d: its fixed ($) species carry mass %d, at or above its stop
  mass %d, so no division can bring it below; raise divide_at (or the set_stop mass) or give the fixed species mass
  0". "divide_at must be a positive mass (None: never divide)".
- "reaction %d's rate at mass %d leaves the fixed-point range ..."; "a pause_rx reaction fired and no handler was
  given".
- CPU, CUDA and Metal. The growth walker has no `guard`.

## colony

- "rate constant %r rounds to 0 at 2^%d: the reaction would be switched off (use more bits)"; "rate constant %r is
  >= 2^62 at 2^%d: fixed-point overflow (use fewer bits)"; table entries likewise ("%s[%d] = %r rounds to 0 ...").
- Flags in `events`: OVERFLOW, BADSEL, OVERCAP (more live cells than slots), XOVERFLOW, TABRANGE (a count past a
  strict table).
- CPU and CUDA only. **Silent:** `device="metal"` (or anything but `"gpu"` on a CUDA machine) runs on the CPU.

## sbml

- `SbmlError` names the construct: time in kinetic laws, rate and algebraic rules, event delays and priorities,
  non-persistent triggers, triggers mixing time and species, events assigning parameters, variable compartments,
  non-integer stoichiometry, fast reactions, SBML packages, more than 30 state events, non-linear trigger
  comparisons; a law that is > 0 where its reactants are not all present, or one that goes negative.
- `simulate` picks the kind as `make_engine(kind="auto")` does; `kind="generated"` keeps the old choice.
- **Silent:** event cascades at one instant do not fire, and after any event a trigger already true fires only once
  it has gone false and true again. No error is raised. Check any model that relies on one.
- CPU, CUDA and Metal.

## cloning

- Reversible mass action only for the entropy production: "clone_ep: reaction %d (%s -> %s) has no reverse: ...";
  `CloneCurrent` with `ep=False` does not need reversibility. Functional rates refused; `clone_control`: "mass
  action only".
- Counts below 65,536: "clone_ep: a count is >= %d (LN table)" at the start; a count passing it during a run is
  flagged in `out["overflow"]`, not raised.
- "T = %r is not a whole number of intervals of dtau ..."
- CPU, CUDA and Metal.

## Metal (Apple GPUs)

- Runs every module above except `colony`. The clock is a 64-bit fixed-point integer: a few walkers may end a
  segment one event from the CPU's (compare laws, not walkers).
- `guard`: species-centred natively; generated only on the direct-MSL kernel ("guard=True on Metal requires a
  direct-MSL generated kernel (CLOCK='int', style='stored', supported network size/order)").
- Rule kernel: "Metal rule kernel: capacity C = %s slots per walker exceeds 65,535 (16-bit slot index); use the
  compact kernel (kind='compact'), whose slot index widens to 32 bits".
- The Metal species-centred and reaction-centred kernels count in int32 without the count check: their `flag`
  reports overflow only (docs/KNOWN_ISSUES.md #68).
- The package's gate has no Mac: Metal fixes are checked on the emitted kernel text.
