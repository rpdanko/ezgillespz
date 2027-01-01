# Implementation guide

For people who want to use these kernels in their own work, understand why they are built the way they are, or
change them. Read the README first; the examples are the fastest way in.

Contents

1. [Concepts and vocabulary](#1-concepts-and-vocabulary)
2. [Input: the network](#2-input-the-network)
3. [Arithmetic: fixed point, random numbers, time](#3-arithmetic-fixed-point-random-numbers-time)
4. [The kernels](#4-the-kernels)
5. [Choosing a kernel](#5-choosing-a-kernel)
6. [Running on the GPU](#6-running-on-the-gpu)
7. [The weighted-ensemble driver](#7-the-weighted-ensemble-driver)
8. [Using the kernels from WESTPA / WEBNG](#8-using-the-kernels-from-westpa--webng)
9. [Flags, failures and how to recover](#9-flags-failures-and-how-to-recover)
10. [How correctness is established](#10-how-correctness-is-established)
11. [Extending the code](#11-extending-the-code)
12. [API reference (short)](#12-api-reference-short)

---

## 1. Concepts and vocabulary

| Term | Meaning here |
|---|---|
| walker | one independent copy of the system: a vector of species counts. One GPU thread (one CPU loop iteration) per walker. |
| segment | one call that advances every walker by the same simulated time `tau`. A weighted-ensemble iteration propagates one segment. |
| event | one reaction firing. Throughput is quoted in events per second summed over walkers. |
| ensemble | the 2-D array `X[walker, species]` (int32) that goes in and comes out of `segment()`. |
| engine | a kernel compiled for one device (`CpuEngine*`, `GpuEngine*`), with a uniform `segment()` method. |
| launch / chunk | a segment may be split into several GPU launches (`chunks`) so that no launch runs longer than ~1 s (Windows display watchdog). Splitting is exact: see §3.4. |
| scale | the fixed-point scale `2^bits`: every rate is stored as an integer number of `2^-bits` events per time unit. |
| start / evolved | the two regimes every benchmark measures: walkers at the model's initial state, and walkers that have already run ~20 segments. They behave very differently (§5). |

All engines follow one pattern:

```python
out = engine.segment(X, seed, tau, chunks=1, count=False)
out["X"]          # (n, species) final counts           out["events"]     # (n,) events per walker, or a negative flag
out["seconds"]    # kernel time                          out["max_total"]  # (n,) largest total rate seen (fixed point)
out["counts"]     # (n, reactions) firings if count=True (not in the generated kernel)
```

`X` is never modified in place; a copy is returned.

## 2. Input: the network

`NetModel(text, name)` (in `ezgillespz/network.py`; `gg.load_net(path)` wraps it) reads the `.net` file
BioNetGen writes with `generate_network({overwrite=>1})`:

* **parameters** — expressions may refer to each other in any order; `^` is power.
* **species** — initial amounts may be expressions; `$`-prefixed (fixed) species never change.
* **reactions** — reactant and product lists (index 0 = no species) and a rate law.
* **groups** (observables) — weighted sums of species; usable as progress coordinates by name.
* **functions** — global functions of observables, parameters and other functions (`bng_expr.py`): numbers,
  `+ - * / ^`, comparisons, `&& || !`, `if(c,a,b)`, `exp ln log log10 log2 sqrt abs sin … floor ceil rint sign min max`,
  `_pi`, `_e`.

Rate laws supported:

| Rate law | Handled as |
|---|---|
| a constant or parameter expression (mass action) | rate constant |
| a function name (BioNetGen "functional rate law") | a per-walker factor that multiplies the reactant counts, recomputed when an observable it reads changes |
| `Sat`, `Hill`, `MM` | rewritten into equivalent functions of species counts at load time |
| `time()`, local functions with arguments, `Arrhenius`, `FunctionProduct` | **not supported** — the loader raises `ValueError` |

**Propensity convention.** Every kernel in `ezgillespz/` uses BioNetGen's SSA convention: a rate constant times a
falling factorial for repeated reactants, `k·x·(x−1)` for `A + A`. WEBNG's default libRoadRunner path evaluates
`k·x·x` instead (with a cut-off when there are too few molecules). The original ExMISA benchmark
(`benchmarks/ssa_bench.py`) supports both (`--semantics sbml|bng`); if you compare with WEBNG output, make sure both
sides use the same convention.

The loader produces flat CSR-style integer arrays that every kernel reads: reactants per reaction (`rp`, `ri`), net
stoichiometry per reaction (`sp`, `si`, `sv`), the dependency graph (`dp`, `di`), and for functions: observables
(`obs_w`), parsed expressions (`fun_ast`, `rate_fn`), and which reaction uses which expression (`rfun`).

## 3. Arithmetic: fixed point, random numbers, time

### 3.1 Why fixed point

The first GPU kernel (single precision, 24-bit uniform random number) **mis-weighted the slowest reactions by up to
25 %**: the reaction is chosen by comparing a random fraction of the total rate against running sums, and in single
precision a reaction whose propensity is below ~2⁻²⁴ of the total is chosen on a coarse lattice or not at all
(`results_precise.json`; docs/RESULTS.md §1). Double precision fixes this but runs at 1/16 the speed on consumer GPUs,
which have little FP64 hardware. 64-bit integers fix it *and* run fastest:

* every propensity is `K_j × (product of reactant counts)` with `K_j = round(k_j · 2^bits)` — an exact `uint64`;
* sums, sum trees and incremental updates are exact (adding and subtracting integers never drifts);
* the reaction is picked with `r = floor(z · total / 2^64)` for a 64-bit random `z` (`_mulhi`, a 64×64→128-bit high
  product written with 32-bit halves), compared with exact running sums. The draw is multiply-shift without
  rejection, so it is uniform on `[0, total)` to within 2⁻⁶⁴ per value boundary: reaction j is chosen with
  probability `w̃_j / total`, `|w̃_j − w_j| < c · total / 2⁶⁴` units (c = draws per choice: 1 reaction-centred and
  generated, 2 species-centred and compact), exact iff `total` divides 2⁶⁴. The single-precision mis-weighting of slow
  reactions recurs at 2⁻⁶⁴ instead of 2⁻²⁴, far below the rounding of the rate constants on every reference model
  (largest relative error 4.7e-19 to 8.7e-10 over 13 models, at most 2.6 % of `rate_rounding`).

The only other rounding is of the rate constants themselves (`model.rate_rounding`, the largest relative error,
typically 1e-9 to 1e-4 — check it for models with rate constants spanning many orders of magnitude). It covers constant
rate laws only: a functional rate is rounded state by state, `floor(f · 2^bits + 1/2)` (tables and in-kernel), and can
switch a positive rate off where `f · 2^bits < 1/2`. On the network kernels (species-centred,
compact, reaction-centred, generated) a constant rounded by more than `network.RATE_TOL` (1e-6) is **flagged, not
corrected**: `set_scale` lists every constant's error (`model.rate_errors`, worst first) and raises
`RateRoundingWarning` (`model.rounding = "raise"` → `RateRoundingError`, an `ArithmeticError`; `NET_RATE_TOL=off`
turns it off); the walkers simulate the rounded model. Of the 19 packaged models one is flagged at its prepared scale:
`erk_activation.net` reaction 38, k = 6e-10 → K = 42,221, relative 5.8e-6. Remedies: a finer scale if the counts
allow it, or rescaled units.

The rule-level kernel (§4.5) removes most of that rounding. A rule whose constant would be rounded by more than
`RATE_TOL` (1e-6) on the common scale gets its own extra shift `s`: its constant is stored with about 40
significant bits, `K = round(k · 2^(bits+s))`, and the kernel forms `count × K` exactly in 128 bits and rounds it
down by `s` once (`krate`). The rule's rate is then rounded once, by at most half a unit of the common scale. On BCR,
whose constants run from 1e-10 to 1e3, `rate_rounding` falls from 0.13 to 1.5e-7 (14 of 59 rules shifted); on EGFR it
falls from 1.4e-5 to 3.4e-7 (9 of 39). `RK_RATE_TOL=off` restores the plain constants, bit for bit.

### 3.2 Choosing the scale

`total < 2^62` must hold for every walker at every event, or the arithmetic would wrap. The scale is chosen from a
short CPU pilot (`network.choose_scale`, `gg.prepare`): run 64 walkers for one segment, find the largest total rate
`peak`, and set `bits = 62 − headroom − ceil(log2(peak))` with 5–6 bits of headroom (a factor of 32–64). A walker whose
total rate leaves the range is **flagged** (`OVERFLOW`), never silently wrong - provided no single propensity term or
running sum reaches 2^64 within one event (hypothesis H2, KNOWN_ISSUES #35; the generated kernel's `guard=True` removes
the proviso, §4.1); the caller re-chooses the scale with more
headroom and repeats the segment (the WE driver does this automatically, and also re-scales pre-emptively when the
largest total comes within two bits of the limit). Engines read the scale when they are built: **re-build engines after
changing the scale.**

Functional rates use the same scale: a function's value times `2^bits`, rounded (zero if negative or undefined;
`LIMIT` if out of range).

### 3.3 Random numbers

Each walker has a 64-bit state seeded from `numpy.random.default_rng(seed)` (`seeds_for`). Every draw adds the
golden-ratio constant and mixes (splitmix64). Two draws per event (three in the species-centred kernels, which choose
a group and then a reaction inside it). Because the generator is counter-based and the decisions are integer
comparisons, a walker's trajectory depends only on its seed and its starting state — not on the device, thread
scheduling, or the other walkers. That is what makes the GPU-equals-CPU test possible.

### 3.4 Time

The waiting time is `E / total` with `E = −ln((2k + 1) / 2^25)`, `k` the top 24 bits of a random word. `E` comes from
`species_kernel._nlog_int`, which uses 64-bit integer arithmetic only (a 64-entry table and a degree-4 series in Q30
fixed point) and then one exact conversion to single precision. It is therefore **bit-identical on the CPU, under CUDA
and on Metal**, within 3e-9 of the exact value beyond single precision's own rounding, and equal to the correctly
rounded value for 97 % of the 2^24 inputs (`tests/test_clock.py`). Until October 2026 the kernels took the math
library's single-precision `log` instead, which differs between the CPU and the GPU by one unit in the last place for
7.6 % of inputs, so a CPU and a GPU walker could part when an event fell right at a segment's end. `RK_CLOCK=libm`
(set before importing) restores that clock bit for bit, to reproduce results recorded with it.

The division by the total rate is single precision and the clock accumulates in double precision (on Metal as an exact
64-bit fixed-point integer, docs/KNOWN_ISSUES.md #19). Single precision affects *when* events happen at the level of
1e-7 relative, never *which* event. (`E` is capped at ln 2²⁵ ≈ 17.3 mean waiting times; the probability of needing more
is 3e-8 per event.)

A segment ends at the first event whose time would pass `tau`; that event is discarded. Because waiting times are
memoryless, discarding the partial wait and drawing afresh at the start of the next segment (or the next launch of the
same segment) gives exactly the same process. This is why a segment can be split into any number of launches.

## 4. The kernels

All kernels are written once as plain Python functions and compiled twice: with `numba.njit` (wrapped in a
`prange` loop over walkers) for the CPU and with `cuda.jit(device=True)` (one thread per walker) for the GPU. The
pattern is `build(jit)` → device functions → two thin wrappers. Constants are module-level `np.uint64` values so the
same source types identically on both targets.

### 4.1 Generated-code kernel — `codegen_kernel.py` (`CpuEngineG`, `GpuEngineG`)

One Python function is *written* for each model (`walker_source`) and compiled: the species counts are local
variables (GPU registers), rate constants are literals, every propensity and running sum is recomputed every event,
the reaction is found by comparing `r` against the running sums (`j += int(r >= c_q)`), and the state update is a
generated binary decision tree over `j`. No per-walker memory except the counts read at the start and written at the
end.

* Fastest by far for small networks (17.8 billion events/s on ExMISA, 7× the best general kernel).
* Cost per event grows linearly with reactions; compile time grows faster (GPU, measured: 1–2 s up to 65 reactions,
  13–17 s at 240–354, 120 s at 600; CPU compilation is slower still). The crossover with the general kernels is
  between 354 and 600 reactions (docs/RESULTS.md §4). `make_engine` refuses `"generated"` above
  `GENERATED_MAX_REACTIONS` (1,000) and names `"compact"` and `ezgillespz.nf` instead: on the desktop CPU the compile
  took 413 s at 600 reactions and had not finished after 5 h 40 min on `egfr_net` (3,749). `CpuEngineG` / `GpuEngineG`
  called directly still compile any size.
* Functional rates: each event computes every functional factor, from the lookup table when possible (§4.6).
* Compiled kernels are cached per (model, scale): rebuilding an engine at the same scale costs nothing.
* Picks the same reaction from the same random numbers as the reaction-centred kernel (both scan reactions in index
  order), so the two give identical walkers — a useful cross-check (tests/test_engines_cpu.py).
* `guard=True` (option, default off; `make_engine(..., "generated", ..., guard=True)`): an exact integer guard against
  uint64 wrap. One accumulator per event collects `bound - value` for every term shape the generator emits (a bound per
  species for single-species channels, a 31-bit split for longer products, checked 128-bit products otherwise, every
  third running sum, and a count line for counts passing 2^31 - 1), and one compare flags OVERFLOW iff the true total
  reaches 2^62 or a count reaches 2^31. Unflagged walkers are the unguarded walker's bit
  for bit; the cost is small up to ~65 reactions and large on big networks on the GPU (KNOWN_ISSUES #35). CPU and CUDA
  only.

### 4.2 Reaction-centred kernel — `network.py` (`CpuEngine2`, `GpuEngine2`; first version `CpuEngine`, `GpuEngine`)

A port of bngsim's large-network SSA: per walker, every propensity is a leaf of a sum tree (`2^bshift` children per
node; 64 by default); after a firing only the reactions in the dependency graph of the fired reaction are recomputed,
and the change is propagated up the tree. Choosing a reaction is a descent from the root.

The optimised version (`build2`) adds a per-walker presence bitmap (a two-reactant reaction whose partner is absent
before and after the firing is skipped without touching memory), batched tree updates (changes under the same parent
summed in registers, written once), and the root kept in a register.

* Memory per walker = 8 bytes × tree size ≈ 8.1 × reactions bytes: 31 KB at 3,700 reactions, 479 KB at 58,000 — too
  much for large ensembles of large networks.
* A firing in a large rule-derived network touches hundreds to thousands of reactions (FcεRI-γ: 1,105 on average),
  which is why the species-centred formulation below was developed.
* No functional rate laws.

### 4.3 Species-centred kernel — `species_kernel.py` (`CpuEngine3`, `GpuEngine3`; tables in `Layout3`)

A partial-propensity direct method. Instead of one rate per reaction, each walker stores one *group rate* per species:

```
G_s = x_s · ( U_s + H_s · (x_s − 1) + B_s )
U_s  sum of rate constants of the one-reactant reactions of s          (fixed)
H_s  sum of rate constants of the s + s reactions                       (fixed)
B_s  Σ over two-reactant pairs owned by s of  K_pair · x_partner         (kept per walker)
```

Every two-reactant pair `(a, b)` is *owned* by one of its species (the one with more partners), so it is counted
once. The `G_s` are the leaves of a sum tree; zero-reactant reactions share one extra leaf, and reactions with three
or more reactants get leaves of their own.

An event: pick a species from the tree; pick a reaction inside its group with a third random number (first the
`U` part, then `H`, then the owned pairs, walking only partners that are **present** — found by AND-ing a fixed
bitmap of the species' partners with the walker's presence bitmap, using `popc` to index). After the firing, for
each species whose count changed: adjust `B` and `G` of the present owners that list it as a partner (found the same
way), and recompute its own `G` (rebuilding `B` from scratch if it has just appeared — `B` is not maintained for
absent species).

Bitmap scans cost what the event needs, not what the network is: each species stores only the bitmap words where it
has partners, and each walker keeps a one-bit-per-word summary of non-empty presence words.

Compact walker state (Nov 2026): a walker keeps `B` only for species that own pairs (`bs`:
species → slot) and a tree leaf only for species whose own group can have a rate (`lf`: species → leaf; `ls`: leaf →
species). Leaves keep species order, so the tree picks the same species for the same random number as with a leaf per
species, and the walkers are unchanged. The one-reactant reactions of a species and the zero-order reactions are
chosen by binary search over running sums (`suC`, `zC`): the entry a linear scan finds. `Layout3(m, compact=False)`
keeps a `B` entry and a leaf per species (the wrap guard's layout, `guard=True`).

Partner trees (Nov 2026; option, default off): `Layout3(m, heavy=)`, `CpuEngine3(...,
heavy=)`, `GpuEngine3(..., heavy=)`. An owner chosen by `heavy` (a pair-count threshold, or a per-species threshold
array) keeps, after the `B` slots, a 64-ary sum tree over its pairs in pair order: leaves `pK x` partner count, one or
two levels above (`hb` base, `h1`, `h2` level offsets; `tq` maps a partner-side entry to its pair, `pkp` a pair to its
partner). Selection inside the owner's group descends the tree instead of scanning its present partners; pairs are in
partner order, the order the scan visits them in, so the descent lands on the pair the scan finds and the walkers are
the walkers without trees. A tree costs updates (every change of a partner of a present owner writes 2-3 levels) and a
rebuild when the owner appears, and saves the scan when the group is chosen. `GpuEngine3(..., heavy="gate", pilot=,
tau=)` lets **tree gate v3** (`tree_gate`) decide per owner from a cost model fitted on the RTX 5070 Ti (`GATE_COEF`)
and a short timed pilot; its answer is in `engine.gate`. With no `heavy=` no tree is built (the development repository's
default was 256 pairs; gate v3 chose no tree on each of the 7 RESULTS.md models). The wrap guard has no trees.

* Memory per walker (`bytes_per_walker()`): 4 bytes per species for the counts, 8 per pair owner for `B`, 8 per tree
  node, plus the presence bitmap: 47 KB for FcεRI-γ (76 KB before PR 2), 2.1 KB for the motivating example (2.5 KB).
* Typically 2–6× faster than the reaction-centred kernel on large networks; on GPU it degrades from evolved states
  because every walker reads and writes memory scattered over species-length arrays.
* No functional rate laws.

### 4.4 Compact kernel — `compact_kernel.py` (`CpuEngine5`, `GpuEngine5`)

Same method and arithmetic as the species-centred kernel; the difference is **where the walker's state lives**. A
walker keeps a small dense table of *slots*, one per species that is present:

```
G[slot]       group rate             BX[2*slot], BX[2*slot+1]  B and count (interleaved: read together)
SID[slot]     species id             S1[block]                 sum of G over each block of 16 slots
SLOT[species] slot+1 or 0            P                         presence bitmap + summary
```

An event picks a block from `S1`, a slot inside it, then a reaction in that species' group. When a species runs out,
the last slot moves into its place (slots stay dense). In evolved states of large networks a walker typically holds
20–100 of thousands of species, so its working set fits in a few cache lines.

* Memory per walker ≈ 28 bytes × capacity + 1–2 bytes × species: 2.7 KB for FcεRI-ji, 6.8 KB for FcεRI-γ (vs 479 KB
  reaction-centred).
* **Capacity** `C` (slots per walker) must cover the most species any walker will hold. `capacity_for(present_max,
  ns, margin)` rounds `margin × present_max + 16` up to blocks of 16. A walker that needs more is flagged
  (`OVERCAP`) and the segment must be repeated with a larger `C` (the WE driver doubles it automatically).
* The per-walker slot index widens with `C` (`slot_dtype_for`): 1 byte per species up to 255 slots, 2 up to 65,535,
  4 above, so a walker may hold up to 2^32 − 1 species at once (KNOWN_ISSUES #69). The Metal rule kernel stops at
  65,535 and refuses a larger `C`.
* Between segments the ensemble can stay in slot form (`segment_slots`, `pack`, `unpack`, `fit`), so a 58,000-reaction
  network is never expanded to one number per species per walker.
* **Functional rate laws** (only here and in the generated kernel): reactions with a functional rate are kept apart in
  groups sharing one rate expression. Per walker: `GEN[r]` the product of reactant counts, `FKS` each group's
  fixed-point factor and sum, `OBS` the observables the expressions read, updated with the counts. A count change costs
  one product; an observable change costs one evaluation per expression that reads it.
* **Options** (docs/RESULTS.md §12): `unsigned` (unsigned array indices; identical walkers; the default),
  `layout` on the GPU (which per-walker arrays are stored item-major; identical walkers; `compact_kernel.LAYOUTS`;
  default `"auto"`: under CUDA `"core"` up to 256 slots and `"scan"` above, `"rows"` under Metal) and
  `sort` (slots in order of copy number at each hand-over; same distribution, different trajectories). Measured on one
  GPU: up to ~35 species present, `layout="core"` gave 1.09–2.08×; with 100–290 present, `layout="scan", sort=True,
  unsigned=True` gave 1.09–1.18×. Variants are compiled by rewriting the kernel's array accesses
  (`compact_kernel._build5_variant`), so the source is written once in the plain form.

### 4.5 Rule-level kernel (prototype) — `rule_kernel.py` (`CpuEngineR`, `GpuEngineR`, `RuleModel`)

Works at the level of BioNetGen *rules*: a walker stores, for each reactant pattern of each rule, the number of ways
it matches the current mixture (a running sum over present species). A rule's rate is `k·M` (one pattern) or
`k·(M1·M2 − D)` (two patterns; `D` removes pairs within one complex). An event: rule rates from the sums → choose a
rule → choose one species per pattern weighted by copy number × matches → look the products up in a hash table keyed
by `(rule, species, species)`.

Here the dictionary and match counts are filled in advance from a BioNetGen-generated network
(`models/rules/*_pat.net` + `*_rules.json`), standing in for a rule engine; a `MISS` flag marks where an on-the-fly
rule engine would be called. Kernel source is generated per *variant* (how rates are computed, how species are found,
how sums are updated, state layout, memory layout); `rule_gpu.py` measures each step. The defaults are the fastest
measured: generated rates, net-change updates, lean state (hash index, 32-bit counts), slots sorted by copy number,
GPU memory layout chosen from the capacity. On the GPU the best variant runs 1.25–3.3× the compact kernel on the three
Gupta & Mendes models (docs/RESULTS.md §7). It is a prototype here: no functional rates, and no rule engine; the network-free engine (§4.7) has both.

`rules="incr"` keeps every rule's rate per walker, plus a sum per block of 16 rules, and after an event recomputes
only the rules whose pattern sums or pair counts that reaction changed (`p_rule` maps a pattern column to its rule).
The rule is found block first, then within the block: the same rule as a scan of running totals, so walkers match
`"generated"` exactly. It needs `update="net"` and costs `(R + ⌈R/16⌉) × 8` bytes per walker (`cum_columns`). A rule's
rate is then held below 2^60, so that a block sum is exact; above that the walker flags overflow, as for the total.

Dictionary keys are `rule << 54 | species << 27 | species` (`KEY_RULE`, `KEY_SP`): up to 2^27 − 1 species, the layout
the rule engine uses.

Engines take walkers as dense counts (`segment(X, …)`) or as slot tables (`segment_slots(SID, CNT, N, …)`, which
returns the same three tables): species ids, copy numbers, and slots used per walker. The weighted-ensemble loop uses
the slot tables, so a large network is never expanded to one number per species per walker. With `order="count"`
(the default) slots handed in are sorted by copy number. Rebuilding an engine for a new fixed-point scale
recomputes only the rate tables.

### 4.6 Functional rate laws in detail

`bng_expr.py` parses each expression into a small tree (`("num", v) | ("obs", k) | ("fun", k) | ("un", op, a) |
("bin", op, a, b) | ("call", name, args)`), folds constants, evaluates it with NumPy on the host, and emits Python
source for the kernels (`source()`; small integer powers become products).

At set-scale time (`NetModel._build_tables`), an expression that reads **one or two observables** is tabulated over
their values (`FT`; one observable: at least 4,096 entries, up to 65,536, sized from 4× the largest value seen; two:
up to 2²⁰ entries). The kernel reads the table; a value beyond the table, or an expression of three or more
observables, is evaluated in double precision by code generated from the expression and compiled into the kernel
(the compact kernel generates one `fval(k, OBS, i)` per model). Both paths give the same fixed-point value, so tables
on and off give **identical walkers** (validation/fn_validate.py test 9; example 05). `model.note_states(X)` records the
largest observable values so the next `set_scale` sizes the tables to cover them.

### 4.7 Network-free: the lazy rule-level kernel — `ezgillespz.nf` (`LazyRuleModel`, `LazyCpuEngine`, `LazyGpuEngine`)

The rule-level kernel of §4.5 reads its dictionary and pattern counts from a network BioNetGen generated in advance.
`ezgillespz.nf` fills them as the walkers go, from the model's rules and its seed species alone, so it runs models
whose network cannot be generated (the T-cell receptor model, whole-cell scale). A rule engine written in Rust
(`rbe`, source in `nfengine/rust`, installed as a wheel: `nfengine/README.md`) reads the model, matches rule patterns
on species, applies rules and gives every species a canonical key.

```python
from ezgillespz.nf import lazy_model as lz
lm = lz.LazyRuleModel("models/nfsim/fceri_x1.xml")      # BioNetGen XML (writeXML); BNGL through nf.bngl_front
lm.auto_scale()                                            # fixed point: initial total rate about 2^46
eng = lz.LazyGpuEngine(lm, 96, rules="incr", lanes=8)     # or LazyCpuEngine(lm, 96, rules="incr")
SID, CNT, N = eng.start(65536)                            # walkers in the seed state, as slot tables
o = eng.segment(SID, CNT, N, seed=1, tau=1.0, defer=True, budget=200)
```

**What is filled when.** A species' pattern counts (centre counts of every rule's reactant patterns) are worked out
the first time it appears. A dictionary entry (rule, species, species) → reactions, weighted by the number of places
the rule's reaction centre can go, is filled the first time a walker needs it. A walker that needs a missing entry
stops *before* the event, leaving its copy numbers, clock and random state as they were (`nf.rule_kernel`,
`resume=True`); the host fills the entries asked for and relaunches, and the walker makes exactly the event it had
drawn (drawing again would bias the choice against outcomes that needed the engine). `defer=True` fills one launch's
misses during the next launch, on the same schedule on CPU and GPU, so the dictionary grows in the same order and the
two stay identical walker for walker.

**Rates.** A one-pattern rule fires at k × (centre count) / g, a two-pattern rule at k × (M1·M2 − D) / g, g being the
number of ways the rule's symmetries permute its reaction centre. Each dictionary entry is checked when it is filled:
its reactions' weights must add up to the count the kernel used to choose it. Rule applications BioNetGen rejects
(wrong number of products, include/exclude_products, a bond broken inside a ring) stay in the count and fire a null
reaction with the missing weight: that adds events that change nothing, not a change in the process.

**Features.** Synthesis and deletion of molecules and species, include/exclude, fixed (clamped) species, functional
rate laws (`Function`, `MM`, `Sat`, `Hill`, `TotalRate`; `fn_kernel`, with `dmath` so CPU and GPU round alike and
the GPU code compiled without fused multiply-add), and local functions (one kernel rule per class of a rule's
matches, added as species show them); and energy patterns (energy BNGL; rbe 0.6). An `Arrhenius(phi, Ea)` rule's rate
is `exp(-(Ea + phi·ΔG))` for each reaction, `ΔG` the change of the energy patterns' free energy from reactants to
products (each pattern weighted by its matches over its automorphisms, as BioNetGen's `EnergyPattern` does; a
reversible rule's reverse half gets `1 − phi`). The kernel treats it like a local rate law: one kernel rule per class of
matches, added as species show them. On one reactant a class is the rate of the reaction the match gives; on two it is
the match's energy neighbourhood (the molecules within the energy patterns' diameter of the matched ones, with their
states and bonds), which fixes `ΔG` with any partner, and each pair of classes gets the rate its representative matches
give. Refused at load: an energy pattern not connected by its bonds, an activation energy given as a function, and, as
before, compartments and rules with three or more reactant patterns. Exact against BioNetGen 2's networks and rates on
all 22 energy models with a network (`models/nf_energy.zip`, docs/RESULTS.md §19), and the GPU reproduces the CPU.
`LazyRuleModel(..., class_inputs=True)` (rbe 0.6.0-dev.3) keys the classes of a local rate law's matches by the local
values its factors read, and a one-reactant Arrhenius rule's by its reaction's energy-pattern changes `dw`, instead of
by the value at the model's parameters; `lm.rule_inputs` gives per kernel rule what its constant is computed from, so it
can be evaluated at other parameters (per-parameter-set constants). Where no two classes share a value the walkers are
the default's draw for draw; where they do (energy patterns with `Gf` 0, symmetric local laws) the classes split into
more kernel rules (same law, different draws). Default `False`.
On the GPU, a two-sided binding model with energy runs at 0.84–1.06× the speed of its mass-action twin (20 kernel
rules against 6; two runs).

**On the GPU.** `lanes` 2–32 puts a group of lanes on each walker (`coop_rule_kernel`: rule rates, block sums and the
species scan split over the lanes, every choice from the same random numbers by the same cumulative test, so results
match the one-thread kernel). `core` keeps the most common species (ids below `core`) at fixed positions, without
slots. `tail` finishes the last few walkers of a segment on the CPU; `budget` caps events per walker per launch (exact:
waiting times are memoryless). `compact(lm, states)` renumbers the species when the dictionary has grown large.
The dictionary is never pruned by itself: a long chain of segments on a model that keeps making new species (a long
template, a polymer) must compact between segments, or run through `nf.machine`, which compacts past `gc_cap`
(`LazyWeightedEnsemble` takes `gc_cap=` too; off by default);
`fill()` raises `DictionaryMemoryError` once the process passes `lazy_model.MAX_GB` (default half of physical memory;
`EZ_LAZY_MAX_GB` overrides it), or once the machine is nearly out of memory while this process holds a large share of
it (`MIN_FREE`; KNOWN_ISSUES #45).
`we_lazy.LazyWeightedEnsemble` is the weighted-ensemble loop (§7) on this model; `python -m ezgillespz.nf.machine`
runs plain trajectories on the GPU and the CPU at once.

**One rule kernel or two.** `nf.rule_kernel` is a fork of `ezgillespz.rule_kernel`, as it stood in the network-free
work's frozen v1: it adds resumable misses, the dense core, functional rate laws and kernels kept on disk (`kcache`:
each variant's source written to a module file in the user's cache folder, `RK_KERNEL_CACHE` to move it or `off`), and
it compiles with Numba CUDA directly, so the backend layer's transpiler cannot carry it to Metal. On Metal,
`LazyGpuEngine` dispatches instead to `nf._metal_nf`, which writes the one-lane and cooperative kernels in MSL
by hand, with software double precision for functional rate laws; the network-free engine thus runs on the CPU, CUDA
and Metal. On an AMD GPU `nf._hip_nf` runs the Metal host path and kernels: it converts the kernels to HIP C++ and
copies between host and card what the shared memory of a Mac makes unnecessary, sending only the table rows written
since the last launch (`EZG_HIP_VERIFY=1` compares every array at every launch). The graph store's engines (§4.9) run there the same way. The per-rule rate precision, the incremental rate table and the key layout (§4.5) are the same code in the
two Python kernels. Bringing the fork onto the backend layer is open (KNOWN_ISSUES #23).

### 4.8 The original register kernel — `benchmarks/ssa_bench.py`

The first study: ExMISA with its network embedded in the script; one walker function written per arithmetic (`f64`,
`int64`, `f32fine`, `f32lattice`) and state update (`branch` or `table`). It is the ancestor of the generated-code
kernel and the evidence for fixed-point arithmetic. Kept as a benchmark, not as library code.

### 4.9 Network-free through the gel point: the graph store — `ezgillespz.nf.gstore` (`GStoreModel`, `Engine`)

A species dictionary (§4.7) cannot follow gelation: in a gel one complex holds most molecules and becomes a new species
at every event. `ezgillespz.nf.gstore` keeps each walker's molecules as a labelled site graph instead (each
component's state and bond partner, each molecule's complex, and per reactant pattern the list of its images), so the
cost of an event does not depend on how many different complexes exist. It samples the same process as §4.7 (k × centre
count / g for one pattern, k × (M1·M2 − D) / g for two, a two-pattern rule joining two different complexes).

```python
from ezgillespz.nf import gstore
gm = gstore.GStoreModel("ft_tlbr.xml")          # BioNetGen XML (writeXML), read by the package's rbengine
e = gstore.Engine(gm, n=65536, seed=1, device="gpu")   # variant: base+coop on the GPU, base on the CPU
e.run(10.0)                                     # every walker advances by the same tau
e.largest(), e.bonds(), e.complexes(), e.flags()
```

**What it runs.** Rules whose reactant patterns are one molecule (with tests on its own components) or one bond (two
molecules joined by exactly one bond), with operations bond / unbond / state change on the reaction centre, and a
static pool of free seed molecules. Every reachable state is then a forest and every unbinding splits a complex.
Anything else is refused when the model is compiled, by name and with the reason: creating or deleting molecules,
three or more molecules or two or more bonds in a pattern, ring closure, functional rate laws, include / exclude,
product checks.

**One event.** The rule by the fixed-point cumulative sum (§3, the same `krate` / block scan / `OVERFLOW` rule as the
other kernels); one image uniformly for a one-pattern rule; for a two-pattern rule, rejection in selection (draw an
image of each pattern, accept if they lie in different complexes), exact whatever the number of trials, with an exact
direct sampler taking over after `GSTORE_JMAX` (2^24) trials, so no walker is ever flagged for it. A bond merges two
complexes; an unbond runs an interleaved search from both ends to find the smaller piece. Random words per event:
1 (clock) + 1 (rule) + 1 or 2J (choice, J trials; 2 more past the cap).

**Variants.** `coop` (GPU): a connectivity search longer than `GSTORE_BUD` molecules (default 64) is parked and finished
by the walker's whole warp. It is the GPU default because without it the GPU falls behind the CPU on large gels
(docs/RESULTS.md §20). `uf` (union-find complexes) is an option. Every variant gives the same walkers as `base`,
bit for bit, on both devices.

**Where it pays.** The GPU's throughput is over an ensemble: at 65,536 walkers, 59 M events/s is about 900 events per
second per trajectory. For one long trajectory, use the CPU.

### 4.10 Two extensions of the generated kernel

* **Per-walker parameter sets** — `codegen_params.CpuEngineGP(model, KT)` / `GpuEngineGP(model, KT)` with
  `KT = codegen_params.rate_table(model, rates_per_set)` (`scale_for` picks one fixed-point scale for every set);
  `segment(X, PI, seed, tau)` takes the parameter-set index per walker. Identical to the literal kernel for each set
  (docs/RESULTS.md §21). CUDA only on the GPU (the table is a launch argument; `set_table` swaps it without a recompile).
* **Time-varying rate constants** — `codegen_timevar.Schedule(edges, {reaction: rates_per_bin})` on a uniform grid,
  `prepare_bounded(model, sched)` for the scale (from the bound total), `CpuEngineGT` / `GpuEngineGT` with
  `segment(X, seed, tau, t0=...)`; exact by thinning, null events returned as `nulls` (§21). Constant-rate networks only.

### 4.10b Walkers that move — `ezgillespz.moving`

Each walker has a position and a heading, swims straight between events, and its rate laws read a field at its own
(x, y). `Motion({observable: "expression in x and y"}, speed, moving=species, turns=[reactions])`, `start(n, seed)` for
the positions, `prepare(model, motion, X, P)` for the scale, `make_engine(model, motion, device)` with
`segment(X, P, seed, tau)`. Exact by thinning: interval arithmetic on the rate law's own expression bounds every rate over
a stretch of at most `window` time units; `window` changes the speed, not the law. GPU = CPU walker for walker
(docs/RESULTS.md §22). CUDA only on the GPU; no turning while moving, no walls.

### 4.11 Colonies of interacting cells — `ezgillespz.colony` (`ColonyModel`, `ColonyEngine`)

One walker is one colony: a list of cell slots (each a small vector of integer counts) and a shared pool. The colony is
one continuous-time Markov chain, sampled exactly by the direct method with the package's arithmetic (fixed-point
integer rates, splitmix64, the integer -ln, float64 time, no fastmath; one source for numba.njit and CUDA, GPU = CPU
walker for walker). The model has pool reactions (`0 -> S`, `S -> 0`), cell reaction families with a per-cell weight
h = 1, x, x y or x (x - 1) / 2 times an optional pool factor (the pool count, a 1-D sensing table g(S), or a 2-D table
g(S, n) of the pool count and the live cell count), and two actions: `remove` (washout: the last live cell moves into
the slot) and `divide` (after the family's event the division species reaches a threshold: every species is split
Binomial(x, 1/2) by the popcount of fair random bits, `copy=` species are inherited, the daughter is appended at slot
n). An event chooses the class by an exact integer cumulative sum, then the cell by per-family block sums over blocks
of 16 slots. Tables are rounded once at build (`Tables.table_eta` reports the error per table). Flags: `OVERFLOW`,
`OVERCAP` (a division found no free slot: a larger C), `TABRANGE` (a strict table read past its end), `XOVERFLOW` (an
int32 count wrapped), `BADSEL`. Options that leave every trajectory unchanged: `reuse=True` (default), `resident=True`
(state kept on the device; `pull` / `push`), `resample(st, parents)` (weighted-ensemble gather), `order="dev"`.

```python
from ezgillespz import colony as col
m = col.ColonyModel(["Off", "On", "R", "G"], ["Q", "S"])
m.pool_reaction(1.0, reactant="Q", delta={"Q": -1})
m.cell_reaction(27 / 128, cell=("Off", "R"), pool="Q", pool_table=g, pool_table_len=L, pool_table_strict=True,
                pool_bits=30, delta={"Off": -1, "On": +1})            # per cell k g(Q) Off R
m.cell_reaction(1 / 32, cell=(), pool="S", delta={"G": +1}, pool_delta={"S": -1}, action="divide")
m.cell_reaction(0.5, cell=(), action="remove")
m.division("G", 1, copy=("Off", "On"))
eng = col.ColonyEngine(m, C=208, bits=col.choose_bits(max_total_rate), device="gpu")
st = eng.init(W, cells=cells, n0=64, pool=[q0, 16], seed=1)
eng.run(st, tau)          # in place; st["X"] (W, C*S) cells, st["NC"] live cells, st["Y"] pool
```
The block scan is linear in n / 16 (fine to about 10^3 cells per colony); one pool factor per family; at most two cell
reactants; constant rate constants. Example: `examples/12_colony_quorum.py`. Tests: `tests/test_colony.py`.

## 5. Choosing a kernel

| Network | Functional rates | Use |
|---|---|---|
| ≲ 350 reactions | either | **generated** (GPU); on CPU generated ≲ 130 reactions, otherwise compact |
| larger | no | **compact**; time species-centred too (it won on multisite_phos) |
| larger | yes | **compact** (only option) |
| tiny ensembles (< ~4,000 walkers) | — | the CPU: the GPU is not full |

A rule-based model that gels (multivalent binding past the gel point) needs `ezgillespz.nf.gstore` (§4.9) when its
rules are local; a species dictionary cannot keep up with it.

If the model is also available as rules (`RuleModel`), the rule-level engines are candidates too; in the
weighted-ensemble loop with 30,000 GPU walkers they were 1.4–2.7× the compact engine on the three Gupta & Mendes models (docs/RESULTS.md
§11).

`weighted_ensemble.candidates(model, device, rule_model=None)` encodes these rules and `WeightedEnsemble(engine="auto")` times the
candidates on the real ensemble after three iterations and keeps the fastest (`examples/03_choose_a_kernel.py` does
the same by hand). Always measure from an **evolved** ensemble: at the initial state a few hub species hold all the
molecules and events touch thousands of reactions, while evolved walkers mostly fire unimolecular reactions of small
complexes — rates and the ranking of kernels change (docs/RESULTS.md §2).

Memory per walker (`engine.bytes_per_walker()`) bounds the ensemble size: with 6–8 GB free on the GPU, the
reaction-centred kernel cannot hold 16,000 walkers of FcεRI-γ, the compact kernel can hold 256,000.

## 6. Running on the GPU

* **Walkers per launch.** Throughput rises until ~50,000–250,000 walkers (the GPU's threads are full) and is poor
  below ~4,000. Use `tpb=128` threads per block (block size made no measurable difference, 32–512).
* **Lockstep groups.** The GPU executes 32 threads (a warp) together; a warp's step takes as long as its slowest
  walker's path. Measured: a warp of 32 live walkers takes 3–9× as long per step as a warp with 1 (cost_bench), so
  divergence and scattered memory dominate in the general kernels.
* **Sort walkers by rate.** A launch takes about `a · max(E_i) + b · Σ E_i` (fast_bench): the walker with the most
  events sets a floor. Ordering walkers so that neighbours fire at similar rates raised ExMISA throughput 27 %. The WE
  driver orders walkers by their parent's event count before each segment, fewest first by default (`sort=True` or
  `"asc"`); `sort="desc"` (busiest first, so they start in the GPU's first round of threads) was as fast or faster
  on every ensemble measured, up to 1.40×, but sorting at all can cost 4–10 % when walkers differ in cost per event
  (docs/RESULTS.md §13). Keeping
  every lane busy instead (persistent threads taking the next walker) gained only a few percent once walkers were
  sorted.
* **Diversity is not the problem; state is.** Evolved ensembles of copies of one walker run as slowly as distinct
  walkers (diag_bench): the slowdown from the initial state comes from what evolved states cost per event.
* **Watchdog.** On Windows the display driver resets a GPU that stays busy for ~2 s. All scripts split a segment into
  launches of ≤ 1 s (`chunks`, estimated from the measured rate); the WE driver does the same, or, with
  `max_launch_events=N`, from the expected events only (machine-independent; KNOWN_ISSUES #40). On a headless Linux GPU
  this is unnecessary but harmless.
* **Memory layout matters for scattered state.** For the rule kernel, storing per-walker arrays transposed (item,
  walker) so that neighbouring threads read neighbouring addresses gave up to 2× (rule_gpu, steps H–M). For the
  compact kernel the same change (`layout=`) gave up to 2.08× with few species present per walker and nothing with
  many (docs/RESULTS.md §12); it is an option, not the default.
* **Choosing the device.** Scripts pick the GPU whose name contains `5060` (the development machine) or GPU 0;
  pass `--device NAME_OR_INDEX` / `--gpu` to choose another.

* **Native integer instructions.** Under CUDA the kernels' population count, 64 × 64-bit high product and the clock's
  leading-bit search use libdevice (`popcll`, `umul64hi`, `clzll`; `_cuda.py`, `CudaBackend.integer_intrinsics`)
  instead of the portable Python helpers, which compile to 12–20 instructions each. On the CPU the high product is a
  128-bit multiply and the count is `llvm.ctpop` (`_cpu.py`), each checked against the portable helper when first
  built. The values are the same, so the walkers are. `EZG_NATIVE=0` turns the CPU ones off.
* **SIMD lanes on the CPU.** For mass-action networks of up to 48 reactions the CPU generated-code engine can run
  eight walkers per core in lockstep, one per 64-bit vector lane (`_simd.py`): the scalar walker's arithmetic lane by
  lane, written as LLVM IR with the model's constants and compiled for the host CPU through llvmlite. It is opt-in
  (`simd=False` by default): `CpuEngineG(simd=None)` enables it after checking that it reproduces the scalar walker
  exactly on a test batch and runs faster on the machine with all threads (`simd=True` forces it after the exactness
  check; `EZG_SIMD=0` disables it), and `engine.simd_reason` says why it is on or off.
* **Unsigned indices everywhere.** The species- and reaction-centred kernels take unsigned array indices too
  (`unsigned=True`, the default except under Metal), as the compact kernel does.
* **Compact kernel, phase 2.** A firing's effect on the B of every owner that has a changed species as a partner is
  pre-aggregated per reaction and owner on the host (`compact_kernel._reaction_partner_deltas`, modulo 2^64 like the
  kernel), split into owners whose own count is unchanged (B, G, block sum and total updated) and owners that also
  changed (B only; G is rebuilt in phase 3). This replaces the nested bitmap/rank traversal. Owners with at most
  `DIRECT` partners are probed through SLOT directly; groups with one reaction skip the inner draw.
* **Hand-over of the compact kernel.** Under CUDA only the int32 slot counts cross the bus (4 bytes per slot each way);
  the device builds and reads the count entries of BX (16 bytes per slot) itself, and the host no longer builds BX.

### 6.1 Metal (Apple silicon)

There are two GPU backends behind `device="gpu"`: Numba CUDA where an NVIDIA driver is present, and Apple Metal
where there is an Apple GPU (`device="metal"` forces Metal). The CUDA path compiles the kernels with Numba; the
Metal path does not use Numba at all.

* **How it works.** The two backends sit behind one interface, `ezgillespz/_backend.py`. An engine describes its
  kernel once — `KernelSpec`: the device function, its scalars and arrays, which parameters the entry fills per
  thread (`subs`), how the returned values are written back (`writeback`), and its read-only tables — and the
  backend turns that description into something launchable. `CudaBackend` writes the `@cuda.jit` entry wrappers (and
  compiles them with Numba); `MetalBackend` transpiles the same Python sources to MSL. Neither engine class
  mentions a GPU: `GpuEngine5(model, C, backend=backend)` is identical on both.
  * `ezgillespz/_metal_rt.m` (Objective-C) wraps the few Metal calls the library needs — compile an MSL source into a
    library, make a compute pipeline, allocate a shared-memory buffer, dispatch a 1-D grid — and is compiled to
    `build/libmetalrt.dylib` with `xcrun clang` on first use. `ezgillespz/_metal.py` drives it through ctypes.
  * `ezgillespz/_py2msl.py` generates the kernels: it reads the same Python sources the CPU engines compile
    (`build3`, `build5`, `walker_source` and the device functions they close over), infers types, and emits Metal
    Shading Language. There is no second implementation of any kernel.
* **What the GPU does not have.** MSL has no `double` on Apple silicon, so the segment clock `t` is accumulated as
  a fixed-point 64-bit integer rather than in float64 (docs/KNOWN_ISSUES.md §19). Reaction choice is exact integer
  arithmetic and unaffected; ~1 walker in 1,000 ends a segment one event away from the CPU. MSL also allows only 31
  buffer bindings per kernel, while the
  compact and species-centred kernels take 50–70 arguments, so the read-only tables are packed into one buffer at
  model-fixed offsets and the per-launch scalars into another, and the kernel reinterprets slices of them.
* **Thread groups.** 128 threads per group, as with CUDA; the grid is one thread per walker.

## 7. The weighted-ensemble driver

`ezgillespz/weighted_ensemble.py` is a self-contained WE loop:

1. propagate every walker one segment (`Engine.run`, with automatic retries: more slots on `OVERCAP`, coarser scale on
   `OVERFLOW`);
2. progress coordinate = `X @ W.T` (a weight matrix, or group names from the .net file);
3. recycle: walkers satisfying `target(pc)` add their weight to this iteration's flux and restart at the initial state;
4. bins: anything with `.assign(pc) -> bin index` (`RectBins(edges_per_dimension)` and
   `AdaptiveVoronoiBins(centres, max_centers=300)` provided); bins that also have `.update(pc, iteration)` are given
   the walkers' end points after each iteration (WESTPA's adaptive Voronoi binning as WEBNG sets it up: the walker
   farthest from every centre becomes a new centre; it reproduces WESTPA's centres and bins exactly, docs/RESULTS.md §17);
5. resample within each bin to `target_count` walkers using WESTPA's rules (split walkers heavier than twice the ideal
   weight, merge the lightest whose sum is at most the ideal weight, then split the heaviest / merge the two lightest
   until the count matches; a merged walker keeps a parent's state chosen with probability ∝ weight);
6. gather the children.

```python
sim = we.WeightedEnsemble(model, pcoord, bins, target_count, tau, target=None, engine="auto", device="auto",
                          seed=1, sort=True, headroom_bits=6, start=None, verbose=False, rule_model=None, allow=None,
                          engine_options=None, resample_streams=False)
# rule_model: a rule_kernel.RuleModel on the same NetModel; adds the engines "rule", "rule+bitmap",
#             "rule+incr" and "rule+bitmap+incr" (rule rates kept per walker; §4.5)
# allow:      with engine="auto", only these engines are candidates
# engine_options: {kind: keyword arguments}, e.g. {"compact": {"layout": "core"}} (docs/RESULTS.md §12)
# sort:       walker order before each segment by the parent's event count: True / "asc" (default), "desc", False (§13)
# resample_streams: False (default, legacy Numba RNG) or True (per-bin splitmix64 streams, parallel over bins)
sim.run(n_iter, observe=lambda s: ...)   # s.last = {"pcoord", "weights", "bins"} before resampling
sim.flux, sim.n_walkers, sim.events, sim.timing   # per-iteration results and time per part of an iteration
```

By default resampling draws serially from Numba's `np.random` state (seeded from `seed`), keeping trajectories
identical to earlier versions. With `resample_streams=True` (or passing an explicit `seed=` to
`weighted_ensemble.resample`), resampling runs the bins in parallel on all CPU threads and each bin draws its merge
choices (which parent a merged walker copies; the random numbers never decide a weight) from its own splitmix64 stream,
started from a hash of the run's seed, the iteration number and the bin label. The results are then identical, bit for
bit, with any number of threads and one bin after another (`resample_serial` is the reference), and they do not depend
on anything else in the process: two ensembles stepped alternately give what each gives alone, and a run restarted at
iteration k from its saved ensemble makes the same choices. RTX 5060 machine, 16 threads, 30,000 walkers in 300 bins:
10.9 ms serial, 2.6 ms in parallel.

Between segments the ensemble lives on the host (dense counts, or slot tables for the compact and rule-level
kernels). Measured
overhead: the kernel takes 89–99 % of an iteration on networks of 65+ reactions with 30,000 walkers; on ExMISA the
kernel is so fast that resampling (12 ms) is a third of the iteration (docs/RESULTS.md §6), and with adaptive
Voronoi bins at 23,000 walkers it is half (13–14 ms of 27–30 ms, §17). Resampling is a Numba host function; moving it
to the GPU is the next step for small models.

Seeds: iteration `k` uses `seed·1000003 + k` for the kernel and a separate Numba RNG for resampling by default (or the
streams `(seed, k, bin)` when `resample_streams=True`), so a run is reproducible from `seed`.

## 8. Using the kernels from WESTPA / WEBNG

The driver in §7 is enough to estimate fluxes and probabilities, but if you already run WESTPA (directly or through
WEBNG) the natural integration is a **custom propagator** that hands all segments of an iteration to one GPU call
instead of launching one simulator process per segment. The outline (not tested in this repository — WESTPA is not a
dependency here):

```python
import numpy as np, ezgillespz as gg
from westpa.core.propagators import WESTPropagator
from westpa.core.segment import Segment

class GpuSSAPropagator(WESTPropagator):
    def __init__(self, rc=None):
        super().__init__(rc)
        self.model = gg.load_net("model.net")
        self.tau = ...                                   # your segment length
        gg.prepare(self.model, target_events=...)        # scale; re-run if the ensemble's rates grow
        self.engine = gg.make_engine(self.model, "compact", "gpu")
        self.W = np.array([self.model.groups[g] for g in ("A_tot", "B_tot")])

    def propagate(self, segments):
        X = np.array([seg.data["counts"] for seg in segments], dtype=np.int32)   # where you keep the state
        out = self.engine.segment(X, seed=..., tau=self.tau, chunks=...)
        if (out["events"] < 0).any():
            ...                                          # flag: re-scale / more slots, rebuild, repeat (§9)
        for seg, x in zip(segments, out["X"]):
            seg.data["counts"] = x
            seg.pcoord = np.vstack([seg.pcoord[0], x @ self.W.T])
            seg.status = Segment.SEG_STATUS_COMPLETE
```

Points that matter in such an integration:

* keep the walker state (species counts, or slot tables for big networks) in WESTPA's per-segment data instead of
  restart files, and batch *all* segments of the iteration into one `segment()` call — the GPU needs tens of thousands
  of walkers to pay off;
* the progress coordinate WESTPA stores per segment is usually several points per segment; split `tau` into that many
  sub-segments (calls or `chunks`) and record the coordinate after each, as `benchmarks/ssa_bench.py` does in-kernel;
* seeds must differ per iteration (and per walker, which `seeds_for` handles);
* match the propensity convention of whatever produced your reference results (§2).

What WESTPA itself costs was measured with CPU simulators (docs/RESULTS.md §16; working propagators for bngsim and
NFsim, WEBNG's restart plugin and a timing plugin are in `benchmarks/westpa_compare/sim/`): outside the simulator,
WESTPA's own work came to 0.39–1.05 ms per walker per iteration on 2 cores. With 5,000-event segments that alone caps
the loop at about 5–13 M events/s whatever the propagator, while this repository's loop ran 20–33 M ev/s on the same
two cores. A GPU propagator inside WESTPA would therefore be limited by WESTPA, not by the GPU; the loop in §7 avoids
that cost.

## 9. Flags, failures and how to recover

A kernel never returns a silently wrong walker. Problems are reported in `out["events"]` as large negative codes
(`compact_kernel.flag_of` / `rule_kernel.flag_of` decode them; the compact and rule engines also return `out["flag"]`):

| Flag | Value | Meaning | Recovery |
|---|---|---|---|
| `OVERFLOW` | −2⁴⁰ | total rate (or a functional factor) left the 62-bit range | lower the scale (more headroom), rebuild engines, repeat the segment |
| `OVERCAP` ("capacity") | −2⁴² | compact/rule kernel: a walker needed more slots than `C` | larger capacity (`capacity_for(..., margin)`), repeat |
| `BADSEL` | −2⁴¹ | a selection walked off its list — an internal invariant was broken | a bug: please report with model and seed |
| `MISS` | −2⁴³ | rule kernel: a (rule, species, species) combination missing from the dictionary | expected only with an incomplete dictionary |

A flagged walker stops for good in that call; its `X` row is not meaningful (the compact engines return `X=None`).
`nf.gstore` raises only `OVERFLOW`, counted by `Engine.flags()` (the rejection cap hands over to an exact sampler
instead of flagging).
The benchmarks retry with more headroom or slots automatically; `WeightedEnsemble` does as well.

Other failures:

* `ValueError: ... does not handle functional rate laws` — use the generated or compact kernel.
* `ValueError: fixed-point scale 2^b cannot hold the smallest rate constant` — the rate constants span more than ~2⁵⁰;
  rescale time units or split the model.
* `ImportError: numba.cuda could not be imported` — numba-cuda without its CUDA libraries; `pip install "numba-cuda[cu12]"`.
* `AttributeError: module 'numpy' has no attribute 'row_stack'` while compiling a GPU kernel — numpy ≥ 2.5 with
  numba-cuda 0.30; install `numpy<2.5`.

## 10. How correctness is established

Layers, each run by a script in this repository:

1. **Internal consistency** — after a run, every incrementally maintained structure (trees, sums, `B`, bitmaps, slot
   maps, observables, functional factors) equals a rebuild from the counts (`consistent` in the CPU engines;
   fn_validate test 4 compares every few events).
2. **GPU = CPU** — same kernel, same seeds, identical final state for every walker (net_bench, fn_validate test 5,
   rule_bench, tests/test_gpu.py, example 02). Any indexing or race error in a port shows up here immediately.
3. **Kernels agree with each other** — generated = reaction-centred exactly; table lookup = in-kernel evaluation
   exactly; unsigned-index variant = original exactly; the earlier compact kernel = the new one on models without
   functions.
4. **Exact answers** — birth–death (Poisson at every time), Schlögl and gate chains (matrix exponential of the chain),
   rare-transition flux into the Schlögl upper state.
5. **Against bngsim** — species counts and per-reaction firing counts after a segment, from the start and from evolved
   states, on eight published networks (z-scores; ≤ 3 % beyond |z| = 3 out of hundreds compared).

6. **Against WESTPA** — the same case run by WESTPA with bngsim and by this loop gives the same weighted means
   (gene switch, FcεRI ×1), and the adaptive Voronoi bins reproduce WESTPA's centres and bin assignments exactly
   (docs/RESULTS.md §16, §17; `benchmarks/westpa_compare/`).

`pytest` runs fast versions of 1–4 on the CPU (and 2 on a GPU when present), and checks the adaptive Voronoi bins
against WESTPA's when WESTPA is installed.

## 11. Extending the code

**Add a kernel.** Write the per-walker functions as plain Python using only scalar arithmetic, arrays passed in, and
the constants from `species_kernel` (`U`, `F`, `T`, `GAMMA`, `_mix`, `_mulhi`, …); wrap them in `build(jit)` and
produce CPU (`nb.njit` + `prange`) and GPU (`cuda.jit` + `cuda.grid(1)`) wrappers as the existing kernels do. Give the
engine a `segment(X, seed, tau, chunks, count)` returning the same dict. Then: a `consistent()` check on the CPU,
GPU = CPU from the same seeds, and a statistical comparison with an existing kernel.

**Generate source per model or variant** when constants or structure are known per model — the generated kernel,
`compact_kernel.fval_source`, `rule_kernel.walk_source` and `kernel_variant` (an AST rewrite of the compact kernel)
show four ways. Numba compiles whatever source you `exec`; key compiled kernels on the source text so they are reused.
A module rebuilt from source inside the package needs `__package__` set (see `kernel_variant.make`).

**Things measured** (docs/RESULTS.md):

* adopted: unsigned array indices on the CPU (§8, §12; the default since 4 October 2026), and in every kernel since
  the performance pass; the compact kernel's `"core"` layout up to 256 slots under CUDA;
* options: item-major layouts and sorted slots for the compact kernel (§12), most-first walker order in the
  weighted-ensemble loop (§13);
* tried and not adopted: lane refill (§13), a group of lanes per walker (§14), count bands (§15, measured only);
* still open: moving resampling to the GPU for small, very fast models (half of a GPU iteration with adaptive
  Voronoi bins on the gene switch, §17).

**Add a binning scheme.** It needs `.assign(pc) -> bin index per walker`, and `.update(pc, iteration)` if it adapts
during the run (called once per iteration with the walkers' end points, before resampling's result is gathered).
`AdaptiveVoronoiBins` is the example; `benchmarks/westpa_compare/voronoi_replay.py` shows how to check a scheme
against WESTPA's own, iteration by iteration, from a finished WESTPA run.

**Testing GPU code on Numba's simulator** catches indexing and logic errors (GPU = CPU walker for walker) but not
everything the GPU will reject or do differently:

* it has no warp functions (`shfl_*_sync`, `ballot_sync`, `syncwarp`): code using them cannot run there;
* it does not check that `cuda.shared.array` sizes are compile-time constants (a closure variable passes there and
  fails to compile for the GPU);
* it does not reproduce threads of a warp running out of step, so a race between lanes, one lane writing what another
  still reads, passes there even when lanes are delayed at random, and shows up only on the GPU (§14).

Compiling for the GPU without one is possible: `cuda.compile_ptx(kernel.py_func, signature, cc=(8, 9))` type-checks
and generates code, given a stand-in for `get_current_device()` (device functions ask the driver for the compute
capability).

**Code conventions.** CPU and GPU share one source; no Python objects inside kernels; uint64 wrap-around is intended
in the random-number and tree-update arithmetic (scripts run under `np.errstate(over="ignore")`; the CUDA simulator
prints overflow warnings that can be ignored).

## 12. API reference (short)

```python
import ezgillespz as gg
gg.load_net(path_or_name, bng_timeout=None) -> NetModel                 # a name: one of gg.list_models(); a .bngl: its network is made by nf.bngl_net or BioNetGen 2 (gg.bngl)
gg.simulate(model, n, times, seed=1, device="cpu", kind="auto", observe=None, engine=None, **engine_options)
          -> TimeCourse: t, names, data (T, n, columns), tc[name] (T, n), mean(name), std(name), events, seconds;
          one seed per step (_inputs.step_seed), prepare() if the model has no scale, a flagged walker raises
gg.prepare(model, target_events=2000, headroom_bits=6) -> tau            # sets model scale
gg.make_engine(model, kind, device, capacity=None) -> engine
gg.tile(x, n) -> (n, ns) int32
gg.gpu_available() -> bool; gg.why_no_gpu() -> None or the reason device="gpu" finds no GPU
gg.ENGINES, gg.MODELS_DIR                     # the repository's models/ in a checkout, ezgillespz/models when installed

NetModel: ns, nr, species, x0, reactants, products, rates, groups, has_functions, nfn, nobs, fun_names,
          propensities(X), function_values(X), set_scale(bits), scale_bits, rate_rounding, volume_free, set_tables(on),
          note_states(X), mean_dependents, max_dependents
network.choose_scale(model, tau, headroom_bits=5, make_engine=None) -> (peak total rate, mean events); never a scale
          that puts a constant at or above 2^62 (set_scale refuses one with OverflowError)
network.seeds_for(n, seed) -> uint64[n]
compact_kernel.capacity_for(present_max, ns, margin=1.5) -> C
nf.gstore.GStoreModel(xml) -> model (NM molecules, R rules, P patterns); gstore.Refused names what it cannot run
nf.gstore.Engine(gm, n, seed=1, device="cpu", variant=None) -> .run(tau), .largest(), .bonds(), .complexes(),
          .flags(), .bytes_per_walker(); variant None = base+coop on the GPU, base on the CPU
CpuEngine5(model, C, unsigned=True, sort=False); GpuEngine5(model, C, tpb=128, layout="auto", unsigned=None, sort=False,
                                                             reuse_workspace=False)   # unsigned None: on under CUDA
CpuEngine3(model, bshift=6, unsigned=True); GpuEngine3(model, bshift=6, tpb=128, unsigned=None)   # None: on under CUDA
CpuEngine2(model, bshift=6, unsigned=True); GpuEngine2(model, bshift=6, tpb=128, unsigned=None)
CpuEngineG(model, style="auto", block_size=None, simd=False)
GpuEngineG(model, style="auto", tpb=128, block_size=None, reuse_workspace=False)
CpuEngine5 / GpuEngine5: segment(X, seed, tau, chunks, count, rows=None, dense_out=True),
          segment_slots(SID, CNT, N, ...), pack(X), unpack(SID, CNT, N), fit(SID, CNT), bytes_per_walker()
weighted_ensemble: WeightedEnsemble(..., sort=True, engine_options={kind: kwargs}, resample_streams=False),
          RectBins(edges), AdaptiveVoronoiBins(centres, max_centers=300, center_freq=1),
          resample(bins, w, target, seed=None, iteration=None, parallel=None),
          candidates(model, device, rule_model=None)
growth: GrowthEngine(model, mass, m_ref, divide_at=None, vc=None, zero_order=True, pause_rx=None, handler=None,
          step=0.05, device="cpu"|"gpu").segment(X, seed, tau, count=False) -> dict (X, events, divisions, mass, ...);
          cells that grow and divide, exactly (volume from an integer mass, thinning, division at the triggering
          event); species-centred kernel, CPU and CUDA (not Metal). Rates scaling with the volume are rounded once
          more per mass level: class 1 as round(K m_ref / M_lo) M_lo / M, class 2 as round(K M_hi / m_ref) M / M_hi,
          relative error <= max(M_lo / (2 K m_ref), m_ref / (2 K M_hi)) on top of K's own rounding (7e-14 on
          growing_cell at 2^49). nv_* rates are volume class 0
rdme: Lattice(shape, periodic=False); LatticeEngine(lattice, species, D, reactions, h=1.0, device="cpu"|"gpu",
          leaf=4, counts="auto", masks=None, rate_tol=RATE_TOL, rounding="warn", rate_shift=RATE_SHIFT)
          .choose_scale(x0, tau) / .set_scale(bits); .run(x0, n, times, seed=1) -> [(n, V, S) int32];
          WarpLatticeEngine(..., G=8) (CUDA, G lanes per walker); RDME / rdme_net (voxel network as .net text);
          linear_means, expm (exact references). Exact RDME, GPU = CPU walker for walker; constant rate laws only.
          A rate constant rounded on the common scale by more than RATE_TOL (1e-6) gets its own shift (exact
          128-bit product, as rule_kernel's krate); rate_shift=False / RDME_RATE_SHIFT=off restores plain rounding
sbml (pip install ezgillespz[sbml]): load_sbml(path_or_string) -> SbmlModel (.report(), .values(X, name));
          prepare(sm, T); simulate(sm, n, times, device="cpu"|"gpu", seed) -> iterator of (t, X); EventEngine (the
          generated kernel with integer trigger checks inserted); unsupported SBML constructs raise SbmlError by name
growth_we: SplitGrowthEngine(model, mass, m_ref, divide_at, split=None, **GrowthEngine options)
          .segment_split(X, seed, tau, count=False, stop=None) -> dict (X: the n input slots then the daughters in id
          order; root, parent, gen, birth, stop, events, divisions, seeds, launches, batches); stop masses are inherited
          by both daughters; handler= only with pause_rx; the first n walkers are GrowthEngine.segment's
          own, draw for draw; daughters' ids, split draws and generator states are assigned on the host (GPU = CPU).
          LineageWE(eng, pcoord, edges, tau, M=40, measure="pop"|"lin", x0=None, n0=None, seed=1,
          resampler="westpa"|"systematic").step(); M is an int or an int array of len(edges) + 1 walkers per bin
          (each >= 1; an array of one value = the int, walker for walker; n0 defaults to M of x0's bin); .growth_rate(burn=0) (pop: log(mean W_t)/tau, W_t the total weight before
          renormalising; how="meanlog" is the old per-iteration mean, biased low by ~Var(W_t)/(2 tau)); population
          fractions are ratio estimators, biased O(1/M); lin: half weights at each division, unbiased
cloning: choose_bits(model, xmax); CloneEP(model, device="cpu"|"gpu", pairs=None).run(X0, s, Nc, R, T, dtau, seed,
          corrected=False) -> dict (lnZ (R,), lnZ_half, X, LMK, STK, overflow, summary); .propagate(X, seed, tau);
          spread_summary(theta, T, Nc, theta_ref=None); pair_reverses(model, pairs=None). The SCGF of the medium entropy
          production by cloning: reversible mass-action networks only (an irreversible reaction or a functional rate law
          raises), counts < 65,536 (flagged beyond), CUDA and CPU (no Metal). The walker is codegen_kernel's stored-style
          walker plus lines marked '# ep' (the same walkers from the same seeds); resampling is systematic, in integers,
          so GPU = CPU through the whole loop. summary = the run's own bias estimate, -(T/2) Var(ln Z / T) across the
          R >= 2 replicates; corrected=True adds theta_hat + (T/2) Var, labelled, off by default (observed on one
          model, not derived). Cloning is an established estimator (Lazarescu, Cossetto, Falasco & Esposito 2019, J Chem Phys 151 064117)
cloning_control (also from ezgillespz.cloning): Control(tables, species_table=None, groups=None), Control.ones(species, NH=2);
          CloneControl(model, weights, control, tilt_rates=True, twist=True, device="cpu"|"gpu", logw="interval"|"event",
          hoist=True).run(X0, s, Nc, R, T, dtau, seed) -> CloneEP.run's dict (+ theta_mid (R,), lnZ_ends); .propagate(X,
          seed, tau, s=0.0) (+ lc, the Q32 control log weight). CloneCurrent with the rates tilted by a control h(x) =
          prod over groups of h_k(sum of the group's species) (a Doob-type transform with an approximate eigenvector;
          tilt_rates adds e^{s w_j}, the Doob form of the tilted generator) and the exact Radon-Nikodym reweighting
          (escape-rate difference x sojourn - ln(a~/a) per jump, IEEE-only dlog, Q32 per interval; the twist psi = Q32 ln h
          as Feynman-Kac end potentials), so the target E[exp(s J_T)] is the same for any positive control and only the
          spread changes. Integer controlled rates a~ = ceil(a G / 2^24), G = round(2^24 g). h = 1 with the tilt off is
          CloneCurrent walker for walker; GPU = CPU; hoist=True = hoist=False bit for bit; logw 'interval' and 'event'
          differ by <= 2 Q32 units of log weight. J only, mass action, a channel changes a group's sum by 0 or +-1,
          counts < 65,536, CUDA and CPU. Example: examples/14_controlled_cloning.py.
rule_kernel: RuleModel.load(folder, name), choose_scale(rm, tau), CpuEngineR, GpuEngineR, pick_engine
CpuEngineR / GpuEngineR: segment(X, seed, tau, chunks), segment_slots(SID, CNT, N, seed, tau, chunks),
          fit(SID, CNT), pack(X), unpack(SID, CNT, N)
# network-free (needs the Rust engine rbe; nfengine/README.md)
ezgillespz.nf.available() -> bool; nf.rbe_version() -> tuple or None
nf.lazy_model: LazyRuleModel(xml_path, amount=1.0, class_inputs=False) (.rule_inputs), .auto_scale(headroom=16), .set_scale(bits), .total_rate(x),
          .ns, .R, .P, .x0 {species id: copies}, .add_species(bngl), .stats
          LazyCpuEngine(lm, C, rules="generated"|"incr", species="scan"|"bitmap", core=0)
          LazyGpuEngine(lm, C, layout="auto", tpb=128, tail=None, rules, lanes=1, species, update=None, core=0)
          engine.start(n) -> (SID, CNT, N); engine.segment(SID, CNT, N, seed, tau, chunks=1, defer=False, budget=0)
          compact(lm, states) -> (new model, new states, info)
nf.we_lazy: LazyWeightedEnsemble(xml, pcoord, bins, target_count, tau, target=None, device="auto", ...).run(n_iter)
nf.bngl_reader: xml_tree(bngl text without actions) -> the XML BioNetGen 2 would write (rbengine.Model takes it); raises Unsupported
nf.bngl_net: network_text(bngl text without actions, timeout=None, limits=None) -> .net text; raises Unsupported, Growing
nf.bngl_front: parse(path) -> Bngl (.actions, .parameters, .errors, .protocol()); model_xml(path) -> (xml text, how)
python -m ezgillespz.nf.machine --xml model.xml --n 100000 --t-end 60 --step 5 [--devices both|gpu|cpu]
```
