# Known issues, bug tests and open questions

What was found while reorganising and re-testing the code (October 2026), what was done about it, and what is still
open. Tests were run on a Linux CPU machine (2 cores) with the same package versions as the development machine, and
the GPU code paths on Numba's CUDA simulator; the timings in docs/RESULTS.md come from the original runs on the RTX 5060.

## Fixed or worked around

**1. numpy 2.5 breaks every GPU kernel (numba-cuda 0.30).** numba-cuda 0.30.4 registers an overload for
`np.row_stack` when numpy ≥ 2.0; numpy 2.5 removed that function, so compiling any CUDA kernel raises
`AttributeError: module 'numpy' has no attribute 'row_stack'`. Reproduced here with numpy 2.5.3 and numba-cuda 0.30.4;
the traceback in `results/archive_rtx5060/error_log.txt` is this failure. *Fix:* `numpy<2.5` in `requirements.txt` and
`pyproject.toml` (the development machine already pinned `numpy==2.4.*`). Remove the pin when numba-cuda supports
numpy 2.5.

**2. The CPU engines could not be imported without the CUDA runtime.** With numba-cuda installed but no CUDA runtime
library on the machine (numba-cuda without its `[cu12]` extra, no toolkit), `from numba import cuda` raises at import
time, which took the whole package down. *Fix:* the library imports CUDA through `ezgillespz/_cuda.py`, which
substitutes a stand-in; CPU engines work, GPU engines raise a clear `ImportError` naming the missing piece.

**3. Rebuilding a kernel module from source inside the package.** `kernel_variant.make()` and
`benchmarks/cost_bench.staged_module()` `exec` a modified copy of `compact_kernel.py` as a new module. With the
package's relative imports, that module needs `__package__`; it is now set. (Not a bug in the flat folder, where
imports were absolute.)

**4. Python 3.14.** bngsim 0.16 has no 3.14 build, which is why development used two environments (`.venv`
3.14, a second environment on 3.13). Use Python 3.10–3.13; `pyproject.toml` says so.

**37. Generated kernel on Windows: an LLVM stack overflow compiling large models.** LLVM's optimiser recurses on the
calling thread, and Windows gives the main thread a 1 MB stack (Linux 8 MB): `CpuEngineG` on `egfr_net.net`
(3,749 reactions) died with `OSError: exception: stack overflow` inside llvmlite during the compile. *Fix:* on Windows
the generated walker's CPU compile runs in a thread with a 255 MiB stack (CPython on Windows refuses 256 MiB and above) (`codegen_kernel._on_big_stack`); the walkers
are unchanged (`tests/test_engines_cpu.py::test_generated_compile_on_a_big_stack_thread`). The generated kernel is
still meant for up to a few hundred reactions: compile time grows faster than the size (desktop CPU: 47 s at 354
reactions, 413 s at 600). With the stack fixed, the `egfr_net` compile no longer crashes but ran 5 h 40 min on the
desktop without finishing, so `make_engine` now refuses `kind="generated"` above
`GENERATED_MAX_REACTIONS` (1,000 reactions) with a message pointing to `"compact"` / `"species-centred"` and, for a
model given as rules, the network-free engine `ezgillespz.nf`; `sbml.simulate` picks `"compact"` there by itself
(`tests/test_engines_cpu.py::test_make_engine_refuses_generated_on_a_big_network`).

**39. Rule-level weighted ensemble on the GPU stopped with `AttributeError` (5–21 October 2026).**
`weighted_ensemble.Engine.run` hands walkers to every rule-level kind (`rule`, `rule+bitmap`, `rule+incr`,
`rule+bitmap+incr`) as slot tables through `engine.segment_slots`, and `rule_kernel.GpuEngineR` had lost that method in
the Metal port's merge (5 Oct), so `validation/we_rule_validate.py` and `benchmarks/we_rule_bench.py` could not run on
the GPU (#9 and #16 were therefore not re-run there). `tests/test_gpu.py::test_gpu_rule_level_equals_cpu` stayed green
because it calls only `segment()`. *Fix:* `GpuEngineR.segment_slots` takes and returns slot tables through `_own()`
exactly as `CpuEngineR`, and `segment()` is `segment_slots(*pack(X))` + `unpack` (the CPU path); no kernel source
changed, and `segment()` is unchanged bit for bit (`_sort_slots` is stable and `pack()` is already count-ordered).
Checked on the RTX 5070 Ti: c5719a9's `segment` = the fixed one on bcr / FceRI / EGFR ×0.01 (scan, bitmap, generated,
incr, counts), GPU `segment_slots` = CPU over two chained segments, and the WE loop GPU = CPU every iteration for
`rule` and `rule+bitmap` (23/23). New test:
`tests/test_gpu.py::test_gpu_rule_level_segment_slots_equals_cpu` (fails with the `AttributeError` before the fix).

**41. The .net reader: starting amounts wrapped to −2^31, and parameter expressions with BioNetGen's built-in
functions were not read (fixed 21 October 2026).** `NetModel` cast starting amounts with `rint(x).astype(int32)`:
an amount of 2^31 or more (1e12, 3.5e9, ...) became −2,147,483,648 with only a `RuntimeWarning`, and a negative one
was kept, so a walker could start at a negative count (24 of the 485 BioNetGen 2 corpus networks). It now refuses at
load, naming the species, any amount that is not finite, negative after rounding, or 2^31 or more. Parameter
expressions may now use BioNetGen's built-in functions (`sin` ... `atanh`, `log2`, `rint`, `sign`, `if(c, a, b)` with
`&&` / `||`, besides `exp`, `ln`, `log10`, `sqrt`, `abs`, `min`, `max`): 22 corpus networks that failed with "cannot
evaluate parameters" load (`pi 2*acos(0)`, `T0 if(...)`, `rint(...)`, `log2(2)/...`); a call to anything else is
refused by name (e.g. `mratio()`). A function in the functions block whose value is a constant is inlined at every
call and no longer registered as a function: rates, propensities and starting states are unchanged
on every corpus network, the generated walker's source changes only on the 14 that have such a function (dead
entries gone), and on none of the packaged models (`repro_hash` fingerprints cannot move).
`tests/test_net_reader.py`.

**42. `growth_we.SplitGrowthEngine` looped forever when the fixed species alone reached the division stop (fixed
21 October 2026).** With the default `binomial_split`, fixed (`$`) species are not halved, so a walker whose fixed
mass is at or above its stop (`divide_at`, `set_stop`, `segment_split(stop=...)`) divided again and again inside the
split loop of `_batch` / `follow_handler` and never returned. It now raises `ValueError` naming the walker and both
masses before the loop - the same rule and message as `growth.GrowthEngine.divide` - and `__init__` refuses
`divide_at <= 0`. No random draw is consumed and the GPU kernel is untouched, so walkers are unchanged wherever the
old code terminated. A custom `split=` decides what fixed species do and is not checked.
`tests/test_growth_we.py::test_divide_guard_fixed_mass_at_or_above_stop_raises`.

**43. The Python rule engine raised on rules that replace a molecule (fixed 28 October 2026).** BioNetGen writes a
molecule replaced by a new one as Add, AddBond to the old molecule's partner, Delete (e.g. `A(b!1).B(a!1) + C() ->
D(b!1).B(a!1)`). `ezgillespz.nf.rbengine.apply_rule` - the Python reference engine, the `backend="python"` path - applied
the operations in order and stopped with `RuntimeError: AddBond on a bound site` on the partner's site, which was still
bound to the molecule about to be deleted. It now marks the deleted molecules first and frees such a site before the
bond is added, as the Rust engine (`nfengine/rust/src/engine.rs`, which every packaged path uses and which matches
BioNetGen 2 on the corpus) always did. Found on the
corpus model `process_autophagy_flux` rule `_R3`, which now gives the `.net`'s reaction. No walker of the Rust path changes.
`tests/test_rbengine.py`.

**46. A functional rate's lookup table was read at a negative key (fixed 16 November 2026).** An observable is a
weighted sum of counts and its weights may be negative (`1*A,-1*B`), so it can go below zero. The generated and compact
walkers tested only `q < ft_len` before reading `FT[ft_off + q]`, so a negative observable read a neighbouring
function's table (or the end of `FT`): a wrong rate, no flag. On a two-species model with a death rate
`if(d < 0, 4, 0.25)`, `d = A - B`, the mean of A was 4.016 with tables and 2.296 with direct evaluation (20,000 walkers).
Both walkers now test `0 <= q` (and `0 <= r` for a two-observable table); below zero the rate is evaluated, as it is
beyond the table's end. Observables of BioNetGen models have non-negative weights and never go below zero, so no walker
of a reference model changes; models written with difference or offset observables did.
`tests/test_engines_cpu.py::test_functional_tables_match_evaluation_for_a_negative_observable`.

**47. The wrap guard missed a wrap when two reactant species had multiplicity >= 3 (fixed 19 November 2026).** With
`guard=True` (default off, #35) the generated walker's fallback branch tests each species of multiplicity >= 3 against
its count bound, but each test was emitted as an assignment to the channel's overflow flag, so the second species' test
erased the first. On `B -> 0`, `3A + 3B` (both K 1) at x = (2642247, 3), (x_A)_3 = 18446745128694060690 >= 2^64
wrapped to a small word and 0 of 64 walkers were flagged; the true total is 24 x 2^62 + 3. The first such test now
sets the flag and every later one ORs into it, so the guarantee of #35 ("flags iff the true total reaches 2^62 or a
count reaches 2^31") holds as stated. Only channels of order >= 6 with two reactant species of multiplicity >= 3
were affected; no reference model has one, and every other channel's generated source is unchanged byte for byte. A
missed wrap always had a true total >= 2^64, so no walker that the unguarded kernel got right changes. Found by a
review of the guard. `tests/test_wrapguard.py::test_wrap_cases` (three cases "two m >= 3
species").

**48. The reaction-centred kernel could fire a reaction from zero counts (fixed 20 November 2026).** `build2`'s walker
(`network.py`, CPU and GPU) skips a reaction whose partner species is absent, unless the partner ran out in this very
firing; it remembered those species in two registers. A firing that empties four or more species (three or more with an
unlucky order) forgot the middle ones, so a reaction on two of them kept its stale positive rate and could fire again:
A=B=C=D=1, R1 A+B+C+D->F, R2 B+C->E gave walkers with B=C=-1 (`segment()` reported `consistent: False`). The GPU uses
the same walker, so GPU = CPU held. It now counts the emptied species and turns the skip off for a firing that empties
more than two; the skip is only a shortcut (the rate it avoids writing is zero), so no other walker changes. The species-
centred, compact and generated kernels were never affected. Found by the adversarial review of 16 Nov 2026.
`tests/test_rc_zero_registers.py`.

**49. A growing cell that was empty never re-levelled, so its two-molecule reactions stayed rejected (fixed 20 November
2026).** `GrowthEngine.bounds` gave an empty cell (M = 0) the lower bound M_lo = 0 but a positive upper bound M_hi. The
walker pauses to re-level only when its mass leaves [M_lo, M_hi], so a cell that started (or became) empty never paused
while 0 < M <= M_hi, and the class-1 acceptance test `mulhi(z4, M) >= M_lo` with M_lo = 0 rejected every two-molecule
proposal. On `growing_cell` with a volume-free birth, started from P = D = 0, about 0.6 % of walkers had formed a dimer
where the exact CME gives about 40 %. An empty cell now gets (0, 0), so it pauses at the first event that gives it mass
and re-levels; its table row is that of (1, m_ref), whose class-1/2 proposals its bounds reject anyway (V = 0).
`SplitGrowthEngine` (`growth_we`) takes the same bounds. Cells that are never empty keep their bounds and rows, so their
walkers do not change. Found by the adversarial review of 16 Nov 2026.
`tests/test_growth_empty_cell.py` (fails before the fix): the mean dimer count against the exact CME, and
SplitGrowthEngine = GrowthEngine from empty cells.

**50. `thin=` with `guard=True` on the species-centred kernel ran unthinned, rounded-up constants (fixed 28 November
2026).** `thinning.make_engine` built the CPU engine without its options, so `guard=True` was silently dropped; the GPU
engine took `guard=True` on the thinned model view, whose guarded walker (`_species_guard.walk3g`) has no acceptance
step, so the thinned reactions ran at their rounded-up constants `Kup / 2^bits` (birth 100.3 at scale 2^2: mean 100.51
against 100.3 exact) while `engine.plan` said they were thinned. The combination is now refused (ValueError), the other
options reach the CPU engine, and `reuse_workspace=` on the CPU reaction-centred engine raises as it does with
`thin=False`. No other walker changes. Found by the adversarial review of 28 November 2026.
`tests/test_sweep_20261128.py`.

**51. `segment()` did not check its arguments: `tau = NaN` never returned, a wrong-shaped or out-of-range X was run
(fixed 28 November 2026).** The walkers stop on `t > tau`, never true for NaN, and read `X[i, :ns]` without looking at
X: a (64, 2) X on a 3-species model returned (64, 2) after reading past each row, `2^32 + 5` ran as 5, 2.7 as 2, a
negative count was run, and `chunks=0` returned the input with no events. Every `segment` (and `segment_slots`) of the
generated, compact, species-centred and reaction-centred engines, CPU and GPU, now raises ValueError unless X is
(n, ns) of whole numbers 0 <= x < 2^31, tau >= 0 and chunks >= 1 (`ezgillespz._inputs`); valid calls are unchanged.
The generated engine accepts `count=True` and returns no `"counts"` (documented in `make_engine`). Found by the
adversarial review of 28 November 2026. `tests/test_sweep_20261128.py`.

**52. An SBML reversible reaction with a net law `kf*A - kr*B` was read as one irreversible channel (fixed 28 November
2026).** The law was stored as the propensity of A -> B, so the reverse flux was clamped to 0 (from B = 100 every walker
stayed at A = 0, B = 100; exact mean A about 50). A reversible reaction whose law is `f - g`, or a product or quotient
with one such factor (`size * (kf*A - kr*B)`, as most models write it), is now two channels, `rid` (reactants ->
products at f) and `rid_rev` (products -> reactants at g), with a note in `report()`; a reversible law of another form
that is negative at a sampled state raises SbmlError. Of the 85 cached BioModels with a reversible reaction
(a local BioModels cache), 10 that imported before now import with split channels (they were silently wrong)
and one (BIOMD0000000626, a negative forward part) is now refused by name; the other 74 import as before. Found by the adversarial review of 16 November
2026. `tests/test_sweep_20261128.py`.

**53. SBML state events: float thresholds, a dropped t = 0 time event, and time in an assignment (fixed 29 November
2026).** `sbml/events.py` turned each trigger comparison into an integer threshold from float coefficients: with a
concentration in a compartment of size 3, `A >= 2` fired at 7 molecules (correct 6), `A == 2` never fired, and
`0.1*C > 1.1` fired at 11 (correct 12). The coefficients are now read as exact fractions (denominator up to 1000,
within 1e-12; otherwise the float's own value) and the threshold is formed exactly, so the module docstring's "no
floating point enters the kernel's decisions" holds; integer coefficients and unit compartments give the same code as
before. A time event whose trigger is already true at t = 0 (`time >= 0`, or a negative time) with
`initialValue="false"` was dropped (`sim.py` kept only T > 0); it now fires at t = 0, as does `time > 0` whatever its
initialValue. An event assignment that reads `time` raised `KeyError: '<time>'`; `EventEngine.segment` now takes the
segment's start time (`t0`) and applies each walker's assignments at its own event time. Found by the adversarial
review of 28 November 2026. `tests/test_sweep_20261128_part2.py`.

**54. Cloning: T not a whole number of intervals, an unflagged accumulator wrap, and CloneControl's missing warnings
(fixed 29 November 2026).** `CloneEP` / `CloneCurrent` / `CloneControl.run` ran `round(T / dtau)` intervals and
divided by T: T 1.0 at dtau 0.3 ran 0.9 and gave `theta_hat` 5.32 where T 0.9 gives 4.79 (ratio exactly 0.9). T must
now be a whole number of intervals (ValueError otherwise; `cloning.intervals`). The current's int64 Q32 accumulator
could wrap without a flag (weights 2^20, about 6000 events in one interval: `lnZ` -204, `overflow` False); `overflow`
is now also set when max |w| x events can pass the accumulator's range (`cloning.current_may_wrap`, a bound: it can
flag a run that did not wrap, never miss one that did), with a warning. `CloneControl.run(corrected=True)` was accepted
and ignored and gave none of `CloneEP.run`'s R < 2 and bias-limited warnings; it now gives `theta_corrected` and the
same warnings (`cloning.finish_run`). No walker changes. Found by the review of 28 November 2026. `tests/test_sweep_20261128_part2.py`.

**55. RDME: snapshot times that went back, a per-walker start in choose_scale, and unchecked D (fixed 29 November
2026).** `LatticeEngine.run(times=[1.0, 0.5, 0.5, 2.0])` ran: snapshots 1-3 were identical and the one labelled 2.0
was the state at 2.5. Times must now be finite, >= 0 and not decreasing (equal times are allowed). `choose_scale` with
the `(n, V, S)` start that `run` documents raised "cannot reshape array"; it now sets the scale for the walkers with
the largest totals and pilots from them. `D` naming a species not in the model was dropped silently and a negative `D`
meant "no hop": both now raise ValueError (leave a species out, or give 0, for no hop); `generator(s)` under masks for
a species that does not hop raises ValueError naming it instead of KeyError. No walker changes. Found by the
adversarial review of 28 November 2026. `tests/test_sweep_20261128_part2.py`.

**56. The law test passed on a NaN p-value (fixed 29 November 2026).** `testing/lawtest.py` (lawtest 1.2)
compared each p-value with the bar; a NaN compares false, so a NaN p among samples 5 sd apart gave VERDICT PASS
("min p nan") under both `each` and `holm`, also with a rejected control present. A law test whose p-value is not a
finite number now counts as a FAIL and is named in the summary (package lawtest 1.2.1; the development copy takes the same
change). Found by the adversarial review of 28 November 2026. `tests/test_sweep_20261128_part2.py`.

**57. Front ends: BNGL forward references, .net parameter errors, a dropped option, and the lazy ensemble's probe on
functional laws (fixed 29 November 2026).** `nf.bngl_front.Bngl.env()` resolved parameters in 3 passes, so a chain of
four forward references (`a = b`, `b = c`, `c = d`, `d = 5`) left `a` unresolved; it now passes until nothing more
resolves, as BioNetGen allows (`ParamList`, `setAllowForward`). A `.net` parameter that cannot be evaluated (`1/0`,
`ln(0)`, `exp(1000)`, `(-8)^(1/3)`, `!0`), even an unused one, raised a bare ZeroDivisionError / OverflowError /
TypeError / SyntaxError; it now raises ValueError naming the parameter and its expression; a comment line such as
`# begin species` before the block gave IndexError and is now ignored. `make_engine(m, "reaction-centred", "cpu",
guard=True)` returned an unguarded engine (the CPU reaction-centred engine has no options and every keyword was
dropped); a keyword now raises TypeError. `LazyWeightedEnsemble` with the default `rules="auto"` failed at its first
probe (iteration 3) on a model with functional or local rate laws, which run on `"incr"` only; the probe now keeps
`"incr"` for such a model. Found by the adversarial review of 28 November 2026.
`tests/test_sweep_20261128_part2.py`.

**58. Smaller items of the 28 November sweep (fixed 29 November 2026).** `GrowthEngine.segment` reset the stop masses
set with `set_stop` at every call and did not return them; it now takes `mstop=` (out["mstop"] of the previous
segment) and returns `"mstop"`; without `mstop` it starts from `divide_at` as before (P16). The species-order check in
`testing/lawfuzz_gate.py` read `species_names`, which `NetModel` does not have, so it never ran; it reads `species`
now (P18). `Control`'s docstring says a sum beyond the table is held at the last entry (it said "no control beyond the
table") (P18).

**60. Per-walker parameters and time-varying rates: a cached walker on another grid, and unchecked inputs (fixed 29
November 2026).** `codegen_timevar` compiles the schedule's grid (bin width, first edge, number of bins) into the
walker but kept it out of the cache key, so a second `Schedule` with the same varying reactions and bounds on another
grid ran on the first one's grid with no error (B, exact mean 19.87, gave 0.243 after A), and with fewer bins read past
the rate table; the grid is in both keys now. `CpuEngineGP` / `GpuEngineGP` read `PI[i]` for every walker without
checking `PI`'s length (a short `PI` crashed the CPU process); `PI` must now be one integer index per walker. The
`segment()` checks of #51 (tau NaN or negative, X's shape and counts, chunks) now run in the four `segment`s of
`codegen_params` / `codegen_timevar` too (tau NaN never returned there), and in `CpuEngineGP.run_inplace` /
`GpuEngineGP.launch`. `rate_table` turned a negative or NaN rate into a huge uint64 and `Schedule` took NaN rates; both
refuse a rate that is not finite and >= 0. A schedule keyed by a number outside 0..nr-1 (key -1 drove the last
reaction at the schedule's bound for all time) is refused by `prepare_bounded` and `tables`. `scale_for` /
`prepare_bounded` no longer hide a failing pilot behind an UnboundLocalError. Valid inputs give the same walkers as
before. Found by the adversarial review of 29 November 2026. `tests/test_sweep_20261129.py`.

**61. `nf.machine.run_device`: a partial last step, and SBML read as a rule model (fixed 29 November 2026).** The
number of steps was `round((t_end - t_start) / step)` and no times were returned, so `t_end` 11 with `step` 3 ran to
t = 12; a ratio that is not a whole number (within 1e-9 relative) now raises ValueError, as do `step <= 0` and
`t_end <= t_start`. `LazyRuleModel` loaded an SBML file as a rule model with no rules, and `run_device` then failed in
`math.log2(0)`; the loader refuses a file with no BioNetGen reaction rules, and `run_device` refuses a seed state with
total rate 0 with a message. Found by the adversarial review of 29 November 2026. `tests/test_sweep_20261129.py`.

**63. `floor` / `ceil` / `rint` past 2^63 in rate laws, NaN from `sqrt` on the host, the lazy engine's `segment()`
arguments, and the CUDA kernel pair across devices (fixed 29 November 2026).** Numba's `math.floor` / `math.ceil`
return int64, so in a functional rate law (nf `fn_kernel` and the network kernels' `bng_expr.source`) an argument
>= 2^63 wrapped to -2^63: the rate came out negative, was taken as 0, and no flag was raised, while the host kept the
true value (the law 0.5 floor(y) / y with y = (A + 1) 4e18, which is 0.5, gave 0.17 mean events against 2.54). They
are float-valued now: an argument with |x| >= 2^52 is already whole and is returned as it is (inf and NaN too);
below that the value is the same as before, so valid models give the same walkers. `rint` stays floor(x + 0.5), with
x + 0.5 rounded first as on the host. In nf rate laws the host evaluator turned a `sqrt` of a negative number into NaN
for the whole expression (Python's `math.sqrt` raises) where the kernels gave NaN for that call only, so
`max(sqrt(A - 6), 1)` was 1 in the kernels and NaN (rate 0) on the host (scale choice, `rule_rate`); both now use
`dmath.dsqrt` (NaN below zero). `LazyCpuEngine` / `LazyGpuEngine.segment` ran `chunks = -2` forever (the launch time
`tau / chunks` was negative); they now make #51's checks on `tau` and `chunks` and refuse a negative `budget`. The
CUDA backend caches a compiled kernel pair with its static tables by spec, not by device, so after
`network.pick_device` switched devices a second engine launched with the first device's tables; the pair now uploads
its tables once more on each device it is launched on (`_CudaPair.set_table` replaces one, as `cloning_control`'s
CT). A launch with no walkers (a zero grid, which CUDA refuses) is skipped. Found by the adversarial review of 29
November 2026, part 2. `tests/test_sweep_20261129_part4.py`.

**65. Rule engines: counts past 2^31 came back negative, a two-pattern count past 2^64 wrapped, and unchecked inputs
(fixed 29 November 2026).** `CpuEngineR` / `GpuEngineR` (`rule_kernel`, and the copy in `nf.rule_kernel`) wrote the
slot counts into an int32 "X", so a copy number past 2^31 - 1 came back negative with no flag, in state "lean" and in
"wide" (the kernels' own counts were right); "X" is now int64 when a count reaches 2^31, int32 otherwise as before. A
two-pattern rule's count m1 x m2 - D was formed in 64 bits and tested only afterwards, so a product past 2^64 (pattern
sums past 2^32, reachable with every copy number below 2^31) wrapped to a small count and the rule fired at the wrong
rate with no flag (three species at 2.1e9: 0.0134 against 0.198). Every mode (generated, table, incr, and the
cooperative kernel) now tests the product's high word and stops the walker with a new flag, "count": a count
overflow, which, unlike "overflow", a lower fixed-point scale cannot clear. `pack` refused nothing but a count >= 2^31
in "lean": it now refuses negative or fractional counts and a wrong shape (negative counts used to be dropped), and
`segment` refuses tau NaN or negative and chunks < 1 (tau NaN never returned). `choose_scale` on a model whose total
rate at x0 is 0 raised OverflowError from `2.0 ** bits`; it now says so with ValueError. A reaction weight that no q in
1, 2, 3, 4, 6, 12 makes whole ended `RuleModel` in a bare StopIteration; it is a ValueError naming the rule. The
lattice engine (`rdme.LatticeEngine.run`, and the warp engine through it) cast x0 to 16 bits with no sign check, so
x0 = -1 ran as 65535; x0 must now be whole, >= 0 and below 2^31. Valid calls give the same walkers. Found by the
adversarial review of 29 November 2026, part 4 (one case was already refused by `run`'s times check from #55). `tests/test_sweep_20261129_part5.py`.

**66. Silent wrong answers, hangs and false PASSes found by the sweep of 1 December 2026 (fixed 1 December 2026).**
*Laws.* An irreversible SBML reaction whose kinetic law goes negative (`k*(A - B)` with `reversible="false"`) was one
functional channel clamped to 0 where the law is negative, with no message (#52 refused it only for reversible
reactions); 12 of the 122 importable BioModels have one (e.g. BIOMD0000000115, -104). The importer now refuses it by
name, as for a reversible law (B2): such models no longer import until the reaction is written as two channels or
marked reversible with a forward - reverse law. In kernel source (`bng_expr.source`, every in-kernel evaluation)
`min` / `max` were Python's, which return an argument by position when the other is NaN, and `sign(NaN)` was 0, while
the host (`evaluate`: prepare, the tables) gives NaN: a law such as `min(1, A/B)` at A = B = 0 fired in the kernel and
not on the host, and differently with tables on and off (`max(1, sqrt(A - 6))` at A = 3: 0.99 events with tables off,
0 with them). The source forms now propagate NaN as NumPy does (B3; #64's note on Numba's max / min no longer
applies to the network kernels). gstore read a seed's component states by position, but BioNetGen's XML lists a
species' components by name and the molecule type in declared order: `A(x~P,y~U)` on a type `A(y,x)` started as
`A(y~P,x~U)` (0 events where the exact mean is 63.2); seeds are now matched by component name, and zero-amount seeds
(every network species after `generate_network`) are skipped (L2, L6b). The lazy engine dropped a rule whose rate
constant is negative or NaN; it now refuses it, as the network path does (L5). Five zero-order constants each below
2^62 summing past 2^64 wrapped unflagged at x0 in the unguarded compact, species-, reaction-centred and generated
kernels; `set_scale` now refuses a scale where the zero-order constants sum to 2^62 or more (K7; other sums depend on
the state: #35). The lazy engine's lean copy numbers (uint32) wrapped past 2^32 - 1 during a segment (A = 2^32 - 20,
100 births: mean 79); the update now stops the walker with flag "count", on the CPU, CUDA and Metal (L3). Growth's
per-level class-1/2 constants (K m_ref / M_lo, K M_hi / m_ref) are integers rounded a second time; the error (z -26
at `set_scale(3)`, about 1e-13 at the scale `prepare` picks) is now flagged against `rate_tol` as the base constants
are (G1). *Metal.* Nine kernel sites (`codegen_timevar`, `rdme/_metal_rdme` x2, `_metal_cloning` x3, `sbml/events`
x2, `score_kernel`) wrote `ev = -1` on overflow where the CPU writes OVERFLOW = -2^40; added over launches, a walker
with earlier events ended with EV >= 0, unflagged (M1). The native Metal rule kernel and the Metal lazy kernel lacked
#65's two-pattern count test (m1 m2 >= 2^64 -> flag "count") (F6). The row-layout Metal rule kernel indexes rows in
32 bits; `GpuEngineR.segment` on Metal now refuses walkers x row width past 2^32 (2^20 walkers on bcr) (M5). These
Metal changes are checked on the emitted MSL text only (no Mac in the gate). *Inputs and hangs.* `segment` of the
score kernel (CPU, GPU), `GrowthEngine`, `growth_we.segment_split` and `sbml.EventEngine`, and gstore's `Engine.run`,
now make #51's checks (tau NaN hung; wrong shapes, negative, fractional and 2^32 + 5 counts ran) (F1, F2, G2);
`segment_args` refuses tau = inf (every engine looped forever) and tau >= 2^127 (F4); `rdme.LatticeEngine.run`
refuses chunks < 1 (it returned x0 as every snapshot) (F3); `CpuEngineGP.run_inplace` checks PI's range and the
lengths of S / EV / MX as `segment` does (PI = 10^8 killed the process) (F5). `set_scale` refuses scales outside
2^-66 .. 2^149: from 2^150 the clock factor float32(2^-bits) is 0 and every walker ran 0 events unflagged (prepare picks
such a scale for a total rate below about 5e-29 per time unit); below 2^-66 a total near 2^62 passes float32's
maximum, the clock step is 0 and the walkers and `prepare` looped forever (K1, K2): rescale time. A model with no
reactions is refused by the reaction-centred (it looped forever, growing memory) and generated (RecursionError)
kernels (K3, K4); `choose_scale` with every constant 0 sets scale 0 (it raised OverflowError 34) (N5). *Verdict
tools.* `lawtest.cont` / `mean_z` / `gof_cont` refuse NaN or infinite draws (>= 2 NaN gave a finite p and a PASS;
#56 covered a NaN p only) and float64 magnitudes >= 2^53; `counts` compares a uint64 with an int64 sample as integers
(disjoint samples near 2^60 gave p 1); a `Report` records such a sample as a failed row; `Report.check(label, nan)`
fails; `gof_counts` treats a draw below the listed values as impossible (it joined the top "elsewhere" cell) (lawtest
1.2.2; F7, F8, F10). `lawfuzz_gate` (1.1) gives VERDICT PASS only when the K1 and K2 controls ran (with them off, a
sampler that never simulates passed), a `--models` subset returns "SMOKE PASS" / "SMOKE FAIL" and exit 1, and a NaN p
on the sampler arm is a rejection (F9). `ptx_audit` no longer raises IndexError on a forward `.func` declaration
and reports float `mad` and `div.full.f32` (found in the review of 29 November). Valid calls give the same walkers.
Found by the adversarial review of 1 December 2026. `tests/test_sweep_20261201.py`.

**67. Limits from the sweep of 1 December 2026, not changed.** *BioNetGen's symmetry factor (L1).* For a rule that
creates a molecule with two identical components bonded across a symmetric pair of reactants,
`A(a) + A(a) -> A(a!1).B(x!1,x!2).A(a!2)`, the lazy engine fires at k per unordered pair and BNG2's network at 2k.
The lazy value is the CTMC's (both ordered matches give the same next state; BNG2's own reverse rule agrees); BNG2's
factor comes from its induced-permutation check, which fixes created molecules and never tries the permutation that
swaps their identical sites. Network-free and network results differ by that factor for such rules only; treat the
network as the outlier. *Metal clock.* `_f32_clock_ticks` adds in float32, so Metal's integer clock runs ahead of the
CPU's by about 8e-14 relative (+671 ticks per 10^6 events): not a law error, but #19's "the sum is exact" is not (M2).
Untabled functional rates on Metal use `nf.dmath` (fdlibm) where the CPU uses libm: last-bit differences (M3). The
generated Metal kernel falls back to the float32 generic kernel without a message if its generator raises (M6).
*Smaller.* `0.5*inst_d` / `0.5*nv_d` are not recognised as the volume classes (only the bare name) (B1); SBML `log`
(base 10) and `root` are ln / ln 10 and pow, so `floor(log(1000))` is 2 (B4); a reversible law is split into two
channels even where it is never negative (same drift, larger variance) (B5); SBML mole units are read as counts with no
warning (B6); .net parameters went through Python `eval` (B7; fixed, #68); growth `pause_rx` is not checked (G6), `segment_split(tau=0)`
does not divide walkers already at the stop mass (G4), and seed s + a 2^32 on walker 0 equals seed s on walker a (G5);
a growth walker with a mass outside every level re-pauses until `max_rounds` (reachable only from inputs #66 now
refuses) (G3); the CPU reaction-centred engine with thin / exact_choice drops other keywords (K5), generated + thin +
guard raises a raw TypeError (K6); all-zero rates with the lazy generated rules give a Numba typing error (L6a);
`nf.rule_kernel._COMPILED` grows by one module per rate vector (L6c); `LazyCpuEngine(rules="generated")` keeps the
constants of the scale it was built at (documented; every caller rebuilds) (L4). Still open from the 29 November sweep:
initial assignments before assignment rules in SBML import (S1), compartment size before initial assignments and no
`conversionFactor` (fe-2, fe-4), `network._rint` is `np.rint` (fe-7).

**68. A `.net` parameter could run Python; counts past 2^31 - 1 wrapped unflagged on every network engine (fixed
1 December 2026).** *Parameters (audit A1).* The `.net` reader evaluated parameter, species-amount and constant rate
expressions with Python's `eval` in a builtins-stripped namespace, which a chain of attribute lookups escapes (a
parameter loaded `os.getpid()` as a rate constant); `rule_kernel`, `nf.rule_kernel` and `nf.tcr_fx` did the same. All
four now parse BioNetGen's grammar (`bng_expr`) and evaluate the tree with Python floats and the same `math` functions
(`network.param_value`); no text is run. Python-only syntax (`7//2`, `0x10`, attribute access, conditionals) is refused,
and `&&`, `||`, `!` give 1 or 0 as in BioNetGen (sweep B7). Values unchanged: 22 packaged and 700 research `.net` files
give the same rates, amounts and rate trees bit for bit. *Counts (audit A2, A3).* A count passing 2^31 - 1 came back
negative with no flag on the generated, compact, species- and reaction-centred engines (compact: #59's P19); only the
opt-in `guard=True` caught it. Every kind now flags it by default as `out["flag"] == "count"` (events
`species_kernel.COUNTOVER` = -2^56; apart from "overflow" because no scale clears it): the species- and reaction-centred
walkers check each update (store 2^31 - 1, stop), compact checks its uint64 slot counts before the int32 tables, and the
generated walker, whose counts are int64 within a chunk, is checked on the host after the segment
(`species_kernel.count_wraps`: a stored count below 0, or events x the largest gain reaching 2^32 - max x0, which a
wrapped count needs to come back; exact, no walker missed). `choose_scale` / `prepare` raise OverflowError naming the
count instead of trying coarser scales. Every kind returns `out["flag"]` (None, "count", "overflow", "badsel", or
compact's "capacity"). A flagged walker's X is not a count. Walkers that are not flagged are unchanged, bit for bit.
*Not yet:* the Metal species-centred, reaction-centred and generated kernels count in int32 and have no count check
(their `flag` reports overflow only). *Gate (audit T1).* `lawfuzz_gate` has samplers `pkg-<kind>` for each
`make_engine` kind; `tests/test_lawfuzz_gate.py` runs all four (each PASS, K1 and K2 caught). `tests/test_net_reader.py`,
`tests/test_audit_20261201.py`. Found by the audit of 1 December 2026.

**69. Compact kernel: more than 65,535 species present in one walker wrapped the slot index (fixed 5 December
2026).** The compact kernel keeps, per walker, `SLOT[species] = slot + 1` (0 = absent). Its dtype was uint8 for a
capacity `C` ≤ 255 and uint16 for every larger `C`, and `capacity_for` caps `C` at the number of species, not at
65,535, so a walker holding more than 65,535 species at once (a whole-cell gene-expression network) stored slot
indices modulo 2^16. *Fix:* `compact_kernel.slot_dtype_for(C)` gives uint8 / uint16 / uint32 (up to 2^32 − 1 slots;
larger `C` raises), used by `CpuEngine5`, `GpuEngine5` and the Metal compact path, which already took the type from
the engine. The Metal rule kernel (`_metal_rule.py`) still emits a 16-bit slot type and now refuses `C` > 65,535 with
a `ValueError` naming the compact kernel. Below 65,536 slots nothing changes; a forced uint32 SLOT gives the same
walkers bit for bit (`tests/test_compact_slot.py`). Checked at full size by a separate check (65,540 species
present per walker, `C` = 65,552, reactions X_k → Y_k: the exact mid-run invariant X_k + Y_k = 1 and the absorbing
state Y_k = 1 for all k), with the old uint16 rule as the planted control. Per-walker memory above 65,535 slots is
≈ 28 bytes × `C` + 4 bytes × species.

**70. The network-free GPU engine's CPU tail numbered species differently from the CPU engine under `defer=True`
(fixed 5 December 2026).** `LazyGpuEngine.segment` hands its last walkers (`tail`, default max(512, n / 64)) to
`_cpu_finish`, which filled a launch's missed dictionary keys at once, and the hand-off filled the GPU's pending
keys at once; `LazyCpuEngine.segment` with `defer=True` fills them after the next launch unless every running walker
missed. The lazy dictionary then grew in another order, so species ids (SID) differed between GPU and CPU while counts
and events agreed: same law, different numbering. Tests ran the GPU engine at `tail=0` only and did not see it.
*Fix:* the tail takes the pending keys and the defer flag and keeps the CPU engine's schedule (CUDA and Metal paths).
`tests/test_nf.py::test_gpu_cpu_tail_equals_cpu` (ft_multisite_phospho, egfr_x0.01, N 1024, tail N/2). Found by
a separate identity check.

**71. Functional rate laws on the generated and compact engines used the math library.** `bng_expr.source` wrote
BioNetGen's exp, ln, log10, log2, the trig and hyperbolic functions, and a power not written as a product (an exponent
that is not a whole number from 2 to 4) as `math.exp`, `math.log`, `math.pow`, ...: the C library on the CPU, NVIDIA's
libdevice on the GPU, which differ in the last bit. On `models/hill3_fn.net` (rates of three observables, Hill exponent
2.3, exp, ln, tanh) 45,039 of 262,144 rate values differed GPU vs CPU (RTX 5070 Ti). The integer rate moves by a few
units of ~2^54, so walkers rarely part (none of 4,096 did over ~2,000 events), which is why no GPU = CPU test saw it; but
nothing guaranteed it. The network-free engine already used `nf.dmath` (#28). *Fixed (19 December 2026):* `bng_expr.source(det=True)` writes `nf.dmath`'s functions (the network-free engine's mapping) and `dpow`;
`network.rate_code`, `codegen_kernel`, `compact_kernel` and the thinned engines (`thinning`: compact with
functional-rate groups thinned, the generated walker with thinning or the exact choice) pass it on the CPU and CUDA
paths and compile dmath for the target (`nf.dmath.compiled`); Metal (float32) keeps `math.*`. Whole-number powers 2-4 stay products, so no shipped
model's kernel source changes (`tests/test_dmath_rate_source.py`); `tests/test_gpu.py::test_gpu_dmath_rates_equal_cpu`
and `test_gpu_dmath_rates_equal_cpu_thinned` check hill3_fn walker for walker. Not covered yet: the derived walkers that build their own environment from
`codegen_kernel.walker_source` (`codegen_params`, `codegen_timevar`, `cloning`, `cloning_control`) still use `math.*`.

## Checked and found correct

**5. Species-centred engine in the weighted-ensemble birth–death test.** In the recorded GPU run
(`results_we_validate_gpu.txt`) the species-centred engine's estimates of P(A ≥ 50) and P(A ≥ 60) at T = 5 were 28 %
and 81 % low (z −1.4 and −8.4), while generated and compact were within |z| ≤ 1.5; the trend across levels (−6 %, −21 %,
−28 %, −81 %) looked systematic. Follow-up: a plain Monte Carlo run of the same process (400,000 walkers, 50 segments
of 0.1, as in the WE run) with every engine on the CPU — the species-centred engine matches the Poisson distribution
(mean z −0.8; P(A ≥ 35) z −1.3), as do the others; and the Schlögl flux with the same engine is within 1.2 % of exact.
*Settled (19 Oct 2026, package c5719a9, RTX 5070 Ti):* 4,096 WE runs per kernel; species-centred within |z| ≤ 1.12 of
the exact tails at all four levels (P(A ≥ 60) +53.5 %, z +0.81), compact ≤ 0.80, generated ≤ 0.89; the per-run
estimates of species-centred vs compact and vs generated have the same distribution (two-sample KS and Mann–Whitney,
smallest p 0.020 over 16 tests, Bonferroni 0.00063). The per-run estimate of P(A ≥ 60) has its median at 1.5 % of the
exact value in every kernel, so 32 runs fall below z = −2 in 71 / 73 / 67 of 128 batches (species-centred / compact /
generated): the recorded run was the estimator's heavy tail, not the kernel. GPU = CPU inside the loop, every segment
(2,040 segments, 1.3 M walker-segments, birth–death and Schlögl, 3 kernels), and the one-segment law from tail states
x = 0..70 matches the closed form on the GPU for all four kernels (largest |z| 2.10 over 20). Use ≥ 4,096 runs, or
compare per-run distributions between kernels, to test a WE tail at 1e-13: `validation/we_validate.py` now prints the
per-run median next to each z and says when the run count is too small for that level (the
suite E step `we_validate_birth` in `hpc/run_suite.sh`, 128 runs, is in the same position).

**6. gate_fn, compact kernel.** Two borderline flags in different runs (χ² z +3.2 on the GPU; mean z −3.1 in a quick
CPU run). Six further independent seeds × 100,000 walkers: combined mean z −0.7, χ² z within ±2.2; the generated kernel
on the same seeds +0.2. No bias; these were fluctuations among many simultaneous checks.

**7. GPU = CPU on the simulator.** All four engines, the rule kernel in all four memory layouts, functional rate laws
(toggle2_fn) and a short weighted-ensemble run on the simulated GPU reproduce the CPU walker for walker. In the
weighted-ensemble loop this holds with `sort=False`: by default the loop orders walkers differently for CPU
threads and for the GPU, and each walker's random numbers follow its position, so runs on the two devices agree
statistically but not walker for walker after the first iteration.

**8. Benchmark plumbing.** Every script compiles and imports; `ssa_bench`, `net_bench` (CPU and simulated GPU),
`cross_bench`, `index_bench`, `rule_bench`, `we_bench`, `we_validate` and `fn_validate` (tests 2 and 4) were run in
`--smoke`/`--quick` form and finished with all checks passing.

**9. Rule-level engines in the weighted-ensemble loop (`we_rule_validate`).** The first recorded GPU run (96 runs per
engine) ended with "PROBLEM: a weighted mean is off by |z| = 4.1" (EGFR ×0.01, dimers at iteration 2: 4.12, where a
300,000-walker reference run in the follow-up gives 4.35). The rule-level engines' z-scores were also on the high
side on both models (root mean square about 1.45, against 0.7–0.8 for compact). A follow-up in the development repository (4 October 2026):
* the same runs on the CPU, with the GPU's walker ordering, reproduced the GPU's numbers to the last digit;
* with 960 runs the largest |z| over all 20 EGFR comparisons was 1.8 (same starting seeds) and 1.9 (fresh seeds), and
  on FcεRI 1.4, with the means equal to the reference to three digits;
* cut into batches of 96 runs, both engines occasionally give a comparison beyond 3 (compact: up to 3.9).

Conclusion: no fault in the GPU, the engines or the loop; one batch of 96 runs is too small for the old pass/fail rule.
The check now uses 192 runs by default, lists every comparison beyond 3, and reports a problem only beyond 5. Not
explained: batches of 96 scatter somewhat more than expected (6 of 40 batches had a comparison beyond 3, where about 2
would be expected); the pooled results are unaffected. The run with the new defaults is not yet recorded (#16).

## Open questions and limits

**72. The AMD (HIP) backend covers the network kernels, the RDME warp engine, the network-free engine and the graph store, and is opt-in.** `_hip.HipBackend` (`EZG_BACKEND=hip`, or
`device="hip"` in `make_engine`) runs the generated, compact (every layout), species-centred and reaction-centred kernels
(including deterministic `nf.dmath` functional rate laws), held to CUDA's bar: GPU = CPU walker for walker
(`tests/test_gpu.py` with `EZG_BACKEND=hip`), and no rounding-changing operation in the compiled IR (`tests/test_hip_ir.py`,
with a fast-math control). `rdme.WarpLatticeEngine` runs there too, held to the same two checks
(`tests/test_hip_rdme.py`): its Metal kernel's text converted to HIP, with the clock in native doubles. It needs 32-lane
wavefronts (RDNA; GCN and CDNA cards are refused) and launches every walker at once, so an ensemble whose trees outgrow the
card's caches slows down (a 64x64 lattice at 65,536 walkers with G = 4): run such an ensemble in parts, or with G = 8.
The network-free engine (`nf.LazyGpuEngine`, `nf.we_lazy`; `nf/_hip_nf.py`) runs its Metal host path and kernels the same way,
held to the same two checks (`tests/test_hip_nf.py`, and `tests/test_nf.py` with `EZG_BACKEND=hip`), and so do the graph
store's engines (`nf.gstore.Engine`, `nf.din.GStoreDinEngine`, `nf.trace.GStoreTraceEngine`; `tests/test_hip_gstore.py`).
The graph store's lane count on HIP is chosen by a rule fitted on that card: on 57 measured points it reached on
average 98 % of the best lane count's speed (lowest 83 %), and 67 % at the lowest on models left out of the fit;
any lane count gives the same walkers.
Limits: Linux ROCm only; tested on one card, an RX 9070 XT (gfx1201, RDNA4, wave32); no CI (the HIP tests run where
ROCm is installed). Not yet on HIP, and refused with a message: thinning and `exact_choice`, sub-unit rate constants
(they need thinning), parameter-table and time-varying engines (`codegen_params`, `compact_params`,
`codegen_timevar`), the one-lane `rdme.LatticeEngine`, cloning, growth and SBML events. The weighted-ensemble loop and
reused-workspace rule engine pass in `tests/test_gpu.py`, while the multi-config rule-level tests remain CUDA-only.
"auto" does not pick HIP until those engines have HIP paths.

**10. Compact kernel in the weighted-ensemble probe on egfr_net.** In `results_we_bench_gpu.txt` the engine probe timed
the compact kernel at 15 M events/s on egfr_net against 316 M in `net_bench`, and chose species-centred (121).
Plausible cause: the probe's short segment (tau/5) included a capacity re-build or a repeated segment after an
`OVERCAP` flag (the slot capacity is re-derived from the ensemble before each run). A later benchmark of the whole
loop (`results_we_rule.txt`, development repository) shows that rebuilds do happen while timed: the compact engine "was rebuilt
for more slots while timed" in 8 of 16 FcεRI ×100 configurations, and those iterations have long hand-overs (25.3 ms
against 4.4 ms for the rule-level engine, 1,000 walkers on the GPU). The hand-over also grows with the number of
walkers without a rebuild, so the rebuild's share can't be read from that file. Instrumenting
`WeightedEnsemble.probe` to report flags and re-builds would settle it for egfr_net.

**11. Resampling is on the host.** For the fastest models (ExMISA) resampling is a third of an iteration
(12.5 ms of 38.5 ms with 30,000 walkers); with adaptive Voronoi bins at about 23,000 walkers it is half of a GPU
iteration (13–14 ms of 27–30 ms, docs/RESULTS.md §17). Moving it to the GPU would matter only for small networks.

**12. Options, not defaults.** The compact kernel's item-major layouts and sorted slots (docs/RESULTS.md §12) are
options: their best choice depends on how many species a walker holds, and the measurements come from one GPU.
Unsigned indices are the CPU default since 4 October 2026 (identical results); on the GPU they are an option.
Likewise the weighted-ensemble loop's walker order: `sort="desc"` was as fast or faster than the default on every
ensemble measured, but sorting at all costs speed where walkers differ in cost per event (docs/RESULTS.md §13).

**13. Model features not supported.** Time-dependent rate laws (`time()`; tabulated time-varying constants are
available apart from the loader, through `codegen_timevar`, docs/RESULTS.md §21), local functions with arguments,
`Arrhenius` and `FunctionProduct` rate laws, events and discontinuities, and
non-integer observable weights in functional rates. The loader raises `ValueError` for each.

**14. Propensity convention differs from WEBNG's default path.** These kernels use BioNetGen's `k·x·(x−1)`; WEBNG's
libRoadRunner path uses `k·x·x`. Results for models with `A + A` reactions differ slightly between the two (see the
implementation guide §2).

**15. Single-precision waiting times.** The waiting time uses a 24-bit uniform, an integer-only `−ln` that is
bit-identical on every device, and a single-precision division (implementation guide §3.4): the exponential is
discretised and capped at 17.3 mean waiting times (probability 3e-8 per event). The reaction choice is exact integer arithmetic on the rounded rates up to the draw itself: a multiply-shift draw chooses reaction j with probability within c 2⁻⁶⁴ / p_j (relative) of p_j, far below the rounding of the rate constants (implementation guide §3.1). If a study depends on extreme waiting-time tails, switch the clock to
double precision (two lines per kernel).

*Slow states read very often.* The smallest waiting time the clock can draw is 2^-25 (3e-8) mean waits, and the wait is
drawn afresh at the start of every segment. A walker whose **total** exit rate times the segment length is below 3e-8
therefore never leaves its state, however many segments follow. (Package CPU kernel, one reaction A → B, 3e8 segments
each: 0 exits where 6.0 and 8.7 were expected, at 2.0e-8 and 2.9e-8.) Just above that limit the exit rate is wrong by up
to a factor of 2 either way; the error is at most about 9 % at 3e-7 to 1e-6, 1 % at 3e-6 to 1e-5, and 0.3 % above 1e-5.
A slow reaction beside a fast one is not affected, and neither is one long segment. If a nearly absorbing state matters,
use longer segments, so that the total exit rate times the segment length stays above 1e-5. The GPU and Metal kernels
use the same table; this was read in their source, not run.

**16. Not yet run on the GPU machine.** rebop comparison, the 24,000-run fceri_ji_fn check (`fn_validate --tests 10`),
the final rule-kernel confirmation, and `we_rule_validate` with 192 runs; see the end of docs/RESULTS.md.

**17. The development folder.** While this repository was being assembled, an empty file `.x` was created in
the development repository by a write check; it can be deleted. `results_precise.txt` there (and in the archive) was overwritten
by a later aborted run; `results_precise.json` holds the complete version-2 results.

**18. Gene switch at 10,000 walkers against WESTPA, not repeated.** In the first same-answer check (one WESTPA + bngsim
run, five of ours, 100 artificial bins) the two loops' weighted means of A differ by 0.10–0.14 from iteration 2 on, on
opposite sides of plain simulation (WESTPA +0.06 to +0.10, ours −0.03 to −0.07, against 240,000 trajectories). Five
runs estimate the spread poorly, and the repeat with many runs, which agrees, was made at 1,000 walkers
(docs/RESULTS.md §16); our loop also matches plain simulation with adaptive Voronoi bins up to about 3,000 walkers
(§17). *To settle it:* `wecmp_check.py`-style runs at 100 bins with at least 32 of ours and 8 of WESTPA's, against the
240,000-trajectory reference.

**19. Metal: no double precision, so the clock is an integer.** Apple silicon GPUs do not implement fp64 in Metal
Shading Language (MSL rejects `double`, with or without `#pragma METAL fp64 enable`). The kernels accumulate the
segment clock `t` in float64 on the CPU and CUDA; on Metal it is accumulated as a **fixed-point 64-bit integer**
(`_py2msl.integer_clock`): each increment is a float32, scaling it by a power of two is exact, and the sum of whole ticks is exact
(the rounding of each increment to ticks is a float32 add, so the clock runs about 8e-14 ahead of the CPU's: #67).
The scale is chosen per launch from `tau` — a float32 scalar `clkscale` with `tau · clkscale` in [2^52, 2^53)
(`_py2msl.clock_scale`) — so one tick is about 1e-16 of the segment whatever the model's timescale, and the scale
is an exact power of two in float32, so the multiply does not round. The **segment end** is computed on the host
from the float64 `tau` and passed as an int64 `tauticks` (`_py2msl.clock_threshold`): the kernel never converts a
float32 `tau`, so Metal ends the segment where the CPU's float64 comparison does. That matters for CUDA too:
`tau` reaches every engine as float64 and the walk specs declare it `np.float64`, because a float32 `tau` moves
the boundary by up to ~6e-8 of the segment — harmless statistically, but it separated 6 walkers in 20,000 in a
CPU-only check, and the GPU = CPU tests exist to catch exactly that. `tests/test_backend.py` pins both the
declaration and the value.

The increment is rounded to nearest rather than truncated (a fixed scale truncated, losing half a tick per
event, always in the same direction: a systematic clock drift, not noise), and it is clamped to 2^62 first, so a
single waiting time too large to convert — or an inf/nan rate — ends the segment at the same place the CPU's
float clock would instead of overflowing the int64 (`t + clamp < 2^63` by construction; `t` itself stays under
2^53 because that is where the threshold sits). Fast math is off (`MTLMathModeSafe`).

Why the clock had to be an integer: a float32 *clock*, which this backend used at first, accumulates rounding
error with every event, and by around **one million events per segment** its drift is large enough to bias bulk
quantities (a walker ending a segment noticeably early or late). The integer clock removes that drift. What stays
single precision on Metal is per event and does not accumulate: the division of the waiting time by the total rate
(single precision on the CPU and CUDA as well, #15), and untabled rate functions (next paragraph). The reaction choice, the propensities and the
functional-rate tables are 64-bit integers, and the tables that hold a rate factor hold it as a fixed-point
integer computed on the host in float64, so Metal reads exactly the CPU's value.

One gap in that: functions of three or more observables, and observables outside a table's range, are *not*
tabled — `factor()` falls back to `fval`, which is evaluated in-kernel in float32 on Metal. So a model whose rate
laws need that fallback carries a single-precision error the fixed-point tables do not have. If a study depends
on it, either raise the table's range or treat those rates as float32 throughout.

The waiting time's `−ln` is now integer-only and bit-identical to the CPU's (implementation guide §3.4); the
Metal translation is checked against the CPU for all 2^24 inputs by compiling it as C++ (`tests/test_clock.py`).
The one remaining source of difference is the single-precision division by the total rate, which is correctly
rounded on the CPU and CUDA; whether Metal's is too, with fast math off, has not been checked on a Mac. The measured
**99.976–100 % of walkers identical** (4,096 walkers, ~8,000 events per segment) predates both the integer `−ln`
and the host-computed segment end, so the figure on a Mac today should be higher, possibly exact. Until a Mac run
shows that, `tests/test_gpu.py` keeps that window for Metal (CUDA is held to exact equality).

**20. Metal backend coverage.** All five kernels run on Metal: generated, compact, species-centred,
reaction-centred and the rule-level prototype, and the compact kernel's options (transposed layouts, unsigned
indices, slot sorting) work there too, because they are made by rewriting the kernel's
Python source, which is what the Metal backend transpiles. `device="gpu"` picks CUDA where an NVIDIA driver is
present and Metal otherwise; `device="cuda"` and `device="metal"` force one, and `gg.gpu_backend()` says which.

**21. The rule kernel amplifies a single increment.** Ported to Metal and exact — same events, same states, same
choices. But this kernel turns the running seed into the species choice (`w = mulhi(mix(s), M[...])` inside the slot
scan), so a one-ulp difference in the waiting time moves every later decision, where in the other kernels it only
moves the segment end. Totals agree exactly (152,795 and 72,001 events on bcr and egfr) and most walkers match, but
do not read walker-for-walker agreement into it on Metal. A walker that lands on a (rule, species, species)
combination the dictionary does not cover is flagged `MISS`; on Metal that can be a consequence of the clock rather
than of the state.
The one-ulp difference came from the math library's `log`, which the integer `−ln` has replaced
on every device. On an Apple M5 Pro, `tests/test_metal_rule_qualification.py` matched CPU and Metal walker for walker
for `bcr` (generated/scan) and `egfr` (incr/bitmap), each with 64 walkers, 1 and 4 chunks, and two chained counted
segments. The broader `test_gpu_rule_level_equals_cpu` matrix stays skipped on Metal.

**22. A 2-D static table was read with the wrong row stride.** `mm` (species × pattern) in the rule kernel was
transpiled as if every table were one-dimensional, so every walker flagged a dictionary miss on its first rule. The
stride now comes from the table's own shape. Only the rule kernel has a 2-D table, which is why the other four
kernels were unaffected.

**23. Two rule-level kernels.** `ezgillespz.rule_kernel` (from a generated network, on the backend layer: CUDA and
Metal) and `ezgillespz.nf.rule_kernel` (network-free, as in the frozen v1: resumable misses, the dense core,
functional rate laws, kernels kept on disk; Numba CUDA and CPU). The parts they share (per-rule rate precision,
the incremental rate table, the key layout) are the same code, copied. The network-free kernels call `cuda.jit`
directly, the lanes-per-walker kernel uses warp functions (`shfl_sync`, `ballot_sync`) the transpiler has no MSL for,
and `fn_kernel` switches off fused multiply-add through NVVM, so the transpiler cannot carry them to Metal. Since
30 Nov 2026 the network-free engine runs on Metal anyway, through a third copy: `nf._metal_nf` writes MSL by
hand for the one-lane kernel and for the cooperative kernels (G = 2 to 32 lanes per walker as simdgroup lanes), with
software double precision for functional rate laws, and `LazyGpuEngine` dispatches to it under Metal. The graph store
has its own Metal port too (`nf._gstore_metal`). Moving `nf.rule_kernel` onto `KernelSpec` is the way to one kernel;
until then a change to one should be checked against the others:
`tests/test_rule_kernel.py::test_the_two_rule_kernels_agree` (CPU) and `..._on_the_gpu` do that for the two Python
kernels (#30). The Metal copy is checked only on a Mac (the
CI gate has none).

**24. BNG3's grammar has no pattern-level tag.** `%x:A(r!1).A(l!1)` (a local function's tag on a whole pattern) is
rejected by BNG3's BNGL grammar (commit 744073e), so `nf.bngl_front.parse` rejects
`features/edg_pattern_local_fcn.bngl`; BioNetGen 2 reads it, and its XML runs. The other 67 feature models parse.

**25. The simulator's largest total rate.** On Numba's CUDA simulator, the network-free GPU engines' `max_total`
(a diagnostic: the largest total rate a walker saw) can differ from the CPU's on models with functional rate laws;
the walkers' states and event counts are identical. On the RTX 5060 all of it was identical (frozen v1's
`results_feature_check.txt`). `tests/test_nf.py` compares states and events.

**33. SBML: event cascades at one instant do not fire.** `ezgillespz.sbml` fires a state event right after the reaction
that makes its trigger true, but an event set off by another event's assignments at the same instant does not fire
then: after any event, a trigger that is already true fires only once it has gone false and true again. None of the
SBML Test Suite's 39 stochastic cases has a cascade. Every other unsupported construct (time in kinetic laws, rate and
algebraic rules, delays, priorities, non-persistent triggers, events assigning parameters, variable compartments,
non-integer stoichiometry, fast reactions, SBML packages) raises `SbmlError` naming it.
*Addendum (11 Nov 2026):* a kinetic law that is > 0 where its reactants are not all present (e.g. `C*k*A*A` for
`2A -> ...` with `A` a concentration: `k/C` at one `A`) is now refused by name as well. Before, the importer stored it
as `law / (A (A-1))`, which is `inf` at `A = 1`, and the kernels' rate x falling factorial gave a NaN propensity there.
Such a law is not a CTMC on the integers; SBML's dimer convention `A * (A - 1/size)` is mass action and is accepted.
Found by a conformance suite (`syn_dimer`); none of the 39 DSMTS cases uses such a law (the
importer's output on all 39 is byte-identical before and after).

**34. Network kernels: rate constants are rounded to the common scale and flagged, not corrected.** The species-centred,
compact, reaction-centred and generated kernels round each rate constant to the common fixed-point scale,
`K = round(k · 2^bits)`, and simulate `K / 2^bits` exactly and identically on GPU and CPU, so no identity check can see
a badly rounded constant (relative error `|η| ≤ 1/(2k · 2^bits) ≤ 1/(2K − 1)`, attained at even K with `k · 2^bits = K − 1/2`: a slow constant in a fast network gets a small K).
`NetModel.set_scale` flags a constant rounded by more than `RATE_TOL` = 1e-6 with `RateRoundingWarning`
(`rounding="raise"` → `RateRoundingError`, an `ArithmeticError`; `NET_RATE_TOL=off`), but does not correct it: the
walkers simulate the rounded model. Of the 19 packaged models one is flagged at its prepared scale: `erk_activation.net`
reaction 38, k = 6e-10 → K = 42,221, relative 5.84e-6. Remedies: a finer scale if the counts allow it, or rescale the
units, or `make_engine(..., thin=True)` (October 2026, `ezgillespz.thinning`, option, default off): each constant
rounded above `rate_tol` is rounded up and its firings are kept with probability `P / 2^64` (a rejected firing is a
null event), which makes it exact to about 1e-19 in all four kernel families, GPU = CPU; with nothing to thin it returns
the unchanged engine. Cost where constants are thinned (erk_activation at 2^39, 18 of 65): GPU 0.88-0.98x, CPU
0.97-1.00x. `exact_choice=True` also makes the reaction choice exactly uniform (tested by `tests/test_thinning.py`).
The rule-level and RDME kernels shift such constants exactly (`krate`). `rate_rounding` covers constant rate laws only; functional rates are rounded
state by state. Tested by `tests/test_rate_rounding.py`.
A constant at or above 2^62 on the chosen scale is refused (`OverflowError`); `choose_scale` never picks such a scale.

**35. Overflow is flagged only while no propensity term or running sum reaches 2^64 (hypothesis H2).** The kernels
compute each propensity term (K × the reactant product) and the running sums in `uint64` and flag `OVERFLOW` when the
total reaches 2^62. A term or sum that reaches 2^64 wraps first, so the guard sees the total modulo 2^64 and the walker
can go on unflagged with wrong weights. One event from a guarded state can get there: a channel switching on with a
large K, a reaction of order 3 or more, or a jump of two or more molecules. Shown on the generated walker:
`0 → X` (K = 1) and `3X → 2X` (K ≈ 2^61.5) from X = 2 ran about 40 events unflagged in 64 of 64 walkers, while the
same model without the wrap was flagged in 64 of 64. The species-centred, compact
and network kernels compute mass-action terms the same way and miss it too (sweep 1 Dec 2026 K7: five legal
constants summing past 2^64 ran unflagged on compact, species- and reaction-centred; zero-order sums are now refused
by `set_scale`, #66). `choose_scale`'s headroom keeps
ordinary models far from it. **The generated walker has an exact guard as an option, off by default:**
`make_engine(model, "generated", device, guard=True)` (or `CpuEngineG` / `GpuEngineG(model, guard=True)`) flags
OVERFLOW iff the true total reaches 2^62 or a count reaches 2^31 (the count line checks its
condition (C) - `counts=False` drops it), with integer operations only, and every walker it does not flag is the
unguarded walker's bit for bit. Checked on CPU and CUDA (Metal refuses it): 24 wrap cases exact, the unguarded walker
missing every wrap; guarded = unguarded on the 14 packaged models up to 1,000 reactions (desktop RTX 5070 Ti, package
c5719a9; `tests/test_wrapguard.py`). Cost, guarded / unguarded: GPU 0.94-1.05 up to
65 reactions, 0.64-0.81 on sir_ring_20 / 40, 0.08-0.11 on Motivating_example and metapop_sir_100 (one check per term);
CPU 0.47-0.97. Default on is to be revisited when the large-model cost comes down. **The
species-centred kernel has the same option** (`make_engine(model, "species-centred", device, guard=True)`, or
`CpuEngine3` / `GpuEngine3(model, guard=True, counts=True)`; `ezgillespz/_species_guard.py`): its total is a sum tree updated by deltas, so the guard reorders each reaction's decreases before its
increases, checks every leaf, partner term and node it writes, and the event's positive gain, and flags iff the true
total reaches 2^62 (or a count 2^31); unflagged walkers and their trees are the unguarded kernel's bit for bit. Checked
on CPU and CUDA (Metal refuses it): 10 named wrap cases exact with the unguarded kernel missing the wrap, 400 random
networks, guarded = unguarded on the 13 packaged species-kernel models (desktop RTX 5070 Ti, c5719a9, 48 PASS / 0
FAIL; `tests/test_species_wrapguard.py`). Cost, guarded / unguarded: GPU 0.77-1.01 (16,384 walkers), CPU 0.45-1.08
(Schlogl and exmisa about 0.45). The growth path (`walk3_grow`) is not guarded. Without the option, and in the compact,
network and rule kernels, the flag holds under H2.

**36. Two parameter-name conventions of the development engine: `inst_*` is refused, `nv_*` is volume-free.** In `.net`
files written for the development engine, a rate that is exactly a parameter named `inst_*` marks an instantaneous
reaction (it fires as soon as it is enabled) and `nv_*` a rate not rescaled with the volume of a growing cell. The
package's kernels have no instantaneous reactions, and read as a constant such a reaction is a different model (a
whole-cell network with 1,102 of them ran complexation at a finite rate), so `NetModel` raises `ValueError` naming
the reaction. `nv_*` rates are ordinary constants, flagged in `model.volume_free`; `growth.volume_classes` gives them
volume class 0. Tested by `tests/test_net_conventions.py`.

**38. A functional rate that reaches the top of the scale flags `OVERFLOW` even when no reaction can use it.** The
generated walker (`codegen_kernel`) flags `OVERFLOW` as soon as a function's value on the scale reaches 2^62
(`kf >= LIMIT`), and the compact kernel does the same per group factor, before either looks at the reactant counts.
A function that is large only while the reactions using it have a zero reactant count (propensity 0) therefore stops
a walker that could have gone on. Nothing wrong is ever simulated - the flag is early, not missed - but a run can end
in `OVERFLOW` that the exact process would not have reached. Remedies: a coarser scale (`prepare` with more headroom),
or a rate law that stays bounded. Outside the scope of the wrap guard's theorem; the species-centred
kernel has not been checked for the same pattern.

**40. A GPU weighted-ensemble run is bit-reproducible only while no segment's launch split changes.** On the GPU,
`weighted_ensemble.Engine.run` sets `chunks = ceil(1.5 × expected / rate)` from the previous segment's measured
kernel seconds, and the first segment of a process also times the walk kernel's JIT compile; the next segment is then
split into several launches (3 for species-centred, 6 for compact in the C97 runs), which redraws waiting times at the
launch boundaries. In 4,096 runs, run 0 differed from the CPU while runs 1–4,095 were bit-identical; the CPU with the
same chunks forced on segment 2 reproduces the GPU's run 0 bit for bit. So GPU = CPU holds given the launch split, the law is always the same, but which
trajectories a GPU run draws depends on the machine's speed and on whether the kernel was compiled in the same process
(compare #7). To reproduce a GPU WE run exactly, warm the engine first (one segment outside the run) or compare runs
after the first. **Option since 23 October 2026:** `WeightedEnsemble(..., max_launch_events=N)` (and
`Engine(..., max_launch_events=N)`) cuts every segment, on the GPU and on the CPU, into ceil(1.5 × expected events / N)
launches, the expected events being the parents' event counts of the previous segment, with no clock: two runs with
the same seed are then bit-identical in one process and across processes and machines, and the CPU with the same
option reproduces the GPU walker for walker (with `sort=False`, or the same walker order: the CPU deals sorted
walkers out to its threads). Choose N so one launch of N events stays well under the watchdog's ~2 s on the slowest
GPU used; with `engine="auto"` the probe still picks the engine by timing, so name the engine too. The default
(`None`) keeps the measured-rate split and therefore this behaviour, so that no recorded trajectory changes.

**44. `nf.gstore`: what it runs, and where its arithmetic is guarded.** The graph store (Implementation guide §4.9)
refuses, when a model is compiled, everything outside local rules on a static molecule pool: creating or deleting
molecules, patterns of three or more molecules or two or more bonds, ring closure, functional rate laws, include /
exclude, product checks. Its rates follow the package's rule (fixed point, `OVERFLOW` at 2^62): each rule's count is capped
so every propensity term stays below 2^60, which makes the block and total sums safe for up to 15 rules; a model with
16 or more rules runs under hypothesis H2 like the other unguarded kernels (every corpus gel model has 2). The
two-pattern choice is uniform over the valid pairs to about 2 (n1 + n2) / 2^64 whatever the number of rejection
trials. The GPU pays off for ensembles, not for one trajectory (docs/RESULTS.md §20).

**45. The lazy dictionary is never pruned by itself, so a long chain on a model that keeps making species can take the
machine's memory.** `LazyRuleModel` keeps every species and dictionary entry it has seen until
`lazy_model.compact(lm, states)` renumbers it to the species some walker still holds. `nf.machine` compacts once the
dictionary passes `gc_cap` (3.5 M species); `we_lazy.LazyWeightedEnsemble` and any caller that chains
`LazyCpuEngine.segment` / `LazyGpuEngine.segment` itself do not. On a model where almost every event makes a new
species - measured on a whole-cell model, a 225-site template on which every ribosome hop is a new species
(1 Nov 2026, desktop CPU) - the process grew
to 1.6 / 5.2 / 9.0 GB at 100 / 200 / 300 s with 16 walkers and 1.8 / 7.2 / 13.9 GB with 32 (about 0.3 GB per walker),
and a 256-walker chain ran the desktop out of memory until rbe aborted (`memory allocation of 67108864 bytes failed`).
**Guard (lazy-dict-guard branch, 1 Nov 2026):** `fill()` raises `DictionaryMemoryError` (a `MemoryError`) that names
`compact()` once this process's private memory (Windows: commit charge; Linux: resident set) passes
`lazy_model.MAX_GB` - by default half of physical memory; `0` turns the guard off; `EZ_LAZY_MAX_GB` overrides both - or
once the machine's available memory falls under `lazy_model.MIN_FREE` (5 %) of physical while this process holds more
than a quarter of it (other programs share the machine: on the 1 Nov desktop the process reached ~45 GB of 63.6 when
free memory ran out). It reads memory only, so walkers are the same with it on or off (`tests/test_nf.py::test_cpu_matches_frozen_v1`,
`test_dictionary_guard_names_compact`). The way out is to compact between segments - the same process
(`gpu\results_gc_check.txt`: 3 pairs of 4,096 walkers on the T-cell receptor model, 29 compactions each, rms z 0.96;
trajectories differ because the ids are renumbered) - with segments short enough that one segment's growth fits, or to
run through `nf.machine`. **`we_lazy.LazyWeightedEnsemble(..., gc_cap=N)`** (same branch) compacts before an iteration
once the dictionary passes N species, the start state renumbered with the walkers (`compact=` takes a model's own
compaction, e.g. a model fed from outside the XML reader); the default `None` keeps today's runs trajectory for trajectory
(`test_lazy_weighted_ensemble_compacts`: at each compaction every walker's species and copies, the start state and the
progress coordinate are unchanged).
**Default since 11 Nov 2026 (chosen 2 Nov): `gc="auto"`.**
`we_lazy.LazyWeightedEnsemble` and `nf.machine` now compact before a segment once the dictionary holds more than
`lazy_model.gc_threshold(kept) = max(65,536, 8 x kept)` species, `kept` being the species the previous compaction kept
(0 before the first). The trigger reads the walkers' states only, so the same seed gives the same compaction points and
trajectories on every machine; the dictionary stays under the threshold plus one segment's growth (6 Nov 2026,
desktop CPU: a whole-cell fixture peaked at 94,547
species / 1.3 GB against 163,426 / 3.1 GB uncompacted; TCR 68,420 against 121,471; the law unchanged, max |z| 2.87 over
25 observables). Each compaction is followed by at least 7 x kept new species before the next, so re-adding the live set
costs at most 1/7 of the species work. **A run that passes 65,536 species now differs trajectory for trajectory (same
law) from the same seed before this default**; runs that stay under it are unchanged walker for walker. `gc=None`
(`--gc-cap 0`) turns it off, `gc_cap=N` keeps a fixed cap (`gc_cap=3_500_000` is `nf.machine`'s old behaviour).

**59. Limits noted by the adversarial review of 28 November 2026, not changed.** `nf/fn_kernel.py` rounds
observables and the pair count to float32 for the scale choice (about 6e-8 relative past 2^24; GPU = CPU holds) (P13).
`nf/dmath.py`: sin / cos lose the "about 1 ulp" claim beyond |x| ~ 1e6, `dasinh` / `datanh` lose accuracy at small
arguments, `dsinh` / `dcosh` are inf at 710 (P14). A periodic lattice axis of side 2 is built with one neighbour (hop
rate D/h^2, where two edges would give 2 D/h^2): a convention (P15). `lawtest.Report.verdict()`
passes with no tests and no controls (its line prints the zero counts) (P17). The compact kernel had no count guard:
a count passing 2^31 - 1 in a segment came back negative with no flag (P19; fixed, #68).

**62. Limits noted by the adversarial review of 29 November 2026, not changed.** `nf.machine.run_device` seeds step k
with `seed0 + k`, so step k of a run with seed s uses the walker seeds of step k - 1 of the run with seed s + 1: a scan
that gives its points seeds 1, 2, 3, ... reuses random streams across points, shifted by one step. Each run is exact;
such points are not independent: give scan points seeds at least `steps` apart (deriving the step seed from
`(seed0, k)` would change every trajectory, so it waits for a version boundary) (Q8). `run_device` keeps observables
as float32: sums of counts past 2^24 lose integer precision (now in its docstring; like #59's P13) (Q10).

**64. More limits from the same sweep (part 2), not changed.** The network kernels' `max` / `min` are Numba's
built-ins, which return the first argument when either is NaN unless the NaN is second (`max(nan, 1)` is NaN,
`max(1, nan)` is 1), while the host evaluator (`bng_expr.evaluate`, NumPy) gives NaN for both; a rate law can differ
from its host value only where it takes a NaN, which is not a valid rate (the network kernels' source forms
propagate NaN since #66). The backend's spec digest takes `repr()` of
the constants, and a device function's repr carries its address, so the backend's own cache never hits across
engines (each engine keeps its own cache; this costs memory, not results). The zero-grid skip of #63 is in the
backend's kernel pair: engines that launch their own kernels (`nf.lazy_model.LazyGpuEngine`) still pass a zero grid
to CUDA, which raises. `tcr_fx.make` names its file and model id with `%g` (two `fx` within 6 digits overwrite one
another); `rbengine.Model` resolves a forward parameter reference from the XML's 8-digit `value` (relative error up
to 1e-8); `rbengine.canonical_key` depends on the order in which labels were first seen in the process (stable within
it; nothing persists the keys). (K3, K4, K5, G1, G2.)

## Fixed: GPU kernel caches (8 October 2026)

Found by `benchmarks/repro_hash.py`, the first script to build GPU engines for many models in one process. Neither bug
touches any recorded result: every benchmark behind docs/RESULTS.md checked GPU = CPU on its own models and passed.
`tests/test_cache_key.py` covers both (it fails on the code before the fix and passes after).

**26. Compact kernel: a second model could run on the first model's tables.** `GpuEngine5`'s cache key was the scale,
the function source, the capacity and the variant, with nothing that names the network, and the cached kernel pair
holds the model's static tables on the device. Two models with the same scale and capacity (birth_death and exmisa:
capacity 16, scale 2^50) shared one entry, so the second ran on the first's tables: an out-of-bounds index on Numba's
simulator, silently wrong walkers on a real GPU, which does not check bounds. *Fix:* `_backend._cache_key` adds a digest
of everything a cached pair holds or bakes in (static tables, per-walker array widths, scalar types, constants), for
every engine. The species-centred and reaction-centred keys (scale, rate constants, bshift) were safe in practice, but
the digest covers them too.

**27. Generated kernel: a second engine for the same model failed.** On a cache hit `GpuEngineG.__init__` set
`self._kern`, but `segment()` reads `self._kernels`, so the second engine built for a model raised `AttributeError` on
its first segment: any code that builds the same model's generated GPU engine twice in one process. *Fix:* the
cache hit sets `self._kernels`.

## Open: what the PTX shows (10 October 2026)

Found by `ezgillespz.ptx_audit` (`python -m ezgillespz.ptx_audit`; `tests/test_ptx.py`), which reads the PTX that runs
-- after link-time optimisation, numba-cuda's default when nvJitLink is installed -- for every kernel of the reference
cases. Measured on the RTX 5070 Ti (numba-cuda 0.30.4, package at 8f6e3a9). No recorded result changes: every GPU = CPU
check passes, including 4,096 walkers of toggle2_fn and schlogl_fn on the generated and compact engines. Both are
fixed (`tests/test_ptx.py` has no known failures left).

**28. Functional rate laws on the generated and compact engines are compiled with FMA.** Their device evaluator
(`fval`) contracts `1 + x*x` and `a*b + c` into `fma.rn.f64` (4 per kernel on toggle2_fn). The rounding then differs
from the CPU's in the last bit; the value is rounded to fixed point afterwards, so walkers have agreed so far, but
nothing guarantees it. `nf.fn_kernel.install_nofma` is not applied to these kernels, and would not help: **under LTO
the options given to NVVM (`fma`, `fastmath`) do not reach the final code**, which nvJitLink generates with FMA on
(checked: `fastmath=True` forced into NVVM leaves the LTO PTX unchanged; with LTO off the same kernels show
`fma`/`.ftz`). This is likely the unexplained last-bit difference a downstream check saw with the nofma hook. *Correction (11
October):* the network-free functional kernels were not FMA-free either: `nf/ft_mm_ratelaw` k_walk had 4 `fma.rn.f64`
under LTO (now a `ptx_audit` case). *Fixed:* `_cuda.kernel_nofma` compiles these kernels without LTO and
without FMA (`KernelSpec(nofma=True)`; `nf/fn_kernel`'s generated `_K`). `@cuda.jit(lto=False)` is not enough: in
numba-cuda 0.30 the decorator form drops the option, so the dispatcher's option is set directly.

**29. The compact and species-centred walks compare an int64 with a uint64 in float64.** Numba converts both to
float64 for a mixed comparison (registry trap), so in these choice loops `cvt.rn.f64.s64` / `cvt.rn.f64.u64` /
`setp.geu.f64` appear (8 sites in the compact walk, every layout; 1 in the species-centred walk). Exact only below
2^53; the fixed-point totals reach 2^62, so a draw within about 2^-53 of a boundary, relative, can pick the neighbouring
reaction. The reaction-centred, rule-level and network-free kernels have none. *Correction (10 October, #31):* this
happens **on the GPU only**, so GPU = CPU is not guaranteed there (a draw that close to a boundary is about 2^-53 per
comparison; no recorded comparison has hit one). The spec declares `Zc` uint64, but the CUDA launch passes it as a
Python int (`int(L.Zc)`, compact_kernel.py and species_kernel.py), which Numba CUDA types as int64; `r2 = mulhi(z3, Zc)`
inherits int64, and so do the comparisons downstream. On the CPU the same source receives a uint64 and compares
exactly. *Fixed:* the CUDA backend launches every scalar declared unsigned as its declared type
(`_CudaPair._args`); the engines keep Python ints, which Metal packs.

## Checks added for the risk list (10 October 2026)

Three guarantees that had no executable check now have one. Measured on the RTX
5070 Ti, package at 7589301; no kernel changed.

**30. The two rule-level kernels give the same walkers.** `tests/test_rule_kernel.py::
test_the_two_rule_kernels_agree` loads egfr with `ezgillespz.rule_kernel` and with `ezgillespz.nf.rule_kernel`, checks
that both derive the same scale, constants and shifts, and runs 32 walkers on each CPU engine (generated/scan and
incr/bitmap): states and event counts are identical. `..._on_the_gpu` runs 256 walkers on both GPU engines and both CPU
engines (incr/scan): all four are identical. Checked by hand as well on bcr and on all six rules x species variants of
both models.

**31. No int64 compared with a uint64.** `ezgillespz.ptx_audit.typed_int_as_float` reads Numba's typed
IR rather than grepping the source: a comparison of two integers that Numba resolves as float64 is the trap, and the
typed IR names the source line and sees the types each call site really gave. `tests/test_ptx.py::
test_cpu_kernels_compare_integers_as_integers` runs it on the CPU copies of every engine and the rule-level kernels
(none, on every runner); `test_package_kernels_ptx[...-typed_int_as_float]` on the GPU copies of every reference case,
device functions included. It finds exactly #29's sites (walk5:293-334 in the compact walk, walk3:524 in the
species-centred walk) and shows they exist on the GPU only: a grep of the source would have found none, since the source
is the same for both. Strict xfails until #29 is fixed.

**32. A register/spill reference for every base CUDA kernel.** `results/regs_reference.txt` is
`bench_regs.py --audit-only --variants base` (a tool outside the package) on the RTX 5070 Ti, package at 7589301 (kernels
unchanged to 0183f77): registers, local memory and theoretical occupancy of the generated, compact, species-centred and
rule-level entry kernels on the nine reference cases. No kernel spills (lmem 0 B everywhere); the generated kernel
reaches 255 registers on Motivating_example and the rule kernel 244 on egfr (17% occupancy each), compact 106 and
species-centred 120 (33%). A merge that touches a kernel re-runs the command in the file's header and explains any new
spill or lost occupancy. Not yet a test: the threshold is read by eye, since the tool is not in the package.

**33. Three corpus models named for rings close none.** `ss_tlbr_rings`, `ft_tlbr` and `combo_symmetric_rings` bind with
one two-pattern rule and no rule for closing a ring. Under BioNetGen's semantics a two-pattern rule joins two separate
complexes, so these models form trees only; this package follows that, as does NFsim with `-cb` or `-bscb`. NFsim without
those flags does close rings and samples a different model. A model with rings needs its own one-pattern rule for closing
and opening them: `L(r).R(l) <-> L(r!1).R(l!1)`.
