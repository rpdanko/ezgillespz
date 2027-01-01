# Results

Every number here comes from a file in [`results/archive_rtx5060/`](../results/archive_rtx5060/), produced by the
script named in each section on one machine: Windows 11, NVIDIA GeForce RTX 5060 (8 GB, compute capability 12.0),
16 CPU threads, Python 3.13 (3.14 for §1), numba 0.68, numba-cuda 0.30.4, numpy 2.4.6, bngsim 0.16.0. Rates are million
reaction events per second summed over walkers ("M ev/s"); CPU figures use all 16 threads unless stated.

CPU figures in §2–§11 were recorded with signed array indices; the CPU engine now uses unsigned indices by default,
which gives the same walkers 7–39 % faster (§8, §12).

Everything archived here was recorded with the math library's single-precision `log` in the waiting time. The kernels
now use an integer-only `−ln` that is bit-identical on every device (implementation guide §3.4). `RK_CLOCK=libm`
reproduces the earlier kernels bit for bit; in that check (every kernel family on the CPU, 2,000 walkers per case) the
integer clock also left 100 % of walkers identical to the earlier kernels, since the two logs differ only in the last
bit.

The rule-level results (§7, §11) were recorded with plain fixed-point rate constants. The rule kernel now stores small
constants with a per-rule shift (implementation guide §3.1); `RK_RATE_TOL=off` reproduces the earlier kernels bit for
bit. In a 64-walker check on BCR, EGFR and FcεRI the new constants left every walker identical over a 300-event
segment; the rules they change have small rates, so differences show up only over longer runs.

"Start" = walkers at the model's initial state. "Evolved" = walkers that have already run 20 segments of ~5,000 events,
which is what a weighted-ensemble run mostly simulates.

## 1. Precision of the reaction choice — `benchmarks/ssa_bench.py`

ExMISA gene switch (8 species, 16 reactions), 1,000,000 walkers from a real WEBNG ensemble (iteration 40), the same
random numbers in every run. Files: `results_precise.json` (the matching `.txt` was overwritten by a later aborted run
and holds only its first lines), `results.txt` (version 1).

| Kernel arithmetic | Firings per reaction vs. double precision (worst ratio) | Walkers ending in the same state as f64 | GPU peak, billion ev/s |
|---|---|---|---:|
| f64 (reference) | 1 | 100 % | 1.31 |
| **int64 fixed point** (exact choice) | 1.00000 | 99.95 % | **20.86** |
| f32 with full-precision random number, small rates summed first | 1.00000 | 99.93 % | 14.84 |
| f32 lattice (version 1 kernel) | **0.982 – 1.255** | 99.92 % | 14.85 |

* The version-1 single-precision kernel fires the slowest reactions (gene-state switching, rate ~1e-5) up to 25 %
  too often: a reaction whose propensity is below ~2⁻²⁴ of the total is chosen on a coarse lattice. Bulk statistics
  (means, P(A>B)) did not show it (|z| < 2): only the per-reaction firing counts did.
* 64-bit fixed point is exact *and* the fastest on this GPU (consumer GPUs have little FP64 throughput: f64 is 16×
  slower). All later kernels use it.
* CPU, 16 threads: 423 (f64) – 474 (int64) M ev/s. GPU int64 / CPU = 44×.
* Version 1 (`results.txt`): 11.9 billion ev/s at 1,000,000 walkers; sorting walkers by total rate +27 % (§9);
  1 to 50 launches per segment costs 0–16 %; threads per block 32–512 make no difference.

## 2. Network kernels against bngsim — `benchmarks/net_bench.py` → `results_net5.txt`

Eight networks; best rate over ensemble sizes 1,000–256,000 (GPU) — "react" reaction-centred (bngsim's algorithm,
ported), "spec" species-centred, "comp" compact.

**From the start of the run**

| Model | Reactions | bngsim | CPU react | CPU spec | CPU comp | GPU react | GPU spec | GPU comp | GPU / bngsim | GPU / best CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exmisa | 16 | 154.8 | 256.1 | 112.9 | 216.2 | 1288.3 | 1472.8 | 1153.7 | 10× | 5.8× |
| erk_activation | 65 | 131.1 | 179.4 | 103.0 | 160.6 | 1338.1 | 1132.8 | 900.2 | 9× | 6.3× |
| Motivating_example | 354 | 50.0 | 77.5 | 63.9 | 126.8 | 216.6 | 490.8 | 486.7 | 10× | 3.9× |
| metapop_sir_100 | 600 | 122.5 | 153.6 | 103.3 | 201.8 | 685.3 | 707.4 | 724.5 | 6× | 3.6× |
| fceri_ji | 3,680 | 2.00 | 20.3 | 96.9 | 154.6 | 173.5 | 900.5 | 693.0 | 451× | 5.8× |
| egfr_net | 3,749 | 15.9 | 73.1 | 66.7 | 123.8 | 154.3 | 358.5 | 440.5 | 28× | 3.6× |
| multisite_phos | 7,680 | 0.45 | 5.0 | 65.8 | 103.9 | 22.2 | 252.5 | 238.7 | 560× | 2.4× |
| fceri_gamma | 58,276 | 0.19 | 2.75 | 72.5 | 124.1 | — | 335.7 | 495.3 | 2,664× | 4.0× |

**Evolved, after 20 segments**

| Model | Reactions | bngsim | CPU react | CPU spec | CPU comp | GPU react | GPU spec | GPU comp | GPU / bngsim | GPU / best CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exmisa | 16 | 134.8 | 233.8 | 118.6 | 220.0 | 1249.3 | 1487.1 | 1203.2 | 11× | 6.4× |
| erk_activation | 65 | 75.0 | 109.3 | 58.2 | 164.0 | 781.9 | 878.5 | 828.2 | 12× | 5.4× |
| Motivating_example | 354 | 34.8 | 70.5 | 56.8 | 110.6 | 151.3 | 369.2 | 398.7 | 11× | 3.6× |
| metapop_sir_100 | 600 | 103.6 | 135.9 | 85.3 | 139.2 | 375.0 | 377.3 | 581.7 | 6× | 4.2× |
| fceri_ji | 3,680 | 10.4 | 39.8 | 67.9 | 124.7 | 64.6 | 232.3 | 502.9 | 49× | 4.0× |
| egfr_net | 3,749 | 9.2 | 47.7 | 50.9 | 124.6 | 82.9 | 253.5 | 315.9 | 34× | 2.5× |
| multisite_phos | 7,680 | 0.48 | 4.3 | 57.8 | 83.1 | 13.3 | 157.6 | 118.7 | 331× | 1.9× |
| fceri_gamma | 58,276 | 1.87 | 17.9 | 51.7 | 111.4 | — | 105.6 | 257.1 | 138× | 2.3× |

(The generated-code kernel, §4, is far faster than all of these on the four small networks.)

What this shows:

* bngsim's own speed collapses on large rule-derived networks (0.19 M ev/s on FcεRI-γ) because a firing touches
  ~1,100 reactions; the species-centred formulation does not have that cost.
* The compact kernel is the most robust choice for large networks on the GPU, especially from evolved states
  (up to 2.4× the species-centred kernel).
* Memory decides what fits: per walker, FcεRI-γ needs 479 KB (react), 74 KB (spec), 6.8 KB (comp); the reaction-
  centred kernel could not run 16,000 walkers of it, and the species-centred kernel not 256,000.
* Correctness: every GPU kernel reproduced the same kernel on the CPU for 100 % of 256 walkers; the compact kernel
  against bngsim (32–400 replicates): events per replicate within |z| ≤ 1.3, species counts and per-reaction firing
  counts at most 2.6 % beyond |z| = 3 out of up to 4,133 quantities compared.

Earlier versions of this benchmark (`results_net.txt` … `results_net4.txt`) record the reaction-centred kernel alone,
its optimisation, and the first species-centred kernel.

## 3. Why evolved states are slower on the GPU — `diag_bench.py`, `cost_bench.py`

**Diversity is not the cause** (`results_diag.txt`, species-centred kernel, 32,768 walkers): an ensemble of copies of
*one* evolved walker runs as slowly as distinct evolved walkers (fceri_ji 205 vs 202; egfr 202 vs 203 M ev/s), while
the start state runs at 687 and 288. Grouping copies in lockstep groups of 32 or ordering siblings changes nothing for
large networks. The evolved state itself costs more per event.

**Where an event goes** (`results_cost.txt`, compact kernel, µs per step of a lockstep group of 32):

| Model | clock only | + slot choice | + reaction choice | full event | 32 live vs 1 live |
|---|---:|---:|---:|---:|---:|
| fceri_gamma | 0.38 | 1.93 | 6.22 | 23.75 | 4.8× |
| egfr_net | 0.29 | 1.70 | 7.23 | 31.46 | 6.2× |
| multisite_phos | 0.93 | 3.18 | 18.82 | 56.69 | 8.6× |
| Motivating_example | 0.35 | 1.71 | 6.29 | 25.76 | 5.2× |
| metapop_sir_100 | 1.42 | 6.83 | 12.18 | 15.07 | 3.2× |

The firing (updating partners' rates and slot bookkeeping) is most of an event, and a group with 32 live walkers takes
3–9× as long per step as one with a single live walker: divergence and scattered memory traffic, not arithmetic.

## 4. Generated-code kernel vs. general kernels — `cross_bench.py` → `results_cross.txt`

Evolved ensembles, best over 4,000–1,000,000 walkers.

| Model | Reactions | generated | best general kernel | ratio | best CPU |
|---|---:|---:|---|---:|---:|
| exmisa | 16 | 17,772.7 | 2,531.2 (reaction-centred) | 7.0× | 434.2 |
| erk_activation | 65 | 5,396.9 | 908.8 (species-centred) | 5.9× | 254.1 |
| sir_ring_20 | 120 | 2,641.6 | 1,495.8 (compact) | 1.8× | 246.5 |
| sir_ring_40 | 240 | 1,231.8 | 869.5 (compact) | 1.4× | 241.9 |
| Motivating_example | 354 | 1,142.7 | 385.1 (species-centred) | 3.0× | 119.7 |
| metapop_sir_100 | 600 | 158.0 | 601.9 (compact) | 0.26× | 202.8 |

Up to ~350 reactions, keeping the walker in registers wins by 1.4–7×; at 600 it loses (and takes 2 min to compile).

On the CPU the crossover is lower. On seven curated SBML models (package cf4d240, 16 threads, RTX 5070 Ti desktop),
generated ÷ compact is 2.0–6.3 up to 27 reactions but 0.35 on Schoeberl 2002 (216 reactions); on the GPU generated is
still 4.1× faster at 216. Now `sbml.simulate` with no `kind` uses `make_engine(kind="auto")` (generated up to
130 reactions on the CPU, 400 on the GPU), which takes Schoeberl on the CPU from 0.35 to 1.0 of JumpProcesses.

## 5. Functional rate laws — `validation/fn_validate.py` → `results_functions4_gpu.txt`, `_cpu.txt`

All nine checks passed on the GPU: rates equal bngsim's to 2e-16; exact distributions of two one-species chains
(1,000,000 walkers; χ² and mean within |z| ≤ 3.2); species means and variances against 20,000 bngsim runs (|z| ≤ 1.3);
stored observables equal a rebuild after every few events (0 mismatches in 900 comparisons); GPU = CPU for every model
and kernel; weighted-ensemble flux of the Schlögl-with-functions model within 0.7–2.9 % of exact; tables = in-kernel
evaluation exactly; and the new compact kernel = the pre-functions kernel exactly on models without functions
(−8 % to +3 % speed).

Speed, GPU, 64,000 walkers (M ev/s): with lookup tables the generated kernel runs functional models at 17,000–25,000
(no slower than without functions), the compact kernel at 630–1,760; computing every function in the kernel instead
costs the generated kernel 4–14×. fceri_ji_fn (3,680 reactions, 128 functional): compact 290 vs bngsim 1.3.

**Skipping unchanged factors** (compact kernel; RTX 5070 Ti, 64,000 GPU / 16,000 CPU walkers, evolved states): a reaction that leaves
every rate-read observable unchanged no longer re-evaluates the functional factors. Same walkers on every model
(netobs = stock bit for bit). two larger functional models 1.63× GPU / 4.17× CPU and 1.42× / 3.36×, fceri_ji_fn CPU 1.43×
(GPU 1.00×); the five small functional models 1.00–1.13× on the CPU (best of 9), 0.97–1.00× on the GPU; models without
functions unchanged (0.98–1.01×).

## 6. Weighted ensemble — `validation/we_validate.py`, `benchmarks/we_bench.py`

**Against exact answers** (`results_we_validate_gpu.txt`):

* Schlögl model, flux from X = 82 into X ≥ 400 (mean first-passage time 50,290 time units, ~3e7 events per
  transition by brute force), 16 independent runs × 300 iterations per engine: generated +2.6 % (z +0.7), compact
  +3.1 % (z +0.6), species-centred +1.2 % (z +0.4).
* Birth–death tail probabilities P(A ≥ a) at T = 5 down to 3e-13, 32 runs per engine: within |z| ≤ 1.5 for generated
  and compact at all levels. The species-centred engine reads low at the two rarest levels (−28 %, z −1.4 at 1e-8;
  −81 %, z −8.4 at 3e-13); see docs/KNOWN_ISSUES.md for the follow-up (plain Monte Carlo with that engine matches
  the Poisson distribution, so this is most likely the run-to-run spread of a 1e-13 estimate, not a kernel error).

**Where an iteration goes** (`results_we_bench_gpu.txt`, 300 bins × 100 walkers = 30,000 walkers, ~5,000 events per
walker per segment):

| Model | Engine chosen | ms per iteration | kernel share | whole loop, M ev/s |
|---|---|---:|---:|---:|
| exmisa | generated | 38.5 | 62 % (resampling 12.5 ms) | 9,443 |
| erk_activation | generated | 4,209 | 99 % | 5,211 |
| Motivating_example | generated | 130 | 89 % | 1,033 |
| fceri_ji | compact | 1,073 | 96 % | 461 |
| egfr_net | species-centred | 909 | 95 % | 232 |
| fceri_gamma | compact | 2,639 | 98 % | 244 |

The same loop on 16 CPU threads: 404 (exmisa) to 114 (fceri_gamma) M ev/s.

## 7. Rule-level kernel (prototype) — `rule_bench.py`, `rule_cost.py`, `rule_gpu.py`

Three models from Gupta & Mendes (2018) as rules: FcεRI (22 rules), EGFR (39), BCR (59), at several molecule amounts.

* As first ported (`results_rule.txt`) it was slower than the compact kernel on the GPU (0.14–0.71×) and about even on
  the CPU (0.51–1.01×).
* Profiling (`results_rule_cost.txt`): recomputing every rule's rate each event and scanning every slot to choose a
  species dominated; generating the rate code per model gave up to 4.3× on the GPU.
* Step by step (`results_rule_gpu.txt`, `results_rule_gpu2.txt`), GPU, 64,000 walkers:

| Case | as ported | best step | which | compact kernel | best / compact |
|---|---:|---:|---|---:|---:|
| FcεRI ×1 | 130.9 | 760.5 | H: sorted slots, all arrays transposed | 230.8 | 3.3× |
| FcεRI ×10 | (not in the first ladder) | 363.9 | J: sums transposed | 169.5 | 2.1× |
| FcεRI ×100 | 68.7 | 241.7 | J | 193.5 | 1.25× |
| EGFR ×0.01 | 103.7 | 778.4 | H | 504.1 | 1.5× |
| EGFR ×1 | 77.3 | 290.8 | G: bitmap | 109.1 | 2.7× |
| BCR ×0.1 | 57.6 | 854.0 | I: bitmap, transposed | 382.8 | 2.2× |

Every variant in a group gave identical walkers; GPU = CPU throughout. The engine defaults were then set to the
fastest variants; the confirming run (`windows\run.bat benchmarks\rule_bench.py`, formerly `run_rule_final.bat`) has not
been recorded yet. §10 times the default variants with the current version of the kernel (which adds the slot-table hand-over
of §11): within ±6 % of the best steps above.

## 8. Unsigned array indices — `index_bench.py` → `results_index.txt`, `results_index2.txt`

Numba adds a negative-index check to every array access it cannot prove non-negative. Casting every index in the
compact kernel to unsigned (`kernel_variant.py`) gave identical results and: CPU +10 % to +33 %; GPU +0 % to +26 %
(largest on metapop_sir_100 and exmisa). Now the default on the CPU (`CpuEngine5(..., unsigned=True)`); an option on
the GPU (§12).

## 9. What sets the length of a GPU launch — `fast_bench.py` → `results_fast.txt`

A launch of walkers with event counts E_i takes about `a · max(E_i) + b · Σ E_i` (measured/model within 0.87–1.18):
a single walker's chain of events runs at 0.26 µs per event (generated kernel, Schlögl) however idle the GPU is, so
the walker with the most events sets a floor. With 1 % of walkers firing 16× faster, grouping them adjacently kept the
launch at 15.8 ms vs 35.9 ms scattered. For weighted-ensemble-shaped ensembles (walkers spread over the Schlögl chain),
the GPU beat 16 CPU threads by 1.3× at 768 walkers, 10× at 6,400 and 26× at 32,000.

## 10. NFsim, bngsim and our kernels on the same models — `benchmarks/tools_bench.py` → `results_tools.txt`

The three large models of Gupta & Mendes (2018) at several molecule amounts, and the T-cell receptor model (Chylek et
al. 2014), whose network cannot be generated. NFsim 1.14.3 (as BioNetGen 0.8.7 ships it) is network-free: every
molecule is an object and rules are matched as the simulation runs. bngsim and our compact kernel run the network
BioNetGen generated. The rule-level kernel computes rates from rule pattern sums but still needs the network, because
its product dictionary is filled from it.

**Protocol.** An ensemble is evolved with our kernel for 200 segments of about 5,000 events per walker; call the
simulated time this takes t_pre. bngsim and NFsim run their own trajectories to t_pre (not timed) and are then timed
over the next 200 segment lengths (1.1–1.5 million events). Our kernels are timed over one segment from the evolved
ensemble (best of 3). Start-up is not timed for any tool (reading the model, building NFsim's molecules, compiling our
kernels). *Check:* the number of events in the window agrees between the three tools within 0.6 % in every case, so all
three are simulating the same process from the same state.

One core (one process or one thread), µs per event:

| Model | molecules | species / reactions | NFsim | bngsim | ours, compact | ours, rule-level | NFsim / ours | bngsim / ours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FcεRI ×1 | 6,828 | 3,744 / 58,276 | 4.19 | 2.50 | 0.077 | 0.071 | 59× | 35× |
| FcεRI ×10 | 68,280 | 3,744 / 58,276 | 4.93 | 1.98 | 0.066 | 0.067 | 74× | 30× |
| FcεRI ×100 | 682,800 | 3,744 / 58,276 | 7.28 | 2.76 | 0.062 | 0.067 | 118× | 45× |
| EGFR ×0.01 | 18,120 | 356 / 3,749 | 1.25 | 0.43 | 0.054 | 0.054 | 23× | 8× |
| EGFR ×1 | 1,812,000 | 356 / 3,749 | 9.67 | 0.77 | 0.083 | 0.068 | 142× | 11× |
| BCR ×0.1 | 180,000 | 1,122 / 24,388 | 5.59 | 2.58 | 0.067 | 0.061 | 92× | 42× |
| T-cell receptor | 67,042 | not generable | 4.25 | — | — | — | — | — |

("ours" in the ratio columns is the faster of our two kernels.)

Whole machine, M ev/s. NFsim and bngsim run one process per hardware thread (16), and NFsim as many as memory allows.
Our CPU figures use 16 threads and 16,000 walkers; our GPU figures use 64,000 walkers.

| Model | NFsim | bngsim | compact, CPU | rule-level, CPU | compact, GPU | rule-level, GPU |
|---|---:|---:|---:|---:|---:|---:|
| FcεRI ×1 | 1.76 | 1.57 | 103.8 | 139.0 | 218.5 | 764.2 |
| FcεRI ×10 | 1.21 | 1.83 | 125.5 | 137.8 | 165.7 | 384.8 |
| FcεRI ×100 | 0.83 | 1.39 | 134.3 | 138.8 | 195.8 | 229.4 |
| EGFR ×0.01 | 4.99 | 15.40 | 141.7 | 158.2 | 498.8 | 776.8 |
| EGFR ×1 | 0.58 (8 processes) | 8.65 | 96.9 | 133.8 | 105.5 | 275.1 |
| BCR ×0.1 | 1.49 | 2.80 | 111.0 | 137.5 | 385.2 | 860.8 |
| T-cell receptor | 1.36 | — | — | — | — | — |

What it shows:

* **At these sizes, network-based simulation is faster than network-free, even on one core.** bngsim is 1.7–12.6×
  faster per event than NFsim, and one thread of our kernels is a further 8–45× faster than bngsim (23–142× NFsim).
  NFsim's time per event grows with the number of molecules (FcεRI 4.19 → 7.28 µs from ×1 to ×100; EGFR
  1.25 → 9.67 µs from ×0.01 to ×1). bngsim's and ours stay roughly flat.
* **NFsim is limited by memory on the whole machine.** It needs about 1.3 KB per molecule (about 2.2 GB per process at
  EGFR ×1), so only 8 processes fit there.
* **Whole machine.** The rule-level kernel on the GPU runs 229–861 M ev/s. That is 156–578× NFsim and 32–487× bngsim,
  each run on all 16 threads.
* **bngsim's built-in copy of NFsim** (`NfsimSession`) is 1.75–2.65× slower per event than NFsim's own program; the
  table uses the own program.
* **One protocol difference.** NFsim was run with its command-line default, which does not block binding within one
  complex (BioNetGen's meaning of "+" does). A side test from the initial state with blocking switched on changed its
  time per event by −11 % to +13 %, which does not change the comparison.
* **The T-cell receptor model is where the network-based kernels stop.** Its network cannot be generated, so only
  NFsim can run it (4.25 µs per event; 1.36 M ev/s on 16 processes).
* **The rule-level figures come from the current `rule_kernel.py`**, which adds the slot-table hand-over (§11) to the
  version measured in §7. Its GPU rates with the default variants are within ±6 % of the best steps in §7.

## 11. Weighted ensemble with the rule-level engine — `benchmarks/we_rule_bench.py` → `results_we_rule.txt`

The loop of §6 with the rule-level kernel as an engine (`"rule"` or `"rule+bitmap"`; the loop's probe chooses at
iteration 3), against the compact engine. Ensemble sizes are those of a WEBNG run (100 walkers per bin, 10 to 300 bins).
The bins are a hash of the walker's state, so every bin fills whatever the model; the loop's costs do not depend on
what the bins mean. Walkers start from one evolved state. Two segment lengths: about 5,000 and about 500 events per
walker.

Whole loop, M ev/s, 30,000 walkers:

| Model | events per segment | GPU rule-level | GPU compact | CPU rule-level | CPU compact | best GPU / best CPU | kernel share, GPU rule-level |
|---|---:|---:|---:|---:|---:|---:|---:|
| FcεRI ×1 | 5,000 | 631.5 | 236.0 | 140.8 | 110.7 | 4.48× | 88 % |
| FcεRI ×1 | 500 | 219.3 | 152.4 | 121.3 | 91.7 | 1.81× | 54 % |
| FcεRI ×100 | 5,000 | 263.3 | 171.2 | 143.1 | 128.7 | 1.84× | 88 % |
| FcεRI ×100 | 500 | 131.4 | 74.7 | 93.5 | 63.9 | 1.41× | 41 % |
| EGFR ×1 | 5,000 | 231.2 | 100.4 | 123.1 | 92.9 | 1.88× | 82 % |
| EGFR ×1 | 500 | 88.3 | 60.1 | 86.4 | 62.1 | 1.02× | 32 % |
| BCR ×0.1 | 5,000 | 745.2 | 404.2 | 136.5 | 117.2 | 5.46× | 88 % |
| BCR ×0.1 | 500 | 333.6 | 238.1 | 115.8 | 99.9 | 2.88× | 42 % |

What it shows:

* **The rule-level engine is the faster engine in the whole loop.** At 30,000 walkers on the GPU it runs 1.4–2.7× the
  compact engine. On the CPU it is at least as fast as compact in every configuration. The exception is FcεRI ×100 on
  the GPU with 1,000–3,000 walkers and 5,000-event segments, where compact is faster.
* **The GPU needs walkers.** At 1,000 walkers the CPU wins everywhere (best GPU / best CPU 0.30–0.99×); the break-even
  is around 3,000.
* **With short segments the loop, not the kernel, sets the pace.** At about 500 events per walker and 30,000 walkers the
  kernel is 32–54 % of a GPU iteration. Most of the rest is the hand-over between the loop and the kernel. On EGFR ×1 the
  hand-over takes 101.6 ms against 59.9 ms for the kernel.
* The compact engine was rebuilt for more slots during some timed FcεRI ×100 iterations; see docs/KNOWN_ISSUES.md #10.

**Correctness.** `validation/we_rule_validate.py` compares the weighted mean of several observables at every iteration
with plain simulation (FcεRI ×1, EGFR ×0.01; engines `rule`, `rule+bitmap`, `compact`). Its first recorded run flagged
one comparison and was followed up; see docs/KNOWN_ISSUES.md #9. GPU = CPU for both rule-level engines, walker for
walker, in every memory layout and through the loop: checked on Numba's simulator when the code was brought into the
package. The loop orders walkers differently on the two devices, so that comparison is made with `sort=False`.

## 12. Options of the compact kernel — `benchmarks/compact_variants_bench.py` → `results_compact_variants.txt`, `results_compact_variants2.txt`

Three options, measured from evolved ensembles with the same seeds (best of 3; GPU 64,000 walkers, CPU 16 threads and
16,000 walkers; about 5,000 events per walker per segment). Each is a keyword argument of `GpuEngine5` / `CpuEngine5`
(and of `make_engine` and `WeightedEnsemble(engine_options=...)`):

* `layout` (GPU): which per-walker arrays are stored item-major, (item, walker), so that neighbouring threads read
  neighbouring addresses when they read the same position: `"sums"` (block sums), `"scan"` (sums and presence bitmap),
  `"slots"` (sums and slot table), `"core"` (everything except the three arrays of functional rate laws), `"all"`.
  Identical walkers.
* `unsigned`: unsigned array indices (§8). Identical walkers.
* `sort`: at each hand-over, a walker's slots in order of copy number, so the scan of the block sums stops early.
  Different trajectories, same distribution: against the unsorted kernel the final mean of every species with a mean
  of at least 1 agreed (largest |z| 0.6–2.9 over up to 246 species per model) and so did the number of events
  (|z| ≤ 0.9).

Every layout and both index types gave exactly the walkers of the kernel as it was, and every GPU variant exactly the
walkers of the same variant on the CPU, on all 10 model states. (The two recorded runs used a scratch copy of these
options, `compact_variants.py` in the development repository, which rewrites the kernel the same way as the package now does.)

GPU, speed-up against the kernel as it was (signed indices, walker-major arrays):

| Model | species present / slots | u | scan | core | sort+u+scan | sort+u+core | best |
|---|---|---:|---:|---:|---:|---:|---|
| BCR ×0.1 (20 segments) | 14 / 64 | 1.02 | 1.15 | 2.08 | 1.20 | — | core 2.08 |
| EGFR ×1 (20 segments) | 24 / 96 | 1.02 | 1.10 | 1.82 | 1.15 | — | core 1.82 |
| fceri_ji | 25 / 96 | 1.02 | 0.99 | 1.12 | 1.08 | — | sort+u+slots 1.13 |
| fceri_ji_fn (functional) | 25 / 96 | 1.03 | 1.01 | 1.09 | 1.07 | 1.15 | sort+u+core 1.15 |
| FcεRI ×1 (200 segments) | 33 / 128 | — | — | 1.77 | 1.19 | 1.58 | core 1.77 |
| fceri_gamma | 34 / 128 | 1.00 | 0.95 | 1.73 | 1.19 | — | core 1.73 |
| egfr_net | 61 / 208 | 1.04 | 0.92 | 1.09 | 1.22 | 1.32 | sort+u+core 1.32 |
| multisite_phos | 110 / 352 | 1.02 | 1.06 | 0.94 | 1.09 | 0.98 | sort+u+scan 1.09 |
| FcεRI ×100 (200 segments) | 205 / 640 | — | — | 1.02 | 1.18 | 1.07 | sort+u+scan 1.18 |
| EGFR ×1 (200 segments) | 286 / 368 | — | — | 0.90 | 1.14 | 0.98 | sort+u+scan 1.14 |

("core" is "all" for models without functional rates; for fceri_ji_fn "all" gave 0.87. Where a model is in both runs
the second run's figure is shown; models measured twice agreed within about 4 %. "—": not measured.)

What it shows:

* **Few species present (up to ~35): `core` gives 1.09–2.08×.** Sorting on top of it can cost speed (FcεRI ×1: 1.77×
  without, 1.58× with), probably because it breaks the alignment of slots between neighbouring walkers that the
  item-major layout relies on.
* **Many species present (100–290): `core` gives 0.90–1.02×; `sort` with `scan` and `u` gives 1.09–1.18×,** the best
  on all three such models.
* **In between** (egfr_net, 61 present): `sort+u+core`, 1.32×.
* **Functional rate laws:** item-major arrays of the function groups cost speed (fceri_ji_fn: `all` 0.87×, `core`
  1.09×).
* **Unsigned indices** give 1.00–1.04× on the GPU, but 1.07–1.39× on the CPU, which is why they are the CPU's default.
  Sorting on the CPU: 0.96–1.01×.
* **Cost of sorting** (host, all threads, 64,000 walkers): 7–29 ms with up to 110 species present, 52–63 ms with
  200–290; about 1–3 % of a 5,000-event segment, more with shorter segments.

These are guidance, not defaults: one GPU, ten model states, and a middle band resting on one model. The engines'
defaults are unchanged except unsigned indices on the CPU.

## 13. Scheduling walkers on the GPU: sort order and lane refill — `refill_bench.py` → `results_refill.txt`, `results_refill2.txt`

A launch runs one thread per walker, and the GPU executes threads in lockstep groups of 32, so a group takes as long
as its busiest walker (§9). Two ways to schedule around that were measured with the compact kernel, on ten
ensembles from even to very uneven (64,000 walkers each):

* **sort order**: the walkers themselves placed in order of expected events (a separate segment's event counts, as a
  parent's count would be), fewest first (`asc`, what the weighted-ensemble loop did) or most first (`desc`);
* **lane refill**: a fixed set of persistent threads (as many as the GPU holds at once, 46,080 here) working through
  the walkers, each thread taking the next walker from a shared counter when its walker has finished the segment.
  Each walker's computation is unchanged, so refill gives exactly the walkers of the kernel as it is (checked on every
  ensemble, for every form and order).

The scripts (`refill_kernel.py`, `refill_bench.py`) are in the development repository, not in this repository.

Speed-up against one thread per walker, walkers unsorted (`results_refill2.txt`):

| Ensemble | busiest / mean events | sorted asc | sorted desc | refill | refill, sorted desc |
|---|---:|---:|---:|---:|---:|
| Four evolved networks (fceri_ji, egfr_net, fceri_gamma, multisite_phos) | 1.1–1.4 | 1.00–1.01 | 1.00–1.01 | 1.01–1.02 | 1.01–1.03 |
| Schlögl, 64 of 64,000 walkers 17× faster, scattered | 18.6 | 0.80 | 0.98 | 1.02 | 0.96 |
| Schlögl, 640 faster | 18.3 | 1.88 | **2.22** | 1.59 | 2.23 |
| Schlögl, 6,400 faster | 8.4 | 1.93 | **2.71** | 1.04 | 2.50 |
| Schlögl, walkers spread over X = 85–395 (as weighted-ensemble bins fill) | 3.7 | 1.27 | 1.34 | 1.06 | 1.40 |
| A real WEBNG ensemble (ExMISA, iteration 40) | 1.5 | 1.19 | 1.19 | 1.01 | 1.21 |
| EGFR ×1, half the walkers early (24 species present), half late (287) | 1.2 | 0.90 | 0.96 | 1.05 | 0.97 |

What it shows:

* **Most-first is as fast as fewest-first or faster on all ten ensembles** (up to 1.40×: 2.71 against 1.93). With
  more walkers than the GPU holds at once, fewest-first leaves the busiest walkers for the last round of threads,
  where they run on alone; with 64 fast walkers that made sorting a 20 % loss, and most-first removes it.
* **Sorting is not free.** Where walkers differ in their cost per event rather than in their number of events (the
  EGFR mix), sorting by event count cost 4–10 %. Hence `WeightedEnsemble(sort=...)` is an option: `True`/`"asc"`
  (the default, unchanged), `"desc"`, or `False`.
* **Lane refill adds little.** Alone, 1.01–1.06× except one ensemble (1.59×, where sorting gives 2.22×); on top of a
  most-first sort, −8 % to +5 %, within run-to-run variation (3–12 % between the two runs). It is not in the package.
* From the first run (`results_refill.txt`): rewriting the event loop so that a lane that finishes loads its next
  walker without leaving the loop ("flat") was never faster than simply calling the event loop again ("call"); and
  taking walkers longest-first through a list of positions, without moving them, cost 5–27 % on eight of the ten
  ensembles (neighbouring lanes then read walkers far apart in memory). Sorting has to move the walkers themselves.
* **What sorting buys is homogeneous lockstep groups, not busy lanes**: refill keeps every lane busy, but a group of
  dissimilar walkers is still slow; sorting makes the groups alike.

## 14. A group of lanes per walker — `coop_bench.py` → `results_coop.txt`

The compact kernel rewritten so that a group of GS lanes (1, 2, 4, 8, 16 or 32) works on one walker. The group
shares the parts of an event that grow with the number of species present: choosing the block, slot and partner,
updating partners after an event, and summing a new species' partners. One lane does the short fixed parts and
shares its results through shared memory. Every group size gave exactly the walkers of the kernel as it is, on all
seven networks. The scripts (`coop_kernel.py`, `coop_bench.py`) are in the development repository, not in this repository.

GPU, 64,000 walkers, speed-up against one thread per walker:

| Network | species present | GS 1 | GS 2 | GS 4 | GS 8 | GS 16 | GS 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| fceri_ji | 25 | 0.65 | 0.36 | 0.53 | 0.35 | 0.26 | 0.12 |
| fceri_gamma | 34 | 0.75 | 0.42 | 0.85 | 0.51 | 0.41 | 0.21 |
| egfr_net | 61 | 0.48 | 0.24 | 0.25 | 0.18 | 0.20 | 0.18 |
| multisite_phos | 110 | 0.78 | 1.07 | 0.92 | 0.58 | 0.51 | 0.31 |
| metapop_sir_100 | 200 | 0.76 | 0.64 | 0.47 | 0.25 | 0.20 | 0.10 |
| FcεRI ×100 (200 segments) | 205 | 0.79 | 0.49 | 0.59 | 0.66 | 0.53 | 0.26 |
| EGFR ×1 (200 segments) | 286 | 0.60 | 0.40 | 0.42 | 0.31 | 0.34 | 0.34 |

What it shows:

* **The restructuring alone costs 21–52 %** (GS 1: the same code with one lane, paying for barriers, shared-memory
  exchanges and atomic updates of the block sums).
* **Sharing the work recovers at most about 1.4× of that** (multisite_phos: 0.78 → 1.07), usually less, and larger
  groups lose more: fewer walkers are in flight, and those walkers are what hides memory latency today.
* An event is a chain of dependent memory reads (about 5 µs for a walker alone, §3, `results_cost.txt`); splitting
  the scans across lanes shortens the work but not the chain. With §13, the conclusion for this GPU is that throughput
  comes from many similar walkers in flight, not from making one walker faster. Not adopted.

## 15. Count bands (rejection with rate bounds): how much update work they could skip — `rssa_check.py` → `results_rssa_check.txt`

In a rejection-based SSA (RSSA), each species has a band around its count, and reaction rates are bounded from the
band edges. A reaction is drawn from the bounds and accepted with probability true rate ÷ bound, which is exact by
thinning. While a changed species stays inside its band, the bounds that depend on it stay valid, so the partner
updates it would cause (phase 2 of an event, §3) can be skipped. Integer counts limit this: a species at count 1 or 2
cannot have a band in relative terms. Before building it, the partner-update work was attributed to the copy number
of the species that caused it. These are operation counts on the CPU (`results_rssa_check.txt`; an independent
count with an instrumented kernel agreed):

| Evolved ensemble | species present | partner updates per event | share of that work from species at count ≥ 10 | share a band of ±10 % / ±20 % could skip |
|---|---:|---:|---:|---:|
| EGFR ×1 (rule-derived, 200 segments) | 290 | 6.4 | 98 % | 94–96 % / 96–98 % |
| egfr_net | 61 | 4.6 | 69 % | 54–60 % / 62–67 % |
| FcεRI ×100 (rule-derived, 200 segments) | 201 | 1.1 | 72 % | 49–56 % / 62–69 % |
| fceri_gamma | 32 | 1.3 | 4 % | 3–4 % / 4 % |

(The ranges assume a species leaves its band once every w changes, steady drift, or once every w², wandering, for a
band half-width of w molecules. Rejections are not counted.)

What it shows:

* **High copy numbers make bands work.** On EGFR ×1, 72 % of count changes are to species above 1,000 copies, and
  almost all partner-update work could be skipped. On fceri_gamma, most changes are to species at counts 0–2, and
  almost nothing could be.
* **Not pursued.** The work bands skip is one part of an event: count changes, slot bookkeeping and choosing the
  reaction remain, and rejection adds re-selections (with ±10 % bands a two-reactant reaction is accepted at least
  (0.9/1.1)² ≈ 67 % of the time). The share of event *time* spent on partner updates was not measured (`cost_bench`
  times the update phases together: 65–77 % of an event on egfr_net and fceri_gamma). The case where
  bands help most, EGFR at full amounts, is the one where the rule-level kernel is already 2.5× faster than the
  compact kernel (§10, §11).

## 16. The whole loop against WESTPA — `benchmarks/westpa_compare/` → `results_westpa_compare.txt`

WESTPA 2022.16 driving bngsim the way WEBNG drives libRoadRunner (one simulator per worker process; for each segment
the parent's final state is put into the simulator; WEBNG's restart plugin), or driving bngsim's built-in NFsim (the
only way to resume a network-free walker: one in-memory snapshot per walker, restored and saved for every segment),
against this repository's loop on the same case: same starting state, same segment length, 100 walkers per bin,
artificial bins that always fill (a hash of the state). All runs in this section: a Linux sandbox on the RTX 5060
machine limited to **2 CPU cores**, Python 3.10, bngsim 0.16.0, Numba 0.68. Whole loop, million events per second,
steady iterations (full ensemble, first iteration left out):

| Model | events per segment | walkers | WESTPA + bngsim (2 processes) | ours, rule-level (2 threads) | ours, compact (2 threads) | best of ours / WESTPA |
|---|---:|---:|---:|---:|---:|---:|
| FcεRI ×1 | ~5,000 | 1,000 | 0.399 | 26.1 | 24.5 | 65× |
| FcεRI ×1 | ~500 | 1,000 | 0.165 | 25.3 | 24.4 | 153× |
| FcεRI ×1 | ~500 | 10,000 | 0.160 | 26.1 | 23.1 | 163× |
| FcεRI ×100 | ~5,000 | 1,000 | 0.360 | 29.9 | 31.1 | 86× |
| FcεRI ×100 | ~500 | 1,000 | 0.159 | 25.4 | 25.3 | 160× |
| EGFR ×1 | ~5,000 | 1,000 | 1.481 | 26.8 | 22.8 | 18× |
| EGFR ×1 | ~5,000 | 10,000 | 0.977 | 28.2 | 23.2 | 29× |
| EGFR ×1 | ~500 | 1,000 | 0.520 | 24.0 | 21.1 | 46× |
| EGFR ×1 | ~500 | 10,000 | 0.351 | 23.3 | 20.1 | 66× |
| BCR ×0.1 | ~5,000 | 1,000 | 0.345 (0.46 once steady) | 32.6 | 28.1 | 71–94× |
| BCR ×0.1 | ~500 | 1,000 | 0.260 | 31.6 | 29.7 | 122× |
| gene switch | ~2,000 | 1,000 | 2.64 | generated: 130.3 | | 49× |
| gene switch | ~2,000 | 10,000 | 1.84 | generated: 126.3 | | 69× |
| gene switch | ~4,000 | 28,200 (ours 30,000) | 3.13 | generated: 132.6 | | 42× |

WESTPA + NFsim on FcεRI ×1 (one process; 300 walkers): 0.141 M ev/s at ~6,400 events per segment, 0.054 at ~630,
about 190× and 470× slower than our loop. With 1,000 walkers it fell from 0.071 to 0.045 M ev/s over iterations 2–6.
On the whole machine our loop is faster again (§11: 88–745 M ev/s with the best GPU engine at 30,000 walkers).

What it shows:

* **WESTPA's cost is per segment and per walker, not per event.** bngsim alone takes 1.2–10.9 µs per event on the
  rule-derived networks, and about twice as long per event with ~500-event segments as with ~5,000 (FcεRI ×1: 10.5
  against 4.8 µs). From the two segment lengths, each segment carries a fixed cost of about 0.4 ms (EGFR ×1, BCR ×0.1)
  to 3.8 ms (FcεRI ×1 and ×100) before its first event (a fit to the two points, not a measurement). Outside the
  simulator, WESTPA's own work (moving states between processes, resampling, storing segments in west.h5) is 0.39–1.05
  ms per walker per iteration. On the gene switch that is most of the iteration: the simulator needs 0.11–0.15 µs per
  event, about 0.3 ms per segment.
* **NFsim's snapshots cost more than its simulation.** Per iteration at 1,000 walkers (iteration 6): restore 4.8 s,
  simulate 3.9 s, save 5.1 s, with restore and save growing over the run; memory 2.36 GB. The snapshots live in one
  process, so the run cannot use a second core or be continued after the process ends.
* **Same answers.** FcεRI ×1 (one WESTPA run, three of ours, 10,000 walkers): the six most abundant species agree
  within our run-to-run spread at every iteration. Gene switch, the same single-run check: WESTPA's run and the mean of
  five of ours differ on A by 0.10–0.14 from iteration 2 on, more than our runs' spread (0.01–0.04), on opposite sides
  of plain simulation (240,000 trajectories, §17: WESTPA +0.06 to +0.10, ours −0.03 to −0.07). This was repeated with
  many runs at 1,000 walkers (10 bins): 8 WESTPA runs, 32 of ours, and 30,000 plain bngsim trajectories (weighted mean
  ± standard error at the end of each iteration):

| iteration | A: WESTPA | A: ours | A: plain (30,000) | A: plain (240,000, §17) | switched gene (GeneB_10): WESTPA | ours | plain (30,000) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.020 ± 0.068 | 4.079 ± 0.041 | 4.059 ± 0.013 | 4.064 ± 0.005 | 0.0037 ± 0.0018 | 0.0060 ± 0.0011 | 0.0052 ± 0.0004 |
| 2 | 4.127 ± 0.032 | 4.088 ± 0.019 | 4.165 ± 0.014 | 4.128 ± 0.005 | 0.0082 ± 0.0022 | 0.0103 ± 0.0011 | 0.0098 ± 0.0006 |
| 3 | 4.178 ± 0.055 | 4.169 ± 0.018 | 4.208 ± 0.015 | 4.188 ± 0.005 | 0.0113 ± 0.0020 | 0.0143 ± 0.0012 | 0.0143 ± 0.0007 |
| 4 | 4.208 ± 0.035 | 4.216 ± 0.017 | 4.276 ± 0.016 | 4.243 ± 0.006 | 0.0152 ± 0.0014 | 0.0181 ± 0.0012 | 0.0191 ± 0.0008 |
| 5 | 4.297 ± 0.022 | 4.298 ± 0.023 | 4.291 ± 0.017 | 4.301 ± 0.006 | 0.0200 ± 0.0019 | 0.0224 ± 0.0012 | 0.0232 ± 0.0009 |
| 6 | 4.356 ± 0.035 | 4.348 ± 0.026 | 4.354 ± 0.018 | 4.362 ± 0.006 | 0.0235 ± 0.0023 | 0.0272 ± 0.0012 | 0.0269 ± 0.0009 |

  WESTPA and ours agree everywhere (|z| ≤ 1.6). Against the 30,000-trajectory reference, ours reads low on A at
  iteration 2 (z −3.3), but that reference is itself 2.6 standard errors above the 240,000-trajectory one there;
  against the larger reference ours stays within |z| ≤ 2.0 on A and WESTPA within 1.0. On the switched gene (not in the
  larger reference) ours is within 0.7 of plain at every iteration; WESTPA is below at all six, by 0.7–2.4 standard
  errors, but the iterations share the same 8 runs, so these are not six independent deviations. The 10,000-walker
  case was not repeated with many runs (docs/KNOWN_ISSUES.md #18). (The script for this repeat is not in the
  development repository; the single-run check is `wecmp_check.py`.)

## 17. Adaptive Voronoi bins (WEBNG's setup) — `benchmarks/westpa_compare/voronoi_*.py` → `results_voronoi.txt`, `results_voronoi_replay.txt`

WEBNG's gene-switch run: progress coordinate (Atot, Btot), WESTPA's adaptive Voronoi plugin (one new centre per
iteration, the walker farthest from every centre, up to 300 centres), WEBNG's Euclidean distance, 100 walkers per bin,
tau = 100, from the model's initial state (4, 18). `weighted_ensemble.AdaptiveVoronoiBins` does the same in this
repository's loop.

* **Exactly WESTPA's bins.** 16 WESTPA runs with the plugin (30 iterations, 40,400–43,000 walkers each) were replayed
  through `AdaptiveVoronoiBins`, given WESTPA's walkers in WESTPA's order: identical centres at every iteration and
  the same bin for every walker (`results_voronoi_replay.txt`). `tests/test_weighted_ensemble.py` repeats the check
  against WESTPA's own bin mapper when WESTPA is installed. In our own loop, walkers tied for the largest distance may
  come in a different order, so a different but equally distant walker can become the centre; no distribution changes.
  Only `center_freq = 1` (WEBNG's setting) was checked.
* **Same distribution as plain simulation.** 96 runs of 30 iterations on the GPU against 240,000 plain bngsim
  trajectories: weighted means of A and B and the tail probabilities P(A ≥ a), P(B ≥ b) for a, b = 10, 15, …, 40 at
  iterations 5, 10, 20 and 30. Of the 46 comparisons where plain simulation saw at least 30 trajectories, the root mean
  square z is 1.14, the largest |z| 2.7 (mean B at iteration 5; P(B ≥ 10) there, z 2.5), none beyond 3. Below about
  1e-4 the two agree where plain simulation has a few trajectories (P(A ≥ 35) at iteration 30: plain 4.6e-5 from 11,
  ours 4.5e-5 ± 1.2e-5), but plain simulation is too sparse there to test.
* **Time per iteration** as the ensemble grows to 300 centres (one run of 330 iterations; about 23,000 walkers once
  all 300 centres are placed). Iterations 300–330:

| | GPU (RTX 5060) | CPU (16 threads) |
|---|---:|---:|
| ms per iteration | 26.5–29.6 | 250.7–272.4 |
| kernel, ms | 8.4–10.2 | 231.7–253.9 |
| resampling (with the new centre), ms | 13.4–13.9 | 14.4–15.1 |
| progress coordinate and bins, ms | 2.7–3.0 | 2.5–3.0 |
| whole loop, M ev/s | 4,222–4,648 | 469–501 |

  On the GPU the kernel is a third of an iteration and resampling on the host half of it (docs/KNOWN_ISSUES.md #11).
  Finding a new centre took at most 2.5 ms (290 centres). The first iteration (4.5 s) is compilation.

## 18. The same kernels on Apple Metal — `benchmarks/bench_metal.py` → `results/archive_m5pro/bench_metal.txt`

A different machine and a different GPU backend: macOS 27, Apple M5 Pro (16 GPU cores, Metal 4), 16 CPU
threads, Python 3.14.6, numba 0.68, numpy 2.4.6. The kernels are the same ones — the Metal backend transpiles
the kernels' Python sources to MSL rather than compiling them with Numba (`ezgillespz/_py2msl.py`), so these
numbers measure the same algorithms on Metal, not a different implementation.

Walkers per segment and events per walker are given per row group in the file; "identical" is the share of
walkers that ended with the same counts *and* the same number of events as on the CPU. It is below 100 % for one
reason: MSL has no double precision on Apple silicon, so the last increment of the segment clock is computed in
float32 and a walker whose segment boundary falls inside that ~1e-6 relative window ends one event away
(docs/KNOWN_ISSUES.md §19). Reaction choice — all the exactness that matters — is integer arithmetic and is
identical.

32,768 walkers per segment, ~2,000 events each (`benchmarks/bench_metal.py --walkers 32768`):

| Network | Reactions | Best kernel | CPU, 16 threads | Metal GPU | Speed-up | identical walkers |
|---|---:|---|---:|---:|---:|---:|
| ExMISA gene switch | 16 | generated | 587 | 3,127 | 5.3× | 99.80 % |
| ERK activation | 65 | generated | 294 | 1,612 | 5.5× | 99.82 % |
| Motivating example | 354 | species-centred | 88 | 391 | 4.4× | 99.87 % |
| Birth–death | 2 | species-centred | 390 | 3,089 | 7.9× | 99.79 % |
| FcεRI (ji) | 3,680 | species-centred | 122 | 768 | 6.3× | 99.80 % |
| EGFR | 3,749 | species-centred | 125 | 723 | 5.8× | 99.87 % |
| Multisite phosphorylation | 7,680 | species-centred | 85 | 231 | 2.7× | 99.84 % |
| FcεRI (γ) | 58,276 | species-centred | 88 | 207 | 2.4× | 99.71 % |

"Best kernel" is the fastest of the three on this machine, at this size. As on the RTX 5060, throughput rises with
walker count and falls away again below ~4,000 walkers (at 2,048 the same rows give 0.8–1.5×, because the GPU is no
longer full). Two differences from the 5060 tables:

* The reaction-centred kernel (bngsim's dependency graph and sum tree, ported by the same backend) runs at
  2.3–3.5× the CPU, and the rule-level prototype also runs. Both are exact: identical events and states.
* Accuracy: 99.976–100 % of walkers are identical walker for walker at ~8,000 events per segment, totals within
  1.4e-7. That is with the segment clock accumulated as a fixed-point 64-bit integer rather than in float32 — see
  docs/KNOWN_ISSUES.md §19, which also says what a float clock would do at 1e6 events per segment. It was the last of the four to be ported.
* The species-centred kernel beats the compact kernel on *every* network here, where on the 5060 the compact kernel
  won for the large ones. It does fewer 64-bit integer operations per event, which is what this backend is limited by
  (next point); the compact kernel's extra bookkeeping is not free.
* Absolute GPU throughput is 4–6× lower than the 5060's (3,127 vs 17,773 M ev/s on ExMISA, generated kernel). These
  kernels are dominated by 64-bit integer arithmetic (fixed-point propensities, reaction choice, splitmix64), and
  the M5 Pro's GPU does that markedly slower than a 5060 does — which of the two is the better 64-bit integer part
  was not measured here. The CPU figures on this machine are 2–6× the 5060 machine's (different CPU), so the
  *speed-up* column lands in a similar 2–8× band rather than the 5060's 2–40×.

## 19. The network-free engine — `validation/nf/` → `results/archive_nf/`

The checks behind the frozen v1 of the network-free engine (`ezgillespz.nf`, implementation guide §4.7), recorded on
the RTX 5060 machine on 6 October 2026 (rbe 0.5.2) except where noted, and the parts rerun since from this repository
(cloud, Linux, 2 CPU cores). The corpus is `models/nf_corpus.zip`: 766 BioNetGen models as XML (validation/nf/README.md).

**Exactness of the rule engine against BioNetGen 2** (`net_check.py`, cloud). Every rule applied to every species and
every pair of species of the network BioNetGen 2 generated; reactions, factors, closure and observables' weights must
all be the network's. 751 of the 803 models with a network are exact. The 52 others are refused at load, none
silently wrong: compartments (32), energy patterns (8), a component with more than one bond (7), rules with three or
more reactant patterns (4), and one local function that reads an observable both globally and locally. Rerun here: the
64 feature models whose networks the corpus keeps give the same result (62 exact, the same 2 refused); a test runs this
on every CI platform. With energy patterns (below), ft_energy_patterns is exact too: 63 of 64.
**Recount with energy patterns (17 October 2026, main 37bf490, rbe 0.6.0-dev.2; `results/archive_nf/results_net_check_20261017.txt`):
758 of the 803 are exact.** The 7 models refused on 6 October only for energy patterns are each exact against their
BioNetGen 2 network (`models/nf_energy.zip`, checked by value as `feature_check.py` part 4 does); the 45 still refused
use compartments (32), a component with more than one bond (7), three or more reactant patterns (5) or a mixed-scope
local function (1). Rerun were the 88 networks the repository holds (64 feature, 24 energy models); the other 689
exact results are carried from 6 October, their networks not being kept.

**Identity, CPU against GPU** (`feature_check.py` parts 1–2). The 20 feature models, 2,000 walkers, 2 segments, with
8 lanes per walker, the dense core off and on, and both update modes: 60 cases, all identical walker for walker,
functional rate laws included. The earlier regression set (FcεRI, EGFR, BCR, TCR; 11 cases of lanes, core size and
event budget; linear and indexed core pick, CPU and GPU): all identical. Rerun here on the CPU
(`icore_check.py --parts 1 --cpu-only`): all identical, with the same dictionary sizes and event counts as the 5060,
case for case.

**Against exact SSA** (`ssa_check.py`). Every observable's mean at five times, 16,000 GPU walkers against 4,000
bngsim runs on BioNetGen's network:

| Set | Pass | Fail | Skipped |
|---|---:|---:|---:|
| feature models | 53 | 0 | 2 (energy patterns; TotalRate, which networks ignore) |
| TotalRate model against 4,000 NFsim runs | 1 | 0 | 0 |
| local functions, Steric, GPCR, autophagy | 7 | 0 | 1 (mixed-scope local function) |

The z-scores' root mean square is at most 1.7 per model (0 for the clamped species, whose counts never move), and the largest |z| over all 61 is 3.6. Rerun here on the CPU
(4,000 walkers against 2,000 bngsim runs): feature models 53 pass, 0 fail, 2 skipped.

**Every corpus model** (`lazy_scan.py`). A short CPU run (64 walkers, 5 % of the model's t_end) of the lazy model from
its seed species, on the 751 models the network check passed: 717 ran, 28 refused at start, and 6 hit the 90-second
limit. The refusals are seed copy numbers of 2^32 or more (24), negative seed amounts (3), and rate constants spanning
more than the 64-bit fixed point (1). Rerun here (2 at a time, 33 minutes): the same 717 / 28 / 6, the same species
counts on every model that ran, and the same mean event count on 694 of the 717. The other 23 differ by a relative
2e-9 to 3e-4: each has parameters whose BioNetGen value (rounded to 8 significant digits) differs from its
expression, which the engine has evaluated since the recorded scan. With the expressions removed from the XML, the
three checked (ErrNoFrees, MAPK_v1, model_step1_v1) give the recorded counts exactly.

**Weighted ensemble without a network** (`we_lazy_validate.py`, 4 October). Weighted means against plain simulation
of BioNetGen's network, 192 runs per model on the GPU. FcεRI ×1: 29 comparisons, root mean square z 1.01, largest
|z| 1.6. EGFR ×0.01: 20 comparisons, root mean square z 1.18, largest |z| 2.3. Rerun here on the CPU with 48 runs:
FcεRI 1.15 and 2.9, EGFR 1.29 and 2.3, none beyond 3.

**Speed against NFsim** (`speed_bench.py`). The 100 largest corpus models by work per trajectory to t_end. The GPU
has 16,384 walkers with 8 lanes each; the CPU engine has 4,096 walkers on 16 threads; NFsim runs on all 16 threads.

| | Geometric mean | Median | Range | Models |
|---|---:|---:|---:|---:|
| GPU against NFsim (trajectories per hour) | 56.7× | 67.1× | 3.13–243× | 28 |
| CPU engine against NFsim | 34.8× | 36.7× | | 28 |

NFsim could not run 70 of the 100: 63 ended with its "Better luck next time!" refusal, 3 on a keyword it does not
support, 2 on local functions that read observables, and 2 ran past the time limit. Our engine did not finish its timing on 2 (MS2007_tryptophan_operon, IGF1R_model_v1, 300 s each). On some
small models the GPU is launch-bound and slower than the CPU engine.

**BNGL front end** (`front_check`, cloud). The same network check with the model's XML written through the BNGL front
end:

| XML written by | Models exact |
|---|---|
| BioNetGen 2 | 748 of 751 (the 3 others have reference networks stored mid-protocol) |
| BNG3 | 659 |
| BNG3 with its deletion fix (pull request to RuleWorld/bng3) | 700 |

`parse_check.py` parses 67 of the 68 BNGL feature models with BNG3's grammar (KNOWN_ISSUES #24).

**Energy patterns** (rbe 0.6.0-dev.1; `feature_check.py --parts 4`, `energy_speed.py`, RTX 5060 machine, 6–7 October;
`results/archive_nf/results_energy_check.txt`, `results_energy_speed.txt`). The package ships 0.6.0-dev.2, whose faster
dictionary fill gives the same walkers, events and tables on all 36 fingerprinted models; on the 5060 the energy check
rerun with it gave the same 22 exact, all identical, 22 pass, and the dictionary fill took 16–26 % less time on the energy chain
models (chain300, chain300_g0; cold and warm passes), none less on models without energy (`results_energy_dev2.txt`). The models are `models/nf_energy.zip`: BNG3's
energy test fixtures (`en_bng3_*`), harder cases of ours (two-sided context, two-hop chains, ring closure, deletion with
energy), and the energy models of the corpus survey.

- Against BioNetGen 2's network and rates (every rule on every species and pair, rates by value): 22 of 22 exact.
  Rerun here (cloud, the engine built from `nfengine/rust`): 22 of 22.
- CPU against GPU (8 lanes; core 0 and 16; both update modes), 9 models, 27 cases: all identical. Rerun here on the
  CUDA simulator (`tests/test_nf.py`, 3 models, one lane): identical.
- The GPU against exact SSA (16,000 walkers against 4,000 bngsim runs, every observable at five times): 22 pass,
  0 fail; root mean square z 0.37–1.38 per model, largest |z| 2.49.
- The same walkers, events and dictionary tables as the development repository's engine on all 36 models of `fill_identity.py`
  (energy models and every local-function model), here on Linux from source against the 5060 machine's Windows wheel.

Speed against bngsim's SSA on BioNetGen's network (all 16 cores; network generation not counted, though BioNetGen 2 took
111 s for chain_30 and did not finish chain_60 in 150 s), trajectories to t_end per hour:

| Model | Species | Reactions | Events per trajectory | GPU / bngsim | CPU / bngsim |
|---|---:|---:|---:|---:|---:|
| chain_30 (two-hop chain, 30 monomers) | 30 | 450 | 40 | 27.6× | 111× |
| en_context_both at 70 molecules (ctx_x1) | 8 | 20 | 195 | 18.2× | 39.6× |
| ... at 700 (ctx_x10) | 8 | 20 | 1.37k | 10.3× | 8.1× |
| ... at 7,000 (ctx_x100) | 8 | 20 | 13.2k | 4.6× | 2.4× |
| ... at 70,000 (ctx_x1000) | 8 | 20 | 131k | 4.6× | 1.98× |

bngsim interpreted its propensities (no C compiler on that machine), which flatters these ratios for the larger
ensembles. The cost of energy itself is small: ctx_x100 runs at 0.84× the speed of its mass-action twin on the GPU
(370 against 440 M events/s, 20 kernel rules against 6; a rerun on 7 October gave 1.06×).

## 20. The graph store through the gel point — `ezgillespz.nf.gstore` 

The graph store (Implementation guide §4.9) on the corpus's seven gelation models: ft_tlbr (trivalent ligand,
bivalent receptor) at 80 / 800 / 8,000 molecules and binding ×1 / ×10 (×10 is deep in the gel), edg_branched_polymer at
10 to 10,000 molecules, the other five at their own size. Desktop: Ryzen 7 9700X (16 threads, CPU 256 walkers) and
RTX 5070 Ti (walkers by the 80 % memory rule: 65,536, or 16,384 / 8,192 at the largest sizes); the protocol of
`measure-and-record` (evolved start, ~5,000 events per walker, launches ≤ 1 s, best of 3 interleaved); gstore 6, kernel
source md5 908336b1364e, the package primitives at f7d3a54. M events/s with the default variants (CPU `base`, GPU
`base+coop`):

| Model | Molecules | Binding | Largest complex | CPU | GPU | GPU walkers | Bytes per walker |
|---|---:|---:|---:|---:|---:|---:|---:|
| ft_tlbr | 80 | ×1 | 21 | — (a) | 59.0 | 65,536 | 8,112 |
| ft_tlbr | 80 | ×10 | 65 | 5.82 | 45.3 | 65,536 | 8,112 |
| ft_tlbr | 800 | ×1 | 56 | 6.61 | 43.7 | 65,536 | 76,512 |
| ft_tlbr | 800 | ×10 | 626 | 3.75 | 20.6 | 65,536 | 76,512 |
| ft_tlbr | 8,000 | ×1 | 114 | 6.34 | 23.5 | 16,384 | 760,512 |
| ft_tlbr | 8,000 | ×10 | 6,305 | 1.75 | 6.24 | 16,384 | 760,512 |
| edg_branched_polymer | 10 | ×1 | 9 | 4.65 | 63.1 | 65,536 | 1,804 |
| edg_branched_polymer | 100 | ×1 | 90 | 3.35 | 30.2 | 65,536 | 13,324 |
| edg_branched_polymer | 1,000 | ×1 | 902 | 2.32 | 17.0 | 65,536 | 128,524 |
| edg_branched_polymer | 10,000 | ×1 | 9,049 | 1.06 | 3.66 | 8,192 | 1,280,524 |
| ss_tlbr_rings | 200 | ×1 | 164 | 4.99 | 29.3 | 65,536 | 19,672 |
| combo_symmetric_rings | 70 | ×1 | 10 | 9.60 | 81.5 | 65,536 | 6,436 |
| ss_symmetric_homopoly | 200 | ×1 | 15 | 8.07 | 58.1 | 65,536 | 17,692 |
| nf_linear_polymer | 50 | ×1 | 11 | 8.57 | 85.0 | 65,536 | 4,796 |
| ss_long_polymer | 300 | ×1 | 19 | 8.45 | 56.6 | 65,536 | 26,296 |

(a) Not quoted: the CPU's start had not finished evolving (its largest complex was still growing during the timing).

- **Why coop is the GPU default.** Without it the GPU is slower than the CPU at the two largest gels (ft_tlbr 8,000 ×10:
  1.66 against 1.75; edg_branched_polymer 10,000: 0.73 against 1.06 M events/s): one long connectivity search holds
  up a whole warp. With the warp finishing long searches together, the GPU is 3.5–14× the CPU on every quoted row.
  `base+uf+coop` is faster still where complexes are large (8.33 and 4.65 M events/s at the two points above) and up
  to 5 % slower on the small, sol-like models; it stays an option.
- **Per trajectory.** These are ensemble throughputs: 59 M events/s over 65,536 walkers is about 900 events per second
  for each trajectory. One CPU thread runs one trajectory at roughly the CPU column divided by 16 (0.07–0.6 M events/s).
- **Identity and law** (all VERDICT PASS on the 5070 Ti): GPU = CPU walker for walker for base and base+coop;
  coop = base; the exact laws of the G0–G6 checks on the gel models; the exact fallback past the rejection cap
  (uniform on the valid pairs, chi-square, and the whole engine with the cap at 0); the XML front end gives the same
  compiled tables and walkers as the research front end on all 15 points.
- **Against NFsim** (same machine;
  VERDICT PASS; package f7d3a54 + gstore kernel source md5 908336b1364e). NFsim
  1.14.3, the faster of `-cb` and `-cb -bscb` (within 1.5 %), its own CPU clock; gstore wall clock; burn-in 5 / k_off,
  window min(2·10^5 NFsim events, 120 s), best of 3 seeds. **Agreement first:** bound fraction, largest complex, free
  molecules and bonds, 19 NFsim (`-cb`) against 256 gstore trajectories at each of 27 points, 108 Welch tests, largest
  |z| 2.12 against a bar of 3.91 (family-wise 1 %): no disagreement detectable at that sample size. M events/s:

  | Point | Molecules | Largest | NFsim 1 process | gstore 1 thread | ratio | NFsim 16 processes | gstore GPU (base+coop) | ratio |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | tlbr_gel sol (6 sizes) | 50–3,000 | 10–28 | 0.518–0.667 | 0.966–0.995 | 1.49–1.89 | 2.46–4.92 | 42.3–70.4 | 11.0–17.2 |
  | tlbr_gel gel_L20 | 50 | 41 | 0.823 | 0.751 | 0.91 | 6.12 | 53.9 | 8.8 |
  | tlbr_gel gel_L160 | 400 | 308 | 0.313 | 0.544 | 1.74 | 2.48 | 24.5 | 9.9 |
  | tlbr_gel gel_x1 | 750 | 575 | 0.193 | 0.477 | 2.47 | 1.61 | 20.6 | 12.8 |
  | tlbr_gel gel_x4 | 3,000 | 2,284 | 0.057 | 0.313 | 5.49 | 0.400 | 13.1 | 32.6 |
  | ft_tlbr ×10 | 800 | 623 | 0.183 | 0.457 | 2.50 | 1.47 | 20.6 | 14.0 |
  | ft_tlbr ×10 | 8,000 | 6,350 | 0.017 | 0.230 | 13.5 | 0.130 | 6.24 | 48.0 |
  | the 5 other corpus gelation models | 50–300 | 10–165 | 0.477–1.25 | 0.651–1.28 | 1.00–2.13 | 3.80–8.70 | 29.4–85.1 | 7.3–14.7 |

  Per trajectory the two are level on small models (0.91–1.1×) and gstore pulls ahead as the gel grows; the GPU's
  gain is the ensemble's (one GPU walker runs ~1,000 events/s). edg_branched_polymer is quoted only with its label: one
  gel holding ~90 % of the molecules, NFsim `-cb` time per event linear in N there (slope 0.96: 4.9 µs at 10 molecules,
  3.6 ms at 10,000), gstore's most favourable model (per trajectory 2.6 / 14 / 93× at 10 / 100 / 1,000 molecules).
  Machine: Ryzen 7 9700X, RTX 5070 Ti.

## 21. Per-walker parameter sets and time-varying rates in the generated kernel — `validation/codegen_params_check.py`, `validation/codegen_timevar_check.py` → `results/archive_rtx5060/results_codegen_params.txt`, `results_codegen_timevar.txt`

**Per-walker parameter sets** (`ezgillespz.codegen_params`). The generated kernel's rate constants are literals, so
a parameter sweep means one compile and one launch per parameter vector. Here they come from a table
`KT[set, reaction]` (fixed point, at one scale chosen so the fastest set fits: `scale_for`), and each walker carries
the index of its row; walkers of different sets run side by side in one launch. Up to 64 reactions the row is loaded
into locals before the event loop. The arithmetic is the literal kernel's with `K_j` read from memory: on exmisa and
erk_activation, three parameter sets (the model's own and two perturbations of 0.5–1.5× per reaction) give walkers
identical to the literal kernel built for each set, on the CPU and on the GPU, and GPU = CPU (RTX 5060, 7 October
2026). On the GPU the table is a launch argument, so a new parameter set costs an upload, never a recompile; the
compiled kernel is shared by every table of the same network.

**Time-varying rate constants** (`ezgillespz.codegen_timevar`). Exact thinning folded into the selection: a reaction
with `k_q(t)` tabulated on a uniform grid has a bound `kmax_q`; the waiting time comes from the bound total (a state
function, so between accepted events the bound process is Poisson), one draw serves acceptance and selection
against the actual prefix sums at the current time, and a draw beyond `a0(x, t)` is a null event (counted apart
from `events`). The time bin is `floor((t0 + t − t_first) / dt)` in float64 on CPU and CUDA alike, so GPU = CPU holds.
Check: a chain `0 → A` at `k0 (1 + 0.8 sin 2πt/P)`, `A → B`, `B → 0` from empty, 200,000 walkers over three periods
in six segments; A and B are Poisson with means from the exact linear ODE solved bin by bin: 16 comparisons of means
and variances at four times, |z| ≤ 2.4; 77.4 % of draws accepted; GPU = CPU including the null counts; 622 M draws/s
on 16 CPU threads, 438 M on the GPU for this 3-reaction model (the GPU is launch-bound at 200,000 walkers × 100
events). Cost per event: a second set of prefix sums for the varying reactions, one table row read, one comparison;
efficiency = E[a0] / E[B].

## 22. Walkers that move through a field — `validation/moving_check.py`

`ezgillespz.moving`, a bacterium's receptor tags and motor reading the food where the cell is (100 exp(x / 1000)).
20,000 cells that keep one heading, so that the exact law is a master equation with time-varying rates (DOP853, rtol
1e-10); mean and variance of the tags and the share tumbling at t = 10, 20, ..., 60:

| | worst \|z\|, 18 comparisons | food read every 2 time units (planted fault) |
|---|---|---|
| up the slope | 1.87 | 370 |
| down the slope | 1.26 | 436 |

The CPU and the GPU (RTX 5070 Ti) give the same walkers, with turns, in a slope and around a spot of food (2,000 cells,
25 million events). Fewer than 2 in 100 candidates are dropped at `window` 0.2. Run time, 2,000 cells for t = 600 (2.7 x
10^8 events): 5.4-6.3 s on the GPU, in a machine shared with other jobs (not a benchmark).

## Not yet run

* `benchmarks/rebop_bench.py` — comparison with rebop (Rust SSA), interpreted and compiled modes (`run_rebop.bat`).
* `validation/fn_validate.py --tests 10` — fceri_ji_fn against 24,000 bngsim runs.
* `benchmarks/rule_bench.py` with the final rule-kernel defaults (§10 has timed them from `tools_bench`).
* `validation/we_rule_validate.py --device gpu` with its current default of 192 runs per engine (§11).
