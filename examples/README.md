# Worked examples

Run from the repository root. Each runs on the CPU in well under a minute (after a few seconds of compilation the
first time); add `--device gpu` to run on an NVIDIA GPU. Output shown is from a 2-core Linux machine.

## 01_first_simulation.py — one segment for an ensemble

```
python examples/01_first_simulation.py [--device gpu] [--walkers N] [--model NAME_OR_FILE]
```
Loads ExMISA, chooses the segment length for ~2,000 events per walker and the fixed-point scale, runs 4,000 walkers,
prints mean/sd/min/max per species and checks that the same seed reproduces the run.
```
exmisa: 8 species, 16 reactions
segment length tau = 110.4; fixed point 2^50 (rate constants rounded by at most 3.8e-11, relative)
4000 walkers, 1996 events each on average, 0.33 s (24.1 million events/s)
    A()          mean    4.110   sd    2.285   min    0   max   28
    B()          mean    3.997   sd    2.292   min    0   max   30
same seed again, identical result: True
```

## 02_gpu_matches_cpu.py — the GPU port is exact

```
python examples/02_gpu_matches_cpu.py [--model NAME] [--walkers N]
NUMBA_ENABLE_CUDASIM=1 python examples/02_gpu_matches_cpu.py --walkers 16 --events 40     # no GPU: simulator
```
Every kernel, same seeds on CPU and GPU: every walker must end in the identical state.
```
erk_activation: 34 species, 65 reactions; 16 walkers, about 40 events each
    generated         identical walkers 100.00%, identical event counts True
    compact           identical walkers 100.00%, identical event counts True
    species-centred   identical walkers 100.00%, identical event counts True
    reaction-centred  identical walkers 100.00%, identical event counts True
```

## 03_choose_a_kernel.py — which kernel for my network?

```
python examples/03_choose_a_kernel.py [--model NAME] [--device gpu] [--walkers N] [--all]
```
Evolves an ensemble, then times the kernels the weighted-ensemble driver would consider (`--all`: every kernel).
On the GPU, use tens of thousands of walkers (`--walkers 64000`) or the GPU will not be full.

## 04_weighted_ensemble_schlogl.py — a rare-event rate, checked against the exact answer

```
python examples/04_weighted_ensemble_schlogl.py [--device gpu] [--runs 4] [--iterations 200]
```
Flux from the lower to the upper state of the bistable Schlögl model (mean first-passage time ~50,000 time units).
```
exact: mean first-passage time 5.029e+04 time units, flux per iteration 4.9708e-06
weighted ensemble: flux 5.0204e-06 +- 3.5e-07 (exact 4.9708e-06, +1.0%); mean first-passage time 4.98e+04 (exact 5.029e+04)
```
Each run uses ~9e7 reaction events in 1–8 s; brute force would need ~3e7 events per transition and many transitions.

## 05_functional_rates.py — BioNetGen functions as rate laws

```
python examples/05_functional_rates.py [--device gpu] [--walkers N]
```
The Schlögl chain written with functions of an observable; distribution at T = 4 against the exact chain; tables on
and off must give identical walkers.
```
    generated tables on   mean 86.953 (exact 86.909, z +0.6)   P(X > 150) 0.0023 (exact 0.0024)
    compact   tables off  mean 86.944 (exact 86.909, z +0.5)   P(X > 150) 0.0025 (exact 0.0024)
generated: tables on and off give identical walkers: True
compact: tables on and off give identical walkers: True
```

## 06_bring_your_own_model.py — your network, a 2-D progress coordinate

```
python examples/06_bring_your_own_model.py [--device gpu] [--iterations N]
```
A toggle switch written inline as .net text (two Hill-repression functions), weighted ensemble over (A_tot, B_tot)
with 10 × 10 bins and automatic kernel choice; estimates the probability of the B-high state.
```
toggle: 2 species, 4 reactions, 2 functional rate expressions; groups: A_tot, B_tot
    engine probe (million events/s): generated 52.9, compact 8.2 -> generated
P(B high, A low) = 1.936e-02 (mean over iterations 31-60)
weights sum to 1.000000; occupied bins now: 60
```

## 07_growing_cell.py — a cell that grows and divides, exactly

```
python examples/07_growing_cell.py [--device gpu] [--walkers N] [--time T]
```
A birth-death cell (`models/growing_cell.net`) whose volume is its mass, M = P + 2 D: synthesis scales with the
volume, dimerisation with its inverse, and the cell divides at the event that brings M to 80 (binomial split, one
daughter followed). `ezgillespz.growth.GrowthEngine` keeps every rate at its value for the current volume at every
instant (thinning against a mass bound) and divides at the exact event; same seeds give the same lineages, and the GPU
gives the CPU's walkers.
```
growing_cell: 4096 walkers for t = 20 on the cpu; 660 events per walker, 7.68 s
    divisions per lineage   mean 5.881   min 4   max 9
    mean doubling time      3.401
    P()    mean   27.503   sd   7.367
    D()    mean   14.502   sd   3.806
    mass   mean   56.507   (launches 87: a walker stops only to divide or to change its rate tables)
same seed again, identical lineages: True
```

## 08_reaction_diffusion.py — exact reaction-diffusion on a lattice

```
python examples/08_reaction_diffusion.py [--device gpu] [--walkers N] [--t T]
```
`ezgillespz.rdme`: a 32 × 32 lattice with a source in the left half, decay and diffusion, from empty. The system is
linear, so every voxel is Poisson with the exact mean of the linear ODE; the example compares the profile and the
variances. With `--device gpu` it runs the lanes-per-walker engine and checks the first 256 walkers against the CPU.
```
32 x 32 lattice, 2 species, 2 reactions per voxel; fixed point 2^42; 2000 walkers on the CPU
6.62e+07 events in 5.08 s of kernel time (13 million events/s; 5.10 s with the copies)
column             0       4       8      12      16      20      24      28
mean A         5.195   5.185   5.190   5.036   1.689   0.059   0.001   0.000
exact          5.179   5.179   5.177   5.029   1.700   0.060   0.001   0.000
each voxel's mean against the exact one: max |z| 3.6, rms 1.00 over 704 voxels; variance / mean (Poisson: 1) 1.000 +- 0.051
```

## 09_sbml_events.py — an SBML model with events, exactly

```
pip install ezgillespz[sbml]          # python-libsbml
python examples/09_sbml_events.py [--device gpu] [--walkers N] [--model other.xml --var X]
```
`models/reset_immigration_death.xml` is an immigration-death process with two SBML events: a state event that empties
the cell the moment X reaches 25 and a time event that halves X at t = 6. `ezgillespz.sbml` reads it with libsbml into
an ordinary network; the walker fires the state event itself, right after the reaction that sets it off, and the run is
cut at the time event. Means and standard deviations against the exact master equation, with the SBML Test Suite's Z:
```
100000 walkers on the cpu
    t =  1.0   X mean   9.674   sd  2.931   (exact   9.689,  2.930; Z -1.61)
    t =  6.0   X mean   7.108   sd  2.745   (exact   7.111,  2.743; Z -0.38)
    t = 10.0   X mean  15.022   sd  5.371   (exact  15.016,  5.369; Z +0.37)
1.66e+07 events, 1.36 s in the kernels
```
With `--device gpu` it also checks GPU = CPU walker for walker. `--model` runs any SBML file the importer supports
(`help(ezgillespz.sbml)` lists what is and is not).

## 10_population_growth.py — a growing population, both daughters kept

```
python examples/10_population_growth.py [--device gpu] [--M 40] [--iterations 300]
```
`ezgillespz.growth_we`: a cell cycle with an exact answer (a phase advancing at rate 1, division at phase 4, both
daughters restarting): the generation time is Erlang(4, 1), so the population grows at Lambda = 2^(1/4) − 1.
`SplitGrowthEngine.segment_split` keeps both daughters at every division; `LineageWE` resamples back to M cells per
phase bin and estimates Lambda from the weight gained. With `--device gpu` the first segment is checked against the CPU.
```
1000 cells for t = 10 on the cpu: 5121 cells at the end (4121 divisions, 6 batches)
LineageWE, M = 40 per phase bin, 300 iterations (24.0 s): Lambda = 0.18982 +- 0.00094   exact 0.18921
```

## 11_gelation_tlbr.py — multivalent binding through the gel point

```
python examples/11_gelation_tlbr.py [--device gpu] [--walkers 1024] [--kfx 10]
```
`ezgillespz.nf.gstore` on ft_tlbr from the corpus (30 trivalent ligands, 50 bivalent receptors): the largest complex
and the bonds per walker over time, then the same seed again. `--kfx 10` multiplies the binding constant: one complex
then holds most molecules (a gel). On the GPU the default variant is `base+coop`.
```
  t   1.0   largest complex: mean    5.8  max   20   bonds per walker    29.2   events 33098
  t  10.0   largest complex: mean   20.7  max   60   bonds per walker    59.1   events 161990
  t  50.0   largest complex: mean   21.2  max   70   bonds per walker    59.3   events 647997
0.78 s, 0.83 million events/s; flagged walkers: 0
same seed again, identical walkers: True
```

## 12_colony_quorum.py — a quorum-sensing colony as one exact walker

```
python examples/12_colony_quorum.py [--device gpu] [--N 64,128,256] [--check]
```
`ezgillespz.colony.ColonyEngine`: N receptor cells on a shared signal pool lose quorum collectively at a rate that
falls with N. Panel A, a fixed colony: with frozen receptors the colony lumps to a chain on (cells On, signal), and the
fitted loss rate is checked against that chain's exact slowest eigenvalue (`--check`); a second arm lets receptors
turn over slowly. Panel B, the same cells growing, dividing (receptors split Binomial(R, 1/2), state copied) and washed
out of a chemostat, so the number of cells changes from event to event. CPU or CUDA, GPU = CPU walker for walker.

## 13_scgf_entropy_production.py — large deviations of the entropy production by cloning

```
python examples/13_scgf_entropy_production.py [--device gpu] [--clones 2048] [--reps 8]
```
`ezgillespz.cloning`: the scaled cumulant generating function of the medium entropy production of a driven
three-state cycle (forward rates 2, backward 1), by cloning on the generated walker, against the exact largest
eigenvalue of the 3 x 3 tilted generator; the exact values show the Gallavotti-Cohen symmetry theta(s) = theta(-1 - s).
The last columns are the run's own bias estimate (-(T/2) Var across replicates). Reversible mass-action networks only.
```
cycle3, 2048 clones x 8 replicates, T 8, dtau 0.01, cpu
     s   theta (boundary-corrected)   exact theta  theta(-1-s) |  ln Z_T / T: mean +- se, bias_hat
  -1.5     0.54169 +- 0.00989          0.53553      0.53553 |    0.53865 +- 0.00615, -0.00121
  -1.0     0.00530 +- 0.00642          0.00000      0.00000 |    0.00268 +- 0.00434, -0.00060
  -0.5    -0.17158 +- 0.00333         -0.17157     -0.17157 |   -0.17406 +- 0.00118, -0.00004
  +0.0     0.00000 +- 0.00000          0.00000      0.00000 |    0.00000 +- 0.00000, -0.00000
  +0.5     0.53732 +- 0.00338          0.53553      0.53553 |    0.53650 +- 0.00180, -0.00010
```

## 14_controlled_cloning.py — controlled cloning: the same target, a smaller spread

```
python examples/14_controlled_cloning.py [--device gpu] [--clones 200] [--reps 8]
```
`ezgillespz.cloning.CloneControl`: the SCGF of the current births - deaths of the Schlogl model in one volume, by
plain cloning (CloneCurrent) and by cloning with a control h(x) (here the exact Perron eigenvector, from the helper
`clone_control_tables.py`; needs scipy), against the exact eigenvalue. The control leaves the target unchanged (exact
reweighting) and shrinks the replicates' spread; any positive h is valid, a better one gives a smaller spread.
```
Schlogl J0, one volume V 12; 200 clones x 8 replicates, T 2, dtau 0.005, cpu
     s     exact theta |  plain: theta_mid +- se    |  Doob control: theta_mid +- se   | spread ratio
  -0.10    153.883668 |   153.319804 +- 2.82e-01 |   153.883668 +- 7.88e-08 |  3585306x
  -0.03     38.710203 |    38.406698 +- 1.18e-01 |    38.710203 +- 9.25e-08 |  1277034x
  +0.03     -2.597215 |    -2.696617 +- 3.85e-02 |    -2.597215 +- 3.26e-08 |  1180002x
  +0.10     -6.028391 |    -5.968159 +- 7.27e-02 |    -6.028391 +- 1.51e-08 |  4807773x
```

To use a model written in BNGL, let BioNetGen write the network first: add `generate_network({overwrite=>1})` to the
actions block and run `BNG2.pl model.bngl`; pass the resulting `model.net` to `gg.load_net`.

## 15_score_gradient.py — the flux's gradient in every rate constant, from the same run

```
python examples/15_score_gradient.py [--device gpu] [--runs 4] [--iterations 150]
```
`ezgillespz.we_score.ScoreWeightedEnsemble(..., score=groups)`: walkers that carry their path score per parameter
group, so `dflux[n]` (the recycled walkers' weight times score) estimates d E[flux_n] / d ln k beside the flux, from
one run. Part 1 checks the estimator against an exact derivative (immigration-death); part 2 is example 4's Schlogl
run with d ln(flux) / d ln k per reaction. The walkers are exactly a plain WeightedEnsemble's; `score=None` is that
class itself. Generated engine, CPU and CUDA. Central finite differences of plain runs are cheaper when a step size can
be chosen (costs in `ezgillespz/we_score.py`).

## 16_swimming_cells.py — bacteria in a slope of food

```
python examples/16_swimming_cells.py [--device cpu|gpu]
```
E. coli cells that swim straight, tumble and set off in a new direction, with rates that follow the food each cell meets
on its own path (`ezgillespz.moving`, exact). Nothing in the rules points at the food, yet the cells drift up the slope.
```
200 cells, 300 s, memory 10 s, swimming at 20 um/s
slope of food  drift to the right  7.83 um/s (+- 0.30), tumbles 0.51 per s
no slope       drift to the right  0.06 um/s (+- 0.08), tumbles 0.90 per s
```
