# TLBR below and above the gel point: network-free engine vs NFsim (CPU)

Run 29 October 2026 on an Apple M1 Pro (8 performance + 2 efficiency cores, 16 GB), macOS 14.7.4.
Engine: ezgillespz at main 94e1747, CPU engine (`LazyCpuEngine`, rules="incr", species="scan"), numba 0.68.1,
rbe 0.6.0-dev.1 (CI wheel; dev.2 differs only for energy patterns). NFsim 1.14.3 with `-cb -bscb` (no binding within a
complex, BioNetGen's semantics). The machine slept intermittently while unattended, so every engine time below is
awake time from `time.perf_counter` inside the run, and NFsim times are its own CPU seconds.

## Model and conditions

One rule, `L(r) + R(l) <-> L(r!1).R(l!1)`, ligand `L(r,r,r)`, receptor `R(l,l)`, 3L = 2R sites, k_r = 1. Binding
is between complexes only, so aggregates are trees. Flory-Stockmayer (A3 + B2, equal reactivity, no rings): gel point
at 2 p_L p_R = 1, i.e. p = 1/sqrt(2) = 0.707 bound sites; below it p/(1-p)^2 = K S (S sites of each kind).

| model | L | R | molecules | target p | K/K_c |
|---|---:|---:|---:|---:|---:|
| sol_L20 ... sol_L160 | 20-160 | 30-240 | 50-400 | 0.50 | 0.24 |
| gel_L20 ... gel_L160 | 20-160 | 30-240 | 50-400 | 0.85 | 4.6 |
| sol_x1 / gel_x1 | 300 | 450 | 750 | 0.50 / 0.85 | 0.24 / 4.6 |
| sol_x4 / gel_x4 | 1,200 | 1,800 | 3,000 | 0.50 / 0.85 | 0.24 / 4.6 |

Equilibrium bound fraction: engine 0.4998 +- 0.0006 (sol_x1, 512 trajectories) and 0.4990 +- 0.0006 (sol_x4),
against 0.500 from theory; NFsim gel runs 0.80 (past the gel point the pre-gel formula no longer applies), with a few
aggregates and almost no free ligand left, i.e. a gel.

## 1. Sol phase (below the gel point): correct, 5-10x slower than NFsim at realistic sizes

Whole machine, events per second at equilibrium (no null events on either side, so equal work):

| model | NFsim, 10 processes | engine, 10 threads | NFsim / engine | engine time in rule engine | new species per event | dictionary | peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| sol_x1 (750), 512 traj, t = 30 | 3.65e6 | 5.5-7.9e5 | 4.6-6.6 | 90-95% | 0.10 | 1.52 M | 2.3 GB |
| sol_x4 (3,000), 128 traj, t = 20 | 2.98e6 | 2.9-5.5e5 | 5.4-10 | 90-95% | 0.12 | 1.21 M | 2.5 GB |

The dictionary does not saturate: even after millions of events about one event in ten meets a species no trajectory
has seen, because the branched trees have an enormous number of isomers. In small systems it does saturate (50
molecules: 127,000 species; 400 molecules: 652,000), after which the engine does no graph work.

## 2. Gel phase (above the gel point): cost diverges with the size of the gel

8 trajectories each (first segment, with compilation, excluded):

| model | molecules | engine us/event | in rule engine | new species per event | NFsim us/event (1 core) | engine / NFsim |
|---|---:|---:|---:|---:|---:|---:|
| gel_L20 | 50 | 469 | 93% | 21.5 | 2.0 | 240 |
| gel_L40 | 100 | 3,698 | 99% | 55.4 | 2.6 | 1,400 |
| gel_L80 | 200 | 102,741 | 100% | 123 | 4.1 | 25,000 |
| gel_L160 | 400 | - (one trajectory: 28 s/event once the largest aggregate reached 337 molecules) | 100% | | 6.8 | ~4e6 |
| gel_x1 | 750 | - (did not pass t = 0.105 in 10 min) | | | 11.5 | |
| gel_x4 | 3,000 | not attempted | | | 44 | |

NFsim also slows in the gel (2.0 -> 44 us/event from 50 to 3,000 molecules, roughly linear in gel size, ~28% null
events from rejected intra-gel binding), but the engine's cost rises far faster.

## 3. Where the engine's time goes (one aggregate, gel_L160)

| operation | 122-molecule aggregate | 230-molecule aggregate |
|---|---:|---:|
| canonical key of the aggregate (rbe add_species; relabelled bonds give the same id) | 0.14 ms | 7.0 ms (x50, ~N^6) |
| all unbinding products (one dictionary entry) | 119 sets, 0.02 s | 221 sets, 3.2 s |
| binding with a free receptor / ligand | 17 / 30 sets, <=0.01 s | 35 / 47 sets, 1.3 / 1.8 s |
| binding with another aggregate | 90-390 sets, 0.03-1.6 s | 141 sets, 2.9-5.3 s |

Two costs multiply: (a) a dictionary entry is filled with every reaction the rule can produce from its reactant
species, so the first draw on a new aggregate costs one canonical labelling per product, i.e. per bond or per free
site; (b) canonical labelling (colour refinement + individualisation, nfengine/rust/src/canon.rs) scales steeply on
these branched trees. Above the gel point almost every event changes the gel, so almost every event fills new entries.

## Possible remedies (for discussion)

1. Fill only the drawn reaction: choose the reaction centre (which bond, which pair of sites) from the match counts and
   canonicalize only that event's products; this removes factor (a).
2. A canonical form for acyclic complexes in linear time (AHU tree canonization), or automorphism pruning in the
   individualisation search; this removes most of factor (b). TLBR without ring closure gives trees only.
3. Hybrid representation: species above a size threshold kept as graphs with local updates (NFsim-like) and small
   species as populations, the converse of HPP (Hogg et al. 2014).
4. A bound on dictionary memory (eviction of rarely used entries) for diverse sol phases.

## Implications for the manuscript

- The premise of Section 3 ("most events involve species seen before") fails for aggregating systems. TLBR is NFsim's
  own benchmark (Sneddon et al. 2011), so reviewers are likely to try it.
- The Discussion's limits paragraph should state this, with the numbers above or after a fix.
- The "fraction of events needing a new dictionary entry" asked for in the TODOs: 0.10-0.13 new species per event in
  the TLBR sol phase at 750-3,000 molecules, and 20-120 per event in the gel.

## Files

- `models/tlbr_{sol,gel}_{L20,L40,L80,L160,x1,x4}.bngl` and `.xml`: the models (XML from BNG2.pl 2.7.2 `writeXML`).
- `probe2.py`: runs the engine in segments of length dt and prints, per segment, events, awake time, new species,
  rule-engine time and the largest aggregate held by any trajectory.
- `probe3.py`: the sol-phase benchmark; adds the bound fraction (mean and standard error over trajectories) and peak RSS,
  and doubles the slot capacity when it overflows.
- `drive.py`: runs `probe2.py` over a list of jobs, each with a hard time limit, writing `logs/run_<model>_w<n>.log`.
- `canon_test.py`: grows one trajectory until its largest aggregate reaches a target size, then times the canonical
  key and the dictionary-entry enumerations of Section 3.
- `logs/`: raw output. `scan1.log` was distorted by the machine sleeping and is superseded by `scan2.log`;
  `run_*.log` hold the per-segment output behind `scan2.log` (the four large sol-phase logs gzipped);
  `sol_x{1,4}_bench.log` are Section 1; `gel_single.log` the single-trajectory gel runs; `nf_*` the single-core NFsim
  runs and `par_*` the 10-process NFsim runs.

## Rerunning

Requirements: the repository installed (`pip install -e .`) with numba and the rbe wheel, NFsim 1.14.3 at
`~/nfsim/bin/NFsim`, and on macOS `caffeinate -i` so that the machine does not sleep. From this folder:

```bash
P=python   # the environment's interpreter
# Sol-phase benchmark (Section 1): xml, trajectories, dt, t_end, awake-time cap (s), sites per kind
caffeinate -i $P -u probe3.py models/tlbr_sol_x1.xml 512 1.0 30 400 900  > logs/sol_x1_bench.log
caffeinate -i $P -u probe3.py models/tlbr_sol_x4.xml 128 0.5 20 600 3600 > logs/sol_x4_bench.log

# Size scan (Section 2): [xml, trajectories, dt, awake cap, hard limit] per job
J=$($P -c "import json; print(json.dumps([[f'models/tlbr_{ph}_L{L}.xml',8,0.2,45,120] for L in (20,40,80,160) for ph in ('sol','gel')]))")
caffeinate -i $P -u drive.py $P probe2.py "$J" > logs/scan2.log
caffeinate -i $P -u drive.py $P probe2.py \
  '[["models/tlbr_gel_x1.xml",1,0.005,500,600],["models/tlbr_gel_L160.xml",1,0.01,300,400]]' > logs/gel_single.log

# Cost breakdown (Section 3): xml, target size of the largest aggregate
$P -u canon_test.py models/tlbr_gel_L160.xml 120
$P -u canon_test.py models/tlbr_gel_L160.xml 230

# NFsim, single core, size scan (CPU seconds per event are in the log)
for ph in sol gel; do for L in 20 40 80 160; do m=${ph}_L$L
  ~/nfsim/bin/NFsim -xml models/tlbr_$m.xml -o logs/nf_$m.gdat -sim $((4000/L*10)) -oSteps 10 -seed 7 -cb -bscb > logs/nf_$m.log 2>&1
done; done
# NFsim, 10 processes (whole-machine rate = total events / slowest process's CPU time)
for m in sol_x1 sol_x4 gel_x1 gel_x4; do T=40; [ $m = gel_x4 ] && T=10
  for i in 0 1 2 3 4 5 6 7 8 9; do
    caffeinate -i ~/nfsim/bin/NFsim -xml models/tlbr_$m.xml -o logs/par_${m}_$i.gdat -sim $T -oSteps 4 -seed $((100+i)) -cb -bscb > logs/par_${m}_$i.log 2>&1 &
  done; wait
done
```

`drive.py` writes its per-job logs next to the probe script; move them into `logs/` afterwards.

## Addendum (4 November 2026): the same models on one machine, with the graph store

Added by the release lane, not part of the run above. Remedy 3 of the list above is the graph store,
`ezgillespz.nf.gstore` (`docs/IMPLEMENTATION_GUIDE.md` §4.9). It and NFsim 1.14.3 were run on
these twelve models, unmodified, on one machine (Ryzen 7 9700X, 16 threads, RTX 5070 Ti;
VERDICT PASS; gstore kernel on package
f7d3a54). NFsim: the faster of `-cb` and `-cb -bscb`, its own CPU time; gstore: wall time; burn-in 5 / k_off, window
min(2e5 NFsim events, 120 s), best of 3 seeds. Million events per second:

| model | molecules | NFsim, 1 process | gstore, 1 thread | ratio | NFsim, 16 processes | gstore, GPU | ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| sol_L20 | 50 | 0.667 | 0.994 | 1.49 | 4.75 | 70.4 | 14.8 |
| sol_L40 | 100 | 0.660 | 0.995 | 1.51 | 4.92 | 60.1 | 12.2 |
| sol_L80 | 200 | 0.638 | 0.987 | 1.55 | 4.71 | 54.5 | 11.6 |
| sol_L160 | 400 | 0.628 | 0.987 | 1.57 | 4.66 | 51.2 | 11.0 |
| sol_x1 | 750 | 0.575 | 0.966 | 1.68 | 4.30 | 49.3 | 11.5 |
| sol_x4 | 3,000 | 0.518 | 0.979 | 1.89 | 2.46 | 42.3 | 17.2 |
| gel_L20 | 50 | 0.823 | 0.751 | 0.91 | 6.12 | 53.9 | 8.8 |
| gel_L40 | 100 | 0.627 | 0.696 | 1.11 | 4.73 | 40.7 | 8.6 |
| gel_L80 | 200 | 0.464 | 0.628 | 1.35 | 3.71 | 30.4 | 8.2 |
| gel_L160 | 400 | 0.313 | 0.544 | 1.74 | 2.48 | 24.5 | 9.9 |
| gel_x1 | 750 | 0.193 | 0.477 | 2.47 | 1.61 | 20.6 | 12.8 |
| gel_x4 | 3,000 | 0.057 | 0.313 | 5.49 | 0.400 | 13.1 | 32.6 |

The bound fraction, largest complex, free molecules and bonds showed no disagreement with NFsim (19 trajectories per
point; largest |z| 2.12 over the 27 points of the run, bar 3.91, family-wise 1 %). Per trajectory, gstore and NFsim are
level on the smallest gel (0.91x at 50 molecules) and gstore pulls ahead as the gel grows (5.5x at 3,000); the GPU's gain
is the ensemble's. More rows (ft_tlbr, the other corpus gelation models), the GPU walker counts and the caveats:
`docs/RESULTS.md` §20.
