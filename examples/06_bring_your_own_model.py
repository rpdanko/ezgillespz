"""
Example 6: your own network in a weighted-ensemble run.

Everything the kernels need comes from a BioNetGen .net file. From a .bngl model, BioNetGen writes one with
    generate_network({overwrite=>1})
(or `BNG2.pl model.bngl`). Groups (observables) in the file can be used as progress coordinates by name.

Here the network is written inline: a toggle switch of two mutually repressing genes, with a functional rate law
(Hill repression) and observables A_tot and B_tot. The run estimates the probability of being in the B-high state
by weighted ensemble over a two-dimensional progress coordinate (A_tot, B_tot).

    python examples/06_bring_your_own_model.py [--device gpu]
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import ezgillespz as gg
from ezgillespz import weighted_ensemble as we

NET = """
# Toggle switch: A and B repress each other's production (Hill functions of observables).
begin parameters
    1 k0  30.0
    2 K   20.0
    3 n   2
    4 kd  1.0
end parameters
begin species
    1 A() 25
    2 B() 2
end species
begin functions
    1 prodA() k0/(1+(B_tot/K)^n)
    2 prodB() k0/(1+(A_tot/K)^n)
end functions
begin reactions
    1 0 1 prodA
    2 0 2 prodB
    3 1 0 kd
    4 2 0 kd
end reactions
begin groups
    1 A_tot 1
    2 B_tot 2
end groups
"""

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu", choices=("cpu", "gpu"))
ap.add_argument("--iterations", type=int, default=60)
args = ap.parse_args()

model = gg.NetModel(NET, "toggle")
print("%s: %d species, %d reactions, %d functional rate expressions; groups: %s"
      % (model.name, model.ns, model.nr, model.nfn, ", ".join(model.groups)))

edges = np.arange(4.0, 40.0, 4.0)                     # the same interior edges on both axes: 10 x 10 bins
sim = we.WeightedEnsemble(model, pcoord=["A_tot", "B_tot"], bins=we.RectBins([edges, edges]), target_count=8,
                          tau=0.5, engine="auto", device=args.device, seed=1, verbose=True)
t0 = time.time()
history = sim.run(args.iterations, observe=lambda s: (s.last["pcoord"].copy(), s.last["weights"].copy()))
print("%d iterations in %.0f s; engine %s; %d walkers at the end; %.2e events in all"
      % (args.iterations, time.time() - t0, sim.engine.kind, sim.n_walkers[-1], sum(sim.events)))

# Probability of the B-high state (B_tot > 30 and A_tot < 10), averaged over the second half of the run.
p = [w[(pc[:, 1] > 30) & (pc[:, 0] < 10)].sum() for pc, w in history[len(history) // 2:]]
print("P(B high, A low) = %.3e (mean over iterations %d-%d)" % (np.mean(p), len(history) // 2 + 1, len(history)))
pc, w = history[-1]
print("weights sum to %.6f; occupied bins now: %d" % (w.sum(), len(np.unique(sim.bins.assign(pc)))))
