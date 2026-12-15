"""
Example 10: a growing population, both daughters kept (ezgillespz.growth_we).

A cell cycle with an exact answer: a phase advances at rate k = 1 and the cell divides when the phase reaches K = 4,
both daughters starting again at phase 0. The generation time is Erlang(4, 1), so the population grows at
Lambda = 2^(1/4) - 1 = 0.18921 per unit time (Euler-Lotka). SplitGrowthEngine keeps both daughters at every division
(the first daughter in the mother's slot, the second run on from its birth time); LineageWE resamples the growing
population back to M cells per phase bin each iteration and estimates Lambda from the weight it gained.

With --device gpu the first segment is also run on the CPU from the same seeds: every cell, birth time and lineage is
identical.

    python examples/10_population_growth.py [--device gpu] [--M 40] [--iterations 300]
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import ezgillespz as gg
from ezgillespz.growth_we import SplitGrowthEngine, LineageWE

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu")
ap.add_argument("--M", type=int, default=40)
ap.add_argument("--iterations", type=int, default=300)
args = ap.parse_args()

K = 4
NET = """begin species
1 Cell() 1
2 Ph() 0
end species
begin reactions
1 1 1,2 1.0
end reactions
begin groups
1 Phase 2
end groups
"""


def split(x, rng):                                       # both daughters restart the cycle
    x1 = x.copy()
    x1[1] = 0
    return x1, x1.copy()


model = gg.NetModel(NET, "erlang_cycle")
gg.prepare(model, 200)
eng = SplitGrowthEngine(model, mass="Phase", m_ref=1, divide_at=K, split=split, device=args.device)

out = eng.segment_split(gg.tile(model.x0, 1000), seed=1, tau=10.0)
print("1000 cells for t = 10 on the %s: %d cells at the end (%d divisions, %d batches)"
      % (args.device, len(out["X"]), int(out["divisions"].sum()), out["batches"]))
if args.device == "gpu":
    ref = SplitGrowthEngine(model, mass="Phase", m_ref=1, divide_at=K, split=split, device="cpu").segment_split(
        gg.tile(model.x0, 1000), seed=1, tau=10.0)
    same = all(np.array_equal(out[k], ref[k]) for k in ("X", "events", "root", "parent", "birth", "gen"))
    print("    GPU = CPU, every cell and lineage: %s" % same)

t0 = time.time()
w = LineageWE(eng, pcoord=[0, 1], edges=np.arange(1, K), tau=1.0, M=args.M, measure="pop", seed=3)
for _ in range(args.iterations):
    w.step()
g = np.array(w.log_growth[50:])
nb = 25
b = g[: len(g) // nb * nb].reshape(nb, -1).mean(1)
lam = 2 ** (1 / K) - 1
print("LineageWE, M = %d per phase bin, %d iterations (%.1f s): Lambda = %.5f +- %.5f   exact %.5f"
      % (args.M, args.iterations, time.time() - t0, g.mean(), b.std(ddof=1) / np.sqrt(nb), lam))
