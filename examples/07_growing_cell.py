"""
Example 7: a cell that grows and divides, exactly (ezgillespz.growth).

models/growing_cell.net is a birth-death cell: a protein P made at a rate proportional to the cell's volume and
degraded, pairing into a dimer D at a rate inversely proportional to it. The cell's mass is its protein, M = P + 2 D, its
volume V = M / 40. It divides at the event that brings M to 80: P and D split binomially, and each walker follows one
daughter (a lineage, as in a mother machine).

Every rate is its value at the current volume at every instant -- the volume is not held at a level over a step, and
the division happens at the event that crosses the threshold, not at the end of a step. The walkers are reproducible
from their seeds, and the GPU gives the CPU's walkers exactly.

    python examples/07_growing_cell.py [--device gpu] [--walkers N] [--time T]
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import ezgillespz as gg
from ezgillespz.growth import GrowthEngine

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu")
ap.add_argument("--walkers", type=int, default=4096)
ap.add_argument("--time", type=float, default=20.0)
args = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
model = gg.load_net(os.path.join(here, "..", "models", "growing_cell.net"))
gg.prepare(model, 500)                                   # the fixed-point scale, at the birth mass
X = gg.tile(model.x0, args.walkers)
eng = GrowthEngine(model, mass="Mass", m_ref=40, divide_at=80, device=args.device)
out = eng.segment(X, seed=1, tau=args.time)
d = out["divisions"]
print("growing_cell: %d walkers for t = %g on the %s; %.0f events per walker, %.2f s"
      % (args.walkers, args.time, args.device, out["events"].mean(), out["seconds"]))
print("    divisions per lineage   mean %.3f   min %d   max %d" % (d.mean(), d.min(), d.max()))
print("    mean doubling time      %.3f" % (args.time / d.mean()))
for k, nm in enumerate(model.species):
    print("    %-6s mean %8.3f   sd %7.3f" % (nm, out["X"][:, k].mean(), out["X"][:, k].std()))
print("    mass   mean %8.3f   (launches %d: a walker stops only to divide or to change its rate tables)"
      % (out["mass"].mean(), out["launches"]))
again = eng.segment(X, seed=1, tau=args.time)
print("same seed again, identical lineages: %s" % bool((again["X"] == out["X"]).all() and (again["divisions"] == d).all()))
