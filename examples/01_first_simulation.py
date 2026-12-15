"""
Example 1: simulate an ensemble of walkers with one kernel.

Loads the ExMISA gene switch (8 species, 16 reactions; the model WEBNG ships with), picks a segment length and the
fixed-point scale, runs 4,000 independent walkers from the initial state for one segment, and prints what came back.

    python examples/01_first_simulation.py                 # CPU, all threads
    python examples/01_first_simulation.py --device gpu    # NVIDIA GPU
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import ezgillespz as gg

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu", choices=("cpu", "gpu"))
ap.add_argument("--walkers", type=int, default=4000)
ap.add_argument("--model", default="exmisa", help="a .net file, or a name from the models folder")
args = ap.parse_args()

# 1. Read the network. NetModel accepts the .net files BioNetGen writes (generate_network({overwrite=>1})).
model = gg.load_net(args.model)
print("%s: %d species, %d reactions" % (model.name, model.ns, model.nr))
print("species:", ", ".join(model.species[:8]), "..." if model.ns > 8 else "")

# 2. Segment length and fixed-point scale. Every kernel stores rates as 64-bit integers in units of 2^-bits per time
#    unit; prepare() runs a short CPU pilot, finds the largest total rate, and leaves headroom so nothing overflows.
tau = gg.prepare(model, target_events=2000)
print("segment length tau = %.4g; fixed point 2^%d (rate constants rounded by at most %.1e, relative)"
      % (tau, model.scale_bits, model.rate_rounding))

# 3. An engine, and one segment for every walker. Rows of X are walkers; columns are species counts.
eng = gg.make_engine(model, "compact", args.device)
X0 = gg.tile(model.x0, args.walkers)
eng.segment(X0[:64], seed=0, tau=tau / 100)                 # the first call compiles the kernel (a few seconds)
t0 = time.perf_counter()
out = eng.segment(X0, seed=1, tau=tau)
wall = time.perf_counter() - t0

X, ev = out["X"], out["events"]
print("\n%d walkers, %.0f events each on average, %.2f s (%.1f million events/s)"
      % (len(X), ev.mean(), wall, ev.sum() / wall / 1e6))
if (ev < 0).any():
    print("some walkers were flagged:", sorted(set(ev[ev < 0].tolist())), "(see docs/IMPLEMENTATION_GUIDE.md, 'Flags')")
for s in range(model.ns):
    print("    %-12s mean %8.3f   sd %8.3f   min %4d   max %4d" % (model.species[s], X[:, s].mean(), X[:, s].std(), X[:, s].min(), X[:, s].max()))

# The same seed gives the same walkers again: the run is reproducible bit for bit.
again = eng.segment(X0, seed=1, tau=tau)
print("\nsame seed again, identical result:", bool((again["X"] == X).all()))
