"""
Example 3: which kernel is fastest for my network?

Times every kernel that applies on a short segment from an evolved ensemble (independent walkers run for a few
segments first: states far from the initial one are what a weighted-ensemble run spends its time on, and they
behave differently). The weighted-ensemble driver does the same automatically (engine="auto").

Rules of thumb from the RTX 5060 measurements (docs/RESULTS.md):
    up to ~350 reactions   generated-code kernel (registers only): 3-7x the general kernels on the GPU
    larger networks        compact kernel; the species-centred one is close for some models
    reaction-centred       only for small networks; its per-walker memory grows with the reaction count

    python examples/03_choose_a_kernel.py --model Motivating_example
    python examples/03_choose_a_kernel.py --model fceri_ji --device gpu --walkers 64000
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import ezgillespz as gg
from ezgillespz import compact_kernel as ck
from ezgillespz import weighted_ensemble as we

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Motivating_example")
ap.add_argument("--device", default="cpu", choices=("cpu", "gpu"))
ap.add_argument("--walkers", type=int, default=2000)
ap.add_argument("--events", type=float, default=1000)
ap.add_argument("--evolve", type=int, default=5, help="segments run before timing")
ap.add_argument("--all", action="store_true", help="time every kernel that can run the model")
args = ap.parse_args()

model = gg.load_net(args.model)
tau = gg.prepare(model, args.events)
print("%s: %d species, %d reactions, functional rate laws: %s" % (model.name, model.ns, model.nr, model.has_functions))

# An evolved ensemble, made on the CPU with the compact kernel.
evolve = gg.make_engine(model, "compact", "cpu")
pool = evolve.segment(gg.tile(model.x0, 256), seed=1, tau=tau * args.evolve)["X"]
present = int((pool > 0).sum(1).max())
X = np.ascontiguousarray(pool[np.arange(args.walkers) % len(pool)])
print("evolved for %d segments; at most %d species present per walker" % (args.evolve, present))

# The candidates the weighted-ensemble driver would time for this model and device: the generated kernel only where it
# compiles quickly and can win (<= 400 reactions on the GPU, <= 130 on the CPU), only generated and compact for
# functional rate laws, the reaction-centred kernel only for small networks on the CPU. --all times every kernel.
kinds = list(gg.ENGINES) if args.all else we.candidates(model, args.device)
rates = {}
for kind in kinds:
    if kind != "compact" and model.has_functions and kind != "generated":
        continue                                                                          # only these two evaluate functions
    cap = ck.capacity_for(present, model.ns, 2.0) if kind == "compact" else None
    t0 = time.perf_counter()
    eng = gg.make_engine(model, kind, args.device, capacity=cap)
    eng.segment(X[:64], seed=2, tau=tau / 50)                                             # compile and warm up
    built = time.perf_counter() - t0
    best = None
    for rep in range(2):
        o = eng.segment(X, seed=3 + rep, tau=tau)
        r = o["events"].sum() / o["seconds"]
        best = r if best is None else max(best, r)
    rates[kind] = best
    print("    %-17s %8.1f million events/s   (set-up and compile %.1f s)" % (kind, best / 1e6, built))
win = max(rates, key=rates.get)
print("fastest here: %s" % win)
