"""Our weighted-ensemble loop on a comparison case that is a plain network (the gene switch): same starting state,
same segment length, same artificial bins as the WESTPA runs. (The rule-based cases were run with
benchmarks/we_rule_bench.py on the CPU, limited to the same 2 threads.)

  python benchmarks/westpa_compare/wecmp_ours.py results/westpa_compare/cases/exmisa_x1.npz --bins 10,100,300 [--device cpu|gpu]
"""
import argparse, os, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                  # benchmarks/: _paths puts the repository on sys.path
from _paths import ROOT, RESULTS
OUT = os.path.join(RESULTS, "westpa_compare")              # cases, plain trajectories, our runs
import numba as nb
from ezgillespz import network as nbm
from ezgillespz import weighted_ensemble as we


class HashBins:
    def __init__(self, nbins):
        self.nbins = int(nbins)

    def assign(self, pc):
        return pc[:, 0].astype(np.int64) % self.nbins


ap = argparse.ArgumentParser()
ap.add_argument("case")
ap.add_argument("--bins", default="10,100,300")
ap.add_argument("--events", type=float, default=5000.0)
ap.add_argument("--device", default="cpu")
ap.add_argument("--warm", type=int, default=8)
ap.add_argument("--iterations", type=int, default=10)
args = ap.parse_args()
case = np.load(args.case, allow_pickle=True)
m = nbm.NetModel(open(str(case["net"])).read(), str(case["name"]))
tau = float(case["tau_e"]) * args.events / 5000.0
print("%s: %d species, %d reactions; segment length %g; device %s; CPU threads %d" % (case["name"], m.ns, m.nr, tau, args.device, nb.get_num_threads()))
with np.errstate(over="ignore"):
    for nbins in [int(v) for v in args.bins.split(",")]:
        sim = we.WeightedEnsemble(m, case["W"], HashBins(nbins), 100, tau, device=args.device, start=case["x_start"], seed=3)
        sim.run(args.warm)
        for q in sim.timing:
            sim.timing[q] = 0.0
        n0 = len(sim.flux); t0 = time.perf_counter()
        sim.run(args.iterations)
        wall = time.perf_counter() - t0
        ev = sum(sim.events[n0:]); nw = float(np.mean(sim.n_walkers[n0:]))
        print("  %6.0f walkers, %5.0f events per walker [%s]: %8.2f ms per iteration (kernel %.2f); whole loop %.1f million events/s"
              % (nw, ev / args.iterations / nw, sim.engine.kind, 1e3 * wall / args.iterations, 1e3 * sim.timing["kernel"] / args.iterations, ev / wall / 1e6))
