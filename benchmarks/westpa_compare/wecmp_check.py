"""Do the two loops give the same answer? Weighted means of every species at the end of each iteration, from a WESTPA
run's west.h5 (bngsim propagator) and from our loop on the same case with the same bins, over several seeds.

  python wecmp_check.py RUN_DIR cases/exmisa_x1.npz --bins 100 [--seeds 4]

One WESTPA run against a few of ours says little: see docs/RESULTS.md §16 for what the recorded single-run check
showed and for the repeat with many runs.
"""
import argparse, os, sys, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
import numpy as np, h5py
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                  # benchmarks/: _paths puts the repository on sys.path
from _paths import ROOT, RESULTS
OUT = os.path.join(RESULTS, "westpa_compare")              # cases, plain trajectories, our runs
from ezgillespz import network as nbm
from ezgillespz import weighted_ensemble as we


class HashBins:
    def __init__(self, nbins):
        self.nbins = int(nbins)

    def assign(self, pc):
        return pc[:, 0].astype(np.int64) % self.nbins


ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("case")
ap.add_argument("--bins", type=int, default=100)
ap.add_argument("--events", type=float, default=5000.0)
ap.add_argument("--seeds", type=int, default=4)
args = ap.parse_args()
case = np.load(args.case, allow_pickle=True)
m = nbm.NetModel(open(str(case["net"])).read(), str(case["name"]))
tau = float(case["tau_e"]) * args.events / 5000.0
ref = []
with h5py.File(os.path.join(args.run, "west.h5"), "r") as f:
    n = 1
    while "iterations/iter_%08d/auxdata/final_state" % n in f:
        g = f["iterations/iter_%08d" % n]
        w = g["seg_index"]["weight"]; X = g["auxdata/final_state"][:]
        if len(w) != len(X) or abs(w.sum() - 1) > 1e-6:
            break
        ref.append(w @ X); n += 1
ref = np.array(ref); iters = len(ref)
ours = []
with np.errstate(over="ignore"):
    for s in range(args.seeds):
        sim = we.WeightedEnsemble(m, case["W"], HashBins(args.bins), 100, tau, device="cpu", start=case["x_start"], seed=100 + s, engine="compact" if m.ns > 64 else "auto")
        rows = []
        for _ in range(iters):
            sim.step()
            X = sim.ens.dense()                     # after resampling: weights sim.w
            rows.append(sim.w @ X)
        ours.append(rows)
ours = np.array(ours); mean = ours.mean(0); se = ours.std(0, ddof=1) / np.sqrt(args.seeds)
big = np.argsort(-ref[-1])[:6]
print("weighted mean copy number at the end of each iteration: WESTPA + bngsim (one run) | our loop (mean of %d runs, with the run-to-run spread of one run)" % args.seeds)
for it in range(iters):
    print("  iteration %d: " % (it + 1) + "; ".join("%s %.2f | %.2f (spread %.2f)" % (m.species[j], ref[it, j], mean[it, j], ours[:, it, j].std(ddof=1)) for j in big))
