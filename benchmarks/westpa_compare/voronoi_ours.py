"""Our loop with WEBNG's adaptive Voronoi binning: progress coordinate (Atot, Btot), 100 walkers per bin, up to 300
centres, one new centre per iteration, segments of tau = 100, from the model's initial state (WEBNG's gene-switch run).

  python voronoi_ours.py --runs 64 --iters 30 --out ours_vor.npz          many runs: weighted distributions for the check
  python voronoi_ours.py --runs 1 --iters 330 --timing                    one long run: time per iteration as the ensemble grows

The case file comes from wecmp_prep.py (results/westpa_compare/cases/exmisa_x1.npz).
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

ap = argparse.ArgumentParser()
ap.add_argument("--case", default=os.path.join(OUT, "cases", "exmisa_x1.npz"))
ap.add_argument("--obs", default="Atot,Btot")
ap.add_argument("--runs", type=int, default=64)
ap.add_argument("--seed0", type=int, default=1)
ap.add_argument("--iters", type=int, default=30)
ap.add_argument("--per-bin", type=int, default=100)
ap.add_argument("--max-centers", type=int, default=300)
ap.add_argument("--device", default="cpu")
ap.add_argument("--timing", action="store_true")
ap.add_argument("--out", default=os.path.join(OUT, "ours_vor.npz"))
args = ap.parse_args()
case = np.load(args.case, allow_pickle=True)
m = nbm.NetModel(open(str(case["net"])).read(), str(case["name"]))
obs = args.obs.split(",")
pc0 = np.array([m.groups[o] for o in obs]) @ case["x_start"]
tau = float(case["tau_e"])
print("%s: adaptive Voronoi on %s, start %s, tau %g, %d walkers per bin, up to %d centres; device %s, CPU threads %d"
      % (case["name"], ",".join(obs), pc0.tolist(), tau, args.per_bin, args.max_centers, args.device, nb.get_num_threads()))
H = np.zeros((args.runs, args.iters, len(obs), 128))           # weighted histogram of each coordinate at the end of each iteration
NW = np.zeros((args.runs, args.iters), np.int64)
t_all = time.time()
with np.errstate(over="ignore"):
    for r in range(args.runs):
        bins = we.AdaptiveVoronoiBins([pc0], max_centers=args.max_centers)
        sim = we.WeightedEnsemble(m, obs, bins, args.per_bin, tau, engine="generated", device=args.device, seed=args.seed0 + r)
        t_prev = time.perf_counter(); ev_prev = 0
        for it in range(args.iters):
            T0 = dict(sim.timing)
            sim.step()
            pc = np.clip(sim.last["pcoord"].astype(np.int64), 0, 127); w = sim.last["weights"]
            for d in range(len(obs)):
                H[r, it, d] = np.bincount(pc[:, d], weights=w, minlength=128)
            NW[r, it] = sim.n_walkers[-1]
            if args.timing:
                now = time.perf_counter(); dt = now - t_prev; t_prev = now
                part = {k: 1e3 * (sim.timing[k] - T0.get(k, 0.0)) for k in sim.timing}
                if it < 3 or (it + 1) % 10 == 0:
                    print("  iteration %3d: %6d walkers, %d centres, %.2e events: %8.1f ms (kernel %.1f, bins %.1f, resampling %.1f of which new centre %.2f, gathering %.1f); %.1f million events/s"
                          % (it + 1, sim.n_walkers[-1], bins.nbins, sim.events[-1], 1e3 * dt, part["kernel"], part["pcoord_bins"], part["resample"], part["bin_update"], part["gather"], sim.events[-1] / dt / 1e6))
        if not args.timing and (r + 1) % 8 == 0:
            print("  %d runs done (%.0f s)" % (r + 1, time.time() - t_all))
np.savez(args.out, H=H, NW=NW, obs=np.array(obs))
print("wrote %s (%.0f s)" % (args.out, time.time() - t_all))
