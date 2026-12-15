"""
Example 4: a weighted-ensemble run that estimates a rare transition rate, checked against the exact answer.

The Schlogl model is bistable: from the lower state (X near 82) the system reaches the upper state (X >= 400) on
average once every ~50,000 time units, about 3e7 reaction events by brute force. Weighted ensemble (Huber & Kim 1996;
WESTPA) splits walkers that move up and merges walkers that pile up, so the flux into the target is estimated with
far less simulation. Walkers that reach the target are recycled to the start; the weight they carry per iteration is
the flux, and tau / flux is the mean first-passage time.

Because the chain has one species, the exact flux is computed from the transition matrix of one segment.

    python examples/04_weighted_ensemble_schlogl.py                 # CPU
    python examples/04_weighted_ensemble_schlogl.py --device gpu
"""
import argparse, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "validation"))
import numpy as np
import ezgillespz as gg
from ezgillespz import weighted_ensemble as we
from we_validate import schlogl_exact                       # exact flux per iteration from the chain's matrix exponential

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu", choices=("cpu", "gpu"))
ap.add_argument("--engine", default="generated", help="auto, generated, compact, species-centred, reaction-centred")
ap.add_argument("--runs", type=int, default=4)
ap.add_argument("--iterations", type=int, default=200)
args = ap.parse_args()

model = gg.load_net("schlogl")
tau, x_start, x_target, burn_in = 0.25, 82, 400, 60
exact_flux, mfpt = schlogl_exact(tau, x_start, x_target, args.iterations)
exact = exact_flux[burn_in:].mean()
print("exact: mean first-passage time %.4g time units, flux per iteration %.4e" % (mfpt, exact))

estimates = []
for run in range(args.runs):
    t0 = time.time()
    sim = we.WeightedEnsemble(
        model,
        pcoord=[[1.0]],                                     # progress coordinate: 1 x (count of X); or a list of group names
        bins=we.RectBins([np.arange(100.0, x_target, 10.0)]),   # interior bin edges along each dimension
        target_count=24,                                    # walkers kept in every occupied bin
        tau=tau,                                            # segment length
        target=lambda pc: pc[:, 0] >= x_target,             # walkers to recycle (their weight is the flux)
        engine=args.engine, device=args.device, seed=100 + run)
    sim.run(args.iterations)
    f = float(np.mean(sim.flux[burn_in:]))
    estimates.append(f)
    print("run %d: flux %.4e (%+.0f%%), up to %d walkers, %.1e events, engine %s, %.0f s"
          % (run + 1, f, 100 * (f / exact - 1), max(sim.n_walkers), sum(sim.events), sim.engine.kind, time.time() - t0))

m, se = np.mean(estimates), np.std(estimates, ddof=1) / math.sqrt(len(estimates))
print("\nweighted ensemble: flux %.4e +- %.1e (exact %.4e, %+.1f%%); mean first-passage time %.4g (exact %.4g)"
      % (m, se, exact, 100 * (m / exact - 1), tau / m, mfpt))
print("time spent in each part of an iteration (last run):", {k: round(v, 2) for k, v in sim.timing.items()})
