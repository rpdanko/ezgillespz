"""
Example 14: the derivative of a rare-event flux with respect to every rate constant, from the same weighted-ensemble
run as the flux (`ezgillespz.we_score`).

Each walker carries its path score S_g = N_g - integral of a_g dt for each parameter group g (N_g: firings of the
group's reactions, a_g: their propensity). For mass action, E[S_g f(path)] = d E[f] / d ln k_g, so the walkers that
reach the target give the flux's gradient beside the flux. The walkers themselves are exactly those of a plain
WeightedEnsemble with the same seed: the score only adds columns.

Part 1 checks the estimator on a case with an exact answer (immigration-death, plain segment). Part 2 is example 4's
Schlogl run with the score on: d ln(flux) / d ln k for the model's four reactions, with a standard error over runs.
When cost matters more than one-run convenience, central finite differences of plain runs are cheaper (the module's
docstring gives the measured costs).

    python examples/15_score_gradient.py                 # CPU
    python examples/15_score_gradient.py --device gpu    # CUDA (not Metal)
"""
import argparse, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import ezgillespz as gg
from ezgillespz import weighted_ensemble as we
from ezgillespz.network import NetModel, choose_scale
from ezgillespz.score_kernel import CpuEngineGS
from ezgillespz.we_score import ScoreWeightedEnsemble

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu", choices=("cpu", "gpu"))
ap.add_argument("--runs", type=int, default=4)
ap.add_argument("--iterations", type=int, default=150)
args = ap.parse_args()

# ---- part 1: immigration-death from 0, E[X_T] = (k/d)(1 - e^{-dT}); its derivatives in ln k and ln d are exact
k, d, T, N = 8.0, 0.5, 2.0, 200000
net = ("begin parameters\n 1 k %r\n 2 d %r\nend parameters\nbegin species\n 1 X() 0\nend species\n"
       "begin reactions\n 1 0 1 k\n 2 1 0 d\nend reactions\nbegin groups\n 1 Xtot 1\nend groups\n" % (k, d))
m = NetModel(net, "immigration_death")
choose_scale(m, T, 6, rounding="ignore")
o = CpuEngineGS(m, groups=[0, 1]).segment(gg.tile(m.x0, N), 1, T)  # groups[q] = parameter of reaction q
x, S = o["X"][:, 0].astype(float), o["SC"]
mean = k / d * (1 - math.exp(-d * T))
exact = [mean, -mean + k * T * math.exp(-d * T)]
est, se = (S * x[:, None]).mean(0), (S * x[:, None]).std(0, ddof=1) / math.sqrt(N)
print("part 1, immigration-death, %d walkers: E[X_T] %.4f (exact %.4f)" % (N, x.mean(), mean))
for name, e, s, ex in zip(("ln k", "ln d"), est, se, exact):
    print("  d E[X_T] / d %s: score %.4f +- %.4f, exact %.4f" % (name, e, s, ex))

# ---- part 2: example 4's Schlogl weighted ensemble, the flux and its gradient from the same runs
model = gg.load_net("schlogl")
tau, x_target, burn_in = 0.25, 400, 50
print("\npart 2, Schlogl to X >= %d: %d runs of %d iterations, device %s" % (x_target, args.runs, args.iterations, args.device))
flux, grad = [], []
for run in range(args.runs):
    t0 = time.time()
    sim = ScoreWeightedEnsemble(
        model, pcoord=[[1.0]], bins=we.RectBins([np.arange(100.0, x_target, 10.0)]), target_count=24, tau=tau,
        target=lambda pc: pc[:, 0] >= x_target, engine="generated", device=args.device, seed=100 + run,
        max_launch_events=2e8,                            # launches cut by events, so CPU and GPU walk alike
        score=np.arange(model.nr))                        # one parameter per reaction
    sim.run(args.iterations)
    f = float(np.mean(sim.flux[burn_in:]))
    g = np.mean(sim.dflux[burn_in:], axis=0)
    flux.append(f); grad.append(g)
    print("run %d: flux %.4e, d flux / d ln k %s, %.1e events, %.0f s"
          % (run + 1, f, " ".join("%+.2e" % v for v in g), sum(sim.events), time.time() - t0))
flux, grad = np.array(flux), np.array(grad)
rel = grad / flux.mean()
print("\nflux %.4e +- %.1e" % (flux.mean(), flux.std(ddof=1) / math.sqrt(len(flux))))
for q in range(model.nr):
    print("  d ln(flux) / d ln k_%d: %+.2f +- %.2f" % (q, rel[:, q].mean(), rel[:, q].std(ddof=1) / math.sqrt(len(flux))))
print("(full-history score: unbiased, but its variance grows with the run's length - see ezgillespz/we_score.py)")
