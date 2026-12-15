"""
Validation of the weighted-ensemble loop against exact answers.

  1. Birth-death process from A = 0. The count is exactly Poisson at every time, so the probability
     of a large count at time T is known in closed form down to 1e-13.
  2. Schlogl model (one species, bistable, reactions with two and three identical reactants and one
     with none). The chain is one-dimensional, so the flux into the upper state, with walkers
     recycled to the lower state, is computed exactly iteration by iteration from the transition
     matrix over one segment. Its inverse is the mean first-passage time (about 50,000 time units,
     3e7 reaction events per transition by brute force).

Each test runs several independent weighted-ensemble simulations per engine and compares their mean
with the exact value.

Run:  python we_validate.py [--device cpu|gpu] [--engines generated,compact,...] [--quick]
"""
import argparse, math, os, sys, time, warnings
import numpy as np
from _paths import ROOT, RESULTS
from ezgillespz import network as nbm
from ezgillespz import weighted_ensemble as we

HERE = os.path.dirname(os.path.abspath(__file__))


def expm(A):
    """Matrix exponential by scaling and squaring with a Taylor series (the matrices here are small and well behaved)."""
    k = max(0, int(math.ceil(math.log2(max(np.abs(A).sum(1).max(), 1e-300)))) + 4)
    B = A / 2.0 ** k
    E = np.eye(len(A)); term = np.eye(len(A))
    for j in range(1, 13):
        term = term @ B / j
        E = E + term
    for _ in range(k):
        E = E @ E
    return E


def poisson_tail(a, lam):
    """P(N >= a) for a Poisson variable with mean lam, summed directly so that tiny tails keep their precision."""
    total, k = 0.0, a
    while True:
        t = math.exp(-lam + k * math.log(lam) - math.lgamma(k + 1))
        total += t
        if t < 1e-18 * total or k > a + 2000:
            return total
        k += 1


def schlogl_exact(tau, x0, x_target, n_iter, N=1000):
    """Exact per-iteration flux into x >= x_target with recycling to x0, checked at segment ends."""
    k1, k2, k3, k4 = 0.015, 1.6666666666666667e-05, 200.0, 3.5
    x = np.arange(N + 1.0)
    b = k1 * x * (x - 1) + k3; d = k2 * x * (x - 1) * (x - 2) + k4 * x; b[N] = 0
    Q = np.zeros((N + 1, N + 1))
    Q[np.arange(N), np.arange(1, N + 1)] = b[:N]
    Q[np.arange(1, N + 1), np.arange(N)] = d[1:]
    Q[np.arange(N + 1), np.arange(N + 1)] = -Q.sum(1)
    P = expm(Q * tau)
    p = np.zeros(N + 1); p[x0] = 1.0; flux = np.empty(n_iter)
    for k in range(n_iter):
        p = p @ P
        flux[k] = p[x_target:].sum(); p[x_target:] = 0.0; p[x0] += flux[k]
    nt = np.arange(N + 1) < x_target
    steps = np.linalg.solve(np.eye(nt.sum()) - P[np.ix_(nt, nt)], np.ones(nt.sum()))[x0]
    return flux, steps * tau


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--engines", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tests", default="birth,schlogl")
    ap.add_argument("--runs", type=int, default=None, help="independent runs per engine (default 32 for birth-death, 16 for Schlogl)")
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_we_validate.txt"))
    args = ap.parse_args()
    say = nbm.Tee(args.out)
    kinds = args.engines.split(",") if args.engines else (["generated", "compact", "reaction-centred"] if args.device == "cpu" else ["generated", "compact", "species-centred"])
    say("Weighted-ensemble validation, device %s, engines %s" % (args.device, ", ".join(kinds)))

    if "birth" in args.tests:
        model = nbm.NetModel(open(os.path.join(ROOT, "models", "birth_death.net")).read(), "birth_death")
        T, tau, R = 5.0, 0.1, args.runs or (8 if args.quick else 32)
        lam = 20.0 * (1 - math.exp(-T)); levels = (30, 40, 50, 60)
        exact = np.array([poisson_tail(a, lam) for a in levels])
        say("\n=== Birth-death, probability of a count of at least a at time %g (exact: Poisson with mean %.4f)" % (T, lam))
        say("    %d independent runs per engine, %d iterations each, bins 2 wide from 22 to 70, 32 walkers per bin" % (R, int(round(T / tau))))
        for kind in kinds:
            est = np.zeros((R, len(levels))); t0 = time.time(); nw = 0; evs = 0
            for r in range(R):
                sim = we.WeightedEnsemble(model, [[1.0]], we.RectBins([np.arange(22.5, 70, 2.0)]), 32, tau, engine=kind, device=args.device, seed=100 + r)
                sim.run(int(round(T / tau)))
                pc, w = sim.last["pcoord"][:, 0], sim.last["weights"]
                est[r] = [w[pc >= a].sum() for a in levels]; nw = max(nw, sim.n_walkers[-1]); evs += sum(sim.events)
            mean, se, med = est.mean(0), est.std(0, ddof=1) / math.sqrt(R), np.median(est, 0)
            say("    %-17s (%.0f s, up to %d walkers, %.1e events in all runs)" % (kind, time.time() - t0, nw, evs))
            for a, ex, m_, s_, md in zip(levels, exact, mean, se, med):
                say("        P(A >= %d): exact %.4e, weighted ensemble %.4e +- %.1e (%+.1f%%, z %+.1f); per-run median %.2g of exact%s"
                    % (a, ex, m_, s_, 100 * (m_ / ex - 1), (m_ - ex) / s_ if s_ > 0 else float("nan"), md / ex,
                       "  [heavy-tailed at this level with < 4,096 runs: z is not a test]" if ex < 1e-7 and R < 4096 else ""))
        say("    At P ~ 1e-13 the per-run estimate is heavy-tailed (median ~1.5 % of exact): 32 runs fall below z = -2 in"
            " about half of all batches for a correct engine. Test that level with >= 4,096 runs, or compare engines'"
            " per-run distributions (docs/KNOWN_ISSUES.md #5).")

    if "schlogl" in args.tests:
        model = nbm.NetModel(open(os.path.join(ROOT, "models", "schlogl.net")).read(), "schlogl")
        tau, x0, xt = 0.25, 82, 400
        n_iter, k0, R = (120, 60, 4) if args.quick else (300, 100, 16)
        R = args.runs or R
        fx, mfpt = schlogl_exact(tau, x0, xt, n_iter)
        ex = fx[k0:].mean()
        say("\n=== Schlogl model, flux from the lower state (X = %d) into X >= %d, segment length %g" % (x0, xt, tau))
        say("    exact mean first-passage time %.4g time units; exact flux per iteration %.4e at steady state, %.4e averaged over iterations %d-%d"
            % (mfpt, tau / mfpt, ex, k0 + 1, n_iter))
        say("    %d independent runs per engine, %d iterations each, bins 10 wide from 100 to 400, 24 walkers per bin" % (R, n_iter))
        for kind in kinds:
            est = np.zeros(R); t0 = time.time(); nw = 0; evs = 0; chosen = set()
            for r in range(R):
                sim = we.WeightedEnsemble(model, [[1.0]], we.RectBins([np.arange(100.0, xt, 10.0)]), 24, tau, target=lambda pc: pc[:, 0] >= xt,
                                          engine=kind, device=args.device, seed=500 + r)
                sim.run(n_iter)
                est[r] = np.mean(sim.flux[k0:]); nw = max(nw, max(sim.n_walkers)); evs += sum(sim.events); chosen.add(sim.engine.kind)
            m_, s_ = est.mean(), est.std(ddof=1) / math.sqrt(R)
            say("    %-17s (%.0f s, up to %d walkers, %.1e events in all runs): flux %.4e +- %.1e (%+.1f%%, z %+.1f); mean first-passage time %.4g (exact %.4g)"
                % (kind, time.time() - t0, nw, evs, m_, s_, 100 * (m_ / ex - 1), (m_ - ex) / s_, tau / m_ * (ex / (tau / mfpt)) if m_ > 0 else float("nan"), mfpt))
            say("        brute force would need about %.1e events per transition; these runs used %.1e events in total" % (mfpt * 600, evs))
    say("\nWrote %s" % args.out)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    with np.errstate(over="ignore"):
        main()
