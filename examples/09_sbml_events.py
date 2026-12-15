"""
Example 9: an SBML model with events, exactly (ezgillespz.sbml; needs python-libsbml: pip install ezgillespz[sbml]).

models/reset_immigration_death.xml is an immigration-death process (molecules arrive at rate 10 and each decays at
rate 0.5) with two events: a state event that empties the cell the moment X reaches 25, and a time event at t = 6 that
halves X. The SBML file is read by libsbml and becomes an ordinary network; the state event is fired by the walker
itself right after the reaction that makes X = 25 (not at an output time or the end of a step), and the time event cuts
the run at t = 6. Means and standard deviations are compared with the exact answer of the master equation (a chain on
0..24), with the SBML Test Suite's statistic Z = sqrt(n) (mean - exact) / sd.

    python examples/09_sbml_events.py [--device gpu] [--walkers N] [--model other.xml --var X]
"""
import argparse, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from ezgillespz import sbml

here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu")
ap.add_argument("--walkers", type=int, default=100000)
ap.add_argument("--model", default=os.path.join(here, "..", "models", "reset_immigration_death.xml"))
ap.add_argument("--var", default="X")
args = ap.parse_args()

times = [float(t) for t in range(0, 11)]
sm = sbml.load_sbml(args.model)
print(sm.report())
sbml.prepare(sm, times[-1])                                  # the fixed-point scale for a run to t = 10

exact = None
if os.path.basename(args.model) == "reset_immigration_death.xml":
    N = 25                                                   # states 0..24: a birth from 24 lands on 0 (the reset)
    Q = np.zeros((N, N))
    for i in range(N):
        Q[i, (i + 1) % N] += 10.0
        Q[i, i - 1] += 0.5 * i if i else 0.0
        Q[i, i] -= Q[i].sum()
    w, V = np.linalg.eig(Q.T)                                # p(t) = p(0) expm(Q t)
    Vi = np.linalg.inv(V)
    step = lambda p, dt: np.real(V @ np.diag(np.exp(w * dt)) @ Vi @ p)
    p, t0, exact = np.zeros(N), 0.0, []
    p[3] = 1.0
    for t in times:
        if t0 < 6.0 <= t:                                    # the time event, before the output at t = 6
            p = step(p, 6.0 - t0)
            q = np.zeros(N)
            np.add.at(q, np.arange(N) // 2, p)
            p, t0 = q, 6.0
        p, t0 = step(p, t - t0), t
        x = np.arange(N)
        exact.append((p @ x, math.sqrt(max(p @ x ** 2 - (p @ x) ** 2, 0.0))))

stats = {}
print("\n%d walkers on the %s" % (args.walkers, args.device))
for k, (t, X) in enumerate(sbml.simulate(sm, args.walkers, times, device=args.device, seed=1, stats=stats)):
    x = sm.values(X, args.var)
    line = "    t = %4.1f   %s mean %7.3f   sd %6.3f" % (t, args.var, x.mean(), x.std(ddof=1))
    if exact:
        z, _y = sbml.dsmts_z(x, *exact[k])
        line += "   (exact %7.3f, %6.3f; Z %+5.2f)" % (exact[k][0], exact[k][1], z)
    print(line)
print("%.3g events, %.2f s in the kernels" % (stats["events"], stats["seconds"]))

if args.device != "cpu":
    cpu = [X.copy() for _t, X in sbml.simulate(sm, 4096, times, device="cpu", seed=2)]
    gpu = [X.copy() for _t, X in sbml.simulate(sm, 4096, times, device=args.device, seed=2)]
    print("GPU = CPU walker for walker (4096 walkers, every output time): %s"
          % all(np.array_equal(a, b) for a, b in zip(cpu, gpu)))
