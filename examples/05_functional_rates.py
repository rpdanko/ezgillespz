"""
Example 5: functional rate laws (BioNetGen functions of observables), checked against the exact distribution.

schlogl_fn.net is the Schlogl chain written with two global functions,
    birth() = k3 + k1*Xtot*(Xtot-1)        death() = k4 + k2*(Xtot-1)*(Xtot-2)
used as the rate laws of 0 -> X and X -> 0. A function's value multiplies the reactant counts, as in BioNetGen.

The kernels never evaluate a function of one or two observables at run time if they can avoid it: its fixed-point
value is tabulated on the host in double precision over the observables' values, and the kernel reads the table.
Values beyond the table (and functions of three or more observables) are evaluated in the kernel by code generated
from the expression. Both paths give the same rates, so the same seeds give the same walkers with tables on or off.

    python examples/05_functional_rates.py [--device gpu]
"""
import argparse, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import ezgillespz as gg

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu", choices=("cpu", "gpu"))
ap.add_argument("--walkers", type=int, default=50000)
args = ap.parse_args()

model = gg.load_net("schlogl_fn")
print("%s: %d functional rate expressions over %d observable(s): %s"
      % (model.name, model.nfn, model.nobs, ", ".join(model.fun_names)))
T = 4.0

# exact distribution of X at time T: matrix exponential of the birth-death chain on 0..N
N = 1000
x = np.arange(N + 1.0)
a = model.propensities(x[:, None])                         # host-side float64 propensities straight from the loader
birth, death = a[:, 0].copy(), a[:, 1]
birth[N] = 0.0
Q = np.diag(birth[:N], 1) + np.diag(death[1:], -1)
Q -= np.diag(Q.sum(1))
A = Q * T                                                   # matrix exponential by scaling and squaring
k = max(0, int(math.ceil(math.log2(max(np.abs(A).sum(1).max(), 1e-300)))) + 4)
E = term = np.eye(N + 1); B = A / 2.0 ** k
for j in range(1, 13):
    term = term @ B / j
    E = E + term
for _ in range(k):
    E = E @ E
p = E[int(model.x0[0])]
mean_exact = float((p * x).sum()); sd_exact = math.sqrt(float((p * x * x).sum()) - mean_exact ** 2)

gg.prepare(model, target_events=2500)                       # sets the scale (and sizes the function tables)
X0 = gg.tile(model.x0, args.walkers)
results = {}
for kind in ("generated", "compact"):
    for tables in (True, False):
        model.set_tables(tables)
        eng = gg.make_engine(model, kind, args.device)
        t0 = time.time()
        o = eng.segment(X0, seed=11, tau=T)
        Xf = o["X"][:, 0]
        z = (Xf.mean() - mean_exact) / (sd_exact / math.sqrt(len(Xf)))
        results[(kind, tables)] = Xf
        print("    %-9s tables %-3s  mean %.3f (exact %.3f, z %+.1f)   P(X > 150) %.4f (exact %.4f)   %.1f s"
              % (kind, "on" if tables else "off", Xf.mean(), mean_exact, z, (Xf > 150).mean(), p[151:].sum(), time.time() - t0))
model.set_tables(True)
for kind in ("generated", "compact"):
    print("%s: tables on and off give identical walkers: %s" % (kind, bool((results[(kind, True)] == results[(kind, False)]).all())))
