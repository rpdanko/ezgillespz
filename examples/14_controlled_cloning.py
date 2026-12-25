"""
Example 13: controlled cloning (ezgillespz.cloning.CloneControl) - the same estimator target, a smaller spread.

The scaled cumulant generating function theta(s) = lim (1/T) ln E[exp(s J_T)] of the reaction current J0 = births -
deaths of the Schlogl model in one well-mixed volume V 12 (beta 15, k2 1, delta 23, k1 9). The answer is exact: the
largest eigenvalue of the tilted birth-death generator (clone_control_tables.perron_voxel, a tridiagonal). Plain
cloning (CloneCurrent) and controlled cloning with h = the Perron right eigenvector (the Doob transform, rounded to
integer rate factors) estimate the same theta; the control only changes the spread of the clone weights, so the
controlled run's replicates scatter far less. Both columns are the second half's ln Z increments over its length
(CloneControl's out["theta_mid"]; for CloneCurrent (ln Z_T - ln Z_{T/2}) / (T/2)).
Any positive h gives the same target (CloneControl reweights exactly); a better h gives a smaller spread.

    python examples/14_controlled_cloning.py [--device gpu] [--clones 200] [--reps 8]

Needs scipy (the helper's tridiagonal eigensolver).
"""
import argparse, math, os, sys, time, warnings
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import numpy as np
import ezgillespz as gg
from ezgillespz.cloning import CloneCurrent, CloneControl, Control, choose_bits
from clone_control_tables import perron_voxel

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu", choices=("cpu", "gpu"))
ap.add_argument("--clones", type=int, default=200)
ap.add_argument("--reps", type=int, default=8)
a = ap.parse_args()

BETA, K2, V = 15.0, 1.0, 12.0
kb, k2, k3 = BETA * V, 9.0 / V, 1.0 / V ** 2
NET = ("begin species\n    1 X 5\nend species\nbegin reactions\n    1 0 1 %r\n    2 1 0 23.0\n    3 1,1 1,1,1 %r\n"
       "    4 1,1,1 1,1 %r\nend reactions\n" % (kb, k2, k3))
model = gg.NetModel(NET, "schlogl_vol12")
choose_bits(model, 600)                                     # fixed-point scale with headroom up to 600 molecules
W = [1, -1, 0, 0]                                           # J0: birth +1, death -1

Nc, R, T, dtau = a.clones, a.reps, 2.0, 0.005
pi0 = perron_voxel(BETA, K2, V, 250, 0.0)[2]                # start the clones from the s = 0 stationary law
X0 = np.random.default_rng(1).choice(251, size=(Nc * R, 1), p=pi0).astype(np.int32)
plain = CloneCurrent(model, weights=W, device=a.device)
print("Schlogl J0, one volume V 12; %d clones x %d replicates, T %g, dtau %g, %s" % (Nc, R, T, dtau, a.device))
print("     s     exact theta |  plain: theta_mid +- se    |  Doob control: theta_mid +- se   | spread ratio")
t0 = time.time()
for s in (-0.1, -0.03, 0.03, 0.1):
    h, theta, _, _ = perron_voxel(BETA, K2, V, 250, s)      # the control: one table on the count
    ctl = CloneControl(model, weights=W, control=Control([h], {0: 0}), device=a.device)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # plain cloning's bias-limited flag
        rp = plain.run(X0, s, Nc, R, T, dtau, seed=7)
        p = (rp["lnZ"] - rp["lnZ_half"]) / (T / 2)          # the second half's increments, as theta_mid
        c = ctl.run(X0, s, Nc, R, T, dtau, seed=7)["theta_mid"]
    sp, sc = p.std(ddof=1) / math.sqrt(R), c.std(ddof=1) / math.sqrt(R)
    print("  %+.2f  %12.6f | %12.6f +- %.2e | %12.6f +- %.2e | %8.0fx" % (s, theta, p.mean(), sp, c.mean(), sc,
                                                                         sp / max(sc, 1e-300)))
print("%.1f s" % (time.time() - t0))
