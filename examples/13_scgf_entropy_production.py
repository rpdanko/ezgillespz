"""
Example 11: large deviations of the entropy production by cloning (ezgillespz.cloning).

The scaled cumulant generating function theta(s) = lim (1/T) ln E[exp(s Sigma_T)] of the medium entropy production
Sigma of a driven three-state cycle A -> B -> C -> A (one molecule; forward rates 2, backward 1, so each turn produces
ln 8 nats). The answer is exact: the largest eigenvalue of the 3 x 3 tilted generator, and it obeys the
Gallavotti-Cohen symmetry theta(s) = theta(-1 - s). CloneEP runs R independent populations of N_c clones on the
package's generated walker, resamples them by exp(s sigma) every dtau, and returns ln Z; (ln Z_T - ln Z_{T/2}) / (T/2)
removes the start-up term. The last columns are the run's own bias estimate for ln Z_T / T, -(T/2) Var across the
replicates ("bias-limited" when it exceeds the se: raise --clones).

Reversible networks only (every reaction needs its reverse), mass action only. With --device gpu the clones run on
the GPU and every walker, parent and ln Z equals the CPU's.

    python examples/13_scgf_entropy_production.py [--device gpu] [--clones 2048] [--reps 8]
"""
import argparse, math, os, sys, time, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import ezgillespz as gg
from ezgillespz.cloning import CloneEP, choose_bits, pair_reverses

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu", choices=("cpu", "gpu"))
ap.add_argument("--clones", type=int, default=2048)
ap.add_argument("--reps", type=int, default=8)
a = ap.parse_args()

NET = """begin species
    1 A 1
    2 B 0
    3 C 0
end species
begin reactions
    1 1 2 2.0
    2 2 1 1.0
    3 2 3 2.0
    4 3 2 1.0
    5 3 1 2.0
    6 1 3 1.0
end reactions
"""
model = gg.NetModel(NET, "cycle3")
choose_bits(model, 4)                                       # fixed-point scale with headroom up to counts 4
cl = CloneEP(model, a.device)                               # refuses an irreversible network


def exact_theta(s):
    """Largest eigenvalue of the tilted generator, at the fixed-point rate constants the walker simulates."""
    K = model.K.astype(np.float64) * 2.0 ** -model.scale_bits
    rev = pair_reverses(model)
    L = np.zeros((3, 3))
    for j in range(model.nr):
        x, y = model.reactants[j][0], model.products[j][0]
        L[y, x] += K[j] * math.exp(s * math.log(K[j] / K[rev[j]]))
        L[x, x] -= K[j]
    return max(np.linalg.eigvals(L).real)


T, dtau, Nc, R = 8.0, 0.01, a.clones, a.reps
print("cycle3, %d clones x %d replicates, T %g, dtau %g, %s" % (Nc, R, T, dtau, a.device))
print("     s   theta (boundary-corrected)   exact theta  theta(-1-s) |  ln Z_T / T: mean +- se, bias_hat")
t0 = time.time()
for s in (-1.5, -1.0, -0.5, 0.0, 0.5):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # the bias-limited flag is printed below instead
        r = cl.run(np.tile(model.x0, (Nc * R, 1)), s, Nc, R, T, dtau, seed=7)
    th = (r["lnZ"] - r["lnZ_half"]) / (T / 2)
    sm = r["summary"]
    print("  %+.1f   %9.5f +- %.5f        %9.5f    %9.5f |  %9.5f +- %.5f, %+.5f%s" % (
        s, th.mean(), th.std(ddof=1) / math.sqrt(R), exact_theta(s), exact_theta(-1 - s), sm["theta_hat"], sm["se"],
        sm["bias_hat"], "  bias-limited" if sm["bias_limited"] else ""))
print("%.1f s" % (time.time() - t0))
