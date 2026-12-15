"""
Example 8: exact reaction-diffusion on a lattice (ezgillespz.rdme).

A 32 x 32 lattice; an immobile source G in the left half makes A (G -> G + A at 2 per unit time), A decays
(A -> 0 at 0.3) and hops to each neighbour at 0.8 per unit time (D/h^2). This system is linear, so its answer is
known exactly: every voxel's count is Poisson, independent of the others, with the mean of the linear ODE
(rdme.linear_means). The example runs an ensemble from empty, compares the column-averaged profile with the exact
one, and checks the Poisson variance. With --device gpu it also runs the same walkers on the CPU and checks that they
are identical, then runs a large ensemble with the lanes-per-walker engine.

    python examples/08_reaction_diffusion.py                    # CPU, all threads
    python examples/08_reaction_diffusion.py --device gpu       # CUDA GPU
"""
import argparse, os, sys, time, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import ezgillespz as gg
from ezgillespz import rdme

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
ap.add_argument("--walkers", type=int, default=None, help="default 2,000 on the CPU, 65,536 on the GPU")
ap.add_argument("--t", type=float, default=5.0)
args = ap.parse_args()
warnings.filterwarnings("ignore")
np.seterr(over="ignore")
if args.device == "gpu" and gg.gpu_backend() != "cuda":
    sys.exit("the RDME GPU engines need a CUDA GPU (gpu backend here: %s)" % gg.gpu_backend())

lat = rdme.Lattice((32, 32))
col = np.array([np.unravel_index(v, lat.shape)[1] for v in range(lat.V)])
source = (col < 16).astype(np.int64)
species, D = ["G", "A"], {"A": 0.8}                       # G does not move
reactions = [(["G"], ["G", "A"], 2.0), (["A"], [], 0.3)]
x0 = np.stack([source, np.zeros(lat.V, np.int64)], 1)    # (V, S) counts
n = args.walkers or (65536 if args.device == "gpu" else 2000)

if args.device == "gpu":
    eng = rdme.WarpLatticeEngine(lat, species, D, reactions, G=8)
else:
    eng = rdme.LatticeEngine(lat, species, D, reactions, device="cpu")
bits = eng.choose_scale(x0, args.t)
print("32 x 32 lattice, %d species, %d reactions per voxel; fixed point 2^%d; %d walkers on the %s"
      % (len(species), len(reactions), bits, n, args.device.upper()))
eng.run(x0, min(n, 64), [0.1], seed=1)                    # compile
t0 = time.perf_counter()
X = eng.run(x0, n, [args.t], seed=2)[0][:, :, 1].astype(float)
wall = time.perf_counter() - t0
ev = float(eng.last_events.sum())
print("%.3g events in %.2f s of kernel time (%.0f million events/s; %.2f s with the copies)" % (ev, eng.seconds, ev / eng.seconds / 1e6, wall))

mu = rdme.linear_means(lat, D["A"], 2.0 * source, 0.3, np.zeros(lat.V), args.t)
prof, prof_ex = [], []
for c in range(0, 32, 4):
    m = col == c
    prof.append(X[:, m].mean()); prof_ex.append(mu[m].mean())
print("column       " + " ".join("%7d" % c for c in range(0, 32, 4)))
print("mean A       " + " ".join("%7.3f" % p for p in prof))
print("exact        " + " ".join("%7.3f" % p for p in prof_ex))
ok = n * mu >= 20                                         # voxels with enough molecules for a normal z-score
z = (X.mean(0)[ok] - mu[ok]) / np.sqrt(mu[ok] / n)
fano = X.var(0, ddof=1)[ok] / mu[ok]
print("each voxel's mean against the exact one: max |z| %.1f, rms %.2f over %d voxels; variance / mean (Poisson: 1) %.3f +- %.3f"
      % (np.abs(z).max(), np.sqrt((z * z).mean()), int(ok.sum()), fano.mean(), fano.std()))

if args.device == "gpu":
    k = 256
    cpu = rdme.LatticeEngine(lat, species, D, reactions, device="cpu")
    cpu.set_scale(bits)
    C = cpu.run(x0, k, [args.t], seed=2)[0]
    G_ = eng.run(x0, k, [args.t], seed=2)[0]
    print("the first %d walkers on the GPU and on the CPU, same seeds: identical %s" % (k, bool(np.array_equal(C, G_))))
