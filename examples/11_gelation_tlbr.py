"""
Example 12: gelation - multivalent binding through the gel point, exactly, with the graph store (ezgillespz.nf.gstore).

The trivalent-ligand / bivalent-receptor model (ft_tlbr from the corpus: L(r,r,r) + R(l,l), 30 ligands, 50 receptors)
forms ever larger aggregates; at strong binding one complex holds most molecules (a gel). A species-based engine has
to name every complex it meets, and in a gel there is a new one at every event. gstore keeps each walker's molecules,
bonds and complexes as a graph instead, so the cost of an event does not depend on how many different complexes
there are.

    python examples/11_gelation_tlbr.py                 # CPU
    python examples/11_gelation_tlbr.py --device gpu    # NVIDIA GPU (base+coop: the warp finishes long searches)
    python examples/11_gelation_tlbr.py --kfx 10        # 10x the binding constant: a gel
"""
import argparse, glob, os, sys, time
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "validation", "nf")]
import numpy as np
from ezgillespz.nf import gstore
import _nfpaths                                        # unpacks models/nf_corpus.zip on first use

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu", choices=("cpu", "gpu"))
ap.add_argument("--walkers", type=int, default=1024)
ap.add_argument("--kfx", type=float, default=1.0, help="multiply the binding rate constant (10: deep in the gel)")
args = ap.parse_args()

# 1. The model: BioNetGen XML, read by the package's own rule-based reader. Anything outside the class gstore runs
#    (molecule creation, ring closure, functional rates, ...) is refused here, by name.
xml = glob.glob(os.path.join(_nfpaths.corpus(), "ft_tlbr_*", "ft_tlbr.xml"))[0]
R = gstore.XmlRules(xml).scaled(1, args.kfx)
gm = gstore.GStoreModel(R)
print(gm.summary())

# 2. An ensemble. On the GPU the default is base+coop - bit for bit the same walkers as base, faster in the gel.
e = gstore.Engine(gm, n=args.walkers, seed=1, device=args.device)    # variant: base+coop on the GPU, base on the CPU
variant = e.variant
print("%d walkers, %s, %s; %d bytes of state per walker" % (args.walkers, args.device, variant, e.bytes_per_walker()))

# 3. Run, and watch the largest complex grow (molecules in it; the system has 80). The first launch compiles the kernel.
gstore.Engine(gm, n=2, seed=0, device=args.device, variant=variant).run(0.1)
t0 = time.perf_counter()
STOPS = (1, 2, 5, 10, 20, 50)
for t in STOPS:
    e.run(t - e.t)
    big = e.largest()
    print("  t %5.1f   largest complex: mean %6.1f  max %4d   bonds per walker %7.1f   events %d"
          % (e.t, big.mean(), big.max(), e.bonds().mean(), int(e.EV.sum())))
wall = time.perf_counter() - t0
print("%.2f s, %.2f million events/s; flagged walkers: %d" % (wall, e.EV.sum() / wall / 1e6, e.flags()))

# 4. The same seed and the same launches give the same walkers again, on either device (and the GPU gives the
#    CPU's). The launches are part of the recipe: each one ends at its horizon and the next draws a fresh waiting
#    time (exact - waiting times are memoryless), so another split is the same law but other trajectories.
again = gstore.Engine(gm, n=args.walkers, seed=1, device=args.device, variant=variant)
for t in STOPS:
    again.run(t - again.t)
print("same seed again, identical walkers:", all(np.array_equal(getattr(e, k), getattr(again, k)) for k in e.state_names()))
