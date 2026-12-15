"""
Example 2: the GPU reproduces the CPU walker for walker.

All arithmetic that decides what happens (propensities, their sums, the choice of reaction) is exact 64-bit integer
arithmetic, and the random numbers come from a counter-based generator (splitmix64) seeded per walker. So the same
kernel run on the CPU and on the GPU from the same seeds gives the same final state for every walker. (Only the
single-precision log() in the waiting time could in principle differ between devices; in every run recorded here
it did not change an outcome on these short tests.)

This is the strongest bug test the project has: any error in the GPU port shows up as a mismatched walker.

    python examples/02_gpu_matches_cpu.py                       # needs a CUDA GPU
    NUMBA_ENABLE_CUDASIM=1 python examples/02_gpu_matches_cpu.py --walkers 16 --events 50
                                                                # no GPU: Numba's CUDA simulator (slow, tiny sizes)
"""
import argparse, os, sys, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import ezgillespz as gg

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="erk_activation")
ap.add_argument("--walkers", type=int, default=2048)
ap.add_argument("--events", type=float, default=2000)
ap.add_argument("--engines", default=",".join(gg.ENGINES))
args = ap.parse_args()

if not gg.gpu_available():
    sys.exit("No CUDA or Metal GPU found (numba.cuda: %s). Run with NUMBA_ENABLE_CUDASIM=1 and small sizes "
             "to use the simulator." % (gg.CUDA_IMPORT_ERROR or "no device"))
warnings.filterwarnings("ignore")                  # the simulator warns about integer wrap-around, which is intended
np.seterr(over="ignore")

model = gg.load_net(args.model)
tau = gg.prepare(model, args.events)
X = gg.tile(model.x0, args.walkers)
print("%s: %d species, %d reactions; %d walkers, about %.0f events each" % (model.name, model.ns, model.nr, args.walkers, args.events))
for kind in args.engines.split(","):
    try:
        cpu = gg.make_engine(model, kind, "cpu").segment(X, seed=7, tau=tau)
        gpu = gg.make_engine(model, kind, "gpu").segment(X, seed=7, tau=tau)
    except ValueError as e:                        # e.g. a functional rate law on a kernel that does not handle them
        print("    %-17s skipped: %s" % (kind, e)); continue
    same = (cpu["X"] == gpu["X"]).all(1).mean()
    print("    %-17s identical walkers %6.2f%%, identical event counts %s" % (kind, 100 * same, bool((cpu["events"] == gpu["events"]).all())))
