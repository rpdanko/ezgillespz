"""Exact test of our adaptive Voronoi binning against WESTPA's: replay a WESTPA run.

For every iteration n of a finished WESTPA run (west.h5) with WEBNG's adaptive Voronoi plugin:
  1. the centres WESTPA used for iteration n must equal ours, value for value (WESTPA stores the mapper it resampled
     iteration n with under iteration n + 1);
  2. our bins for the walkers' final progress coordinates must equal those of WESTPA's own mapper (its assign());
  3. then the walkers' final coordinates of iteration n are given to our update(), as WESTPA's plugin does.
Our binning is driven only by WESTPA's coordinates, in WESTPA's walker order, so nothing random enters.

  python voronoi_replay.py RUN_DIR [RUN_DIR ...]          (needs WESTPA; run from anywhere)
"""
import os, sys, pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np, h5py
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                  # benchmarks/: _paths puts the repository on sys.path
from _paths import ROOT, RESULTS
OUT = os.path.join(RESULTS, "westpa_compare")              # cases, plain trajectories, our runs
from ezgillespz import weighted_ensemble as we


def mappers(f):
    index = f["bin_topologies/index"][:]; pk = f["bin_topologies/pickles"]
    out = {}
    for i, e in enumerate(index):
        out[e["hash"].decode()] = pickle.loads(bytes(pk[i, :e["pickle_len"]].data))
    return out


def replay(run):
    sys.path.insert(0, run)                               # WESTPA's pickled mapper refers to the run's system_voronoi.dfunc
    bad = []
    with h5py.File(os.path.join(run, "west.h5"), "r") as f:
        maps = mappers(f)
        n = 1; ours = None; checked = walkers = 0
        while "iterations/iter_%08d" % n in f and "pcoord" in f["iterations/iter_%08d" % n]:
            g = f["iterations/iter_%08d" % n]
            if not (g["seg_index"]["status"] == 2).all():                   # iteration not finished (SEG_STATUS_COMPLETE = 2)
                break
            nxt = "iterations/iter_%08d" % (n + 1)                             # WESTPA files the mapper it resampled iteration n with
            if nxt not in f or "binhash" not in f[nxt].attrs:                  # under iteration n + 1
                break
            h = f[nxt].attrs["binhash"]
            mp = maps[h.decode() if isinstance(h, bytes) else h]
            if ours is None:
                ours = we.AdaptiveVoronoiBins(mp.centers, max_centers=10 ** 9)
            final = g["pcoord"][:, -1, :]
            if mp.centers.shape != ours.centers.shape or not np.array_equal(mp.centers.astype(np.float64), ours.centers):
                bad.append("iteration %d: centres differ (WESTPA %d, ours %d)" % (n, len(mp.centers), len(ours.centers)))
                break
            b_w = mp.assign(final); b_o = ours.assign(final)
            if not np.array_equal(b_w, b_o):
                k = np.flatnonzero(b_w != b_o)
                bad.append("iteration %d: %d of %d walkers in different bins (first: walker %d at %s, WESTPA bin %d, ours %d)" % (n, len(k), len(final), k[0], final[k[0]].tolist(), b_w[k[0]], b_o[k[0]]))
            ours.update(final, n)
            checked += 1; walkers += len(final); n += 1
    sys.path.remove(run)
    return checked, walkers, len(ours.centers) if ours is not None else 0, ours.skipped if ours is not None else 0, bad


if __name__ == "__main__":
    fails = 0
    for run in sys.argv[1:]:
        checked, walkers, nc, skipped, bad = replay(os.path.abspath(run))
        print("%s: %d iterations, %d walkers checked, %d centres at the end%s -> %s" % (run, checked, walkers, nc, ", %d iterations with no new centre" % skipped if skipped else "",
              "identical centres and bins" if not bad and checked else ("NOTHING CHECKED" if not checked else "DIFFERENT: " + "; ".join(bad[:5]))))
        fails += bool(bad) or not checked
    sys.exit(1 if fails else 0)
