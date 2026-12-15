"""Weighted ensemble with adaptive Voronoi bins must not change any probability: at the end of iteration n the weighted
distribution of the progress coordinate equals that of plain simulation at time n x tau. Compared here for WESTPA runs
(west.h5), our runs (voronoi_ours.py) and plain simulation (plain_ab_*.npy), on the gene switch:
mean A and B, and the probabilities P(A >= a) and P(B >= b) from common values out to the deep tail.

  python voronoi_compare.py --westpa RUN_DIR [RUN_DIR ...] --ours ours_vor.npz --plain plain_ab_0.npy plain_ab_1.npy
"""
import argparse, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--westpa", nargs="*", default=[])
ap.add_argument("--ours", nargs="*", default=[])
ap.add_argument("--plain", nargs="*", default=[])
ap.add_argument("--levels", default="10,15,20,25,30,35,40")
ap.add_argument("--iters", default="5,10,20,30")
args = ap.parse_args()
levels = [int(v) for v in args.levels.split(",")]; show = [int(v) for v in args.iters.split(",")]


def westpa_hist(run):
    import h5py
    with h5py.File(os.path.join(run, "west.h5"), "r") as f:
        out = []; n = 1
        while "iterations/iter_%08d" % n in f:
            g = f["iterations/iter_%08d" % n]
            if "pcoord" not in g or not (g["seg_index"]["status"] == 2).all():
                break
            w = g["seg_index"]["weight"]; pc = np.clip(g["pcoord"][:, -1, :].astype(np.int64), 0, 127)
            out.append([np.bincount(pc[:, d], weights=w, minlength=128) for d in range(pc.shape[1])]); n += 1
    return np.array(out)


def summary(H):                         # H: runs x iterations x 2 x 128 -> per run: mean A, mean B, tail probabilities
    x = np.arange(128)
    mean = (H * x).sum(-1)
    tail = np.stack([H[..., l:].sum(-1) for l in levels], -1)          # runs x iterations x 2 x levels
    return mean, tail


sets = {}
if args.westpa:
    hs = [westpa_hist(r) for r in args.westpa]; n = min(len(h) for h in hs)
    sets["WESTPA"] = np.array([h[:n] for h in hs])
if args.ours:
    sets["ours"] = np.concatenate([np.load(p)["H"] for p in args.ours])
if args.plain:
    P = np.concatenate([np.load(p) for p in args.plain]).astype(np.int64)  # trajectories x (iterations + 1) x 2
    n = P.shape[1] - 1
iters = min(v.shape[1] for v in sets.values())
if args.plain:
    iters = min(iters, P.shape[1] - 1)
print("runs: " + ", ".join("%s %d" % (k, len(v)) for k, v in sets.items()) + (", plain simulation %d trajectories" % len(P) if args.plain else "") + "; %d iterations compared" % iters)
worst = 0.0; rows = []
for it in [i for i in show if i <= iters]:
    print("\niteration %d (time %d):" % (it, 100 * it))
    for d, name in enumerate("AB"):
        line = []
        ref_mean = ref_se = None
        if args.plain:
            v = P[:, it, d]
            ref_mean, ref_se = v.mean(), v.std() / np.sqrt(len(v))
            line.append("plain %.3f +- %.3f" % (ref_mean, ref_se))
        for k, H in sets.items():
            mean, _ = summary(H[:, :iters])
            mm, se = mean[:, it - 1, d].mean(), mean[:, it - 1, d].std(ddof=1) / np.sqrt(len(mean))
            z = (mm - ref_mean) / np.hypot(se, ref_se) if ref_mean is not None else np.nan
            if np.isfinite(z):
                worst = max(worst, abs(z)); rows.append(z)
            line.append("%s %.3f +- %.3f%s" % (k, mm, se, " (z %+.1f)" % z if np.isfinite(z) else ""))
        print("  mean %s: %s" % (name, " | ".join(line)))
        for li, l in enumerate(levels):
            line = []; ref = ref_e = None
            if args.plain:
                c = int((P[:, it, d] >= l).sum()); ref = c / len(P); ref_e = np.sqrt(max(c, 1)) / len(P)
                line.append("plain %.3g (%d of %d)" % (ref, c, len(P)))
            for k, H in sets.items():
                _, tail = summary(H[:, :iters])
                v = tail[:, it - 1, d, li]; mm, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
                z = (mm - ref) / np.hypot(se, ref_e) if (ref is not None and c >= 30) else np.nan
                if np.isfinite(z):
                    worst = max(worst, abs(z)); rows.append(z)
                line.append("%s %.3g +- %.2g%s" % (k, mm, se, " (z %+.1f)" % z if np.isfinite(z) else ""))
            print("  P(%s >= %d): %s" % (name, l, " | ".join(line)))
rows = np.array(rows)
if len(rows):
    print("\nComparisons with plain simulation (where it saw at least 30 trajectories): %d, root mean square z %.2f, largest |z| %.1f, beyond 3: %d"
          % (len(rows), np.sqrt((rows ** 2).mean()), worst, int((np.abs(rows) > 3).sum())))
