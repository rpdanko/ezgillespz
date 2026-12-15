"""compare_bng_colony.py 1 - BioNetGen class-count runs vs the colony module's recorded quorum curves (N 64, d_R 1/32).

BNG: <net>_ph_<runs>.npz from run_bng.py. Recorded: P_high rows of
colony/results_colony_paper_panels_b.txt (lines 116-117, fixed) and _c.txt (126-127, dividing, D_c 1/2), 16,384
colonies each. z = difference / sqrt(sum of binomial variances); BNG values at a recorded time between its output
times are interpolated (marked ~). Also counts species and reactions of each generated .net file.
Writes results_bng_vs_colony.txt.
"""
import os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); COL = "<project>/colony/"
ARMS = [("fixed N 64, d_R 1/32", "colony_fixed_N64_dR1_32_ph_8192.npz", COL + "results_colony_paper_panels_b.txt", 116, 117),
        ("dividing N0 64, d_R 1/32, D_c 1/2", "colony_divide_N64_dR1_32_Dc1_2_ph_2048.npz", COL + "results_colony_paper_panels_c.txt", 126, 127)]
W = 16384
out = ["compare_bng_colony 1: BioNetGen (class-count network, run_network SSA) vs the colony module's recorded P_high"]
for name, npz, f, lt, lp in ARMS:
    L = open(f).read().split("\n")
    tr = np.array([float(x) for x in L[lt - 1].split()[1:]]); pr = np.array([float(x) for x in L[lp - 1].split()[1:]])
    d = np.load(os.path.join(HERE, npz)); T, ph = d["T"], d["ph"]; n = int(npz.split("_")[-1][:-4])
    zs = []
    for t, p in zip(tr, pr):
        if t > T[-1] + 1e-9: continue
        j = np.argmin(abs(T - t)); ex = abs(T[j] - t) < 1e-9
        q = ph[j] if ex else np.interp(t, T, ph)
        z = (q - p) / np.sqrt(q * (1 - q) / n + p * (1 - p) / W); zs.append(z)
        out.append("  %-34s t %7.2f%s BNG %.4f recorded %.4f z %+5.2f" % (name, t, " " if ex else "~", q, p, z))
    out.append("  %s: %d BNG runs vs %d colonies, %d times, max |z| %.2f" % (name, n, W, len(zs), max(map(abs, zs))))
for net in sorted(x for x in os.listdir(HERE) if x.endswith(".net")):
    s = open(os.path.join(HERE, net)).read()
    def block(k):
        b = s.split("begin " + k)[1].split("end " + k)[0]
        return sum(1 for l in b.splitlines() if l.strip() and not l.strip().startswith("#"))
    out.append("  %s: %d species, %d reactions" % (net, block("species"), block("reactions")))
out.append("RESULT: recorded (max |z| above; no pass mark set in advance)")
open(os.path.join(HERE, "results_bng_vs_colony.txt"), "w").write("\n".join(out) + "\n")
print("\n".join(out[-8:]))
