"""run_bng 1 (writing, 8 Dec 2026): run BioNetGen's own SSA (run_network 3.0, BioNetGen 2.9.3 bng-win) on a .net written
by make_bngl.py, one process per trajectory, each from its own random start drawn as colony_quorum_b.py section K
draws it (HIGH start: m0 of N cells On, Q = q0, every cell's R ~ Poisson(8) independent of its state). Reports
P_high(t) = P(On >= m_u) and the half-life (P_high crosses 1/2, linear interpolation, bootstrap se) to set beside the
colony module's recorded values. For the dividing colony (--divide) the start also sets S = N0 * 16 (the nutrient's
steady level S* = 16 per cell... set by --s0) and m_u is applied to On as for the fixed colony.

usage: python run_bng.py NETFILE --m0 33 --q0 357 --mu-thr 23 --tmax 80 --dt 1 --runs 400 --threads 16 [--s0 N]
"""
import argparse, os, re, subprocess, sys, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

RUN = r"<project>\gpu\.venv\Lib\site-packages\bionetgen\bng-win\bin\run_network.exe"


def read_net(path):
    lines = open(path, encoding="ascii").read().split("\n")
    a = lines.index("begin species"); b = lines.index("end species")
    idx = {}
    for k in range(a + 1, b):
        m = re.match(r"\s*(\d+)\s+(\S+)\s+(\S+)", lines[k])
        if m:
            idx[m.group(2)] = k
    return lines, idx


def write_start(lines, idx, counts, path):
    L = list(lines)
    for name, k in idx.items():
        m = re.match(r"(\s*\d+\s+\S+\s+)(\S+)(.*)", L[k])
        L[k] = m.group(1) + str(counts.get(name, 0)) + m.group(3)
    open(path, "w", encoding="ascii", newline="\n").write("\n".join(L))


def one(k, a, lines, idx, workdir, seed):
    rng = np.random.default_rng(seed)
    N = a.n
    R = rng.poisson(8, N)
    R = np.minimum(R, a.rmax)
    on = np.zeros(N, bool); on[rng.choice(N, a.m0, replace=False)] = True
    counts = {}
    for s, r in zip(on, R):
        key = "Cell(r~%d,s~%s)" % (r, "On" if s else "Off")
        counts[key] = counts.get(key, 0) + 1
    counts["Sig()"] = a.q0
    if a.s0 is not None:
        counts["Nut()"] = a.s0
    net = os.path.join(workdir, "t%05d.net" % k)
    write_start(lines, idx, counts, net)
    pre = os.path.join(workdir, "t%05d" % k)
    r = subprocess.run([RUN, "-o", pre, "-p", "ssa", "-h", str(seed % 2**31), "-g", net, net, str(a.dt), str(int(a.tmax / a.dt))],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stdout[-800:] + r.stderr[-800:])
    g = np.loadtxt(pre + ".gdat")
    hdr = open(pre + ".gdat").readline().split()[1:]
    for f in (net, pre + ".gdat", pre + ".cdat"):
        if os.path.exists(f):
            os.remove(f)
    extra = g[:, hdr.index("Ncell")] if "Ncell" in hdr else None
    return g[:, hdr.index("On")], g[:, 0], extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net"); ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--m0", type=int, required=True); ap.add_argument("--q0", type=int, required=True)
    ap.add_argument("--mu-thr", type=int, required=True, dest="mu_thr")
    ap.add_argument("--tmax", type=float, default=80); ap.add_argument("--dt", type=float, default=1)
    ap.add_argument("--runs", type=int, default=400); ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--rmax", type=int, default=64); ap.add_argument("--s0", type=int, default=None)
    ap.add_argument("--pu", type=float, default=None, help="dividing colony: in quorum iff n > 0 and On >= pu * n")
    ap.add_argument("--seed", type=int, default=20261208)
    a = ap.parse_args()
    lines, idx = read_net(a.net)
    # species names in the .net are canonical (sites sorted); check the keys we will write exist
    assert "Cell(r~8,s~On)" in idx and "Sig()" in idx, list(idx)[:5]
    work = os.path.join(os.path.dirname(os.path.abspath(a.net)), "_work_" + os.path.basename(a.net)[:-4])
    os.makedirs(work, exist_ok=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.threads) as ex:
        res = list(ex.map(lambda k: one(k, a, lines, idx, work, a.seed * 1000 + k), range(a.runs)))
    on = np.array([r[0] for r in res]); T = res[0][1]
    if a.pu is not None:
        nn = np.array([r[2] for r in res]); hi = (nn > 0) & (on >= a.pu * nn)
    else:
        hi = on >= a.mu_thr
    ph = hi.mean(axis=0)

    def thalf(h):
        p = h.mean(axis=0); j = np.argmax(p < 0.5)
        if p[j] >= 0.5:
            return np.nan
        return T[j - 1] + (p[j - 1] - 0.5) / (p[j - 1] - p[j]) * (T[j] - T[j - 1])
    th = thalf(hi)
    rng = np.random.default_rng(1)
    bs = [thalf(hi[rng.integers(0, a.runs, a.runs)]) for _ in range(400)]
    print("%s: %d runs, %.0f s wall; m0 %d q0 %d m_u %d" % (os.path.basename(a.net), a.runs, time.time() - t0, a.m0, a.q0, a.mu_thr))
    print("  t_half %.2f +- %.2f" % (th, np.nanstd(bs)))
    print("  P_high:", " ".join("t%g %.3f" % (T[j], ph[j]) for j in range(0, len(T), max(1, len(T) // 16))))
    print("  E On at t %g: %.3f" % (T[-1], on[:, -1].mean()))
    np.savez(a.net[:-4] + "_ph_%d.npz" % a.runs, T=T, ph=ph, on_mean=on.mean(axis=0))
    print("  P_high at every output time saved to " + a.net[:-4] + "_ph_%d.npz" % a.runs)
    if res[0][2] is not None:
        n = np.array([r[2] for r in res]); print("  E n:", " ".join("t%g %.2f" % (T[j], n[:, j].mean()) for j in range(0, len(T), max(1, len(T) // 8))))


if __name__ == "__main__":
    main()
