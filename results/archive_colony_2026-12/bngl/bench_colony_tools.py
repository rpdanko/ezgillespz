"""bench_colony_tools 1 (writing, 8 Dec 2026): the quorum-sensing colony of ezgillespz_v2 Section 5 on one machine, four
ways, same model, same random starts, same horizon:
  colony-gpu   ezgillespz.colony (commit 5038316 = the paper's module), device gpu
  colony-cpu   the same, device cpu
  bng-ssa      BioNetGen 2.9.3 run_network (direct SSA) on the class-count .net of make_bngl.py, one process per
               trajectory, THREADS processes at once (the whole machine)
  nfsim        NFsim 1.14.3 on the same BNGL (written to XML by BNG2.pl), one process per trajectory, THREADS at once
Arms: fixed colony N 64 and 256 (d_R 1/32, to t 32); dividing colony N0 64 and 256 (d_R 1/32, D_c 1/2, to t 16).
Start (as colony_quorum_b/_c section K): m0 = round(p_h N) cells On, Q = round(q_h N), R_i ~ Poisson(8), S = 16.
Reported per tool and arm: trajectories, events, wall seconds (whole machine, process start included for BNG / NFsim),
events per second, trajectories per hour; for BNG / NFsim also the summed CPU seconds the tools report themselves.
The class-count models cap receptors at 64 per cell (negligible mass). A timing, not a check: correctness is
run_bng.py's job (results_bng_*.txt).

usage: python bench_colony_tools.py [--threads 16] [--quick]      (--quick: a smoke, few trajectories)
"""
import argparse, math, os, platform, re, subprocess, sys, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"<project>\gillespie"
BNGDIR = os.path.join(ROOT, "gpu", ".venv", "Lib", "site-packages", "bionetgen", "bng-win")
RUN = os.path.join(BNGDIR, "bin", "run_network.exe")
NFSIM = os.path.join(BNGDIR, "bin", "NFsim.exe")
BNG2 = os.path.join(BNGDIR, "BNG2.pl")
PERL = os.environ.get("BNG_PERL", r"C:\Program Files\Git\usr\bin\perl.exe")   # Git's perl runs BNG2.pl
PKG = os.path.join(ROOT, "colony_pkg", "repo")
sys.path.insert(0, PKG); sys.path.insert(0, HERE)
from ezgillespz import colony as col          # noqa: E402
import run_bng as rb                          # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=os.cpu_count())
ap.add_argument("--quick", action="store_true")
ap.add_argument("--out", default=os.path.join(HERE, "results_bench_colony_tools.txt"))
ap.add_argument("--tools", default="colony-gpu,colony-cpu,bng-ssa,nfsim")
args = ap.parse_args()
OUT = open(args.out, "w", encoding="utf-8")


def say(s=""):
    print(s, flush=True); OUT.write(s + "\n"); OUT.flush()


# ---------------------------------------------------------------- the model (as examples/15_colony_quorum.py)
KON, KOFF, A0, A1, D, KAPPA, HILL, BASAL, MU, PB = 27 / 16, 1.0, 1.0, 9.0, 1.0, 5.0, 4, 1 / 64, 8, 30
KA = KON / MU; SSTAR = 16


def g(q, N0):
    q = np.asarray(q, float)
    return BASAL + (1 - BASAL) * q ** HILL / ((KAPPA * N0) ** HILL + q ** HILL)


def qmax(n):
    m = n * (A0 + A1) / D
    return int(math.ceil(m + 12 * math.sqrt(m) + 40))


def colony_model(N0, dR, Dc=None):
    C = N0 if Dc is None else int(math.ceil((N0 + 12 * math.sqrt(N0) + 40) / 16)) * 16
    L = qmax(C) + 1
    cs = ["Off", "On", "R"] + ([] if Dc is None else ["G"])
    m = col.ColonyModel(cs, ["Q"] if Dc is None else ["Q", "S"])
    m.pool_reaction(D, reactant="Q", delta={"Q": -1}, name="decay")
    kR = MU * dR if Dc is None else MU * (dR + Dc)
    m.cell_reaction(kR, cell=(), delta={"R": +1}, name="make")
    m.cell_reaction(dR, cell=("R",), delta={"R": -1}, name="lose")
    m.cell_reaction(KA, cell=("Off", "R"), pool="Q", pool_table=g(np.arange(L), N0), pool_table_len=L,
                    pool_table_strict=True, pool_bits=PB, delta={"Off": -1, "On": +1}, name="activate")
    m.cell_reaction(KOFF, cell=("On",), delta={"On": -1, "Off": +1}, name="deactivate")
    m.cell_reaction(A0, cell=(), pool_delta={"Q": +1}, name="secrete")
    m.cell_reaction(A1, cell=("On",), pool_delta={"Q": +1}, name="secrete_on")
    rec = MU * (dR + (Dc or 0)) + 64 * dR
    budget = C * (A0 + A1 + KOFF + rec + KA * 64) + D * L
    if Dc is not None:
        m.pool_reaction(Dc * N0, delta={"S": +1}, name="feed")
        m.cell_reaction(Dc / SSTAR, cell=(), pool="S", delta={"G": +1}, pool_delta={"S": -1}, action="divide", name="grow")
        m.cell_reaction(Dc, cell=(), action="remove", name="wash")
        m.division("G", 1, copy=("Off", "On"))
        budget += C * (Dc + Dc / SSTAR * 2048) + Dc * N0
    return m, C, col.choose_bits(budget)


P_H = 0.5089897            # frozen colony's high mean-field fixed point (results_colony_paper_panels_b.txt line 10: 0.5090)
Q_H = A0 + A1 * P_H        # signal per cell in quorum: N 64 -> q0 357 as recorded


def starts(n, N, seed):
    rng = np.random.default_rng(seed)
    return [(int(round(P_H * N)), rng.poisson(MU, N)) for _ in range(n)]


# ---------------------------------------------------------------- tools
def run_colony(device, N, Dc, T, W, seed):
    m, C, bits = colony_model(N, 1 / 32, Dc)
    S = len(m.cs)
    eng = col.ColonyEngine(m, C=C, bits=bits, device=device)
    def make(Wn, sd):
        cells = np.zeros((Wn, N, S), np.int64)
        m0 = int(round(P_H * N))
        cells[:, :m0, 1] = 1; cells[:, m0:, 0] = 1
        cells[:, :, 2] = np.random.default_rng(sd).poisson(MU, (Wn, N))
        return eng.init(Wn, cells=cells, n0=N, pool=[int(round(Q_H * N))] + ([] if Dc is None else [SSTAR]), seed=sd)
    w = make(min(W, 256), seed + 1); eng.run(w, 0.5)                     # compile / warm up, not timed
    st = make(W, seed)
    t1 = time.perf_counter(); eng.run(st, T); secs = time.perf_counter() - t1
    assert not eng.flags(st), eng.flags(st)
    ev = int(st["EV"][st["EV"] > 0].sum())
    return dict(traj=W, events=ev, wall=secs, cpu=None)


def bng2(f):
    env = dict(os.environ, BNGPATH=BNGDIR.replace(chr(92), "/"))
    r = subprocess.run([PERL, BNG2.replace(chr(92), "/"), f], cwd=HERE, capture_output=True, text=True, env=env)
    if r.returncode:
        raise RuntimeError("BNG2.pl " + f + " failed: " + r.stdout[-1500:] + r.stderr[-1500:])


def net_for(N, Dc):
    tag = ("colony_fixed_N%d_dR1_32" % N) if Dc is None else ("colony_divide_N%d_dR1_32_Dc1_2" % N)
    net = os.path.join(HERE, tag + ".net")
    if not os.path.exists(net):
        a = ["fixed", str(N), "1/32"] if Dc is None else ["divide", str(N), "1/32", "1/2"]
        subprocess.run([sys.executable, os.path.join(HERE, "make_bngl.py")] + a, cwd=HERE, check=True)
        bng2(tag + ".bngl")
    return net, tag


def counts_for(N, Dc, m0, R):
    c = {}
    for k in range(N):
        key = "Cell(r~%d,s~%s)" % (min(int(R[k]), 64), "On" if k < m0 else "Off")
        c[key] = c.get(key, 0) + 1
    c["Sig()"] = int(round(Q_H * N))
    if Dc is not None:
        c["Nut()"] = SSTAR
    return c


def run_bng(N, Dc, T, starts_, seed):
    net, tag = net_for(N, Dc)
    lines, idx = rb.read_net(net)
    work = os.path.join(HERE, "_bench_" + tag); os.makedirs(work, exist_ok=True)

    def one(k):
        m0, R = starts_[k]
        f = os.path.join(work, "b%05d.net" % k); pre = f[:-4]
        rb.write_start(lines, idx, counts_for(N, Dc, m0, R), f)
        r = subprocess.run([RUN, "-o", pre, "-p", "ssa", "-h", str(seed + k), "-g", f, f, str(T), "1"],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stdout[-600:])
        ev = int(re.search(r"TOTAL STEPS:\s*(\d+)", r.stdout).group(1))
        cpu = float(re.search(r"Propagation took\s*([0-9.eE+-]+)", r.stdout).group(1))
        for x in (f, pre + ".gdat", pre + ".cdat"):
            if os.path.exists(x):
                os.remove(x)
        return ev, cpu
    t1 = time.perf_counter()
    with ThreadPoolExecutor(args.threads) as ex:
        res = list(ex.map(one, range(len(starts_))))
    secs = time.perf_counter() - t1
    return dict(traj=len(res), events=sum(r[0] for r in res), wall=secs, cpu=sum(r[1] for r in res))


def xml_for(N, Dc):
    net, tag = net_for(N, Dc)
    xml = os.path.join(HERE, tag + ".xml")
    if not os.path.exists(xml):
        b = open(os.path.join(HERE, tag + ".bngl")).read()
        b = b.replace("  generate_network({overwrite=>1,max_iter=>100})", "  writeXML()")
        open(os.path.join(HERE, "_x_" + tag + ".bngl"), "w", newline="\n").write(b)
        bng2("_x_" + tag + ".bngl")
        os.replace(os.path.join(HERE, "_x_" + tag + ".xml"), xml)
    return xml, tag


def run_nfsim(N, Dc, T, starts_, seed):
    xml, tag = xml_for(N, Dc)
    src = open(xml, encoding="utf-8").read()
    # <Species id="S1" concentration="0" name="Cell(s~Off,r~0)"> : set concentration from the start's class counts
    spec = re.compile(r'(<Species id="[^"]+"\s+concentration=")([^"]*)("\s+name="([^"]+)")')
    work = os.path.join(HERE, "_bench_nf_" + tag); os.makedirs(work, exist_ok=True)

    def canon(name):                              # NFsim names keep the BNGL order: Cell(s~On,r~8) -> our key order
        m = re.match(r"Cell\(s~(\w+),r~(\d+)\)", name)
        return "Cell(r~%s,s~%s)" % (m.group(2), m.group(1)) if m else name

    def one(k):
        m0, R = starts_[k]
        c = counts_for(N, Dc, m0, R)
        x = spec.sub(lambda mm: mm.group(1) + str(c.get(canon(mm.group(4)), 0)) + mm.group(3), src)
        f = os.path.join(work, "n%05d.xml" % k)
        open(f, "w", encoding="utf-8").write(x)
        r = subprocess.run([NFSIM, "-xml", f, "-sim", str(T), "-oSteps", "1", "-seed", str(seed + k),
                            "-o", f[:-4] + ".gdat"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stdout[-600:])
        ev = sum(int(v) for v in re.findall(r"events \(step\):\s*(\d+)", r.stdout))
        cp = re.findall(r"CPU time \(total\):\s*([0-9.eE+-]+)s", r.stdout)
        for y in (f, f[:-4] + ".gdat"):
            if os.path.exists(y):
                os.remove(y)
        return ev, float(cp[-1]) if cp else float("nan")
    t1 = time.perf_counter()
    with ThreadPoolExecutor(args.threads) as ex:
        res = list(ex.map(one, range(len(starts_))))
    secs = time.perf_counter() - t1
    return dict(traj=len(res), events=sum(r[0] for r in res), wall=secs, cpu=sum(r[1] for r in res))


# ---------------------------------------------------------------- the run
def main():
    q = args.quick
    say("bench_colony_tools 1: the Section 5 quorum colony on one machine, four tools (a timing, not a check)")
    say("date %s; machine %s (%s); python %s numpy %s; threads %d%s" % (
        time.strftime("%Y-%m-%d %H:%M:%S"), platform.node(), platform.platform(), platform.python_version(),
        np.__version__, args.threads, "; QUICK (smoke)" if q else ""))
    say("colony module: %s (git %s); BioNetGen %s (run_network 3.0); NFsim 1.14.3" % (
        os.path.join(PKG, "ezgillespz", "colony.py"),
        subprocess.run(["git", "-C", PKG, "log", "-1", "--format=%h"], capture_output=True, text=True).stdout.strip(),
        open(os.path.join(BNGDIR, "VERSION")).read().strip()))
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True).stdout.strip()
    except OSError:
        gpu = "?"
    say("GPU %s; model: k_a 27/128 k_off 1 a0 1 a1 9 D 1 kappa 5 Hill 4 b 1/64 mu 8, d_R 1/32; dividing D_c 1/2, S* 16"
        % gpu)
    arms = [(64, None, 32.0), (256, None, 32.0), (64, 0.5, 16.0), (256, 0.5, 16.0)]
    tools = args.tools.split(",")
    say()
    say("%-10s %-22s %7s %12s %9s %12s %12s %10s" % ("tool", "arm", "traj", "events", "wall s", "events/s",
                                                     "traj/hour", "tool CPU s"))
    for N, Dc, T in arms:
        arm = ("fixed N %d" % N if Dc is None else "dividing N0 %d" % N) + ", t %g" % T
        seed = 20261208 + N + (0 if Dc is None else 7)
        nb = (16 if q else 256) if N == 64 else (16 if q else 128)
        nn = (8 if q else 64) if N == 64 else (8 if q else 32)
        for tool in tools:
          try:
            if tool == "colony-gpu":
                r = run_colony("gpu", N, Dc, T, 512 if q else 16384, seed)
            elif tool == "colony-cpu":
                r = run_colony("cpu", N, Dc, T, 64 if q else 2048, seed)
            elif tool == "bng-ssa":
                r = run_bng(N, Dc, T, starts(nb, N, seed), seed)
            else:
                r = run_nfsim(N, Dc, T, starts(nn, N, seed), seed)
            say("%-10s %-22s %7d %12d %9.1f %12.3e %12.3e %10s" % (
                tool, arm, r["traj"], r["events"], r["wall"], r["events"] / r["wall"], r["traj"] / r["wall"] * 3600,
                "-" if r["cpu"] is None else "%.1f" % r["cpu"]))
          except Exception as e:                    # record and go on: one tool failing must not lose the others
            say("%-10s %-22s FAILED: %s" % (tool, arm, repr(e)[:300]))
    say()
    say("events/s and traj/hour are whole-machine rates over the wall time of each row (BNG / NFsim: %d processes at "
        "once, process start and file I/O included; their own CPU seconds in the last column)." % args.threads)
    say("RESULT: timing recorded (no pass mark)")


if __name__ == "__main__":
    main()
