r"""
NFsim on the corpus gelation models, for the graph-store comparison.

Models: the corpus ft_tlbr and edg_branched_polymer (models/nf_corpus.zip), at S = 1, 10, 100 x kfx = 1, 10: seed totals x S,
the two-pattern constant (kf) x kfx / S, the unbinding constant unchanged - the scaling of
ezgillespz.nf.gstore.XmlRules.scaled, so the phase is fixed (kfx 1 = sol, kfx 10 = gel). The XML is patched in its
ListOfParameters (L_tot, R_tot / A_tot, kf), nothing else.

WHICH BINARY, WHICH FLAGS: BioNetGen (= what the corpus xml means) forbids a
two-pattern rule from joining two sites of one complex, and NFsim does that only with complex bookkeeping on. Released
NFsim with NO flag allows it (a different model, not a slower one); -cb or -bscb blocks it. Each point is therefore timed
under   -cb (BioNetGen's simulate_nf default)   -bscb   and   no flag (the other model; for the comparison only).
NFsim 1.14.3 is the released binary BioNetGen ships (bionetgen python package, bng-linux). The primary table is -cb.

Method: burn-in run to t0 = BURN / k_off, then a run to t0 + T with the same seed; time per event =
(cpu(t0+T) - cpu(t0)) / (events(t0+T) - events(t0)), so start-up, parsing and the transient cancel. T is sized from the
burn-in run's event rate to hold >= --events events. NFsim's cost is its own "You just simulated N reactions in X s".
Best (lowest) of --reps seeds is reported, spread beside it. One core each; parallel runs (--procs) on a shared machine:
INDICATIVE, ratios and the growth exponent are what this is for. Wall per 5,000 events = 5000 x us/event (one walker).
Molecules N: ft_tlbr 80 S (L_tot 30 S with 3 sites, R_tot 50 S with 2 sites); edg A_tot = 10 S (4 sites).
Growth: log-log slope of us/event against N between S = 1 and 100, and fits us = a + b N and a + b sqrt(N).

No speed threshold. VERDICT: PASS when every point ran under every flag set, JUDGE when a point failed.

  python nfsim_gel.py [--events 2e5] [--reps 3] [--procs 3] [--nfsim PATH] [--out results_nfsim_gel.txt]
"""
import argparse, math, os, re, shutil, subprocess, sys, tempfile, time, glob, platform
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common

HERE = _common.RESULTS
_NF = re.compile(r"You just simulated\s+(\d+)\s+reactions in\s+([0-9.eE+-]+)s")
# model: (xml dir prefix, {parameter: base value, scaled by S}, two-pattern constant, base k, molecules per S, k_off)
MODELS = {
    "ft_tlbr": ("ft_tlbr_", {"L_tot": 30, "R_tot": 50}, "kf", 0.005, 80, 0.1),
    "edg_branched_polymer": ("edg_branched_polymer_", {"A_tot": 10}, "kf", 0.04, 10, 0.2),
}
FLAGS = {"-cb": ["-cb"], "-bscb": ["-bscb"], "none": []}
BURN = 10.0
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def shipped_nfsim():
    return _common.nfsim()


def patched_xml(model, S, kfx, d):
    pre, tots, kname, k0, _, _ = MODELS[model]
    src = _common.corpus_xml(pre)
    x = open(src, encoding="utf-8").read()

    def setp(name, v):
        nonlocal x
        x, n = re.subn(r'(<Parameter id="%s" type="Constant" value=")[^"]*(" expr=")[^"]*"' % name,
                       lambda m: m.group(1) + repr(v) + m.group(2) + repr(v) + '"', x)
        assert n == 1, name
    for name, v in tots.items():
        setp(name, v * S)
    setp(kname, k0 * kfx / S)
    p = os.path.join(d, "%s_S%d_k%g.xml" % (model, S, kfx))
    open(p, "w", encoding="utf-8").write(x)
    return p


def nfsim(exe, xml, T, seed, flags, limit=1800):
    d = tempfile.mkdtemp(prefix="nfgel_")
    try:
        cmd = [exe, "-xml", xml, "-o", os.path.join(d, "o.gdat"), "-sim", repr(float(T)), "-oSteps", "1",
               "-seed", str(seed)] + flags
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=d, timeout=limit)
        m = _NF.search(p.stdout + p.stderr)
        return (int(m.group(1)), float(m.group(2))) if m else None
    except subprocess.TimeoutExpired:
        return None
    finally:
        shutil.rmtree(d, ignore_errors=True)


def point(job):
    exe, model, S, kfx, fl, a = job
    t0 = BURN / MODELS[model][5]
    with tempfile.TemporaryDirectory() as d:
        xml = patched_xml(model, S, kfx, d)
        us, evs = [], []
        for rep in range(a.reps):
            seed = 1000 + rep
            b = nfsim(exe, xml, t0, seed, FLAGS[fl])
            if not b or b[0] < 100:
                return job, None
            rate = b[0] / t0                      # events per model time (includes the transient: a lower bound)
            T = max(a.events / rate, t0 * 0.1)
            e = nfsim(exe, xml, t0 + T, seed, FLAGS[fl])
            if not e or e[0] <= b[0]:
                return job, None
            us.append(1e6 * (e[1] - b[1]) / (e[0] - b[0]))
            evs.append(e[0] - b[0])
    return job, (min(us), max(us), min(evs))


def fit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    a = my - b * mx
    return a, b, max(abs(y - (a + b * x)) for x, y in zip(xs, ys))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=float, default=2e5)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--nfsim", default=shipped_nfsim())
    ap.add_argument("--out", default=os.path.join(HERE, "results_nfsim_gel.txt"))
    a = ap.parse_args()
    cpu = "?"
    try:
        cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except Exception:
        pass
    say("nfsim_gel.py (30 Oct 2026)")
    say("started %s; %s; %s; python %s; cpu %s; %d runs in parallel, one core each (shared machine: INDICATIVE)"
        % (time.strftime("%Y-%m-%d %H:%M"), platform.node(), platform.platform(), platform.python_version(), cpu, a.procs))
    if not a.nfsim:
        say("NFsim not found")
        say("VERDICT: FAIL (no NFsim)")
        open(a.out, "w").write("\n".join(OUT) + "\n")
        sys.exit(1)
    ver = subprocess.run([a.nfsim, "-help"], capture_output=True, text=True)
    vl = [l for l in (ver.stdout + ver.stderr).splitlines() if "ersion" in l][:1]
    say("NFsim binary: %s  (released NFsim 1.14.3 as BioNetGen 0.8.7's bng-linux ships it, per nfsim_profile.py; %s)"
        % (a.nfsim, vl[0].strip() if vl else "no version line in -help"))
    say("NFsim flags: PRIMARY -cb (BioNetGen's semantics: no two-pattern rule joins two sites of one complex; BioNetGen "
        "simulate_nf default since 2.2.6); also -bscb (the same) and NO FLAG (a different model: allows intra-complex binding)")
    say("common flags: -oSteps 1 -seed <1000+rep>; cpu = NFsim's own reported seconds")
    say("kernel copy: none of ours - NFsim alone")
    say("models: corpus ft_tlbr, edg_branched_polymer, patched in ListOfParameters only; totals x S, "
        "kf x kfx/S; burn-in t0 = %g / k_off; window >= ~%.0e events; best of %d seeds" % (BURN, a.events, a.reps))
    say("")
    jobs = [(a.nfsim, m, S, kfx, fl, a) for m in MODELS for S in (1, 10, 100) for kfx in (1, 10) for fl in FLAGS]
    t00 = time.time()
    with ThreadPoolExecutor(a.procs) as ex:
        res = dict((j[1:5], r) for j, r in ex.map(point, jobs))
    bad = [k for k, v in res.items() if v is None]
    for fl in FLAGS:
        tag = "   <-- PRIMARY" if fl == "-cb" else (
            "   (NO FLAG: intra-complex binding allowed - a different model)" if fl == "none" else "")
        say("== NFsim %s%s" % (fl, tag))
        say("%-22s %4s %4s %7s | %9s (%s) %9s %12s" % ("model", "S", "kfx", "mols", "us/event", "spread", "M ev/s", "wall/5000 ev"))
        for m in MODELS:
            for kfx in (1, 10):
                xs, ys = [], []
                for S in (1, 10, 100):
                    v = res[(m, S, kfx, fl)]
                    N = MODELS[m][4] * S
                    if v is None:
                        say("%-22s %4d %4g %7d | FAILED" % (m, S, kfx, N))
                        continue
                    xs.append(N)
                    ys.append(v[0])
                    say("%-22s %4d %4g %7d | %9.2f (%.2f-%.2f) %9.3f %9.1f ms" % (m, S, kfx, N, v[0], v[0], v[1], 1 / v[0], v[0] * 5))
                if len(xs) == 3:
                    sl = math.log(ys[2] / ys[0]) / math.log(xs[2] / xs[0])
                    al, bl, rl = fit(xs, ys)
                    as_, bs, rs = fit([math.sqrt(x) for x in xs], ys)
                    say("    growth %s kfx %g: us/event x%.2f from N=%d to N=%d, log-log slope %.2f; linear fit %.2f + %.4f N "
                        "(max resid %.2f); sqrt fit %.2f + %.4f sqrtN (max resid %.2f)"
                        % (m, kfx, ys[2] / ys[0], xs[0], xs[2], sl, al, bl, rl, as_, bs, rs))
        say("")
    say("no-flag semantics timed too: YES (table 'none'; a different model - compare with -cb for what the connectivity check costs)")
    say("wall %.0f s" % (time.time() - t00))
    ok = not bad
    say("VERDICT: PASS (no speed threshold - the table is the result)" if ok else
        "VERDICT: JUDGE %d points failed: %s" % (len(bad), bad))
    open(a.out, "w", encoding="utf-8").write("\n".join(OUT) + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
