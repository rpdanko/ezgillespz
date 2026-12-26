r"""
h2h_nfsim.py - the paper's same-machine head-to-head: gstore 6 vs NFsim 1.14.3 on the DESKTOP (Ryzen 7 9700X, 8 cores /
16 threads, RTX 5070 Ti), per-trajectory rate AND ensemble throughput, and the engines' OUTPUTS side by side.
The recorded result is results/archive_paper_v2/results_h2h_nfsim.txt.

PRE-REGISTRATION (written 31 Oct 2026 before any run of this script):
  points       (a) the 12 tlbr_gel models (benchmarks/tlbr_gel/models);
               (b) 15 corpus points: ft_tlbr S 1/10/100 x kfx 1/10, edg_branched_polymer
               S 1/10/100/1000 (kfx 1), and the 5 other corpus gel models at S 1 (GEL below; a model gstore
               refuses is listed with the reason). Scaling: totals x S, two-pattern constants x kfx / S - gstore by
               XmlRules.scaled, NFsim by nfsim_gel.patched_xml (the same scaling on the XML's
               parameters; the agreement test below is the check that the two are one model).
  tools        NFsim 1.14.3 = the bionetgen Python package's binary (version line printed from its own output)
               with -cb (BioNetGen's simulate_nf default) - the primary; -bscb as a check (one process).
               gstore = ezgillespz.nf.gstore, gstore 6, KSRC md5 908336b1364e (printed and checked): CPU base 1 thread (one walker) and 16 threads (256 walkers), GPU base and
               base+coop (BUD 64) at the 80 % walker rule (ngpu_for).
  time         per point t0 = BURN / k_off (BURN 5), shortened to what NFsim does in BURN_BUDGET s if its
               pilot says the burn-in would take longer (the point is then marked 'short burn-in'); window T sized to
               hold min(EVENTS, CAP s of NFsim one-core time) events at NFsim's pilot rate. t_obs = t0 + T for both tools.
  estimators   PER TRAJECTORY (how fast one realisation advances, events per wall-s of that realisation):
                 NFsim 1 process: 1e6 / us, us = (cpu(t0+T) - cpu(t0)) / (events(t0+T) - events(t0)), best of REPS seeds;
                 NFsim 16 at once: the same per process under full load (median of 16);
                 gstore 1 thread: one walker, (wall(T window)) / events, best of REPS seeds;
                 gstore ensembles: (events per walker in the timed segment) / wall = ensemble rate / walkers.
               ENSEMBLE (events per wall-s of the whole machine):
                 NFsim 1 process = its per-trajectory rate; NFsim 16 at once: sum over processes of their window
                 events / (wall of the 16 t0+T runs - wall of the 16 t0 runs) (and, printed beside it, the sum of 1e6/us);
                 gstore 1 thread = per-trajectory; gstore CPU 16 threads / GPU: one_point below
                 (evolved start, ~5,000 events per walker per segment, launches <= 1 s, best of REPS).
  agreement    the engines have never been compared on their outputs. Per point, at t_obs, from the same initial
  (gated)      state: NFsim -cb's final species (-ss) of its 16 + REPS trajectories vs gstore CPU base 256 walkers run
               from t = 0 to t_obs (seed 4242). Observables per trajectory: molecules in complexes of size >= 2 / all
               molecules (bound fraction), size of the largest complex, free molecules (complexes of size 1), bonds.
               Welch z of the means per (point, observable); K = number of such tests that ran. PASS iff every |z| <=
               z_K = Phi^-1(1 - 0.01 / (2K)) (family-wise 1 %); a pair with zero variance on both sides passes iff the
               means are equal. Largest-complex distribution: quantiles 10/50/90 of both, printed (not gated). -bscb's
               trajectories are compared the same way and printed (not gated). Molecule totals must match (NFsim's
               species sum = gstore's NM) or the point FAILs as 'not one model'.
  edg fairness printed: NFsim -cb us/event vs molecules on edg S 1..1000 (log-log slope), -bscb beside
               it, and the agreement on edg. Rule (fixed now): an edg ratio is QUOTABLE iff edg's agreement passes AND
               NFsim's best exact flag (-cb or -bscb, whichever is faster) is the one in the ratio; the script quotes
               the ratio against that best flag only.
  threshold    no speed threshold.
  VERDICT      PASS iff every point ran on every tool and the agreement test passed; FAIL agreement <points> if not;
               JUDGE <what> if a tool failed on a point (timeouts, NFsim crash, gstore flag) with agreement otherwise passing.

  python h2h_nfsim.py [--points tlbr:gel_L20,corpus:ft_tlbr:1:1,...] [--reps 3] [--events 2e5] [--cap 120]
                      [--burn-budget 900] [--nfsim PATH] [--no-gpu] [--smoke] [--out results_h2h_nfsim.txt]
  --smoke: two small points, reps 2, events 2e4, 4 concurrent NFsim; writes results_h2h_nfsim_smoke.txt.
"""
import argparse
import hashlib
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common
import numba as nb
import numpy as np

from ezgillespz.nf import gstore

VERSION = "h2h_nfsim 3 (31 Oct 2026): the NFsim pilot is lengthened x4 until its CPU clock reads >= 0.2 s (2's smoke: 0 s on 45 events -> ZeroDivisionError); windows whose CPU delta reads 0 are dropped"
KSRC_PR = "908336b1364e"
HERE = _common.RESULTS
TLBR = os.path.join(_common.ROOT, "benchmarks", "tlbr_gel", "models")
TLBR_ORDER = ["sol_L20", "sol_L40", "sol_L80", "sol_L160", "sol_x1", "sol_x4",
              "gel_L20", "gel_L40", "gel_L80", "gel_L160", "gel_x1", "gel_x4"]
CORPUS = [("ft_tlbr", 1, 1.0), ("ft_tlbr", 1, 10.0), ("ft_tlbr", 10, 1.0), ("ft_tlbr", 10, 10.0),
          ("ft_tlbr", 100, 1.0), ("ft_tlbr", 100, 10.0),
          ("edg_branched_polymer", 1, 1.0), ("edg_branched_polymer", 10, 1.0), ("edg_branched_polymer", 100, 1.0),
          ("edg_branched_polymer", 1000, 1.0)]
BURN = 5.0
PILOT_CPU = 0.2                                            # s of NFsim CPU the pilot must read (clock resolution ~1-16 ms)
NPAR = 16
NOBS_SEED = 4242
_NF = re.compile(r"You just simulated\s+(\d+)\s+reactions in\s+([0-9.eE+-]+)s")
_NFV = re.compile(r"NFsim\s+v?([0-9][0-9.]*)", re.I)
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def md5s(b, n=12):
    return hashlib.md5(b).hexdigest()[:n]


def default_nfsim():
    try:
        # find the package without importing it: bionetgen's __init__ imports cement
        import importlib.util
        d = os.path.dirname(importlib.util.find_spec("bionetgen").origin)
        for sub in (("bng-win", "bin", "NFsim.exe"), ("bng-linux", "bin", "NFsim"), ("bng-mac", "bin", "NFsim")):
            p = os.path.join(d, *sub)
            if os.path.exists(p):
                return p
    except Exception:
        pass
    return None


# ------------------------------------------------------------------------------------------------------- NFsim
def nf_run(exe, xml, T, seed, flags, species=False, limit=7200):
    """One NFsim run to model time T: dict(events, cpu, wall, species=[(n_molecules, n_bonds, count)]) or None."""
    d = tempfile.mkdtemp(prefix="h2hnf_")
    try:
        cmd = [exe, "-xml", xml, "-o", os.path.join(d, "o.gdat"), "-sim", repr(float(T)), "-oSteps", "1",
               "-seed", str(int(seed))] + list(flags)
        if species:
            cmd += ["-ss", os.path.join(d, "final.species")]
        w0 = time.perf_counter()
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=d, timeout=limit)
        wall = time.perf_counter() - w0
        txt = p.stdout + p.stderr
        m = _NF.search(txt)
        if not m:
            return None
        out = dict(events=int(m.group(1)), cpu=float(m.group(2)), wall=wall, text=txt[:400])
        if species:
            out["species"] = read_species(os.path.join(d, "final.species"))
        return out
    except subprocess.TimeoutExpired:
        return None
    finally:
        shutil.rmtree(d, ignore_errors=True)


def read_species(path):
    if not os.path.exists(path):
        return None
    rows = []
    for l in open(path, encoding="utf-8", errors="replace"):
        l = l.strip()
        if not l or l.startswith("#") or l.startswith("begin") or l.startswith("end"):
            continue
        f = l.split()
        if len(f) < 2:
            continue
        sp, cnt = f[-2], f[-1]
        try:
            c = int(round(float(cnt)))
        except ValueError:
            continue
        nm = sp.count(".") + 1
        nbd = len(re.findall(r"!\d+", sp)) // 2
        rows.append((nm, nbd, c))
    return rows


def obs_from_species(rows):
    tot = sum(nm * c for nm, _, c in rows)
    free = sum(c for nm, _, c in rows if nm == 1)
    largest = max((nm for nm, _, c in rows if c > 0), default=0)
    bonds = sum(nbd * c for _, nbd, c in rows)
    return dict(tot=tot, bound=(tot - free) / tot if tot else float("nan"), largest=largest, free=free, bonds=bonds)


def nfsim_version(exe):
    try:
        p = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=60)
        m = _NFV.search(p.stdout + p.stderr)
        if m:
            return m.group(1), (p.stdout + p.stderr).strip().splitlines()[0][:120]
        p = subprocess.run([exe], capture_output=True, text=True, timeout=60)
        m = _NFV.search(p.stdout + p.stderr)
        return (m.group(1) if m else "?"), (p.stdout + p.stderr).strip().splitlines()[0][:120] if (p.stdout + p.stderr).strip() else "?"
    except Exception as ex:
        return "?", str(ex)[:120]


# ------------------------------------------------------------------------------------- the ensemble measurement
NCPU = 256
TARGET_EV = 5000                       # events per walker in a timed segment
MAX_LAUNCH = 1.0                       # seconds
BURN_RELAX = 5.0                       # relaxation times of evolved start
FILL = 0.80                            # of the GPU's memory
GEL = ["ft_tlbr", "ss_tlbr_rings", "combo_symmetric_rings", "edg_branched_polymer", "ss_symmetric_homopoly",
       "nf_linear_polymer", "ss_long_polymer"]


def evolve(gm, n, device, kr, seed, variant="base"):
    """The evolved start: 5 relaxation times (5 / kr), untimed, which also warms every kernel so compilation is
    excluded. 5 / kr is enough for a *timing* state (the law was checked at 50-200 / kr in the check run), and it
    has to be: at S = 100 the system does ~15,000 events per walker per relaxation time, so a longer burn-in would
    cost many times the timed segment. The timed round prints the largest complex at both ends, which is the guard
    that the state was evolved. Returns the engine and the measured events per walker per time unit."""
    e = gstore.Engine(gm, n=n, seed=seed, device=device, variant=variant)
    t_burn = BURN_RELAX / kr
    e.run(t_burn, chunks=max(1, int(BURN_RELAX)))
    return e, float(e.EV.sum()) / n / t_burn


def timed(e, tau, chunks):
    ev0 = int(e.EV.sum())
    t0 = time.perf_counter()
    e.run(tau, chunks=chunks)
    wall = time.perf_counter() - t0
    return int(e.EV.sum()) - ev0, wall


def one_point(name, S, kfx, devices, reps, wall_cap, kr, gm, variant="base", ngpu=None, tag=""):
    """One point's ensemble throughput. devices: ["cpu", "gpu"]; kr: the unbinding constant."""
    rows = {}
    eng = {}
    for dev in devices:
        n = NCPU if dev == "cpu" else ngpu
        try:
            e, rate = evolve(gm, n, dev, kr, 909, variant)
        except Exception as ex:
            say("  %-22s S %-4d kfx %-5g %-3s could not be started: %s" % (name, S, kfx, dev, ex))
            continue
        if e.flags():
            say("  %-22s S %-4d kfx %-5g %-3s %d walkers FLAGGED -> the number is void (FAIL)"
                % (name, S, kfx, dev, e.flags()))
            rows[dev] = None
            continue
        tau = TARGET_EV / max(rate, 1e-9)
        ev, w = timed(e, tau / 8.0, 1)                                  # pilot: size the launches from it
        per_s = ev / max(w, 1e-9)
        chunks = max(1, int(math.ceil((n * TARGET_EV / max(per_s, 1.0)) / MAX_LAUNCH)))
        eng[dev] = (e, tau, chunks, n)
    best = {d: None for d in eng}
    mx_at = {d: (float(eng[d][0].largest().mean()), 0.0) for d in eng}
    for rep in range(reps):
        for dev in [d for d in devices if d in eng]:                    # interleaved across devices
            e, tau, chunks, n = eng[dev]
            t0 = time.perf_counter()
            ev, w = timed(e, tau, chunks)
            mx_at[dev] = (mx_at[dev][0], float(e.largest().mean()))
            if time.perf_counter() - t0 > wall_cap:
                say("  %-22s S %-4d kfx %-5g %-3s rep %d exceeded the %g s cap -> capped, not a rate"
                    % (name, S, kfx, dev, rep + 1, wall_cap))
                best[dev] = "capped"
                continue
            if best[dev] is None or best[dev] == "capped" or ev / w > best[dev][0]:
                best[dev] = (ev / w, ev, w, chunks)
    for dev in [d for d in devices if d in eng]:
        e, tau, chunks, n = eng[dev]
        b = best[dev]
        if b == "capped" or b is None:
            rows[dev] = None
            continue
        r, ev, w, ch = b
        rows[dev] = r
        mx0, mx1 = mx_at[dev]
        drift = abs(mx1 - mx0) / max(mx1, 1.0)
        say("  %-22s S %-6d kfx %-5g %-3s%s n %6d  %9.2f M ev/s   %8.2f ms/launch (%d)  %8.0f B/walker  "
            "largest %7.0f -> %7.0f (%.1f %%)  draws/ev %.2f  nulls %d%s"
            % (name, gm.NM, kfx, dev, tag, n, r / 1e6, 1000 * w / ch, ch, e.bytes_per_walker(), mx0, mx1, 100 * drift,
               e.DRW.sum() / max(e.EV.sum(), 1), int(e.NUL.sum()),
               "  FLAGGED" if e.flags() else ("  <-- largest still moving: the start was not evolved" if drift > 0.05 else "")))
    if "cpu" in rows and "gpu" in rows and rows["cpu"] and rows["gpu"]:
        say("  %-22s S %-6d kfx %-5g GPU / CPU = %.1f x" % (name, gm.NM, kfx, rows["gpu"] / rows["cpu"]))
    return gm.NM, rows


def gpu_total():
    from numba import cuda
    return cuda.current_context().get_memory_info()[1]


def ngpu_for(gm, variant, total):
    e = gstore.Engine(gm, n=1, seed=1, device="cpu", variant=variant)
    b = e.bytes_per_walker()
    n = 65536
    while n > 32 and n * b > FILL * total:
        n //= 2
    return n, b


# ------------------------------------------------------------------------------------------------------- points
def load_point(pt, tmp):
    """(label, XmlRules for gstore, NFsim xml path, k_off)."""
    if pt[0] == "tlbr":
        xml = os.path.join(TLBR, "tlbr_%s.xml" % pt[1])
        R = gstore.XmlRules(xml)
        label = "tlbr %s" % pt[1]
    else:
        _, name, S, kfx = pt
        R = gstore.XmlRules(_common.corpus_xml(name)).scaled(S, kfx)
        label = "%s S %d kfx %g" % (name, S, kfx)
        if (S, kfx) == (1, 1.0):
            xml = _common.corpus_xml(name)
        else:
            import nfsim_gel as NG
            xml = NG.patched_xml(name, S, kfx, tmp)
    kr = min(r.rate[1] for r in R.rules if r.order == 1)
    return label, R, xml, kr


def wstats(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ma, mb = a.mean(), b.mean()
    va = a.var(ddof=1) / len(a) if len(a) > 1 else 0.0
    vb = b.var(ddof=1) / len(b) if len(b) > 1 else 0.0
    se = math.sqrt(va + vb)
    if se == 0:
        return ma, mb, (0.0 if ma == mb else float("inf"))
    return ma, mb, (ma - mb) / se


def gstore_one(gm, t0, T, seed):
    nb.set_num_threads(1)
    try:
        x = gstore.Engine(gm, n=1, seed=seed, variant="base")
        x.run(t0)
        ev0, w0 = int(x.EV[0]), time.perf_counter()
        x.run(T)
        if x.flags():
            return None
        return 1e6 * (time.perf_counter() - w0) / max(int(x.EV[0]) - ev0, 1)
    finally:
        nb.set_num_threads(nb.config.NUMBA_NUM_THREADS)


def gstore_obs(gm, t_obs, n=256):
    e = gstore.Engine(gm, n=n, seed=NOBS_SEED, device="cpu", variant="base")
    e.run(t_obs, chunks=4)
    if e.flags():
        return None
    sh = e.size_hist(1)
    free = sh[:, 0].astype(float)
    return dict(tot=gm.NM, bound=(gm.NM - free) / gm.NM, largest=e.largest().astype(float), free=free,
                bonds=e.bonds().astype(float))


# ------------------------------------------------------------------------------------------------------- one point
def run_point(pt, a, exe, tmp, tests, summary):
    label, R, xml, kr = load_point(pt, tmp)
    try:
        gm = gstore.GStoreModel(R)
    except Exception as ex:
        say("%s: gstore refuses: %s" % (label, ex))
        summary["refused"].append(label)
        return
    say("")
    say("== %s: %d molecules, k_off %g, NFsim xml %s (md5 %s)" % (label, gm.NM, kr, os.path.basename(xml),
                                                              md5s(open(xml, "rb").read())))
    fails = []
    # pilot (NFsim, seed 0): rate and cost per event in the early run
    # NFsim's CPU clock reads 0 s on a short run (Windows clock() resolution): lengthen the pilot x4 until it reads
    # PILOT_CPU s (or the burn budget is spent), so us/event is measured, not 0 / events
    tp = 0.5 / kr
    p = nf_run(exe, xml, tp, 0, ["-cb"], limit=a.burn_budget)
    spent = p["cpu"] if p else 0.0
    while p and p["events"] > 0 and p["cpu"] < PILOT_CPU and spent < a.burn_budget / 4:
        tp *= 4
        p = nf_run(exe, xml, tp, 0, ["-cb"], limit=a.burn_budget)
        spent += p["cpu"] if p else 0.0
    if not p or p["events"] == 0 or p["cpu"] <= 0:
        say("  NFsim pilot failed (%s)" % ("timeout" if p is None else "no events" if p["events"] == 0 else "cpu reads 0 s"))
        summary["judge"].append(label + " NFsim pilot")
        return
    rate = p["events"] / tp
    us_p = 1e6 * p["cpu"] / p["events"]
    t0 = BURN / kr
    short = False
    if rate * t0 * us_p / 1e6 > a.burn_budget:
        t0 = a.burn_budget / (rate * us_p / 1e6)
        short = True
    ev_win = min(a.events, a.cap * 1e6 / us_p)
    T = ev_win / rate
    t_obs = t0 + T
    say("  t0 %.4g (%s), window T %.4g (~%.0f events at NFsim's pilot rate %.3g / time, %.2f us/event), t_obs %.4g"
        % (t0, "short burn-in: %.2f / k_off" % (t0 * kr) if short else "%g / k_off" % BURN, T, ev_win, rate, us_p, t_obs))
    if short:
        summary["short"].append(label)
    row = dict(label=label, NM=gm.NM)
    # NFsim one process, -cb and -bscb
    nf_tr = {"-cb": [], "-bscb": []}
    for fl in ("-cb", "-bscb"):
        us = []
        for s in range(1, a.reps + 1):
            ra = nf_run(exe, xml, t0, s, [fl])
            rb = nf_run(exe, xml, t_obs, s, [fl], species=True)
            if ra and rb and rb["events"] > ra["events"] and rb["cpu"] > ra["cpu"]:
                us.append(1e6 * (rb["cpu"] - ra["cpu"]) / (rb["events"] - ra["events"]))
                if rb.get("species"):
                    nf_tr[fl].append(obs_from_species(rb["species"]))
        row["nf1" + fl] = (min(us), max(us)) if us else None
        if not us:
            fails.append("NFsim 1-proc " + fl)
    # NFsim 16 at once, -cb
    seeds = list(range(101, 101 + a.npar))
    with ThreadPoolExecutor(a.npar) as ex:
        wa = time.perf_counter()
        A = list(ex.map(lambda s: nf_run(exe, xml, t0, s, ["-cb"]), seeds))
        wa = time.perf_counter() - wa
        wb = time.perf_counter()
        B = list(ex.map(lambda s: nf_run(exe, xml, t_obs, s, ["-cb"], species=True), seeds))
        wb = time.perf_counter() - wb
    ok = [(x, y) for x, y in zip(A, B) if x and y and y["events"] > x["events"] and y["cpu"] > x["cpu"]]
    if len(ok) == len(seeds):
        usp = [1e6 * (y["cpu"] - x["cpu"]) / (y["events"] - x["events"]) for x, y in ok]
        dev_ = sum(y["events"] - x["events"] for x, y in ok)
        row["nf16"] = dict(us_med=statistics.median(usp), ens_wall=dev_ / max(wb - wa, 1e-9), ens_cpu=sum(1e6 / u for u in usp))
        for x, y in ok:
            if y.get("species"):
                nf_tr["-cb"].append(obs_from_species(y["species"]))
    else:
        row["nf16"] = None
        fails.append("NFsim 16 at once (%d of %d ran)" % (len(ok), len(seeds)))
    # gstore one thread
    g1 = [v for v in (gstore_one(gm, t0, T, s) for s in range(1, a.reps + 1)) if v is not None]
    row["g1"] = (min(g1), max(g1)) if g1 else None
    if not g1:
        fails.append("gstore 1 thread")
    # gstore ensembles
    ens = {}
    devs = [("cpu", "base", NCPU)]
    if not a.no_gpu:
        total = gpu_total()
        for v in ("base", "base+coop"):
            devs.append(("gpu", v, ngpu_for(gm, v, total)[0]))
    for dev, v, n in devs:
        try:
            _, rows = one_point(label, 1, 1.0, [dev], a.reps, a.wall, kr, gm, variant=v, ngpu=n if dev == "gpu" else None,
                                tag=" " + v)
            r = rows.get(dev)
        except Exception as ex_:
            say("  gstore %s %s failed: %s" % (dev, v, ex_))
            r = None
        ens[(dev, v)] = (r, n)
        if r is None:
            fails.append("gstore %s %s" % (dev, v))
    row["ens"] = ens
    # observables
    gobs = gstore_obs(gm, t_obs)
    if gobs is None:
        fails.append("gstore observables (flag)")
    say("  observables at t_obs (NFsim -cb %d trajectories, -bscb %d; gstore CPU base %d walkers, seed %d):"
        % (len(nf_tr["-cb"]), len(nf_tr["-bscb"]), 256, NOBS_SEED))
    if gobs is not None:
        for fl in ("-cb", "-bscb"):
            tr = nf_tr[fl]
            if len(tr) < 2:
                if fl == "-cb":
                    fails.append("NFsim species (-ss) missing")
                continue
            tots = {t["tot"] for t in tr}
            if tots != {gm.NM}:
                say("  %s: molecule totals %s != gstore's %d -> not one model" % (fl, sorted(tots), gm.NM))
                if fl == "-cb":
                    summary["notone"].append(label)
                continue
            for k in ("bound", "largest", "free", "bonds"):
                mn, mg, z = wstats([t[k] for t in tr], gobs[k])
                say("    %-6s %-8s NFsim %12.5g  gstore %12.5g  z %+7.2f%s" % (fl, k, mn, mg, z, "" if fl == "-cb" else "  (not gated)"))
                if fl == "-cb":
                    tests.append((label, k, z))
            qn = np.quantile([t["largest"] for t in tr], [0.1, 0.5, 0.9])
            qg = np.quantile(gobs["largest"], [0.1, 0.5, 0.9])
            say("    %-6s largest q10/50/90  NFsim %s  gstore %s" % (fl, "/".join("%.0f" % q for q in qn), "/".join("%.0f" % q for q in qg)))
    # rows
    def r1(v):
        return "%8.3f" % (1.0 / v[0]) if v else "  failed"
    say("  per trajectory (M events / wall-s of one realisation):  NFsim -cb 1 proc %s  (-bscb %s)  NFsim 16 at once %s  "
        "gstore 1 thread %s  %s" % (r1(row["nf1-cb"]), r1(row["nf1-bscb"]),
                                    "%8.3f" % (1.0 / row["nf16"]["us_med"]) if row["nf16"] else "  failed", r1(row["g1"]),
                                    "  ".join("gstore %s %s n %d %.4f" % (d, v, n, (r / n) / 1e6) if r else "gstore %s %s failed" % (d, v)
                                              for (d, v), (r, n) in ens.items())))
    say("  ensemble (M events / wall-s, whole machine):  NFsim 1 proc %s  NFsim 16 at once %s (sum 1/us %s)  gstore 1 thread %s  %s"
        % (r1(row["nf1-cb"]), "%8.2f" % (row["nf16"]["ens_wall"] / 1e6) if row["nf16"] else "failed",
           "%8.2f" % (row["nf16"]["ens_cpu"] / 1e6) if row["nf16"] else "-", r1(row["g1"]),
           "  ".join("gstore %s %s %.2f" % (d, v, r / 1e6) if r else "gstore %s %s failed" % (d, v) for (d, v), (r, n) in ens.items())))
    if fails:
        summary["judge"].append("%s: %s" % (label, ", ".join(fails)))
    summary["rows"].append(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default="")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--events", type=float, default=2e5)
    ap.add_argument("--cap", type=float, default=120.0, help="NFsim one-core seconds per timed window (sizes T)")
    ap.add_argument("--burn-budget", type=float, default=900.0)
    ap.add_argument("--wall", type=float, default=600.0)
    ap.add_argument("--npar", type=int, default=NPAR)
    ap.add_argument("--nfsim", default=default_nfsim())
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.smoke:
        a.reps, a.events, a.npar, a.cap, a.burn_budget = 2, 2e4, 4, 10.0, 60.0
        if not a.points:
            a.points = "tlbr:sol_L20,corpus:ft_tlbr:1:1"
    out = a.out or os.path.join(HERE, "results_h2h_nfsim%s.txt" % ("_smoke" if a.smoke else ""))
    pts = [("tlbr", m) for m in TLBR_ORDER] + [("corpus",) + p for p in CORPUS]
    pts += [("corpus", nm, 1, 1.0) for nm in GEL if nm not in ("ft_tlbr", "edg_branched_polymer")]
    if a.points:
        want = []
        for s in a.points.split(","):
            f = s.split(":")
            want.append(("tlbr", f[1]) if f[0] == "tlbr" else ("corpus", f[1], int(f[2]), float(f[3])))
        pts = want
    say("h2h_nfsim: gstore 6 vs NFsim 1.14.3 on ONE machine - per trajectory and ensemble, and the outputs side by side")
    say("%s; started %s" % (VERSION, time.strftime("%Y-%m-%d %H:%M")))
    say("pre-registration: this file's docstring (points, tools, time, estimators, agreement test, edg rule, verdict)")
    try:
        cpu = platform.processor() or "?"
        if os.name == "nt":
            cpu = subprocess.run(["wmic", "cpu", "get", "name"], capture_output=True, text=True, timeout=30).stdout.split("\n")[1].strip() or cpu
    except Exception:
        pass
    gpu = "-"
    if not a.no_gpu:
        try:
            from numba import cuda
            gpu = cuda.get_current_device().name.decode() if isinstance(cuda.get_current_device().name, bytes) else cuda.get_current_device().name
        except Exception as ex:
            gpu = "unavailable (%s)" % ex
    say("machine: %s, %s; cpu %s; %d logical CPUs; GPU %s; python %s, numpy %s, numba %s (%d threads)"
        % (platform.node(), platform.platform(), cpu, os.cpu_count() or 0, gpu, platform.python_version(), np.__version__,
           nb.__version__, nb.config.NUMBA_NUM_THREADS))
    ksrc = md5s(gstore.KSRC.encode())
    gh = "?"
    try:
        gh = subprocess.run(["git", "-C", _common.ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            timeout=30).stdout.strip() or "?"
    except Exception:
        pass
    say("gstore: %s; gstore.py md5 %s; KSRC md5 %s (%s the recorded run's kernel %s); KSRC_COOP md5 %s; BUD %d; package %s @ %s"
        % (gstore.VERSION[:60], md5s(open(gstore.__file__, "rb").read()), ksrc, "=" if ksrc == KSRC_PR else "!= (NOT", KSRC_PR,
           md5s(gstore.KSRC_COOP.encode()), gstore.BUD, _common.ROOT, gh))
    if not a.nfsim or not os.path.exists(a.nfsim):
        say("NFsim not found (%s)" % a.nfsim)
        say("VERDICT: JUDGE no NFsim")
        open(out, "w", encoding="utf-8").write("\n".join(OUT) + "\n")
        return 1
    v, vl = nfsim_version(a.nfsim)
    say("NFsim: %s (md5 %s); version %s ('%s'); flags -cb (primary), -bscb (check); %d processes at once for the "
        "whole-machine column" % (a.nfsim, md5s(open(a.nfsim, "rb").read()), v, vl, a.npar))
    say("protocol: BURN %g / k_off (budget %g s of NFsim), window min(%.0e events, %g s NFsim), best of %d seeds; "
        "gstore ensembles: one_point (~%d events / walker / segment, launches <= %g s)"
        % (BURN, a.burn_budget, a.events, a.cap, a.reps, TARGET_EV, MAX_LAUNCH))
    tests, summary = [], dict(rows=[], judge=[], refused=[], short=[], notone=[])
    tmp = tempfile.mkdtemp(prefix="h2hxml_")
    t00 = time.time()
    for pt in pts:
        try:
            run_point(pt, a, a.nfsim, tmp, tests, summary)
        except Exception as ex:
            say("%s: FAILED %s: %s" % (pt, type(ex).__name__, ex))
            summary["judge"].append("%s: exception" % (pt,))
    shutil.rmtree(tmp, ignore_errors=True)
    say("")
    K = len(tests)
    from statistics import NormalDist
    zK = NormalDist().inv_cdf(1 - 0.01 / (2 * K)) if K else float("nan")
    bad = [(l, k, z) for l, k, z in tests if not abs(z) <= zK]
    say("AGREEMENT (gated): %d tests, bar |z| <= %.2f (family-wise 1 %%): %s" % (K, zK, "PASS" if (K and not bad and not summary["notone"]) else "FAIL"))
    for l, k, z in bad:
        say("  beyond the bar: %s %s z %+.2f" % (l, k, z))
    for l in summary["notone"]:
        say("  not one model (molecule totals differ): %s" % l)
    # edg fairness
    ed = [r for r in summary["rows"] if r["label"].startswith("edg_branched_polymer")]
    if len(ed) >= 2:
        say("")
        say("edg fairness:")
        xs, ys, yb = [], [], []
        for r in ed:
            if r["nf1-cb"]:
                xs.append(math.log(r["NM"])); ys.append(math.log(r["nf1-cb"][0]))
            say("  %-36s %6d molecules  NFsim -cb %9.2f us/event  -bscb %s" % (r["label"], r["NM"], r["nf1-cb"][0] if r["nf1-cb"] else float("nan"),
                                                                             "%9.2f" % r["nf1-bscb"][0] if r["nf1-bscb"] else "failed"))
        if len(xs) >= 2:
            sl = np.polyfit(xs, ys, 1)[0]
            say("  log-log slope of NFsim -cb us/event vs molecules: %.2f (1 = linear in N)" % sl)
        edg_ok = not any(l.startswith("edg_branched_polymer") for l, _, _ in bad)
        say("  edg agreement %s -> edg ratios %s; quoted against NFsim's faster exact flag per point (rows above)"
            % ("passed" if edg_ok else "FAILED", "QUOTABLE" if edg_ok else "NOT quotable"))
    say("")
    say("short burn-in points (timing in the transient, marked): %s" % (", ".join(summary["short"]) or "none"))
    say("refused by gstore: %s" % (", ".join(summary["refused"]) or "none"))
    say("tool failures: %s" % ("; ".join(summary["judge"]) or "none"))
    say("finished %s (%.0f min)" % (time.strftime("%Y-%m-%d %H:%M"), (time.time() - t00) / 60))
    if bad or summary["notone"] or not K:
        verdict = "FAIL agreement %s" % (",".join(sorted({l for l, _, _ in bad} | set(summary["notone"]))) or "no tests")
    elif summary["judge"]:
        verdict = "JUDGE tool failures on %d points (agreement passed)" % len(summary["judge"])
    else:
        verdict = "PASS"
    say("VERDICT: %s" % verdict)
    open(out, "w", encoding="utf-8").write("\n".join(OUT) + "\n")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
