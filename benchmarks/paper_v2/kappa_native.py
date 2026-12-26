"""
kappa_native.py - KaSim's own models (KappaTools v4.1.3.1 examples/), written into BNGL by ka2bngl.py, run by our
engine and by KaSim on the original Kappa text: same law first, then speed.

The other direction of the Kappa suite is kappa_bench.py (our BNGL models -> Kappa via TRuML).

Steps:
  translate  every model group (MODELS below) through ka2bngl: translated or refused, by class. Seconds, no simulation.
  check      per translated group: BNG2.pl writeXML on the BNGL; a KaSim pilot (--pilot-events events) sets T_chk so a
             KaSim run does about --check-events events; our network-free engine (package validation/nf/ssa_check.ours,
             CPU, --walkers) against --runs KaSim runs of the ORIGINAL Kappa text (output-only %mod lines removed, our
             observable names added), every observable's law at T_chk by lawtest.counts, Holm over the family, alpha
             1e-3. Control (must be rejected): KaSim to 2 T_chk on the first checked group.
  speed      per group the check passed (results_kappa_native_check.json): KaSim one process (us per event over
             [0, T_chk], start-up run subtracted, median of --repeats) and on the whole machine (P processes); ours on the
             GPU and the CPU engine (package speed_bench's child: warm pass, events per second over all walkers).

  python kappa_native.py translate|check|speed [--smoke] [--only tag,...]
"""
import argparse, glob, json, math, os, re, subprocess, sys, time, traceback, warnings
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common
import ka2bngl as K2B
import kappa_bench as KB          # kasim(), row_at(), ours_sample(), lt(), machine helpers

VERSION = "kappa_native 5 (30 Nov 2026): speed - a row is LOADED when its probe, taken before the row after a 5 s rest, exceeds 1.5x the median of all rows' pre-row probes (4 took max(pre, post) against a cold first probe: the post probe, right after 16 KaSim processes + the GPU/CPU legs, read 1.5-1.7x on 19 of 25 rows of a run on an idle machine); pre, post and start probes recorded per row; check's control assert names the model it was placed on | kappa_native 4 (28 Nov 2026): speed - a child timeout is a row error, not the job's end; JSON written after every row; a load probe per row marks LOADED rows; ka2bngl 2 drops dead '.' variants | kappa_native 3 (27 Nov 2026): check's control goes on the first checked model whose law moves between T and 2 T (z >= 6 on ours alone; 2 put it on 101, stationary by T, blind at p 0.607) + an assert that it was placed; check exits 1 on a FAIL verdict (2 exited 0) | 2 (27 Nov 2026): perl found on PATH or in Git for Windows usr\\bin (cmd.exe's PATH lacks it); 1 (24 Nov 2026): KaSim's own models via ka2bngl; translate / check / speed"
LOAD_X = 1.5                     # 5: speed rows whose pre-row probe exceeds the median pre-row probe by this are marked LOADED
LOAD_REST = 5.0                  # 5: seconds of rest before each pre-row probe (lets clocks recover from the previous row)
CTRL_Z = 6.0                      # 3: control placement bar, z of ours(2T) - ours(T) at KaSim's n
HERE = _common.RESULTS
MROOT = os.environ.get("KAPPA_EXAMPLES", os.path.join(_common.WORK, "KappaTools", "examples"))   # KappaTools v4.1.3.1 examples/
WORK = os.path.join(KB.WORK, "native")
B = "benchmarks/CMSB2017-KaDe-tool-paper"
T = "benchmarks/KaSa-tool-paper/tgf"


def _models():
    M = []
    for x in ["101", "MDT", "abc", "abc-cflow", "abc-pert", "abc-by-tok", "poly", "synth", "toy_Wnt"]:
        M.append((x, "kappa", [x + ".ka"]))
    for fam in ["kin_phos", "kin_phos_equal_rate", "n_phos_sites", "n_phos_sites_with_counter"]:
        d = "kinase_phosphatase" if fam.startswith("kin_phos") else fam
        for k in range(1, 11):
            M.append(("%s_%d" % (fam, k), "kappa", ["%s/%s/%s_%d.ka" % (B, d, fam, k)]))
    M += [("sos", "kappa", ["large/sos/sos.ka"]),
          ("sos_perturb", "kappa", ["large/sos/sos.ka", "large/sos/perturb.ka"]),
          ("minikai", "kappa", ["large/minikai/minikai_counters.ka"]),
          ("ensemble", "kappa", ["large/ensemble/ensemble.ka", "large/ensemble/init_ensemble.ka"]),
          ("machine", "kappa", ["benchmarks/KaSa-tool-paper/large/machine/machine.ka"]),
          ("tgf_2017", "kappa", [T + "/20170401/kappa/NTactivationTGF.ka"]),
          ("tgf_v19", "kappa", [T + "/V19/NTactivationTGF_19.ka"]),
          ("tgf_v20", "kappa", [T + "/V20/NTactivationTGF_20.ka"]),
          ("tgf_v21", "kappa", [T + "/V21/NTactivationTGF_21.ka"]),
          ("tgf_2018", "kappa", sorted(os.path.relpath(p, MROOT).replace("\\", "/") for p in glob.glob(os.path.join(MROOT, T, "20180419", "*.ka"))))]
    for x in ["Repressilator", "egfr_net", "egfr_net_red", "test_continue"]:
        M.append(("bngl_" + x, "BNGL-origin", ["%s/BNGL/%s.ka" % (B, x)]))
    for x in ["fceri_fyn", "fceri_fyn_lig", "fceri_fyn_trimer", "fceri_gamma2", "fceri_ji", "fceri_ji_red", "fceri_lyn_745", "fceri_trimer"]:
        M.append(("bngl_" + x, "BNGL-origin", ["%s/BNGL/FceriModels/%s.ka" % (B, x)]))
    return M


MODELS = _models()
NOT_RUN = {"big (big_0/1/2)": "big_1.ka (5.6 MB, generated initial state) not run",
           "TCCB2018-local-traces/*": "byte-identical copies of KaSa-tool-paper/tgf",
           "KaSa-tool-paper/BNGL/*": "copies of CMSB2017-KaDe-tool-paper/BNGL",
           "tgf/20170401 scenario*/dimer/perturbation": "fragments loaded with NTactivationTGF.ka, not models",
           "man/kappa/*, syntax_highlighting_plugins/*": "manual and syntax snippets"}


def read(files):
    return [open(os.path.join(MROOT, f), encoding="utf-8", errors="replace").read() for f in files]


def bng2():
    import importlib.util                     # locate pip bionetgen's BNG2.pl without importing it (its CLI needs cement)
    plat = {"win32": "bng-win", "darwin": "bng-mac"}.get(sys.platform, "bng-linux")
    return os.path.join(importlib.util.find_spec("bionetgen").submodule_search_locations[0], plat, "BNG2.pl")


def perl():
    # cmd.exe's PATH has Git\cmd but not Git\usr\bin (where Git for Windows keeps perl). Use PATH's perl, else Git's.
    import shutil
    p = shutil.which("perl")
    if p:
        return p
    for root in (os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)", "")):
        c = os.path.join(root, "Git", "usr", "bin", "perl.exe")
        if root and os.path.exists(c):
            return c
    raise RuntimeError("perl not found (PATH, Git for Windows usr\\bin): BNG2.pl needs it")


def to_xml(rec, d):
    # Git for Windows' perl (MSYS) resolves BNG2.pl's FindBin wrongly from a Windows path: give it the MSYS form
    msys = lambda p: re.sub(r"^([A-Za-z]):", lambda m: "/" + m.group(1).lower(), os.path.abspath(p).replace("\\", "/"))
    env = dict(os.environ)
    env["PERL5LIB"] = msys(os.path.join(os.path.dirname(bng2()), "Perl2"))
    p = subprocess.run([perl(), msys(bng2()), os.path.basename(rec["bngl"])], cwd=d, capture_output=True, text=True, timeout=600, env=env)
    x = os.path.splitext(rec["bngl"])[0] + ".xml"
    if p.returncode or not os.path.exists(x):
        raise RuntimeError("BNG2.pl writeXML failed: " + ((p.stdout + p.stderr).strip().splitlines() or ["?"])[-1][:200])
    return x


def prepare(tag, files):
    d = os.path.join(WORK, tag)
    rec = K2B.translate(read(files), d, name="m")
    if "refused" in rec:
        return rec
    rec["xml"] = to_xml(rec, d)
    return rec


# ----------------------------------------------------------------------------- translate
def cmd_translate(args, say):
    by = {}
    out = []
    for tag, origin, files in MODELS:
        if args.only and tag not in args.only.split(","):
            continue
        rec = K2B.translate(read(files))
        c = rec.get("class", "translated")
        by.setdefault((origin, c), []).append(tag)
        line = ("%-28s %-11s " % (tag, origin)) + (
            "REFUSED %s: %s" % (c, rec["refused"][:150]) if "refused" in rec else
            "Kappa %d syntax, %d Kappa rules -> %d BNGL rules (LHS split %d, RHS split %d, |Aut|>1 %d, deletions %d), %d observables%s%s"
            % (rec["syntax"], rec["kappa_rules"], rec["bngl_rules"], rec["split_lhs"], rec["split_rhs"], rec["aut_gt1"], rec["deletions"],
               len(rec["observables"]), " (generated: none usable in the model)" if rec.get("auto_observables") else "",
               (", dropped: " + ", ".join(rec["dropped_observables"][:6])) if rec["dropped_observables"] else ""))
        say(line)
        out.append(dict(tag=tag, origin=origin, files=files, **{k: v for k, v in rec.items() if not k.endswith("_text")}))
    say("\nby origin and outcome:")
    for (o, c), v in sorted(by.items()):
        say("  %-11s %-22s %3d  %s" % (o, c, len(v), ", ".join(v[:8]) + (" ..." if len(v) > 8 else "")))
    say("not run: " + "; ".join("%s (%s)" % kv for kv in NOT_RUN.items()))
    json.dump(out, open(os.path.splitext(args.out)[0] + ".json", "w"), indent=1)
    return 0


# ----------------------------------------------------------------------------- check
def pilot_T(rec, args):
    """Simulated time at which KaSim has done about --check-events events (pilot of --pilot-events, linear)."""
    T = 1.0
    for _ in range(12):
        r = KB.kasim(rec["kasim"], T, 7, extra=rec["kasim_extra"], timeout=args.timeout)
        if not r["ok"]:
            raise RuntimeError("KaSim pilot: " + r["why"])
        ev = r["events"]
        if ev >= args.pilot_events or (ev == 0 and T > 1e6):
            break
        T = T * (10.0 if ev < args.pilot_events / 100 else max(1.5, args.pilot_events / max(ev, 1)))
    if ev == 0:
        raise RuntimeError("KaSim does no events (deadlock at t 0)")
    return T * args.check_events / ev, ev, T


def check_one(R, LT, tag, files, args, control):
    import numpy as np
    rec = prepare(tag, files)
    if "refused" in rec:
        R.say("%s: refused (%s: %s)" % (tag, rec["class"], rec["refused"])); return "refused", rec
    Tc, ev_p, T_p = pilot_T(rec, args)
    Tp = Tc * float(os.environ.get("KN_PLANT_T", "1"))          # planted fault: ours at a later time
    o2 = None
    if control:                                                 # 3: ours also at 2 T, for the control's placement only
        sys.path.insert(0, os.path.join(KB.REPO, "validation", "nf"))
        import ssa_check as sc
        ts = sorted({0.0, Tp, 2 * Tc})                          # ours reads at increasing times
        names, oo, ev, _ = sc.ours(rec["xml"], args.walkers, ts, seed=11)
        o0, o, o2 = oo[0], oo[ts.index(Tp)], oo[ts.index(2 * Tc)]
    else:
        names, o0, o, ev = KB.ours_sample(rec["xml"], args.walkers, Tp)
    seeds = [3001 + 7 * q for q in range(args.runs)]
    with ThreadPoolExecutor(args.threads or KB.threads()) as ex:
        ks = list(ex.map(lambda s: KB.kasim(rec["kasim"], Tc, s, reads=(), extra=rec["kasim_extra"], timeout=args.timeout), seeds))
    good = [k for k in ks if k["ok"] and KB.row_at(k, Tc) is not None]
    if len(good) < max(8, args.runs // 2):
        R.say("%s: KaSim runs failed (%d of %d): %s" % (tag, len(good), args.runs, next((k["why"] for k in ks if not k["ok"]), "?")))
        return "kasim failed", rec
    kev = [KB.row_at(k, Tc)["__kb_events"] for k in good]
    R.section(tag, "T %.4g (KaSim pilot %d events to %.3g): ours %d CPU walkers (events/walker %.4g) vs KaSim %d runs (events/run %.4g); %d Kappa rules -> %d BNGL rules"
              % (Tc, ev_p, T_p, len(o), float(ev.mean()), len(good), sum(kev) / len(kev), rec["kappa_rules"], rec["bngl_rules"]))
    n_obs, missing = 0, []
    row0 = KB.row_at(good[0], Tc)
    for j, nm in enumerate(names):
        if nm not in row0:
            missing.append(nm); continue
        a = np.rint(o[:, j]).astype(np.int64)
        b = np.array([int(round(KB.row_at(k, Tc)[nm])) for k in good], dtype=np.int64)
        if a.min() == a.max() == b.min() == b.max():
            continue
        R.counts("%s %s" % (tag, nm), a, b); n_obs += 1
    if missing:
        R.say("  observables not in KaSim's output: %s" % ", ".join(missing))
    placed = False
    if control:
        # 3: the control goes on a model whose law still moves between T and 2 T, judged on OUR samples only (KaSim's
        # are not read for the placement): z of ours(2T) - ours(T) at KaSim's sample size >= CTRL_Z. 1 put it on the
        # first checked model; 101 is stationary by T and the control was blind (p 0.607).
        se = np.sqrt(o.var(0) / len(o) + o2.var(0) / max(len(good), 1)) + 1e-12
        zs = np.abs(o2.mean(0) - o.mean(0)) / se
        zs = np.where([nm in row0 for nm in names], zs, 0.0)
        j = int(np.argmax(zs))
        R.say("  control placement: max z(ours 2T vs T, at KaSim's n %d) %.1f on %s (needs >= %g)"
              % (len(good), zs[j], names[j], CTRL_Z))
        placed = bool(zs[j] >= CTRL_Z)
    if placed:
        with ThreadPoolExecutor(args.threads or KB.threads()) as ex:
            kc = list(ex.map(lambda s: KB.kasim(rec["kasim"], 2 * Tc, s, reads=(), extra=rec["kasim_extra"], timeout=args.timeout), seeds))
        bc = [int(round(KB.row_at(k, 2 * Tc)[names[j]])) for k in kc if k["ok"] and KB.row_at(k, 2 * Tc) is not None]
        R.control("%s %s, KaSim at 2T (every rate x 2)" % (tag, names[j]), np.rint(o[:, j]).astype(np.int64), np.array(bc, dtype=np.int64))
    rec.update(T_chk=Tc, kasim_events_chk=sum(kev) / len(kev), ours_events_chk=float(ev.mean()), control=placed)
    return "checked %d observables" % n_obs, rec


def cmd_check(args):
    LT = KB.lt()
    R = LT.Report("kappa_native check", out=args.out, rule="holm", alpha=1e-3)
    R.say("%s | %s | lawtest %s | KaSim sha256 %s | package %s %s | BNG2.pl %s" % (VERSION, K2B.VERSION, getattr(LT, "VERSION", "?"),
          KB.sha12(KB.KASIM), KB.REPO, KB.git_hash(KB.REPO), bng2()))
    R.say("models: KappaTools v4.1.3.1 examples/ (Kappa-Dev/KappaTools git tree at the tag); ours: ssa_check.ours (network-free engine, CPU) %d walkers; KaSim %d runs on the original Kappa text"
          % (args.walkers, args.runs))
    items = [(t, o, f) for t, o, f in MODELS if not args.only or t in args.only.split(",")]
    if args.smoke:
        items = [x for x in items if x[0] in (args.only.split(",") if args.only else ("abc", "kin_phos_2", "101"))]
    outcome, recs, first, ctrl_tag = {}, {}, True, None
    for tag, origin, files in items:
        t0 = time.time()
        try:
            st, rec = check_one(R, LT, tag, files, args, control=first and not args.no_control)
            if rec.get("control"):
                first = False; ctrl_tag = tag
            recs[tag] = {k: v for k, v in rec.items() if not k.endswith("_text")}
        except Exception:
            st = "error: %s" % traceback.format_exc().strip().splitlines()[-1][:200]
        outcome[tag] = st
        R.say("  %s (%s): %s (%.0f s)" % (tag, origin, st, time.time() - t0))
    R.say("\noutcomes: " + "; ".join("%s %d" % (s, sum(1 for v in outcome.values() if v.split(" ")[0] == s))
                                     for s in sorted({v.split(" ")[0] for v in outcome.values()})))
    n_checked = sum(1 for v in outcome.values() if v.startswith("checked") and not v.startswith("checked 0"))
    R.check("at least one model compared observable by observable", n_checked > 0, "%d of %d models" % (n_checked, len(outcome)))
    if not args.no_control:
        R.check("the control is placed (a checked model moves between T and 2 T, z >= %g)" % CTRL_Z, not first,
                ("placed on %s" % ctrl_tag) if not first else "no checked model qualified")
    json.dump({"outcome": outcome, "records": recs}, open(os.path.splitext(args.out)[0] + ".json", "w"), indent=1, default=str)
    return 0 if R.verdict() else 1


# ----------------------------------------------------------------------------- speed
def ours_speed(xml, T, ev_rate, args):
    """Package speed_bench's child (GPU then CPU, warm pass) on one model; returns its RESULT dict."""
    sys.path.insert(0, os.path.join(KB.REPO, "validation", "nf"))
    import speed_bench as SB
    a = dict(xml=xml, t_end=T, ev_rate=ev_rate, gpu=not args.no_gpu, cpu=True, walkers=args.gpu_walkers, cpu_walkers=args.cpu_walkers,
             lanes=8, core=0, cold=args.cold, warm=args.warm, cpu_cold=min(args.cold, 30.0), cpu_warm=args.warm)
    code = SB.CHILD % dict(root=KB.REPO, args=json.dumps(a))
    try:
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=args.limit)
    except subprocess.TimeoutExpired:          # 4: one slow model (n_phos_sites_with_counter_10, 28 Nov) ended the whole job
        return {"error": "time (child over %.0f s)" % args.limit}
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return {"error": ((p.stderr or p.stdout).strip().splitlines() or ["?"])[-1][:200]}


def load_probe():
    """4: seconds for a fixed single-thread loop (median of 3). Rows 7-10 of kin_phos_equal_rate in the 28 Nov speed job
    ran 3-4x slow for KaSim and ours alike (KaSim 9.98 us/event there, 2.76 rerun quiet): something else had the
    machine. A row whose probe is > 1.3x the job's first is marked LOADED."""
    ts = []
    for _ in range(3):
        t0 = time.perf_counter(); x = 0
        for i in range(6_000_000):
            x ^= (i * 2654435761) & 0xFFFF
        ts.append(time.perf_counter() - t0)
    return sorted(ts)[1]


def cmd_speed(args, say):
    chk = json.load(open(args.check_json))
    say("speed on the groups kappa_native check compared (%s); a ratio is quotable only where that check PASSed" % args.check_json)
    rows = []
    base = load_probe()
    say("load probe at start %.3f s (cold; recorded only). A row is LOADED when its pre-row probe (after %.0f s rest) > %.1fx the median pre-row probe" % (base, LOAD_REST, LOAD_X))
    for tag, rec in chk["records"].items():
        if args.only and tag not in args.only.split(","):
            continue
        if not chk["outcome"].get(tag, "").startswith("checked") or "T_chk" not in rec:
            continue
        t0 = time.time()
        time.sleep(LOAD_REST); lp0 = load_probe()
        Tc = rec["T_chk"] / (100 if args.smoke else 1)
        z = KB.kasim(rec["kasim"], 0.0, 5, extra=rec["kasim_extra"], timeout=args.timeout)
        reps = [KB.kasim(rec["kasim"], Tc, 5, extra=rec["kasim_extra"], timeout=args.timeout) for _ in range(args.repeats)]
        bad = [r for r in [z] + reps if not r["ok"]]
        if bad:
            say("%-26s KaSim: %s" % (tag, bad[0]["why"])); continue
        us = sorted(1e6 * max(r["wall"] - z["wall"], 1e-9) / max(r["events"], 1) for r in reps)
        w = us[len(us) // 2]
        per = max(reps[0].get("peak") or 1, 1) * 1.2
        P = max(1, min(KB.threads(), int(0.8 * KB.free_ram() // per)))
        with ThreadPoolExecutor(P) as ex:
            ws = list(ex.map(lambda s: KB.kasim(rec["kasim"], Tc, s, extra=rec["kasim_extra"], timeout=4 * args.timeout), [101 + 7 * i for i in range(P)]))
        ok = [x for x in ws if x["ok"]]
        allrate = sum(x["events"] / max(x["wall"] - z["wall"], 1e-9) for x in ok) / 1e6 if ok else float("nan")
        ev_rate = rec["ours_events_chk"] / rec["T_chk"]
        o = ours_speed(rec["xml"], Tc, ev_rate, args)
        # Our engine counts the attempts a product-molecularity variant rejects (the +/. variants of ka2bngl), KaSim
        # counts productive events only: both rates are put in KaSim events, i.e. ours x (KaSim events / our events
        # over the same simulated time T_chk, from the check) - simulated time per wall second, compared.
        conv = rec["kasim_events_chk"] / max(rec["ours_events_chk"], 1e-9)
        g = (o.get("gpu") or {}).get("ev_per_s"); c = (o.get("cpu") or {}).get("ev_per_s")
        lp1 = load_probe()
        row = dict(tag=tag, probe_pre=lp0, probe_post=lp1, probe_start=base, kasim_us=w, kasim_all=allrate, kasim_procs=P, ours_gpu=g * conv / 1e6 if g else None, ours_cpu=c * conv / 1e6 if c else None,
                   ours_raw_gpu=g, ours_raw_cpu=c, events_ratio_kasim_over_ours=conv, ours=o, kasim_events=reps[0]["events"], T=Tc)
        rows.append(row)
        f = lambda x: "%.3g" % x if isinstance(x, (int, float)) and x == x else "-"
        say("%-26s KaSim %s us/event one process, %s M events/s on %d processes | ours CPU %s, GPU %s M events/s%s | GPU/KaSim %s, CPU/KaSim %s  (%.0f s)"
            % (tag, f(w), f(allrate), P, f(row["ours_cpu"]), f(row["ours_gpu"]), (" (%s)" % o["error"]) if "error" in o else "",
               f(row["ours_gpu"] / allrate if row["ours_gpu"] and allrate else None), f(row["ours_cpu"] / allrate if row["ours_cpu"] and allrate else None),
               time.time() - t0) + "  [probe pre %.3f post %.3f s]" % (lp0, lp1))
        json.dump(rows, open(os.path.splitext(args.out)[0] + ".json", "w"), indent=1, default=str)   # 4: after every row
    med = sorted(r["probe_pre"] for r in rows)[len(rows) // 2] if rows else float("nan")
    for r in rows:
        r["load"] = r["probe_pre"] / med
    say("load: median pre-row probe %.3f s (start %.3f s); LOADED rows (pre > %.1fx median, not quotable): %s"
        % (med, base, LOAD_X, ", ".join("%s (%.2fx)" % (r["tag"], r["load"]) for r in rows if r["load"] > LOAD_X) or "none"))
    geo = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")
    for lab, k in (("GPU", "ours_gpu"), ("CPU", "ours_cpu")):
        xs = [r[k] / r["kasim_all"] for r in rows if r.get(k) and r["kasim_all"] == r["kasim_all"] and r["kasim_all"] > 0]
        say("%s / KaSim, whole machine, events per second: geometric mean %.3gx over %d models%s" % (
            lab, geo(xs), len(xs), (" (range %.3g-%.3g)" % (min(xs), max(xs))) if xs else ""))
    json.dump(rows, open(os.path.splitext(args.out)[0] + ".json", "w"), indent=1, default=str)
    # 5: the speed run's own verdict: every row clean of load, GPU/KaSim and CPU/KaSim > 1 on every row
    loaded = [r["tag"] for r in rows if r["load"] > LOAD_X]
    slow = [r["tag"] for r in rows if not (r.get("ours_gpu") and r.get("ours_cpu") and r["kasim_all"] == r["kasim_all"]
                                           and r["ours_gpu"] > r["kasim_all"] and r["ours_cpu"] > r["kasim_all"])]
    if args.smoke:
        say("SMOKE (numbers meaningless)")
    else:
        say("speed table written")
        say("VERDICT: %s kappa_native speed - %d rows; LOADED %d%s; GPU/KaSim and CPU/KaSim > 1 failed on %d%s" % (
            "PASS" if rows and not loaded and not slow else "FAIL", len(rows), len(loaded), (" (%s)" % ", ".join(loaded)) if loaded else "",
            len(slow), (" (%s)" % ", ".join(slow)) if slow else ""))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["translate", "check", "speed"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--walkers", type=int, default=4096)
    ap.add_argument("--runs", type=int, default=256)
    ap.add_argument("--check-events", type=float, default=2e5)
    ap.add_argument("--pilot-events", type=float, default=2e4)
    ap.add_argument("--no-control", action="store_true", help="(rehearsal of a planted fault: no control, so the verdict cannot pass on a broken control)")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=0, help="KaSim runs at once in the check (default: all threads)")
    ap.add_argument("--check-json", default=os.path.join(HERE, "results_kappa_native_check.json"))
    ap.add_argument("--gpu-walkers", type=int, default=16384)
    ap.add_argument("--cpu-walkers", type=int, default=4096)
    ap.add_argument("--cold", type=float, default=60.0)
    ap.add_argument("--warm", type=float, default=20.0)
    ap.add_argument("--limit", type=float, default=900.0)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    if args.smoke:
        args.walkers, args.runs, args.check_events, args.pilot_events = min(args.walkers, 256), min(args.runs, 32), min(args.check_events, 2e3), min(args.pilot_events, 500)
        args.warm, args.cold, args.repeats = 3.0, 20.0, 1
    args.out = args.out or os.path.join(HERE, "results_kappa_native_%s%s.txt" % (args.cmd, "_smoke" if args.smoke else ""))
    if args.cmd == "check":
        return cmd_check(args)
    f = open(args.out, "w", encoding="utf-8")

    def say(s=""):
        print(s, flush=True); f.write(s + "\n"); f.flush()
    say("%s | %s | KaSim %s (sha256 %s) | package %s %s | CPU threads %d" % (VERSION, K2B.VERSION, KB.KASIM, KB.sha12(KB.KASIM), KB.REPO,
                                                                             KB.git_hash(KB.REPO), KB.threads()))
    return cmd_translate(args, say) if args.cmd == "translate" else cmd_speed(args, say)


if __name__ == "__main__":
    sys.exit(main())
