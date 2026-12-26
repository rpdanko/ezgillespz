"""
kappa_bench.py - KaSim, the Kappa network-free simulator, beside NFsim in the network-free comparisons.

Three sets, each the set NFsim was measured on, and the same protocol:
  tools   FceRI x1/x10/x100, EGFR x0.01/x1, BCR x0.1 (Gupta & Mendes 2018) and TCR (Chylek 2014; network not
          generable). The window [t_pre, t_pre + T], molecule numbers, and our engine's and
          NFsim's numbers are read from the quotable file (--tools-file, default the package's
          results/archive_rtx5060/results_tools.txt). KaSim on the same desktop CPU (Ryzen 7 9700X, 16 threads):
          one process (us per event over the window = two runs of one seed, to t_pre and to t_pre + T, wall time
          difference), then as many processes as threads (or memory) allow: million events/s on the whole machine.
          Same model? events in the window against ours, the tolerance tools_bench uses (3 %).
  check   the law: for each model, our network-free engine (package validation/nf/ssa_check.ours, CPU) against
          KaSim runs at T_chk (about --check-events events per KaSim run), every observable's distribution with
          lawtest.counts, Holm over the whole family at alpha 1e-3 (pre-registered here). Control (must be rejected):
          KaSim run to 2 T_chk (= every rate x 2) on the control model, the observable whose mean moves most from t 0 in
          OUR sample (chosen before KaSim's control sample is seen).
  corpus  the 100 largest corpus models (--speed speed_bench.json): translation outcome per model
          (TRuML / KaSim refusals by class), the law check where KaSim runs, and KaSim trajectories to t_end per hour on
          the whole machine (events per simulation second, init excluded, x processes held at once, / events per
          trajectory) against our GPU and CPU columns and NFsim's from that json - speed_bench's definition for NFsim.

  python kappa_bench.py tools  [--smoke] [--only fceri_x1,...]
  python kappa_bench.py check  [--smoke] [--set tools|corpus] [--walkers 4096] [--runs 256]
  python kappa_bench.py corpus [--smoke] [--only tag,...]
"""
import argparse, csv, ctypes, glob, json, math, os, re, shutil, subprocess, sys, tempfile, time, traceback, warnings
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common
import ka_translate as KT

HERE = _common.RESULTS

VERSION = "kappa_bench 2 (27 Nov 2026): --work DIR / set_work(dir) (KAPPA_WORK stays the default); kasim() returns null_events (KaSim [E-], obs __kb_null - left out when an extra -i file declares it) | 1 (24 Nov 2026): tools / check / corpus; KaSim 4.1.3.1 native; one-process window = median of --repeats"
KASIM = os.environ.get("KASIM") or shutil.which("KaSim") or "KaSim"      # KaSim 4.1.3.1 was used
REPO = _common.ROOT
MODELS_NF = os.path.join(REPO, "models", "nfsim")
WORK = os.environ.get("KAPPA_WORK", os.path.join(_common.WORK, "kappa"))
TOOLS = ["fceri_x1", "fceri_x10", "fceri_x100", "egfr_x0.01", "egfr_x1", "bcr_x0.1", "tcr"]
LABEL = {"fceri_x1": "FceRI x 1", "fceri_x10": "FceRI x 10", "fceri_x100": "FceRI x 100", "egfr_x0.01": "EGFR x 0.01",
         "egfr_x1": "EGFR x 1", "bcr_x0.1": "BCR x 0.1", "tcr": "T-cell receptor (Chylek et al. 2014)"}
EV_OBS = "%obs: '__kb_events' [E]\n"
NULL_OBS = "%obs: '__kb_null' [E-]\n"     # 2: KaSim's null events (rejected picks); a plot observable, no effect on the dynamics


def set_work(d):
    """2: where translations go (tools / check / corpus sub-folders); the --work argument. A caller that imports this
    module read-only calls it instead of setting KAPPA_WORK before the import."""
    global WORK
    WORK = os.path.abspath(d)
    return WORK


def _declares_null(extra):
    """True when an '-i <file>' in extra already declares __kb_null (a caller's own side file): KaSim refuses a
    second %obs of one name, so kasim() then leaves its own out."""
    xs = list(extra)
    for i, x in enumerate(xs[:-1]):
        if x == "-i":
            try:
                if "'__kb_null'" in open(xs[i + 1], encoding="utf-8", errors="replace").read():
                    return True
            except OSError:
                pass
    return False


# ----------------------------------------------------------------------------- machine
def threads():
    return os.cpu_count() or 1


def free_ram():
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS(); m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return int(m.ullAvailPhys)


def _peak_bytes(popen):
    """Peak working set of a finished child (Windows; the Popen handle is still open)."""
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]
    try:
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(int(popen._handle), ctypes.byref(c), c.cb)
        return int(c.PeakWorkingSetSize) if ok else None
    except Exception:
        return None


def sha12(path):
    import hashlib
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]


def git_hash(path):
    try:
        return subprocess.run(["git", "-C", path, "log", "-1", "--format=%h"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return "?"


# ----------------------------------------------------------------------------- KaSim
def kasim(ka, t_end, seed, reads=(), extra=(), timeout=3600):
    """One KaSim run from t 0 to t_end. reads: times at which every observable is recorded (alarm + $PLOTENTRY).
    Returns dict(ok, wall, events, null_events, rows {t: {obs: value}}, peak, why). null_events (2): KaSim's [E-] at
    the last row; rows also carry it as __kb_null."""
    with tempfile.TemporaryDirectory(prefix="kb_") as d:
        side = os.path.join(d, "reads.ka")
        open(side, "w").write(EV_OBS + ("" if _declares_null(extra) else NULL_OBS) + "".join("%%mod: alarm %r do $PLOTENTRY;\n" % float(t) for t in reads if 0 < t <= t_end))
        cmd = [KASIM, "-i", os.path.abspath(ka), "-i", side, "-l", repr(float(t_end)), "-p", repr(float(max(t_end, 1e-300))),
               "-o", "o.csv", "-d", d, "-seed", str(int(seed)), "-mode", "batch", "--no-log"] + list(extra)
        t0 = time.perf_counter()
        p = subprocess.Popen(cmd, cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            out, _ = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill(); p.communicate()
            return {"ok": False, "why": "time (> %.0f s)" % timeout}
        wall = time.perf_counter() - t0
        peak = _peak_bytes(p)
        f = os.path.join(d, "o.csv")
        if p.returncode or not os.path.exists(f):
            tail = [l for l in out.splitlines() if l.strip()]
            return {"ok": False, "why": ("KaSim exit %s: " % p.returncode) + " | ".join(tail[-2:])[:240], "peak": peak}
        rows = list(csv.reader(l for l in open(f) if not l.startswith("#")))
    head = [h.strip('"') for h in rows[0]]
    R = {}
    for r in rows[1:]:
        v = [float(x) for x in r]
        R[v[0]] = dict(zip(head[1:], v[1:]))
    last = R[max(R)]
    nul = last.get("__kb_null")
    return {"ok": True, "wall": wall, "events": int(last["__kb_events"]), "null_events": None if nul is None else int(nul),
            "rows": R, "peak": peak, "t_last": max(R)}


def row_at(res, t):
    ts = [x for x in res["rows"] if abs(x - t) <= 1e-9 * max(1.0, abs(t))]
    return res["rows"][ts[-1]] if ts else None


def window(ka, t_pre, T, seed, extra=(), timeout=3600):
    """KaSim over [t_pre, t_pre + T] for one seed: two runs (to t_pre, to t_pre + T); seconds = wall difference."""
    a = kasim(ka, t_pre, seed, extra=extra, timeout=timeout) if t_pre > 0 else {"ok": True, "wall": 0.0, "events": 0}
    if not a["ok"]:
        return a
    b = kasim(ka, t_pre + T, seed, reads=(t_pre,) if t_pre > 0 else (), extra=extra, timeout=timeout)
    if not b["ok"]:
        return b
    if t_pre > 0:
        at = row_at(b, t_pre)
        if at is None or int(at["__kb_events"]) != a["events"]:
            return {"ok": False, "why": "the two runs of seed %d differ before t_pre (%s vs %s events): no common start"
                    % (seed, a["events"], None if at is None else int(at["__kb_events"]))}
    secs = b["wall"] - a["wall"]
    ev = b["events"] - a["events"]
    return {"ok": True, "events": ev, "secs": secs, "us": 1e6 * secs / max(ev, 1), "init_and_pre": a["wall"], "peak": b.get("peak")}


# ----------------------------------------------------------------------------- the quotable NFsim file
def read_tools_file(path):
    """Per case: molecules, window, NFsim and our numbers, events in the window."""
    txt = open(path, encoding="utf-8", errors="replace").read()
    out = {}
    for block in txt.split("\n=== ")[1:]:
        head = block.splitlines()[0]
        key = None
        for k, lab in LABEL.items():
            if head.startswith(lab.split(" (")[0] + (":" if "x" in k else "")) or head.startswith(lab):
                key = k
        if key is None:
            continue
        d = {"head": head.strip()}
        m = re.search(r"([\d,]+) molecules", head); d["molecules"] = int(m.group(1).replace(",", "")) if m else None
        m = re.search(r"window: simulated time ([\d.e+-]+) to ([\d.e+-]+)", block)
        if m:
            d["t_pre"], d["t_end"] = float(m.group(1)), float(m.group(2))
        m = re.search(r"NFsim\s+one process \(its own program\):\s+([\d.]+) us per event \((\d+) events.*?\| (\d+) processes at once.*?: ([\d.]+) million", block)
        if m:
            d.update(nf_us=float(m.group(1)), nf_events=int(m.group(2)), nf_procs=int(m.group(3)), nf_all=float(m.group(4)))
        m = re.search(r"ours, CPU\s+one thread: compact ([\d.]+) us per event, rule-level \([^)]*\) ([\d.]+)", block)
        if m:
            d["ours_us"] = min(float(m.group(1)), float(m.group(2)))
        m = re.search(r"ours, GPU\s+(\d+) walkers: compact ([\d.]+) million events/s, rule-level \([^)]*\) ([\d.]+)", block)
        if m:
            d["ours_gpu"] = float(m.group(3)); d["ours_gpu_compact"] = float(m.group(2))
        m = re.search(r"events in the window: ours (\d+) \(spread between walkers ([\d.]+)%\)", block)
        if m:
            d["ours_events"], d["ours_spread"] = int(m.group(1)), float(m.group(2)) / 100
        out[key] = d
    return out


# ----------------------------------------------------------------------------- tools
def cmd_tools(args, say):
    tf = read_tools_file(args.tools_file)
    cases = [c for c in TOOLS if not args.only or c in args.only.split(",")]
    say("KaSim on the tools-table models, the windows and molecule numbers of %s" % args.tools_file)
    say("columns: KaSim one process us/event over the window; KaSim on the whole machine (P processes); NFsim and ours as that file prints them\n")
    rows, fails = [], []
    for c in cases:
        t0 = time.time()
        say("=== %s" % LABEL[c])
        info = tf.get(c, {})
        if "t_pre" not in info and c != "tcr":
            say("    not in the tools file: skipped"); continue
        t_pre, t_end = (info.get("t_pre", 50.0), info.get("t_end", 100.0)) if c != "tcr" else (50.0, 100.0)
        if args.smoke:
            t_pre, t_end = t_pre / 50, t_pre / 50 + (t_end - t_pre) / 200
        rec = KT.translate(os.path.join(MODELS_NF, c + ".xml"), os.path.join(WORK, "tools", c), name=c)
        if "ka" not in rec:
            say("    not translated: %s" % rec["refused"]); fails.append(c); continue
        say("    translated: %d rules (%d with {0}), %d seed amounts rounded, Species observables read as Molecules: %s"
            % (rec["rules"], rec["bimolecular_{0}"], rec["seeds_rounded"], ", ".join(rec["species_obs_as_molecules"]) or "none"))
        best = None
        for flags in ([], ["--gluttony"]):
            reps = [window(rec["ka"], t_pre, t_end - t_pre, 5, extra=flags, timeout=args.timeout) for _ in range(args.repeats)]
            bad = [x for x in reps if not x["ok"]]
            if bad:
                say("    KaSim %s: %s" % (" ".join(flags) or "default", bad[0]["why"])); continue
            reps.sort(key=lambda x: x["us"])
            w = reps[len(reps) // 2]                                     # median of the repeats (same seed, same events)
            say("    KaSim %-11s one process: %8.2f us per event (median of %d; range %.2f-%.2f; %d events in the window; start-up + reaching t_pre %.0f s; peak memory %.2f GB)"
                % (" ".join(flags) or "default", w["us"], len(reps), reps[0]["us"], reps[-1]["us"], w["events"], w["init_and_pre"], (w["peak"] or 0) / 2 ** 30))
            if best is None or w["us"] < best[1]["us"]:
                best = (flags, w)
        if best is None:
            fails.append(c); continue
        flags, w1 = best
        per = max(w1["peak"] or 1, 1) * 1.2
        P = max(1, min(threads(), int(0.8 * free_ram() // per)))
        with ThreadPoolExecutor(P) as ex:
            ws = list(ex.map(lambda s: window(rec["ka"], t_pre, t_end - t_pre, s, extra=flags, timeout=4 * args.timeout),
                             [100 + 17 * q for q in range(P)]))
        ok = [x for x in ws if x["ok"]]
        allrate = sum(x["events"] / x["secs"] for x in ok if x["secs"] > 0) / 1e6 if ok else float("nan")
        ev = sum(x["events"] for x in ok) / max(len(ok), 1)
        say("    KaSim %-11s %d processes at once%s: %.2f million events/s (%d of %d ran)"
            % (" ".join(flags) or "default", P, "" if P == threads() else " (memory: about %.1f GB each)" % (per / 2 ** 30), allrate, len(ok), P))
        row = {"case": c, "kasim_us": w1["us"], "kasim_all": allrate, "kasim_procs": P, "kasim_flags": " ".join(flags), "kasim_events": ev}
        row.update({k: info.get(k) for k in ("nf_us", "nf_all", "nf_procs", "ours_us", "ours_gpu", "ours_events", "ours_spread")})
        if info.get("ours_events") and not args.smoke:
            tol = max(0.03, 4.0 * info["ours_spread"] / math.sqrt(max(len(ok), 1)))
            same = abs(ev / info["ours_events"] - 1) < tol
            row["events_ok"] = same
            say("    events in the window: ours %d, KaSim %.0f (%+.1f%%, %d trajectories)%s"
                % (info["ours_events"], ev, 100 * (ev / info["ours_events"] - 1), len(ok), "" if same else "   <-- DIFFERENT: not the same model or state"))
            if not same:
                fails.append(c)
        say("    (%.0f s)" % (time.time() - t0))
        rows.append(row)
    say("\nSummary (KaSim %s native, this machine; NFsim and ours from %s)" % (sha12(KASIM), os.path.basename(args.tools_file)))
    say("%-12s %10s %10s %10s %9s | %10s %10s %12s %10s" % ("model", "KaSim us", "NFsim us", "ours us", "KaSim/ours",
                                                            "KaSim M/s", "NFsim M/s", "rule GPU M/s", "GPU/KaSim"))
    f = lambda x, p="%.3g": (p % x) if isinstance(x, (int, float)) and x == x else "-"
    for r in rows:
        say("%-12s %10s %10s %10s %9s | %10s %10s %12s %10s" % (
            r["case"], f(r["kasim_us"]), f(r.get("nf_us")), f(r.get("ours_us")),
            f(r["kasim_us"] / r["ours_us"] if r.get("ours_us") else None), f(r["kasim_all"]), f(r.get("nf_all")),
            f(r.get("ours_gpu")), f(r["ours_gpu"] / r["kasim_all"] if r.get("ours_gpu") and r["kasim_all"] else None)))
    json.dump(rows, open(os.path.splitext(args.out)[0] + ".json", "w"), indent=1)
    v = "SMOKE (numbers meaningless)" if args.smoke else ("VERDICT: PASS" if not fails else "VERDICT: FAIL (%s)" % ", ".join(fails))
    say(v)
    return 0 if not fails else 1


# ----------------------------------------------------------------------------- check
def ours_sample(xml, n, T, seed=11):
    sys.path.insert(0, os.path.join(REPO, "validation", "nf"))
    import ssa_check as sc
    names, o, ev, lm = sc.ours(xml, n, [0.0, T], seed=seed)
    return names, o[0], o[1], ev


def check_one(R, LT, tag, xml_src, T, args, control=False):
    rec = KT.translate(xml_src, os.path.join(WORK, "check", tag), name=tag)
    if "ka" not in rec:
        R.say("%s: not translated (%s)" % (tag, rec["refused"])); return "refused", rec
    names, o0, o, ev = ours_sample(rec["xml"], args.walkers, T)
    seeds = [3001 + 7 * q for q in range(args.runs)]
    with ThreadPoolExecutor(threads()) as ex:
        ks = list(ex.map(lambda s: kasim(rec["ka"], T, s, reads=(T,), timeout=args.timeout), seeds))
    good = [k for k in ks if k["ok"] and row_at(k, T) is not None]
    if len(good) < max(8, args.runs // 2):
        R.say("%s: KaSim runs failed (%d of %d ran): %s" % (tag, len(good), args.runs, next((k["why"] for k in ks if not k["ok"]), "?")))
        return "kasim failed", rec
    kev = [row_at(k, T)["__kb_events"] for k in good]
    R.section(tag, "T %.4g: ours %d CPU walkers (events/walker %.4g) vs KaSim %d runs (events/run %.4g)"
              % (T, len(o), float(ev.mean()), len(good), sum(kev) / len(kev)))
    import numpy as np
    n_obs, missing = 0, []
    for j, nm in enumerate(names):
        if nm not in good[0]["rows"][T if T in good[0]["rows"] else max(good[0]["rows"])]:
            missing.append(nm); continue
        a = np.rint(o[:, j]).astype(np.int64)
        b = np.array([int(round(row_at(k, T)[nm])) for k in good], dtype=np.int64)
        if a.min() == a.max() == b.min() == b.max():
            continue
        R.counts("%s %s" % (tag, nm), a, b); n_obs += 1
    if missing:
        R.say("  observables not in KaSim's output (TRuML renamed or dropped): %s" % ", ".join(missing))
    if control:
        j = int(np.argmax(np.abs(o.mean(0) - o0.mean(0)) / (o.std(0) + 1e-9)))
        with ThreadPoolExecutor(threads()) as ex:
            kc = list(ex.map(lambda s: kasim(rec["ka"], 2 * T, s, reads=(2 * T,), timeout=args.timeout), seeds))
        bc = [int(round(row_at(k, 2 * T)[names[j]])) for k in kc if k["ok"] and row_at(k, 2 * T) is not None]
        R.control("%s %s, KaSim at 2T (every rate x 2)" % (tag, names[j]), np.rint(o[:, j]).astype(np.int64), np.array(bc, dtype=np.int64))
    return "checked %d observables" % n_obs, rec


def lt():
    from ezgillespz.testing import lawtest as LT
    return LT


def cmd_check(args, say_out):
    LT = lt()
    R = LT.Report("kappa_bench check", out=args.out, rule="holm", alpha=1e-3)
    R.say("%s | lawtest %s | KaSim sha256 %s | package %s %s | %s" % (VERSION, getattr(LT, "VERSION", "?"), sha12(KASIM), REPO, git_hash(REPO), KT.VERSION))
    R.say("ours: ssa_check.ours (network-free engine, CPU) %d walkers; KaSim %d runs; each observable's law at T_chk by lawtest.counts; Holm alpha 1e-3"
          % (args.walkers, args.runs))
    if args.set == "tools":
        tf = read_tools_file(args.tools_file)
        items = []
        for c in [c for c in TOOLS if not args.only or c in args.only.split(",")]:
            info = tf.get(c, {})
            if c == "tcr":
                rate = 1111666 / 50.0
            elif info.get("nf_events") and info.get("t_end"):
                rate = info["nf_events"] / (info["t_end"] - info["t_pre"])
            else:
                continue
            items.append((c, os.path.join(MODELS_NF, c + ".xml"), args.check_events / rate))
    else:
        S, corpus = corpus_set(args)
        items = []
        for tag, r in S.items():
            xs = sorted(glob.glob(os.path.join(corpus, tag, "*.xml")))
            ev_traj = (r.get("gpu") or {}).get("events_per_traj") or (r.get("cpu") or {}).get("events_per_traj") or r.get("scan_ev_traj")
            if xs and ev_traj:
                items.append((tag, xs[0], min(r["t_end"], r["t_end"] * args.check_events / ev_traj)))
    if args.smoke:
        items = items[:2]
    outcome = {}
    for k, (tag, xml, T) in enumerate(items):
        t0 = time.time()
        try:
            st, rec = check_one(R, LT, tag, xml, T, args, control=(k == 0))
        except Exception:
            st = "error: %s" % traceback.format_exc().strip().splitlines()[-1]
        outcome[tag] = st
        R.say("  %s: %s (%.0f s)" % (tag, st, time.time() - t0))
    R.say("\noutcomes: " + "; ".join("%s %d" % (s, sum(1 for v in outcome.values() if v.split(" ")[0] == s.split(" ")[0]))
                                     for s in sorted({v.split(" ")[0] for v in outcome.values()})))
    n_checked = sum(1 for v in outcome.values() if v.startswith("checked") and not v.startswith("checked 0"))
    R.check("at least one model compared observable by observable", n_checked > 0, "%d of %d models" % (n_checked, len(outcome)))
    R.verdict()
    return 0


# ----------------------------------------------------------------------------- corpus
def corpus_set(args):
    sys.path.insert(0, os.path.join(REPO, "validation", "nf"))
    from _nfpaths import corpus
    S = json.load(open(args.speed))
    S = {k: v for k, v in S.items() if isinstance(v, dict) and "t_end" in v and (not args.only or k in args.only.split(","))}
    return S, corpus()


def cmd_corpus(args, say):
    S, corpus = corpus_set(args)
    say("KaSim on the corpus speed set: %d models from %s; %s" % (len(S), args.speed, VERSION))
    say("KaSim traj/h = events per simulation second (start-up excluded: a run to 0 is subtracted) x processes held at once / events per trajectory\n")
    tags = list(S)[:3] if args.smoke else list(S)
    table, classes = [], {}
    for tag in tags:
        r, t0 = S[tag], time.time()
        xs = sorted(glob.glob(os.path.join(corpus, tag, "*.xml")))
        row = {"tag": tag}
        if not xs:
            row["status"] = "no xml"; table.append(row); continue
        rec = KT.translate(xs[0], os.path.join(WORK, "corpus", tag), name="m")
        ev_traj = r.get("events_per_traj") or (r.get("gpu") or {}).get("events_per_traj") or r.get("scan_ev_traj")
        if "ka" not in rec:
            row["status"] = "not translated: " + rec["refused"]
        elif not ev_traj:
            row["status"] = "no events per trajectory in the json"
        else:
            t_end = r["t_end"]
            T = t_end if ev_traj <= args.nf_events else t_end * args.nf_events / ev_traj
            if args.smoke:
                T = T / 100
            z = kasim(rec["ka"], 0.0, 5, timeout=args.timeout)
            w = kasim(rec["ka"], T, 5, timeout=args.timeout) if z["ok"] else z
            for _ in range(2):                    # slower than the budget: a tenth of the simulated time (speed_bench's rule)
                if w["ok"] or not w.get("why", "").startswith("time"):
                    break
                T /= 10.0
                w = kasim(rec["ka"], T, 5, timeout=args.timeout)
            if not w["ok"]:
                row["status"] = "KaSim: " + w["why"]
            else:
                per = max(w["peak"] or 1, 1) * 1.2
                P = max(1, min(threads(), int(0.8 * free_ram() // per)))
                with ThreadPoolExecutor(P) as ex:
                    ws = list(ex.map(lambda s: kasim(rec["ka"], T, s, timeout=4 * args.timeout), [101 + 7 * i for i in range(P)]))
                ok = [x for x in ws if x["ok"]]
                sim = sum(max(x["wall"] - z["wall"], 1e-9) for x in ok) / len(ok)
                evr = sum(x["events"] for x in ok) / len(ok)
                core = evr / sim
                tph = core * P * 3600.0 / ev_traj
                row.update(status="runs", T=T, kasim_ev_s_core=core, kasim_procs=P, kasim_tph=tph, kasim_events=evr,
                           ours_events=ev_traj * T / t_end, gpu_tph=(r.get("traj_per_hour") or {}).get("gpu"),
                           cpu_tph=(r.get("traj_per_hour") or {}).get("cpu"), nf_tph=(r.get("traj_per_hour") or {}).get("nfsim"))
        k = row["status"].split(":")[0] if not row["status"].startswith("not translated") else "not translated: " + row["status"].split(": ", 1)[1].split(";")[0].split(" ")[0]
        classes.setdefault(k, []).append(tag)
        say("%-44s %5.0f s  %s%s" % (tag[:44], time.time() - t0, row["status"],
            "" if "kasim_tph" not in row else " | KaSim %.3g ev/s/core x %d, %.3g traj/h; GPU %s, NFsim %s traj/h; events in T: KaSim %.4g, ours %.4g"
            % (row["kasim_ev_s_core"], row["kasim_procs"], row["kasim_tph"], "%.3g" % row["gpu_tph"] if row.get("gpu_tph") else "-",
               "%.3g" % row["nf_tph"] if row.get("nf_tph") else "-", row["kasim_events"], row["ours_events"])))
        table.append(row)
    say("\nKaSim's outcome, by class:")
    for k, v in sorted(classes.items(), key=lambda kv: -len(kv[1])):
        say("  %3d  %s" % (len(v), k))
    geo = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")
    for lab, key in (("GPU", "gpu_tph"), ("CPU", "cpu_tph")):
        c = [x for x in table if x.get("kasim_tph") and x.get(key)]
        say("%s / KaSim, trajectories to t_end per hour, whole machine: geometric mean %.3gx over %d models (range %.3g-%.3g)"
            % (lab, geo([x[key] / x["kasim_tph"] for x in c]), len(c), min([x[key] / x["kasim_tph"] for x in c] or [float("nan")]),
               max([x[key] / x["kasim_tph"] for x in c] or [float("nan")])))
    c = [x for x in table if x.get("kasim_tph") and x.get("nf_tph")]
    say("NFsim / KaSim on the %d models both ran: geometric mean %.3gx" % (len(c), geo([x["nf_tph"] / x["kasim_tph"] for x in c])))
    json.dump(table, open(os.path.splitext(args.out)[0] + ".json", "w"), indent=1)
    say("SMOKE (numbers meaningless)" if args.smoke else "speed table written; the law of these models is the check step's (kappa_bench.py check --set corpus)")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tools", "check", "corpus"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--set", default="tools", choices=["tools", "corpus"])
    ap.add_argument("--tools-file", default=os.path.join(REPO, "results", "archive_rtx5060", "results_tools.txt"))
    ap.add_argument("--speed", default=os.path.join(REPO, "results", "archive_nf", "speed_bench.json"))
    ap.add_argument("--walkers", type=int, default=4096)
    ap.add_argument("--runs", type=int, default=256)
    ap.add_argument("--check-events", type=float, default=2e5, help="events per KaSim run in the law check")
    ap.add_argument("--nf-events", type=float, default=2e6, help="events per KaSim run in the corpus timing (speed_bench's --nf-events)")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--repeats", type=int, default=3, help="one-process KaSim windows timed (median)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--work", default=None, help="where translations go (default: KAPPA_WORK, else work\\ here)")
    args = ap.parse_args()
    if args.work:
        set_work(args.work)
    warnings.filterwarnings("ignore")
    if args.smoke:
        args.walkers, args.runs, args.check_events = min(args.walkers, 256), min(args.runs, 32), min(args.check_events, 2e3)
    tag = args.cmd + ("_" + args.set if args.cmd == "check" else "") + ("_smoke" if args.smoke else "")
    args.out = args.out or os.path.join(HERE, "results_kappa_bench_%s.txt" % tag)
    if args.cmd == "check":
        return cmd_check(args, None)
    f = open(args.out, "w", encoding="utf-8")

    def say(s=""):
        print(s, flush=True); f.write(s + "\n"); f.flush()
    say("%s | KaSim %s (sha256 %s) | package %s %s | CPU threads %d, free memory %.0f GB" % (
        VERSION, KASIM, sha12(KASIM), REPO, git_hash(REPO), threads(), free_ram() / 2 ** 30))
    say(KT.VERSION)
    return cmd_tools(args, say) if args.cmd == "tools" else cmd_corpus(args, say)


if __name__ == "__main__":
    sys.exit(main())
