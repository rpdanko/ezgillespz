"""
Speed of the lazy (generate as you go) rule engine on the corpus: GPU and CPU throughput against NFsim.

Which models: those the lazy scan ran cleanly (lazy_scan.json), ranked by the work in one trajectory to the model's
t_end (t_end_corpus.json: its first simulate action; 10 where none was found), estimated from the scan's event rate. Fitted variants of one model are
counted once (same species and reaction count in the network check); the heaviest --top by work and the largest
--top-species by species count are taken. Names on the command line select models directly.

Per model (GPU and CPU in a child process with a time limit, one model at a time; NFsim afterwards on all cores):
  GPU   W walkers (default 16,384) from the seed species. Cold pass: until t_end or --cold seconds; includes the kernel
        compile and the dictionary filling, reported separately. Warm pass: fresh walkers, a new seed, the dictionary
        kept; timed for --warm seconds or to t_end. Segments are sized adaptively (about 1-2 s each).
  CPU   the same on the CPU engine (all cores), Wc walkers (default 4,096), timed for --cpu seconds after a short warm-up.
  NFsim one run per core in parallel (-cb -bscb, as the SSA check), each to a simulated time chosen to need about
        --nf-events events (or t_end); its own count of reactions and CPU seconds.
Reported: events per second for each (NFsim per core; its machine rate = that x the runs it could hold at once), and
trajectories to t_end per hour for the whole machine = events per second / events per trajectory, the latter measured
by our pass that reached furthest in simulated time (the same figure for every device, so the ratios are ratios of
machine event rates).
Overflow and capacity flags are handled as in ssa_check (scale 3 bits coarser, slots doubled; the pass is redone).

  python speed_bench.py --nf-only     (after a run: NFsim again where it failed, e.g. its molecule cap; our timings kept)
  python speed_bench.py [names ...] [--top 80] [--top-species 20] [--walkers 16384] [--cpu-walkers 4096]
                        [--warm 20] [--cold 60] [--cpu 15] [--nf-events 2e7] [--limit 300] [--no-cpu] [--no-nfsim]
  (writes results_speed_bench.txt and speed_bench.json)
"""
import os, sys, json, glob, time, math, argparse, subprocess, tempfile, re
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
from _nfpaths import ROOT, RESULTS, corpus, ref

CHILD = r'''
import sys, os, math, json, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, %(root)r)
import numpy as np
from ezgillespz.nf import lazy_model as lz
A = json.loads(%(args)r)
if os.environ.get("NUMBA_ENABLE_CUDASIM") == "1":
    from ezgillespz.nf import coop_rule_kernel
    coop_rule_kernel.install_simulator_warp_functions()
t_load = time.perf_counter()
lm = lz.LazyRuleModel(A["xml"])
bits = lm.auto_scale()
t_load = time.perf_counter() - t_load
T_END = A["t_end"]
local = bool(getattr(lm, "local_rules", None))
out = {"species0": int(lm.ns), "rules": int(lm.R), "load_s": round(t_load, 2), "local": local}


class Flag(Exception):
    pass


def make(kind, C):
    if kind == "gpu":
        return lz.LazyGpuEngine(lm, C, rules="incr", lanes=A["lanes"], species="scan", core=A["core"], tail=(0 if local else None))
    return lz.LazyCpuEngine(lm, C, rules="incr", species="scan", core=A["core"])


def run(eng, n, seed, wall, dt0, target_seg=1.5):
    """Walkers from the seeds until T_END or `wall` seconds: (simulated time reached, events, wall seconds, segments)."""
    SID, XC, N = eng.start(n)
    t, ev, k, dt = 0.0, 0.0, 0, min(dt0, T_END)
    t0 = time.perf_counter()
    while t < T_END * (1 - 1e-12) and time.perf_counter() - t0 < wall:
        step = min(dt, T_END - t)
        s0 = time.perf_counter()
        o = eng.segment(SID, XC, N, seed + 7919 * k, step, chunks=1, defer=True, budget=0)
        if o["flag"] is not None:
            raise Flag(str(o["flag"]))
        SID, XC, N = o["SID"], o["CNT"], o["N"]
        ev += float(np.asarray(o["events"], np.float64).sum())
        t += step; k += 1
        sw = time.perf_counter() - s0
        dt = step * max(0.25, min(4.0, target_seg / max(sw, 1e-3)))
    return t, ev, time.perf_counter() - t0, k


def bench(kind, n, cold, warm):
    global bits
    C = max(32, 1 << (len(lm.x0) - 1).bit_length())
    lam = max(A["ev_rate"], 1e-12)                # events per walker per unit simulated time (from the scan)
    dt0 = min(T_END, 2000.0 / lam)
    for attempt in range(30):
        try:
            eng = make(kind, C)
            tc, evc, wc, kc = run(eng, n, 11, cold, dt0)
            r = {"cold_t": tc, "cold_events": evc, "cold_s": round(wc, 2), "cold_segments": kc}
            lam2 = evc / n / tc if tc > 0 else lam
            tw, evw, ww, kw = run(eng, n, 977, warm, min(T_END, 2000.0 / max(lam2, 1e-12)))
            r.update({"t": tw, "events": evw, "s": round(ww, 3), "segments": kw, "walkers": n, "C": C, "scale": int(lm.scale_bits),
                      "ev_per_s": evw / ww if ww > 0 else None,
                      "traj_to_tend_s": (ww / tw * T_END) if tw > 0 else None,
                      "events_per_traj": evw / n / tw * T_END if tw > 0 else None})
            return r
        except Flag as f:
            f = str(f)
            if "cap" in f and C < 8192:
                C *= 2
            elif f == "overflow":
                bits -= 3; lm.set_scale(bits)
            else:
                return {"flag": f}
    return {"flag": "no scale or capacity worked"}


if A["gpu"]:
    try:
        from numba import cuda
        out["gpu_name"] = cuda.get_current_device().name.decode() if isinstance(cuda.get_current_device().name, bytes) else str(cuda.get_current_device().name)
    except Exception as e:
        out["gpu_name"] = "?"
    out["gpu"] = bench("gpu", A["walkers"], A["cold"], A["warm"])
if A["cpu"]:
    out["cpu"] = bench("cpu", A["cpu_walkers"], A["cpu_cold"], A["cpu_warm"])
out["species"] = int(lm.ns)
out["rules_final"] = int(lm.R)                 # kernel rules at the end (local rate laws and energy add classes as found)
print("RESULT " + json.dumps(out))
'''


def find_nfsim():
    sys.path.insert(0, ROOT)
    try:
        import tools_bench
        return tools_bench.find_nfsim()
    except Exception:
        p = "/usr/local/lib/python3.13/dist-packages/bionetgen/bng-linux/bin/NFsim"
        return p if os.path.exists(p) else None


_NF = re.compile(r"You just simulated\s+(\d+)\s+reactions in\s+([0-9.eE+-]+)s")
_NULL = re.compile(r"Null events:\s+(\d+)")


def nfsim_one(job):
    exe, xml, T, seed, limit, gml = job
    cmd = [exe, "-xml", xml, "-o", None, "-sim", repr(float(T)), "-oSteps", "1", "-seed", str(seed), "-cb", "-bscb"]
    if gml:
        cmd += ["-gml", str(int(gml))]                  # NFsim's cap on molecules per molecule type (default 200,000)
    with tempfile.TemporaryDirectory() as d:
        cmd[4] = os.path.join(d, "o.gdat")
        t0 = time.perf_counter()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, cwd=d, timeout=limit)
        except subprocess.TimeoutExpired:
            return {"error": "time"}
        wall = time.perf_counter() - t0
    m = _NF.search(p.stdout)
    if not m:
        out = p.stdout + p.stderr
        if "imposed limit" in out:
            return {"error": "molecule limit (-gml %s)" % (int(gml) if gml else 200000), "limit": True}
        tail = [l for l in out.splitlines() if l.strip() and "Better luck" not in l]
        return {"error": (tail[-1] if tail else "exit %s" % p.returncode)[:200]}
    nl = _NULL.search(p.stdout)
    return {"reactions": int(m.group(1)), "cpu_s": float(m.group(2)), "null": int(nl.group(1)) if nl else 0, "wall": wall}


NF_BYTES_PER_MOLECULE = 750          # NFsim's memory per molecule, measured (ErrNoFrees: 4.3M molecules, 3.1 GB)


def total_ram():
    """Physical memory in bytes (Windows or POSIX), or None."""
    try:
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS(); m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return int(m.ullTotalPhys)
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except Exception:
        return None


def molecule_counts(xml):
    """Molecules of each type in the seed species (what NFsim allocates one object for each of)."""
    import collections
    from ezgillespz.nf import lazy_model as lz
    lm = lz.LazyRuleModel(xml)
    c = collections.Counter()
    for sid, n in lm.x0.items():
        key = lm.eng.key(sid)
        if key.startswith("__Source"):
            continue
        for t in re.findall(r"([A-Za-z_]\w*)\(", key):
            c[t] += int(n)
    return c


def nfsim(exe, xml, t_end, ev_traj, target, limit, procs, mem_budget):
    """One NFsim run per core, to a simulated time needing about `target` events (estimated from ours). NFsim keeps
    every molecule (about NF_BYTES_PER_MOLECULE each) and refuses more than 200,000 of one type unless -gml raises the
    cap. The cap is set from the seed molecules (x2 for growth) and only as many runs go in parallel as fit in
    mem_budget bytes (x1.5 for growth); the machine's NFsim rate is counted with those runs."""
    T = t_end if not ev_traj or ev_traj <= target else t_end * target / ev_traj
    try:
        mols = molecule_counts(xml)
    except Exception:
        mols = {}
    most, total = (max(mols.values()), sum(mols.values())) if mols else (0, 0)
    gml = None if 2 * most <= 200000 else int(2 * most)
    per_run = 1.5 * total * NF_BYTES_PER_MOLECULE + 50e6
    P = procs if not mem_budget else max(0, min(procs, int(mem_budget // per_run)))
    if P < 1:
        return {"error": "too large for NFsim here (%.3g molecules, about %.0f GB per run)" % (total, per_run / 1e9),
                "T": T, "molecules": total, "procs": 0}
    shorter = 0
    while True:
        with ThreadPoolExecutor(P) as ex:
            t0 = time.perf_counter()
            rs = list(ex.map(nfsim_one, [(exe, xml, T, 101 + 7 * i, limit, gml) for i in range(P)]))
            wall = time.perf_counter() - t0
        ok = [r for r in rs if "error" not in r]
        if ok:
            break
        if all(r["error"] == "time" for r in rs) and shorter < 2:
            T /= 10.0; shorter += 1                      # slower than estimated: a tenth of the simulated time
        elif any(r.get("limit") for r in rs) and gml and gml < 8 * most:
            gml *= 2                                     # grew past the cap: give it more room (memory was sized at x1.5)
        else:
            break
    if not ok:
        return {"error": rs[0]["error"], "T": T, "gml": gml, "procs": P, "molecules": total}
    procs = P
    reac = sum(r["reactions"] for r in ok); cpu = sum(r["cpu_s"] for r in ok)
    per_traj_sim = cpu / len(ok) / T * t_end             # simulation CPU seconds per trajectory to t_end
    per_traj_wall = sum(r["wall"] for r in ok) / len(ok) / T * t_end
    return {"T": T, "runs": len(ok), "reactions_per_run": reac / len(ok), "null_per_run": sum(r["null"] for r in ok) / len(ok),
            "ev_per_s_core": reac / cpu if cpu > 0 else None, "ev_per_s_all": reac / wall if wall > 0 else None,
            "traj_to_tend_s": per_traj_sim, "traj_to_tend_wall_s": per_traj_wall, "batch_wall": round(wall, 2),
            "extrapolated": T < t_end, "gml": gml, "procs": procs, "molecules": total}


def select(args, scan, net, t_end, t_corpus):
    frac = args.scan_frac
    rows = []
    for tag, v in scan.items():
        if v.get("status") != "ok" or not v.get("events"):
            continue
        T_scan = float(t_end.get(tag) or 10.0)                  # what the scan simulated: frac x this
        T = float(t_corpus.get(tag) or T_scan)                  # the model's own t_end (its first simulate action)
        n = net.get(tag, {})
        rate = v["events"] / (frac * T_scan)
        rows.append({"tag": tag, "t_end": T, "t_end_assumed": tag not in t_corpus, "ev_traj": rate * T, "ev_rate": rate,
                     "species_net": n.get("species", v.get("species", 0)), "reactions_net": n.get("reactions", 0)})
    if args.names:
        return [r for r in rows if any(s in r["tag"] for s in args.names)]
    groups = {}
    for r in rows:
        key = (r["species_net"], r["reactions_net"]) if args.dedupe else r["tag"]
        if key not in groups or r["ev_traj"] > groups[key]["ev_traj"]:
            groups[key] = r
    uniq = list(groups.values())
    by_work = sorted(uniq, key=lambda r: -r["ev_traj"])[:args.top]
    have = {r["tag"] for r in by_work}
    by_size = [r for r in sorted(uniq, key=lambda r: -r["species_net"]) if r["tag"] not in have and r["ev_traj"] >= 1000][:args.top_species]
    return by_work + by_size


def fmt(x, unit=""):
    if x is None:
        return "-"
    for k, s in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(x) >= k:
            return "%.3g%s%s" % (x / k, s, unit)
    return "%.3g%s" % (x, unit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--top", type=int, default=80)
    ap.add_argument("--top-species", type=int, default=20)
    ap.add_argument("--no-dedupe", dest="dedupe", action="store_false")
    ap.add_argument("--walkers", type=int, default=16384)
    ap.add_argument("--cpu-walkers", type=int, default=4096)
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--core", type=int, default=0)
    ap.add_argument("--cold", type=float, default=60.0)
    ap.add_argument("--warm", type=float, default=20.0)
    ap.add_argument("--cpu", type=float, default=15.0)
    ap.add_argument("--nf-events", type=float, default=2e7, help="NFsim events per run (its simulated time is shortened to this)")
    ap.add_argument("--nf-limit", type=float, default=120.0)
    ap.add_argument("--nf-mem-gb", type=float, default=0, help="memory NFsim's parallel runs may use (default: half the RAM)")
    ap.add_argument("--limit", type=float, default=300.0, help="seconds for a model's GPU + CPU child process")
    ap.add_argument("--scan-frac", type=float, default=0.05, help="the fraction of t_end the lazy scan simulated")
    ap.add_argument("--no-gpu", dest="do_gpu", action="store_false")
    ap.add_argument("--no-cpu", dest="do_cpu", action="store_false")
    ap.add_argument("--no-nfsim", dest="nfsim", action="store_false")
    ap.add_argument("--nf-only", action="store_true", help="keep speed_bench.json's GPU/CPU timings; rerun NFsim where it failed")
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_speed_bench.txt"))
    args = ap.parse_args()
    if os.name == "nt":                                  # keep the machine awake for the run
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        except Exception:
            pass
    scan = json.load(open(ref("lazy_scan.json")))
    net = json.load(open(ref("net_check.json")))
    t_end = json.load(open(ref("t_end.json"))) if os.path.exists(ref("t_end.json")) else {}
    tc = ref("t_end_corpus.json")
    t_corpus = json.load(open(tc)) if os.path.exists(tc) else {}
    models = select(args, scan, net, t_end, t_corpus)
    old = {}
    if args.nf_only:
        old = json.load(open(ref("speed_bench.json")))
        models = [m for m in models if m["tag"] in old]
        args.out = args.out.replace(".txt", "_nf.txt")
    exe = find_nfsim() if args.nfsim else None
    procs = os.cpu_count() or 1
    ram = total_ram()
    mem_budget = args.nf_mem_gb * 1e9 if args.nf_mem_gb else (0.5 * ram if ram else 8e9)
    log = open(args.out, "w")

    def say(s=""):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    say("Speed bench %s: %d models. GPU %d walkers (lanes %d, core %d), CPU %d walkers on %d cores, NFsim %s on %d cores"
        % (time.strftime("%Y-%m-%d %H:%M"), len(models), args.walkers, args.lanes, args.core, args.cpu_walkers, procs, "yes" if exe else "not found", procs))
    say("Warm timing: GPU %.0f s, CPU %.0f s per model; NFsim runs shortened to about %.0e events, as many in parallel as fit in "
        "%.0f GB. Rates are events per second; traj/h = trajectories to t_end per hour on the whole machine."
        % (args.warm, args.cpu, args.nf_events, mem_budget / 1e9))
    say("t_end: each model's first simulate action (* = none found, 10 assumed).")
    say("%-44s %6s %9s | %9s %9s %8s | %9s %9s | %9s %9s | %7s %7s" % ("model", "spec", "ev/traj", "GPU ev/s", "GPU tr/h", "cold s",
                                                                       "CPU ev/s", "CPU tr/h", "NF ev/s", "NF tr/h", "GPU/NF", "CPU/NF"))
    results = {}
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    t_all = time.time()
    for i, m in enumerate(models):
        xs = sorted(glob.glob(os.path.join(corpus(), m["tag"], "*.xml")))
        if not xs:
            continue
        xml = xs[0]
        A = {"xml": xml, "t_end": m["t_end"], "ev_rate": m["ev_rate"], "walkers": args.walkers, "cpu_walkers": args.cpu_walkers,
             "lanes": args.lanes, "core": args.core, "cold": args.cold, "warm": args.warm, "cpu_cold": min(args.cold, 30.0),
             "cpu_warm": args.cpu, "gpu": args.do_gpu, "cpu": args.do_cpu and args.cpu > 0 and args.cpu_walkers > 0}
        r = {"tag": m["tag"], "t_end": m["t_end"], "t_end_assumed": m["t_end_assumed"], "scan_ev_traj": m["ev_traj"]}
        if args.nf_only:
            r = old[m["tag"]]
            if "error" in r or not (r.get("nfsim") or {}).get("error"):
                exe_now = None                             # nothing to redo for this model
            else:
                exe_now = exe
        try:
            if args.nf_only:
                raise StopIteration
            p = subprocess.run([sys.executable, "-c", CHILD % {"root": ROOT, "args": json.dumps(A)}], capture_output=True, text=True,
                               timeout=args.limit, env=env)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
            if line:
                r.update(json.loads(line[-1][7:]))
            else:
                msg = [l for l in p.stderr.strip().splitlines() if l.strip()]
                r["error"] = (msg[-1] if msg else "exit %s" % p.returncode)[:300]
        except subprocess.TimeoutExpired:
            r["error"] = "time (child over %.0f s)" % args.limit
        except StopIteration:
            pass
        g = r.get("gpu") or {}; c = r.get("cpu") or {}
        # events per trajectory to t_end: from whichever timed pass reached furthest in simulated time (the event rate
        # changes as a trajectory evolves, so every device is converted with this one figure)
        meas = [x for x in (g, c) if x.get("events_per_traj") and x.get("t")]
        ev_traj = max(meas, key=lambda x: x["t"])["events_per_traj"] if meas else m["ev_traj"]
        r["events_per_traj"] = ev_traj
        if (exe_now if args.nf_only else exe) and "error" not in r:
            r["nfsim"] = nfsim(exe, xml, m["t_end"], ev_traj, args.nf_events, args.nf_limit, procs, mem_budget)
        nf = r.get("nfsim") or {}
        tph = lambda evs: (evs * 3600.0 / ev_traj) if evs and ev_traj else None     # whole machine, events/s -> trajectories/h
        nf_all = nf["ev_per_s_core"] * nf.get("procs", procs) if nf.get("ev_per_s_core") else None   # the runs it held at once
        g_tph = tph(g.get("ev_per_s")); c_tph = tph(c.get("ev_per_s")); n_tph = tph(nf_all)
        r["traj_per_hour"] = {"gpu": g_tph, "cpu": c_tph, "nfsim": n_tph}
        results[m["tag"]] = r
        if "error" in r:
            say("%-44s error: %s" % (m["tag"][:44], r["error"]))
            continue
        ratio = lambda a, b: ("%.3gx" % (a / b)) if a and b else "-"
        say("%-44s %6s %9s | %9s %9s %8s | %9s %9s | %9s %9s | %7s %7s%s" % (
            (m["tag"][:43] + ("*" if m["t_end_assumed"] else "")), r.get("species", "?"), fmt(ev_traj), fmt(g.get("ev_per_s")), fmt(g_tph), g.get("cold_s", "-"),
            fmt(c.get("ev_per_s")), fmt(c_tph), fmt(nf.get("ev_per_s_core")), fmt(n_tph), ratio(g_tph, n_tph), ratio(c_tph, n_tph),
            "".join("  [%s %s]" % (k, (r.get(k) or {}).get("flag")) for k in ("gpu", "cpu") if (r.get(k) or {}).get("flag"))
            + ("  [NFsim: %s]" % nf["error"] if nf.get("error") else "")))
        json.dump(results, open(os.path.join(RESULTS, "speed_bench.json"), "w"), indent=1)
    # summary
    def geo(xs):
        xs = [x for x in xs if x and x > 0]
        return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None
    gn = [(r["traj_per_hour"]["gpu"], r["traj_per_hour"]["nfsim"]) for r in results.values() if "error" not in r]
    sp = sorted(a / b for a, b in gn if a and b)
    say()
    if sp:
        say("GPU against NFsim (all %d cores), trajectories to t_end per hour: geometric mean %.3gx, median %.3gx, range %.3gx to %.3gx over %d models"
            % (procs, geo(sp), sp[len(sp) // 2], sp[0], sp[-1], len(sp)))
    cn = sorted(r["traj_per_hour"]["cpu"] / r["traj_per_hour"]["nfsim"] for r in results.values()
                if "error" not in r and r["traj_per_hour"]["cpu"] and r["traj_per_hour"]["nfsim"])
    if cn:
        say("CPU engine against NFsim (both on all cores): geometric mean %.3gx, median %.3gx over %d models" % (geo(cn), cn[len(cn) // 2], len(cn)))
    nf_bad = [t for t, r in results.items() if "error" not in r and (r.get("nfsim") or {}).get("error")]
    if nf_bad:
        say("NFsim could not run %d of these models: %s" % (len(nf_bad), ", ".join(nf_bad)))
    bad = [t for t, r in results.items() if "error" in r or any((r.get(k) or {}).get("flag") for k in ("gpu", "cpu"))]
    if bad:
        say("Our engine did not finish its timing on %d: %s" % (len(bad), ", ".join(bad)))
    say("Finished %s (%.0f min)." % (time.strftime("%Y-%m-%d %H:%M"), (time.time() - t_all) / 60))
    json.dump(results, open(os.path.join(RESULTS, "speed_bench.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
