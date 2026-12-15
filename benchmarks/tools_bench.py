"""
NFsim, bngsim and this project's kernels on the same models, the same stretch of simulated time and the same machine.

Tools
  NFsim            network-free: every molecule is an object and rules are matched as the simulation goes.
                   Run as its own program (NFsim 1.14.3 as BioNetGen distributes it) when that is installed, and also
                   through bngsim's built-in copy (NfsimSession), which measured about 1.5 times slower per event.
  bngsim           network-based: Gillespie's direct method on the network BioNetGen generated
  compact kernel   this project, network-based: reads the same network
  rule-level       this project: rates from each rule's pattern sums, products looked up in a dictionary that is
                   filled from the network. It is NOT network-free: it needs the network to exist.

Models: FceRI, EGFR and BCR (the three large models of Gupta & Mendes 2018) at several molecule numbers, and the T-cell
receptor model (Chylek et al. 2014), whose network cannot be generated: only NFsim can run it.

Protocol, per model and amount
  - An ensemble is evolved with our kernel for 200 segments of about 5,000 events per walker; the simulated time that
    takes is t_pre. Every tool is then timed over a window that starts at t_pre: bngsim and NFsim evolve their own
    trajectory to t_pre first (not timed) and are timed over the next 200 segment lengths (about a million events);
    our kernels are timed over one segment length from the evolved ensemble (best of 3), and the compact kernel
    again at the end of the window. NFsim's own program cannot stop and continue, so it is run twice with the same
    seed, to t_pre and to the end of the window, and the differences in events and time are taken.
  - "One core": one process (bngsim, NFsim) or one thread (ours) on an otherwise idle machine; microseconds per event.
  - "Whole machine": one process per hardware thread (bngsim; NFsim as many as memory allows) or all threads and the
    GPU (ours); million events per second. Each tool's own event count is used.
  - Start-up is not timed for any tool (reading the model, building NFsim's molecules, compiling our kernels).
  - Check: the number of events in the reference tools' window must agree between the tools (same model, same
    state): our compact kernel is run over that same window for this (256 walkers, not timed).
  - NFsim is run as its command line runs by default (binding inside one complex is not blocked). A short side test
    from the initial state times it with that check switched on (BioNetGen's meaning of "+" in a rule).

Run:  python benchmarks/tools_bench.py      (writes results/results_tools.txt)

NFsim's own program comes with the BioNetGen Python package: pip install --no-deps bionetgen (its other dependencies
are not needed here). Without it only bngsim's built-in copy of NFsim is timed.
"""
import argparse, math, os, queue, re, sys, time, traceback, warnings
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
import multiprocessing as mp
import numpy as np
from _paths import ROOT, RESULTS

HERE = os.path.dirname(os.path.abspath(__file__))
RULES = os.path.join(ROOT, "models", "rules")
NFDIR = os.path.join(ROOT, "models", "nfsim")
TMP = os.path.join(RESULTS, "tmp_tools")
TOT = {"fceri": ["Lig_tot", "Rec_tot", "Lyn_tot", "Syk_tot"], "egfr": ["egf_tot", "egfr_tot", "Grb2_tot", "Shc_tot", "Sos_tot", "Grb2_Sos_tot"], "bcr": ["p1"]}
LABEL = {"fceri": "FceRI", "egfr": "EGFR", "bcr": "BCR", "tcr": "T-cell receptor"}
NF_BYTES_PER_MOLECULE = 1300.0            # measured: 2.1 GB for 1.8 million molecules, 0.8 GB for 0.68 million


def find_nfsim():
    """NFsim's own program: tools/NFsim(.exe) in the repository, or the one inside the bionetgen Python package."""
    exe = "NFsim.exe" if os.name == "nt" else "NFsim"
    cands = [os.path.join(ROOT, "tools", exe)]
    try:
        import importlib.util
        spec = importlib.util.find_spec("bionetgen")
        if spec is not None and spec.submodule_search_locations:
            cands.append(os.path.join(list(spec.submodule_search_locations)[0], "bng-win" if os.name == "nt" else "bng-linux", "bin", exe))
    except Exception:
        pass
    for c in cands:
        if os.path.exists(c):
            return c
    return None


# ----------------------------------------------------------------------------- reference tools, one process each
def _bngsim_job(job):
    net_path, t_pre, T, seed = job
    import bngsim
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = bngsim.Model.from_net(net_path)
        sim = bngsim.Simulator(model, method="ssa")
        t0 = time.perf_counter()
        if t_pre > 0:
            sim.run(t_span=(0.0, t_pre), n_points=2, seed=seed + 7919)
        pre = time.perf_counter() - t0
        t0 = time.perf_counter()
        res = sim.run(t_span=(t_pre, t_pre + T), n_points=2, seed=seed)
        dt = time.perf_counter() - t0
    return {"events": int(res.solver_stats["n_steps"]), "seconds": dt, "pre_seconds": pre}


def _nfsim_job(job):
    xml, t_pre, T, seed, block = job
    from bngsim import NfsimSession
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.perf_counter()
        s = NfsimSession(xml, block_same_complex_binding=bool(block)); s.initialize(seed)
        init = time.perf_counter() - t0
        t0 = time.perf_counter(); n0 = 0
        if t_pre > 0:
            n0 = int(s.simulate(0.0, t_pre, 2).solver_stats["n_steps"])
        pre = time.perf_counter() - t0
        t0 = time.perf_counter()
        n1 = int(s.simulate(t_pre, t_pre + T, 2).solver_stats["n_steps"])
        dt = time.perf_counter() - t0
        s.destroy()
    return {"events": n1 - n0 if n1 > n0 else n1, "seconds": dt, "pre_seconds": pre, "init_seconds": init}      # the session's step count runs on from its start


def _nfsim_cli_job(job):
    """NFsim's own program. It always starts at time zero: run to t_pre and to t_pre + T with one seed; the window is the difference."""
    exe, xml, t_pre, T, seed, block, gml, tag, limit = job
    import subprocess
    os.makedirs(TMP, exist_ok=True)
    rel = lambda p: os.path.relpath(p, HERE).replace("\\", "/")

    def run(t_end):
        cmd = [exe, "-xml", rel(xml), "-o", rel(os.path.join(TMP, "nf_%s.gdat" % tag)), "-sim", repr(float(t_end)), "-oSteps", "2",
               "-seed", str(int(seed)), "-gml", str(int(gml))] + (["-bscb"] if block else [])
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE, timeout=limit)
        m = re.search(r"You just simulated (\d+) reactions in ([\d.eE+-]+)s", p.stdout)
        if m is None:
            raise RuntimeError("NFsim gave no result: " + " ".join((p.stdout + p.stderr).split())[-300:])
        return int(m.group(1)), float(m.group(2))
    try:
        n0, s0 = run(t_pre) if t_pre > 0 else (0, 0.0)
        n1, s1 = run(t_pre + T)
    except subprocess.TimeoutExpired:
        return {"timeout": True}
    return {"events": n1 - n0, "seconds": max(s1 - s0, 1e-9), "pre_seconds": s0, "init_seconds": 0.0}


def _child(fn, job, q):
    try:
        q.put(fn(job))
    except Exception:
        q.put({"error": traceback.format_exc().strip().splitlines()[-1]})


def run_processes(fn, jobs, timeout):
    """Each job in its own process, all at once. Returns the list of results, or None if they did not finish in time."""
    ctx = mp.get_context("spawn"); q = ctx.Queue()
    ps = [ctx.Process(target=_child, args=(fn, j, q)) for j in jobs]
    for p in ps:
        p.start()
    out, end = [], time.time() + timeout
    try:
        for _ in ps:
            out.append(q.get(timeout=max(0.1, end - time.time())))
    except queue.Empty:
        out = None
    for p in ps:
        if out is None:
            p.terminate()
        p.join(10)
    if out is not None:
        err = [o["error"] for o in out if "error" in o]
        if err:
            raise RuntimeError(err[0])
        if any("timeout" in o for o in out):
            return None
    return out


def free_memory():
    """Bytes of free physical memory (8 GB if it cannot be read)."""
    try:
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MS(); st.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return float(st.ullAvailPhys)
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return 1024.0 * float(line.split()[1])
    except Exception:
        pass
    return 8.0 * 2 ** 30


def scaled_net(name, k):
    """The model's network with its initial amounts multiplied by k, written where bngsim can read it."""
    text = open(os.path.join(RULES, name + "_pat.net")).read()
    for p in TOT[name]:
        m = re.search(r"^(\s*\d+\s+%s\s+)(\S+)" % p, text, re.M)
        text = text[:m.start(2)] + repr(float(m.group(2)) * k) + text[m.end(2):]
    os.makedirs(TMP, exist_ok=True)
    path = os.path.join(TMP, "%s_x%g.net" % (name, k))
    with open(path, "w") as f:
        f.write(text)
    return path


def summarise(outs):
    ev = np.array([o["events"] for o in outs], float); sec = np.array([o["seconds"] for o in outs])
    return {"rate": float((ev / sec).sum()), "us": float(1e6 * sec.sum() / ev.sum()), "events": float(ev.mean()), "n": len(outs)}


# ----------------------------------------------------------------------------- the benchmark
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="fceri:1,fceri:10,fceri:100,egfr:0.01,egfr:1,bcr:0.1")
    ap.add_argument("--no-tcr", action="store_true")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--walkers-cpu", type=int, default=16000)
    ap.add_argument("--walkers-gpu", type=int, default=64000)
    ap.add_argument("--events", type=float, default=5000.0)
    ap.add_argument("--evolve", type=int, default=200)
    ap.add_argument("--window", type=float, default=200.0, help="window of the reference tools, in segment lengths")
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds a reference tool may take per measurement")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_tools.txt"))
    args = ap.parse_args()
    import numba as nb
    from ezgillespz import network as nbm
    from ezgillespz import compact_kernel as ck
    from ezgillespz import rule_kernel as rk
    say = nbm.Tee(args.out)
    import bngsim
    threads = nb.get_num_threads()
    gpu = False
    if not args.no_gpu:
        from numba import cuda
        try:
            gpu = bool(cuda.is_available())
        except Exception:
            gpu = False
        if gpu:
            idx, names = nbm.pick_device(args.gpu)
            say("GPU %d: %s" % (idx, names[idx]))
        else:
            say("No GPU found: CPU only")
    nf_exe = find_nfsim()
    say("bngsim %s. NFsim's own program: %s. CPU threads: %d. Free memory: %.0f GB."
        % (bngsim.__version__, nf_exe or "not found (only bngsim's built-in copy is timed; NFsim's own program measured about 1.5 times faster)", threads, free_memory() / 2 ** 30))
    target = 60.0 if args.smoke else args.events
    pre = 3 if args.smoke else args.evolve
    nw_cpu = 256 if args.smoke else args.walkers_cpu
    nw_gpu = 64 if args.smoke else args.walkers_gpu
    rows, failures = [], []

    def nfsim_measure(xml, t_pre, T, molecules, label):
        """One process alone and as many at once as memory allows; NFsim's own program if present, else bngsim's copy.
        Returns (one process, all processes, number of processes, which)."""
        budget = 0.5 * free_memory()
        procs = int(max(1, min(threads, budget // (molecules * NF_BYTES_PER_MOLECULE + 60e6))))
        gml = 2 * molecules + 1000
        cli = lambda seed, q: (nf_exe, xml, t_pre, T, seed, 0, gml, "%s_%d" % (label, q), args.timeout)
        ses = run_processes(_nfsim_job, [(xml, t_pre, T, 11, 0)], args.timeout)
        s1 = summarise(ses) if ses else None
        if nf_exe:
            one = run_processes(_nfsim_cli_job, [cli(11, 99)], 2 * args.timeout + 60)
            allp = (run_processes(_nfsim_cli_job, [cli(100 + 17 * q, q) for q in range(procs)], 2 * args.timeout + 60) if procs > 1 else one) if one else None
            which = "its own program"
        else:
            one = ses
            allp = (run_processes(_nfsim_job, [(xml, t_pre, T, 100 + 17 * q, 0) for q in range(procs)], args.timeout) if procs > 1 else one) if one else None
            which = "inside bngsim"
        if one is None:
            say("    NFsim: one process did not finish in %.0f s" % args.timeout); return None, None, procs, which
        a, b = summarise(one), (summarise(allp) if allp else None)
        say("    NFsim       one process (%s): %7.2f us per event (%d events; reaching t_pre took %.0f s) | %d processes at once%s: %s"
            % (which, a["us"], a["events"], one[0]["pre_seconds"], procs, "" if procs == threads else " (memory: about %.1f GB each)" % (molecules * NF_BYTES_PER_MOLECULE / 2 ** 30),
               "did not finish" if b is None else "%.2f million events/s" % (b["rate"] / 1e6)))
        if nf_exe and s1:
            say("                bngsim's built-in copy, one process: %7.2f us per event (%.2f times its own program; building its %d molecules took %.1f s)"
                % (s1["us"], s1["us"] / a["us"], molecules, ses[0]["init_seconds"]))
        return a, b, procs, which

    for case in args.cases.split(","):
        name, k = case.split(":"); k = float(k)
        try:
            rm = rk.RuleModel.load(RULES, name); m = rm.net
            m.x0 = np.rint(m.x0 * k).astype(np.int32)
            molecules = int(m.x0.sum())
            # ---- evolve an ensemble, keeping track of the simulated time
            tau = target / m.propensities(m.x0)[0].sum()
            for _ in range(6):
                peak, evm = rk.choose_scale(rm, tau, 6)
                if evm <= 0 or 0.7 <= evm / target <= 1.4:
                    break
                tau *= target / evm
            pool = np.tile(m.x0, (256, 1)); tau_e = tau; t_pre = 0.0
            cpu_r = rk.CpuEngineR(rm, m.ns)
            for seg in range(pre):
                o = cpu_r.segment(pool, 41 + seg, tau_e, 1)
                if o["flag"] == "overflow":
                    rm.set_scale(rm.scale_bits - 3); cpu_r = rk.CpuEngineR(rm, m.ns); continue
                if o["flag"] is not None:
                    raise RuntimeError("kernel flag %r" % o["flag"])
                pool = o["X"]; t_pre += tau_e; ev = float(o["events"].mean())
                if ev > 0 and not 0.7 <= ev / target <= 1.4:
                    tau_e *= target / ev
            present = int((pool > 0).sum(1).max())
            peak = float(cpu_r.segment(pool, 7, tau_e, 1)["max_total"].max()) / 2.0 ** rm.scale_bits
            bits = 62 - 5 - int(math.ceil(math.log2(peak)))
            rm.set_scale(bits); m.set_scale(bits)
            T = args.window * tau_e
            say("\n=== %s x %g: %d molecules, %d species and %d reactions in the network, %d rules; up to %d species present per walker"
                % (LABEL[name], k, molecules, m.ns, m.nr, rm.R, present))
            say("    window: simulated time %.4g to %.4g for bngsim and NFsim; one segment of %.4g from the evolved ensemble for our kernels" % (t_pre, t_pre + T, tau_e))
            row = {"case": "%s x%g" % (LABEL[name], k)}
            capR = min(m.ns, 2 * present + 16); capC = ck.capacity_for(present, m.ns, 3.0)

            # ---- our kernels
            def timed(e, X, chunks=1, seed=61):
                e.segment(X[:256], 3, tau_e / 20, 1)
                best, last = 0.0, None
                for rnd in range(3):
                    o = e.segment(X, seed + rnd, tau_e, chunks)
                    if o["flag"] is not None:
                        raise RuntimeError("kernel flag %r" % o["flag"])
                    best = max(best, o["events"].sum() / o["seconds"]); last = o
                return best, last
            Xc = pool[np.arange(nw_cpu) % len(pool)]
            e_rule, _ = rk.pick_engine(rm, capR, Xc, tau_e, False)
            r_all, o_rule = timed(e_rule, Xc); c_all, o_comp = timed(ck.CpuEngine5(m, capC), Xc, seed=161)
            nb.set_num_threads(1)
            X1 = pool[np.arange(64 if args.smoke else 1000) % len(pool)]
            r_one, _ = timed(rk.CpuEngineR(rm, capR, species=e_rule.species), X1); c_one, _ = timed(ck.CpuEngine5(m, capC), X1, seed=161)
            nb.set_num_threads(threads)
            # the reference tools' whole window with our compact kernel (not timed): the event count they must reproduce
            chk = ck.CpuEngine5(m, capC); Xw = pool.copy(); ours_events = np.zeros(len(pool))
            for seg in range(int(round(args.window))):
                o = chk.segment(Xw, 900 + seg, tau_e, 1)
                if o["flag"] is not None:
                    raise RuntimeError("kernel flag %r" % o["flag"])
                Xw = o["X"]; ours_events += o["events"]
            ours_events, ours_sd = float(ours_events.mean()), float(ours_events.std())
            c_end, _ = timed(ck.CpuEngine5(m, min(m.ns, max(capC, ck.capacity_for(int((Xw > 0).sum(1).max()), m.ns, 3.0)))), Xw[np.arange(nw_cpu) % len(Xw)], seed=171)
            row.update(rule_us=1e6 / r_one, comp_us=1e6 / c_one, rule_cpu=r_all / 1e6, comp_cpu=c_all / 1e6)
            say("    ours, CPU   one thread: compact %.3f us per event, rule-level (%s) %.3f | %d threads, %d walkers: compact %.1f million events/s, rule-level %.1f (compact at the end of the window: %.1f)"
                % (1e6 / c_one, e_rule.species, 1e6 / r_one, threads, nw_cpu, c_all / 1e6, r_all / 1e6, c_end / 1e6))
            if gpu:
                Xg = pool[np.arange(nw_gpu) % len(pool)]
                g_rule, _ = rk.pick_engine(rm, capR, Xg, tau_e, True)
                g_comp = ck.GpuEngine5(m, capC)
                rates = {}
                for lab, e in (("rule", g_rule), ("comp", g_comp)):
                    e.segment(Xg[:256], 3, tau_e / 20, 1)
                    o = e.segment(Xg, 60, tau_e / 20, 1)
                    chunks = max(1, int(math.ceil(3.0 * o["seconds"] * 20)))            # launches of about a second or less
                    rates[lab], _ = timed(e, Xg, chunks, 61 if lab == "rule" else 161)
                row.update(rule_gpu=rates["rule"] / 1e6, comp_gpu=rates["comp"] / 1e6)
                say("    ours, GPU   %d walkers: compact %.1f million events/s, rule-level (%s, layout %s) %.1f" % (nw_gpu, rates["comp"] / 1e6, g_rule.species, g_rule.layout, rates["rule"] / 1e6))

            # ---- bngsim: the same network
            net = scaled_net(name, k)
            one = run_processes(_bngsim_job, [(net, t_pre, T, 5)], args.timeout)
            allp = run_processes(_bngsim_job, [(net, t_pre, T, 1000 + 13 * q) for q in range(threads)], args.timeout) if one else None
            if one is None or allp is None:
                say("    bngsim: did not finish in %.0f s" % args.timeout); b1 = ba = None
            else:
                b1, ba = summarise(one), summarise(allp)
                row.update(bng_us=b1["us"], bng_all=ba["rate"] / 1e6)
                say("    bngsim      one process: %7.2f us per event (%d events; reaching t_pre took %.0f s) | %d processes at once: %.2f million events/s"
                    % (b1["us"], b1["events"], one[0]["pre_seconds"], threads, ba["rate"] / 1e6))
            # ---- NFsim: no network, the rules themselves
            xml = os.path.join(NFDIR, "%s_x%g.xml" % (name, k))
            n1, na, procs, _ = nfsim_measure(xml, t_pre, T, molecules, "%s_x%g" % (name, k)) if os.path.exists(xml) else (None, None, 0, "")
            if n1:
                row.update(nf_us=n1["us"], nf_all=(na["rate"] / 1e6 if na else float("nan")), nf_procs=procs)
            # ---- same model? events in the window (one trajectory varies by about the spread given for ours)
            ev = ["ours %.0f (spread between walkers %.1f%%)" % (ours_events, 100 * ours_sd / max(ours_events, 1))]
            ok = True
            for lab, s in (("bngsim", ba), ("NFsim", na or n1)):
                if s:
                    tol = max(0.03, 4.0 * ours_sd / max(ours_events, 1) / math.sqrt(s["n"]))
                    ev.append("%s %.0f (%+.1f%%, %d trajectories)" % (lab, s["events"], 100 * (s["events"] / ours_events - 1), s["n"])); ok = ok and abs(s["events"] / ours_events - 1) < tol
            say("    events in the window: %s%s" % (", ".join(ev), "" if ok else "   <-- DIFFERENT: not the same model or state"))
            if not ok:
                failures.append(case)
            # ---- NFsim with binding inside one complex blocked, from the initial state, about 20,000 events
            if os.path.exists(xml):
                Tb = (300.0 if args.smoke else 20000.0) / m.propensities(m.x0)[0].sum()
                if nf_exe:
                    d0 = run_processes(_nfsim_cli_job, [(nf_exe, xml, 0.0, Tb, 3, 0, 2 * molecules + 1000, "side0", 120.0)], 150.0)
                    d1 = run_processes(_nfsim_cli_job, [(nf_exe, xml, 0.0, Tb, 3, 1, 2 * molecules + 1000, "side1", 120.0)], 150.0)
                else:
                    d0 = run_processes(_nfsim_job, [(xml, 0.0, Tb, 3, 0)], 120.0)
                    d1 = run_processes(_nfsim_job, [(xml, 0.0, Tb, 3, 1)], 120.0)
                if d0:
                    say("    NFsim from the initial state, %d events: %.2f us per event by default; with binding inside one complex blocked: %s"
                        % (d0[0]["events"], 1e6 * d0[0]["seconds"] / max(d0[0]["events"], 1),
                           "did not finish in 120 s (more than %.0f times slower)" % (120.0 / max(d0[0]["seconds"], 1e-9)) if d1 is None
                           else "%.2f us per event (%d events)" % (1e6 * d1[0]["seconds"] / max(d1[0]["events"], 1), d1[0]["events"])))
            rows.append(row)
        except Exception:
            say("    %s: FAILED: %s" % (case, traceback.format_exc().strip().splitlines()[-1])); failures.append(case)

    # ---- the model with no network
    xml = os.path.join(NFDIR, "tcr.xml")
    if not args.no_tcr and os.path.exists(xml):
        try:
            say("\n=== %s (Chylek et al. 2014): 67,042 molecules; its network cannot be generated, so bngsim and our kernels cannot run it" % LABEL["tcr"])
            tp, T = (2.0, 1.0) if args.smoke else (50.0, 50.0)
            say("    window: simulated time %g to %g" % (tp, tp + T))
            n1, na, procs, _ = nfsim_measure(xml, tp, T, 67042, "tcr")
            if n1:
                rows.append({"case": LABEL["tcr"], "nf_us": n1["us"], "nf_all": na["rate"] / 1e6 if na else float("nan"), "nf_procs": procs})
        except Exception:
            say("    tcr: FAILED: %s" % traceback.format_exc().strip().splitlines()[-1]); failures.append("tcr")

    f = lambda r, key, fmt: (fmt % r[key]) if key in r and r[key] == r[key] else "-"
    say("\nOne core, microseconds per event (smaller is faster):")
    say("  %-22s | %8s | %8s | %12s | %12s | %s" % ("model", "NFsim", "bngsim", "ours compact", "ours rule", "NFsim / ours best, bngsim / ours best"))
    for r in rows:
        best = min(r.get("comp_us", float("inf")), r.get("rule_us", float("inf")))
        ratio = "-" if best == float("inf") else "%sx, %sx" % (f({"v": r.get("nf_us", float("nan")) / best}, "v", "%.0f"), f({"v": r.get("bng_us", float("nan")) / best}, "v", "%.0f"))
        say("  %-22s | %8s | %8s | %12s | %12s | %s" % (r["case"], f(r, "nf_us", "%.2f"), f(r, "bng_us", "%.2f"), f(r, "comp_us", "%.3f"), f(r, "rule_us", "%.3f"), ratio))
    say("\nWhole machine, million events per second (larger is faster; NFsim with as many processes as memory allowed):")
    say("  %-22s | %14s | %8s | %12s | %10s | %12s | %10s" % ("model", "NFsim", "bngsim", "compact CPU", "rule CPU", "compact GPU", "rule GPU"))
    for r in rows:
        nf = "-" if "nf_all" not in r else "%s (%d proc.)" % (f(r, "nf_all", "%.2f"), r.get("nf_procs", 0))
        say("  %-22s | %14s | %8s | %12s | %10s | %12s | %10s" % (r["case"], nf, f(r, "bng_all", "%.2f"), f(r, "comp_cpu", "%.1f"), f(r, "rule_cpu", "%.1f"), f(r, "comp_gpu", "%.1f"), f(r, "rule_gpu", "%.1f")))
    say("\n%s" % ("Done; event rates agree between the tools in every case." if not failures else "PROBLEMS: " + "; ".join(failures)))
    say("Wrote %s" % args.out)
    return 1 if failures else 0


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    try:
        with np.errstate(over="ignore"):
            code = main()
    except Exception:
        tb = traceback.format_exc(); print(tb)
        open(os.path.join(RESULTS, "error_log.txt"), "w").write(tb)
        print("The run stopped with an error; the message above was saved to results/error_log.txt")
        code = 1
    sys.exit(code)
