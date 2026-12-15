"""
Plain trajectories of a rule-based model (e.g. one point of a parameter scan) on the whole machine: the GPU and the
CPU at once.

The audit (gpu_audit.py, stage 8) found that a CPU process and the GPU slow each other down by about 1%, so the
machine's throughput is the sum of the two (whole-cell T-cell receptor model: GPU 280 + CPU 154 = 430 M events/s).
run_plain splits the trajectories: a share runs on the CPU in a separate process (its own dictionary, its own
random numbers), the rest on the GPU in this one; the results are joined.

  GPU: 8 lanes per walker, and launches limited by an event budget per walker rather than a slice of simulated time
       (each launch gives every walker the same number of events, so no launch waits for a few walkers that drew more
       events than the rest; exact, because a walker stopped after an event draws its next waiting time afresh).
  both: dictionary compaction once it passes gc_cap species (default "auto": lazy_model.gc_threshold); slots grown before a segment once the fullest walker
       holds 80% of them.

Returned: events per trajectory, and the observables of every trajectory at the end of every segment
(trajectories x segments x observables).

  python -m ezgillespz.nf.machine --fx 1 --n 100000 --t-end 60 --step 5 [--devices both|gpu|cpu] [--cpu-share 0.35]
"""
import argparse, json, math, os, subprocess, sys, time, traceback, warnings
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
import numpy as np
import numba as nb
from .. import MODELS_DIR

LAUNCH_EVENTS, WALKER_EVENTS = 3.3e7, 1.0e5     # per GPU launch: events over all walkers, and at most per walker
MIN_WALKER_EVENTS = 250                          # (late in a run walkers miss entries often: short launches, about 500 events per
                                                 # walker at 65,536 walkers, gave 1.45x over 2,300; results_late_misses.txt)
GROW_AT = 0.8
SLOT_GROWTH = 1.5                                # slot capacity grows by this factor (rounded up to 64); was 2


def _grow(C):
    return int(math.ceil(C * SLOT_GROWTH / 64.0)) * 64
SPECIES_LIMIT = 130_000_000                      # the dictionary key holds species ids below 2^27 (rbe 0.5.0 on)


@nb.njit(parallel=True, cache=True)
def _obs_sums(SID, CNT, N, V, out):
    """out[w, o] = sum over walker w's slots of copies x V[o, species]."""
    for w in nb.prange(len(N)):
        for o in range(V.shape[0]):
            acc = 0.0
            for c in range(N[w]):
                acc += float(CNT[w, c]) * V[o, SID[w, c]]
            out[w, o] = acc


def _free_gpu():
    """Release device memory no longer referenced (CUDA deallocations or Python GC + buffer pool drain for Metal)."""
    from .. import _backend
    b = _backend.get_backend("auto")
    if b is not None and b.name == "cuda":
        from . import lazy_model as lz
        from numba import cuda
        return lz.release_device_memory(cuda)
    import gc
    gc.collect()
    if b is not None and b.name == "metal":
        from .. import _metal
        _metal.release_pool()
    return 0


def run_device(xml, n, t_end, step, device, seed0, gc_cap="auto", budget="auto", headroom=8, observables=True, say=None, core=1024,
               obs_path=None, obs_every=40, start=None, t_start=0.0):
    """n trajectories from the model's seed state to t_end on one device ("cpu" or "gpu"), observables every step.
    core > 0: the dense core (lazy_model: the core species' copy numbers at fixed positions); the dictionary is
    compacted after the first segment and at every compaction with the commonest species first, so the core holds them.
    start = (model, (SID, CNT, N)): go on from these walkers (copied or cut to n) at simulated time t_start instead of
    from the seed state; t_end is then the end time (the steps cover t_start .. t_end), and the first step compacts.
    (t_end - t_start) / step must be a whole number of steps (checked). Observables are kept as float32: sums of
    counts past 2^24 lose integer precision."""
    from . import lazy_model as lz
    from . import we_lazy as wl
    if not (step > 0) or not (t_end > t_start):
        raise ValueError("run_device: need step > 0 and t_end > t_start, got step %r, t_start %r, t_end %r" % (step, t_start, t_end))
    ratio = (t_end - t_start) / step
    steps = int(round(ratio))
    if abs(ratio - steps) > 1e-9 * max(1.0, abs(ratio)):     # sweep 29 Nov Q6: t_end 11, step 3 ran to t = 12
        raise ValueError("run_device: t_end - t_start = %g is not a whole number of steps of %g" % (t_end - t_start, step))
    if start is None:
        lm = lz.LazyRuleModel(xml)
        a0 = lm.total_rate(lm.x0)
        if not (a0 > 0):                                    # sweep 29 Nov Q7: was math.log2(0), a bare "math domain error"
            raise ValueError("run_device: the seed state of %s has total rate %r: nothing can fire (no rules, or every "
                             "rule's rate is zero there)" % (os.path.basename(str(xml)), a0))
        bits = 62 - headroom - int(math.ceil(math.log2(a0)))
        lm.set_scale(bits)
    else:
        lm = start[0]
        a0 = lm.total_rate(lm.x0)
        bits = lm.scale_bits
    names = list(lm.eng.observable_names())
    obs = wl.LazyObservables(lm, names) if observables else None
    C = 256 if start is None else int(start[1][0].shape[1])
    make = (lambda lm, C: lz.LazyCpuEngine(lm, C, rules="incr", species="scan" if core else "bitmap", core=core)) if device == "cpu" else \
           (lambda lm, C: lz.LazyGpuEngine(lm, C, rules="incr", lanes=8, species="scan", tail=0, core=core))
    eng = make(lm, C)
    if start is None:
        SID, CNT, N = eng.start(n)
    else:
        idx = np.arange(n) % len(start[1][2])
        SID, CNT, N = (np.ascontiguousarray(start[1][0][idx]), np.ascontiguousarray(start[1][1][idx]), start[1][2][idx].copy())
    ev = np.zeros(n, np.int64)
    out = np.zeros((n, steps, len(names)), np.float32) if observables else None
    acc = dict(kernel=0.0, fill=0.0, launches=0, misses=0, gc=0, gc_seconds=0.0, obs_seconds=0.0)
    e_walker = a0 * step
    stopped = None
    gc_kept = 0                                             # species the last compaction kept (gc_cap="auto")
    t0 = time.perf_counter()
    for k in range(steps):
        if int(N.max()) > GROW_AT * C:
            while int(N.max()) > GROW_AT * C:
                C = _grow(C)
            SID = np.pad(SID, ((0, 0), (0, C - SID.shape[1]))); CNT = np.pad(CNT, ((0, 0), (0, C - CNT.shape[1])))
            eng = None
            if device == "gpu":
                _free_gpu()
            eng = make(lm, C)
        gc_now = None
        cap = lz.gc_threshold(gc_kept) if gc_cap == "auto" else gc_cap    # "auto" (KNOWN_ISSUES #45), an int, or None / 0: off
        if (cap and lm.ns > cap) or (core and k == (1 if start is None else 0)):
            lm, [(SID, CNT, N)], info = lz.compact(lm, [(SID, CNT, N)], order="copies" if core else "id")
            eng = None
            if device == "gpu":
                _free_gpu()
            eng = make(lm, C); acc["gc"] += 1; acc["gc_seconds"] += info["seconds"]; gc_now = info; gc_kept = int(info["after"])
            obs = wl.LazyObservables(lm, names) if observables else None
            if say:
                say("    [%s] compacted the dictionary: %d species -> %d (%.1f s)" % (device, info["before"], info["after"], info["seconds"]))
        if device == "gpu":
            b = max(MIN_WALKER_EVENTS, int(min(WALKER_EVENTS, LAUNCH_EVENTS / n))) if budget == "auto" else int(budget)
            kw = dict(chunks=1 if b else max(1, int(math.ceil(max(n * e_walker / LAUNCH_EVENTS, e_walker / WALKER_EVENTS)))), defer=True, budget=b)
        else:
            kw = dict(chunks=1)
        ts = time.perf_counter(); ev_before = float(ev.sum())
        while True:
            o = eng.segment(SID, CNT, N, seed0 + k, step, **kw)
            if o["flag"] is None:
                break
            if o["flag"] == "capacity":
                C = _grow(C)
                SID = np.pad(SID, ((0, 0), (0, C - SID.shape[1]))); CNT = np.pad(CNT, ((0, 0), (0, C - CNT.shape[1])))
            elif o["flag"] == "overflow":
                bits -= 3; lm.set_scale(bits)
            else:
                raise RuntimeError("kernel flag %r" % o["flag"])
            eng = make(lm, C)
        SID, CNT, N = o["SID"], o["CNT"], o["N"]
        ev += o["events"]; e_walker = max(1.0, float(o["events"].mean()))
        acc["kernel"] += o.get("kernel_seconds", 0.0); acc["fill"] += o.get("engine_seconds", 0.0)
        acc["launches"] += o.get("launches", 0); acc["misses"] += o.get("walker_misses", 0)
        if observables:
            t1 = time.perf_counter()
            V = np.ascontiguousarray(obs.values(), np.float64)
            W = np.zeros((n, len(names)))
            _obs_sums(SID, CNT, N, V, W)
            out[:, k, :] = W
            if obs_path and ((k + 1) % obs_every == 0 or k + 1 == steps):          # kept on disk as the run goes
                np.save(obs_path + ".tmp.npy", out[:, :k + 1, :])
                os.replace(obs_path + ".tmp.npy", obs_path)
            acc["obs_seconds"] += time.perf_counter() - t1
        if say:
            dt = time.perf_counter() - ts; de = float(ev.sum()) - ev_before
            free = ""
            if device == "gpu":
                from numba import cuda
                free = ", GPU free %.1f GB" % (cuda.current_context().get_memory_info()[0] / 1e9)
            say("    [%s] t = %6.2f s | step %6.1f s, %6.1f M events/s (so far %6.1f) | launches %4d, walker stops %8d, filling %5.1f s | "
                "dictionary %8d species%s | species per walker %5.0f mean, %5d most, %5d slots%s | elapsed %7.0f s"
                % (device, t_start + (k + 1) * step, dt, de / max(dt, 1e-9) / 1e6, ev.sum() / (time.perf_counter() - t0) / 1e6, o.get("launches", 0),
                   o.get("walker_misses", 0), o.get("engine_seconds", 0.0), lm.ns,
                   " (compacted from %d before this step, %.1f s)" % (gc_now["before"], gc_now["seconds"]) if gc_now else "",
                   float(N.mean()), int(N.max()), C, free, time.perf_counter() - t0))
        if lm.ns > SPECIES_LIMIT:
            stopped = "the dictionary passed %d species at t = %g s" % (SPECIES_LIMIT, t_start + (k + 1) * step)
            break
    wall = time.perf_counter() - t0
    return dict(events=ev, obs=out, names=names, wall=wall, rate=ev.sum() / wall / 1e6, stopped=stopped, device=device, n=n, **acc)


def run_plain(xml, n, t_end, step, devices="both", cpu_share=0.35, seed=1, gc_cap="auto", budget="auto", observables=True, say=None, core=1024, cpu_log=""):
    """n trajectories on the CPU, the GPU, or both at once (a share cpu_share of them on the CPU, in a separate
    process). Returns the joined results and each device's own figures."""
    if devices in ("cpu", "gpu"):
        r = run_device(xml, n, t_end, step, devices, seed, gc_cap, budget, observables=observables, say=say, core=core)
        return dict(r, parts=[r])
    n_cpu = int(round(n * cpu_share)); n_gpu = n - n_cpu
    import tempfile
    tmp = os.path.join(tempfile.gettempdir(), "ezgillespz_machine_cpu_%d.npz" % os.getpid())
    cores = os.cpu_count() or 2
    env = dict(os.environ, NUMBA_NUM_THREADS=str(max(1, cores - 1)))
    t0 = time.perf_counter()
    p = subprocess.Popen([sys.executable, "-m", "ezgillespz.nf.machine", "worker", "--xml", xml, "--n", str(n_cpu), "--t-end", repr(t_end), "--step", repr(step),
                          "--seed", str(seed + 7_000_003), "--gc-cap", str(gc_cap), "--observables", str(int(observables)), "--core", str(core), "--out", tmp] + (["--log", cpu_log] if cpu_log else []), env=env)
    try:
        g = run_device(xml, n_gpu, t_end, step, "gpu", seed, gc_cap, budget, observables=observables, say=say, core=core)
        t_gpu = time.perf_counter() - t0
        p.wait()
    except BaseException:
        p.kill(); raise
    wall = time.perf_counter() - t0
    if p.returncode != 0 or not os.path.exists(tmp):
        raise RuntimeError("the CPU process failed (exit code %s)" % p.returncode)
    with np.load(tmp, allow_pickle=False) as z:                         # closed before removing (Windows keeps open files)
        c = json.loads(str(z["info"]))
        c["events"] = np.array(z["events"]); c["obs"] = np.array(z["obs"]) if observables else None
    try:
        os.remove(tmp)
    except OSError:
        pass
    ev = np.concatenate([g["events"], c["events"]])
    obs = np.concatenate([g["obs"], c["obs"]]) if observables else None
    return dict(events=ev, obs=obs, names=g["names"], wall=wall, rate=ev.sum() / wall / 1e6, stopped=g["stopped"] or c.get("stopped"),
                parts=[dict(g, wall_end=t_gpu), c], n=n)


def _gc_arg(v):
    """--gc-cap: 'auto' or a species count (0: off)."""
    return "auto" if v == "auto" else int(v)


def _worker(args):
    say = None
    if args.log:
        f = open(args.log, "w", buffering=1)
        say = lambda s: (f.write(s + "\n"), f.flush())
    r = run_device(args.xml, args.n, args.t_end, args.step, "cpu", args.seed, args.gc_cap, observables=bool(args.observables), core=args.core, say=say)
    info = {k: v for k, v in r.items() if k not in ("events", "obs", "names")}
    np.savez(args.out, events=r["events"], obs=r["obs"] if r["obs"] is not None else np.zeros(0), info=json.dumps(info, default=float))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="run", choices=("run", "worker"))
    ap.add_argument("--fx", type=float, default=1.0)
    ap.add_argument("--xml", default="")
    ap.add_argument("--n", type=int, default=65536)
    ap.add_argument("--t-end", type=float, default=60.0)
    ap.add_argument("--step", type=float, default=5.0)
    ap.add_argument("--devices", default="both")
    ap.add_argument("--cpu-share", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gc-cap", type=_gc_arg, default="auto", help="'auto' (lazy_model.gc_threshold), a species count, or 0: off")
    ap.add_argument("--observables", type=int, default=1)
    ap.add_argument("--out", default="")
    ap.add_argument("--log", default="", help="worker: progress lines to this file; run: the CPU process's progress file")
    ap.add_argument("--core", type=int, default=1024, help="dense core size (0: off; 1,024 measured best at whole cell from t = 10 s, 256 at 3 s)")
    args = ap.parse_args()
    if not args.xml:
        from . import tcr_fx
        args.xml = tcr_fx.make(args.fx)[0] if args.fx != 0.02 else os.path.join(MODELS_DIR, "nfsim", "tcr.xml")
    if os.name == "nt":                      # keep Windows from sleeping while this runs (released when the process ends)
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        except Exception:
            pass
    if args.mode == "worker":
        return _worker(args)
    r = run_plain(args.xml, args.n, args.t_end, args.step, args.devices, args.cpu_share, args.seed, args.gc_cap, observables=bool(args.observables), say=print, core=args.core, cpu_log=args.log)
    print("%d trajectories to t = %g s on %s: %.1f s, %.1f M events/s%s" % (args.n, args.t_end, args.devices, r["wall"], r["rate"],
                                                                         " (STOPPED: %s)" % r["stopped"] if r["stopped"] else ""))
    for p in r["parts"]:
        print("  %s: %d trajectories, %.1f s, %.1f M events/s" % (p["device"], p["n"], p["wall"], p["rate"]))
    if args.out:
        np.savez(args.out, events=r["events"], obs=r["obs"] if r["obs"] is not None else np.zeros(0), names=np.array(r["names"]))
    return 0


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    with np.errstate(over="ignore", invalid="ignore"):
        sys.exit(main())
