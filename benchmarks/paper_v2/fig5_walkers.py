r"""
fig5_walkers.py - Figure 5 (throughput against the number of trajectories, Schlogl) out to the memory limit.
The recorded result (results/archive_jrf_2026-12/fig5) ran package commit afb31c4, so the whole curve comes from one version.
Set-up copied from benchmarks/fast_bench.py at afb31c4: section A's Schlogl preparation (fv.load, the median-rate
walker x1, tau1, fv.set_scale(m, 8 tau1), generated kernel on the GPU) and section C unchanged: walkers spread evenly
over X = 85, 95, ..., 395 (32 levels x `per`), tau 0.25, seed 11, GPU time = fast_bench.run's best segment INCLUDING the
launch cost (o["seconds"]), CPU = CpuEngineG on all threads, best of 3 (1 above 2^20 walkers).

Sizes: per = 24, 48, 100, 200, 1000 (768 ... 32,000: the figure's old points), then doubling. It stops at the first of:
  GPU   the run raises a CUDA out-of-memory error, or free device memory < walkers x bytes_per_walker x 1.25;
  host  walkers x HOST_BYTES would exceed 60 % of the free host RAM (the host holds X, events, seeds, outputs);
and prints which limit it met, with the GPU's own limit projected from its free memory and bytes per walker.
CPU above CPU_MAX walkers is not timed (its throughput is flat by then; the figure carries its last value as the line).

No pass rule (a figure, not a claim); identity check: at 768 walkers the GPU ends in the same state as the CPU
(fingerprint of X and events), and the GPU's events at 6,400 and 32,000 are printed beside results_fast.txt's.
Run: python fig5_walkers.py   (FIG5_SMOKE=1: tau 0.02, sizes up to 2^16 walkers)
"""
import ctypes, hashlib, json, math, os, sys, time, traceback, warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common

HERE, PKG = _common.RESULTS, _common.ROOT
import numpy as np
import ezgillespz
assert os.path.abspath(ezgillespz.__file__).startswith(PKG), ezgillespz.__file__
from ezgillespz import network as nbm, compact_kernel as ck, codegen_kernel as cg
import fn_validate as fv
import fast_bench as fb

SMOKE = os.environ.get("FIG5_SMOKE") == "1"
HOST_BYTES = 96          # host bytes per walker, generous: X in/out, events, max_total, seeds, CPU copies
CPU_MAX = 1 << 25


def host_free():
    class MS(ctypes.Structure):
        _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                    ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
    s = MS(); s.l = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.avail, s.total


def fp(o):
    h = hashlib.sha256(); h.update(memoryview(np.ascontiguousarray(o["X"]).astype("int64"))); h.update(memoryview(np.ascontiguousarray(o["events"]).astype("int64")))
    return h.hexdigest()[:16]


def main():
    out = os.path.join(HERE, "results_fig5_walkers_smoke.txt" if SMOKE else "results_fig5_walkers.txt")
    say = nbm.Tee(out)
    from numba import cuda
    idx, names = nbm.pick_device(None)
    say("# fig5_walkers.py (release, 4 Dec 2026): Figure 5 out to the memory limit; package %s (%s); GPU %d: %s%s"
        % (PKG, os.popen('git -C "%s" rev-parse --short HEAD' % PKG).read().strip(), idx, names[idx], "  [SMOKE]" if SMOKE else ""))
    # ---- section A's preparation, Schlogl only (fast_bench.py lines 87-97, target 2000)
    m = fv.load("schlogl")
    a0 = m.propensities(m.x0)[0].sum()
    tau = (100.0 if SMOKE else 2000.0) / a0
    fv.set_scale(m, 8 * tau)
    cap = ck.capacity_for(min(m.ns, 150), m.ns, 2.0)
    pool = ck.CpuEngine5(m, cap).segment(np.tile(m.x0, (64, 1)), 41, 5 * tau, 2)["X"]
    rates = m.propensities(pool).sum(1)
    x1 = pool[np.argsort(rates)[len(rates) // 2]][None, :]
    tau1 = (100.0 if SMOKE else 2000.0) / float(m.propensities(x1).sum())
    eng = fv.make("generated", "gpu", m, cap)
    cpu = cg.CpuEngineG(m)
    cpu.segment(np.repeat(x1, 64, 0).astype(np.int32), 1, tau1 / 50, 1)
    bpw = eng.bytes_per_walker() if hasattr(eng, "bytes_per_walker") else None
    if SMOKE and os.environ.get("FIG5_TEST_BPW"):                   # smoke only: pretend walkers are large, to exercise the limit step
        bpw = int(os.environ["FIG5_TEST_BPW"])
    free0, total0 = cuda.current_context().get_memory_info()
    hfree0, htotal = host_free()
    gpu_limit = int(free0 / bpw) if bpw else None
    say("# scale for 8 tau1 (tau1 %.4g); GPU memory free %.2f of %.2f GB; bytes per walker on the GPU %s -> projected GPU limit %s walkers;"
        " host RAM free %.1f of %.1f GB" % (tau1, free0 / 2**30, total0 / 2**30, bpw, "{:,}".format(gpu_limit) if gpu_limit else "?", hfree0 / 2**30, htotal / 2**30))
    say("\n=== C (extended). Schlogl chain, walkers spread evenly over X = 85 ... 395, sorted by rate; GPU times include the launch")
    say("    walkers | fastest / mean rate | GPU: ms, million events/s, launches | CPU, all threads: ms, million events/s | GPU / CPU")
    levels = np.arange(85, 400, 10)
    pers = [24, 48, 100, 200, 1000]
    while pers[-1] * 32 < (1 << (16 if SMOKE else 31)):
        pers.append(pers[-1] * 2)
    tauC = 0.02 if SMOKE else 0.25
    rows, limit, last_cpu = [], None, None
    final = False
    while pers:
        per = pers.pop(0)
        n = 32 * per
        free, _ = cuda.current_context().get_memory_info()
        hfree, _ = host_free()
        if bpw and n * bpw * (1.0 if final else 1.25) > free:
            limit = "GPU memory: %s walkers need %.2f GB on the device (x1.25 margin), %.2f GB free" % ("{:,}".format(n), n * bpw * 1.25 / 2**30, free / 2**30)
            if not final:                                    # last step: the largest ensemble the free device memory holds
                final = True
                pers = [int(free / (bpw * 1.1)) // 32]
                say("    (doubling stopped: %s; trying the largest that fits, %s walkers)" % (limit, "{:,}".format(32 * pers[0])))
                limit = None
                continue
            break
        if n * (HOST_BYTES if n <= CPU_MAX else HOST_BYTES // 2) > 0.6 * hfree:
            limit = "host memory: %s walkers need ~%.1f GB on the host, %.1f GB free" % ("{:,}".format(n), n * HOST_BYTES / 2**30, hfree / 2**30); break
        X = np.repeat(levels, per)[:, None].astype(np.int32)
        try:
            o = fb.run(eng, X, 11, tauC, repeat=1 if n > (1 << 20) else 3)
        except Exception as e:
            if "OUT_OF_MEMORY" in repr(e).upper() or "out of memory" in repr(e).lower():
                limit = "GPU memory: CUDA out of memory at %s walkers (%r)" % ("{:,}".format(n), e); break
            raise
        ev = o["events"]; g = ev.sum() / o["seconds"] / 1e6
        if n <= CPU_MAX:
            oc = min((cpu.segment(X, 11 + q, tauC, 1) for q in range(1 if n > (1 << 20) else 3)), key=lambda q: q["seconds"])
            c = oc["events"].sum() / oc["seconds"] / 1e6; last_cpu = c
            cpu_cell = "%9.1f, %8.0f" % (1e3 * oc["seconds"], c)
            if n == 768:
                same = fp(o) == fp(cpu.segment(X, 11, tauC, o["chunks"]))       # same seed and the same launch split as the GPU's
                say("    (identity at 768 walkers, seed 11, %d launches: GPU end state %s the CPU's)" % (o["chunks"], "=" if same else "DIFFERS FROM"))
        else:
            c = None; cpu_cell = "%9s, %8s" % ("-", "-")
        say("    %11s | %8.2f | %10.1f, %8.0f, %4d | %s | %s"
            % ("{:,}".format(n), ev.max() / ev.mean(), 1e3 * o["seconds"], g, o["chunks"], cpu_cell, "%.2fx" % (g / c) if c else "(CPU %.0f)" % last_cpu))
        rows.append({"walkers": n, "gpu_s": o["seconds"], "gpu_events": int(ev.sum()), "gpu_Mev_s": g, "chunks": o["chunks"],
                     "empty_s": o["empty"], "cpu_Mev_s": c, "spread": float(ev.max() / ev.mean())})
        del X, o
    if limit is None and final:
        limit = "GPU memory: the largest ensemble that fits in the free device memory (free / (bytes per walker x 1.1)) ran"
    if limit is None:
        limit = "none met up to %s walkers (the size list ended)" % "{:,}".format(rows[-1]["walkers"])
    say("\nlargest ensemble run: %s walkers; stopped by: %s" % ("{:,}".format(rows[-1]["walkers"]) if rows else "-", limit))
    if rows:
        top = max(rows, key=lambda r: r["gpu_Mev_s"])
        say("GPU plateau: highest %.0f million events/s at %s walkers; last CPU %.0f million events/s" % (top["gpu_Mev_s"], "{:,}".format(top["walkers"]), last_cpu or 0))
    say("reference: results_fast.txt (c5719a9, RTX 5070 Ti): 6,400 walkers 7.0x, 32,000 walkers 31.5x; results_fast_small.txt 768 0.93x, 1,536 1.93x, 3,200 3.54x")
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump({"pkg": PKG, "gpu": names[idx], "bytes_per_walker": bpw, "gpu_free0": free0, "host_free0": hfree0, "rows": rows, "limit": limit}, f, indent=1)
    return 0


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    try:
        with np.errstate(over="ignore"):
            sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
