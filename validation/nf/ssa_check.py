"""
Statistical check of the network-free kernel (lazy_model, generate as you go) against exact network SSA (bngsim on
the network BioNetGen generated) for small feature models: every observable's mean at several times.

For each model: our kernel runs N walkers from the seed species (CPU engine, rules "incr", or the GPU engine with
--gpu), bngsim runs M replicates of the network; z = (mean ours - mean bngsim) / sqrt(var/N + var/M) per observable
and time. Pass: no |z| above 4 and the rms of z below 2 (z is about N(0, 1) if the two agree, but the
rows are strongly correlated (one observable at five times, observables that move together), so the rms of a few
rows scatters widely; observables that are constant, or identical in both, are skipped). A model with TotalRate
rules is not compared with the network (BioNetGen's networks ignore the keyword); use --nfsim.

  python ssa_check.py [model-name-substring ...] [--walkers 4000] [--ref 2000] [--times 5] [--gpu]
                                                       (writes results_ssa_check.txt and ssa_check.json)
"""
import os, sys, re, glob, json, math, time, argparse, traceback, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
from _nfpaths import ROOT, RESULTS, corpus, ref, energy
import numpy as np


T_END = json.load(open(ref("t_end.json"))) if os.path.exists(ref("t_end.json")) else {}   # each model's simulate t_end


def t_end_of(bngl):
    m = re.findall(r"t_end\s*=>\s*([0-9.eE+-]+)", open(bngl, errors="replace").read())
    return float(m[0]) if m else 10.0


def ours(xml, n, times, seed=11, gpu=False, C=32):
    """Our kernel's observables at the given times. The fixed-point scale starts at lm.auto_scale(); a walker whose
    rates leave the 64-bit range stops with the overflow flag, and the whole run is repeated 3 bits coarser (the
    per-rule shift keeps small constants exact at any scale; fixed-point-rates.md)."""
    from ezgillespz.nf import lazy_model as lz
    lm = lz.LazyRuleModel(xml)
    bits = lm.auto_scale()
    C = max(C, 1 << (len(lm.x0) - 1).bit_length())
    names = list(lm.eng.observable_names())
    no = len(names)
    out = np.zeros((len(times), n, no))
    ev = np.zeros(n)
    for attempt in range(40):
        eng = (lz.LazyGpuEngine(lm, C, rules="incr", lanes=8, species="scan", tail=0) if gpu else lz.LazyCpuEngine(lm, C, rules="incr", species="scan"))
        SID, XC, N = eng.start(n)
        t_prev, redo = 0.0, None
        ev[:] = 0
        for k, t in enumerate(times):
            if t > t_prev:
                o = eng.segment(SID, XC, N, seed + 7919 * k, t - t_prev, chunks=1, defer=True, budget=0)
                if o["flag"] is not None:
                    redo = str(o["flag"])
                    break
                SID, XC, N = o["SID"], o["CNT"], o["N"]
                ev += o["events"]
            W = np.asarray(lm.eng.observable_values(0)).reshape(lm.ns, no) if no else np.zeros((lm.ns, 0))
            mask = np.arange(SID.shape[1])[None, :] < N[:, None]
            for j in range(no):
                out[k, :, j] = (np.where(mask, XC, 0) * W[np.where(mask, SID, 0), j]).sum(1)
            t_prev = t
        if redo is None:
            return names, out, ev, lm
        if "cap" in redo:
            C *= 2
        elif redo == "overflow":
            bits -= 3
            lm.set_scale(bits)
        else:
            raise RuntimeError("flag %s" % redo)
    raise RuntimeError("no scale or capacity worked (last flag %s)" % redo)


def reference(net, m, times, seed=1):
    import bngsim
    model = bngsim.Model.from_net(net)
    sim = bngsim.Simulator(model, method="ssa")
    pts = [0.0] + list(times)
    res = sim.run_replicates(m, t_span=(0.0, times[-1]), n_points=len(pts), seed=seed, num_processors=os.cpu_count() or 1)
    res = res if isinstance(res, list) else [res]
    names = list(res[0].observable_names)
    tt = np.asarray(res[0].time)
    idx = [int(np.argmin(np.abs(tt - t))) for t in times]
    obs = np.array([np.asarray(r.observables)[idx, :] for r in res])        # replicate x time x observable
    return names, np.transpose(obs, (1, 0, 2))


def _find_nfsim():
    try:
        import tools_bench
        return tools_bench.find_nfsim()
    except Exception:
        return "/usr/local/lib/python3.13/dist-packages/bionetgen/bng-linux/bin/NFsim"


NFSIM = _find_nfsim()


def _nfsim_one(job):
    import subprocess, tempfile
    xml, T, steps, seed = job
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "o.gdat")
        subprocess.run([NFSIM, "-xml", xml, "-o", out, "-sim", repr(float(T)), "-oSteps", str(steps), "-seed", str(seed), "-cb", "-bscb"],
                       capture_output=True, text=True, cwd=d)
        lines = open(out).read().splitlines()
    names = lines[0].lstrip("#").split()[1:]
    return names, np.array([[float(x) for x in l.split()] for l in lines[1:] if l.strip()])


def reference_nfsim(xml, m, times, seed=1):
    """NFsim's own program (-cb -bscb), m runs: the observables at the given (equally spaced) times."""
    from concurrent.futures import ProcessPoolExecutor
    steps = len(times)
    with ProcessPoolExecutor(os.cpu_count() or 1) as ex:
        res = list(ex.map(_nfsim_one, [(xml, times[-1], steps, seed + 7 * k) for k in range(m)], chunksize=16))
    names = res[0][0]
    tt = res[0][1][:, 0]
    idx = [int(np.argmin(np.abs(tt - t))) for t in times]
    obs = np.array([r[1][idx, 1:] for r in res])
    return names, np.transpose(obs, (1, 0, 2))


def compare(names_o, o, names_r, r):
    rows = []
    for j, nm in enumerate(names_o):
        if nm not in names_r:
            continue
        jr = names_r.index(nm)
        for k in range(o.shape[0]):
            a, b = o[k, :, j], r[k, :, jr]
            va, vb = a.var(ddof=1), b.var(ddof=1)
            se = math.sqrt(va / len(a) + vb / len(b))
            if se == 0:
                rows.append((nm, k, a.mean(), b.mean(), 0.0 if a.mean() == b.mean() else float("inf")))
                continue
            rows.append((nm, k, a.mean(), b.mean(), (a.mean() - b.mean()) / se))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--walkers", type=int, default=4000)
    ap.add_argument("--ref", type=int, default=2000)
    ap.add_argument("--times", type=int, default=5)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--nfsim", action="store_true", help="NFsim as the reference (TotalRate, which networks ignore)")
    ap.add_argument("--energy", action="store_true", help="the energy-pattern models (models/nf_energy.zip) instead of the corpus")
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_ssa_check.txt"))
    args = ap.parse_args()
    if os.environ.get("NUMBA_ENABLE_CUDASIM") == "1":
        from ezgillespz.nf import coop_rule_kernel
        coop_rule_kernel.install_simulator_warp_functions()
    cases = []
    root = energy() if args.energy else corpus()
    pat = os.path.join(root, "*", "*.xml") if args.nfsim else os.path.join(root, "*", "net", "*.net")
    for net in sorted(glob.glob(pat)):
        d = os.path.dirname(net) if args.nfsim else os.path.dirname(os.path.dirname(net)); tag = os.path.basename(d)
        if args.names and not any(s in tag for s in args.names):
            continue
        if not args.names and not args.energy and not tag.startswith(("ft_", "edg_", "combo_")):
            continue
        name = os.path.splitext(os.path.basename(net))[0]
        cases.append((tag, os.path.join(d, name + ".xml"), net, os.path.join(d, name + ".bngl")))
    log = open(args.out, "a")
    def say(s):
        print(s); log.write(s + "\n"); log.flush()
    say("SSA check %s: %d walkers (%s) against %d %s runs" % (time.strftime("%Y-%m-%d %H:%M"), args.walkers, "GPU" if args.gpu else "CPU", args.ref, "NFsim" if args.nfsim else "bngsim"))
    summary = {}
    for tag, xml, net, bngl in cases:
        try:
            T = T_END.get(tag) or (t_end_of(bngl) if os.path.exists(bngl) else 10.0)
            times = [T * (k + 1) / args.times for k in range(args.times)]
            t0 = time.time()
            if not args.nfsim:
                from ezgillespz.nf import rbengine
                if any(r.ratelaw.get("totalrate") for r in rbengine.Model(xml).rules):
                    say("  %-44s n/a: TotalRate rules (the network ignores the keyword; checked against NFsim with --nfsim)" % tag)
                    summary[tag] = {"ok": None, "why": "TotalRate"}
                    continue
            no, o, ev, lm = ours(xml, args.walkers, times, gpu=args.gpu)
            t1 = time.time()
            nr, r = reference_nfsim(xml, args.ref, times) if args.nfsim else reference(net, args.ref, times)
            t2 = time.time()
            rows = compare(no, o, nr, r)
            zs = np.array([z for *_, z in rows if np.isfinite(z) and z != 0.0])
            inf = [x for x in rows if not np.isfinite(x[4])]
            zmax = float(np.abs(zs).max()) if len(zs) else 0.0
            rms = float(np.sqrt((zs ** 2).mean())) if len(zs) else 0.0
            ok = zmax <= 4.0 and rms <= 2.0 and not inf
            worst = max(rows, key=lambda x: abs(x[4]) if np.isfinite(x[4]) else 1e9) if rows else None
            say("  %-44s %s  %3d means, rms z %.2f, max |z| %.2f%s | species %d, events/walker %.0f | ours %.1f s, bngsim %.1f s%s"
                % (tag, "pass" if ok else "FAIL", len(rows), rms, zmax, (" (%s at t%d: %.4g vs %.4g)" % (worst[0], worst[1], worst[2], worst[3])) if worst else "",
                   lm.ns, ev.mean(), t1 - t0, t2 - t1, ("  NONFINITE %s" % inf[:2]) if inf else ""))
            summary[tag] = {"ok": ok, "rms": rms, "zmax": zmax, "n": len(rows)}
        except Exception as e:
            msg = traceback.format_exc().strip().splitlines()[-1][:200]
            say("  %-44s skipped: %s" % (tag, msg))
            summary[tag] = {"ok": None, "why": msg}
    n_ok = sum(1 for v in summary.values() if v.get("ok")); n_bad = sum(1 for v in summary.values() if v.get("ok") is False)
    say("  %d pass, %d fail, %d skipped" % (n_ok, n_bad, len(summary) - n_ok - n_bad))
    json.dump(summary, open(os.path.join(RESULTS, "ssa_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
