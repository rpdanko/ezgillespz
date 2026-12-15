"""
Energy models: our engine (GPU and CPU, network-free) against bngsim's SSA on the network BioNetGen generated.

Models in models/nf_energy.zip, speed/<name>/ (<name>.xml, .net, .bngl): the two-sided binding model en_context_both at 70 to
70,000 molecules (ctx_x1 .. ctx_x1000; the binding constant scaled as by volume, so the network stays at 8 species and
the events per trajectory grow), its mass-action twin at 7,000 (ctx_plain_x100: the cost of energy), and the two-hop
chain at 30 monomers (chain_30). BioNetGen 2 took 111 s to generate chain_30's network and did not finish chain_60's
in 150 s, so larger chains are left out (their networks are the bottleneck of the network route).

Each model: trajectories to t_end per hour on the whole machine. Ours: speed_bench's timing (a cold pass that fills the
dictionary and compiles, then a warm pass). bngsim: run_replicates on every core, as many replicates as take about
--bngsim-s seconds (after a probe). bngsim compiles its propensities with a C compiler if it finds one; without one
it interprets them (slower), which the table notes.

  python validation/nf/energy_speed.py [exact names ...] [--walkers 16384] [--cpu-walkers 4096] [--bngsim-s 60]
                                                        (writes results_energy_speed.txt and energy_speed.json to results/)
"""
import os, sys, re, glob, json, math, time, argparse, subprocess, warnings, io, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
from _nfpaths import ROOT, RESULTS, energy
import speed_bench


def t_end_of(bngl):
    m = re.findall(r"t_end\s*=>\s*([0-9.eE+-]+)", open(bngl).read())
    return float(m[0]) if m else 10.0


def net_size(net):
    t = open(net).read()
    blk = lambda n: len(re.search(r"begin %s\n(.*?)end %s" % (n, n), t, re.S).group(1).strip().splitlines())
    return blk("species"), blk("reactions")


def probe_rate(xml, t_end):
    """Events per walker per unit time, from a short CPU run (for the timing's first segment length)."""
    import numpy as np
    from ezgillespz.nf import lazy_model as lz
    lm = lz.LazyRuleModel(xml); lm.auto_scale()
    e = lz.LazyCpuEngine(lm, max(32, 1 << (len(lm.x0) - 1).bit_length()), rules="incr", species="scan")
    S = e.start(16); tau = t_end / 200.0; ev = 0.0; t = 0.0
    for k in range(20):
        o = e.segment(*S, 5 + k, tau, chunks=1, defer=True, budget=0)
        S = (o["SID"], o["CNT"], o["N"]); ev += float(np.asarray(o["events"], np.float64).sum()); t += tau
        if ev > 2e4:
            break
    return max(ev / 16 / t, 1e-9)


def bngsim_rate(net, t_end, target_s, procs):
    """(trajectories per hour on every core, replicates, seconds, propensities compiled or interpreted)."""
    import bngsim
    buf = io.StringIO()
    with warnings.catch_warnings(record=True) as w, contextlib.redirect_stderr(buf), contextlib.redirect_stdout(buf):
        warnings.simplefilter("always")
        model = bngsim.Model.from_net(net)
        sim = bngsim.Simulator(model, method="ssa")
        R = procs
        t0 = time.perf_counter(); sim.run_replicates(R, t_span=(0.0, t_end), n_points=2, seed=3, num_processors=procs); dt = time.perf_counter() - t0
        while dt < target_s / 4 and R < 1_000_000:                         # grow to about target_s
            R = int(min(1_000_000, max(2 * R, R * target_s / max(dt, 1e-3))))
            R = max(procs, (R // procs) * procs)
            t0 = time.perf_counter(); sim.run_replicates(R, t_span=(0.0, t_end), n_points=2, seed=4, num_processors=procs); dt = time.perf_counter() - t0
    text = buf.getvalue() + " ".join(str(x.message) for x in w)
    mode = "interpreted" if "compile failed" in text or "No C compiler" in text else "compiled"
    return R / dt * 3600.0, R, dt, mode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--walkers", type=int, default=16384)
    ap.add_argument("--cpu-walkers", type=int, default=4096)
    ap.add_argument("--warm", type=float, default=20.0)
    ap.add_argument("--cpu", type=float, default=15.0)
    ap.add_argument("--bngsim-s", type=float, default=60.0)
    ap.add_argument("--limit", type=float, default=600.0)
    ap.add_argument("--no-gpu", dest="gpu", action="store_false")
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_energy_speed.txt"))
    args = ap.parse_args()
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        except Exception:
            pass
    procs = os.cpu_count() or 1
    log = open(args.out, "w")

    def say(s=""):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    say("Energy speed %s: our engine (GPU %d walkers, CPU %d walkers) against bngsim SSA on BioNetGen's network, all %d cores"
        % (time.strftime("%Y-%m-%d %H:%M"), args.walkers, args.cpu_walkers, procs))
    say("traj/h = trajectories to t_end per hour on the whole machine. Ours includes no network generation; bngsim's network")
    say("generation (BioNetGen 2) is not timed here either: chain_30 took 111 s, chain_60 did not finish in 150 s.")
    say("%-16s %5s %6s %9s | %9s %9s | %9s %9s | %9s %-11s | %8s %8s" % ("model", "spec", "rxns", "ev/traj", "GPU ev/s", "GPU tr/h",
                                                                         "CPU ev/s", "CPU tr/h", "bngsim tr/h", "(propens.)", "GPU/bngs", "CPU/bngs"))
    res = {}
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    for d in sorted(glob.glob(os.path.join(energy(), "speed", "*"))):
        name = os.path.basename(d)
        if args.names and name not in args.names:
            continue
        xml, net, bngl = (os.path.join(d, name + x) for x in (".xml", ".net", ".bngl"))
        T = t_end_of(bngl); ns, nr = net_size(net)
        r = {"t_end": T, "species": ns, "reactions": nr}
        try:
            lam = probe_rate(xml, T)
            A = {"xml": xml, "t_end": T, "ev_rate": lam, "walkers": args.walkers, "cpu_walkers": args.cpu_walkers, "lanes": 8, "core": 0,
                 "cold": 60.0, "warm": args.warm, "cpu_cold": 30.0, "cpu_warm": args.cpu, "gpu": args.gpu, "cpu": True}
            p = subprocess.run([sys.executable, "-c", speed_bench.CHILD % {"root": ROOT, "args": json.dumps(A)}], capture_output=True,
                               text=True, timeout=args.limit, env=env)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
            if not line:
                msg = [l for l in p.stderr.strip().splitlines() if l.strip()]
                raise RuntimeError((msg[-1] if msg else "exit %s" % p.returncode)[:300])
            r.update(json.loads(line[-1][7:]))
        except Exception as e:
            r["error"] = str(e)[:300]
        g, c = r.get("gpu") or {}, r.get("cpu") or {}
        meas = [x for x in (g, c) if x.get("events_per_traj") and x.get("t")]
        evt = max(meas, key=lambda x: x["t"])["events_per_traj"] if meas else None
        tph = lambda evs: evs * 3600.0 / evt if evs and evt else None
        g_t, c_t = tph(g.get("ev_per_s")), tph(c.get("ev_per_s"))
        try:
            b_t, R, dt, mode = bngsim_rate(net, T, args.bngsim_s, procs)
            r["bngsim"] = {"traj_per_hour": b_t, "replicates": R, "s": dt, "propensities": mode}
        except Exception as e:
            b_t, mode = None, "error: %s" % str(e)[:80]
            r["bngsim"] = {"error": str(e)[:300]}
        r.update({"events_per_traj": evt, "traj_per_hour": {"gpu": g_t, "cpu": c_t, "bngsim": b_t}})
        res[name] = r
        f = speed_bench.fmt
        ratio = lambda a, b: ("%.3gx" % (a / b)) if a and b else "-"
        say("%-16s %5d %6d %9s | %9s %9s | %9s %9s | %11s %-11s | %8s %8s%s" % (name, ns, nr, f(evt), f(g.get("ev_per_s")), f(g_t),
            f(c.get("ev_per_s")), f(c_t), f(b_t), mode, ratio(g_t, b_t), ratio(c_t, b_t),
            ("  [error: %s]" % r["error"]) if r.get("error") else "".join("  [%s %s]" % (k, (r.get(k) or {}).get("flag")) for k in ("gpu", "cpu") if (r.get(k) or {}).get("flag"))))
        json.dump(res, open(os.path.join(RESULTS, "energy_speed.json"), "w"), indent=1)
    e, p = res.get("ctx_x100", {}), res.get("ctx_plain_x100", {})
    ge, gp = (e.get("gpu") or {}).get("ev_per_s"), (p.get("gpu") or {}).get("ev_per_s")
    if ge and gp:
        say()
        say("Cost of energy on the GPU (ctx_x100 against its mass-action twin): %.3g against %.3g events/s (%.2fx); kernel rules %s against %s"
            % (ge, gp, gp / ge, e.get("rules_final"), p.get("rules_final")))
    say("Finished %s." % time.strftime("%Y-%m-%d %H:%M"))


if __name__ == "__main__":
    main()
