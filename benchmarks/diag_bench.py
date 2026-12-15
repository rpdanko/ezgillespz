"""
Diagnostic: why is the species-centred GPU kernel slower from evolved states than from the start?

Two explanations are possible, and this script separates them:
  1. Walker diversity. GPU threads run in lockstep groups of 32. At the start every walker is in nearly
     the same state, so a group's threads take the same paths. Evolved walkers differ, so each group
     pays for the longest path among its threads.
  2. The evolved state itself costs more per event on the GPU, even when all walkers are alike.

Every ensemble below has the same size and runs one segment of about the same number of events:
  start               every walker at the model's initial state
  distinct            walkers evolved independently (all different)                 -> diversity + evolved state
  copies of one       every walker a copy of one evolved walker (three choices)     -> evolved state only
  groups of 32        each lockstep group starts as 32 copies of one evolved walker;
                      groups differ from each other                                  -> diversity between groups only
  siblings, adjacent  the "groups of 32" ensemble one segment later, order kept      -> what a weighted-ensemble
  siblings, shuffled  the same walkers in random order                                  run could arrange by sorting
Each run is timed in tenths of the segment, to show how fast copies drift apart.

Run:  python diag_bench.py        (writes results_diag.json / .txt in the results folder)
"""
import argparse, json, math, os, sys, time, traceback
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
import numpy as np
import numba as nb
from numba import cuda
from _paths import ROOT, RESULTS
from ezgillespz import network as nbm
from ezgillespz import species_kernel as sk

HERE = os.path.dirname(os.path.abspath(__file__))
F = np.float32


class Overflow(Exception):
    pass


class Run:
    """One ensemble on the GPU, kept on the device so it can be advanced launch by launch."""

    def __init__(self, eng, invs, X, seed):
        # Launched through the engine's backend kernels (ezgillespz._backend), exactly as GpuEngine3.segment launches
        # them. The engine has had no _init / _walk / dev attributes since the backend interface (Metal port), so the
        # old direct launches failed with AttributeError on every model (engine_bench 4.8).
        L = eng.L; n = len(X); be = eng.backend
        self.eng, self.invs, self.n, self.be = eng, invs, n, be
        self.dX = be.to_device(np.ascontiguousarray(X, dtype=np.int32))
        self.dP = be.device_array((n, L.nwords + L.nsw), np.uint64)
        self.dB = be.device_array((n, L.ns), np.uint64)
        self.dW = be.device_array((n, L.nnodes), np.uint64)
        self.dS = be.to_device(sk.seeds_for(n, seed))
        self.dEV = be.to_device(np.zeros(n, np.int64)); self.dMX = be.to_device(np.zeros(n, np.uint64))
        self.dC = be.to_device(np.zeros((1, 1), np.int32))
        self.arrays = dict(X=self.dX, P=self.dP, B=self.dB, W=self.dW, S=self.dS, EV=self.dEV, MX=self.dMX, CNT=self.dC)
        self.blocks = (n + eng.tpb - 1) // eng.tpb
        be.synchronize()
        eng._kernels.launch_init(self.blocks, eng.tpb, dict(X=self.dX, P=self.dP, B=self.dB, W=self.dW),
                                 eng._scalars(n, 0.0, False))
        be.synchronize()

    def launch(self, dt):
        """One kernel launch of length dt. Returns its duration; the flag check afterwards is not timed."""
        eng = self.eng
        sc = eng._scalars(self.n, float(dt), False)          # invs comes from the model's scale, as in segment()
        t0 = time.perf_counter()
        eng._kernels.launch_walk(self.blocks, eng.tpb, self.arrays, sc)
        self.be.synchronize()
        el = time.perf_counter() - t0
        self.total = self.events()
        return el

    def events(self):
        ev = self.dEV.copy_to_host()
        if (ev < 0).any():                                   # checked after every launch, so at most one flag per walker
            if (ev < sk.BADSEL // 2 + sk.BADSEL // 4).any():
                raise RuntimeError("species-centred kernel on GPU: a selection ran off its list")
            raise Overflow()
        return int(ev.sum())

    def advance(self, T, limit):
        """Run for time T in launches that adapt to about half the launch limit. Returns seconds."""
        t, dt, total = 0.0, T / 400.0, 0.0
        while t < T * (1 - 1e-12):
            step = min(dt, T - t)
            el = self.launch(step); total += el; t += step
            dt = step * min(4.0, max(0.25, 0.5 * limit / max(el, 1e-4)))
        return total

    def state(self):
        return self.dX.copy_to_host()


def measure(eng, invs, X, seed, tau, parts, limit):
    """One segment in `parts` equal pieces, each timed. Returns [(events, seconds)], final counts."""
    r = Run(eng, invs, X, seed)
    sub, prev, series = 1, 0, []
    for k in range(parts):
        el = 0.0
        for _ in range(sub):
            el += r.launch(tau / parts / sub)
        ev = r.total
        series.append((ev - prev, el)); prev = ev
        if el / sub > limit:
            sub *= 2
    X1 = r.state()
    del r
    return series, X1


def rate(series):
    return sum(e for e, _ in series) / max(sum(s for _, s in series), 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="fceri_ji,fceri_gamma,metapop_sir_100,multisite_phos,egfr_net,exmisa")
    ap.add_argument("--model-dir", default=os.path.join(ROOT, "models"))
    ap.add_argument("--walkers", type=int, default=None)
    ap.add_argument("--events", type=float, default=None)
    ap.add_argument("--pre-segments", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-launch-seconds", type=float, default=1.0)
    ap.add_argument("--gpu-memory-fraction", type=float, default=0.6)
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_diag.json"))
    args = ap.parse_args()
    say = nbm.Tee(os.path.splitext(args.out)[0] + ".txt")
    target_ev = args.events or (60.0 if args.smoke else 5000.0)
    pre = args.pre_segments if args.pre_segments is not None else (3 if args.smoke else 20)
    parts = 3 if args.smoke else 10
    limit = args.max_launch_seconds
    nthreads = nb.config.NUMBA_NUM_THREADS
    R = {"version": 1, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "numba": nb.__version__, "numpy": np.__version__,
         "cpu_threads": nthreads, "pre_segments": pre, "models": {}}

    def save():
        with open(args.out, "w") as f:
            json.dump(R, f, indent=1, default=float)

    idx, names = nbm.pick_device(args.device)
    try:
        free, total = cuda.current_context().get_memory_info()
        free_gb = free / 2 ** 30
    except Exception:
        free_gb = 4.0
    R["gpu"] = {"name": names[idx], "memory_free_GB": free_gb}
    say("GPU %d: %s, %.1f GB free; numba %s; CPU threads %d" % (idx, names[idx], free_gb, nb.__version__, nthreads))
    say("Lockstep groups are 32 consecutive walkers. Rates are million events per second.")

    for name in args.models.split(","):
        path = os.path.join(args.model_dir, name + ".net")
        if not os.path.exists(path):
            say("\n=== %s: file not found, skipped" % name); continue
        say("\n=== %s" % name)
        M = R["models"][name] = {}
        try:
            model = nbm.NetModel(open(path).read(), name)
            model.headroom_bits = 5
            sd = 1000 * (sum(ord(ch) for ch in name) % 997)

            def process():
                n = args.walkers or (128 if args.smoke else 32768)
                a0 = model.propensities(model.x0)[0].sum()
                tau = target_ev / a0
                for _ in range(6):
                    peak, ev_mean = nbm.choose_scale(model, tau, model.headroom_bits)
                    if ev_mean <= 0 or 0.7 <= ev_mean / target_ev <= 1.4:
                        break
                    tau *= target_ev / ev_mean
                bits_start = model.scale_bits
                bpw = sk.Layout3(model, 6).bytes_per_walker()
                while n > 1024 and n * bpw > free_gb * 2 ** 30 * args.gpu_memory_fraction:
                    n //= 2
                n -= n % 32
                t_pre = tau * pre
                # ---- evolve n independent walkers on the GPU, at a scale that covers the whole approach
                nbm.choose_scale(model, t_pre + 2 * tau, model.headroom_bits, lambda m_: sk.CpuEngine3(m_, 6))
                eng = sk.GpuEngine3(model, 6); invs = F(2.0 ** -model.scale_bits)
                eng.segment(np.tile(model.x0, (64, 1)), 1, tau / 200, 1)                      # compile, warm up
                r = Run(eng, invs, np.tile(model.x0, (n, 1)), 41 + sd)
                secs = r.advance(t_pre, limit)
                ev_pre = r.total; Xe = r.state()
                del r
                say("    %d species, %d reactions; %d walkers (%.1f KB each); evolved for %d segments on the GPU: %.0f events per walker, %.1f s, %.1f M events/s"
                    % (model.ns, model.nr, n, bpw / 1024.0, pre, ev_pre / n, secs, ev_pre / secs / 1e6))
                long3 = sk.CpuEngine3(model, 6)
                tau_e = tau
                for _ in range(4):
                    o = long3.segment(Xe[:min(n, 256)], 43 + sd, tau_e, 1)
                    if (o["events"] < 0).any():
                        raise Overflow()
                    ev_e = float(o["events"].mean())
                    if ev_e <= 0 or 0.7 <= ev_e / target_ev <= 1.4:
                        break
                    tau_e *= target_ev / ev_e
                peak_e = float(o["max_total"].max()) / 2.0 ** model.scale_bits
                bits_e = 62 - model.headroom_bits - int(math.ceil(math.log2(max(peak_e, 1e-300))))
                del long3, eng
                M.update({"species": model.ns, "reactions": model.nr, "walkers": n, "tau": tau, "tau_evolved": tau_e,
                          "evolve_events_per_walker": ev_pre / n, "species_present_start": float((model.x0 > 0).sum()),
                          "species_present_evolved": float((Xe > 0).sum(1).mean()), "ensembles": {}})
                say("    species present per walker: %.0f at the start, %.0f evolved" % (M["species_present_start"], M["species_present_evolved"]))
                say("    %-34s %9s %9s %9s %10s   %s" % ("ensemble", "overall", "1st tenth", "last", "ev/walker", "each tenth of the segment"))

                def run(label, key, eng, invs, X, seed, rtau):
                    series, X1 = measure(eng, invs, X, seed, rtau, parts, limit)
                    rs = [e / max(s, 1e-9) / 1e6 for e, s in series]
                    M["ensembles"][key] = {"label": label, "events_per_s": rate(series), "series_M_per_s": rs,
                                           "events_per_walker": sum(e for e, _ in series) / len(X), "seconds": sum(s for _, s in series)}
                    say("    %-34s %9.1f %9.1f %9.1f %10.0f   %s" % (label, rate(series) / 1e6, rs[0], rs[-1],
                        M["ensembles"][key]["events_per_walker"], " ".join("%.0f" % v for v in rs)))
                    save()
                    return X1

                # ---- start
                model.set_scale(bits_start)
                eng = sk.GpuEngine3(model, 6); invs = F(2.0 ** -model.scale_bits)
                run("start", "start", eng, invs, np.tile(model.x0, (n, 1)), 100 + sd, tau)
                del eng
                # ---- evolved
                model.set_scale(bits_e)
                eng = sk.GpuEngine3(model, 6); invs = F(2.0 ** -model.scale_bits)
                run("distinct", "distinct", eng, invs, Xe, 101 + sd, tau_e)
                for c, k in enumerate((0, n // 3, 2 * n // 3)):
                    run("copies of one walker (#%d)" % (c + 1), "copies%d" % c, eng, invs, np.tile(Xe[k], (n, 1)), 110 + c + sd, tau_e)
                Xg = np.repeat(Xe[:n // 32], 32, axis=0)
                Xs = run("groups of 32 copies", "groups32", eng, invs, Xg, 120 + sd, tau_e)
                run("siblings one segment on, adjacent", "siblings_adjacent", eng, invs, Xs, 121 + sd, tau_e)
                perm = np.random.default_rng(5 + sd).permutation(n)
                run("siblings one segment on, shuffled", "siblings_shuffled", eng, invs, np.ascontiguousarray(Xs[perm]), 121 + sd, tau_e)
                # ---- the same kernel on CPU, for reference
                cpu3 = sk.CpuEngine3(model, 6)
                cpu3.segment(np.tile(model.x0, (8, 1)), 1, tau / 50, 1)
                n_cpu = min(n, 64 if args.smoke else 1024)
                M["cpu"] = {}
                for label, key, X in (("distinct", "distinct", Xe[:n_cpu]), ("copies of one walker (#1)", "copies0", np.tile(Xe[0], (n_cpu, 1)))):
                    o = cpu3.segment(X, 7 + sd, tau_e, 1)
                    if (o["events"] < 0).any():
                        raise Overflow()
                    M["cpu"][key] = o["events"].sum() / o["seconds"]
                say("    same kernel on CPU, %d threads, %d walkers: distinct %.1f, copies of one walker %.1f"
                    % (nthreads, n_cpu, M["cpu"]["distinct"] / 1e6, M["cpu"]["copies0"] / 1e6))
                del eng

            for attempt in range(4):
                try:
                    process(); break
                except (Overflow, OverflowError):
                    model.headroom_bits += 6
                    say("    total rate exceeded the fixed-point range; retrying with %d bits of headroom" % model.headroom_bits)
                    for k in list(M):
                        del M[k]
            else:
                raise RuntimeError("fixed-point overflow even with %d bits of headroom" % model.headroom_bits)
        except Exception:
            M["error"] = traceback.format_exc()
            say("    FAILED: %s" % traceback.format_exc().strip().splitlines()[-1])
        save()

    say("\nSummary (million events per second on the GPU, one segment each)")
    say("    %-16s %8s %9s %9s %10s %10s %10s | %s" % ("model", "start", "distinct", "copies", "groups32", "sib. adj.", "sib. shuf.", "CPU distinct / copies"))
    for name, M in R["models"].items():
        E = M.get("ensembles", {})
        if "siblings_shuffled" not in E:
            continue
        g = lambda k: E[k]["events_per_s"] / 1e6
        cp = np.mean([g("copies%d" % c) for c in range(3)])
        say("    %-16s %8.0f %9.0f %9.0f %10.0f %10.0f %10.0f | %.0f / %.0f" % (name, g("start"), g("distinct"), cp, g("groups32"),
            g("siblings_adjacent"), g("siblings_shuffled"), M.get("cpu", {}).get("distinct", 0) / 1e6, M.get("cpu", {}).get("copies0", 0) / 1e6))
    save()
    say("\nWrote %s" % args.out)


if __name__ == "__main__":
    try:
        with np.errstate(over="ignore"):
            code = main() or 0
    except Exception:
        tb = traceback.format_exc()
        print(tb)
        with open(os.path.join(RESULTS, "error_log.txt"), "w") as f:
            f.write(tb)
        print("The diagnostic stopped with an error; the message above was saved to error_log.txt")
        code = 1
    sys.exit(code)
