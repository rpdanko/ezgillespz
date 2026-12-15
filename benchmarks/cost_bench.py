"""
Where does the compact kernel spend an event on the GPU?

Two cuts through the same evolved ensembles:

  1. Stages. The kernel is run in four versions that stop each event earlier and earlier:
       clock            random numbers and the waiting time only
       + slot           ... and the choice of the species slot (block sums, then slots)
       + reaction       ... and the choice of the reaction inside that species' group
       full event       ... and the firing: counts, partners' rates, own rate, slot bookkeeping
     The first three leave the walker's state untouched, so they isolate what they add.

  2. Lockstep waiting. GPU threads run in groups of 32 that execute the same instructions together.
     Each ensemble is laid out with 1, 4 or all 32 walkers of every group alive (the others are
     empty and stop at once). If a group's step takes as long with 1 live walker as with 32,
     nothing is lost to waiting; if 32 take longer, the difference is threads waiting for each
     other's longer paths.

Each case is measured with few groups (64: the GPU is idle enough that the time per step of a group
shows directly) and with many (2,048: the GPU is saturated and total throughput shows).

Run:  python cost_bench.py        (writes results_cost.json / .txt in the results folder)

Each stage's engine is built after clearing the backend's kernel cache, and a run whose full event repeats the clock
stage's event counts stops with an error (22 Oct 2026: the cache had served the clock-only kernel to every stage).
"""
import argparse, json, math, os, sys, time, traceback, types
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
import numpy as np
import numba as nb
from numba import cuda
from _paths import ROOT, RESULTS
from ezgillespz import network as nbm
from ezgillespz import species_kernel as sk
from ezgillespz import compact_kernel as ck
from ezgillespz import _backend

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = ((0, "clock"), (1, "+ slot"), (2, "+ reaction"), (3, "full event"))


def staged_module(stage):
    """A copy of compact_kernel whose event loop stops after the given stage (3 = the kernel itself)."""
    if stage == 3:
        return ck
    src = open(ck.__file__.replace(".pyc", ".py")).read()
    cuts = (
        ("            s = s + GAMMA                         # preserve the historical 3-word/event stream; mix lazily\n", "after",
         "            if STAGE == 0:\n                mx = mx + (r ^ mix(s))\n                ev += 1\n                continue\n"),
        ("                    if sl < end:\n                        leaf = SID[i, sl]\n", "before",
         "                    if STAGE == 1:\n                        mx = mx + U(sl)\n                        ev += 1\n                        continue\n"),
        ("            # ---- phase 1: counts; a slot for each species that appears; presence bits\n", "before",
         "            if STAGE == 2:\n                mx = mx + U(j)\n                ev += 1\n                continue\n"),
    )
    for anchor, where, text in cuts:
        if src.count(anchor) != 1:
            raise RuntimeError("compact_kernel.py does not have the expected shape; cannot build the staged kernels")
        src = src.replace(anchor, anchor + text if where == "after" else text + anchor)
    mod = types.ModuleType("compact_stage%d" % stage)
    mod.__dict__["STAGE"] = stage
    mod.__dict__["__file__"] = ck.__file__
    mod.__dict__["__package__"] = ck.__package__   # keeps the relative imports working
    mod.__dict__["_SOURCE"] = src                    # variants (unsigned indices, layouts) are built from this source
    exec(compile(src, "compact_stage%d.py" % stage, "exec"), mod.__dict__)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="fceri_ji,fceri_gamma,egfr_net,multisite_phos,Motivating_example,metapop_sir_100")
    ap.add_argument("--model-dir", default=os.path.join(ROOT, "models"))
    ap.add_argument("--events", type=float, default=None)
    ap.add_argument("--pre-segments", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-launch-seconds", type=float, default=1.0)
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_cost.json"))
    args = ap.parse_args()
    say = nbm.Tee(os.path.splitext(args.out)[0] + ".txt")
    target_ev = args.events or (60.0 if args.smoke else 5000.0)
    pre = args.pre_segments if args.pre_segments is not None else (3 if args.smoke else 20)
    limit = args.max_launch_seconds
    group_counts = (2, 4) if args.smoke else (64, 2048)
    lives = (1, 4, 32)
    R = {"version": 1, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "numba": nb.__version__, "pre_segments": pre,
         "groups": list(group_counts), "models": {}}

    def save():
        with open(args.out, "w") as f:
            json.dump(R, f, indent=1, default=float)

    idx, names = nbm.pick_device(args.device)
    R["gpu"] = {"name": names[idx]}
    say("GPU %d: %s; numba %s" % (idx, names[idx], nb.__version__))
    say("Compact kernel, evolved ensembles. 'us per step': microseconds one lockstep group takes per event, measured with %d groups."
        % group_counts[0])
    say("'M ev/s': million events per second with %d groups (saturated)." % group_counts[1])
    mods = {st: staged_module(st) for st, _ in STAGES}

    for name in args.models.split(","):
        path = os.path.join(args.model_dir, name + ".net")
        if not os.path.exists(path):
            say("\n=== %s: file not found, skipped" % name); continue
        say("\n=== %s" % name)
        M = R["models"][name] = {}
        try:
            model = nbm.NetModel(open(path).read(), name)
            sd = 1000 * (sum(ord(ch) for ch in name) % 997)
            a0 = model.propensities(model.x0)[0].sum()
            tau = target_ev / a0
            for _ in range(6):
                peak, ev_mean = nbm.choose_scale(model, tau, 5)
                if ev_mean <= 0 or 0.7 <= ev_mean / target_ev <= 1.4:
                    break
                tau *= target_ev / ev_mean
            t_pre = tau * pre
            nbm.choose_scale(model, t_pre + 2 * tau, 5, lambda m_: sk.CpuEngine3(m_, 6))
            long3 = sk.CpuEngine3(model, 6)
            pool_n = 64 if args.smoke else 1024
            o = long3.segment(np.tile(model.x0, (pool_n, 1)), 41 + sd, t_pre, 4)
            if (o["events"] < 0).any():
                raise RuntimeError("fixed-point overflow while preparing the ensemble")
            pool = o["X"]
            tau_e = tau
            for _ in range(4):
                o = long3.segment(pool[:min(pool_n, 256)], 43 + sd, tau_e, 1)
                ev_e = float(o["events"].mean())
                if ev_e <= 0 or 0.7 <= ev_e / target_ev <= 1.4:
                    break
                tau_e *= target_ev / ev_e
            peak_e = float(o["max_total"].max()) / 2.0 ** model.scale_bits
            del long3
            model.set_scale(62 - 5 - int(math.ceil(math.log2(max(peak_e, 1e-300)))))
            cap = ck.capacity_for(int((pool > 0).sum(1).max()), model.ns, 3.0)
            L = sk.Layout3(model, 6)
            if int(L.Zc) != 0:
                say("    skipped: the model has reactions with no reactant, so an empty walker would not stay idle"); continue
            Xd = np.ascontiguousarray(np.vstack([pool, np.zeros((1, model.ns), pool.dtype)]))      # last row: an empty walker
            M.update({"species": model.ns, "reactions": model.nr, "slots": cap, "species_present": float((pool > 0).sum(1).mean()),
                      "events_per_walker": ev_e, "cases": []})
            say("    %d species, %d reactions; %.0f species present per walker; %d slots; about %.0f events per walker"
                % (model.ns, model.nr, M["species_present"], cap, ev_e))
            say("    %-12s | %s | %s" % ("stage", "   ".join("us per step, %2d live" % k for k in lives),
                                           "   ".join("M ev/s, %2d live" % k for k in lives)))
            for st, label in STAGES:
                # The backend caches compiled kernels by the engine's key, the device functions' names and a digest of
                # the tables; a staged copy shares all three with the kernel itself, so without this every stage after
                # the first ran the first stage's (clock-only) kernel: suite rtx5070ti_c5719a99a88c, 19 Oct 2026, all
                # four rows 0.4-0.5 us per step with the clock stage's event counts.
                _backend._CACHE.clear()
                eng = mods[st].GpuEngine5(model, cap)
                eng.segment(np.tile(model.x0, (64, 1)), 1, tau / 200, 1)                              # compile, warm up
                cells = {}
                for groups in group_counts:
                    n = groups * 32
                    for live in lives:
                        pos = np.arange(n) % 32
                        rows = np.where(pos < live, np.arange(n) % pool_n, pool_n)
                        o = eng.segment(Xd, 2, tau_e / 50, 1, rows=rows, dense_out=False)             # probe
                        if o["flag"] is not None:
                            raise RuntimeError("kernel flag %r" % o["flag"])
                        chunks = max(1, int(math.ceil(o["seconds"] * 50 * 1.5 / limit)))
                        o = eng.segment(Xd, 100 + groups + live + sd, tau_e, chunks, rows=rows, dense_out=False)
                        if o["flag"] is not None:
                            raise RuntimeError("kernel flag %r" % o["flag"])
                        ev = o["events"][pos < live]
                        rec = {"stage": st, "label": label, "groups": groups, "live": live, "seconds": o["seconds"], "launches": chunks,
                               "events": int(ev.sum()), "events_per_live_walker": float(ev.mean()),
                               "us_per_step": o["seconds"] / max(ev.mean(), 1.0) * 1e6, "events_per_s": ev.sum() / o["seconds"]}
                        M["cases"].append(rec); cells[(groups, live)] = rec
                        save()
                say("    %-12s | %s | %s" % (label, "   ".join("%20.2f" % cells[(group_counts[0], k)]["us_per_step"] for k in lives),
                                               "   ".join("%15.1f" % (cells[(group_counts[1], k)]["events_per_s"] / 1e6) for k in lives)))
                del eng
            clock_ev = {(c["groups"], c["live"]): c["events"] for c in M["cases"] if c["stage"] == 0}
            if all(clock_ev[(c["groups"], c["live"])] == c["events"] for c in M["cases"] if c["stage"] == 3):
                # The first three stages leave the state untouched; the full event changes it and so its event counts.
                raise RuntimeError("the full event fired exactly the clock stage's event counts in every case: "
                                   "the staged kernels were not rebuilt (kernel cache)")
            full = {(c["groups"], c["live"]): c for c in M["cases"] if c["stage"] == 3}
            g0, g1 = group_counts
            M["summary"] = {"step_32_over_1": full[(g0, 32)]["us_per_step"] / full[(g0, 1)]["us_per_step"],
                            "saturated_efficiency": full[(g1, 32)]["events_per_s"] / (32 * full[(g1, 1)]["events_per_s"])}
            say("    full event: a group's step takes %.2fx as long with 32 live walkers as with 1; saturated throughput with 32 live is %.0f%% of 32 times the 1-live figure"
                % (M["summary"]["step_32_over_1"], 100 * M["summary"]["saturated_efficiency"]))
        except Exception:
            M["error"] = traceback.format_exc()
            say("    FAILED: %s" % traceback.format_exc().strip().splitlines()[-1])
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
