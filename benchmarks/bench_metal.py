"""Benchmark every supported Metal engine against the CPU and compare walkers.

Run:  .venv/bin/python benchmarks/bench_metal.py [--walkers N] [--events N]

Requires Metal even on systems that also have CUDA. Writes text and JSON results under
EZGILLESPZ_RESULTS (default: the repository's results directory).
"""

import argparse
import json
import os
import platform
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ezgillespz as gg                                                   # noqa: E402
from ezgillespz import _metal                                             # noqa: E402

MODELS = [("exmisa", "ExMISA gene switch"), ("erk_activation", "ERK activation"),
          ("Motivating_example", "Motivating example"), ("birth_death", "Birth-death"),
          ("fceri_ji", "FcεRI (ji)"), ("egfr_net", "EGFR"),
          ("multisite_phos", "Multisite phosphorylation"), ("fceri_gamma", "FcεRI (γ)")]
KINDS = ("generated", "compact", "species-centred", "reaction-centred")
SEED = 7
COVERAGE_GAPS = ({"surface": "root-rule", "status": "not_run",
                  "reason": "Not a make_engine network kind; Metal root-rule identity checks remain separately unqualified."},)


def backend_name():
    return "Metal (%s)" % _metal.device_name() if _metal.is_available() else "none"


def rate(out):
    """Million events per second."""
    return out["events"].sum() / 1e6 / max(out["seconds"], 1e-9)


def _same(c, g):
    """Fraction numerator: walkers matching in both final state and event count."""
    return ((c["X"] == g["X"]).all(axis=1) & (c["events"] == g["events"]))


def _write_json_record(path, record, append=False):
    with open(path, "a" if append else "w") as f:
        json.dump(record, f)
        f.write("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walkers", type=int, default=8192)
    ap.add_argument("--events", type=float, default=2000.0)
    ap.add_argument("--repeats", type=int, default=5, help="paired warmed samples per engine (default: 5)")
    ap.add_argument("--models", default="", help="comma-separated subset of the models above")
    ap.add_argument("--append", action="store_true", help="append to the text and JSONL result files")
    args = ap.parse_args()

    wanted = set(x.strip() for x in args.models.split(",") if x.strip()) if args.models else None
    unknown = (wanted or set()) - {name for name, _ in MODELS}
    if unknown:
        ap.error("unknown model(s): " + ", ".join(sorted(unknown)))
    if args.walkers < 1 or args.events <= 0 or args.repeats < 1:
        ap.error("--walkers, --events, and --repeats must be positive")
    if not _metal.is_available():
        print("Metal benchmark requires an available Metal device")
        return 1

    lines = []
    records = []
    skips = list(COVERAGE_GAPS)
    failures = 0

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say("ezgillespz benchmark - %s, %d walkers per segment, ~%g events per walker"
        % (backend_name(), args.walkers, args.events))
    say("%s, Python %s, numpy %s" % (platform.platform(), sys.version.split()[0], np.__version__))
    say()
    say("%-28s %9s %15s %12s %12s %9s %11s"
        % ("network", "reactions", "engine", "CPU M ev/s", "Metal M ev/s", "speedup", "identical"))
    say("-" * 100)
    for gap in COVERAGE_GAPS:
        say("coverage not run: %s (%s)" % (gap["surface"], gap["reason"]))

    for name, label in MODELS:
        if wanted and name not in wanted:
            continue
        try:
            m = gg.load_net(name)
        except Exception as e:
            say("%-28s skipped (%s)" % (label, e))
            failures += 1
            continue
        tau = gg.prepare(m, args.events)
        for kind in KINDS:
            if kind == "species-centred" and getattr(m, "has_functions", False):
                skips.append({"model": name, "engine": kind, "status": "skipped",
                              "reason": "engine does not support this functional model"})
                say("%-28s %9d %15s skipped (functional model)" % (label, m.nr, kind))
                continue
            if kind == "generated" and m.nr > 400:
                skips.append({"model": name, "engine": kind, "status": "skipped",
                              "reason": "generated compile budget is 400 reactions"})
                say("%-28s %9d %15s skipped (compile budget)" % (label, m.nr, kind))
                continue
            try:
                cpu = gg.make_engine(m, kind, "cpu")
                eng = gg.make_engine(m, kind, "metal")
                if getattr(eng.backend, "name", None) != "metal":
                    raise RuntimeError("engine did not resolve to Metal")
                n = args.walkers
                cap = eng.bytes_per_walker() if hasattr(eng, "bytes_per_walker") else 0
                if cap and n * cap > (2 << 30):
                    n = max(1024, int((2 << 30) // cap))
                X = gg.tile(m.x0, n)
                cpu.segment(X[:64], SEED, tau)                      # JIT / compile, not timed
                cpu.segment(X, SEED, tau)                           # warm CPU path
                eng.segment(X, SEED, 0.0, 1)                        # compile the kernel, not timed
                samples = []
                for _ in range(args.repeats):
                    c = cpu.segment(X, SEED, tau)
                    g = eng.segment(X, SEED, tau)
                    samples.append({"cpu_seconds": float(c["seconds"]),
                                    "metal_seconds": float(g["seconds"]),
                                    "cpu_events_per_second": float(c["events"].sum() / max(c["seconds"], 1e-9)),
                                    "metal_events_per_second": float(g["events"].sum() / max(g["seconds"], 1e-9)),
                                    "identical_fraction": float(_same(c, g).mean())})
                cpu_rates = [s["cpu_events_per_second"] / 1e6 for s in samples]
                metal_rates = [s["metal_events_per_second"] / 1e6 for s in samples]
                ratios = [mg / cg if cg else None for cg, mg in zip(cpu_rates, metal_rates)]
                cpu_rate = float(np.median(cpu_rates))
                metal_rate = float(np.median(metal_rates))
                speedup = float(np.median([r for r in ratios if r is not None])) if any(r is not None for r in ratios) else None
                identical = float(np.median([s["identical_fraction"] for s in samples]))
                records.append({"model": name, "label": label, "reactions": int(m.nr),
                                "engine": kind, "walkers": int(n), "tau": float(tau),
                                "cpu_events_per_second": float(cpu_rate * 1e6),
                                "metal_events_per_second": float(metal_rate * 1e6),
                                "speedup": speedup,
                                "identical_fraction": identical,
                                "samples": samples})
                speedup_text = "%8.1fx" % speedup if speedup is not None else "%8s" % "n/a"
                say("%-28s %9d %15s %12.1f %12.1f %s %10.2f%%"
                    % (label, m.nr, kind, cpu_rate, metal_rate, speedup_text, 100 * identical))
            except Exception as e:
                say("%-28s %9d %15s  failed: %s" % (label, m.nr, kind, str(e)[:70]))
                failures += 1
        say()

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    result_dir = os.environ.get("EZGILLESPZ_RESULTS", os.path.join(here, "results"))
    path = os.path.join(result_dir, "bench_metal.txt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a" if args.append else "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\nwrote %s" % path)
    json_path = os.path.join(result_dir, "bench_metal.jsonl")
    _write_json_record(json_path, {"backend": "metal", "device": _metal.device_name(),
                                   "python": sys.version.split()[0], "numpy": np.__version__,
                                   "walkers_requested": args.walkers, "events_requested": args.events,
                                   "repeats": args.repeats, "results": records,
                                   "skips": skips, "failures": failures}, append=args.append)
    print("wrote %s" % json_path)
    return 1 if failures or not records else 0


if __name__ == "__main__":
    raise SystemExit(main())
