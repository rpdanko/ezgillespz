"""One line per WESTPA run: the steady iterations (full ensemble, first iteration left out) of every run folder in RUNS.
Run folders are named <case>_<anything>, case one of f1, f100, e1, b01, x (bngsim) and nf1 (NFsim), as in the
recorded runs (results_westpa_compare.txt, first table).

  python summarise.py [RUNS]          (default: runs)
"""
import os, sys, json, io, contextlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wecmp_run as wr
RUNS = sys.argv[1] if len(sys.argv) > 1 else "runs"
names = {"f1": "FceRI x1", "f100": "FceRI x100", "e1": "EGFR x1", "b01": "BCR x0.1", "x": "gene switch (ExMISA)", "nf1": "FceRI x1"}
out = []
for r in sorted(os.listdir(RUNS)):
    run = os.path.join(RUNS, r)
    if not os.path.exists(os.path.join(run, "west.h5")):
        continue
    env = json.load(open(os.path.join(run, "env.json"))); workers = env["_workers"]
    with contextlib.redirect_stdout(io.StringIO()):
        rows = wr.report(run, workers)
    big = max(x["walkers"] for x in rows)
    st = [x for x in rows if x["n"] > 1 and x["walkers"] >= 0.9 * big]
    if not st:
        continue
    W = np.mean([x["walkers"] for x in st]); ev = np.mean([x["events"] / x["walkers"] for x in st]); tot = np.mean([x["total"] for x in st])
    rate = sum(x["events"] for x in st) / sum(x["total"] for x in st) / 1e6
    us = 1e6 * sum(x["seg"] for x in st) / sum(x["events"] for x in st)
    ovh = 1e3 * np.mean([(x["total"] - x["seg"] / workers) / x["walkers"] for x in st])
    out.append("%-22s %-7s %2d process(es) | %6.0f walkers | %5.0f events per segment | %7.2f s per iteration (%d iterations) | whole loop %6.3f million events/s | simulator alone %5.2f us per event | everything else %5.2f ms per walker"
               % (names[r.split("_")[0]], env["_prop"], workers, W, ev, tot, len(st), rate, us, ovh))
print("\n".join(out))
