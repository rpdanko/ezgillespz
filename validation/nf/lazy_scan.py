"""
Smoke test of the lazy (generate as you go) model on every corpus model whose network the engine reproduces exactly
(net_check.json status ok): a short CPU run from the seed species, which fills dictionary entries as walkers need
them. Failures here are errors the exhaustive network check cannot see (dictionary weights, kernel tables, rate
evaluation). Each model runs in its own process with a time limit; running out of time is reported, not a failure.

  python validation/nf/lazy_scan.py [--walkers 64] [--frac 0.05] [--limit 90] [--jobs N]
                                         (writes results_lazy_scan.txt and lazy_scan.json)
"""
import os, sys, json, glob, time, argparse, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
from _nfpaths import ROOT, RESULTS, corpus, ref

ONE = r'''
import sys, os, math, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, %(root)r)
from ezgillespz.nf import lazy_model as lz
lm = lz.LazyRuleModel(%(xml)r)
bits = lm.auto_scale()
C = max(32, 1 << (len(lm.x0) - 1).bit_length())
retries = 0
while True:
    eng = lz.LazyCpuEngine(lm, C, rules="incr", species="scan")
    SID, XC, N = eng.start(%(n)d)
    o = eng.segment(SID, XC, N, 5, %(t)r, chunks=1, defer=True, budget=0)
    if o["flag"] is not None and "cap" in str(o["flag"]) and C < 4096:
        C *= 2; continue
    if o["flag"] == "overflow" and retries < 40:      # the scripts' protocol: 3 bits coarser, run again
        bits -= 3; retries += 1; lm.set_scale(bits); continue
    break
print("RESULT " + json.dumps({"flag": None if o["flag"] is None else str(o["flag"]), "species": int(lm.ns),
                              "events": float(o["events"].mean()) if "events" in o else None, "scale": int(lm.scale_bits), "retries": retries,
                              "rounding": float(lm.rate_rounding)}))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--walkers", type=int, default=64)
    ap.add_argument("--frac", type=float, default=0.05, help="fraction of the model's t_end to simulate")
    ap.add_argument("--limit", type=float, default=90.0, help="seconds per model")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_lazy_scan.txt"))
    args = ap.parse_args()
    ok = json.load(open(ref("net_check.json")))
    t_end = json.load(open(ref("t_end.json"))) if os.path.exists(ref("t_end.json")) else {}
    tags = sorted(t for t, v in ok.items() if v.get("status") == "ok" and (not args.names or any(s in t for s in args.names)))
    jobs = []
    for tag in tags:
        xs = sorted(glob.glob(os.path.join(corpus(), tag, "*.xml")))
        if xs:
            jobs.append((tag, xs[0], float(t_end.get(tag) or 10.0) * args.frac))
    log = open(args.out, "w")

    def say(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    say("lazy scan %s: %d models, %d walkers, %.0f%% of t_end, %d at a time, %.0f s limit each"
        % (time.strftime("%Y-%m-%d %H:%M"), len(jobs), args.walkers, 100 * args.frac, args.jobs, args.limit))
    env = dict(os.environ, RAYON_NUM_THREADS="1", NUMBA_NUM_THREADS="1", PYTHONWARNINGS="ignore")
    tmp = tempfile.mkdtemp(prefix="lazy_scan_")
    out, running = {}, []
    t0 = time.time()

    def reap():
        for item in list(running):
            tag, p, ts, fo, fe = item
            if p.poll() is None and time.time() - ts < args.limit:
                continue
            if p.poll() is None:
                p.kill(); p.wait(); out[tag] = {"status": "time"}
            else:
                fo.seek(0); fe.seek(0); so, se = fo.read(), fe.read()
                line = [l for l in so.splitlines() if l.startswith("RESULT ")]
                if p.returncode == 0 and line:
                    r = json.loads(line[-1][7:]); r["status"] = "ok" if r["flag"] is None else "flag"; out[tag] = r
                else:
                    msg = [l for l in se.strip().splitlines() if l.strip()]
                    out[tag] = {"status": "error", "why": (msg[-1] if msg else "exit %s" % p.returncode)[:300]}
            out[tag]["seconds"] = round(time.time() - ts, 1)
            fo.close(); fe.close()
            running.remove(item)
            s = out[tag]
            if s["status"] != "ok":
                say("  %-50s %-5s %s" % (tag, s["status"], s.get("why", s.get("flag", ""))))
            if len(out) % 50 == 0:
                say("  ... %d of %d done (%.0f s)" % (len(out), len(jobs), time.time() - t0))

    for i, (tag, xml, t) in enumerate(jobs):
        while len(running) >= args.jobs:
            reap(); time.sleep(0.05)
        code = ONE % {"root": ROOT, "xml": xml, "n": args.walkers, "t": t}
        fo = open(os.path.join(tmp, "%d.out" % i), "w+", encoding="utf-8", errors="replace")
        fe = open(os.path.join(tmp, "%d.err" % i), "w+", encoding="utf-8", errors="replace")
        running.append((tag, subprocess.Popen([sys.executable, "-c", code], stdout=fo, stderr=fe, text=True, env=env), time.time(), fo, fe))
    while running:
        reap(); time.sleep(0.05)
    c = {}
    for v in out.values():
        c[v["status"]] = c.get(v["status"], 0) + 1
    say("lazy scan: %d models in %.0f s: %s" % (len(out), time.time() - t0, c))
    json.dump(out, open(os.path.join(RESULTS, "lazy_scan.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
