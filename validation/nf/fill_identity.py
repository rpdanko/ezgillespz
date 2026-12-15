"""
Dictionary fill, one engine version against another: every model with local rate laws or energy patterns is run on
the lazy kernel (CPU, 64 walkers, fixed seeds, to t_end / 10 in 10 segments), and the result is fingerprinted: the
walkers' final species and counts, event counts, and every dictionary table the kernel reads. Run once with each
engine installed; the second run compares with the first's file.

Models: the corpus's and models/nf_energy.zip's (each tag once), plus four energy models whose dictionaries keep
growing (the speed/ and profile/ folders of nf_energy.zip; labelled by their research-folder paths so fingerprint
files from either place compare).

  python validation/nf/fill_identity.py --save fp_old.json        (old engine installed)
  python validation/nf/fill_identity.py --compare fp_old.json     (new engine installed)
"""
import os, sys, json, glob, hashlib, time, argparse, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
from _nfpaths import ROOT, RESULTS, corpus, energy, ref as ref_file
import numpy as np

PICK = ("en_", "energy_", "isingspin", "genetic_bistability_energy", "ft_energy", "ft_local_functions", "localfunc", "length_",
        "v17_", "Steric_v1", "combo_localfcn")


def fp(arrs):
    h = hashlib.sha256()
    for a in arrs:
        a = np.ascontiguousarray(np.asarray(a))
        h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()[:16]


EXTRA = [("xml_speed/ctx_x10/ctx_x10.xml", 4.0), ("xml_speed/chain_30/chain_30.xml", 3.0), ("xml_eprof/chain300.xml", 3.0),
         ("xml_eprof/chain300_g0.xml", 3.0)]                     # full t_end: dictionaries that keep growing


def extra_path(label):
    head, rest = label.split("/", 1)
    return os.path.join(energy(), {"xml_speed": "speed", "xml_eprof": "profile"}[head], rest)


def one(xml, t_end):
    from ezgillespz.nf import lazy_model as lz
    lm = lz.LazyRuleModel(xml); lm.auto_scale()
    C = max(32, 1 << (len(lm.x0) - 1).bit_length())
    eng = lz.LazyCpuEngine(lm, C, rules="incr", species="scan")
    SID, XC, N = eng.start(64)
    ev = np.zeros(64, np.int64)
    for k in range(10):
        o = eng.segment(SID, XC, N, 101 + k, t_end / 100.0, chunks=1, defer=True, budget=0)
        if o["flag"] is not None:
            return {"flag": str(o["flag"])}
        SID, XC, N = o["SID"], o["CNT"], o["N"]; ev += o["events"]
    return {"walkers": fp([SID, XC, N, ev]), "tables": fp(lm.static()), "events": int(ev.sum()),
            "reactions": int(lm.stats["reactions"]), "entries": int(lm.stats["entries"]), "rules": int(lm.R)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save"); ap.add_argument("--compare")
    args = ap.parse_args()
    import importlib.metadata as md
    t_end = json.load(open(ref_file("t_end.json")))
    out = {"rbe": md.version("rbe"), "models": {}}
    ref = json.load(open(args.compare)) if args.compare else None
    bad = 0
    jobs = []
    seen = set()
    for d in sorted(glob.glob(os.path.join(corpus(), "*")) + glob.glob(os.path.join(energy(), "*")), key=os.path.basename):
        tag = os.path.basename(d)
        xml = glob.glob(os.path.join(d, "*.xml"))
        if tag.startswith(PICK) and xml and tag not in seen:
            seen.add(tag)
            jobs.append((tag, xml[0], float(t_end.get(tag, 10.0))))
    jobs += [(x, extra_path(x), 10 * t) for x, t in EXTRA if os.path.exists(extra_path(x))]
    for tag, xml, te in jobs:
        t0 = time.perf_counter()
        try:
            r = one(xml, te)
        except Exception as e:
            r = {"error": ("%s: %s" % (type(e).__name__, e))[:120]}
        r["s"] = round(time.perf_counter() - t0, 1)
        out["models"][tag] = r
        msg = ""
        if ref:
            q = ref["models"].get(tag, {})
            same = all(q.get(k) == r.get(k) for k in ("walkers", "tables", "events", "reactions", "entries", "rules", "flag", "error"))
            bad += not same
            msg = "same" if same else "DIFFERENT (was %s)" % {k: q.get(k) for k in ("events", "reactions", "rules", "error")}
        print("%-50s %s %s" % (tag, {k: r[k] for k in r if k in ("events", "reactions", "rules", "error", "flag", "s")}, msg), flush=True)
    if args.save:
        json.dump(out, open(args.save, "w"), indent=1)
    if ref:
        print("rbe %s against %s: %s" % (out["rbe"], ref["rbe"], "ALL IDENTICAL" if bad == 0 else "%d DIFFER" % bad))


if __name__ == "__main__":
    main()
