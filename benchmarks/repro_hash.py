"""
Reproducibility fingerprints: does every device produce the same walkers, bit for bit, from the same seeds?

For each model and kernel, an ensemble starts from the model's initial state and runs a few chained segments with
fixed seeds. After each segment the final counts and event counts of every walker are hashed (SHA-256). Because the
reaction choice is exact integer arithmetic and the waiting time's -ln is integer-only, the hashes should be the same
on every NVIDIA GPU and on every CPU (docs/RESULTS.md, implementation guide §3.4). A single differing walker changes
the hash.

The segment length and fixed-point scale come from gg.prepare() the first time (the reference run). A later run given
--reference reuses the reference's walkers, events, segments, tau and scale exactly, rather than recomputing them,
because tau is a float derived from a pilot run and a last-bit difference between machines would change every walker
without saying anything about the kernels. Whether prepare() itself agreed is reported separately.

Typical use:
    python benchmarks/repro_hash.py --devices cpu,gpu --out results/repro_rtx5060.json          # the reference
    python benchmarks/repro_hash.py --devices cpu,gpu --reference repro_rtx5060.json --out ...   # on another machine
    python benchmarks/repro_hash.py --compare a.json b.json c.json                             # compare saved runs

gstore (ezgillespz.nf.gstore, the graph store for local rule-based models): --gstore names corpus models
(default ft_tlbr,edg_branched_polymer); each runs `segments` launches of a fixed length (2 / the smallest unary rate
constant, no pilot) from the model's seeds, variants base and base+coop, and hashes the state the law is about plus
the seed stream (ST, PR, CX, CS, the image lists, D_r, EV, S). They appear as "gstore:<model>" with kernels
"gstore" / "gstore+coop" and compare like every other case. --gstore "" skips them.

Exit status: 0 if every comparison made agreed, 1 if any differed, 2 on errors. With --reference, a model, kernel or
graph-store case that the run would make and the reference does not hold is listed as NOT PINNED and is a failure
(exit 1) unless --allow-unpinned: a case the reference lacks was never compared (review of 6 Dec 2026).
"""
import argparse, hashlib, json, os, sys, time, traceback
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
from _paths import ROOT, RESULTS
import numpy as np

# model -> kernels to fingerprint ("auto": every kernel that supports the model at a sensible cost)
DEFAULT_MODELS = ("birth_death,exmisa,erk_activation,Motivating_example,metapop_sir_100,toggle2_fn,fceri_ji_fn,"
                  "fceri_ji,egfr_net,multisite_phos,fceri_gamma")
GENERATED_MAX_REACTIONS = 400        # compile time grows with the network (metapop_sir_100, 600: ~2 min)
REACTION_CENTRED_MAX = 4000          # memory per walker grows with the dependency graph
GSTORE_MODELS = "ft_tlbr,edg_branched_polymer"
GSTORE_VARIANTS = {"gstore": "base", "gstore+coop": "base+coop"}
GSTORE_ARRAYS = ("ST", "PR", "CX", "CS", "MK", "NIMG", "DD", "EV", "S")   # + IMG / IPOS (images, ipos_full): the law's state


def write_atomic(path, text, encoding=None, tries=6, wait=0.05):
    """Write `text` to `path` through a temporary file in the same folder and os.replace, retrying OSError.

    On Windows, opening a file for writing (or replacing it) can fail with EINVAL / EACCES for a moment while another
    process holds it open (a virus scan or the indexer after the previous write); a run lost a case
    to one such error. The temporary file means a reader never sees a half-written file. Raises the last OSError
    if every try fails."""
    tmp = "%s.tmp%d" % (path, os.getpid())
    for i in range(tries):
        try:
            with open(tmp, "w", encoding=encoding) as f:
                f.write(text)
            os.replace(tmp, path)
            return
        except OSError:
            if i == tries - 1:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                raise
            time.sleep(wait * 2 ** i)


def kernels_for(model, wanted):
    if wanted != "auto":
        return wanted.split(",")
    ks = []
    if model.nr <= GENERATED_MAX_REACTIONS:
        ks.append("generated")
    ks.append("compact")
    if not model.has_functions:
        ks.append("species-centred")
        if model.nr <= REACTION_CENTRED_MAX:
            ks.append("reaction-centred")
    return ks


def fingerprint(X, events):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X, dtype="<i4").tobytes())
    h.update(np.ascontiguousarray(events, dtype="<i8").tobytes())
    return h.hexdigest()


def run_case(gg, model, kind, device, walkers, segments, tau):
    eng = gg.make_engine(model, kind, device)
    X = gg.tile(model.x0, walkers)
    hashes, events, seconds = [], 0, 0.0
    for s in range(segments):
        o = eng.segment(X, 1000 * s + 17, tau)
        ev = np.asarray(o["events"])
        if (ev < 0).any():
            return {"error": "walker flagged (events < 0) in segment %d: min %d" % (s, int(ev.min()))}
        X = np.ascontiguousarray(o["X"])
        hashes.append(fingerprint(X, ev))
        events += int(ev.sum()); seconds += float(o["seconds"])
    return {"sha256": hashes[-1], "per_segment": hashes, "events": events, "seconds": seconds}


def gstore_xml(name):
    import glob
    sys.path.insert(0, os.path.join(ROOT, "validation", "nf"))
    import _nfpaths
    return glob.glob(os.path.join(_nfpaths.corpus(), name + "_*", name + ".xml"))[0]


def gstore_fingerprint(e):
    h = hashlib.sha256()
    for k in GSTORE_ARRAYS:
        a = getattr(e, k)
        h.update(np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<")).tobytes())
    h.update(np.ascontiguousarray(e.img_full(), dtype="<i4").tobytes())
    h.update(np.ascontiguousarray(e.ipos_full(), dtype="<i4").tobytes())
    return h.hexdigest()


def run_gstore_case(gm, variant, device, walkers, segments, tau):
    from ezgillespz.nf import gstore
    e = gstore.Engine(gm, n=walkers, seed=17, device=device, variant=variant)
    hashes, seconds = [], 0.0
    for s in range(segments):
        t0 = time.perf_counter()
        e.run(tau)
        seconds += time.perf_counter() - t0
        if e.flags():
            return {"error": "walker flagged in segment %d: %d walkers" % (s, e.flags())}
        hashes.append(gstore_fingerprint(e))
    return {"sha256": hashes[-1], "per_segment": hashes, "events": int(e.EV.sum()), "seconds": seconds}


def compare(runs, say):
    """Every model/kernel present more than once (any run, any device): the same final hash everywhere?
    The first column that has the case is the reference for its row."""
    cols = [(r["label"], d) for r in runs for d in r["devices"]]
    keys = sorted({k for r in runs for k in r["results"]})
    bad = n = 0
    say("\n%-34s %s" % ("model/kernel", "  ".join("%-15s" % ("%s:%s" % c)[-15:] for c in cols)))
    for k in keys:
        hs = [runs[i]["results"].get(k, {}).get(d) for i, r in enumerate(runs) for d in r["devices"]]
        have = [h for h in hs if h]
        if len(have) < 2:
            continue
        n += 1
        ref = have[0]
        same = all(h == ref for h in have)
        bad += not same
        say("%-34s %s%s" % (k, "  ".join("%-15s" % ((h[:12] + ("  " if h == ref else " ≠")) if h else "-") for h in hs),
                            "" if same else "   <-- DIFFERS"))
    say("\n%d cases compared across %d runs (%d run/device columns): %s"
        % (n, len(runs), len(cols), "all identical" if bad == 0 else "%d DIFFER" % bad))
    return bad


def label_of(R, path):
    g = (R.get("env") or {}).get("gpu") or {}
    d = (g.get("numba_devices") or [{}])
    name = (R.get("env") or {}).get("site", {}).get("HPC_TAG") or (d[0].get("name") if d and d[0] else None)
    return name or os.path.splitext(os.path.basename(path))[0]


def flatten(R, path):
    """One run file -> {"label", "devices", "results": {"model/kernel": {device: sha256}}}."""
    out, devs = {}, []
    for m, M in R.get("models", {}).items():
        for k, K in M.get("kernels", {}).items():
            for d, D in K.items():
                if "sha256" in D:
                    out.setdefault("%s/%s" % (m, k), {})[d] = D["sha256"]
                    if d not in devs:
                        devs.append(d)
    return {"label": label_of(R, path), "devices": devs, "results": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=DEFAULT_MODELS)
    ap.add_argument("--kernels", default="auto", help="comma-separated, or auto")
    ap.add_argument("--devices", default="cpu,gpu")
    ap.add_argument("--walkers", type=int, default=4096)
    ap.add_argument("--events", type=float, default=2000.0, help="target events per walker per segment")
    ap.add_argument("--segments", type=int, default=3)
    ap.add_argument("--reference", default=None, help="a previous run: reuse its settings, tau and scale; compare")
    ap.add_argument("--allow-unpinned", action="store_true",
                    help="with --reference: cases the reference does not hold are listed, not a failure")
    ap.add_argument("--compare", nargs="+", default=None, help="only compare these saved runs, then exit")
    ap.add_argument("--gstore", default=GSTORE_MODELS, help='corpus models for the graph store ("" to skip)')
    ap.add_argument("--smoke", action="store_true", help="tiny sizes, for testing the script (e.g. on the CUDA simulator)")
    ap.add_argument("--out", default=os.path.join(RESULTS, "repro_hash.json"))
    args = ap.parse_args()

    log_lines = []

    def say(*a):
        line = " ".join(str(x) for x in a)
        print(line, flush=True); log_lines.append(line)

    if args.compare:
        runs = [flatten(json.load(open(p)), p) for p in args.compare]
        sys.exit(1 if compare(runs, say) else 0)

    import ezgillespz as gg
    import env_report

    ref = json.load(open(args.reference)) if args.reference else None
    unpinned = []                     # cases this run would make that the reference does not hold (T7)
    if ref:
        S = ref["settings"]
        walkers, events, segments = S["walkers"], S["events"], S["segments"]
        unpinned += ["model %s" % m for m in args.models.split(",") if m and m not in ref["models"]]
        models = [m for m in args.models.split(",") if m in ref["models"]] if args.models != DEFAULT_MODELS else list(ref["models"])
        models = [m for m in models if not m.startswith("gstore:")]      # the graph store's cases run below (--gstore)
    else:
        walkers, events, segments = (8, 30.0, 2) if args.smoke else (args.walkers, args.events, args.segments)
        models = [m for m in args.models.split(",") if m]          # --models "": only the gstore cases
    devices = args.devices.split(",")
    if "gpu" in devices and not gg.gpu_available():
        say("no GPU visible: running the CPU only"); devices = [d for d in devices if d != "gpu"]

    R = {"version": 1, "settings": {"walkers": walkers, "events": events, "segments": segments, "devices": devices,
                                    "reference": os.path.abspath(args.reference) if args.reference else None},
         "env": env_report.collect(gpu="gpu" in devices), "models": {}}
    out_dir = os.path.dirname(os.path.abspath(args.out)); os.makedirs(out_dir, exist_ok=True)

    def save(final=False):
        # checkpoints after each case: a failed write is a warning, never a case error (the final save writes it
        # all); the final save raises
        try:
            write_atomic(args.out, json.dumps(R, indent=1))
            write_atomic(os.path.splitext(args.out)[0] + ".txt", "\n".join(log_lines) + "\n",
                         encoding="utf-8")   # U+2260 in DIFFERS lines
        except OSError as e:
            if final:
                raise
            print("  (checkpoint save failed, written at the end: %s)" % e, flush=True)

    say("repro_hash: %d walkers, ~%g events per segment, %d segments; devices %s; commit %s"
        % (walkers, events, segments, ",".join(devices), R["env"]["git"].get("commit", "?")[:12]))
    errors = 0
    for name in models:
        M = R["models"][name] = {"kernels": {}}
        try:
            model = gg.load_net(name)
            tau = gg.prepare(model, events)
            M.update({"reactions": model.nr, "species": model.ns, "prepare_tau": tau, "prepare_scale_bits": model.scale_bits})
            if ref:
                rm = ref["models"][name]
                M["prepare_matches_reference"] = (tau == rm["tau"] and model.scale_bits == rm["scale_bits"])
                if model.scale_bits != rm["scale_bits"]:
                    model.set_scale(rm["scale_bits"])
                tau = rm["tau"]
            M["tau"], M["scale_bits"] = tau, model.scale_bits
            say("\n=== %s (%d species, %d reactions): tau %.6g, scale 2^%d%s" % (
                name, model.ns, model.nr, tau, model.scale_bits,
                "" if not ref else ("; prepare() agrees with the reference" if M["prepare_matches_reference"]
                                    else "; prepare() differs from the reference here, the reference's values are used")))
            kinds = [k for k in kernels_for(model, args.kernels)
                     if not ref or k in ref["models"][name]["kernels"]]
            if ref:
                unpinned += ["%s / %s" % (name, k) for k in kernels_for(model, args.kernels)
                             if k not in ref["models"][name]["kernels"]]
            for kind in kinds:
                K = M["kernels"][kind] = {}
                for dev in devices:
                    try:
                        K[dev] = run_case(gg, model, kind, dev, walkers, segments, tau)
                    except Exception as e:
                        K[dev] = {"error": traceback.format_exc()}
                    D = K[dev]
                    if "error" in D:
                        errors += 1
                        say("  %-17s %-4s ERROR %s" % (kind, dev, D["error"].strip().splitlines()[-1]))
                        continue
                    notes = []
                    if dev != devices[0] and "sha256" in K.get(devices[0], {}):
                        notes.append("= %s" % devices[0] if D["sha256"] == K[devices[0]]["sha256"] else "≠ %s  <-- DIFFERS" % devices[0])
                    if ref:
                        r = ref["models"][name]["kernels"].get(kind, {}).get(dev) or next(
                            (v for v in ref["models"][name]["kernels"].get(kind, {}).values() if "sha256" in v), None)
                        if r and "sha256" in r:
                            D["matches_reference"] = D["sha256"] == r["sha256"]
                            notes.append("= reference" if D["matches_reference"] else "≠ reference  <-- DIFFERS")
                    say("  %-17s %-4s %s  %12d events  %7.2f s  %s" % (kind, dev, D["sha256"][:16], D["events"],
                                                                      D["seconds"], "  ".join(notes)))
                save()
        except Exception:
            M["error"] = traceback.format_exc(); errors += 1
            say("  FAILED: %s" % M["error"].strip().splitlines()[-1])
        save()

    # the graph store (ezgillespz.nf.gstore): corpus XML models, fixed-length launches, base and base+coop
    gnames = [m for m in args.gstore.split(",") if m]
    if ref:
        unpinned += ["model gstore:%s" % m for m in gnames if "gstore:" + m not in ref["models"]]
        gnames = [m for m in gnames if "gstore:" + m in ref["models"]]
    for name in gnames:
        key = "gstore:" + name
        M = R["models"][key] = {"kernels": {}}
        try:
            from ezgillespz.nf import gstore
            gm = gstore.GStoreModel(gstore_xml(name))
            tau = 2.0 / min(r.rate[1] for r in gm.source.rules if r.order == 1)
            if ref:
                tau = ref["models"][key]["tau"]
            M.update({"model_id": gm.model_id, "tau": tau, "scale_bits": gm.bits, "molecules": gm.NM,
                      "version": gstore.VERSION.split(":")[0]})
            say("\n=== %s (%d molecules, %d rules): tau %.6g, scale 2^%d" % (key, gm.NM, gm.R, tau, gm.bits))
            for kind, variant in GSTORE_VARIANTS.items():
                if ref and kind not in ref["models"][key]["kernels"]:
                    unpinned.append("%s / %s" % (key, kind))
                    continue
                K = M["kernels"][kind] = {}
                for dev in devices:
                    try:
                        K[dev] = run_gstore_case(gm, variant, dev, walkers, segments, tau)
                    except Exception:
                        K[dev] = {"error": traceback.format_exc()}
                    D = K[dev]
                    if "error" in D:
                        errors += 1
                        say("  %-17s %-4s ERROR %s" % (kind, dev, D["error"].strip().splitlines()[-1]))
                        continue
                    notes = []
                    first = K.get(devices[0], {})
                    if dev != devices[0] and "sha256" in first:
                        notes.append("= %s" % devices[0] if D["sha256"] == first["sha256"] else "≠ %s  <-- DIFFERS" % devices[0])
                    base = M["kernels"].get("gstore", {}).get(dev, {})
                    if kind != "gstore" and "sha256" in base:
                        notes.append("= gstore" if D["sha256"] == base["sha256"] else "≠ gstore  <-- DIFFERS")
                    if ref:
                        r = ref["models"][key]["kernels"].get(kind, {}).get(dev) or next(
                            (v for v in ref["models"][key]["kernels"].get(kind, {}).values() if "sha256" in v), None)
                        if r and "sha256" in r:
                            D["matches_reference"] = D["sha256"] == r["sha256"]
                            notes.append("= reference" if D["matches_reference"] else "≠ reference  <-- DIFFERS")
                    say("  %-17s %-4s %s  %12d events  %7.2f s  %s" % (kind, dev, D["sha256"][:16], D["events"],
                                                                      D["seconds"], "  ".join(notes)))
                save()
        except Exception:
            M["error"] = traceback.format_exc(); errors += 1
            say("  FAILED: %s" % M["error"].strip().splitlines()[-1])
        save()

    # summary: within this run (devices) and against the reference
    within = [(m, k) for m, M in R["models"].items() for k, K in M.get("kernels", {}).items()
              if len([d for d in K.values() if "sha256" in d]) > 1]
    differ_within = [(m, k) for m, k in within if len({d["sha256"] for d in R["models"][m]["kernels"][k].values() if "sha256" in d}) > 1]
    vs_ref = [d.get("matches_reference") for M in R["models"].values() for K in M.get("kernels", {}).values()
              for d in K.values() if "matches_reference" in d]
    say("\nSummary: %d cases on more than one device here, %d differ" % (len(within), len(differ_within)))
    if ref:
        say("         %d comparisons with the reference, %d differ" % (len(vs_ref), vs_ref.count(False)))
    if unpinned:
        say("         %d cases NOT PINNED (not in the reference, so not compared%s): %s"
            % (len(unpinned), "; allowed by --allow-unpinned" if args.allow_unpinned else "; a failure without --allow-unpinned",
               ", ".join(unpinned)))
    if errors:
        say("         %d errors" % errors)
    R["summary"] = {"cases_multi_device": len(within), "differ_within": ["%s/%s" % x for x in differ_within],
                    "reference_comparisons": len(vs_ref), "reference_differ": vs_ref.count(False), "errors": errors,
                    "unpinned": unpinned}
    say("Wrote %s" % args.out); save(final=True)
    bad_unpinned = bool(unpinned) and not args.allow_unpinned
    sys.exit(2 if errors else (1 if (differ_within or False in vs_ref or bad_unpinned) else 0))


if __name__ == "__main__":
    main()
