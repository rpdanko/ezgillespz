"""
Networks made by the package (nf.bngl_net) against BioNetGen 2's, model by model.

Both networks are loaded (NetModel) and compared as models: the same species up to the order their molecules are written
in, the same starting amounts, fixed species and observables (weight on every species), and for every pair of reactants
and products the same total propensity in several random states - which takes in rate constants, factors, functions and
the counting of alike reactants. Species or reactions on one side only are differences.

  python validation/nf/bngl_net_check.py <folder of name/name.bngl> [--every K] [--offset J] [--only text]
                                         [--procs P] [--cap seconds] [--own-nets]

BioNetGen's network is made from the text our reader is given. --own-nets: use name.net where it lies beside the .bngl
instead (much faster; it must have been made from the same rules). Results per model: SAME; DIFFERS; LEFT (the reader
gives it to BioNetGen, a network that its generate_network cuts off among them); GROWING / SLOW (ours / BioNetGen's not
finished in --cap seconds); REFUSED (BioNetGen, or the loader, refuses it). Exit code 1 if any DIFFERS or fails.
"""
import argparse, collections, glob, os, re, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import _nfpaths                                         # noqa: F401
from ezgillespz import bngl
from ezgillespz.network import NetModel
from ezgillespz.nf import bngl_net, bngl_reader, rbengine as rb


def described(m, states, order):
    """(reactants, products) -> propensities in the states; every species named by its canonical key."""
    out = collections.defaultdict(lambda: np.zeros(len(states)))
    for s, x in enumerate(states):
        a = m.propensities(x[order].astype(np.int32))[0]
        for j in range(m.nr):
            out[tuple(sorted(m.key[i] for i in m.reactants[j])), tuple(sorted(m.key[i] for i in m.products[j]))][s] += a[j]
    return {k: v for k, v in out.items() if k[0] != k[1]}


def differences(a, b):
    for m in (a, b):
        m.key = [rb.canonical_key(rb.parse_species(s)) for s in m.species]
    if len(set(a.key)) != a.ns or set(a.key) != set(b.key):
        return "species: %d ours, %d BioNetGen's, %d in common" % (a.ns, b.ns, len(set(a.key) & set(b.key)))
    every = sorted(a.key)
    where = {k: i for i, k in enumerate(every)}
    oa, ob = (np.array([where[k] for k in m.key]) for m in (a, b))
    inv = lambda v, o: np.asarray(v)[np.argsort(o)]
    if not np.allclose(inv(a.x0_raw, oa), inv(b.x0_raw, ob), rtol=1e-12):
        return "starting amounts"
    if not np.array_equal(inv(a.fixed, oa), inv(b.fixed, ob)):
        return "fixed species"
    if set(a.groups) != set(b.groups):
        return "observables: %s" % sorted(set(a.groups) ^ set(b.groups))[:5]
    for g in a.groups:
        if not np.array_equal(inv(a.groups[g], oa), inv(b.groups[g], ob)):
            return "observable %s" % g
    rng = np.random.default_rng(5)
    states = [rng.integers(1, 60, len(every)) for _ in range(3)]
    ra, rb_ = described(a, states, oa), described(b, states, ob)
    for k in set(ra) | set(rb_):
        x, y = ra.get(k), rb_.get(k)
        if x is None or y is None:
            if (x if y is None else y).any():
                return "reaction %s -> %s only %s" % (" + ".join(k[0]), " + ".join(k[1]), "ours" if y is None else "BioNetGen's")
        elif not np.allclose(x, y, rtol=1e-9, atol=0, equal_nan=True):
            return "reaction %s -> %s: %s ours, %s BioNetGen's" % (" + ".join(k[0]), " + ".join(k[1]), x, y)
    return ""


def with_zeros_raised(ours, ref, params):
    """The comparison again with every parameter that is 0 given another value, the same in both: a reaction whose rate
    is 0 as the file stands cannot otherwise be told from one that is missing."""
    up = {n: 0.5 + k / 64 for k, n in enumerate(sorted(n for n, v in params.items() if v == 0))}
    if not up:
        return ""
    try:
        a, b = NetModel(ours, "m", up), NetModel(ref, "m", up)
    except ValueError as e:                             # a value the model cannot take (a negative rate, say)
        return "" if "rate constant" in str(e) else str(e)
    d = differences(a, b)
    return d and d + " (parameters that are 0 raised)"


def ones(net):
    """The network with every starting amount 1 (NetModel refuses amounts of 2^31 and more; the rest can be compared)."""
    a, b = net.index("begin species"), net.index("end species")
    return net[:a] + re.sub(r"(?m)^(\s*\d+\s+\S+)\s+.*$", r"\1 1", net[a:b]) + net[b:]


def one(job):
    path, cap, own = job
    tag, t0 = os.path.basename(os.path.dirname(path)), time.time()
    took = lambda: " (%.1f s ours)" % (t1 - t0)
    t1 = t0
    try:
        warnings.simplefilter("ignore")
        with open(path, encoding="utf-8-sig", errors="surrogateescape") as f:
            text, actions = bngl.split_actions(f.read())
        limits = bngl._network_limits(actions)
        try:
            ours = bngl_net.network_text(text, cap, limits)
        except bngl_reader.Unsupported as e:
            return tag, "LEFT", str(e)
        except bngl_net.Growing as e:
            return tag, "GROWING", str(e)
        t1 = time.time()
        net = re.sub(r"(\.orig)?\.bngl$", ".net", path)
        if own and os.path.isfile(net):
            with open(net, encoding="utf-8", errors="replace") as f:
                ref = f.read()
        else:
            try:
                ref, out = bngl._run_bng(bngl.find_perl(), bngl.find_bng2(), text + "\ngenerate_network({overwrite=>1%s})\n"
                                         % ("," + bngl._limits_text(limits) if limits else ""), tag, cap)
            except bngl.BnglError as e:
                return tag, "SLOW" if "had not finished" in str(e) else "REFUSED", str(e)
        def load(t):
            try:
                return NetModel(t, "m")
            except (ValueError, NameError) as e:
                return re.sub(r"species \S+|reaction \S+", "", str(e))
        a, b, note = load(ours), load(ref), ""
        if isinstance(a, str) and isinstance(b, str) and "starting amount" in a and "starting amount" in b:
            a, b, note = load(ones(ours)), load(ones(ref)), ", starting amounts too large to load, not compared"
        if isinstance(a, str) or isinstance(b, str):
            both = isinstance(a, str) and isinstance(b, str)
            return tag, "REFUSED" if both else "DIFFERS", "loader: ours %s / BioNetGen's %s" % (
                a if isinstance(a, str) else "loads", b if isinstance(b, str) else "loads")
        if set(a.params) != set(b.params):
            return tag, "DIFFERS", "parameters: %s" % sorted(set(a.params) ^ set(b.params))[:8]
        d = differences(a, b) or with_zeros_raised(ones(ours), ones(ref), a.params)
        return tag, "DIFFERS" if d else "SAME", (d or "%d species, %d reactions%s" % (a.ns, a.nr, note)) + took()
    except Exception as e:
        return tag, "ERROR", "%s: %s" % (type(e).__name__, str(e)[:300])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--cap", type=float, default=60)
    ap.add_argument("--own-nets", action="store_true")
    args = ap.parse_args()
    jobs = []
    for path in sorted(glob.glob(os.path.join(args.folder, "*", "*.bngl"))):
        if path.endswith(".orig.bngl") and os.path.isfile(path[:-len(".orig.bngl")] + ".bngl"):
            continue
        if args.only in path:
            jobs.append((path, args.cap, args.own_nets))
    jobs = jobs[args.offset::args.every]
    count = collections.Counter()
    with ProcessPoolExecutor(args.procs) as ex:
        for tag, verdict, what in ex.map(one, jobs):
            count[verdict] += 1
            print("%-8s %-44s %s" % (verdict, tag[:44], what[:400]), flush=True)
    print("\n%d models: %s" % (len(jobs), ", ".join("%s %d" % kv for kv in sorted(count.items()))))
    ok = count["SAME"] > 0 and not (count["DIFFERS"] or count["ERROR"])
    print("VERDICT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
