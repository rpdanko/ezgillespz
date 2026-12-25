"""
The package's BNGL reader (nf.bngl_reader) against BioNetGen's own XML, model by model.

For every model that has both a .bngl and the XML BioNetGen 2 wrote for it, what the rule engine is given must be the
same from either: molecule types, every rule with its patterns, operations and reaction centre, observables, fixed
species; and besides, the seed species with their amounts, the parameters' values, the rate laws and the functions'
values. The order of bonds in a pattern and of operations of one kind in a rule, which mean nothing, is not compared.

  python validation/nf/bngl_reader_check.py <folder of name/name.bngl> [--only text] [--list]

The XML comes from the corpus (nf_corpus.zip, unpacked as validation/nf/README.md says). Some of it was written after the
model's own actions had run, and so holds other amounts and parameters than the file: where a model differs, or has no
XML there, BioNetGen 2 writes the XML anew from the very text the reader was given, and that decides (counted as
"fresh"). A model the reader leaves to BioNetGen counts as LEFT, with the reason; it is no failure. Exit code 1 if any
model differs.
"""
import argparse, collections, glob, json, os, re, subprocess, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from _nfpaths import corpus as corpus_dir
from ezgillespz import bngl
from ezgillespz.nf import bngl_reader, rbengine as rb, rbe_bridge, local_law


def norm_pattern(p):
    """Bonds in a fixed order, the components' references to them renumbered."""
    bonds = [sorted(b) for b in p["bonds"]]
    order = sorted(range(len(bonds)), key=lambda j: bonds[j])
    new = {"b%d" % j: "b%d" % k for k, j in enumerate(order)}
    return {**p, "bonds": [bonds[j] for j in order],
            "mols": [{**m, "comps": [{**c, "bond": new.get(c["bond"], c["bond"])} for c in m["comps"]]} for m in p["mols"]]}


def norm(x):
    if isinstance(x, dict):
        if set(x) >= {"mols", "bonds"}:
            return norm_pattern(x)
        x = {k: norm(v) for k, v in x.items()}
        if x.get("kind") in ("add", "del") and "bn" in x and [x["bn"], x["b"]] < [x["an"], x["a"]]:
            x["a"], x["b"], x["an"], x["bn"] = x["b"], x["a"], x["bn"], x["an"]
        if "ops" in x:
            x["ops"] = sorted(x["ops"], key=lambda o: json.dumps(o, sort_keys=True))

        return x
    return [norm(v) for v in x] if isinstance(x, list) else x


def facts(model):
    """Everything compared, by part."""
    env = local_law.params(model)
    out = norm(json.loads(rbe_bridge.model_json(model)))

    out["seeds"] = [(rb.canonical_key(cx), local_law._number(c, env)) for cx, c, _ in model.seeds]
    out["fixed"] = sorted(rb.canonical_key(rb.parse_species(s)) for s in model.fixed)
    out["params"] = dict(env)
    out["laws"] = [(r.ratelaw["type"], r.ratelaw["constants"], r.ratelaw["name"], r.ratelaw["args"]) for r in model.rules]
    out["types"] = {t: [(c, sorted(s)) for c, s in v] for t, v in model.mol_types.items()}
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from net_check import fn_classes
    out["functions"] = {n: v for n, v in fn_classes({n: f["expr"] for n, f in model.functions.items()}, env).items()}
    out["function names"] = sorted(model.functions)
    out.pop("mol_types")
    return out


def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return a == b or abs(a - b) <= 1e-7 * max(abs(a), abs(b)) or (a != a and b != b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


def compare(text, xml):
    """("SAME" | "LEFT" | "DIFFERS", what)."""
    try:
        ours = rb.Model(bngl_reader.xml_tree(text))
    except bngl_reader.Unsupported as e:
        return "LEFT", str(e)
    a, b = facts(ours), facts(rb.Model(xml))
    bad = [k for k in sorted(set(a) | set(b)) if not same(a.get(k), b.get(k))]
    return ("DIFFERS", "; ".join("%s: ours %s / BioNetGen %s" % ((k,) + first_difference(a.get(k), b.get(k))) for k in bad)) if bad else ("SAME", "")


def fresh_xml(text, folder):
    """The path of the XML BioNetGen 2 writes for this text, or None if it refuses the model."""
    path = os.path.join(folder, "model.bngl")
    with open(path, "w", encoding="utf-8", errors="surrogateescape", newline="\n") as f:
        f.write(text + "\nwriteXML()\n")
    cmd, env = bngl._command(bngl.find_perl(), bngl.find_bng2())
    r = subprocess.run(cmd + ["model.bngl"], cwd=folder, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=300)
    out = os.path.join(folder, "model.xml")
    return out if r.returncode == 0 and os.path.isfile(out) else None


def one(job):
    """(tag, verdict, what) for one model."""
    tag, path, xml = job
    try:
        with open(path, encoding="utf-8-sig", errors="surrogateescape") as f:
            text = bngl.split_actions(f.read())[0]
        verdict, what = compare(text, xml) if xml else ("DIFFERS", "")
        if verdict == "DIFFERS":
            try:
                bngl_reader.xml_tree(text)
            except bngl_reader.Unsupported as e:
                return tag, "LEFT", str(e)
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
                xml = fresh_xml(text, d)
                if xml is None:
                    return tag, "REFUSED", "read here, refused by BioNetGen"
                verdict, what = compare(text, xml)
                verdict += " fresh"
        return tag, verdict, what
    except Exception as e:
        return tag, "ERROR", "%s: %s" % (type(e).__name__, str(e)[:300])


def first_difference(a, b):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        for x, y in zip(a, b):
            if not same(x, y):
                return first_difference(x, y)
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if not same(a.get(k), b.get(k)):
                x, y = first_difference(a.get(k), b.get(k))
                return "[%s] %s" % (k, x), y
    return str(a)[:150], str(b)[:150]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--only", default="")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--list", action="store_true", help="also list the models left to BioNetGen")
    args = ap.parse_args()
    count, why, jobs = collections.Counter(), collections.Counter(), []
    for path in sorted(glob.glob(os.path.join(args.folder, "*", "*.bngl"))):
        tag, name = os.path.basename(os.path.dirname(path)), os.path.basename(path)[:-len(".bngl")]
        if name.endswith(".orig"):                      # the author's file, where no copy without its actions is kept
            name = name[:-len(".orig")]
            if os.path.isfile(os.path.join(os.path.dirname(path), name + ".bngl")):
                continue
        xml = os.path.join(corpus_dir(), tag, name + ".xml")
        if args.only in tag:
            jobs.append((tag, path, xml if os.path.isfile(xml) else None))
    with ProcessPoolExecutor(args.procs) as ex:
        results = list(ex.map(one, jobs))
    n = len(results)
    for tag, verdict, what in results:
        count[verdict] += 1
        if verdict == "LEFT":
            why[re.sub(r"\s*\(in the line.*", "", what)[:70]] += 1
        if verdict.split()[0] in ("DIFFERS", "ERROR", "REFUSED") or args.list:
            print("%-8s %s  %s" % (verdict, tag, what[:600]))
    print("\n%d models: %s" % (n, ", ".join("%s %d" % kv for kv in sorted(count.items()))))
    for w, k in why.most_common(40):
        print("  left to BioNetGen %4d  %s" % (k, w))
    ok = n > 0 and not (count["DIFFERS fresh"] or count["ERROR"] or count["REFUSED"])
    print("VERDICT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
