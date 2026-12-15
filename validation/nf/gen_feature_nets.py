"""XML and network (BioNetGen 2) for feature models outside the corpus, laid out as models/nf_energy.zip holds them:
<out>/<name>_<md5 of the text>[:8]/ gets <name>.bngl, <name>.xml and net/<name>.net (net_check, ssa_check --energy and
feature_check part 4 read that layout). To add models, run this, then add the new folders to models/nf_energy.zip.
BioNetGen 2: environment BNG2 (path to BNG2.pl), else the copy inside the bionetgen Python package; needs Perl.

  python validation/nf/gen_feature_nets.py --out new_models my_models/*.bngl
"""
import os, re, sys, glob, hashlib, subprocess, argparse


def _bng2():
    if os.environ.get("BNG2"):
        return os.environ["BNG2"]
    import bionetgen
    hits = glob.glob(os.path.join(os.path.dirname(bionetgen.__file__), "bng-*", "BNG2.pl"))
    if not hits:
        raise SystemExit("BNG2.pl not found: set BNG2 to its path")
    return hits[0]


def model_only(text):
    """The model without its actions (everything after 'end model', and action lines outside it)."""
    i = text.find("end model")
    return text[:i + len("end model")] + "\n" if i >= 0 else text


def run(path, out, BNG):
    text = open(path).read()
    name = os.path.splitext(os.path.basename(path))[0]
    d = os.path.join(out, "%s_%s" % (name, hashlib.md5(text.encode()).hexdigest()[:8]))
    os.makedirs(os.path.join(d, "net"), exist_ok=True)
    open(os.path.join(d, name + ".bngl"), "w").write(text)
    body = model_only(text)
    work = os.path.join(d, "xmlwork"); os.makedirs(work, exist_ok=True)
    open(os.path.join(work, name + ".bngl"), "w").write(body + "writeXML()\n")
    r1 = subprocess.run(["perl", BNG, name + ".bngl"], cwd=work, capture_output=True, text=True, timeout=600)
    if os.path.exists(os.path.join(work, name + ".xml")):
        os.replace(os.path.join(work, name + ".xml"), os.path.join(d, name + ".xml"))
    # a line "#@max_stoich {M=>12}" caps BioNetGen's network (chains no longer than the molecules seeded: still exact)
    ms = re.search(r"^#@max_stoich\s+(\{.*\})", text, re.M)
    gen = "generate_network({overwrite=>1,max_iter=>200%s})\n" % (",max_stoich=>" + ms.group(1) if ms else "")
    open(os.path.join(d, "net", name + ".bngl"), "w").write(body + gen)
    r2 = subprocess.run(["perl", BNG, name + ".bngl"], cwd=os.path.join(d, "net"), capture_output=True, text=True, timeout=600)
    open(os.path.join(d, "net", "bng.log"), "w").write(r2.stdout + r2.stderr)
    ok = os.path.exists(os.path.join(d, name + ".xml")) and os.path.exists(os.path.join(d, "net", name + ".net"))
    print("%-48s %s" % (os.path.basename(d), "ok" if ok else "FAILED: " + (r1.stderr + r2.stderr + r2.stdout)[-400:]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bngl", nargs="+")
    ap.add_argument("--out", default="nf_energy_new")
    a = ap.parse_args()
    bng = _bng2()
    for p in a.bngl:
        run(p, a.out, bng)
