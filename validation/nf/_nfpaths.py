"""Paths for the network-free validation scripts (validation/nf).

ROOT     the repository; it, benchmarks/ and validation/ go on sys.path (as validation/_paths.py does)
RESULTS  where new results are written (environment EZGILLESPZ_RESULTS, default results/)
ARCHIVE  results/archive_nf: the recorded results of the frozen v1, and the reference data the scripts read
corpus() the corpus models, unpacked from models/nf_corpus.zip on first use into a cache folder:
         <corpus>/<name>_<hash>/<name>.xml, and for the 64 feature models also net/<name>.net (BioNetGen 2's network)
energy() the energy-pattern models, unpacked from models/nf_energy.zip the same way: <name>_<hash>/ with <name>.xml,
         <name>.bngl and net/<name>.net (BNG3's energy fixtures en_bng3_*, our harder en_* cases, the energy models of
         the corpus survey); speed/<name>/ (energy_speed.py: <name>.xml, .net, .bngl); profile/ (energy_profile.py)
ref(f)   a reference file the scripts read (the model lists and t_end of the recorded runs): ARCHIVE/f. New runs write
         their own copies to RESULTS; copy one over to make it the reference.
"""
import hashlib, os, sys, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.environ.get("EZGILLESPZ_RESULTS", os.path.join(ROOT, "results"))
ARCHIVE = os.path.join(ROOT, "results", "archive_nf")
ZIP = os.path.join(ROOT, "models", "nf_corpus.zip")
ENERGY_ZIP = os.path.join(ROOT, "models", "nf_energy.zip")
os.makedirs(RESULTS, exist_ok=True)
for _p in (ROOT, os.path.join(ROOT, "benchmarks"), os.path.join(ROOT, "validation"), os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _unpacked(zip_path, prefix):
    with open(zip_path, "rb") as f:
        tag = hashlib.sha1(f.read()).hexdigest()[:10]
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    out = os.path.join(base, "ezgillespz", prefix + tag)
    if not os.path.exists(os.path.join(out, ".complete")):
        os.makedirs(out, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(out)
        open(os.path.join(out, ".complete"), "w").close()
    return out


def corpus():
    """The unpacked corpus folder (environment EZGILLESPZ_CORPUS to use another one)."""
    if os.environ.get("EZGILLESPZ_CORPUS"):
        return os.environ["EZGILLESPZ_CORPUS"]
    return _unpacked(ZIP, "nf_corpus_")


def energy():
    """The unpacked energy-model folder (environment EZGILLESPZ_ENERGY to use another one)."""
    if os.environ.get("EZGILLESPZ_ENERGY"):
        return os.environ["EZGILLESPZ_ENERGY"]
    return _unpacked(ENERGY_ZIP, "nf_energy_")


def ref(name):
    return os.path.join(ARCHIVE, name)
