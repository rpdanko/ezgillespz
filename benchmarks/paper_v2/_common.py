"""Paths and helpers shared by the scripts of this folder (see README.md).

RESULTS    where new results are written (environment EZGILLESPZ_RESULTS, default results/)
WORK       scratch files, translated models, downloaded examples (environment PAPER_V2_WORK, default a cache folder)
SPEED_RUN  the recorded network-free speed run whose numbers several scripts read
"""
import glob, importlib.util, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (os.path.join(ROOT, "validation", "nf"), os.path.join(ROOT, "benchmarks")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from _paths import RESULTS                                                      # noqa: E402  (benchmarks/_paths.py)
MODELS = os.path.join(ROOT, "models")
SPEED_RUN = os.path.join(ROOT, "results", "archive_jrf_2026-12", "speed_bench_rtx5070ti_c5719a9_fnlayout")
_cache = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
WORK = os.environ.get("PAPER_V2_WORK", os.path.join(_cache, "ezgillespz", "paper_v2"))


def corpus():
    """The unpacked corpus folder (validation/nf/_nfpaths.py)."""
    import _nfpaths
    return _nfpaths.corpus()


def corpus_xml(name):
    """The BioNetGen XML of the corpus model whose folder is <name>_<hash>."""
    name = name.rstrip("_")
    hits = sorted(glob.glob(os.path.join(corpus(), name + "_*", name + ".xml")))
    if len(hits) != 1:
        raise FileNotFoundError("%s: %d corpus models of that name" % (name, len(hits)))
    return hits[0]


def nfsim():
    """NFsim's executable: environment NFSIM, else the one the bionetgen Python package ships, else plain "NFsim"."""
    if os.environ.get("NFSIM"):
        return os.environ["NFSIM"]
    spec = importlib.util.find_spec("bionetgen")               # not imported: its __init__ needs cement
    if spec and spec.origin:
        for sub in ("bng-win/bin/NFsim.exe", "bng-linux/bin/NFsim", "bng-mac/bin/NFsim"):
            p = os.path.join(os.path.dirname(spec.origin), *sub.split("/"))
            if os.path.exists(p) and (p.endswith(".exe") == (os.name == "nt")):
                return p
    return "NFsim"


def git_hash():
    try:
        r = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, timeout=20)
        return r.stdout.strip() or "no git hash"
    except (OSError, subprocess.SubprocessError):
        return "no git hash"


def kernel_copy():
    """The results-header line naming the kernels measured."""
    import ezgillespz
    return "kernels: package ezgillespz %s (%s)" % (getattr(ezgillespz, "__version__", "?"), git_hash())
