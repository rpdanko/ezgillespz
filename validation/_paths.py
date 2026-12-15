"""Makes the repository importable from the scripts in this folder without installing it.

Every script starts with `from _paths import ROOT, RESULTS`: the repository root (and the benchmarks and validation
folders, which import from each other) go on sys.path, and RESULTS is the folder new results are written to.
If the package is installed (pip install -e .), this changes nothing.
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.environ.get("EZGILLESPZ_RESULTS", os.path.join(ROOT, "results"))
os.makedirs(RESULTS, exist_ok=True)
for _p in (ROOT, os.path.join(ROOT, "benchmarks"), os.path.join(ROOT, "validation")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
