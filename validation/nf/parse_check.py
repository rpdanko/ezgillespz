"""Smoke test of the BNGL front end on this machine: parse every .bngl in models/features_bngl.zip with BNG3's grammar and
print each model's protocol (its actions, numeric arguments evaluated)."""
import os, sys, glob, time
import zipfile
from _nfpaths import ROOT
from ezgillespz.nf import bngl_front as bf
Z = zipfile.ZipFile(os.path.join(ROOT, "models", "features_bngl.zip"))
files = sorted(n for n in Z.namelist() if n.endswith(".bngl"))
t0 = time.time(); bad = 0
for f in files:
    d = bf.parse(f, Z.read(f).decode("utf-8"))
    if d.errors:
        bad += 1
        print("%-40s grammar: %s" % (os.path.basename(f), d.errors[0]))
    else:
        print("%-40s %s" % (os.path.basename(f), d.protocol()))
print("\n%d files, %d rejected by the grammar, %.1f s" % (len(files), bad, time.time() - t0))
