"""Trivalent ligand, bivalent receptor, with rings: well mixed, then on a 60 x 60 membrane patch with one molecule per site.

    python examples/lattice_rings/run.py [seconds of model time, default 5]

rings.xml is `writeXML()` of rings.bngl. The units here are arbitrary: h = 1 and D in sites^2 per time unit.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from ezgillespz.nf import gstore_lattice as gl, gstore_rings as gr

if __name__ == "__main__":
    T = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    xml = os.path.join(HERE, "rings.xml")

    mixed = gr.Engine(gr.GStoreModel(xml), n=16, seed=1)
    mixed.run(T)
    print("well mixed: bonds %.0f, rings %.1f, largest complex %.0f" % (mixed.bonds().mean(), mixed.rings().mean(), mixed.largest().mean()))

    lm = gl.LatticeModel(xml, shape=(60, 60), h=1.0, D={"L": 1.0, "R": 2.0})
    print(lm.summary())
    e = gl.Engine(lm, n=16, seed=1)
    t0 = time.time()
    e.run(T)
    n = range(e.n)
    print("lattice:    bonds %.0f, rings %.1f, largest complex %.0f; %.1f s including compilation, flags %d"
          % (e.bonds().mean(), np.mean([e.rings(w) for w in n]), np.mean([e.sizes(w).max() for w in n]), time.time() - t0, e.flags()))
    lab, g = e.labels(0), e.grid(0)[:, :, 0]
    big = np.bincount(lab).argmax()
    print("largest complex of walker 0 (L, R), other molecules (.):")
    for row in g:
        print("".join(" " if m < 0 else ("LR"[lm.gm.mtype[m]] if lab[m] == big else ".") for m in row).rstrip())
