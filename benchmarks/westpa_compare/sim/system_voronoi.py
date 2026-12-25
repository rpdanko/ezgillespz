"""WEBNG's system.py for adaptive Voronoi binning (as `webng setup` writes it), with two changes: `np.int` (removed
from NumPy) replaced by `int`, and the first centre (the starting progress coordinate) read from the comparison case
instead of bngl_conf/init.gdat. The distance function is WEBNG's, unchanged.

Adapted from WEBNG (https://github.com/RuleWorld/webng), MIT licence, Copyright (c) 2019-2026 James R. Faeder; the
licence text is in THIRD_PARTY_NOTICES.md at the top of this repository."""
import os
import numpy as np
from westpa.core.systems import WESTSystem
from westpa.core.binning import VoronoiBinMapper
from scipy.spatial.distance import cdist


def dfunc(p, centers):
    ds = cdist(np.array([p]), centers)
    return np.array(ds[0], dtype=p.dtype)


class System(WESTSystem):
    def initialize(self):
        case = np.load(os.environ["WE_CASE"], allow_pickle=True)
        names = list(case["G_names"]); want = os.environ["WE_OBS"].split(",")
        G = case["G"][[names.index(n) for n in want]]
        self.pcoord_ndim = len(want)
        self.pcoord_len = 2
        self.pcoord_dtype = np.float32
        self.nbins = 1
        centers = np.zeros((self.nbins, self.pcoord_ndim), dtype=self.pcoord_dtype)
        centers[0] = G @ case["x_start"]
        self.bin_mapper = VoronoiBinMapper(dfunc, centers)
        self.bin_target_counts = np.empty((self.bin_mapper.nbins,), int)
        self.bin_target_counts[...] = int(os.environ.get("WE_PER_BIN", "100"))
