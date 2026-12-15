"""The weighted-ensemble system for the comparison runs: artificial bins (a hash of the walker's state), so that every
bin fills whatever the model and the ensemble reaches bins x walkers-per-bin."""
import os
import numpy as np
from westpa.core.systems import WESTSystem
from westpa.core.binning import FuncBinMapper


def hashbins(coords, mask, output, nbins=1):
    output[mask] = (coords[mask, 0].astype(np.int64) % nbins).astype(output.dtype)


class System(WESTSystem):
    def initialize(self):
        nbins = int(os.environ.get("WE_BINS", "10"))
        self.pcoord_ndim = 1
        self.pcoord_len = 2
        self.pcoord_dtype = np.float32
        self.bin_mapper = FuncBinMapper(hashbins, nbins, kwargs={"nbins": nbins})
        self.bin_target_counts = np.full((nbins,), int(os.environ.get("WE_PER_BIN", "100")), int)
