"""
ezgillespz.rdme: exact spatial stochastic simulation, the reaction-diffusion master equation (RDME) on a lattice.

Space is cut into voxels; each voxel is well mixed; a molecule of species S hops to each neighbouring voxel at rate
D_S / h^2. The engines simulate this law exactly (no tau leaping, no operator splitting), with the package's integer
arithmetic: 64-bit fixed-point propensities, splitmix64, an integer -ln clock. The GPU reproduces the CPU walker for
walker from the same seeds.

  Lattice            1-, 2- or 3-D rectangular lattice; reflecting walls or periodic
  LatticeEngine      the direct method with a sum tree over voxels, O(log V) per event; CPU (all threads), CUDA, or
                     Metal (one thread per walker); 16-bit counts with an automatic 32-bit rerun; per-species hop masks
  WarpLatticeEngine  the same walkers with a group of G GPU lanes per walker (CUDA and Metal): the fastest on a GPU
  RDME, rdme_net     the voxel-expanded network as BioNetGen .net text, for any engine of the package
  voxel_reactions    per-voxel reactions from a well-mixed .net, rates rescaled to the voxel volume
  linear_means, expm exact references: means of linear reaction-diffusion, one molecule's occupation probabilities

Quick start
    import numpy as np
    from ezgillespz import rdme
    lat = rdme.Lattice((32, 32))
    eng = rdme.LatticeEngine(lat, ["A"], {"A": 1.0}, [([], ["A"], 0.5), (["A"], [], 0.1)], device="cpu")
    x0 = np.zeros((lat.V, 1), np.int64)
    eng.choose_scale(x0, 10.0)
    snaps = eng.run(x0, 1000, [5.0, 10.0], seed=1)   # list of (walkers, V, S) int32 arrays

Constant rate laws only (no functional rates); counts below 2^31; runs on CPU, CUDA, and Metal.
"""
from .lattice import Lattice, RDME, rdme_net, voxel_reactions, linear_means, expm
from .engine import LatticeEngine, RateRoundingWarning, RateRoundingError, RATE_TOL, RATE_SHIFT
from .warp import WarpLatticeEngine

__all__ = ["Lattice", "RDME", "rdme_net", "voxel_reactions", "linear_means", "expm", "LatticeEngine", "WarpLatticeEngine", "RateRoundingWarning", "RateRoundingError", "RATE_TOL", "RATE_SHIFT"]
