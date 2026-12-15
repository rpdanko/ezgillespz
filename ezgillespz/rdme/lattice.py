"""
The lattice, the voxel network and the exact references of the reaction-diffusion master equation (RDME).

The RDME (Gillespie 1976; Elf & Ehrenberg 2004; Isaacson 2009) cuts space into voxels of side h, treats each voxel
as well mixed, and makes diffusion a first-order reaction: a molecule of S hops to each neighbouring voxel at rate
D_S / h^2. Writing species S in voxel v as its own species "S_v" turns the whole spatial model into an ordinary
network, and the exact SSA on that network is the exact solution of the RDME. `rdme_net` writes that network as
BioNetGen .net text, so any engine of the package can run it (`RDME`, on the compact kernel by default); the
lattice engines (`LatticeEngine`, `WarpLatticeEngine`) run the same law with a sum tree over voxels instead.

Rates. Chemistry is given per voxel in BioNetGen's convention (k x (x-1) for A + A, no 1/2), or taken from a
well-mixed .net and rescaled to the voxel volume with `voxel_reactions`: a reaction of order m with stochastic rate c
in a volume V0 has rate c f^(1-m) in a voxel of volume f V0.

What the RDME is and is not. It is an exact model of molecules hopping between well-mixed voxels; it converges to
Brownian dynamics for unimolecular and diffusion-only systems, while bimolecular reactions lose their meaning as
h -> 0 in 2-D and 3-D (Isaacson 2009; Erban & Chapman 2009). Choose h above the reaction radius. Nothing here
approximates the RDME itself.
"""
import math

import numpy as np

I32, I64, F64 = np.int32, np.int64, np.float64


class Lattice:
    """A rectangular lattice of voxels (1-D, 2-D or 3-D), voxel index v = row-major position. Walls reflect
    (no hop out) unless periodic."""

    def __init__(self, shape, periodic=False):
        self.shape = tuple(int(s) for s in shape)
        self.V = int(np.prod(self.shape))
        self.periodic = periodic
        self.dim = len(self.shape)
        nb = [[] for _ in range(self.V)]
        for v in range(self.V):
            c = np.unravel_index(v, self.shape)
            for d in range(self.dim):
                for step in (-1, 1):
                    q = list(c)
                    q[d] += step
                    if not 0 <= q[d] < self.shape[d]:
                        if not periodic or self.shape[d] < 3:
                            continue
                        q[d] %= self.shape[d]
                    nb[v].append(int(np.ravel_multi_index(q, self.shape)))
        self.neighbors = nb

    def generator(self):
        """L[v, w] = 1 per hop direction v -> w, L[v, v] = -(number of hops out): one molecule's random walk at unit
        hop rate. The occupation probabilities of a molecule obey p' = p L."""
        L = np.zeros((self.V, self.V))
        for v, ws in enumerate(self.neighbors):
            for w in ws:
                L[v, w] += 1.0
            L[v, v] -= len(ws)
        return L


def rdme_net(lattice, species, D, reactions, x0, h=1.0, name="rdme"):
    """BioNetGen .net text of the voxel-expanded network.
    species    names, S of them
    D          {name: diffusion coefficient}; missing or 0 = immobile
    reactions  [(reactant names, product names, per-voxel rate)] in BioNetGen's convention
    x0         (V, S) initial counts
    Species "S_v" is number v * S + s + 1. Groups: "S_tot" = total of S over the lattice."""
    S, V = len(species), lattice.V
    idx = {s: i for i, s in enumerate(species)}
    x0 = np.asarray(x0, I64).reshape(V, S)
    sp = lambda s, v: v * S + idx[s] + 1
    out = ["begin parameters", "end parameters", "begin species"]
    for v in range(V):
        for s in species:
            out.append("    %d %s_%d %d" % (sp(s, v), s, v, x0[v, idx[s]]))
    out += ["end species", "begin reactions"]
    r = 0
    for v in range(V):
        for rs, ps, k in reactions:
            if k <= 0:
                continue
            r += 1
            lhs = ",".join(str(sp(s, v)) for s in sorted(rs, key=lambda s: idx[s])) or "0"
            rhs = ",".join(str(sp(s, v)) for s in sorted(ps, key=lambda s: idx[s])) or "0"
            out.append("    %d %s %s %.17g" % (r, lhs, rhs, k))
    for s in species:
        d = float(D.get(s, 0.0))
        if d <= 0:
            continue
        hop = d / (h * h)
        for v in range(V):
            for w in lattice.neighbors[v]:
                r += 1
                out.append("    %d %d %d %.17g" % (r, sp(s, v), sp(s, w), hop))
    out += ["end reactions", "begin groups"]
    for g, s in enumerate(species):
        out.append("    %d %s_tot %s" % (g + 1, s, ",".join(str(sp(s, v)) for v in range(V))))
    out += ["end groups", ""]
    return "\n".join(out)


def voxel_reactions(net_text, f):
    """Species names, per-voxel reactions and initial counts from a well-mixed .net (constant rates only):
    rate * f^(1 - order), f = voxel volume / the model's volume."""
    from ..network import NetModel
    m = NetModel(net_text, "wm")
    if m.has_functions:
        raise ValueError("functional rate laws are not supported by the RDME engines")
    names = list(m.species)
    reacts = []
    for j in range(m.nr):
        rs = [names[i] for i in m.reactants[j]]
        ps = [names[i] for i in m.products[j]]
        reacts.append((rs, ps, float(m.rates[j]) * f ** (1 - len(rs))))
    return names, reacts, m.x0


class RDME:
    """A spatial model on a lattice, run exactly as one voxel network by an engine of the package (the compact
    kernel by default, which stores only the species present: what a sparse lattice needs)."""

    def __init__(self, lattice, species, D, reactions, h=1.0, name="rdme"):
        self.lat, self.species, self.D, self.reactions, self.h, self.name = lattice, list(species), dict(D), list(reactions), h, name
        self.S = len(self.species)

    def model(self, x0):
        from ..network import NetModel
        return NetModel(rdme_net(self.lat, self.species, self.D, self.reactions, x0, self.h, self.name), self.name)

    def run(self, x0, n, times, seed=1, device="cpu", kind="compact", target_events=None, engine_kw=None, return_seconds=False):
        """n walkers from the (V, S) state x0, snapshots at each time. Returns a list of (n, V, S) int arrays (and
        the kernel seconds if asked). The fixed-point scale comes from a CPU pilot over the whole run."""
        import ezgillespz as gg
        from .. import network as nbm
        from .. import _inputs
        m = self.model(x0)
        a0 = float(m.propensities(m.x0)[0].sum())
        if target_events is None:
            target_events = max(100.0, a0 * float(times[-1]))
        gg.prepare(m, target_events=target_events)
        nbm.choose_scale(m, float(times[-1]), 6, gg._pilot_engine(m))
        eng = gg.make_engine(m, kind, device, **(engine_kw or {}))
        X = gg.tile(m.x0, n)
        out, t_prev, sec = [], 0.0, 0.0
        for k, t in enumerate(times):
            o = eng.segment(X, _inputs.step_seed(seed, k), float(t) - t_prev)
            if o.get("flag"):
                raise RuntimeError("engine flagged %s; raise the capacity or lower the scale" % o["flag"])
            if (o["events"] < 0).any():
                raise RuntimeError("a walker overflowed its fixed-point total; lower the scale")
            X = np.ascontiguousarray(o["X"], dtype=I32)
            sec += o["seconds"]
            out.append(X.reshape(n, self.lat.V, self.S).copy())
            t_prev = float(t)
            self.last_events = o["events"]
        self.model_ = m
        return (out, sec) if return_seconds else out


# ----------------------------------------------------------------------------- exact references
def expm(A):
    """exp(A) by scaling and squaring with a Taylor series to round-off (dense; V up to a few thousand)."""
    nrm = max(np.abs(A).sum(1).max(), 1e-300)
    s = max(0, int(math.ceil(math.log2(nrm))) + 1)
    X = A / 2.0 ** s
    E = np.eye(len(A)); term = np.eye(len(A))
    for k in range(1, 80):
        term = term @ X / k
        E += term
        if np.abs(term).max() < 1e-18 * np.abs(E).max():
            break
    for _ in range(s):
        E = E @ E
    return E


def linear_means(lattice, hop, birth, death, m0, t):
    """Means of a linear RD system: m' = birth - death * m + m (hop L), exact via the augmented matrix exponential.
    birth: (V,) production per voxel; m0: (V,)."""
    V = lattice.V
    A = np.zeros((V + 1, V + 1))
    A[:V, :V] = hop * lattice.generator().T - death * np.eye(V)
    A[:V, V] = birth
    z = np.append(m0, 1.0)
    return (expm(A * t) @ z)[:V]
