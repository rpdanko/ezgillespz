"""
The lattice engine of the reaction-diffusion master equation: the direct method with a sum tree over voxels, on the
CPU (all threads) and on a CUDA GPU (one thread per walker).

`RDME` (lattice.py) runs the RDME as one big network on the compact kernel, whose cost per event grows with the
number of voxels V. This engine uses the lattice's structure instead:

  state      per walker: counts X[v, s] (16 bits; 32 if a count passes 65535) and a binary sum tree (uint64,
             2 NG words) whose NG leaves each hold the total propensity of B consecutive voxels (B = 4 by default),
             a_v = sum_j K_j h_j(x_v) + sum_s KH_s x_{v,s} deg(v); each inner node the sum of its two children, the
             root the walker's total. The voxels' own totals are not stored: they are recomputed from the counts
  an event   the clock from the root (codegen_kernel's own lines: splitmix64, integer -ln, exact 64-bit fixed point);
             r = mulhi(z, total); descend the tree (log2 NG steps) to the leaf holding r, then its B voxels' totals
             from their counts, subtracting until the voxel holding r; inside the voxel, the reaction or hop by
             cumulative comparison (a hop picks its neighbour by subtracting KH_s x_s per neighbour, no division);
             update the voxel (and the hop's destination) and add the change, new total minus old, up the tree
  exactness  every choice is an exact integer comparison against exact integer sums, so the law is the RDME's
             exactly, any B gives the same walkers, and GPU = CPU byte for byte
  16 bits    a walker whose count would pass 65535 stops before writing the event and flags; run() then repeats the
             whole run with 32-bit counts from the same seeds, giving the same walkers as a 32-bit run

Cost per event O(log V). The tree is stored walker-major ("rows", the CPU's layout) or item-major ("cols": node p of
every walker side by side) on the GPU. Memory per walker: 2 V S bytes of counts + 16 V / B bytes of tree.

Chemistry is per voxel in BioNetGen's convention (k x (x-1) for A + A); hops at D/h^2 per direction; walls reflect
unless the lattice is periodic. Constant rates (no functional rate laws), counts below 2^31.
Hop masks (masks={species: domain (V,) | per-direction (V, ND) | f(v, w)}): membrane-only species, obstacles,
non-rectangular domains, one-way hops.

Use:
    from ezgillespz import rdme
    eng = rdme.LatticeEngine(rdme.Lattice((64, 64)), ["A", "B"], {"A": 1.0}, [([], ["A"], 0.5), (["A"], [], 0.1)],
                             device="gpu")
    eng.choose_scale(x0, tau)                       # x0: (V, S); fixed-point scale from a CPU pilot
    snaps = eng.run(x0, n, times, seed=1)          # list of (n, V, S) int32 arrays
"""
import math, os, time, warnings

import numpy as np
import numba as nb

from .. import codegen_kernel as cg
from .. import network as nbm
from ..species_kernel import seeds_for, _nlog, _mulhi
from ..rule_kernel import KRATE_SRC, RATE_PREC

I32, I64, U64, F64 = np.int32, np.int64, np.uint64, np.float64

# A rate constant whose fixed-point value round(k 2^bits) differs from k 2^bits by more than RATE_TOL (relative) is
# flagged by set_scale: the engine then simulates a slightly different model, exactly (13 Oct: kappa2 / Omega^2 at
# Omega 800, scale 2^30, +1.66e-4, moved Schlogl fronts by 8-15 x the signal). The same tolerance as the package's
# rule_kernel.RATE_TOL; RDME_RATE_TOL=off (or inf) turns the flag off.
_tol = os.environ.get("RDME_RATE_TOL", "1e-6").strip().lower()
RATE_TOL = float("inf") if _tol in ("off", "inf", "none") else float(_tol)

# The remedy (14 Oct), the package rule kernel's: a reaction or hop constant rounded by more than rate_tol on the common
# scale gets its own extra shift s and keeps RATE_PREC (40) significant bits, K = round(k 2^(bits + s)); the kernel forms
# count x K exactly in 128 bits and rounds it down to the common scale once (rule_kernel.KRATE_SRC, the same function).
# The rate of that reaction in a voxel is then round(k 2^bits h(x)) to half a unit of 2^-bits per unit time -- an error
# h(x) times smaller than that of the rounded constant, and never 0 for h(x) > 0. Zero-order reactions have no count
# to multiply, so they keep the plain constant (and the flag). Constants not flagged keep the plain product: their
# source, and so their walkers, are exactly as before. rate_shift=False or RDME_RATE_SHIFT=off: the 13 Oct behaviour.
_shift = os.environ.get("RDME_RATE_SHIFT", "on").strip().lower()
RATE_SHIFT = _shift not in ("off", "0", "no", "false")


def krate_function(jit):
    """The kernels' krate(a, K, sh) = round(a K / 2^sh) (half up) from the exact 128-bit product, never 0 for a > 0,
    compiled by `jit` (nb.njit, the CUDA backend's device_function, cuda.jit(device=True)) with its own mulhi."""
    env = {"U": cg.U, "U1": cg.U(1), "UZERO": cg.UZERO, "mulhi": jit(_mulhi)}
    exec(KRATE_SRC, env)
    return jit(env["krate"])


def _shifted(x, tol):
    """(K, s) for a constant x = k 2^bits: (round(x), 0) unless that is rounded by more than tol (relative) or is 0;
    then s with RATE_PREC significant bits, as rule_kernel.rule_constants."""
    K0 = int(round(x))
    if K0 >= 1 and abs(K0 / x - 1.0) <= tol:
        return K0, 0
    s = min(63, max(1, RATE_PREC - int(math.floor(math.log2(x)))))
    K = int(round(x * 2.0 ** s))
    if K >= 1 << 64:
        raise ValueError("a rate constant does not fit 64 bits with its shift")
    return K, s


class RateRoundingWarning(UserWarning):
    """A rate constant is rounded by more than rate_tol on the fixed-point scale (LatticeEngine.set_scale)."""


class RateRoundingError(ValueError):
    """The same, with rounding="raise"."""

_CLOCK_NET = """
begin parameters
    1 a 1.0
    2 b 1.0
end parameters
begin species
    1 X() 1
end species
begin reactions
    1 0 1 a
    2 1 0 b
end reactions
"""


def _clock_lines():
    """codegen_kernel's clock and random-number lines (model-independent text), from a two-reaction model."""
    m = nbm.NetModel(_CLOCK_NET, "clock")
    m.set_scale(40)
    lines = cg.walker_source(m).split("\n")
    i0 = next(k for k, ln in enumerate(lines) if ln.strip() == "s = s + GAMMA")
    i1 = next(k for k, ln in enumerate(lines) if ln.strip().startswith("r = zh * th"))
    ind = lines[i0][: len(lines[i0]) - len(lines[i0].lstrip())]
    return [ln[len(ind):] for ln in lines[i0:i1 + 1]]


def _hfactor(names, rs):
    """BioNetGen falling factorial of the reactant counts, as source text over locals named by `names`."""
    out, prev, m = [], None, 0
    for s in sorted(rs):
        m = m + 1 if s == prev else 0
        prev = s
        out.append("U(%s)" % names[s] if m == 0 else "(U(%s) - U(%d))" % (names[s], m))
    return " * ".join(out)


class LatticeEngine:
    def __init__(self, lattice, species, D, reactions, h=1.0, device="cpu", layout=None, tpb=128, leaf=4, counts="auto",
                 masks=None, rate_tol=None, rounding="warn", rate_shift=None):
        self.lat, self.species, self.S = lattice, list(species), len(species)
        self.idx = {s: k for k, s in enumerate(self.species)}
        self.reactions = [(sorted(self.idx[s] for s in rs), sorted(self.idx[s] for s in ps), float(k)) for rs, ps, k in reactions if k > 0]
        unknown = set(D) - set(self.species)
        if unknown:
            raise ValueError("D names species that are not in the model: %s" % sorted(unknown))
        bad = sorted(s for s, d in D.items() if not (math.isfinite(float(d)) and float(d) >= 0))
        if bad:
            raise ValueError("D must be finite and >= 0 (0 or leaving a species out means it does not hop): %s" % bad)
        self.hop = np.array([float(D.get(s, 0.0)) / (h * h) for s in self.species])
        self.device, self.tpb = device, tpb
        self.layout = layout or ("cols" if device in ("gpu", "cuda", "metal") else "rows")
        if device == "cpu" and self.layout != "rows":
            raise ValueError("the CPU engine stores rows")
        V = lattice.V
        self.P = 1 << max(1, int(math.ceil(math.log2(V))))
        self.ND = max(1, max(len(w) for w in lattice.neighbors))
        self._set_masks(masks)
        if leaf < 1 or leaf & (leaf - 1):
            raise ValueError("leaf: voxels per tree leaf, a power of 2")
        if counts not in ("auto", "u16", "i32"):
            raise ValueError("counts: 'auto' (16 bits, rerun at 32 on overflow), 'u16' (the same) or 'i32'")
        self.B = min(int(leaf), self.P)            # voxels per leaf: their totals are recomputed from the counts
        self.NG = self.P // self.B                 # leaves; the tree holds 2 NG words, node 1 the root
        self.counts = counts
        if rounding not in ("warn", "raise", "ignore"):
            raise ValueError("rounding: 'warn' (default), 'raise' or 'ignore' a rate constant rounded by more than rate_tol")
        self.rate_tol, self.rounding = (RATE_TOL if rate_tol is None else float(rate_tol)), rounding
        self.rate_shift = RATE_SHIFT if rate_shift is None else bool(rate_shift)
        self.bits = None
        self._kern = {}

    # ---- hop masks
    def _set_masks(self, masks):
        """Per-species, per-direction hop masks (rdme_mask.py has the check). masks: {species: m}, m one of
             (V,) bool          a domain: v -> w allowed iff both voxels are in it (membrane, cytosol, obstacles)
             (V, ND) bool       per direction: m[v, k] allows v -> lattice.neighbors[v][k] (one-way allowed)
             callable f(v, w)   True where v -> w is allowed
        A species not named hops everywhere. Without masks NB, DEG and the generated source are exactly as before.
        With masks each hopping species gets a slot j: its allowed neighbours, compacted, in NB[(v SH + j) ND + kk],
        and its degree in 4 bits of DEG[v] (int64, bits 4j..4j+3), so a voxel's degrees are still one load."""
        V, ND, lat = self.lat.V, self.ND, self.lat
        self.masked = masks is not None
        self.DEGS = np.array([[len(w)] * self.S for w in lat.neighbors], I64)          # (V, S) per-species degrees
        if not self.masked:
            NB = np.full((V, ND), -1, I32)
            for v, ws in enumerate(lat.neighbors):
                NB[v, :len(ws)] = ws
            self.NB = NB.ravel()
            self.DEG = np.array([len(w) for w in lat.neighbors], I32)
            return
        unknown = set(masks) - set(self.species)
        if unknown:
            raise ValueError("masks for unknown species %s" % sorted(unknown))
        self.hslot = {s: j for j, s in enumerate(s for s in range(self.S) if self.hop[s] > 0)}
        SH = max(1, len(self.hslot))
        if SH > 15 or ND > 15:
            raise ValueError("hop masks hold up to 15 hopping species and 15 directions per voxel")
        NB = np.full((V, SH, ND), -1, I32)
        DEG = np.zeros(V, I64)
        for s, j in self.hslot.items():
            m = masks.get(self.species[s])
            for v, ws in enumerate(lat.neighbors):
                if m is None:
                    ok = [True] * len(ws)
                elif callable(m):
                    ok = [bool(m(v, w)) for w in ws]
                else:
                    a = np.asarray(m, bool)
                    if a.shape == (V,):
                        ok = [bool(a[v] and a[w]) for w in ws]
                    elif a.ndim == 2 and a.shape[0] == V and a.shape[1] >= len(ws):
                        ok = [bool(a[v, k]) for k in range(len(ws))]
                    else:
                        raise ValueError("mask for %s: shape (V,) or (V, %d), or a callable" % (self.species[s], ND))
                keep = [w for w, y in zip(ws, ok) if y]
                NB[v, j, :len(keep)] = keep
                DEG[v] |= I64(len(keep)) << I64(4 * j)
                self.DEGS[v, s] = len(keep)
        self.SH, self.NB, self.DEG = SH, NB.ravel(), DEG

    def _deg(self, s, dg):
        """Species s's hop degree, as source text over the local `dg` that holds DEG[v]."""
        return dg if not self.masked else "((%s >> %d) & 15)" % (dg, 4 * self.hslot[s])

    def generator(self, s):
        """Species s's one-molecule hop generator under its mask, at unit hop rate: L[v, w] = 1 per allowed hop."""
        if self.masked and s not in self.hslot:
            raise ValueError("species %s does not hop (D = 0), so it has no hop generator under masks" % self.species[s])
        L = np.zeros((self.lat.V, self.lat.V))
        nb = self.NB.reshape(self.lat.V, -1, self.ND)
        for v in range(self.lat.V):
            for kk in range(int(self.DEGS[v, s])):
                L[v, nb[v, self.hslot[s] if self.masked else 0, kk]] += 1.0
            L[v, v] -= self.DEGS[v, s]
        return L

    # ---- fixed point
    def set_scale(self, bits):
        """Integer constants K = round(k 2^bits), KH = round(D/h^2 2^bits): the engine simulates the constants K / 2^bits
        exactly, not k. A constant rounded by more than rate_tol gets its own shift (rate_shift, the default; see
        RATE_SHIFT): K = round(k 2^(bits + s)) with 40 significant bits, KS[j] / KHS[s] = s, and its rate is formed from
        the exact product count x K. rate_errors lists each constant's relative error K / (k 2^(bits + s)) - 1 (worst
        first), rate_rounding the largest |error|; above rate_tol (RATE_TOL, 1e-6) -- which with the shift is only a
        zero-order constant -- set_scale warns (RateRoundingWarning), or raises with rounding="raise". GPU = CPU cannot
        see this error: both sides run the same K."""
        self.bits = int(bits)
        f = 2.0 ** self.bits
        tol = getattr(self, "rate_tol", RATE_TOL)
        shift = getattr(self, "rate_shift", False) and math.isfinite(tol)
        self.K, self.KS = [], []
        for rs, ps, k in self.reactions:          # zero-order: no count to multiply, a shift cannot help
            K, s = _shifted(k * f, tol) if (shift and rs) else (int(round(k * f)), 0)
            self.K.append(K); self.KS.append(s)
        self.KH, self.KHS = [], []
        for d in self.hop:
            K, s = _shifted(d * f, tol) if (shift and d > 0) else (int(round(d * f)), 0)
            self.KH.append(K); self.KHS.append(s)
        if any(k < 1 for k in self.K) or any(self.hop[s] > 0 and self.KH[s] < 1 for s in range(self.S)):
            raise ValueError("fixed-point scale 2^%d cannot hold the smallest rate" % self.bits)
        self._kern = {}
        nm = lambda ss: " + ".join(self.species[s] for s in ss) or "0"
        err = [("%s -> %s" % (nm(rs), nm(ps)), k, K, K / (k * f * 2.0 ** sh) - 1.0)
               for (rs, ps, k), K, sh in zip(self.reactions, self.K, self.KS)]
        err += [("hop %s" % self.species[s], self.hop[s], self.KH[s], self.KH[s] / (self.hop[s] * f * 2.0 ** self.KHS[s]) - 1.0)
                for s in range(self.S) if self.hop[s] > 0]
        self.rate_errors = sorted(err, key=lambda e: -abs(e[3]))
        self.rate_rounding = abs(self.rate_errors[0][3]) if err else 0.0
        mode = getattr(self, "rounding", "warn")
        if self.rate_rounding > tol and mode != "ignore":
            name, k, K, e = self.rate_errors[0]
            msg = ("fixed-point scale 2^%d rounds the constant of %s, k = %.10g, to %d / 2^%d: relative error %+.3e "
                   "(rate_tol %.0e); the engine simulates the rounded constant, exactly and the same on GPU and CPU. "
                   "%sConstants exact in binary (e.g. a system size that is a power of 2) or a finer scale (smaller "
                   "headroom_bits in choose_scale; each bit halves the error) avoid it"
                   % (self.bits, name, k, K, self.bits, e, tol,
                      "A zero-order constant cannot be shifted (no count to multiply). " if name.startswith("0 ->")
                      else "" if shift else "rate_shift=True (the default) keeps it to 40 significant bits. "))
            if mode == "raise":
                raise RateRoundingError(msg)
            warnings.warn(msg, RateRoundingWarning, stacklevel=2)

    def _float_total(self, x0):
        x0 = np.asarray(x0, F64).reshape(self.lat.V, self.S)
        a = np.zeros(self.lat.V)
        for rs, ps, k in self.reactions:
            h = np.ones(self.lat.V); prev, m = None, 0
            for s in rs:
                m = m + 1 if s == prev else 0; prev = s
                h = h * np.maximum(x0[:, s] - m, 0)
            a += k * h
        if self.masked:
            a += (x0 * self.hop[None, :] * self.DEGS).sum(1)
        else:
            a += (x0 * self.hop[None, :]).sum(1) * self.DEG
        return a.sum()

    def choose_scale(self, x0, tau, headroom_bits=6, pilot_walkers=64):
        """The largest scale whose totals stay below 2^62 / 2^headroom over a CPU pilot of length tau. A pilot whose
        total overflows (a total that grows far beyond the initial one) is repeated 8 bits lower. x0 is (V, S), or
        (n, V, S) as run takes it: then the scale is set for the walkers with the largest totals."""
        x0 = np.asarray(x0)
        if x0.ndim == 3:                          # one start per walker (run's (n, V, S)): scale for the largest ones
            tot = np.array([self._float_total(x) for x in x0])
            top = np.argsort(-tot, kind="stable")[:pilot_walkers]
            x0 = x0[top[np.arange(pilot_walkers) % len(top)]]
            a0 = max(float(tot.max()), 1e-300)
        else:
            a0 = max(self._float_total(x0), 1e-300)
        bits = int(math.floor(62 - headroom_bits - math.log2(a0)))
        for _ in range(16):
            bits = min(bits, 62)
            pilot = LatticeEngine.__new__(LatticeEngine); pilot.__dict__.update(self.__dict__)
            pilot.device, pilot.layout, pilot.rounding = "cpu", "rows", "ignore"
            pilot.set_scale(bits)
            try:
                pilot.run(x0, pilot_walkers, [tau], seed=12345)
            except RuntimeError:                     # the pilot's total passed the limit: far too fine a scale
                bits -= 8
                continue
            mx = float(pilot.last_max.max())
            new = int(math.floor(62 - headroom_bits - math.log2(max(mx / 2.0 ** bits, 1e-300))))
            if new >= bits:
                break
            bits = new
        else:
            raise RuntimeError("no fixed-point scale found for this model over tau = %g" % tau)
        self.set_scale(bits)
        return bits

    # ---- source
    def _aprop(self, nm, dg):
        """A voxel's total propensity, as source text over count locals `nm` and degree `dg`."""
        terms = []
        for j, (rs, ps, k) in enumerate(self.reactions):
            terms.append(self._kterm(j, _hfactor(nm, rs)))
        for s in range(self.S):
            if self.KH[s] > 0:
                terms.append("%s * U(%s)" % (self._hterm(s, nm[s]), self._deg(s, dg)))
        return " + ".join(terms) if terms else "UZERO"

    def _kterm(self, j, h):
        """Reaction j's rate in a voxel, as source text over its count factor h ("" for zero order): K h, or with a
        shift krate(h, K, s) = round(h K / 2^s) from the exact product. Unshifted: the text of 13 Oct exactly."""
        sh = self.KS[j] if getattr(self, "KS", None) else 0
        if sh == 0:
            return "U(%d)%s" % (self.K[j], (" * " + h) if h else "")
        return "krate(%s, U(%d), %d)" % (h, self.K[j], sh)

    def _hterm(self, s, x):
        """Species s's hop rate to one neighbour, as source text over its count x (the voxel's hop total is this times
        the degree, so the per-neighbour subtraction in _choice sums to it exactly)."""
        sh = self.KHS[s] if getattr(self, "KHS", None) else 0
        if sh == 0:
            return "U(%d) * U(%s)" % (self.KH[s], x)
        return "krate(U(%s), U(%d), %d)" % (x, self.KH[s], sh)

    def shifted(self):
        """True if any constant has its own shift: the generated source then calls krate."""
        return any(getattr(self, "KS", ())) or any(getattr(self, "KHS", ()))

    def _rising(self):
        """Species some reaction increases (only these can pass the 16-bit limit inside their voxel)."""
        up = set()
        for rs, ps, k in self.reactions:
            for s in set(ps):
                if ps.count(s) > rs.count(s):
                    up.add(s)
        return sorted(up)

    def _choice(self, o, xn):
        """The in-voxel choice (chemistry by cumulative comparison, then hops species by species, neighbour by
        neighbour, by subtraction): sets the new counts in xn, and w, sp for a hop. Shared with rdme_warp."""
        S, ND = self.S, self.ND
        o += ["        w = -1", "        sp = -1", "        c = UZERO"]
        for j, (rs, ps, k) in enumerate(self.reactions):          # cumulative chemistry sums first, then the choice
            o.append("        ch%d = %s%s" % (j, ("ch%d + " % (j - 1)) if j else "", self._kterm(j, _hfactor(xn, rs))))
        if self.reactions:
            o.append("        c = ch%d" % (len(self.reactions) - 1))
        first = True
        for j, (rs, ps, k) in enumerate(self.reactions):
            o.append("        %s r < ch%d:" % ("if" if first else "elif", j))
            net = {}
            for s in rs: net[s] = net.get(s, 0) - 1
            for s in ps: net[s] = net.get(s, 0) + 1
            moved = [(s, d) for s, d in sorted(net.items()) if d != 0]
            o += ["            x%d += %d" % (s, d) for s, d in moved] or ["            pass"]
            first = False
        hops = [s for s in range(S) if self.KH[s] > 0]
        if hops:
            o.append("        else:" if not first else "        if True:")
            o.append("            r = r - c")
            for s in hops:
                o += ["            if sp < 0:",
                      "                hq = %s" % self._hterm(s, "x%d" % s),
                      "                for kk in range(%s):" % self._deg(s, "dg"),
                      "                    if r < hq:",
                      "                        w = NB[%s]" % ("v * %d + kk" % ND if not self.masked else "(v * %d + %d) * %d + kk" % (self.SH, self.hslot[s], ND)),
                      "                        sp = %d" % s,
                      "                        x%d -= 1" % s,
                      "                        break",
                      "                    r = r - hq"]
        return hops

    def _overcount(self, o, hops, ind, lean):
        """16-bit counts: a count about to pass 65535 stops the walker before the event is written (fl = 1); run()
        then reruns with 32-bit counts. The test is on the event's new counts, identical in every lane."""
        if not lean:
            return
        conds = ["x%d > 65535" % s for s in self._rising()] + ["(w >= 0 and y%d > 65535)" % s for s in hops]
        if conds:
            o += [ind + "if %s:" % " or ".join(conds), ind + "    fl = 1", ind + "    break"]

    def source(self, cnt="i32"):
        S, V, B, NG, ND = self.S, self.lat.V, self.B, self.NG, self.ND
        lean = cnt == "u16"
        cols = self.layout == "cols"
        X = (lambda q: "XS[%s, i]" % q) if cols else (lambda q: "XS[i, %s]" % q)
        TRr = (lambda q: "TR[%s, i]" % q) if cols else (lambda q: "TR[i, %s]" % q)
        xn = ["x%d" % s for s in range(S)]
        yn = ["y%d" % s for s in range(S)]
        aprop = self._aprop

        o = ["def walker(XS, TR, i, s, tau, init, NB, DEG):",
             "    fl = 0",
             "    if init != 0:",
             "        for p in range(%d):" % (2 * NG),
             "            %s = UZERO" % TRr("p"),
             "        for v in range(%d):" % V,
             "            dg = DEG[v]"]
        o += ["            x%d = I64(%s)" % (k, X("v * %d + %d" % (S, k))) for k in range(S)]
        o += ["            %s = %s + (%s)" % (TRr("%d + v // %d" % (NG, B)), TRr("%d + v // %d" % (NG, B)), aprop(xn, "dg")),
              "        for p in range(%d, 0, -1):" % (NG - 1),
              "            %s = %s + %s" % (TRr("p"), TRr("2 * p"), TRr("2 * p + 1")),
              "    t = T(0.0)", "    ev = 0", "    mx = UZERO", "    while True:",
              "        tot = %s" % TRr(1),
              "        if tot == UZERO:", "            break",
              "        if tot >= LIMIT:", "            ev = OVERFLOW", "            break",
              "        if tot > mx:", "            mx = tot"]
        o += ["        " + ln for ln in _clock_lines()]
        o += ["        node = 1",
              "        while node < %d:" % NG,
              "            l = %s" % TRr("2 * node"),
              "            g = r >= l",                                   # branchless: no misprediction, no divergence
              "            r = r - l * U(g)",
              "            node = 2 * node + int(g)",
              "        v = (node - %d) * %d" % (NG, B)]
        # the leaf's voxels: totals recomputed from the counts (no stored voxel level), the one holding r found by
        # subtraction; `last` stops the scan at the leaf's last real voxel (never reached without r below its total)
        if B > 1:
            o += ["        last = v + %d" % (B - 1),
                  "        if last > %d:" % (V - 1),
                  "            last = %d" % (V - 1),
                  "        while True:",
                  "            dg = DEG[v]"]
            o += ["            x%d = I64(%s)" % (k, X("v * %d + %d" % (S, k))) for k in range(S)]
            o += ["            a0 = %s" % aprop(xn, "dg"),
                  "            if r < a0 or v >= last:",
                  "                break",
                  "            r = r - a0",
                  "            v += 1"]
        else:
            o += ["        dg = DEG[v]"]
            o += ["        x%d = I64(%s)" % (k, X("v * %d + %d" % (S, k))) for k in range(S)]
            o += ["        a0 = %s" % aprop(xn, "dg")]
        o += ["        b = v * %d" % S]
        hops = self._choice(o, xn)
        o += ["        if w >= 0:",
              "            bw = w * %d" % S,
              "            dw = DEG[w]"]
        o += ["            y%d = I64(%s)" % (k, X("bw + %d" % k)) for k in range(S)]
        o += ["            aw0 = %s" % aprop(yn, "dw")]
        for s in hops:
            o += ["            if sp == %d:" % s, "                y%d += 1" % s]
        self._overcount(o, hops, "        ", lean)
        o += ["        %s = x%d" % (X("b + %d" % k), k) for k in range(S)]
        o += ["        d = (%s) - a0" % aprop(xn, "dg"),
              "        node = %d + v // %d" % (NG, B),
              "        while node >= 1:",
              "            %s = %s + d" % (TRr("node"), TRr("node")),
              "            node = node >> 1",
              "        if w >= 0:"]
        o += ["            %s = y%d" % (X("bw + %d" % k), k) for k in range(S)]
        o += ["            d = (%s) - aw0" % aprop(yn, "dw"),
              "            node = %d + w // %d" % (NG, B),
              "            while node >= 1:",
              "                %s = %s + d" % (TRr("node"), TRr("node")),
              "                node = node >> 1",
              "        ev += 1",
              "    return s, ev, mx, fl"]
        return "\n".join(o)

    def _walker(self, cnt, nlog=None, krate=None):
        env = {"math": math, "I64": I64, "F": cg.F, "T": cg.T, "U": cg.U, "GAMMA": cg.GAMMA, "M1": cg.M1, "M2": cg.M2,
               "S30": cg.S30, "S27": cg.S27, "S31": cg.S31, "S32": cg.S32, "S40": cg.S40, "M32": cg.M32,
               "UZERO": cg.UZERO, "LIMIT": cg.LIMIT, "OVERFLOW": cg.OVERFLOW, "INVS": cg.F(2.0 ** -self.bits),
               "nlog": nlog if nlog is not None else nb.njit(_nlog)}
        if self.shifted():                        # only then: an unshifted model's environment is exactly as before
            env["krate"] = krate if krate is not None else krate_function(nb.njit)
        src = self.source(cnt)
        exec(src, env)
        fn = env["walker"]
        fn.__ezg_env__ = {k: v for k, v in env.items() if k != "walker"}
        return fn

    def _build(self, cnt):
        if cnt in self._kern:
            return self._kern[cnt]
        key = (self.device, self.layout, self.bits, cnt, self.source(cnt), self.NB.tobytes(), self.DEG.tobytes())
        if key in _CACHE:
            self._kern[cnt] = _CACHE[key]; return _CACHE[key]
        if self.device == "cpu":
            w = nb.njit(error_model="numpy")(self._walker(cnt))

            @nb.njit(parallel=True, error_model="numpy")
            def run(XS, TR, S, EV, MX, FL, tau, init, NB, DEG):
                for i in nb.prange(XS.shape[0]):
                    s, ev, mx, fl = w(XS, TR, i, S[i], tau, init, NB, DEG)
                    S[i] = s
                    EV[i] += ev
                    if mx > MX[i]:
                        MX[i] = mx
                    if fl > FL[i]:
                        FL[i] = fl
            k = run
        else:
            from ezgillespz._backend import GpuKernelSpec, KernelSpec, get_backend
            be = get_backend("auto" if self.device == "gpu" else self.device)
            if be is None:
                from .._backend import no_gpu_error
                raise no_gpu_error()
            from .._backend import refuse_hip
            refuse_hip(be, "the one-lane RDME engine (LatticeEngine)", instead="rdme.WarpLatticeEngine runs on HIP, with the same walkers")
            if be.name == "metal":
                from .. import _metal
                from . import _metal_rdme as _mr
                kern = _mr.build_metal_lattice_kernel(self, cnt)
                dNB = _metal.to_device(np.ascontiguousarray(self.NB, dtype=I32))
                dDEG = _metal.to_device(np.ascontiguousarray(self.DEG, dtype=I64 if self.masked else I32))
                k = ("metal", kern, dNB, dDEG)
            else:
                w = self._walker(cnt, be.device_function(_nlog), krate_function(be.device_function) if self.shifted() else None)
                cols = self.layout == "cols"
                walk = KernelSpec(
                    "kern", be.device_function(w), scalars={"tau": np.float64, "init": np.int32},
                    tables=[("NB", self.NB), ("DEG", self.DEG)],
                    arrays={"S": (U64, None), "EV": (I64, None), "MX": (U64, None), "FL": (I64, None),
                            "XS": (_DT[cnt], "nwalkers" if cols else self.lat.V * self.S),
                            "TR": (U64, "nwalkers" if cols else 2 * self.NG)},
                    subs={"i": None, "s": "S"},
                    writeback=[("set", "S", 0), ("add", "EV", 1), ("max", "MX", 2), ("max", "FL", 3)],
                    constants=w.__ezg_env__, module_globals=dict(cg.__dict__))
                k = (be, be.build(GpuKernelSpec(key, None, be.finish_spec(walk))))
        self._kern[cnt] = _CACHE[key] = k
        return k

    def lean(self, x0=None):
        """The counts' storage for this run: 16 bits unless counts='i32' or x0 already passes 65535."""
        if self.counts == "i32":
            return "i32"
        return "u16" if x0 is None or int(np.max(x0)) <= 65535 else "i32"

    def bytes_per_walker(self, cnt="u16"):
        return _DT[cnt]().itemsize * self.lat.V * self.S + 8 * 2 * self.NG + 32

    # ---- running
    def run(self, x0, n, times, seed=1, chunks=1):
        """n walkers from x0 ((V, S), or (n, V, S) for one state per walker), snapshots at `times` (increasing, from
        0; one pass, the state carried across). Returns a list of (n, V, S) int32 arrays; self.last_events,
        self.last_max, self.last_seeds, self.seconds (kernel time) and self.last_counts ('u16' or 'i32') are set.
        With 16-bit counts, a walker whose count would pass 65535 stops and flags; the whole run is then repeated
        with 32-bit counts from the same seeds (the walkers are deterministic, so the result is the same as a 32-bit
        run's)."""
        if self.bits is None:
            raise ValueError("set the scale first (choose_scale or set_scale)")
        tt = [float(t) for t in times]
        if not tt or not all(math.isfinite(t) for t in tt) or tt[0] < 0 or any(b < a for a, b in zip(tt, tt[1:])):
            raise ValueError("times must be finite, >= 0 and not decreasing (got %r)" % (list(times),))
        if isinstance(chunks, bool) or int(chunks) != chunks or chunks < 1:   # sweep 1 Dec F3: 0 / -2 returned x0
            raise ValueError("chunks must be a whole number >= 1, got %r" % (chunks,))
        A = np.asarray(x0)                    # x0 = -1 ran as 65535 in 16-bit counts (sweep 29 Nov W1)
        if A.size:
            if A.dtype.kind == "b" or A.dtype.kind not in "iuf":
                raise ValueError("x0 must hold molecule counts (integers), got dtype %s" % A.dtype)
            if A.dtype.kind == "f" and not (np.isfinite(A).all() and (A == np.floor(A)).all()):
                raise ValueError("x0 holds counts that are not whole numbers")
            if A.min() < 0:
                raise ValueError("x0 holds a negative count (%r)" % (A.min(),))
            if A.max() >= 2 ** 31:
                raise ValueError("x0 holds a count >= 2^31 (%r); the lattice keeps counts below 2^31" % (A.max(),))
        cnt = self.lean(x0)
        out = self._run(x0, n, times, seed, chunks, cnt)
        if out is None:
            out = self._run(x0, n, times, seed, chunks, "i32")
            self.reruns = getattr(self, "reruns", 0) + 1
        return out

    def _run(self, x0, n, times, seed, chunks, cnt):
        k = self._build(cnt)
        V, S = self.lat.V, self.S
        x0 = np.asarray(x0)
        X = (np.broadcast_to(x0.reshape(1, V * S), (n, V * S)) if x0.ndim <= 2 else x0.reshape(n, V * S)).astype(_DT[cnt])
        Sd = seeds_for(n, seed); EV = np.zeros(n, I64); MX = np.zeros(n, U64); FL = np.zeros(n, I64)
        out, t_prev, sec = [], 0.0, 0.0
        if self.device == "cpu":
            XS = np.ascontiguousarray(X); TR = np.zeros((n, 2 * self.NG), U64)
            first = True
            for t in times:
                span = float(t) - t_prev; t_prev = float(t)
                t0 = time.perf_counter()
                for c in range(chunks):
                    k(XS, TR, Sd, EV, MX, FL, span / chunks, 1 if first else 0, self.NB, self.DEG)
                    first = False
                sec += time.perf_counter() - t0
                if FL.any():
                    return None
                out.append(XS.reshape(n, V, S).astype(I32))
        elif isinstance(k, tuple) and len(k) == 4 and k[0] == "metal":
            from . import _metal_rdme as _mr
            _tag, kern, dNB, dDEG = k
            out, EV, MX, Sd, sec = _mr.metal_run_lattice(self, kern, dNB, dDEG, X, Sd, n, times, chunks, cnt)
            if out is None:
                return None
        else:
            be, pair = k
            cols = self.layout == "cols"
            d = {"S": be.to_device(Sd), "EV": be.to_device(EV), "MX": be.to_device(MX), "FL": be.to_device(FL),
                 "XS": be.to_device(np.ascontiguousarray(X.T) if cols else np.ascontiguousarray(X)),
                 "TR": be.device_array((2 * self.NG, n) if cols else (n, 2 * self.NG), U64)}
            blocks = (n + self.tpb - 1) // self.tpb
            first = True
            for t in times:
                span = float(t) - t_prev; t_prev = float(t)
                be.synchronize(); t0 = time.perf_counter()
                for c in range(chunks):
                    pair.launch_walk(blocks, self.tpb, d, {"tau": span / chunks, "init": 1 if first else 0, "nwalkers": n})
                    first = False
                be.synchronize(); sec += time.perf_counter() - t0
                if d["FL"].copy_to_host().any():
                    return None
                h = d["XS"].copy_to_host()
                out.append((h.T if cols else h).reshape(n, V, S).astype(I32))
            EV, MX, Sd = d["EV"].copy_to_host(), d["MX"].copy_to_host(), d["S"].copy_to_host()
        if (EV < 0).any():
            raise RuntimeError("a walker overflowed its fixed-point total; lower the scale")
        self.last_events, self.last_max, self.last_seeds, self.seconds, self.last_counts = EV, MX, Sd, sec, cnt
        return out


_DT = {"u16": np.uint16, "i32": I32}
_CACHE = {}
