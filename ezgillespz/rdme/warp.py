"""
Lanes per walker for the reaction-diffusion master equation: the lattice engine's events, with a group of G GPU lanes
working on each walker (the cooperative design of ezgillespz.nf.coop_rule_kernel, applied to a sum tree over voxels).
CUDA, Metal and AMD (HIP, RDNA GPUs). The fastest RDME engine of the package on a GPU.

A group of G lanes (4, 8, 16 or 32) per walker, so 32 / G walkers share a warp and the scalar work of an event (clock,
random numbers, the in-voxel choice) is done once per walker per instruction. Every lane holds the walker's scalar
state and follows the same control flow (the group never diverges); the linear parts are split over the lanes with
the cooperative kernel's own primitives, taken from its source (gscan: the group's prefix sum by shuffles; gbits: the
group's ballot); the group's first lane writes the state, then the group synchronises. The tree is A-ary (A = 32 by
default): at each level each lane reads u = A / G consecutive entries, so a level is one coalesced read of A words
per walker. After the choice, lanes 0..L-2 add the change to the stored levels 1..L-1 of the path, one level each.

The voxels' own totals are not stored (recomputed from the counts at the bottom of the search). Counts are 16 bits;
a walker whose count would pass 65535 stops before writing the event and flags, and run() repeats the whole run with
32-bit counts from the same seeds.

The voxel found is the unique one whose cumulative interval holds r, and r's remainder is the same, whatever the
tree's arity, the group's size, or which levels are stored, so every G gives exactly the CPU LatticeEngine's walkers
from the same seeds and scale (tests/test_rdme.py).

Use:
    from ezgillespz import rdme
    eng = rdme.WarpLatticeEngine(rdme.Lattice((64, 64)), ["A"], {"A": 1.0}, [([], ["A"], 0.5), (["A"], [], 0.1)], G=8)
    eng.choose_scale(x0, tau)
    snaps = eng.run(x0, n, times, seed=1)
"""
import math, time

import numpy as np

from .. import codegen_kernel as cg
from ..species_kernel import seeds_for, _nlog
from .engine import LatticeEngine, _DT, _clock_lines, krate_function

I32, I64, U64, F64 = np.int32, np.int64, np.uint64, np.float64
FULL = 0xFFFFFFFF


def _group_primitives(G):
    """The lane-group primitives of the network-free engine's cooperative kernel (ezgillespz.nf.coop_rule_kernel:
    gscan, the group's inclusive prefix sum; gbits, the group's ballot; lowest), taken from its source so that both
    kernels run the same code, with GMASK filled in for this G."""
    from ..nf import coop_rule_kernel as crk
    src = crk._SRC
    a, b = src.index("def gscan"), src.index("def k_walk")
    return src[a:b].replace("GMASK", "I64(%d)" % ((1 << G) - 1))


class WarpLatticeEngine(LatticeEngine):
    """Same model and scale handling as LatticeEngine (whose CPU engine is the reference); runs on CUDA with a group of
    G lanes per walker (G = 4, 8, 16 or 32, so 32 / G walkers share a warp), the conventions of the network-free
    engine's cooperative kernel: every lane holds the walker's scalar state and follows the same control flow, the
    linear parts are split over the lanes (gscan, gbits), the group's first lane writes, then the group synchronises.
    Each lane reads u = A / G consecutive tree entries per level, so one level of the A-ary tree is one coalesced read
    of A words per walker. tpb: threads per block."""

    def __init__(self, lattice, species, D, reactions, h=1.0, G=8, arity=32, tpb=128, counts="auto", masks=None,
                 rate_tol=None, rounding="warn", rate_shift=None, device="gpu"):
        super().__init__(lattice, species, D, reactions, h=h, device=device, layout="rows", tpb=tpb, counts=counts, masks=masks,
                         rate_tol=rate_tol, rounding=rounding, rate_shift=rate_shift)
        if G not in (4, 8, 16, 32) or arity % G or arity < G:
            raise ValueError("lanes per walker G in 4, 8, 16, 32; arity a multiple of G")
        self.G, self.A, self.u = G, arity, arity // G
        V, A = lattice.V, arity
        sizes, m = [], V
        while True:
            g = (m + A - 1) // A                  # groups of A at this level
            sizes.append(A * g)
            if g == 1:
                break
            m = g
        self.levels = len(sizes)                  # L; level 0 = the voxels (not stored), level L-1 the single top group
        self.sizes = sizes
        self.offs = [None] + [int(sum(sizes[1:l])) for l in range(1, len(sizes))]
        self.ntr = int(sum(sizes[1:]))            # stored words: levels 1..L-1

    def bytes_per_walker(self, cnt="u16"):
        return _DT[cnt]().itemsize * self.lat.V * self.S + 8 * self.ntr + 32

    def source(self, cnt="i32"):
        S, V, ND, L, G, A, u = self.S, self.lat.V, self.ND, self.levels, self.G, self.A, self.u
        offs, sizes = self.offs, self.sizes
        lean = cnt == "u16"
        X = lambda q: "XS[i, %s]" % q
        xn = ["x%d" % s for s in range(S)]
        yn = ["y%d" % s for s in range(S)]
        aprop = self._aprop

        def entries(ind, k0, leaf):
            # this lane's u consecutive entries: stored sums (levels >= 1), or voxel totals from the counts (level 0)
            out = [ind + "k0 = %s" % k0]
            for q in range(u):
                if leaf:
                    zn = ["z%d_%d" % (q, s) for s in range(S)]
                    out += [ind + "e%d = UZERO" % q,
                            ind + "if k0 + %d < %d:" % (q, V),
                            ind + "    dq = DEG[k0 + %d]" % q]
                    out += [ind + "    %s = I64(XS[i, (k0 + %d) * %d + %d])" % (zn[s], q, S, s) for s in range(S)]
                    out += [ind + "    e%d = %s" % (q, aprop(zn, "dq"))]
                else:
                    out.append(ind + "e%d = TR[i, k0 + %d]" % (q, q))
                out.append(ind + ("c%d = e0" % q if q == 0 else "c%d = c%d + e%d" % (q, q - 1, q)))
            out += [ind + "incl = gscan(mk, c%d, g)" % (u - 1)]
            return out

        def choose(ind, first):
            # f: the lane whose share holds r; qs: the entry inside that lane's share; both broadcast from lane f
            out = [ind + "f = I64(cuda.popc(gbits(mk, incl <= r, base)))",
                   ind + "ex = incl - c%d" % (u - 1),
                   ind + "rl = r - ex",
                   ind + "qs = I64(0)"]
            for q in range(u):
                out += [ind + "if c%d <= rl:" % q, ind + "    qs += 1"]
            out += [ind + "sub = ex"]
            for q in range(u):
                out += [ind + "if qs > %d:" % q, ind + "    sub = ex + c%d" % q]
            out += [ind + "qsf = cuda.shfl_sync(mk, qs, base + f)",
                    ind + "r = r - U(cuda.shfl_sync(mk, I64(sub), base + f))",
                    ind + ("p = f * %d + qsf" % u if first else "p = p * %d + f * %d + qsf" % (A, u))]
            return out

        def path(ind, vox):
            # the stored levels 1..L-1, one lane each
            out = []
            for l in range(1, L):
                out += [ind + "if g == %d:" % ((l - 1) % G), ind + "    TR[i, %d + (%s // %d)] += d" % (offs[l], vox, A ** l)]
            return out

        o = ["def kern(XS, TR, S, EV, MX, FL, tau, init, NB, DEG, n):",
             "    tid = I64(cuda.grid(1))",
             "    i = tid // G",
             "    g = tid - i * G",
             "    base = I64(cuda.laneid) - g",
             "    mk64 = I64(%d) << base" % ((1 << G) - 1),
             "    if mk64 >= I64(0x80000000):",
             "        mk64 = mk64 - I64(0x100000000)",
             "    mk = np.int32(mk64)",
             "    if i >= n:",
             "        return",
             "    fl = 0"]
        if L >= 2:
            o += ["    if init != 0:",
                  "        q = g",
                  "        while q < %d:" % sizes[1],
                  "            acc = UZERO",
                  "            for cc in range(%d):" % A,
                  "                v = q * %d + cc" % A,
                  "                if v < %d:" % V,
                  "                    dg = DEG[v]"]
            o += ["                    x%d = I64(%s)" % (k, X("v * %d + %d" % (S, k))) for k in range(S)]
            o += ["                    acc = acc + (%s)" % aprop(xn, "dg"),
                  "            TR[i, %d + q] = acc" % offs[1],
                  "            q += G",
                  "        cuda.syncwarp(mk)"]
            for l in range(2, L):
                o += ["        q = g",
                      "        while q < %d:" % sizes[l],
                      "            acc = UZERO",
                      "            if q * %d < %d:" % (A, sizes[l - 1]),
                      "                for cc in range(%d):" % A,
                      "                    acc = acc + TR[i, %d + q * %d + cc]" % (offs[l - 1], A),
                      "            TR[i, %d + q] = acc" % offs[l],
                      "            q += G",
                      "        cuda.syncwarp(mk)"]
        o += ["    s = S[i]", "    t = T(0.0)", "    ev = 0", "    mx = UZERO", "    while True:"]
        o += entries("        ", ("%d + g * %d" % (offs[L - 1], u)) if L >= 2 else "g * %d" % u, L == 1)
        o += ["        tot = U(cuda.shfl_sync(mk, I64(incl), base + G - 1))",
              "        if tot == UZERO:", "            break",
              "        if tot >= LIMIT:", "            ev = OVERFLOW", "            break",
              "        if tot > mx:", "            mx = tot"]
        o += ["        " + ln for ln in _clock_lines()]
        o += choose("        ", True)
        for l in range(L - 2, -1, -1):
            o += entries("        ", ("%d + p * %d + g * %d" % (offs[l], A, u)) if l >= 1 else "p * %d + g * %d" % (A, u), l == 0)
            o += choose("        ", False)
        o += ["        v = p", "        b = v * %d" % S, "        dg = DEG[v]"]
        o += ["        x%d = I64(%s)" % (k, X("b + %d" % k)) for k in range(S)]
        o += ["        a0 = %s" % aprop(xn, "dg")]
        hops = self._choice(o, xn)
        o += ["        if w >= 0:", "            bw = w * %d" % S, "            dw = DEG[w]"]
        o += ["            y%d = I64(%s)" % (k, X("bw + %d" % k)) for k in range(S)]
        o += ["            aw0 = %s" % aprop(yn, "dw")]
        for s in hops:
            o += ["            if sp == %d:" % s, "                y%d += 1" % s]
        self._overcount(o, hops, "        ", lean)
        o += ["        d = (%s) - a0" % aprop(xn, "dg"),
              "        dd2 = UZERO",
              "        if w >= 0:",
              "            dd2 = (%s) - aw0" % aprop(yn, "dw")]
        o += ["        cuda.syncwarp(mk)",                         # every lane has read what it needs before any write
              "        if g == 0:"]
        o += ["            %s = x%d" % (X("b + %d" % k), k) for k in range(S)]
        o += ["            if w >= 0:"]
        o += ["                %s = y%d" % (X("bw + %d" % k), k) for k in range(S)]
        o += path("        ", "v")
        if L >= 2:
            o += ["        if w >= 0:", "            d = dd2", "            cuda.syncwarp(mk)"]
            o += path("            ", "w")
        o += ["        cuda.syncwarp(mk)",
              "        ev += 1",
              "    if g == 0:",
              "        S[i] = s",
              "        EV[i] += ev",
              "        if mx > MX[i]:",
              "            MX[i] = mx",
              "        if fl > FL[i]:",
              "            FL[i] = fl"]
        return "\n".join(o)

    def _build(self, cnt):
        if cnt in self._kern:
            return self._kern[cnt]
        from .._backend import get_backend
        be = get_backend("auto" if self.device == "gpu" else self.device)
        if be is None:
            from .._backend import no_gpu_error
            raise no_gpu_error()
        if be.name == "hip":
            from . import _hip_rdme
            self._kern[cnt] = _hip_rdme.build(be, self, cnt, _CACHE)
            return self._kern[cnt]
        if be.name == "metal":
            key = ("metal-lanes", self.G, self.A, self.bits, cnt, self.source(cnt), self.NB.tobytes(), self.DEG.tobytes())
            if key in _CACHE:
                self._kern[cnt] = _CACHE[key]; return _CACHE[key]
            from .. import _metal
            from . import _metal_rdme as _mr
            kern = _mr.build_metal_warp_kernel(self, cnt)
            dNB = _metal.to_device(np.ascontiguousarray(self.NB, dtype=I32))
            dDEG = _metal.to_device(np.ascontiguousarray(self.DEG, dtype=I64 if self.masked else I32))
            k = ("metal", kern, dNB, dDEG)
            self._kern[cnt] = _CACHE[key] = k
            return k
        key = ("lanes", self.G, self.A, self.bits, cnt, self.source(cnt), self.NB.tobytes(), self.DEG.tobytes())
        if key in _CACHE:
            self._kern[cnt] = _CACHE[key]; return _CACHE[key]
        from .._cuda import cuda
        env = {"cuda": cuda, "np": np, "math": math, "F": cg.F, "T": cg.T, "U": cg.U, "I64": np.int64,
               "GAMMA": cg.GAMMA, "M1": cg.M1, "M2": cg.M2, "S30": cg.S30, "S27": cg.S27, "S31": cg.S31, "S32": cg.S32,
               "S40": cg.S40, "M32": cg.M32, "UZERO": cg.UZERO, "LIMIT": cg.LIMIT, "OVERFLOW": cg.OVERFLOW,
               "INVS": cg.F(2.0 ** -self.bits), "G": self.G, "nlog": cuda.jit(device=True)(_nlog)}
        if self.shifted():                    # a constant with its own shift (engine.set_scale): krate on the device
            env["krate"] = krate_function(cuda.jit(device=True))
        exec(_group_primitives(self.G), env)
        for nm in ("gscan", "gbits", "lowest"):
            env[nm] = cuda.jit(device=True)(env[nm])
        exec(self.source(cnt), env)
        kern = cuda.jit(env["kern"])
        k = (cuda, kern, cuda.to_device(self.NB), cuda.to_device(self.DEG))
        self._kern[cnt] = _CACHE[key] = k
        return k

    def _run(self, x0, n, times, seed, chunks, cnt):
        built = self._build(cnt)
        V, S = self.lat.V, self.S
        x0 = np.asarray(x0)
        X = (np.broadcast_to(x0.reshape(1, V * S), (n, V * S)) if x0.ndim <= 2 else x0.reshape(n, V * S)).astype(_DT[cnt])
        if built[0] in ("metal", "hip"):
            Sd = seeds_for(n, seed)
            if built[0] == "hip":
                from . import _hip_rdme
                out, EV, MX, Sd, sec = _hip_rdme.run_warp(self, built, X, Sd, n, times, chunks)
            else:
                from . import _metal_rdme as _mr
                _tag, kern, dNB, dDEG = built
                out, EV, MX, Sd, sec = _mr.metal_run_warp(self, kern, dNB, dDEG, X, Sd, n, times, chunks, cnt)
            if out is None:
                return None
            if (EV < 0).any():
                raise RuntimeError("a walker overflowed its fixed-point total; lower the scale")
            self.last_events, self.last_max, self.last_seeds, self.seconds, self.last_counts = EV, MX, Sd, sec, cnt
            return out
        cuda, kern, dNB, dDEG = built
        dX = cuda.to_device(np.ascontiguousarray(X))
        dTR = cuda.device_array((n, max(1, self.ntr)), U64)
        dS = cuda.to_device(seeds_for(n, seed)); dEV = cuda.to_device(np.zeros(n, I64)); dMX = cuda.to_device(np.zeros(n, U64))
        dFL = cuda.to_device(np.zeros(n, I64))
        blocks = (self.G * n + self.tpb - 1) // self.tpb
        out, t_prev, sec, first = [], 0.0, 0.0, True
        for t in times:
            span = float(t) - t_prev; t_prev = float(t)
            cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(chunks):
                kern[blocks, self.tpb](dX, dTR, dS, dEV, dMX, dFL, span / chunks, 1 if first else 0, dNB, dDEG, n)
                first = False
            cuda.synchronize(); sec += time.perf_counter() - t0
            if dFL.copy_to_host().any():
                return None
            out.append(dX.copy_to_host().reshape(n, V, S).astype(I32))
        EV, MX, Sd = dEV.copy_to_host(), dMX.copy_to_host(), dS.copy_to_host()
        if (EV < 0).any():
            raise RuntimeError("a walker overflowed its fixed-point total; lower the scale")
        self.last_events, self.last_max, self.last_seeds, self.seconds, self.last_counts = EV, MX, Sd, sec, cnt
        return out


_CACHE = {}
