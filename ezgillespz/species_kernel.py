"""
Species-centred exact stochastic kernel (a partial-propensity direct method) for CPU and GPU.

Instead of one stored rate per reaction, each walker stores one number per species.
For species s with count x_s, the summed rate of the reactions it "owns" is

    G_s = x_s * ( U_s  +  H_s * (x_s - 1)  +  B_s )

  U_s  sum of rate constants of its one-reactant reactions            (fixed)
  H_s  sum of rate constants of its s + s reactions                   (fixed)
  B_s  sum over the two-reactant pairs it owns of  K_pair * x_partner  (kept per walker)

Every two-reactant pair is owned by exactly one of its two species (the one with more partners).
The G_s are the leaves of a sum tree. An event picks a species from the tree, then a reaction
inside that species' group by walking only the partners that are present, found by intersecting
a fixed bitmap of the species' partners with the walker's bitmap of present species.

After a firing, for each species whose count changed:
  - owners that are present and have it as a partner get B and G adjusted (found by bitmap too);
  - its own G is recomputed; if it has just appeared, its B is rebuilt from its present partners
    (B is not maintained while a species is absent, since G is zero whatever B is).
Reactions with no reactant or with three or more reactants get leaves of their own.

Bitmap scans cost what the event needs, not what the network is: each species keeps only the bitmap
words where it has partners (a short list for a typical species, every word for a hub), and each
walker keeps a one-bit-per-word summary of which presence words are non-empty. A scan visits the
intersection of the two, so a hub pays for the words where something is present and a small species
pays for its one or two words.

All rates are exact 64-bit fixed-point integers (BioNetGen convention), as in network.py.
"""
import ast, contextlib, math, os, time
import numpy as np
from . import _inputs
import numba as nb

U = np.uint64
F = np.float32
T = np.float64
GAMMA, M1, M2 = U(0x9E3779B97F4A7C15), U(0xBF58476D1CE4E5B9), U(0x94D049BB133111EB)
S30, S27, S31, S32, S40 = U(30), U(27), U(31), U(32), U(40)
M32, UZERO, U1, LIMIT = U(0xFFFFFFFF), U(0), U(1), U(1 << 62)
HALF, INV24 = F(0.5), F(2.0 ** -24)
C1, C2, C4, H01 = U(0x5555555555555555), U(0x3333333333333333), U(0x0F0F0F0F0F0F0F0F), U(0x0101010101010101)
SH1, SH2, SH4, SH56 = U(1), U(2), U(4), U(56)
OVERFLOW = -(1 << 40)
BADSEL = -(1 << 41)                 # a selection walked off the end of its list: an invariant was broken
# A count passed 2^31 - 1, which the int32 state cannot hold (audit 1 Dec 2026 A2): the walker stores 2^31 - 1 and stops.
# Flag "count", apart from "overflow": a coarser fixed-point scale cannot clear it. Far below OVERFLOW so that OVERFLOW
# repeated over many chunks (-2^40 each) never reads as a count.
COUNTOVER = -(1 << 56)
CMAX = (1 << 31) - 1


def flag_of(events):
    """The failure a run's event counters carry: None, "count" (a count passed 2^31 - 1), "badsel" or "overflow"
    (the total rate reached 2^62). The engines of every kind return it as out["flag"] (audit 1 Dec 2026 A3)."""
    ev = np.asarray(events)
    if ev.size == 0 or int(ev.min()) >= 0:
        return None
    m = int(ev.min())
    if m < COUNTOVER // 2 + COUNTOVER // 4:
        return "count"
    if m < BADSEL // 2 + BADSEL // 4:
        return "badsel"
    return "overflow"


def max_gain(model):
    """The most one firing adds to one species' count (0 if none adds): the bound count_wraps uses."""
    sp, si, sv = np.asarray(model.sp), np.asarray(model.si), np.asarray(model.sv)
    g = 0
    for j in range(len(sp) - 1):
        net = {}
        for p in range(sp[j], sp[j + 1]):
            net[int(si[p])] = net.get(int(si[p]), 0) + int(sv[p])
        g = max([g] + list(net.values()))
    return g


def count_wraps(X0max, X, EV, gain):
    """Flag (EV = COUNTOVER) the unflagged walkers whose int32 counts wrapped in a segment of a kernel that counts in
    int64 and stores int32 only between chunks (the generated walker; audit 1 Dec 2026 A2). Exact, no walker missed:
    a count that passed 2^31 - 1 is stored negative, and comes back to >= 0 (or wraps past 2^32 from below) only after
    at least 2^32 - x0 births; so a walker is flagged iff a stored count is negative or events x gain reaches
    2^32 - max(x0) (2^31 or more births in one segment, the only case flagged without a wrap). X0max: each walker's
    largest starting count."""
    if len(EV) == 0:
        return EV
    bad = (np.asarray(X) < 0).any(axis=1)
    if gain > 0:
        bad |= np.asarray(EV, np.int64) >= ((1 << 32) - np.asarray(X0max, np.int64) + gain - 1) // gain
    EV[bad & (EV >= 0)] = COUNTOVER
    return EV


# ----------------------------------------------------------------------------- static layout
class Layout3:
    """Fixed, walker-independent tables for the species-centred kernel, built from a NetModel
    (see network.py) after its fixed-point scale has been chosen."""

    def __init__(self, m, bshift=6, compact=True, heavy=None):
        # heavy: which owners keep a partner tree (below). None (the default): none does, the walkers are the ones
        # without trees. An int: owners with at least that many pairs. An array of ns ints: a per-species threshold
        # (tree_gate's answer, gate_thresholds).
        ns, nr, K = m.ns, m.nr, m.K
        self.ns, self.nr, self.bshift = ns, nr, bshift
        self.nwords = nw = (ns + 63) // 64
        uni = [[] for _ in range(ns)]; homo = [[] for _ in range(ns)]
        pairs = {}; zero = []; gen = []
        rfun = getattr(m, "rfun", np.full(nr, -1, np.int32))
        for q, rs in enumerate(m.reactants):
            if rfun[q] >= 0: gen.append(q)                 # functional rate law: kept apart with its own stored rate
            elif len(rs) == 0: zero.append(q)
            elif len(rs) == 1: uni[rs[0]].append(q)
            elif len(rs) == 2 and rs[0] == rs[1]: homo[rs[0]].append(q)
            elif len(rs) == 2: pairs.setdefault((min(rs), max(rs)), []).append(q)
            else: gen.append(q)
        deg = np.zeros(ns, np.int64)
        for a, b in pairs:
            deg[a] += 1; deg[b] += 1
        owned = [[] for _ in range(ns)]            # owner -> [(partner, [reactions])]
        partner_of = [[] for _ in range(ns)]       # partner -> [(owner, [reactions])]
        for (a, b), qs in pairs.items():
            o, p = (a, b) if (deg[a], -a) >= (deg[b], -b) else (b, a)
            owned[o].append((p, qs)); partner_of[p].append((o, qs))

        def csr(lists):
            ptr, qq = [0], []
            for l in lists:
                qq += l; ptr.append(len(qq))
            return np.array(ptr, np.int32), np.array(qq or [0], np.int32)
        self.su_ptr, self.su_q = csr(uni)
        self.sh_ptr, self.sh_q = csr(homo)
        self.su_K = K[self.su_q] if any(uni) else np.zeros(1, np.uint64)
        self.sh_K = K[self.sh_q] if any(homo) else np.zeros(1, np.uint64)
        self.Uc = np.array([int(K[l].sum()) if l else 0 for l in uni], np.uint64)
        self.Hc = np.array([int(K[l].sum()) if l else 0 for l in homo], np.uint64)

        op, pK, prs, rq, pkp = [0], [], [0], [], []
        pair_at = {}                                   # (owner, partner) -> its index in pK
        OWNB = np.zeros((ns, nw), np.uint64); OWNR = np.zeros((ns, nw), np.int32)
        for s in range(ns):
            for p, qs in sorted(owned[s]):
                pair_at[(s, p)] = len(pK); pkp.append(p)
                pK.append(int(K[qs].sum())); rq += qs; prs.append(len(rq))
                OWNB[s, p >> 6] |= U(1) << U(p & 63)
            op.append(len(pK))
        tp, tK, tq = [0], [], []
        PRTB = np.zeros((ns, nw), np.uint64); PRTR = np.zeros((ns, nw), np.int32)
        for s in range(ns):
            for o, qs in sorted(partner_of[s]):
                tK.append(int(K[qs].sum())); tq.append(pair_at[(o, s)])
                PRTB[s, o >> 6] |= U(1) << U(o & 63)
            tp.append(len(tK))
        for Bm, Rm in ((OWNB, OWNR), (PRTB, PRTR)):          # rank: set bits in earlier words
            cnt = np.zeros((ns, nw), np.int64)
            for w in range(nw):
                v = Bm[:, w].copy(); c = np.zeros(ns, np.int64)
                while v.any():
                    c += (v & U(1)).astype(np.int64); v >>= U(1)
                cnt[:, w] = c
            Rm[:, 1:] = np.cumsum(cnt, 1)[:, :-1]
        self.op, self.prs = np.array(op, np.int32), np.array(prs, np.int32)
        self.pK = np.array(pK or [0], np.uint64); self.rq = np.array(rq or [0], np.int32)
        self.rK = K[self.rq] if rq else np.zeros(1, np.uint64)
        self.tp = np.array(tp, np.int32); self.tK = np.array(tK or [0], np.uint64)
        self.tq = np.array(tq or [0], np.int64); self.pkp = np.array(pkp or [0], np.int32)
        # Selection inside long fixed lists (one-reactant reactions of a species, zero-order reactions) by binary search
        # over running sums: the first entry whose running sum exceeds the draw, the same entry a linear scan finds.
        suC = np.zeros(max(1, len(self.su_q)), np.uint64)
        for s_ in range(ns):
            a_, b_ = int(self.su_ptr[s_]), int(self.su_ptr[s_ + 1])
            if b_ > a_:
                suC[a_:b_] = np.cumsum(self.su_K[a_:b_].astype(np.uint64))
        self.suC = suC
        self.OWNB, self.OWNR, self.PRTB, self.PRTR = OWNB, OWNR, PRTB, PRTR
        # Compressed form used by the kernels. Per species: a summary bitmap of its non-empty words
        # (xs_b), the index of the first stored word for each summary word (xs_r), and per stored word
        # its mask (xw_m) and the index in pK / tK of its first pair (xw_r).
        self.nsw = nsw = (nw + 63) // 64

        def compress(Bm, Rm, base):
            sb = np.zeros((ns, nsw), np.uint64); sr = np.zeros((ns, nsw), np.int32); mk = []; rk = []
            for s_ in range(ns):
                ws = np.nonzero(Bm[s_])[0]
                for sw in range(nsw):
                    sr[s_, sw] = len(mk)
                    for w in ws[(ws >> 6) == sw]:
                        sb[s_, sw] |= U(1) << U(int(w) & 63)
                        mk.append(int(Bm[s_, w])); rk.append(int(base[s_]) + int(Rm[s_, w]))
            return sb, sr, np.array(mk or [0], np.uint64), np.array(rk or [0], np.int32)
        self.os_b, self.os_r, self.ow_m, self.ow_r = compress(OWNB, OWNR, self.op)
        self.ps_b, self.ps_r, self.pw_m, self.pw_r = compress(PRTB, PRTR, self.tp)

        self.nz = len(zero)
        self.zq = np.array(zero or [0], np.int32); self.zK = K[self.zq] if zero else np.zeros(1, np.uint64)
        self.Zc = U(int(K[zero].sum())) if zero else U(0)
        self.zC = np.cumsum(self.zK.astype(np.uint64)) if zero else np.zeros(1, np.uint64)
        self.ngen = len(gen)
        self.gq = np.array(gen or [0], np.int32)
        sg = [[] for _ in range(ns)]
        for gi, q in enumerate(gen):
            for s in set(m.reactants[q]):
                sg[s].append(gi)
        self.sg_ptr, self.sg_idx = csr(sg)
        # Groups of these reactions (used by the compact kernel): a reaction's rate is its group's factor times the
        # product of its reactant counts. All reactions with the same rate expression form one group, whose factor is
        # the expression's value; a reaction with a constant rate is a group of its own, whose factor is the constant.
        grp_of, grp_fn, grp_K, ggrp = {}, [], [], []
        for gi, q in enumerate(gen):
            key = ("f", int(rfun[q])) if rfun[q] >= 0 else ("c", gi)
            if key not in grp_of:
                grp_of[key] = len(grp_fn); grp_fn.append(int(rfun[q])); grp_K.append(int(K[q]) if rfun[q] < 0 else 0)
            ggrp.append(grp_of[key])
        self.ngrp = len(grp_fn)
        members = [[] for _ in range(self.ngrp)]
        for gi, k in enumerate(ggrp):
            members[k].append(gi)
        self.gp_ptr, self.gp_idx = csr(members)
        self.ggrp = np.array(ggrp or [0], np.int32)
        self.grp_fn = np.array(grp_fn or [-1], np.int32); self.grp_K = np.array(grp_K or [0], np.uint64)
        sf = [[] for _ in range(ns)]                       # species -> groups whose rate expression reads it
        for k, f in enumerate(grp_fn):
            if f >= 0:
                for s in m.fn_species[f]:
                    sf[s].append(k)
        self.sf_ptr, self.sf_idx = csr(sf)
        # species -> the observables (those a rate function reads) it counts in, with its weight
        nobs = getattr(m, "nobs", 0)
        so = [[] for _ in range(ns)]
        for o in range(nobs):
            for s in np.nonzero(m.obs_w[o])[0]:
                so[s].append((o, int(m.obs_w[o][s])))
        ptr, idx, wgt = [0], [], []
        for l in so:
            idx += [o for o, _ in l]; wgt += [w for _, w in l]; ptr.append(len(idx))
        self.nobs = nobs
        self.so_ptr, self.so_idx, self.so_w = np.array(ptr, np.int32), np.array(idx or [0], np.int32), np.array(wgt or [0], np.int64)

        # Compact walker state. B is kept only for species that own pairs (bs: species -> slot, -1 for none; bo: slot ->
        # species), and a tree leaf only for species whose own group can have a rate (lf: species -> leaf, -1 for none;
        # ls: leaf -> species, with one sentinel entry so that its length is nsl + 1). Leaves keep species order, so the
        # tree selects the same species for the same random number as with a leaf per species: trajectories are
        # unchanged. compact=False keeps a B entry and a leaf for every species (the layout before; the wrap guard's).
        owns = np.diff(self.op) > 0
        has_leaf = (self.Uc > 0) | (self.Hc > 0) | owns
        if not compact:
            owns = has_leaf = np.ones(ns, bool)
        self.compact = bool(compact)
        self.bs = np.full(ns, -1, np.int32); self.bs[owns] = np.arange(int(owns.sum()), dtype=np.int32)
        self.bo = np.nonzero(owns)[0].astype(np.int32)
        self.lf = np.full(ns, -1, np.int32); self.lf[has_leaf] = np.arange(int(has_leaf.sum()), dtype=np.int32)
        self.ls = np.append(np.nonzero(has_leaf)[0], -1).astype(np.int32)
        self.nsl = int(has_leaf.sum())
        # Partner trees (species-port PR 3; research trunk snapshot kernels_v6_2026-10-30). Owners chosen by `heavy`
        # keep, after the B slots, a 64-ary sum tree over their pairs in pair order: leaves pK x partner count, one or two
        # levels above, B the root. Selection inside the group descends the tree instead of scanning the present partners
        # and lands on the same pair the scan finds (pairs are in partner order, the scan's order), so a tree changes how a
        # pair is found, not which: the walkers are the ones without trees, draw for draw.
        npair = np.diff(self.op)
        self.hb = np.full(ns, -1, np.int64); self.h1 = np.zeros(ns, np.int64); self.h2 = np.full(ns, -1, np.int64)
        pos = int(owns.sum())
        tree = np.zeros(ns, bool) if heavy is None else (npair >= np.asarray(heavy)) & (npair > 0)
        for o in np.nonzero(tree)[0]:
            n0 = int(npair[o]); n1 = (n0 + 63) >> 6; n2 = (n1 + 63) >> 6 if n1 > 64 else 0
            if n2 > 64:
                raise ValueError("species %d owns %d pairs: more than a two-level partner tree holds" % (o, n0))
            self.hb[o] = pos; self.h1[o] = n0; self.h2[o] = n0 + n1 if n2 else -1
            pos += n0 + n1 + n2
        self.nheavy = int(tree.sum())
        self.nb = max(1, pos)
        self.nleaves = self.nsl + 1 + self.ngen
        B_ = 1 << bshift
        sizes, n = [self.nleaves], self.nleaves
        while True:
            n = (n + B_ - 1) // B_
            sizes.append(n)
            if n == 1:
                break
        off, pos = [], 0
        for l, n in enumerate(sizes):
            off.append(pos)
            pos += n if l == len(sizes) - 1 else ((n + B_ - 1) // B_) * B_
        self.off, self.sizes, self.nlev, self.nnodes = np.array(off, np.int64), np.array(sizes, np.int64), len(sizes) - 1, pos
        if self.nlev > 4:
            raise ValueError("tree too deep; use more children per node")
        self.n_pairs = len(pK); self.max_group = int(np.diff(self.op).max()) if ns else 0
        self.m = m

    def static(self):
        """Arrays passed to the kernels, in the order walk3/init3 expect after the walker state."""
        m = self.m
        return (self.Uc, self.Hc, self.su_ptr, self.su_q, self.su_K, self.sh_ptr, self.sh_q, self.sh_K,
                self.op, self.pK, self.prs, self.rq, self.rK, self.os_b, self.os_r, self.ow_m, self.ow_r,
                self.tp, self.tK, self.ps_b, self.ps_r, self.pw_m, self.pw_r, self.zq, self.zK,
                self.gq, self.sg_ptr, self.sg_idx, m.K, m.rp, m.ri, m.sp, m.si, m.sv, self.off, self.sizes)

    def static3(self):
        """static() and the compact-state maps and running sums, in the order init3 / walk3 expect (_STATIC_NAMES3)."""
        return self.static() + (self.bs, self.lf, self.ls, self.hb, self.h1, self.h2, self.tq, self.pkp, self.suC, self.zC)

    def bytes_per_walker(self):
        return self.ns * 4 + (self.nwords + self.nsw) * 8 + self.nb * 8 + self.nnodes * 8 + 32


# ----------------------------------------------------------------------------- source variants and CPU scheduling
class _Unsigned(ast.NodeTransformer):
    """Every index cast to unsigned: Numba then leaves out the handling of negative indices."""
    def visit_Subscript(self, node):
        self.generic_visit(node)
        wrap = lambda e: ast.Call(ast.Name("U", ast.Load()), [e], [])
        node.slice = ast.Tuple([wrap(e) for e in node.slice.elts], ast.Load()) if isinstance(node.slice, ast.Tuple) else wrap(node.slice)
        return node


_UNSIGNED = {}


# Index sign under CUDA when the caller leaves `unsigned` unset (release gpuknob, 6 Dec 2026, RTX 5070 Ti):
# unsigned indices (no negative-index handling) are faster on small networks - exmisa (16
# reactions) 1.2x, erk_activation (65) 1.0-1.1x - and slower on large ones at 64k+ walkers: species-centred
# Motivating_example (354) 1.41x, egfr_net 1.29x, metapop_sir_100 1.16x, fceri_ji 1.14x signed over unsigned; compact
# signed ahead on 6 of 8 networks, the same split. Signed and unsigned give the same walkers. The bound lies in the
# unmeasured gap between 65 and 354 reactions.
AUTO_UNSIGNED_MAX_REACTIONS = 128


def auto_unsigned(model, backend_name):
    """The `unsigned=None` choice: unsigned indices under CUDA on networks of at most AUTO_UNSIGNED_MAX_REACTIONS
    reactions, signed otherwise and off CUDA. Same walkers either way; speed only."""
    return backend_name == "cuda" and int(model.nr) <= AUTO_UNSIGNED_MAX_REACTIONS


def unsigned_builder(module_globals, name):
    """(builder, source): the kernel builder `name` of a module with every array index cast to unsigned (_Unsigned),
    compiled from the module's own source, and that rewritten source (Metal transpiles source). The kernels never use
    a negative index, so the walkers are identical; Numba leaves out its negative-index handling (docs/RESULTS.md §8:
    +10-39 % on the CPU, +0-26 % on the GPU, measured on the compact kernel)."""
    key = (module_globals["__name__"], module_globals.get("__file__"), name)
    if key not in _UNSIGNED:
        src = module_globals.get("_SOURCE") or open(module_globals["__file__"], encoding="utf-8").read()
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
        _Unsigned().visit(fn)
        ns = dict(module_globals)
        fixed = ast.fix_missing_locations(ast.Module([fn], []))
        exec(compile(fixed, "<%s unsigned>" % name, "exec"), ns)
        _UNSIGNED[key] = (ns[name], ast.unparse(fixed))
    return _UNSIGNED[key]


def jit_with_source(jit, source):
    """`jit` that first attaches to each nested function its rewritten source (__ezg_src__), which a backend that
    transpiles source (Metal) needs: functions exec'd from rewritten source have no source file of their own."""
    tree = ast.parse(source)

    def wrapped(f, _tree=tree, _jit=jit):
        if not getattr(f, "__ezg_src__", None):
            node = next((n for n in ast.walk(_tree) if isinstance(n, ast.FunctionDef) and n.name == f.__name__), None)
            if node is not None:
                f.__ezg_src__ = ast.unparse(node) + "\n"
        return _jit(f)
    return wrapped


def parallel_chunks(n):
    """Context for a CPU launch over n walkers: prange hands out chunks of about 1/32 of a thread's share as threads
    become free, instead of one fixed block per thread, so a block of slow walkers does not hold up the launch.
    Which thread runs a walker has no effect on its result. A no-op on Numba versions without chunk sizes."""
    T = max(1, nb.get_num_threads())
    cm = getattr(nb, "parallel_chunksize", None)
    if cm is None or T < 2 or n < 8 * T:
        return contextlib.nullcontext()
    try:                                     # a chunk size the caller set (numba keeps one per thread) is left alone
        if int(nb.get_parallel_chunksize()) != 0:
            return contextlib.nullcontext()
    except Exception:
        pass
    try:
        ctx = cm(max(1, n // (32 * T)))
        if hasattr(ctx, "__enter__") and hasattr(ctx, "__exit__"):
            return ctx
    except Exception:
        pass
    return contextlib.nullcontext()


def cpu_intrinsics():
    """(popc, mulhi): checked native CPU forms (ezgillespz._cpu), None entries for the portable helpers."""
    from ._cpu import cpu_intrinsics as _ci
    return _ci()


# ----------------------------------------------------------------------------- kernel pieces
def _popc(v):
    v = v - ((v >> SH1) & C1)
    v = (v & C2) + ((v >> SH2) & C2)
    v = (v + (v >> SH4)) & C4
    return (v * H01) >> SH56


def _mulhi(z, t):
    """floor(z * t / 2^64) for 64-bit unsigned z, t."""
    zl = z & M32
    zh = z >> S32
    tl = t & M32
    th = t >> S32
    ll = zl * tl
    lh = zl * th
    hl = zh * tl
    return zh * th + (lh >> S32) + (hl >> S32) + (((ll >> S32) + (lh & M32) + (hl & M32)) >> S32)


def _mix(s):
    z = s
    z = (z ^ (z >> S30)) * M1
    z = (z ^ (z >> S27)) * M2
    return z ^ (z >> S31)


# ----------------------------------------------------------------------------- the clock
# The waiting time to the next event is E / (total rate), E ~ Exp(1) from the top 24 bits k of a random word:
# E = -ln u with u = (2k + 1) / 2^25. The kernels used to take the single-precision log of the math library, which
# differs between the CPU and the GPU in 7.6% of the 2^24 inputs (1 unit in the last place; clock_check.py): CPU and GPU
# trajectories then part when an event falls right at a segment's end. nlog computes E with 64-bit integer arithmetic
# only (bit-identical on every device), then one exact conversion to single precision.
#   x = 2k + 1 = 2^e (m / 2^30) with m in [2^30, 2^31); m is brought near 1 by a 64-entry table (C_j ~ 2^30 / (1 + (j +
#   0.5) / 64), j the 6 bits after the leading one), ln(1 + t) by a degree-4 series (|t| <= 1/128), all in Q30 with
#   rounded products; E = (25 - e) ln 2 - ln(m / 2^30). Within 1.5e-9 of the exact value beyond single precision's own
#   rounding; mean error 6e-11 (check_clock.py, all 2^24 inputs).
# RK_CLOCK=libm restores the previous clock (bit for bit), for checking a build against kernels that predate this one.
CLOCK = os.environ.get("RK_CLOCK", "int").strip().lower()
I64 = np.int64
NLOG_C = np.array([int(round(2.0 ** 30 / (1.0 + (j + 0.5) / 64.0))) for j in range(64)], np.int64)
NLOG_N = np.array([int(round(-math.log(int(c) / 2.0 ** 30) * 2.0 ** 30)) for c in NLOG_C], np.int64)
NLOG_LN2 = I64(int(round(math.log(2.0) * 2.0 ** 40)))
NLOG_A1, NLOG_A2 = I64(1 << 30), I64(-(1 << 29))
NLOG_A3, NLOG_A4 = I64(int(round(2.0 ** 30 / 3.0))), I64(-(1 << 28))
NLOG_H, NLOG_S, NLOG_ONE, NLOG_Q = I64(1 << 29), I64(30), I64(1 << 30), F(2.0 ** -30)


def _nlog_int(k):
    """E = -ln((2k + 1) / 2^25) for 0 <= k < 2^24, as single precision; integer arithmetic only."""
    x = I64(k) * I64(2) + I64(1)
    e = I64(0)
    y = x
    if y >= I64(1 << 16):
        y = y >> I64(16)
        e += I64(16)
    if y >= I64(1 << 8):
        y = y >> I64(8)
        e += I64(8)
    if y >= I64(1 << 4):
        y = y >> I64(4)
        e += I64(4)
    if y >= I64(1 << 2):
        y = y >> I64(2)
        e += I64(2)
    if y >= I64(2):
        e += I64(1)
    m = x << (I64(30) - e)
    j = (m >> I64(24)) & I64(63)
    mp = (m * NLOG_C[j] + NLOG_H) >> NLOG_S
    t = mp - NLOG_ONE
    q = NLOG_A3 + ((t * NLOG_A4 + NLOG_H) >> NLOG_S)
    q = NLOG_A2 + ((t * q + NLOG_H) >> NLOG_S)
    q = NLOG_A1 + ((t * q + NLOG_H) >> NLOG_S)
    lnm = ((t * q + NLOG_H) >> NLOG_S) + NLOG_N[j]
    E = (((I64(25) - e) * NLOG_LN2 + I64(512)) >> I64(10)) - lnm
    if E < I64(1):
        E = I64(1)
    return F(E) * NLOG_Q


def _nlog_libm(k):
    """The previous clock: the math library's single-precision log."""
    u = (F(k) + HALF) * INV24
    return -F(math.log(u))


def make_nlog_clz(clz):
    """Integer clock using a native count-leading-zeros operation."""
    if CLOCK == "libm":
        return _nlog_libm

    def nlog(k):
        x = I64(k) * I64(2) + I64(1)
        e = I64(63) - I64(clz(x))
        m = x << (I64(30) - e)
        j = (m >> I64(24)) & I64(63)
        mp = (m * NLOG_C[j] + NLOG_H) >> NLOG_S
        t = mp - NLOG_ONE
        q = NLOG_A3 + ((t * NLOG_A4 + NLOG_H) >> NLOG_S)
        q = NLOG_A2 + ((t * q + NLOG_H) >> NLOG_S)
        q = NLOG_A1 + ((t * q + NLOG_H) >> NLOG_S)
        lnm = ((t * q + NLOG_H) >> NLOG_S) + NLOG_N[j]
        E = (((I64(25) - e) * NLOG_LN2 + I64(512)) >> I64(10)) - lnm
        if E < I64(1):
            E = I64(1)
        return F(E) * NLOG_Q

    nlog.__name__ = "_nlog_int_clz"
    return nlog


_nlog = _nlog_libm if CLOCK == "libm" else _nlog_int


def _prop(i, q, X, K, rp, ri):
    a = K[q]
    prev = -1
    m = 0
    for e in range(rp[q], rp[q + 1]):
        s = ri[e]
        if s == prev:
            m += 1
        else:
            m = 0
            prev = s
        x = X[i, s] - m
        if x <= 0:
            return UZERO
        a = a * U(x)
    return a


def build3(jit, popc=None, mulhi=None, clz=None, grow=False):
    """Compile the kernel pieces; GPU backends may supply native integer intrinsics. grow: growth walker."""
    if popc is None:
        popc = jit(_popc)
    if mulhi is None:
        mulhi = jit(_mulhi)
    mix, prop = jit(_mix), jit(_prop)
    nlog = jit(make_nlog_clz(clz) if clz is not None else _nlog)

    def scratch(i, c, X, P, B, nwords, pK, os_b, os_r, ow_m, ow_r, op, hb, h1, h2):
        """B for species c from its present partners; for an owner with a partner tree, its tree as well."""
        acc = UZERO
        hbase = hb[c]
        if hbase >= 0:
            n0 = op[c + 1] - op[c]
            n1 = (n0 + 63) >> 6
            ntot = n0 + n1
            if h2[c] >= 0:
                ntot += (n1 + 63) >> 6
            for e in range(ntot):
                B[i, hbase + e] = UZERO
        for sw in range((nwords + 63) >> 6):
            sb = os_b[c, sw]
            hs = sb & P[i, nwords + sw]
            while hs != UZERO:
                lbs = hs & (~hs + U1)
                bel = lbs - U1
                w = (sw << 6) + int(popc(bel))
                e = os_r[c, sw] + int(popc(sb & bel))
                hs ^= lbs
                mk = ow_m[e]
                m = mk & P[i, w]
                while m != UZERO:
                    lb = m & (~m + U1)
                    below = lb - U1
                    pt = (w << 6) + int(popc(below))
                    k = ow_r[e] + int(popc(mk & below))
                    v = pK[k] * U(X[i, pt])
                    acc += v
                    if hbase >= 0:
                        q = k - op[c]
                        B[i, hbase + q] += v
                        B[i, hbase + h1[c] + (q >> 6)] += v
                        if h2[c] >= 0:
                            B[i, hbase + h2[c] + (q >> 12)] += v
                    m ^= lb
        return acc
    scratch = jit(scratch)

    def push2(i, W, off, nlev, bshift, p2, a2, p3, a3):
        W[i, off[2] + p2] += a2
        if nlev >= 4:
            n3 = p2 >> bshift
            if n3 != p3:
                if p3 >= 0:
                    W[i, off[3] + p3] += a3
                p3 = n3
                a3 = UZERO
            a3 += a2
        return p3, a3
    push2 = jit(push2)

    def push1(i, W, off, nlev, bshift, p1, a1, p2, a2, p3, a3):
        W[i, off[1] + p1] += a1
        if nlev >= 3:
            n2 = p1 >> bshift
            if n2 != p2:
                if p2 >= 0:
                    p3, a3 = push2(i, W, off, nlev, bshift, p2, a2, p3, a3)
                p2 = n2
                a2 = UZERO
            a2 += a1
        return p2, a2, p3, a3
    push1 = jit(push1)

    def setleaf(i, W, off, nlev, bshift, q, a, p1, a1, p2, a2, p3, a3, droot):
        """Set tree leaf q to a; batch the change for its ancestors."""
        old = W[i, q]
        if a != old:
            d = a - old
            W[i, q] = a
            droot += d
            if nlev >= 2:
                n1 = q >> bshift
                if n1 != p1:
                    if p1 >= 0:
                        p2, a2, p3, a3 = push1(i, W, off, nlev, bshift, p1, a1, p2, a2, p3, a3)
                    p1 = n1
                    a1 = UZERO
                a1 += d
        return p1, a1, p2, a2, p3, a3, droot
    setleaf = jit(setleaf)

    def init3(i, X, P, B, W, ns, nwords, nz, ngen, Zc, bshift, nlev,
              Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
              tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes,
              bs, lf, ls, hb, h1, h2, tq, pkp, suC, zC):
        nsw = (nwords + 63) >> 6
        for w in range(nwords + nsw):
            P[i, w] = UZERO
        for c in range(ns):
            if X[i, c] > 0:
                P[i, c >> 6] |= (U1 << U(c & 63))
        for w in range(nwords):
            if P[i, w] != UZERO:
                P[i, nwords + (w >> 6)] |= (U1 << U(w & 63))
        nsl = sizes[0] - 1 - ngen
        for c in range(ns):
            x = X[i, c]
            sl = bs[c]
            lc = lf[c]
            if x > 0:
                b = UZERO
                if sl >= 0:
                    b = scratch(i, c, X, P, B, nwords, pK, os_b, os_r, ow_m, ow_r, op, hb, h1, h2)
                    B[i, sl] = b
                if lc >= 0:
                    W[i, lc] = U(x) * (Uc[c] + Hc[c] * U(x - 1) + b)
            else:
                if sl >= 0:
                    B[i, sl] = UZERO
                if lc >= 0:
                    W[i, lc] = UZERO
        W[i, nsl] = Zc
        for gi in range(ngen):
            W[i, nsl + 1 + gi] = prop(i, gq[gi], X, K, rp, ri)
        nchild = 1 << bshift
        for l in range(nlev):
            for idx in range(sizes[l], ((sizes[l] + nchild - 1) >> bshift) << bshift):
                W[i, off[l] + idx] = UZERO
        for l in range(1, nlev + 1):
            for g in range(sizes[l]):
                acc = UZERO
                base = off[l - 1] + (g << bshift)
                for cidx in range(nchild):
                    acc += W[i, base + cidx]
                W[i, off[l] + g] = acc

    def walk3(i, X, P, B, W, s, tau, CNT, do_count, ns, nwords, nz, ngen, Zc, bshift, nlev, invs,
              Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
              tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes,
              bs, lf, ls, hb, h1, h2, tq, pkp, suC, zC):
        t = T(0.0)
        ev = 0
        mx = UZERO
        top = off[nlev]
        tot = W[i, top]
        nsw = (nwords + 63) >> 6
        nsl = sizes[0] - 1 - ngen
        while True:
            if tot == UZERO:
                break
            if tot >= LIMIT:
                ev = OVERFLOW
                break
            if tot > mx:
                mx = tot
            s = s + GAMMA
            z1 = mix(s)
            t = t + T(nlog(z1 >> S40) / (F(tot) * invs))
            if t > tau:
                break
            s = s + GAMMA
            r = mulhi(mix(s), tot)
            g = 0
            l = nlev
            while l > 0:
                base = off[l - 1] + (g << bshift)
                c = 0
                v = W[i, base]
                while r >= v:
                    r -= v
                    c += 1
                    v = W[i, base + c]
                g = (g << bshift) + c
                l -= 1
            s = s + GAMMA
            z3 = mix(s)
            # ---- pick the reaction inside the chosen group
            j = -1
            if g < nsl:
                leaf = ls[g]                              # the species of this leaf
                bl = bs[leaf]
                bv = B[i, bl] if bl >= 0 else UZERO
                xs = X[i, leaf]
                xm = U(xs - 1)
                hx = Hc[leaf] * xm
                r2 = mulhi(z3, Uc[leaf] + hx + bv)
                if r2 < Uc[leaf]:
                    lo = su_ptr[leaf]
                    hi = su_ptr[leaf + 1] - 1
                    while lo < hi:
                        mid = (lo + hi) >> 1
                        if r2 < suC[mid]:
                            hi = mid
                        else:
                            lo = mid + 1
                    if r2 < suC[lo]:
                        j = su_q[lo]
                else:
                    r2 -= Uc[leaf]
                    if r2 < hx:
                        for e in range(sh_ptr[leaf], sh_ptr[leaf + 1]):
                            wq = sh_K[e] * xm
                            if r2 < wq:
                                j = sh_q[e]
                                break
                            r2 -= wq
                    elif hb[leaf] >= 0:
                        r2 -= hx                          # partner tree: descend it to the pair the scan below finds
                        hbase = hb[leaf]
                        n0 = op[leaf + 1] - op[leaf]
                        n1 = (n0 + 63) >> 6
                        c1 = 0
                        ok = 1
                        if h2[leaf] >= 0:
                            n2 = (n1 + 63) >> 6
                            b2 = hbase + h2[leaf]
                            c2 = 0
                            v = B[i, b2]
                            while r2 >= v:
                                r2 -= v
                                c2 += 1
                                if c2 >= n2:
                                    ok = 0
                                    break
                                v = B[i, b2 + c2]
                            c1 = c2 << 6
                        if ok == 1:
                            b1 = hbase + h1[leaf]
                            v = B[i, b1 + c1]
                            while r2 >= v:
                                r2 -= v
                                c1 += 1
                                if c1 >= n1:
                                    ok = 0
                                    break
                                v = B[i, b1 + c1]
                        if ok == 1:
                            q = c1 << 6
                            v = B[i, hbase + q]
                            while r2 >= v:
                                r2 -= v
                                q += 1
                                if q >= n0:
                                    ok = 0
                                    break
                                v = B[i, hbase + q]
                        if ok == 1:
                            k = op[leaf] + q
                            xp = U(X[i, pkp[k]])
                            for e in range(prs[k], prs[k + 1]):
                                wq = rK[e] * xp
                                if r2 < wq:
                                    j = rq[e]
                                    break
                                r2 -= wq
                    else:
                        r2 -= hx
                        done = 0
                        sw = 0
                        while sw < nsw and done == 0:
                            sb = os_b[leaf, sw]
                            hs = sb & P[i, nwords + sw]
                            while hs != UZERO and done == 0:
                                lbs = hs & (~hs + U1)
                                bel = lbs - U1
                                w = (sw << 6) + int(popc(bel))
                                e0 = os_r[leaf, sw] + int(popc(sb & bel))
                                hs ^= lbs
                                mk = ow_m[e0]
                                m = mk & P[i, w]
                                while m != UZERO:
                                    lb = m & (~m + U1)
                                    below = lb - U1
                                    pt = (w << 6) + int(popc(below))
                                    k = ow_r[e0] + int(popc(mk & below))
                                    xp = U(X[i, pt])
                                    wgt = pK[k] * xp
                                    if r2 < wgt:
                                        for e in range(prs[k], prs[k + 1]):
                                            wq = rK[e] * xp
                                            if r2 < wq:
                                                j = rq[e]
                                                break
                                            r2 -= wq
                                        done = 1
                                        break
                                    r2 -= wgt
                                    m ^= lb
                            sw += 1
            elif g == nsl:
                r2 = mulhi(z3, Zc)
                lo = 0
                hi = nz - 1
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if r2 < zC[mid]:
                        hi = mid
                    else:
                        lo = mid + 1
                if r2 < zC[lo]:
                    j = zq[lo]
            else:
                j = gq[g - nsl - 1]
            if j < 0:
                ev = BADSEL
                break
            # ---- fire; keep the presence bitmap current. A count past 2^31 - 1 would wrap in the int32 store: the
            # walker stores 2^31 - 1, flags COUNTOVER and stops for good (audit 1 Dec 2026 A2)
            cbad = 0
            for p in range(sp[j], sp[j + 1]):
                c = si[p]
                before = X[i, c]
                after = I64(before) + I64(sv[p])
                if after > CMAX:
                    cbad = 1
                    after = CMAX
                X[i, c] = after
                if (before == 0) != (after == 0):
                    w = c >> 6
                    pold = P[i, w]
                    pnew = pold ^ (U1 << U(c & 63))
                    P[i, w] = pnew
                    if (pold == UZERO) != (pnew == UZERO):
                        P[i, nwords + (w >> 6)] ^= (U1 << U(w & 63))
            if cbad != 0:
                ev = COUNTOVER
                tot = UZERO
                break
            p1 = -1
            a1 = UZERO
            p2 = -1
            a2 = UZERO
            p3 = -1
            a3 = UZERO
            droot = UZERO
            # ---- each changed species, as a partner in groups owned by present species
            for p in range(sp[j], sp[j + 1]):
                c = si[p]
                dv = sv[p]
                mag = U(dv) if dv > 0 else U(-dv)
                for sw in range(nsw):
                  sb = ps_b[c, sw]
                  hs = sb & P[i, nwords + sw]
                  while hs != UZERO:
                    lbs = hs & (~hs + U1)
                    bel = lbs - U1
                    w = (sw << 6) + int(popc(bel))
                    e0 = ps_r[c, sw] + int(popc(sb & bel))
                    hs ^= lbs
                    mk = pw_m[e0]
                    m = mk & P[i, w]
                    while m != UZERO:
                        lb = m & (~m + U1)
                        below = lb - U1
                        o = (w << 6) + int(popc(below))
                        k = pw_r[e0] + int(popc(mk & below))
                        m ^= lb
                        chg = 0
                        app = 0
                        for p2_ in range(sp[j], sp[j + 1]):
                            if si[p2_] == o:
                                chg = 1
                                if X[i, o] - sv[p2_] == 0:
                                    app = 1
                        if app == 1:
                            continue                      # this owner has just appeared: rebuilt below
                        dB = tK[k] * mag
                        ob = bs[o]
                        if dv > 0:
                            B[i, ob] += dB
                        else:
                            B[i, ob] -= dB
                        hbase = hb[o]
                        if hbase >= 0:
                            q = tq[k] - op[o]
                            q1 = hbase + h1[o] + (q >> 6)
                            if dv > 0:
                                B[i, hbase + q] += dB
                                B[i, q1] += dB
                            else:
                                B[i, hbase + q] -= dB
                                B[i, q1] -= dB
                            if h2[o] >= 0:
                                q2 = hbase + h2[o] + (q >> 12)
                                if dv > 0:
                                    B[i, q2] += dB
                                else:
                                    B[i, q2] -= dB
                        if chg == 0:
                            ol = lf[o]
                            dG = U(X[i, o]) * dB
                            a = W[i, ol] + dG if dv > 0 else W[i, ol] - dG
                            p1, a1, p2, a2, p3, a3, droot = setleaf(i, W, off, nlev, bshift, ol, a, p1, a1, p2, a2, p3, a3, droot)
            # ---- each changed species' own group
            for p in range(sp[j], sp[j + 1]):
                c = si[p]
                lc = lf[c]
                if lc >= 0:
                    new = X[i, c]
                    sl = bs[c]
                    if new > 0:
                        bv = UZERO
                        if sl >= 0:
                            if new - sv[p] == 0:
                                B[i, sl] = scratch(i, c, X, P, B, nwords, pK, os_b, os_r, ow_m, ow_r, op, hb, h1, h2)
                            bv = B[i, sl]
                        a = U(new) * (Uc[c] + Hc[c] * U(new - 1) + bv)
                    else:
                        a = UZERO
                    p1, a1, p2, a2, p3, a3, droot = setleaf(i, W, off, nlev, bshift, lc, a, p1, a1, p2, a2, p3, a3, droot)
                for e in range(sg_ptr[c], sg_ptr[c + 1]):
                    gi = sg_idx[e]
                    a = prop(i, gq[gi], X, K, rp, ri)
                    p1, a1, p2, a2, p3, a3, droot = setleaf(i, W, off, nlev, bshift, nsl + 1 + gi, a, p1, a1, p2, a2, p3, a3, droot)
            if p1 >= 0:
                p2, a2, p3, a3 = push1(i, W, off, nlev, bshift, p1, a1, p2, a2, p3, a3)
            if p2 >= 0:
                p3, a3 = push2(i, W, off, nlev, bshift, p2, a2, p3, a3)
            if p3 >= 0:
                W[i, off[3] + p3] += a3
            tot += droot
            if do_count != 0:
                CNT[i, j] += 1
            ev += 1
        W[i, top] = tot
        return s, ev, mx


    # ---- GROWTH (build3(..., grow=True)): walk3 plus inserted lines only (tests/test_growth.py checks that).
    # A growing cell has an integer mass M = sum_s w_s x_s, carried per walker (MW) and changed by DM[j] at every firing;
    # its volume is V = M / M_ref. Rates scale with the volume by reaction class VC[j]: 1 for 1/V (two-molecule
    # reactions), 2 for V (synthesis that grows with the cell), 0 for none. The walker runs with the rate tables of a mass
    # bound -- the class-1 rates at M_lo = MLO[i] <= M (at least the true rates), the class-2 rates at M_hi = MHI[i] >= M
    # -- and a selected class-1 reaction is accepted with probability M_lo / M (mulhi(z, M) < M_lo), a class-2 one with
    # M / M_hi; a rejected proposal changes nothing. That is thinning: every reaction fires at exactly its rate at the
    # current mass, at every instant, with no volume levels or segments in the law.
    # The walker pauses -- stops right after the event, its time in TP[i] -- when the mass leaves its bounds (PR[i] = 1),
    # reaches MSTOP[i] (2: division, say), or a reaction with RF[j] set has fired (3); the host acts and runs it on for
    # the rest of its time (exact: the process is Markov). One random number more per class-1/2 proposal, none
    # otherwise: with VC = 0, RF = 0, MSTOP out of reach and wide bounds, the walkers are walk3's, draw for draw.
    def walk3_grow(i, X, P, B, W, s, tau, CNT, do_count, ns, nwords, nz, ngen, Zc, bshift, nlev, invs,
              Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
              tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes,
              bs, lf, ls, hb, h1, h2, tq, pkp, suC, zC,
              MW, MLO, MHI, MSTOP, VC, DM, RF, PR, TP):
        t = T(0.0)
        ev = 0
        mx = UZERO
        top = off[nlev]
        tot = W[i, top]
        nsw = (nwords + 63) >> 6
        nsl = sizes[0] - 1 - ngen
        mw = MW[i]                                        # GROWTH: the walker's mass, its bounds, a flagged reaction fired
        mlo = MLO[i]
        mhi = MHI[i]
        mstop = MSTOP[i]
        rstop = 0
        PR[i] = 0
        TP[i] = tau
        while True:
            why = 0                                       # GROWTH: pause after the event that set a condition
            if rstop != 0:
                why = 3
            elif mw < mlo or mw > mhi:
                why = 1
            elif mw >= mstop:
                why = 2
            if why != 0:
                PR[i] = why
                TP[i] = t
                break
            if tot == UZERO:
                break
            if tot >= LIMIT:
                ev = OVERFLOW
                break
            if tot > mx:
                mx = tot
            s = s + GAMMA
            z1 = mix(s)
            t = t + T(nlog(z1 >> S40) / (F(tot) * invs))
            if t > tau:
                break
            s = s + GAMMA
            r = mulhi(mix(s), tot)
            g = 0
            l = nlev
            while l > 0:
                base = off[l - 1] + (g << bshift)
                c = 0
                v = W[i, base]
                while r >= v:
                    r -= v
                    c += 1
                    v = W[i, base + c]
                g = (g << bshift) + c
                l -= 1
            s = s + GAMMA
            z3 = mix(s)
            # ---- pick the reaction inside the chosen group
            j = -1
            if g < nsl:
                leaf = ls[g]                              # the species of this leaf
                bl = bs[leaf]
                bv = B[i, bl] if bl >= 0 else UZERO
                xs = X[i, leaf]
                xm = U(xs - 1)
                hx = Hc[leaf] * xm
                r2 = mulhi(z3, Uc[leaf] + hx + bv)
                if r2 < Uc[leaf]:
                    lo = su_ptr[leaf]
                    hi = su_ptr[leaf + 1] - 1
                    while lo < hi:
                        mid = (lo + hi) >> 1
                        if r2 < suC[mid]:
                            hi = mid
                        else:
                            lo = mid + 1
                    if r2 < suC[lo]:
                        j = su_q[lo]
                else:
                    r2 -= Uc[leaf]
                    if r2 < hx:
                        for e in range(sh_ptr[leaf], sh_ptr[leaf + 1]):
                            wq = sh_K[e] * xm
                            if r2 < wq:
                                j = sh_q[e]
                                break
                            r2 -= wq
                    elif hb[leaf] >= 0:
                        r2 -= hx                          # partner tree: descend it to the pair the scan below finds
                        hbase = hb[leaf]
                        n0 = op[leaf + 1] - op[leaf]
                        n1 = (n0 + 63) >> 6
                        c1 = 0
                        ok = 1
                        if h2[leaf] >= 0:
                            n2 = (n1 + 63) >> 6
                            b2 = hbase + h2[leaf]
                            c2 = 0
                            v = B[i, b2]
                            while r2 >= v:
                                r2 -= v
                                c2 += 1
                                if c2 >= n2:
                                    ok = 0
                                    break
                                v = B[i, b2 + c2]
                            c1 = c2 << 6
                        if ok == 1:
                            b1 = hbase + h1[leaf]
                            v = B[i, b1 + c1]
                            while r2 >= v:
                                r2 -= v
                                c1 += 1
                                if c1 >= n1:
                                    ok = 0
                                    break
                                v = B[i, b1 + c1]
                        if ok == 1:
                            q = c1 << 6
                            v = B[i, hbase + q]
                            while r2 >= v:
                                r2 -= v
                                q += 1
                                if q >= n0:
                                    ok = 0
                                    break
                                v = B[i, hbase + q]
                        if ok == 1:
                            k = op[leaf] + q
                            xp = U(X[i, pkp[k]])
                            for e in range(prs[k], prs[k + 1]):
                                wq = rK[e] * xp
                                if r2 < wq:
                                    j = rq[e]
                                    break
                                r2 -= wq
                    else:
                        r2 -= hx
                        done = 0
                        sw = 0
                        while sw < nsw and done == 0:
                            sb = os_b[leaf, sw]
                            hs = sb & P[i, nwords + sw]
                            while hs != UZERO and done == 0:
                                lbs = hs & (~hs + U1)
                                bel = lbs - U1
                                w = (sw << 6) + int(popc(bel))
                                e0 = os_r[leaf, sw] + int(popc(sb & bel))
                                hs ^= lbs
                                mk = ow_m[e0]
                                m = mk & P[i, w]
                                while m != UZERO:
                                    lb = m & (~m + U1)
                                    below = lb - U1
                                    pt = (w << 6) + int(popc(below))
                                    k = ow_r[e0] + int(popc(mk & below))
                                    xp = U(X[i, pt])
                                    wgt = pK[k] * xp
                                    if r2 < wgt:
                                        for e in range(prs[k], prs[k + 1]):
                                            wq = rK[e] * xp
                                            if r2 < wq:
                                                j = rq[e]
                                                break
                                            r2 -= wq
                                        done = 1
                                        break
                                    r2 -= wgt
                                    m ^= lb
                            sw += 1
            elif g == nsl:
                r2 = mulhi(z3, Zc)
                lo = 0
                hi = nz - 1
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if r2 < zC[mid]:
                        hi = mid
                    else:
                        lo = mid + 1
                if r2 < zC[lo]:
                    j = zq[lo]
            else:
                j = gq[g - nsl - 1]
            if j < 0:
                ev = BADSEL
                break
            vc = VC[j]                                    # GROWTH: thinning against the mass bound the tables assume
            if vc != 0:
                s = s + GAMMA
                z4 = mix(s)
                if vc == 1:                               # rate x 1/V: proposed at M_lo, accepted with M_lo / M
                    if mulhi(z4, U(mw)) >= U(mlo):
                        continue
                else:                                     # rate x V: proposed at M_hi, accepted with M / M_hi
                    if mulhi(z4, U(mhi)) >= U(mw):
                        continue
            # ---- fire; keep the presence bitmap current. A count past 2^31 - 1 would wrap in the int32 store: the
            # walker stores 2^31 - 1, flags COUNTOVER and stops for good (audit 1 Dec 2026 A2)
            cbad = 0
            for p in range(sp[j], sp[j + 1]):
                c = si[p]
                before = X[i, c]
                after = I64(before) + I64(sv[p])
                if after > CMAX:
                    cbad = 1
                    after = CMAX
                X[i, c] = after
                if (before == 0) != (after == 0):
                    w = c >> 6
                    pold = P[i, w]
                    pnew = pold ^ (U1 << U(c & 63))
                    P[i, w] = pnew
                    if (pold == UZERO) != (pnew == UZERO):
                        P[i, nwords + (w >> 6)] ^= (U1 << U(w & 63))
            if cbad != 0:
                ev = COUNTOVER
                tot = UZERO
                break
            p1 = -1
            a1 = UZERO
            p2 = -1
            a2 = UZERO
            p3 = -1
            a3 = UZERO
            droot = UZERO
            # ---- each changed species, as a partner in groups owned by present species
            for p in range(sp[j], sp[j + 1]):
                c = si[p]
                dv = sv[p]
                mag = U(dv) if dv > 0 else U(-dv)
                for sw in range(nsw):
                  sb = ps_b[c, sw]
                  hs = sb & P[i, nwords + sw]
                  while hs != UZERO:
                    lbs = hs & (~hs + U1)
                    bel = lbs - U1
                    w = (sw << 6) + int(popc(bel))
                    e0 = ps_r[c, sw] + int(popc(sb & bel))
                    hs ^= lbs
                    mk = pw_m[e0]
                    m = mk & P[i, w]
                    while m != UZERO:
                        lb = m & (~m + U1)
                        below = lb - U1
                        o = (w << 6) + int(popc(below))
                        k = pw_r[e0] + int(popc(mk & below))
                        m ^= lb
                        chg = 0
                        app = 0
                        for p2_ in range(sp[j], sp[j + 1]):
                            if si[p2_] == o:
                                chg = 1
                                if X[i, o] - sv[p2_] == 0:
                                    app = 1
                        if app == 1:
                            continue                      # this owner has just appeared: rebuilt below
                        dB = tK[k] * mag
                        ob = bs[o]
                        if dv > 0:
                            B[i, ob] += dB
                        else:
                            B[i, ob] -= dB
                        hbase = hb[o]
                        if hbase >= 0:
                            q = tq[k] - op[o]
                            q1 = hbase + h1[o] + (q >> 6)
                            if dv > 0:
                                B[i, hbase + q] += dB
                                B[i, q1] += dB
                            else:
                                B[i, hbase + q] -= dB
                                B[i, q1] -= dB
                            if h2[o] >= 0:
                                q2 = hbase + h2[o] + (q >> 12)
                                if dv > 0:
                                    B[i, q2] += dB
                                else:
                                    B[i, q2] -= dB
                        if chg == 0:
                            ol = lf[o]
                            dG = U(X[i, o]) * dB
                            a = W[i, ol] + dG if dv > 0 else W[i, ol] - dG
                            p1, a1, p2, a2, p3, a3, droot = setleaf(i, W, off, nlev, bshift, ol, a, p1, a1, p2, a2, p3, a3, droot)
            # ---- each changed species' own group
            for p in range(sp[j], sp[j + 1]):
                c = si[p]
                lc = lf[c]
                if lc >= 0:
                    new = X[i, c]
                    sl = bs[c]
                    if new > 0:
                        bv = UZERO
                        if sl >= 0:
                            if new - sv[p] == 0:
                                B[i, sl] = scratch(i, c, X, P, B, nwords, pK, os_b, os_r, ow_m, ow_r, op, hb, h1, h2)
                            bv = B[i, sl]
                        a = U(new) * (Uc[c] + Hc[c] * U(new - 1) + bv)
                    else:
                        a = UZERO
                    p1, a1, p2, a2, p3, a3, droot = setleaf(i, W, off, nlev, bshift, lc, a, p1, a1, p2, a2, p3, a3, droot)
                for e in range(sg_ptr[c], sg_ptr[c + 1]):
                    gi = sg_idx[e]
                    a = prop(i, gq[gi], X, K, rp, ri)
                    p1, a1, p2, a2, p3, a3, droot = setleaf(i, W, off, nlev, bshift, nsl + 1 + gi, a, p1, a1, p2, a2, p3, a3, droot)
            if p1 >= 0:
                p2, a2, p3, a3 = push1(i, W, off, nlev, bshift, p1, a1, p2, a2, p3, a3)
            if p2 >= 0:
                p3, a3 = push2(i, W, off, nlev, bshift, p2, a2, p3, a3)
            if p3 >= 0:
                W[i, off[3] + p3] += a3
            tot += droot
            if do_count != 0:
                CNT[i, j] += 1
            ev += 1
            mw += DM[j]
            if RF[j] != 0:
                rstop = 1
        W[i, top] = tot
        MW[i] = mw
        return s, ev, mx

    return jit(init3), jit(walk3_grow if grow else walk3)


_COMPILED = {}

# NRT off on the CPU builders: numba's reference counting puts an NRT_incref / NRT_decref (a lock-prefixed atomic) on
# every array argument of every helper call. init3 and walk3 allocate nothing, so with _nrt=False they compile to the
# same arithmetic without them: the same states and event counts for the same seeds (tests/test_species_nrt.py), and
# faster on the CPU. The GPU builders are unchanged (no NRT on the device). SK_NRT=1, read at import, builds the CPU
# drivers with NRT on, as before.
_CPU_NRT = os.environ.get("SK_NRT", "").strip() == "1"


def _cpu_jit(**kw):
    """nb.njit(error_model="numpy", ...) for the CPU builders, NRT off unless SK_NRT=1."""
    return nb.njit(error_model="numpy", _nrt=_CPU_NRT, **kw)


def cpu_kernels3(unsigned=True):
    key = ("cpu", bool(unsigned))
    if key not in _COMPILED:
        build = unsigned_builder(globals(), "build3")[0] if unsigned else build3
        popc, mulhi = cpu_intrinsics()
        init3, walk3 = build(_cpu_jit(), popc=popc, mulhi=mulhi)

        @_cpu_jit(parallel=True)
        def run_init(X, P, B, W, ns, nwords, nz, ngen, Zc, bshift, nlev,
                     Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                     tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes,
                     bs, lf, ls, hb, h1, h2, tq, pkp, suC, zC):
            for i in nb.prange(X.shape[0]):
                init3(i, X, P, B, W, ns, nwords, nz, ngen, Zc, bshift, nlev,
                      Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                      tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes,
                      bs, lf, ls, hb, h1, h2, tq, pkp, suC, zC)

        @_cpu_jit(parallel=True)
        def run_walk(X, P, B, W, S, EV, MX, tau, CNT, do_count, ns, nwords, nz, ngen, Zc, bshift, nlev, invs,
                     Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                     tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes,
                     bs, lf, ls, hb, h1, h2, tq, pkp, suC, zC):
            for i in nb.prange(X.shape[0]):
                s, ev, mx = walk3(i, X, P, B, W, S[i], tau, CNT, do_count, ns, nwords, nz, ngen, Zc, bshift, nlev, invs,
                                  Uc, Hc, su_ptr, su_q, su_K, sh_ptr, sh_q, sh_K, op, pK, prs, rq, rK, os_b, os_r, ow_m, ow_r,
                                  tp, tK, ps_b, ps_r, pw_m, pw_r, zq, zK, gq, sg_ptr, sg_idx, K, rp, ri, sp, si, sv, off, sizes,
                                  bs, lf, ls, hb, h1, h2, tq, pkp, suC, zC)
                S[i] = s
                EV[i] += ev
                if mx > MX[i]:
                    MX[i] = mx
        _COMPILED[key] = (run_init, run_walk)
    return _COMPILED[key]


def seeds_for(n, seed):
    return np.random.default_rng(_inputs.check_seed(seed)).integers(1, 2 ** 63 - 1, size=n, dtype=np.int64).astype(np.uint64)


def _no_functions(model):
    if getattr(model, "has_functions", False):
        raise ValueError("the species-centred kernel does not handle functional rate laws; use the generated or the compact kernel")


class CpuEngine3:
    """Species-centred kernel on the CPU (all threads).

    guard=True (option, default off; KNOWN_ISSUES #35): the exact, integer-only uint64-wrap guard of
    ezgillespz._species_guard: a walker flags OVERFLOW (events < 0) iff its true total
    reaches 2^62, or with counts=True (the default) a count reaches 2^31; walkers that are not flagged are the
    unguarded walker's bit for bit. guard=False is the kernel as before.

    check=True: every segment ends by rebuilding the stored bitmap / trees of the unflagged walkers from their counts
    and returns out["consistent"] (a tripwire for a broken invariant). It is single-threaded numpy after a parallel
    walk and costs up to 1.5-1.7x of the wall time on 20-event segments (idle 16 threads:
    Motivating_example 1.69x, fceri_ji 1.49x; about 1.0x at 2,000 events). check=None (default) is
    EZG_CHECK_STATE=1 in the environment, off otherwise (out["consistent"] is None); the test suite turns it on
    (tests/conftest.py). The walkers are the same either way."""

    def __init__(self, model, bshift=6, unsigned=True, guard=False, counts=True, heavy=None, check=None):
        _no_functions(model)
        self.m = model
        self.check = bool(check) if check is not None else os.environ.get("EZG_CHECK_STATE", "0") == "1"
        self.unsigned = bool(unsigned)
        self.guard, self.counts = bool(guard), bool(counts)
        if self.guard and heavy is not None:
            raise ValueError("CpuEngine3: guard=True has no partner trees (heavy=)")
        if isinstance(heavy, str):
            raise ValueError("CpuEngine3: heavy='gate' is the GPU's (its cost model is the RTX 5070 Ti's); "
                             "pass a threshold or tree_gate(..., gpu=False)'s array")
        if self.guard:
            from . import _species_guard as sg
            self.LS = sg.Layout3S(model, bshift)
            self.L = self.LS.L
            self._init, self._walk = sg.cpu_kernels3g(self.counts)
        else:
            self.L = Layout3(model, bshift, heavy=heavy)  # heavy: partner trees (Layout3); None = none
            self._init, self._walk = cpu_kernels3(self.unsigned)

    def _static(self):
        return self.LS.static() if self.guard else self.L.static3()

    def rebuild(self, X):
        L = self.L; n = len(X)
        P = np.empty((n, L.nwords + L.nsw), np.uint64); B = np.empty((n, L.nb), np.uint64); W = np.empty((n, L.nnodes), np.uint64)
        self._init(X, P, B, W, L.ns, L.nwords, L.nz, L.ngen, L.Zc, L.bshift, L.nlev, *self._static())
        return P, B, W

    def consistent(self, X, P, B, W):
        """Stored bitmap, tree and (for present species) B against a rebuild from the counts."""
        P2, B2, W2 = self.rebuild(X)
        L = self.L
        nown = len(L.bo)                                 # B slot k belongs to species bo[k]
        present = X[:, L.bo] > 0
        ok = bool((P == P2).all() and (W == W2).all() and (B[:, :nown][present] == B2[:, :nown][present]).all())
        for o in np.nonzero(L.hb >= 0)[0]:               # partner trees, while their owner is present
            n0 = int(L.op[o + 1] - L.op[o]); n1 = (n0 + 63) >> 6
            ntot = n0 + n1 + (((n1 + 63) >> 6) if L.h2[o] >= 0 else 0)
            rows = X[:, o] > 0
            a, b = int(L.hb[o]), int(L.hb[o]) + ntot
            ok = ok and bool((B[rows, a:b] == B2[rows, a:b]).all())
        return ok

    def walk(self, X, P, B, W, S, EV, MX, tau, CNT, count):
        L = self.L
        with parallel_chunks(len(X)):
            self._walk(X, P, B, W, S, EV, MX, tau, CNT, int(count), L.ns, L.nwords, L.nz, L.ngen, L.Zc, L.bshift, L.nlev,
                       F(2.0 ** -self.m.scale_bits), *self._static())

    def segment(self, X, seed, tau, chunks=1, count=False):
        """Run every row of X (n, ns) for time tau; returns the dict ezgillespz.make_engine describes (check out["flag"]).
        seed picks the random numbers of every walker: the same seed, X and tau give the same walkers. In a loop of
        segments use a new seed for each call (seed + step): reusing one replays the same numbers every step and
        gives the wrong law, with no error (audit 1 Dec A4)."""
        _inputs.segment_args(X, self.m.ns, tau, chunks)
        m = self.m
        X = np.ascontiguousarray(X, dtype=np.int32).copy(); n = len(X)
        S = seeds_for(n, seed); EV = np.zeros(n, np.int64); MX = np.zeros(n, np.uint64)
        CNT = np.zeros((n, m.nr) if count else (1, 1), np.int32)
        t0 = time.perf_counter()
        P, B, W = self.rebuild(X)
        t_init = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(chunks):
            self.walk(X, P, B, W, S, EV, MX, tau / chunks, CNT, count)
        dt = time.perf_counter() - t0
        ok = EV >= 0                                     # flagged walkers (events < 0) stopped mid-way
        cons = (bool(self.consistent(X[ok], P[ok], B[ok], W[ok])) if ok.any() else True) if self.check else None
        if not self.guard:
            return {"X": X, "events": EV, "max_total": MX, "counts": CNT, "seconds": dt, "init_seconds": t_init,
                    "consistent": cons, "flag": flag_of(EV)}
        return {"X": X, "events": EV, "max_total": MX, "counts": CNT, "seconds": dt, "init_seconds": t_init,
                "consistent": cons, "P": P, "B": B, "W": W, "flag": flag_of(EV)}



class GpuEngine3:
    """Species-centred kernel on a GPU (CUDA or Metal; see ezgillespz._backend).

    The device functions come from build3, compiled by the backend: Numba CUDA wraps them in @cuda.jit, Metal
    transpiles them to MSL.  This class holds only what is backend-independent — the layout, the buffers and
    the launch — and asks the backend for the kernels.

    guard=True, counts=True: the exact wrap guard (CpuEngine3); natively supported on CPU, CUDA, and Metal.
    reuse_workspace=True retains one exact-walker-count unguarded segment workspace; count=True uses fresh buffers.

    heavy (partner trees, Layout3; default None = no trees): a threshold, a per-species threshold array, or "gate"
    with pilot= (<= 512 evolved states) and tau= (the segment length): tree gate v3 (tree_gate) picks the owners from
    a cost model and a short timed pilot; its answer is in self.gate. Every choice gives the walkers without trees.
    """

    def __init__(self, model, bshift=None, tpb=128, backend=None, unsigned=None, guard=False, counts=True, heavy=None,
                 pilot=None, tau=None, chunks=1, X=None, reuse_workspace=False, gpu_sort=False, schedule="static",
                 refill_k=64, persistent_blocks=None):
        from ._backend import GpuKernelSpec, KernelSpec, get_backend
        import threading

        _no_functions(model)
        self.backend = backend or get_backend("auto")
        if self.backend is None:
            from ._backend import no_gpu_error
            raise no_gpu_error()
        self.m, self.tpb = model, tpb
        self.unsigned = (auto_unsigned(model, getattr(self.backend, "name", "")) if unsigned is None
                         else bool(unsigned))
        self.guard, self.counts = bool(guard), bool(counts)
        self.reuse_workspace = bool(reuse_workspace)
        self.gpu_sort = bool(gpu_sort)
        self.schedule = str(schedule)
        self.refill_k = int(refill_k)
        self.persistent_blocks = persistent_blocks
        self._workspace = None
        self._workspace_lock = threading.RLock()
        if self.reuse_workspace and self.guard:
            raise NotImplementedError("GpuEngine3: reuse_workspace is supported for unguarded engines only")
        self.gate = None
        if self.guard:
            if bshift is None:
                bshift = 6
            if heavy is not None:
                raise ValueError("GpuEngine3: guard=True has no partner trees (heavy=)")
            self._build_guarded(model, bshift)
            return
        if bshift is None:
            if self.backend.name == "metal":
                from ._metal_species import metal_default_bshift
                bshift = metal_default_bshift(model)
            else:
                bshift = 6
        if isinstance(heavy, str):
            if heavy != "gate":
                raise ValueError("heavy: None, a threshold, a per-species array, or 'gate'")
            if pilot is None or tau is None:
                raise ValueError("heavy='gate' needs pilot= (<= 512 evolved states) and tau= (the segment length)")
            heavy, self.gate = tree_gate(model, pilot, tau, X=X, chunks=chunks, bshift=bshift, tpb=tpb,
                                         backend=self.backend)
        L = self.L = Layout3(model, bshift, heavy=heavy)

        if self.backend.name == "metal" and "_SOURCE" not in globals():
            from ._metal_species import build_metal_species_pair
            self._kernels = build_metal_species_pair(
                self.backend, model, L, _STATIC_NAMES3, CLOCK, NLOG_C, NLOG_N)
            self._w_stride = self._kernels.w_stride
            return

        self._w_stride = L.nnodes
        jit, build = self.backend.device_function, build3
        if self.unsigned:
            build, src = unsigned_builder(globals(), "build3")
            jit = jit_with_source(jit, src)
        native_popc, native_mulhi = getattr(self.backend, "integer_intrinsics", lambda: (None, None))()
        native_clz = getattr(self.backend, "clz_intrinsic", lambda: None)()
        init3, walk3 = build(jit, native_popc, native_mulhi, native_clz)

        static = [(nm, np.ascontiguousarray(a)) for nm, a in zip(_STATIC_NAMES3, L.static3())]
        scalars = {"ns": np.int64, "nwords": np.int64, "nz": np.int64, "ngen": np.int64,
                   "Zc": np.uint64, "bshift": np.int64, "nlev": np.int64,
                   "invs": np.float32, "tau": np.float64, "do_count": np.int64}
        gbl = dict(globals())
        init = KernelSpec(
            "k_init", init3, scalars=_taken(scalars, init3), tables=static,
            arrays={"X": (np.int32, L.ns), "P": (np.uint64, L.nwords + L.nsw),
                    "B": (np.uint64, L.nb), "W": (np.uint64, L.nnodes)},
            subs={"i": None}, module_globals=gbl)
        walk = KernelSpec(
            "k_walk", walk3, scalars=_taken(scalars, walk3), tables=static,
            arrays={"X": (np.int32, L.ns), "P": (np.uint64, L.nwords + L.nsw), "B": (np.uint64, L.nb),
                    "W": (np.uint64, L.nnodes), "S": (np.uint64, None), "EV": (np.int64, None),
                    "MX": (np.uint64, None), "CNT": (np.int32, max(model.nr, 1))},
            subs={"i": None, "s": "S"},
            writeback=[("set", "S", 0), ("add", "EV", 1), ("max", "MX", 2)],
            module_globals=gbl)
        self._kernels = self.backend.build(GpuKernelSpec(
            ("species3", bshift, self.unsigned),        # code only: the model's tables are per engine
            self.backend.finish_spec(init), self.backend.finish_spec(walk)))

    def _build_guarded(self, model, bshift):
        """guard=True: the guarded init / walk (ezgillespz._species_guard) through the same backend; a flagged walker
        (events < 0) is skipped by later launches and its event count is set, not added."""
        from ._backend import GpuKernelSpec, KernelSpec
        from . import _species_guard as sg
        self.LS = sg.Layout3S(model, bshift)
        L = self.L = self.LS.L
        if (self.backend.name == "metal" and "_SOURCE" not in globals()
                and os.environ.get("EZG_METAL_SPECIES_GUARD_DIRECT", "1").strip() != "0"):
            from ._metal_species import build_metal_species_guarded_pair
            self._kernels = build_metal_species_guarded_pair(
                self.backend, model, self.LS, sg.STATIC_NAMES_G, CLOCK, NLOG_C, NLOG_N, self.counts
            )
            self._w_stride = self._kernels.w_stride
            return
        self._w_stride = L.nnodes
        init3g, walk3g = sg.build3g(self.backend.device_function, counts=self.counts)
        static = [(nm, np.ascontiguousarray(a)) for nm, a in zip(sg.STATIC_NAMES_G, self.LS.static())]
        scalars = {"ns": np.int64, "nwords": np.int64, "nz": np.int64, "ngen": np.int64,
                   "Zc": np.uint64, "bshift": np.int64, "nlev": np.int64,
                   "invs": np.float32, "tau": np.float64, "do_count": np.int64}
        gbl = dict(vars(sg))
        init = KernelSpec(
            "k_init_g", init3g, scalars=_taken(scalars, init3g), tables=static,
            arrays={"X": (np.int32, L.ns), "P": (np.uint64, L.nwords + L.nsw),
                    "B": (np.uint64, L.ns), "W": (np.uint64, L.nnodes)},
            subs={"i": None}, module_globals=gbl)
        walk = KernelSpec(
            "k_walk_g", walk3g, scalars=_taken(scalars, walk3g), tables=static,
            arrays={"X": (np.int32, L.ns), "P": (np.uint64, L.nwords + L.nsw), "B": (np.uint64, L.ns),
                    "W": (np.uint64, L.nnodes), "S": (np.uint64, None), "EV": (np.int64, None),
                    "MX": (np.uint64, None), "CNT": (np.int32, max(model.nr, 1))},
            subs={"i": None, "s": "S"},
            writeback=[("set", "S", 0), ("add_or_set", "EV", 1), ("max", "MX", 2)],
            skip_if_negative="EV", constants={"CNTS": bool(self.counts)}, module_globals=gbl)
        # the cache key holds the guard and its static reorder (S1), so a guarded kernel never meets an unguarded one
        self._kernels = self.backend.build(GpuKernelSpec(
            ("species_guard", bool(self.counts), model.scale_bits, model.K.tobytes(), bshift,
             self.LS.sv.tobytes(), self.LS.si.tobytes()),
            self.backend.finish_spec(init), self.backend.finish_spec(walk)))

    def bytes_per_walker(self):
        kernels = getattr(self, "_kernels", None)
        if hasattr(kernels, "bytes_per_walker"):
            return kernels.bytes_per_walker()
        return self.L.bytes_per_walker() + max(0, getattr(self, "_w_stride", self.L.nnodes) - self.L.nnodes) * 8

    def _scalars(self, n, tau, count):
        L = self.L
        return {"ns": L.ns, "nwords": L.nwords, "nz": L.nz, "ngen": L.ngen, "Zc": int(L.Zc),
                "bshift": L.bshift, "nlev": L.nlev, "invs": np.float32(2.0 ** -self.m.scale_bits),
                "tau": float(tau), "do_count": int(count), "nwalkers": n}

    def segment(self, X, seed, tau, chunks=1, count=False):
        """Run every row of X (n, ns) for time tau; returns the dict ezgillespz.make_engine describes (check out["flag"]).
        seed picks the random numbers of every walker: the same seed, X and tau give the same walkers. In a loop of
        segments use a new seed for each call (seed + step): reusing one replays the same numbers every step and
        gives the wrong law, with no error (audit 1 Dec A4)."""
        _inputs.segment_args(X, self.m.ns, tau, chunks)
        with self._workspace_lock:
            return self._segment(X, seed, tau, chunks, count)

    def release(self):
        """Drop the retained unguarded segment workspace, if reuse_workspace is enabled."""
        with self._workspace_lock:
            self._workspace = None
            self._metal_scratch = None

    @staticmethod
    def _copy_into(dst, src):
        src = np.ascontiguousarray(src)
        if hasattr(dst, "copy_to_device"):
            dst.copy_to_device(src)
        else:
            dst.copy_from(src)

    def _workspace_for(self, n, X, S, count):
        be, m, L = self.backend, self.m, self.L
        # Counted arrays have a different shape and are intentionally isolated from the retained fast path.
        if self.reuse_workspace and not count and self._workspace is not None and self._workspace["n"] == n:
            ws = self._workspace
            self._copy_into(ws["X"], X)
            self._copy_into(ws["S"], S)
            self._copy_into(ws["EV"], ws["zero_EV"])
            self._copy_into(ws["MX"], ws["zero_MX"])
            return ws

        # Construct a replacement locally, so allocation failure leaves the previous workspace releasable.
        zero_EV = np.zeros(n, np.int64)
        zero_MX = np.zeros(n, np.uint64)
        kernels = getattr(self, "_kernels", None)
        if hasattr(kernels, "scratch_shapes"):
            sh = kernels.scratch_shapes(n)
            use_priv = (not getattr(self, "guard", False)) and getattr(kernels, "use_const", False)
            scratch = getattr(be, "scratch_array", be.device_array) if use_priv else be.device_array
            ws = {
                "n": n,
                "scratch_n": sh["scratch_n"],
                "pb_stride": sh["pb_stride"],
                "X": be.to_device(X),
                "P": scratch(sh["P"], np.uint64),
                "B": scratch(sh["B"], np.uint64),
                "W": scratch(sh["W"], np.uint64),
                "S": be.to_device(S),
                "EV": be.to_device(zero_EV),
                "MX": be.to_device(zero_MX),
                "CNT": be.to_device(np.zeros((n, m.nr) if count else (1, 1), np.int32)),
                "zero_EV": zero_EV,
                "zero_MX": zero_MX,
            }
            if getattr(kernels, "use_split_w", False):
                ws["WT"] = scratch(sh["WT"], np.uint64)
            if getattr(kernels, "use_soa_x", False):
                ws["XT"] = scratch(sh["XT"], np.int32)
        else:
            ws = {
                "n": n,
                "X": be.to_device(X),
                "P": be.device_array((n, L.nwords + L.nsw), np.uint64),
                "B": be.device_array((n, L.nb), np.uint64),
                "W": be.device_array((n, getattr(self, "_w_stride", L.nnodes)), np.uint64),
                "S": be.to_device(S),
                "EV": be.to_device(zero_EV),
                "MX": be.to_device(zero_MX),
                "CNT": be.to_device(np.zeros((n, m.nr) if count else (1, 1), np.int32)),
                "zero_EV": zero_EV,
                "zero_MX": zero_MX,
            }
        if self.reuse_workspace and not count:
            self._workspace = ws
        return ws

    def _segment(self, X, seed, tau, chunks=1, count=False):
        be, m, L = self.backend, self.m, self.L
        n = len(X)
        X = np.ascontiguousarray(X, dtype=np.int32)
        ws = self._workspace_for(n, X, seeds_for(n, seed), count)
        dX, dP, dB, dW = ws["X"], ws["P"], ws["B"], ws["W"]
        dS, dEV, dMX, dC = ws["S"], ws["EV"], ws["MX"], ws["CNT"]

        if hasattr(self._kernels, "run_segment"):
            arrays = dict(X=dX, P=dP, B=dB, W=dW, S=dS, EV=dEV, MX=dMX, CNT=dC)
            if "WT" in ws:
                arrays["WT"] = ws["WT"]
            if "XT" in ws:
                arrays["XT"] = ws["XT"]
            be.synchronize()
            t_init, dt = self._kernels.run_segment(
                arrays, n, tau, chunks, count, self.tpb, ws["scratch_n"], ws["pb_stride"],
                gpu_sort=getattr(self, "gpu_sort", False),
                schedule=getattr(self, "schedule", "static"),
                refill_k=getattr(self, "refill_k", 64),
                persistent_blocks=getattr(self, "persistent_blocks", None),
            )
            be.synchronize()
        else:
            blocks = (n + self.tpb - 1) // self.tpb
            be.synchronize()                             # GPU launches are asynchronous: time only finished work
            t0 = time.perf_counter()
            self._kernels.launch_init(blocks, self.tpb,
                                      dict(X=dX, P=dP, B=dB, W=dW), self._scalars(n, tau / chunks, count))
            be.synchronize()
            t_init = time.perf_counter() - t0
            t0 = time.perf_counter()
            arrays = dict(X=dX, P=dP, B=dB, W=dW, S=dS, EV=dEV, MX=dMX, CNT=dC)
            scalars = self._scalars(n, tau / chunks, count)
            for _ in range(chunks):
                self._kernels.launch_walk(blocks, self.tpb, arrays, scalars)
            be.synchronize()
            dt = time.perf_counter() - t0
        out = {"X": dX.copy_to_host(), "events": dEV.copy_to_host(), "max_total": dMX.copy_to_host(),
               "counts": dC.copy_to_host(), "seconds": dt, "init_seconds": t_init}
        out["flag"] = flag_of(out["events"])
        if self.guard:
            W_h = dW.copy_to_host()
            if W_h.shape[1] != L.nnodes:
                W_h = np.ascontiguousarray(W_h[:, :L.nnodes])
            out.update(P=dP.copy_to_host(), B=dB.copy_to_host(), W=W_h)
        return out

    def _inplace_scratch(self, n):
        """Persistent Metal scratch buffers (P, B, W[, WT, XT], S, EV, MX, CNT) of capacity >= n."""
        sc = getattr(self, "_metal_scratch", None)
        if sc is not None and sc["cap"] >= n:
            return sc
        cap = max(int(n), 256)
        if sc is not None:
            cap = max(cap, int(sc["cap"] * 1.25))
        be, L = self.backend, self.L
        dS = be.device_array(cap, np.uint64)
        dEV = be.device_array(cap, np.int64)
        dMX = be.device_array(cap, np.uint64)
        kernels = getattr(self, "_kernels", None)
        if hasattr(kernels, "scratch_shapes"):
            sh = kernels.scratch_shapes(cap)
            use_priv = (not getattr(self, "guard", False)) and getattr(kernels, "use_const", False)
            scratch = getattr(be, "scratch_array", be.device_array) if use_priv else be.device_array
            sc = {
                "cap": cap,
                "scratch_n": sh["scratch_n"],
                "pb_stride": sh["pb_stride"],
                "P": scratch(sh["P"], np.uint64),
                "B": scratch(sh["B"], np.uint64),
                "W": scratch(sh["W"], np.uint64),
                "S": dS, "EV": dEV, "MX": dMX,
                "CNT": be.device_array((1, 1), np.int32),
                "S_v": dS._mapped_view(), "EV_v": dEV._mapped_view(), "MX_v": dMX._mapped_view(),
            }
            if getattr(kernels, "use_split_w", False):
                sc["WT"] = scratch(sh["WT"], np.uint64)
            if getattr(kernels, "use_soa_x", False):
                sc["XT"] = scratch(sh["XT"], np.int32)
        else:
            sc = {
                "cap": cap,
                "P": be.device_array((cap, L.nwords + L.nsw), np.uint64),
                "B": be.device_array((cap, L.nb), np.uint64),
                "W": be.device_array((cap, getattr(self, "_w_stride", L.nnodes)), np.uint64),
                "S": dS, "EV": dEV, "MX": dMX,
                "CNT": be.device_array((1, 1), np.int32),
                "S_v": dS._mapped_view(), "EV_v": dEV._mapped_view(), "MX_v": dMX._mapped_view(),
            }
        self._metal_scratch = sc
        return sc

    def run_metal_inplace(self, dX, n, seed, tau, chunks=1):
        """Zero-copy unified-memory Metal segment: mutates `dX` (MetalArray, rows >= n) in place and
        returns mapped views of events/max_total with zero memmove copies and zero per-segment allocs."""
        with self._workspace_lock:
            n = int(n)
            sc = self._inplace_scratch(n)
            sc["S_v"][:n] = np.random.default_rng(_inputs.check_seed(seed)).integers(1, 2 ** 63 - 1, size=n, dtype=np.int64).view(np.uint64)
            sc["EV_v"][:n] = 0
            sc["MX_v"][:n] = 0
            if hasattr(self._kernels, "run_segment"):
                arrays = dict(X=dX, P=sc["P"], B=sc["B"], W=sc["W"],
                              S=sc["S"], EV=sc["EV"], MX=sc["MX"], CNT=sc["CNT"])
                if "WT" in sc:
                    arrays["WT"] = sc["WT"]
                if "XT" in sc:
                    arrays["XT"] = sc["XT"]
                t_init, dt = self._kernels.run_segment(
                    arrays, n, tau, chunks, False, self.tpb, sc["scratch_n"], sc["pb_stride"], fuse=True
                )
            else:
                blocks = (n + self.tpb - 1) // self.tpb
                scal = self._scalars(n, tau / chunks, False)
                t0 = time.perf_counter()
                self._kernels.launch_init(blocks, self.tpb, dict(X=dX, P=sc["P"], B=sc["B"], W=sc["W"]), scal)
                t_init = time.perf_counter() - t0
                arrays = dict(X=dX, P=sc["P"], B=sc["B"], W=sc["W"], S=sc["S"], EV=sc["EV"], MX=sc["MX"], CNT=sc["CNT"])
                t0 = time.perf_counter()
                for _ in range(chunks):
                    self._kernels.launch_walk(blocks, self.tpb, arrays, scal)
                dt = time.perf_counter() - t0
            return {"events": sc["EV_v"][:n], "max_total": sc["MX_v"][:n], "seconds": dt, "init_seconds": t_init}


def _taken(all_scalars, fn):
    """The subset of `all_scalars` that `fn` actually takes, in the order it takes them."""
    code = getattr(fn, "py_func", getattr(fn, "fn", fn)).__code__   # real CUDA: .py_func; simulator and Metal: .fn
    return {nm: all_scalars[nm] for nm in code.co_varnames[:code.co_argcount] if nm in all_scalars}


_STATIC_NAMES = ["Uc", "Hc", "su_ptr", "su_q", "su_K", "sh_ptr", "sh_q", "sh_K", "op", "pK", "prs", "rq", "rK",
                 "os_b", "os_r", "ow_m", "ow_r", "tp", "tK", "ps_b", "ps_r", "pw_m", "pw_r", "zq", "zK", "gq",
                 "sg_ptr", "sg_idx", "K", "rp", "ri", "sp", "si", "sv", "off", "sizes"]
_STATIC_NAMES3 = _STATIC_NAMES + ["bs", "lf", "ls", "hb", "h1", "h2", "tq", "pkp", "suC", "zC"]       # Layout3.static3(): the compact state's maps


# ----------------------------------------------------------------------------- TREE GATE v3: which owners get a partner tree
# Instead of the rule n0 >= SK_HEAVY (256), decide per heavy owner from a cost model and a short timed pilot, at engine
# build: GpuEngine3(model, heavy="gate", pilot=<= 512 evolved states, tau=segment[, chunks=, X=]), or
# tree_gate(...) -> (heavy array, info). The rule names no model and n0 is not in it. Per owner o with >= 64 pairs,
# exact expectations over the pilot states (gate_owner_stats): sel (selection share of o's pair group), scan (present
# partners scanned up to the selected one), tree (descent visits), upd (share of events changing a partner of a present
# o) x w (tree levels written), app (appearance share) x ntot (tree size), KB of tree per walker;
#   dt(o) = c_tree sel tree - c_scan sel scan + c_upd upd w + c_reb app ntot + c_mem KB    (ns per event; GATE_COEF)
#   T_off: one short timed pilot launch of the no-tree engine (median of `rounds`)
#   N0 = {path(o) = sel (c_scan scan - c_tree tree) <= 0}: no tree; Y = {dt < -eps T(Y)}, T(Y) = T_off + sum_Y dt, to a
#   fixed point (a cycle keeps the smaller set); N = {dt > +eps T(Y)}; U = the rest by path, largest first.
#   U empty: Y. Else time the nested chain Y, Y+u1, ... (every prefix up to 8, then doubling, and Y+U) interleaved on
#   the pilot and keep the smallest prefix whose median is within max(1 %, 3 sigma sqrt(2/rounds)) of the fastest.
# Every choice gives the trees-off trajectories (a tree changes how a pair is found, not which), so the gate decides
# speed only; no kernel source changes (the heavy array is a Layout3 table).
# Adopted 29 Oct 2026 from the research copy tree_gate 1 (21 Oct), gate v3 (VERDICT PASS 9/9; every identity and
# choice item PASS on the 7 RESULTS.md models and a whole-cell model, whose choice was 4.27-4.34x off, within 2 % of
# the best).
# GATE_COEF / GATE_EPS are fit_heavy_tree 1's on the RTX 5070 Ti; a CPU engine or another card needs its own fit, so
# CpuEngine3 refuses heavy="gate" (tree_gate(..., gpu=False) runs, on the 5070 Ti's coefficients).
# In the package the engines build no tree
# unless asked (heavy= a threshold / array, or "gate"); the research copy's default was SK_HEAVY = 256 pairs. Gate v3
# chose no tree on each of the 7 RESULTS.md models, so no tree is its own answer there.
GATE_VERSION = "tree_gate 1 (2026-10-21): gate v3 of bench_tree_gate3.py (developer, 18 Oct); ezgillespz species-port PR 3"
GATE_COEF = {"tree": 0.10395043280603822, "scan": 0.1387610340046383, "upd": 0.5178766705668382,
             "reb": 0.0321460103247157, "mem": 0.0034235942494990827}      # fit_heavy_tree 1, ns per unit, RTX 5070 Ti
GATE_EPS = 0.0522                # the fit's rms relative error over the sweep's 64 configurations (its resolution)
GATE_NMIN = 64                   # owners with fewer pairs never get a tree
GATE_FLOOR_PICK = 0.01           # a larger chain prefix must beat the smaller ones by at least this
GATE_CHAIN_FULL = 8
GATE_NONE_T = 1 << 62


def gate_thresholds(ns, owners):
    """Layout3's per-species threshold array: a tree for the species in `owners`, none for the others."""
    t = np.full(ns, GATE_NONE_T, np.int64)
    t[list(owners)] = 1
    return t


def gate_owner_stats(m, L, X, nmin=GATE_NMIN):
    """Exact expectations over the states X for every owner with >= nmin pairs (bench_heavy_tree.owner_stats)."""
    npair = np.diff(L.op).astype(np.int64)
    owners = [int(o) for o in np.argsort(-npair, kind="stable") if npair[o] >= nmin]
    if not owners:
        return []
    A = np.zeros((len(X), m.nr))
    for a in range(0, len(X), 256):
        A[a:a + 256] = m.propensities(X[a:a + 256])
    A[:, np.asarray(getattr(m, "fast", np.zeros(m.nr, bool)), bool)] = 0.0
    tot = float(A.sum())
    chg = [dict() for _ in range(m.nr)]
    for q in range(m.nr):
        for e in range(int(m.sp[q]), int(m.sp[q + 1])):
            chg[q][int(m.si[e])] = chg[q].get(int(m.si[e]), 0) + int(m.sv[e])
    out = []
    for o in owners:
        lo, hi = int(L.op[o]), int(L.op[o + 1])
        n0 = hi - lo
        n1 = (n0 + 63) >> 6
        lev2 = n1 > 64
        n2 = (n1 + 63) >> 6 if lev2 else 0
        parts = L.pkp[lo:hi].astype(np.int64)
        pq = [L.rq[int(L.prs[k]):int(L.prs[k + 1])] for k in range(lo, hi)]
        Wp = np.stack([A[:, q].sum(1) for q in pq], 1)
        pres_o = X[:, o] > 0
        Pp = X[:, parts] > 0
        sel = float(Wp.sum() / tot) if tot > 0 else 0.0
        rank_pres = np.cumsum(Pp, 1)
        qidx = np.arange(n0)
        tsteps = ((qidx >> 6) + 1) + ((qidx & 63) + 1) + (((qidx >> 12) + 1) if lev2 else 0)
        wt = Wp.sum()
        scan = float((Wp * rank_pres).sum() / wt) if wt > 0 else 0.0
        tree = float((Wp * tsteps[None, :]).sum() / wt) if wt > 0 else 0.0
        pset = set(int(p) for p in parts)
        up_o = np.array([chg[q].get(o, 0) > 0 for q in range(m.nr)])
        touch = np.array([any(s in pset for s, d in chg[q].items() if d != 0) for q in range(m.nr)])
        app = float(A[~pres_o][:, up_o].sum() / tot) if tot > 0 else 0.0
        upd = float(A[pres_o][:, touch].sum() / tot) if tot > 0 else 0.0
        ntot = n0 + n1 + n2
        w = 3 if lev2 else 2
        out.append(dict(owner=o, n0=n0, ntot=ntot, sel=sel, scan=scan, tree=tree, app=app, upd=upd,
                        rebuild=app * ntot, update=upd * w))
    return out


def gate_dt_owner(s, c=GATE_COEF):
    """Predicted extra ns per event of a tree for this owner (fit_heavy_tree.dt_owner)."""
    return (c["tree"] * s["sel"] * s["tree"] - c["scan"] * s["sel"] * s["scan"] + c["upd"] * s["update"]
            + c["reb"] * s["rebuild"] + c["mem"] * 8.0 * s["ntot"] / 1000.0)


def gate_path_saving(s, c=GATE_COEF):
    return s["sel"] * (c["scan"] * s["scan"] - c["tree"] * s["tree"])


def gate_decide(st, t_off, c=GATE_COEF, eps=GATE_EPS):
    """(Y, N0, N, U, T(Y), dt, path) on the pilot's owner rows (bench_tree_gate3.decide)."""
    dt = {int(s["owner"]): gate_dt_owner(s, c) for s in st}
    ps = {int(s["owner"]): gate_path_saving(s, c) for s in st}
    N0 = sorted(o for o in dt if ps[o] <= 0.0)
    live = [o for o in dt if ps[o] > 0.0]
    Y = {o for o in live if dt[o] < 0}
    seen, it = [], 0
    while it < 50:
        it += 1
        Tq = t_off + sum(dt[o] for o in Y)
        Yn = {o for o in live if dt[o] < -eps * Tq}
        if Yn == Y:
            break
        if Yn in seen:
            Y = min(seen + [Yn], key=len)
            break
        seen.append(Y); Y = Yn
    Tq = t_off + sum(dt[o] for o in Y)
    N = sorted(o for o in live if o not in Y and dt[o] > eps * Tq)
    U = sorted((o for o in live if o not in Y and o not in N), key=lambda o: (-ps[o], o))
    return sorted(Y), N0, N, U, Tq, dt, ps


def gate_chain_ks(nu, full=GATE_CHAIN_FULL):
    ks = list(range(min(nu, full) + 1))
    k = full * 2
    while k < nu:
        ks.append(k); k *= 2
    if nu not in ks:
        ks.append(nu)
    return ks


def _gate_timed(E, X, tau, chunks, rounds, seed):
    sp = {k: [] for k in E}
    for r in range(rounds):
        for k, e in E.items():
            o = e.segment(X, seed, tau, chunks)
            sp[k].append(o["events"].sum() / o["seconds"] / 1e6)
    return sp


def _gate_rel_sd(v):
    v = np.asarray(v, float)
    return float(v.std(ddof=1) / v.mean()) if len(v) > 1 and v.mean() > 0 else 0.0


def tree_gate(m, pilot, tau, X=None, chunks=1, rounds=5, frac=0.25, gpu=True, c=GATE_COEF, eps=GATE_EPS, bshift=6,
              tpb=128, backend=None):
    """Gate v3 at engine build. pilot: <= 512 evolved states (rows) for the owner statistics; X: the walkers the pilot
    launches time (default: pilot tiled to 4096); tau, chunks: the segment and its launch split (the pilot runs `frac`
    of it). Returns (threshold array for Layout3 / the engines' heavy=, info dict)."""
    pilot = np.ascontiguousarray(pilot[:512], dtype=np.int32)
    L0 = Layout3(m, bshift, heavy=gate_thresholds(m.ns, []))
    st = gate_owner_stats(m, L0, pilot)
    info = dict(version=GATE_VERSION, owners=len(st), Y=[], U=[], N=[], N0=[], chain={}, pick=[], t_off=None)
    if not st:
        return gate_thresholds(m.ns, []), info
    if X is None:
        X = pilot[np.arange(4096) % len(pilot)].copy()
    if gpu:
        Eng = lambda owners: GpuEngine3(m, bshift, tpb, backend=backend, heavy=gate_thresholds(m.ns, owners))
    else:
        Eng = lambda owners: CpuEngine3(m, bshift, heavy=gate_thresholds(m.ns, owners))
    ptau, pch = tau * frac, max(1, int(round(chunks * frac)))
    E = {"off": Eng([])}
    E["off"].segment(X[:256], 3, ptau / 5, 1)
    sp = _gate_timed(E, X, ptau, pch, rounds, 81)
    t_off = 1e3 / float(np.median(sp["off"]))
    Y, N0, N, U, Tq, dt, ps = gate_decide(st, t_off, c, eps)
    info.update(Y=Y, N0=N0, N=N, U=U, T=Tq, t_off=t_off, dt=dt, path=ps)
    pick = list(Y)
    if U:
        lab = lambda k: "Y" if k == 0 else ("Y+U" if k == len(U) else "Y+%d" % k)
        ks = gate_chain_ks(len(U))
        Ec = {lab(k): Eng(list(Y) + U[:k]) for k in ks}
        for e in Ec.values():
            e.segment(X[:256], 3, ptau / 5, 1)
        spc = _gate_timed(Ec, X, ptau, pch, rounds, 83)
        med = {l: float(np.median(v)) for l, v in spc.items()}
        sig = max(_gate_rel_sd(v) for v in spc.values())
        thr = max(GATE_FLOOR_PICK, 3 * sig * math.sqrt(2.0 / rounds))
        fastest = max(med, key=med.get)
        kp = min(k for k in ks if med[lab(k)] >= (1 - thr) * med[fastest])
        pick = list(Y) + U[:kp]
        info.update(chain=med, threshold=thr, fastest=fastest, pick_label=lab(kp))
    info["pick"] = sorted(pick)
    return gate_thresholds(m.ns, pick), info
