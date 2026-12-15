"""
ezgillespz.colony -- a colony of interacting cells as ONE walker of an exact integer kernel (CPU and CUDA).

One walker = one colony: a list of cell slots, each a small vector of integer counts, plus shared pool species. The
colony is one continuous-time Markov chain and is sampled exactly (direct method), with the package's arithmetic:

  * rates are 64-bit fixed-point integers (K = round(k 2^bits)); every propensity is an exact integer product;
  * random words are splitmix64 (one counter per walker, advanced by GAMMA per draw: the package's _mix);
  * the waiting time is the package's integer -ln (species_kernel._nlog) over the integer total, t in float64;
  * GPU = CPU walker for walker from the same seeds and chunks: one Python source compiled with numba.njit and
    cuda.jit(device=True), no floating point in any choice, no fastmath.

The model (ColonyModel) has three kinds of reaction:

  pool reactions     colony-level, on the pool only:      0 -> S (k),  S -> 0 (k S)
  cell families      one per cell reaction; its propensity summed over the live cells is
                         a_f = K_f * [pool count] * H_f,   H_f = sum over cells of h_f(x_cell)
                     with h_f = 1 (zero-order per cell: synthesis, washout), x_a, x_a x_b, or x_a (x_a - 1) / 2.
                     H_f is MAINTAINED (never recomputed), so a pool change costs nothing per cell: the aggregated form
                     k_u * S * sum(T) of the prototype, for every family.
                     TABLE-VALUED rates.
                       * a cell table: h_f(x) = Tab_f[x_a] (or Tab_f[x_a] * x_b), Tab_f[x] = round(k_f h(x) 2^(bits - pb))
                         for x < L; a count x_a >= L reads the last entry (or raises the TABRANGE flag if the model
                         says the table must cover the range: table_strict=True). k_f is folded into the table.
                       * a pool table: g_f(S) = Tab[S] = round(g(S) 2^pb) in place of the linear [pool count]
                         (sensing), same end rule (pool_table_strict); pb = pool_bits, so a family's product
                         K * g * H stays at the kernel's scale 2^bits.
                     Every entry is rounded ONCE at build time; Tables.table_eta reports the largest relative error per
                     table (the rounding error per entry). H_f and the block sums are maintained exactly as before
                     (subtract the old h, add the new one). A model without tables runs the table-free code paths:
                     the same walkers, bit for bit.
                     A 2-D POOL TABLE (density sensing).
                       * g_f(y, n) = Tab2[y, n] = round(g(y, n) 2^pb) in place of the linear [pool count], read at the
                         current pool count y and the current LIVE CELL COUNT n each time the class rates are formed
                         (they are formed per event already, so a division or washout needs no H update): density
                         sensing, threshold kappa n. y as a 1-D pool table (last row past the end, or TABRANGE when
                         strict); n <= C by construction (the table has C + 1 columns; n = C + 1 is OVERCAP first).
                         Stored row-major [y, n] in the same pool-table array (ptab), pcol = C + 1 columns.
                       * A model without a 2-D table runs the 1-D code: the same walkers, bit for bit.
  actions           a family may REMOVE its cell (washout: swap-with-last) or trigger DIVISION when, after its event,
                     the cell's division species reaches the threshold: every species split Bin(x, 1/2) (or copied),
                     daughter appended at slot n.

An event: (1) class = pool reaction or family, by an exact integer cumulative sum over the classes (recomputed per event,
O(classes)); (2) the cell within a family, by per-family block sums over blocks of 16 cells, then a scan of the block
(the compact kernel's slot choice, with cells as the items; h_f = 1 families pick the cell directly); (3) apply the
family's stoichiometry to the cell and the pool, updating H_f and the block sums of the families that read the changed
species (subtract before, add after: no scratch storage); (4) the action. Bin(x, 1/2) is sampled EXACTLY as the number
of one-bits in x fair random bits (popcount of ceil(x / 64) splitmix64 words): integer, O(x / 64), device-identical.

Per-walker state (rows = walkers):
  X   (W, C*S) int32    cell c's species s at c*S + s; slots 0..n-1 live, the rest zero
  NC  (W,)     int64    live cells n
  Y   (W, P)   int64    pool counts
  HS  (W, F)   uint64   H_f (unused for h_f = 1 families: H = n)
  BS  (W, F*NB) uint64  block sums of h_f over blocks of 16 slots (NB = C/16)
  SS  (W,)     uint64   generator state;  EV (W,) int64 events (or a negative flag);  CNT (W, classes + 1) counts
Flags: OVERFLOW (a propensity product reached 2^61, or the total 2^62: choose fewer bits), OVERCAP (a division found
no free slot: rerun with a larger C), BADSEL (a selection walked off its list: an invariant was broken), XOVERFLOW (set
on the host after run(): a live cell count went negative, i.e. an int32 species wrapped past 2^31 - 1; the kernel does
not test it per event).

Arithmetic: the package's species_kernel (_mix, _mulhi, _nlog, _popc and the constants), so the colony walker draws
and rounds exactly as the package's other kernels do.
Engine options (ColonyEngine): reuse=True (default) - the class choice reads the class rates the total pass just
formed; resident=True - the state stays on the device across run() (pull / push), the XOVERFLOW test runs on the
device; resample(st, parents) - weighted-ensemble split / merge as a device gather; order='dev' (needs resident) -
colonies permuted by their last launch's events so a warp's colonies have similar rates, pull() unpermutes. None of
them changes any colony's trajectory.
"""


VERSION = ("ezgillespz.colony 1 (colony_kernel 4, md5 a5cee6e5): integer agent-list colony walker, cell / "
           "pool tables, 2-D pool table g(y, n), remove / divide actions; GPU = CPU walker for walker")

import math, warnings
import numpy as np
import numba as nb

from . import species_kernel as sk

U, F, T, F64, I64 = np.uint64, np.float32, np.float64, np.float64, np.int64
GAMMA, S40, UZERO, U1, LIMIT = sk.GAMMA, sk.S40, sk.UZERO, sk.U1, sk.LIMIT
PLIM = F64(2.0 ** 61)                     # a single class product must stay below this (then the total stays < 2^62 + ...)
BLK = 4                                   # log2 of cells per block
U63 = U(63)
OVERFLOW = I64(sk.OVERFLOW)
BADSEL = I64(sk.BADSEL)
OVERCAP = I64(-(1 << 42))
XOVERFLOW = I64(-(1 << 43))
TABRANGE = I64(-(1 << 44))
RATE_TOL = 1e-6
FLAGS = {int(OVERFLOW): "OVERFLOW", int(BADSEL): "BADSEL", int(OVERCAP): "OVERCAP", int(XOVERFLOW): "XOVERFLOW",
         int(TABRANGE): "TABRANGE"}
KIND_TAB, KIND_TABX = 4, 5                # fk for a cell table on x_a, and a cell table on x_a times x_b

# the model tables, in kernel order
TABLES = ("pr_K", "pr_in", "pr_dp", "fK", "fpool", "fk", "fa", "fb", "fdc", "fdp", "fact", "aff_ptr", "aff_idx",
          "nc_idx", "div_s", "div_M", "part", "tab", "toff", "tlen", "tstrict", "fpk", "ptab", "poff", "plen", "pstrict",
          "pcol")


class RateRoundingWarning(UserWarning):
    pass


# ============================================================================ the model
class ColonyModel:
    """Cells with internal species, a shared pool, pool reactions, cell reaction families, division.

        m = ColonyModel(["A", "P", "T"], ["S"])
        m.pool_reaction(90.0, delta={"S": +1})                                  # 0 -> S
        m.pool_reaction(1.0, reactant="S", delta={"S": -1})                     # S -> 0
        m.cell_reaction(0.025, cell=("T",), pool="S", delta={"A": +1}, pool_delta={"S": -1}, name="uptake")
        m.cell_reaction(1.0, cell=("A",), delta={"A": -1, "P": +1}, action="divide", name="conversion")
        m.cell_reaction(0.02, cell=(), action="remove", name="washout")
        m.division("P", 40, copy=())
    cell=(): h = 1 per live cell; ("X",): x; ("X", "Y"): x y; ("X", "X"): x (x - 1) / 2 (the 1/2 is in h, not in k).

    Tables (version 2):
        hill = lambda x: 1.0 / (1.0 + (x / 6.0) ** 3)
        m.cell_reaction(0.3, cell=("B",), table=hill, table_len=1024, pool="S", delta={"A": +1}, pool_delta={"S": -1})
            per cell k * S * hill(B): table= a callable on 0..table_len-1 or an array; cell=("X",) reads Tab[x],
            cell=("X", "Y") reads Tab[x] * y. table_strict=True: a count >= table_len flags the walker TABRANGE
            (else it reads the last entry).
        m.cell_reaction(2.0, cell=("R",), pool="Q", pool_table=lambda q: q / (q + 20.0), pool_table_len=4096)
            per cell 2 * g(Q) * R (sensing): the pool factor g(S) from a table instead of the linear count;
            pool_bits (default 20) is its fixed-point scale, the rest of the family runs at 2^(bits - pool_bits).

    2-D pool table (version 3):
        g2 = lambda q, n: b + (1 - b) * q**4 / ((kappa * n)**4 + q**4)
        m.cell_reaction(k_a, cell=("Off", "R"), pool="Q", pool_table2=g2, pool_table_len=L, pool_table_strict=True,
                        pool_bits=30, delta={"Off": -1, "On": +1})
            per cell k_a * g2(Q, n) * Off * R, n = the colony's live cell count at that instant (the cell included).
            pool_table2= a callable (y, n) -> float, evaluated once per entry for y < pool_table_len and 1 <= n <= C
            (C = the engine's capacity; the n = 0 column is 0 and never read: a colony with no cell has H = 0), or
            pool_table2_vec=True: the callable is called ONCE as g2(Y, N) with int64 arrays Y (L, 1) and N (1, C) and
            returns the (L, C) values for n = 1..C; or an array of shape (L, >= C + 1) whose column n is n (taken as
            given, column 0 included). y past the end: as a 1-D pool table (last row, or TABRANGE when strict).
    """
    def __init__(self, cell_species, pool_species=()):
        self.cs = list(cell_species); self.ps = list(pool_species)
        self.pool_rx = []; self.fam = []
        self.div = None

    def pool_reaction(self, k, reactant=None, delta=None, name=None):
        self.pool_rx.append(dict(k=float(k), reactant=reactant, delta=dict(delta or {}), name=name or "pool%d" % len(self.pool_rx)))

    def cell_reaction(self, k, cell=(), pool=None, delta=None, pool_delta=None, action=None, name=None,
                      table=None, table_len=None, table_strict=False,
                      pool_table=None, pool_table_len=None, pool_table_strict=False, pool_bits=20,
                      pool_table2=None, pool_table2_vec=False):
        assert action in (None, "remove", "divide")
        assert len(cell) <= 2
        if pool_table2 is not None and pool_table is not None:
            raise ValueError("family %r: pool_table= and pool_table2= are exclusive (one pool factor per family)" % (name,))
        t2 = None
        if pool_table2 is not None:
            t2 = _table2_spec(pool_table2, pool_table_len, bool(pool_table2_vec))
        self.fam.append(dict(k=float(k), cell=tuple(cell), pool=pool, delta=dict(delta or {}), pool_delta=dict(pool_delta or {}),
                             action=action, name=name or "cell%d" % len(self.fam),
                             table=_table_values(table, table_len, "table"), table_strict=bool(table_strict),
                             pool_table=_table_values(pool_table, None if t2 is not None else pool_table_len, "pool_table"),
                             pool_table_strict=bool(pool_table_strict), pool_bits=int(pool_bits), pool_table2=t2))

    def division(self, species, at, copy=()):
        """A cell divides right after a 'divide' family's event that leaves x[species] >= at. Species in copy are
        inherited by both daughters (a fixed per-cell property); every other species is split Bin(x, 1/2)."""
        self.div = dict(species=species, at=int(at), copy=tuple(copy))

    # ------------------------------------------------------------------ class names (pool reactions, then families)
    def class_names(self):
        return [r["name"] for r in self.pool_rx] + [f["name"] for f in self.fam]

    def validate(self):
        ci = {s: i for i, s in enumerate(self.cs)}; pi = {s: i for i, s in enumerate(self.ps)}
        for r in self.pool_rx:
            assert r["reactant"] is None or r["reactant"] in pi, r
            for s, d in r["delta"].items():
                assert s in pi, r
                if d < 0:
                    assert s == r["reactant"] and d == -1, "a pool reaction may only consume its reactant, one at a time: %r" % r
        for f in self.fam:
            for s in f["cell"]:
                assert s in ci, f
            assert f["pool"] is None or f["pool"] in pi, f
            for s, d in f["delta"].items():
                assert s in ci, f
                if d < 0:
                    need = f["cell"].count(s)
                    assert need >= -d, "a family may only consume its own reactants: %r" % f
            for s, d in f["pool_delta"].items():
                assert s in pi, f
                if d < 0:
                    assert s == f["pool"] and d == -1, "a family may consume only its pool reactant, one at a time: %r" % f
            if f["action"] == "divide":
                assert self.div is not None, "a 'divide' family needs ColonyModel.division(...)"
            if f["table"] is not None:
                if len(f["cell"]) == 0:
                    raise ValueError("family %r: a cell table needs cell=('X',) or ('X', 'Y')" % f["name"])
                if len(f["cell"]) == 2 and f["cell"][0] == f["cell"][1]:
                    raise ValueError("family %r: a cell table with cell=('X', 'X') is ambiguous; fold x into the table" % f["name"])
            if f["pool_table"] is not None or f.get("pool_table2") is not None:
                if f["pool"] is None:
                    raise ValueError("family %r: pool_table= / pool_table2= needs pool=" % f["name"])
                if not 0 <= f["pool_bits"] <= 40:
                    raise ValueError("family %r: pool_bits %d outside 0..40" % (f["name"], f["pool_bits"]))
        if self.div is not None:
            d = self.div
            if d["species"] not in ci:
                raise ValueError("division species %r is not a cell species" % (d["species"],))
            if d["at"] < 1:
                raise ValueError("division threshold must be >= 1, got %d" % d["at"])
            if d["species"] in d["copy"]:
                raise ValueError("division species %r is in copy=: both daughters would keep x >= %d and every later "
                                 "divide event would divide again" % (d["species"], d["at"]))
            for s in d["copy"]:
                if s not in ci:
                    raise ValueError("copy species %r is not a cell species" % (s,))


def _rate_int(k, bits):
    if k < 0:
        raise ValueError("negative rate constant %r" % k)
    K = int(round(k * 2.0 ** bits))
    if k > 0 and K == 0:
        raise ValueError("rate constant %r rounds to 0 at 2^%d: the reaction would be switched off (use more bits)" % (k, bits))
    if K >= 2 ** 62:
        raise ValueError("rate constant %r is >= 2^62 at 2^%d: fixed-point overflow (use fewer bits)" % (k, bits))
    err = (K / 2.0 ** bits - k) / k if k != 0 else 0.0
    return K, err


def _table_values(t, length, what):
    """A table given as a callable on 0..length-1 or as a sequence -> float64 array (None stays None)."""
    if t is None:
        if length is not None:
            raise ValueError("%s_len given without %s=" % (what, what))
        return None
    if callable(t):
        if length is None or int(length) < 1:
            raise ValueError("%s= is a callable: give %s_len >= 1" % (what, what))
        v = np.array([float(t(x)) for x in range(int(length))], np.float64)
    else:
        v = np.asarray(t, np.float64).ravel()
        if length is not None and int(length) != v.shape[0]:
            raise ValueError("%s has %d entries, %s_len says %d" % (what, v.shape[0], what, int(length)))
    if v.shape[0] < 1 or not np.all(np.isfinite(v)) or (v < 0).any():
        raise ValueError("%s: entries must be finite and >= 0 (and at least one)" % what)
    return v


def _table2_spec(t, length, vec):
    """Version 3: a 2-D pool table as given (an array is checked now; a callable is tabulated by Tables at the
    engine's C). Returns a dict."""
    if callable(t):
        if length is None or int(length) < 1:
            raise ValueError("pool_table2= is a callable: give pool_table_len >= 1 (the pool-count axis)")
        return dict(fn=t, L=int(length), vec=bool(vec), arr=None)
    v = np.asarray(t, np.float64)
    if v.ndim != 2 or v.shape[0] < 1 or v.shape[1] < 2:
        raise ValueError("pool_table2 array must be 2-D [pool count, live cells], at least 1 x 2; got shape %r" % (v.shape,))
    if length is not None and int(length) != v.shape[0]:
        raise ValueError("pool_table2 has %d rows, pool_table_len says %d" % (v.shape[0], int(length)))
    if not np.all(np.isfinite(v)) or (v < 0).any():
        raise ValueError("pool_table2: entries must be finite and >= 0")
    return dict(fn=None, L=int(v.shape[0]), vec=False, arr=v)


def _table2_values(spec, C, what):
    """The (L, ncol) float64 values of a 2-D pool table; ncol = C + 1 for a callable (column 0 = 0, never read: n = 0
    has H = 0), the array's own width (>= C + 1 when C is given) otherwise."""
    if spec["arr"] is not None:
        v = spec["arr"]
        if C is not None and v.shape[1] < int(C) + 1:
            raise ValueError("%s: %d columns, the engine's capacity C %d needs C + 1 = %d (n <= C)"
                             % (what, v.shape[1], int(C), int(C) + 1))
        return v
    if C is None:
        raise ValueError("%s is a callable: the table needs the capacity C (ColonyEngine passes it; Tables(m, bits, C))" % what)
    L, C = spec["L"], int(C)
    v = np.zeros((L, C + 1), np.float64)
    fn = spec["fn"]
    if spec["vec"]:
        with np.errstate(all="ignore"):
            r = np.asarray(fn(np.arange(L, dtype=np.int64)[:, None], np.arange(1, C + 1, dtype=np.int64)[None, :]), np.float64)
        v[:, 1:] = np.broadcast_to(r, (L, C))
    else:
        for y in range(L):
            for n in range(1, C + 1):
                v[y, n] = float(fn(y, n))
    if not np.all(np.isfinite(v)) or (v < 0).any():
        bad = np.argwhere(~np.isfinite(v) | (v < 0))[0]
        raise ValueError("%s: entries must be finite and >= 0 (y %d, n %d: %r)" % (what, bad[0], bad[1], v[bad[0], bad[1]]))
    return v


def _table2_int(values, scale_bits, what):
    """Version 3: round a 2-D table once, entry by entry, as _table_int does (round half to even, np.rint = Python's
    round on a float): Tab2 = rint(v 2^scale_bits) as uint64, row-major. Returns (flat Tab2, max relative error over
    the entries with v > 0). An entry > 0 that rounds to 0, or any entry >= 2^62, is refused."""
    sc = 2.0 ** scale_bits
    K = np.rint(values * sc)
    z = (values > 0) & (K == 0)
    if z.any():
        y, n = np.argwhere(z)[0]
        raise ValueError("%s[%d, %d] = %r rounds to 0 at 2^%d: the reaction would be switched off there (use more bits)"
                         % (what, y, n, values[y, n], scale_bits))
    if (K >= 2.0 ** 62).any():
        y, n = np.argwhere(K >= 2.0 ** 62)[0]
        raise ValueError("%s[%d, %d] = %r is >= 2^62 at 2^%d: fixed-point overflow (use fewer bits)"
                         % (what, y, n, values[y, n], scale_bits))
    pos = values > 0
    eta = float(np.max(np.abs(K[pos] / sc - values[pos]) / values[pos])) if pos.any() else 0.0
    return K.astype(np.uint64).ravel(), eta


def _table_int(values, scale_bits, what):
    """Round a table once: Tab[x] = round(v[x] 2^scale_bits) as uint64. Returns (Tab, max relative error over the
    entries with v > 0). An entry v > 0 that rounds to 0, or any entry >= 2^62, is refused (ValueError)."""
    sc = 2.0 ** scale_bits
    out = np.zeros(values.shape[0], np.uint64)
    eta = 0.0
    for x, v in enumerate(values):
        K = int(round(v * sc))
        if v > 0 and K == 0:
            raise ValueError("%s[%d] = %r rounds to 0 at 2^%d: the reaction would be switched off at that count "
                             "(use more bits or a shorter table)" % (what, x, v, scale_bits))
        if K >= 2 ** 62:
            raise ValueError("%s[%d] = %r is >= 2^62 at 2^%d: fixed-point overflow (use fewer bits)" % (what, x, v, scale_bits))
        out[x] = K
        if v > 0:
            eta = max(eta, abs(K / sc - v) / v)
    return out, eta


class Tables:
    """The model compiled to integer tables at a fixed-point scale of `bits`. C: the engine's cell capacity (needed
    only for a 2-D pool table given as a callable, version 3; ColonyEngine passes it)."""
    def __init__(self, m, bits, C=None):
        m.validate()
        self.m, self.bits = m, int(bits)
        self.C = None if C is None else int(C)
        ci = {s: i for i, s in enumerate(m.cs)}; pi = {s: i for i, s in enumerate(m.ps)}
        S, P = len(m.cs), len(m.ps)
        npr, nf = len(m.pool_rx), len(m.fam)
        self.S, self.P, self.npr, self.nf = S, P, npr, nf
        errs = {}
        self.pr_K = np.zeros(npr, np.uint64); self.pr_in = np.full(npr, -1, np.int64); self.pr_dp = np.zeros((npr, max(P, 0)), np.int64)
        for q, r in enumerate(m.pool_rx):
            K, e = _rate_int(r["k"], bits); self.pr_K[q] = K; errs[r["name"]] = e
            if r["reactant"] is not None:
                self.pr_in[q] = pi[r["reactant"]]
            for s, d in r["delta"].items():
                self.pr_dp[q, pi[s]] = d
        self.fK = np.zeros(nf, np.uint64); self.fpool = np.full(nf, -1, np.int64)
        self.fk = np.zeros(nf, np.int64); self.fa = np.full(nf, -1, np.int64); self.fb = np.full(nf, -1, np.int64)
        self.fdc = np.zeros((nf, S), np.int32); self.fdp = np.zeros((nf, max(P, 0)), np.int64); self.fact = np.zeros(nf, np.int64)
        # version 2: tables (concatenated; a dummy entry keeps every array non-empty for the GPU)
        self.toff = np.zeros(nf, np.int64); self.tlen = np.zeros(nf, np.int64); self.tstrict = np.zeros(nf, np.int64)
        self.fpk = np.zeros(nf, np.int64); self.poff = np.zeros(nf, np.int64); self.plen = np.zeros(nf, np.int64)
        self.pstrict = np.zeros(nf, np.int64)
        self.pcol = np.zeros(nf, np.int64)                 # version 3: columns of a 2-D pool table (0: none)
        tabs, ptabs = [np.zeros(1, np.uint64)], [np.zeros(1, np.uint64)]
        ntab, nptab = 1, 1
        self.table_eta = {}; self.pool_table_eta = {}; self.family_scale = {}
        for f, r in enumerate(m.fam):
            t2 = r.get("pool_table2")
            pb = r["pool_bits"] if (r["pool_table"] is not None or t2 is not None) else 0
            self.family_scale[r["name"]] = bits - pb
            if r["table"] is None:
                K, e = _rate_int(r["k"], bits - pb); self.fK[f] = K; errs[r["name"]] = e
            else:                                          # k folded into the table: K = 1
                T, eta = _table_int(r["k"] * r["table"], bits - pb, "%s table" % r["name"])
                self.fK[f] = 1; errs[r["name"]] = 0.0; self.table_eta[r["name"]] = eta
                self.toff[f] = ntab; self.tlen[f] = T.shape[0]; self.tstrict[f] = 1 if r["table_strict"] else 0
                tabs.append(T); ntab += T.shape[0]
            if r["pool"] is not None:
                self.fpool[f] = pi[r["pool"]]
            if r["pool_table"] is not None:
                G, eta = _table_int(r["pool_table"], pb, "%s pool table" % r["name"])
                self.fpk[f] = 1; self.pool_table_eta[r["name"]] = eta
                self.poff[f] = nptab; self.plen[f] = G.shape[0]; self.pstrict[f] = 1 if r["pool_table_strict"] else 0
                ptabs.append(G); nptab += G.shape[0]
            if t2 is not None:                             # version 3: the 2-D pool table Tab2[y, n], row-major
                v2 = _table2_values(t2, self.C, "%s pool table2" % r["name"])
                G, eta = _table2_int(v2, pb, "%s pool table2" % r["name"])
                self.fpk[f] = 2; self.pool_table_eta[r["name"]] = eta
                self.poff[f] = nptab; self.plen[f] = v2.shape[0]; self.pcol[f] = v2.shape[1]
                self.pstrict[f] = 1 if r["pool_table_strict"] else 0
                ptabs.append(G); nptab += G.shape[0]
            c = r["cell"]
            if r["table"] is not None:
                self.fa[f] = ci[c[0]]
                if len(c) == 1:
                    self.fk[f] = KIND_TAB
                else:
                    self.fk[f] = KIND_TABX; self.fb[f] = ci[c[1]]
            elif len(c) == 0:
                self.fk[f] = 0
            elif len(c) == 1:
                self.fk[f] = 1; self.fa[f] = ci[c[0]]
            elif c[0] == c[1]:
                self.fk[f] = 3; self.fa[f] = ci[c[0]]
            else:
                self.fk[f] = 2; self.fa[f] = ci[c[0]]; self.fb[f] = ci[c[1]]
            for s, d in r["delta"].items():
                self.fdc[f, ci[s]] = d
            for s, d in r["pool_delta"].items():
                self.fdp[f, pi[s]] = d
            self.fact[f] = {None: 0, "remove": 1, "divide": 2}[r["action"]]
        # which non-constant families read a species that family f changes
        nc = [g for g in range(nf) if self.fk[g] != 0]
        self.nc_idx = np.array(nc, np.int64)
        ptr = [0]; idx = []
        for f in range(nf):
            ch = set(np.nonzero(self.fdc[f])[0].tolist())
            for g in nc:
                if self.fa[g] in ch or self.fb[g] in ch:
                    idx.append(g)
            ptr.append(len(idx))
        self.aff_ptr = np.array(ptr, np.int64); self.aff_idx = np.array(idx, np.int64)
        if m.div is not None:
            self.div_s = np.int64(ci[m.div["species"]]); self.div_M = np.int64(m.div["at"])
            self.part = np.array([1 if s in m.div["copy"] else 0 for s in m.cs], np.int64)
        else:
            self.div_s = np.int64(0); self.div_M = np.int64(2 ** 62); self.part = np.zeros(S, np.int64)
        self.tab = np.concatenate(tabs); self.ptab = np.concatenate(ptabs)
        self.has_tables = bool(len(tabs) > 1 or len(ptabs) > 1)
        self.rate_errors = errs
        bad = {k: v for k, v in errs.items() if abs(v) > RATE_TOL}
        bad.update({"%s table" % k: v for k, v in self.table_eta.items() if v > RATE_TOL})
        bad.update({"%s pool table" % k: v for k, v in self.pool_table_eta.items() if v > RATE_TOL})
        if bad:
            warnings.warn("rates rounded by more than %g at 2^%d: %s (use more bits)" % (RATE_TOL, bits, bad),
                          RateRoundingWarning)
        self.invs = np.float32(2.0 ** -bits)

    def features(self):
        """(cell tables, pool tables, strict cell tables, 2-D pool tables): which table code the walker is compiled
        with. A model without a 2-D table gets version 2's (a, b, c, False)."""
        return (bool((self.fk >= KIND_TAB).any()), bool((self.fpk != 0).any()), bool((self.tstrict != 0).any()),
                bool((self.fpk == 2).any()))

    def cell_h(self, f, cell):
        """Host mirror of the kernel's per-cell weight h_f (an int) for one cell's count vector (version 2 kinds too)."""
        k = int(self.fk[f]); a, b = int(self.fa[f]), int(self.fb[f])
        if k == 0:
            return 1
        xa = int(cell[a])
        if k == 1:
            return xa
        if k == 2:
            return xa * int(cell[b])
        if k == 3:
            return xa * (xa - 1) // 2
        v = int(self.tab[self.toff[f] + min(xa, int(self.tlen[f]) - 1)])
        return v * int(cell[b]) if k == KIND_TABX else v

    def pool_factor(self, f, pool, n=None):
        """Host mirror of the kernel's pool factor of family f (an int): 1, the count, the pool table's entry, or
        (version 3) the 2-D table's entry at (y, n), n = the live cell count (required for such a family)."""
        if self.fpool[f] < 0:
            return 1
        y = int(pool[self.fpool[f]])
        if self.fpk[f] == 0:
            return y
        j = max(0, min(y, int(self.plen[f]) - 1))
        if self.fpk[f] == 2:
            if n is None:
                raise ValueError("family %r reads a 2-D pool table: pool_factor needs n (the live cell count)"
                                 % self.m.fam[f]["name"])
            if not 0 <= int(n) < int(self.pcol[f]):
                raise ValueError("n %d outside the 2-D table's columns 0..%d" % (int(n), int(self.pcol[f]) - 1))
            return int(self.ptab[self.poff[f] + j * int(self.pcol[f]) + int(n)])
        return int(self.ptab[self.poff[f] + j])

    def cell_rates(self, cells, pool):
        """Per-cell propensities as the kernel computes them: {(family, cell): K_f * g_f * h_f / 2^bits} (float),
        cells (n, S), pool (P,); a 2-D pool table reads n = len(cells). For grading a model against an exact
        generator row."""
        out = {}
        for f in range(self.nf):
            g = self.pool_factor(f, pool, len(cells))
            for c in range(len(cells)):
                out[(f, c)] = int(self.fK[f]) * g * self.cell_h(f, cells[c]) / 2.0 ** self.bits
        return out

    def args(self):
        return tuple(getattr(self, n) for n in TABLES)


# ============================================================================ the kernel source (one source, two compilers)
def build(jit, popc=None, tables=(True, True, True, True), ijit=None, parts=False, reuse=False):
    """Compile the colony walker with `jit` (numba.njit(...) or cuda.jit(device=True)). popc: the bit count (the GPU may
    pass its native one; the result is the same integer). tables = (cell tables, pool tables, strict cell tables,
    2-D pool tables): the walker is compiled with only the table code the model uses (compile-time constants;
    Tables.features()), and with none of it, version 1's hval / addh / frate (same signatures, table arguments unused).
    A 3-tuple is version 2's (no 2-D tables). Measured 17 Oct (cloud CPU): every table branch in one walker cost a
    table-free chemostat 3.5x, and each feature 10-40 % on its own. parts=True returns a dict of the compiled pieces
    (walk, binom_half, hval, frate, prate) instead of the tuple (walk, binom_half, hval)."""
    if popc is None:
        popc = jit(sk._popc)
    mulhi, mix, nlog = jit(sk._mulhi), jit(sk._mix), jit(sk._nlog)
    if isinstance(tables, bool):
        tables = (tables, tables, tables, tables)
    tables = tuple(tables) + (False,) * (4 - len(tables))
    TBC, TBP, TSC, TB2 = (bool(v) for v in tables)     # cell tables, pool tables, strict cell tables, 2-D pool tables
    TBP = TBP or TB2
    TB = TBC or TBP
    tjit = ijit if (ijit is not None and TB) else jit    # the table path's helpers: inlined at the IR on the CPU
    REUSE = bool(reuse)                                  # version 4 (D): the class choice reads the total pass's rates

    @jit
    def hval1(kind, a, b, X, i, base, f, tab, toff, tlen):
        if kind == 0:
            return U1
        xa = U(X[i, base + a])
        if kind == 1:
            return xa
        if kind == 2:
            return xa * U(X[i, base + b])
        return (xa * (xa - U1)) >> U1                    # x (x - 1) / 2; x = 0 gives 0 * (2^64 - 1) = 0

    @jit
    def addh1(i, g, c, add, X, HS, BS, S, nbk, fk, fa, fb, tab, toff, tlen, tstrict):
        h = hval1(fk[g], fa[g], fb[g], X, i, c * S, g, tab, toff, tlen)
        bi = g * nbk + (c >> BLK)
        if add:
            BS[i, bi] += h
            HS[i, g] += h
        else:
            BS[i, bi] -= h
            HS[i, g] -= h
        return False

    @jit
    def frate1(i, f, n, Y, HS, fK, fpool, fk, fpk, ptab, poff, plen, pstrict, pcol):
        a = fK[f]
        est = F64(a)
        if fpool[f] >= 0:
            y = Y[i, fpool[f]]
            est = est * F64(y)
            a = a * U(y)
        if fk[f] == 0:
            H = U(n)
        else:
            H = HS[i, f]
        est = est * F64(H)
        if est >= PLIM:
            return UZERO, OVERFLOW
        return a * H, I64(0)

    @tjit
    def tval(kind, a, b, X, i, base, f, tab, toff, tlen):
        """Version 2: a cell table (kind 4), times x_b (kind 5); past the end the last entry (TABRANGE if strict: addh)."""
        j = I64(X[i, base + a])
        L = tlen[f]
        if j >= L:
            j = L - 1
        if j < 0:
            j = I64(0)
        v = tab[toff[f] + j]
        if kind == 5:
            v = v * U(X[i, base + b])
        return v

    @tjit
    def hval(kind, a, b, X, i, base, f, tab, toff, tlen):
        if TBC and kind >= 4:
            return tval(kind, a, b, X, i, base, f, tab, toff, tlen)
        return hval1(kind, a, b, X, i, base, f, tab, toff, tlen)

    @tjit
    def addh(i, g, c, add, X, HS, BS, S, nbk, fk, fa, fb, tab, toff, tlen, tstrict):
        """Subtract (add=False) or add cell c's h_g to H_g and its block sum. Returns True when a strict table was
        read past its end (add=True only: the count just reached the table's end)."""
        h = hval(fk[g], fa[g], fb[g], X, i, c * S, g, tab, toff, tlen)
        bi = g * nbk + (c >> BLK)
        if add:
            BS[i, bi] += h
            HS[i, g] += h
            if TSC and fk[g] >= 4 and tstrict[g] != 0 and I64(X[i, c * S + fa[g]]) >= tlen[g]:
                return True
        else:
            BS[i, bi] -= h
            HS[i, g] -= h
        return False

    @jit
    def prate(i, q, Y, pr_K, pr_in):
        """(propensity, ok) of pool reaction q."""
        a = pr_K[q]
        p = pr_in[q]
        if p >= 0:
            y = Y[i, p]
            if F64(a) * F64(y) >= PLIM:
                return UZERO, False
            a = a * U(y)
        return a, True

    @tjit
    def pfac(y, f, ptab, poff, plen, pstrict):
        """Version 2: the pool table's entry for count y (the last past the end; TABRANGE if strict)."""
        code = I64(0)
        j = y
        if j >= plen[f]:
            j = plen[f] - 1
            if pstrict[f] != 0:
                code = TABRANGE
        if j < 0:
            j = I64(0)
        return ptab[poff[f] + j], code

    @tjit
    def pfac2(y, n, f, ptab, poff, plen, pstrict, pcol):
        """Version 3: the 2-D pool table's entry at (y, n), row-major with pcol[f] columns; y as pfac (the last row past
        the end; TABRANGE if strict); n <= C < pcol[f] by construction (a division at n = C is OVERCAP)."""
        code = I64(0)
        j = y
        if j >= plen[f]:
            j = plen[f] - 1
            if pstrict[f] != 0:
                code = TABRANGE
        if j < 0:
            j = I64(0)
        return ptab[poff[f] + j * pcol[f] + n], code

    @tjit
    def frate(i, f, n, Y, HS, fK, fpool, fk, fpk, ptab, poff, plen, pstrict, pcol):
        """(propensity, flag) of family f summed over the live cells; flag 0, OVERFLOW or TABRANGE."""
        a = fK[f]
        est = F64(a)
        code = I64(0)
        if fpool[f] >= 0:
            y = Y[i, fpool[f]]
            if not TBP or fpk[f] == 0:
                g = U(y)
            elif TB2 and fpk[f] == 2:                    # version 3: the 2-D pool table g(y, n)
                g, code = pfac2(y, I64(n), f, ptab, poff, plen, pstrict, pcol)
            else:                                        # version 2: the pool table g(S)
                g, code = pfac(y, f, ptab, poff, plen, pstrict)
            est = est * F64(g)
            a = a * g
        if fk[f] == 0:
            H = U(n)
        else:
            H = HS[i, f]
        est = est * F64(H)
        if TBC and fk[f] >= 4 and F64(H) >= PLIM:                # a table family's H alone (its pool factor may be 0)
            est = PLIM
        if est >= PLIM:
            return UZERO, OVERFLOW
        return a * H, code

    if not TB:
        hval, addh, frate = hval1, addh1, frate1

    @jit
    def binom_half(x, s):
        """Bin(x, 1/2), exactly: the number of one-bits among x fair bits (splitmix64 words). Returns (k, s)."""
        k = I64(0)
        while x >= 64:
            s = s + GAMMA
            k += I64(popc(mix(s)))
            x -= 64
        if x > 0:
            s = s + GAMMA
            k += I64(popc(mix(s) & ((U1 << U(x)) - U1)))
        return k, s

    @jit
    def walk(i, X, Y, HS, BS, n, s, tau, CNT, do_count, C, S, nbk, invs,
             pr_K, pr_in, pr_dp, fK, fpool, fk, fa, fb, fdc, fdp, fact, aff_ptr, aff_idx, nc_idx, div_s, div_M, part,
             tab, toff, tlen, tstrict, fpk, ptab, poff, plen, pstrict, pcol, rt):
        """Advance colony i by tau. Returns (s, events, flag, n). rt: the walker's class-rate scratch (npr + nf
        entries; version 4 D: written by the total pass, read by the class choice - the same integers, one 2-D table
        read per family per event instead of two; unused when built with reuse=False)."""
        t = T(0.0)
        ev = I64(0)
        flag = I64(0)
        npr = pr_K.shape[0]
        nf = fK.shape[0]
        npool = Y.shape[1]
        nnc = nc_idx.shape[0]
        while True:
            # ---- the total over the classes (exact integers)
            tot = UZERO
            for q in range(npr):
                a, ok = prate(i, q, Y, pr_K, pr_in)
                if not ok:
                    flag = OVERFLOW
                if REUSE:
                    rt[q] = a
                tot += a
            for f in range(nf):
                a, code = frate(i, f, n, Y, HS, fK, fpool, fk, fpk, ptab, poff, plen, pstrict, pcol)
                if code != 0:
                    flag = code
                if REUSE:
                    rt[npr + f] = a
                tot += a
                if tot >= LIMIT:
                    flag = OVERFLOW
            if flag != 0 or tot == UZERO:
                break
            s = s + GAMMA
            z1 = mix(s)
            t = t + T(nlog(z1 >> S40) / (F(tot) * invs))
            if t > tau:
                break
            s = s + GAMMA
            r = mulhi(mix(s), tot)
            s = s + GAMMA
            z3 = mix(s)
            # ---- the class
            j = I64(-1)
            for q in range(npr):
                if REUSE:
                    a = rt[q]
                else:
                    a, ok = prate(i, q, Y, pr_K, pr_in)
                if r < a:
                    j = I64(q)
                    break
                r -= a
            if j >= 0:
                for p in range(npool):
                    Y[i, p] += pr_dp[j, p]
                ev += 1
                if do_count:
                    CNT[i, j] += 1
                continue
            for f in range(nf):
                if REUSE:
                    a = rt[npr + f]
                else:
                    a, code = frate(i, f, n, Y, HS, fK, fpool, fk, fpk, ptab, poff, plen, pstrict, pcol)
                if r < a:
                    j = I64(f)
                    break
                r -= a
            if j < 0:
                flag = BADSEL
                break
            f = j
            # ---- the cell
            c = I64(-1)
            if fk[f] == 0:
                c = I64(mulhi(z3, U(n)))
            else:
                r3 = mulhi(z3, HS[i, f])
                nbl = (n + 15) >> BLK
                base = f * nbk
                b = I64(0)
                while b < nbl:
                    v = BS[i, base + b]
                    if r3 < v:
                        break
                    r3 -= v
                    b += 1
                if b < nbl:
                    cc = b << BLK
                    end = cc + 16
                    if end > n:
                        end = n
                    while cc < end:
                        w = hval(fk[f], fa[f], fb[f], X, i, cc * S, f, tab, toff, tlen)
                        if r3 < w:
                            c = cc
                            break
                        r3 -= w
                        cc += 1
            if c < 0 or c >= n:
                flag = BADSEL
                break
            # ---- apply: the families that read a changed species, before and after
            for e in range(aff_ptr[f], aff_ptr[f + 1]):
                addh(i, aff_idx[e], c, False, X, HS, BS, S, nbk, fk, fa, fb, tab, toff, tlen, tstrict)
            for sp in range(S):
                X[i, c * S + sp] += fdc[f, sp]
            for e in range(aff_ptr[f], aff_ptr[f + 1]):
                if addh(i, aff_idx[e], c, True, X, HS, BS, S, nbk, fk, fa, fb, tab, toff, tlen, tstrict):
                    flag = TABRANGE
            for p in range(npool):
                Y[i, p] += fdp[f, p]
            ev += 1
            if do_count:
                CNT[i, npr + f] += 1
            if TSC and flag != 0:                          # version 2: a strict cell table was read past its end
                break
            # ---- the action
            if fact[f] == 1:                               # remove: the last cell moves into slot c
                last = n - 1
                for e in range(nnc):
                    addh(i, nc_idx[e], c, False, X, HS, BS, S, nbk, fk, fa, fb, tab, toff, tlen, tstrict)
                    if c != last:
                        addh(i, nc_idx[e], last, False, X, HS, BS, S, nbk, fk, fa, fb, tab, toff, tlen, tstrict)
                if c != last:
                    for sp in range(S):
                        X[i, c * S + sp] = X[i, last * S + sp]
                for sp in range(S):
                    X[i, last * S + sp] = 0
                n = last
                if c != last:
                    for e in range(nnc):
                        addh(i, nc_idx[e], c, True, X, HS, BS, S, nbk, fk, fa, fb, tab, toff, tlen, tstrict)
            elif fact[f] == 2 and X[i, c * S + div_s] >= div_M:
                if n >= C:
                    flag = OVERCAP
                    break
                for e in range(nnc):
                    addh(i, nc_idx[e], c, False, X, HS, BS, S, nbk, fk, fa, fb, tab, toff, tlen, tstrict)
                for sp in range(S):
                    x = I64(X[i, c * S + sp])
                    if part[sp] == 0:
                        k, s = binom_half(x, s)
                        X[i, c * S + sp] = k
                        X[i, n * S + sp] = x - k
                    else:
                        X[i, n * S + sp] = x
                n += 1
                for e in range(nnc):
                    addh(i, nc_idx[e], c, True, X, HS, BS, S, nbk, fk, fa, fb, tab, toff, tlen, tstrict)
                    addh(i, nc_idx[e], n - 1, True, X, HS, BS, S, nbk, fk, fa, fb, tab, toff, tlen, tstrict)
                if do_count:
                    CNT[i, npr + nf] += 1
        return s, ev, flag, n

    if parts:
        return dict(walk=walk, binom_half=binom_half, hval=hval, frate=frate, prate=prate)
    return walk, binom_half, hval


def _entry_source(gpu, ncls=1):
    """The launch entry. Version 4: the class-rate scratch rt (a per-thread local array of ncls words on the GPU, one
    small array per colony on the CPU) for D, and run()'s XOVERFLOW test done here, on the device (A): after the walk,
    a colony that is not flagged and holds a negative count (a live int32 wrapped; free slots are zero) is flagged
    XOVERFLOW - the same test, the same flag, as version 3's host check after run()."""
    tabs = ", ".join(TABLES)
    head = "w = cuda.grid(1)\n    if w < NC.shape[0]:" if gpu else "for w in nb.prange(NC.shape[0]):"
    alloc = "cuda.local.array(%d, U64T)" % max(1, int(ncls)) if gpu else "np.empty(%d, np.uint64)" % max(1, int(ncls))
    return f'''
def k_walk(X, NC, Y, HS, BS, SS, EV, CNT, tau, do_count, C, S, nbk, invs, {tabs}):
    {head}
        if EV[w] >= 0:
            rt = {alloc}
            s, ev, flag, n = walk(w, X, Y, HS, BS, NC[w], SS[w], tau, CNT, do_count, C, S, nbk, invs, {tabs}, rt)
            SS[w] = s
            NC[w] = n
            if flag < 0:
                EV[w] = flag
            else:
                EV[w] += ev
                for k in range(X.shape[1]):
                    if X[w, k] < 0:
                        EV[w] = XOVF
                        break
'''


_COMPILED = {}


def kernels(gpu, tables=(False, False, False, False), reuse=False, ncls=1):
    """The compiled walker for the device and the model's table features (Tables.features(); a 3-tuple is version
    2's, no 2-D pool tables). Version 4: reuse (D) and the class count ncls (the scratch size) are compile-time."""
    tables = tuple(bool(v) for v in tables)
    tables = tables + (False,) * (4 - len(tables))
    key = ("gpu" if gpu else "cpu", tables, bool(reuse), int(ncls) if reuse else 1)
    if key not in _COMPILED:
        nc = key[3]
        if gpu:
            from ._cuda import cuda
            walk, binom_half, hval = build(cuda.jit(device=True), tables=tables, reuse=reuse)
            ns = {"walk": walk, "cuda": cuda, "U64T": nb.uint64, "XOVF": XOVERFLOW}
            exec(_entry_source(True, nc), ns)
            _COMPILED[key] = cuda.jit(ns["k_walk"])
        else:
            walk, binom_half, hval = build(nb.njit(error_model="numpy"), tables=tables,
                                           ijit=nb.njit(error_model="numpy", inline="always"), reuse=reuse)
            ns = {"walk": walk, "nb": nb, "np": np, "XOVF": XOVERFLOW}
            exec(_entry_source(False, nc), ns)
            _COMPILED[key] = nb.njit(parallel=True, error_model="numpy")(ns["k_walk"])
    return _COMPILED[key]


_RATES = {}


def rates_kernel(tables):
    """Version 3 (checks): the walker's OWN class propensities at each colony's current state, compiled for the CPU
    from the same frate / prate as the walk: k(NC, Y, HS, OUT, CODE, pr_K, pr_in, fK, fpool, fk, fpk, ptab, poff, plen,
    pstrict, pcol) fills OUT (W, classes) uint64 (pool reactions, then families) and CODE (W,) (0, OVERFLOW,
    TABRANGE). ColonyEngine.class_rates is the caller."""
    tables = tuple(bool(v) for v in tables) + (False,) * (4 - len(tables))
    if tables not in _RATES:
        d = build(nb.njit(error_model="numpy"), tables=tables, ijit=nb.njit(error_model="numpy", inline="always"),
                  parts=True)
        prate, frate = d["prate"], d["frate"]

        @nb.njit(error_model="numpy")
        def k_rates(NC, Y, HS, OUT, CODE, pr_K, pr_in, fK, fpool, fk, fpk, ptab, poff, plen, pstrict, pcol):
            npr = pr_K.shape[0]
            for w in range(NC.shape[0]):
                for q in range(npr):
                    a, ok = prate(w, q, Y, pr_K, pr_in)
                    OUT[w, q] = a
                    if not ok:
                        CODE[w] = OVERFLOW
                for f in range(fK.shape[0]):
                    a, code = frate(w, f, NC[w], Y, HS, fK, fpool, fk, fpk, ptab, poff, plen, pstrict, pcol)
                    OUT[w, npr + f] = a
                    if code != 0:
                        CODE[w] = code
        _RATES[tables] = k_rates
    return _RATES[tables]


_BINOM = {}


def binom_half_cpu():
    """The kernel's own Bin(x, 1/2) sampler, compiled for the CPU (for its check)."""
    if "f" not in _BINOM:
        _, bh, _ = build(nb.njit(error_model="numpy"))

        @nb.njit
        def many(xs, s0):
            out = np.empty(xs.shape[0], np.int64)
            s = s0
            for j in range(xs.shape[0]):
                k, s = bh(xs[j], s)
                out[j] = k
            return out, s
        _BINOM["f"] = many
    return _BINOM["f"]


# ============================================================================ the engine (host side)
def choose_bits(max_total_rate, headroom_bits=3, cap=48):
    """The fixed-point scale for colonies whose total rate stays below max_total_rate (events per time unit)."""
    b = int(math.floor(61 - headroom_bits - math.log2(max(max_total_rate, 1.0))))
    return max(16, min(cap, b))


_GATHER = {}
_GATHER_SRC = """
def gather2(src, idx, dst):
    i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    j = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    if i < dst.shape[0] and j < dst.shape[1]:
        dst[i, j] = src[idx[i], j]


def gather1(src, idx, dst):
    i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    if i < dst.shape[0]:
        dst[i] = src[idx[i]]
"""


def _gather_kernels():
    """Device gathers (B / I): dst[r] = src[idx[r]] (rows), one kernel per rank; compiled once per process and dtype
    (call ColonyEngine.warm() before timing them: speed_review's 0.279 s for B was this compilation)."""
    if "k" not in _GATHER:
        from ._cuda import cuda
        ns = {"cuda": cuda}                      # the kernels read a global 'cuda' (the CUDA simulator swaps it)
        exec(_GATHER_SRC, ns)
        gather1, gather2 = cuda.jit(ns["gather1"]), cuda.jit(ns["gather2"])
        _GATHER["k"] = (cuda, gather1, gather2)
    return _GATHER["k"]


STATE = ("X", "NC", "Y", "HS", "BS", "SS", "EV", "CNT")


class ColonyEngine:
    """W colonies of capacity C cells. device "cpu" (numba, walkers in parallel) or "gpu" (CUDA, one thread per colony).

        eng = ColonyEngine(model, C=4096, bits=40, device="cpu")
        st = eng.init(W, cells=(A0, P0, T0) per cell or an (W, n0, S) array, n0=8, pool=[100], seed=1)
        eng.run(st, tau=10.0)        # in place; repeat for snapshots (exact: the process is Markov)

    Options. Every one leaves each colony's
    trajectory unchanged: the same integers, the same draws, walker for walker.
      reuse=True   (D) the class choice reads the class rates of the total pass (a per-thread scratch of npr + nf
                   words) instead of recomputing them (a second 2-D table read per family). Default on.
      resident=True (A) the state stays on the device across run() calls; st's host arrays are stale after run()
                   until eng.pull(st[, keys]) (NC / Y / EV alone: pull(st, ("NC", "Y", "EV"))); eng.push(st) after
                   editing st on the host. The XOVERFLOW test runs on the device in every mode. On the CPU, resident
                   keeps a working copy (the same API, for checks). Default off (version 3's copy-in / copy-out).
      eng.resample(st, parents, ss=None)  (B) the WE gather: every state array of the new colony j is colony
                   parents[j]'s (original order), SS = ss when given (fresh streams); on the device when resident
                   (only parents and ss go up), else numpy take on the host - the same arrays (check W1).
      order="dev"  (I, needs resident) before each launch the colonies are permuted on the device by their last
                   launch's events (descending), so a warp holds colonies of similar rates; a colony's WHOLE state moves
                   (SS, EV, CNT included), so its trajectory is unchanged; pull() returns the original order (the
                   permutation is kept in st["_perm"]). Default off until colony's identity check (2 (d) with I on /
                   off) has passed on the card.
    """
    def __init__(self, model, C, bits=40, device="cpu", tpb=64, resident=False, reuse=True, order=None):
        self.m = model; self.C = int(C); self.device = device; self.tpb = tpb
        self.tab = Tables(model, bits, C=self.C)
        self.S = self.tab.S; self.nbk = (self.C + 15) >> BLK
        self._dtabs = None                                 # version 3: the tables' device copies, made once
        self.ncls = self.tab.npr + self.tab.nf
        self.reuse = bool(reuse)
        self.resident = bool(resident)
        if order not in (None, "dev"):
            raise ValueError("order: None or 'dev'")
        if order is not None and not self.resident:
            raise ValueError("order='dev' (item I) needs resident=True")
        self.order = order
        self.kern = kernels(device == "gpu", self.tab.features(), reuse=self.reuse, ncls=self.ncls)

    def init(self, W, cells, n0, pool, seed):
        S, C = self.S, self.C
        X = np.zeros((W, C * S), np.int32)
        cells = np.asarray(cells)
        if cells.ndim == 1:                                # one cell state for every cell
            cells = np.broadcast_to(cells, (W, n0, S))
        elif cells.ndim == 2:                              # (n0, S): the same colony everywhere
            cells = np.broadcast_to(cells, (W, n0, S))
        X[:, :n0 * S] = cells.reshape(W, n0 * S)
        st = dict(X=X, NC=np.full(W, n0, np.int64), Y=np.tile(np.asarray(pool, np.int64), (W, 1)).reshape(W, self.tab.P),
                  SS=sk.seeds_for(W, seed), EV=np.zeros(W, np.int64), CNT=np.zeros((W, self.ncls + 1), np.int64))
        tb = self.tab
        for f in range(tb.nf):
            if tb.fpk[f] and tb.pstrict[f] and (st["Y"][:, tb.fpool[f]] >= tb.plen[f]).any():
                raise ValueError("family %r: the initial pool count is >= its strict pool table's length %d"
                                 % (tb.m.fam[f]["name"], int(tb.plen[f])))
        self.rebuild(st)
        return st

    # ------------------------------------------------------------------ version 4: where the working state lives
    def _gpu(self):
        return self.device == "gpu"

    def _to_dev(self, a):
        if self._gpu():
            from ._cuda import cuda
            return cuda.to_device(np.ascontiguousarray(a))
        return np.array(a, copy=True)

    def _to_host(self, d):
        return d.copy_to_host() if self._gpu() else np.array(d, copy=True)

    def _gather(self, d, idx_h, idx_d=None):
        """rows idx of a working array (a new array): a device gather on the GPU, numpy take on the CPU."""
        if not self._gpu():
            return np.ascontiguousarray(d[idx_h])
        cuda, gather1, gather2 = _gather_kernels()
        if idx_d is None:
            idx_d = cuda.to_device(np.ascontiguousarray(idx_h, np.int64))
        n = len(idx_h)
        out = cuda.device_array((n,) + tuple(d.shape[1:]), dtype=d.dtype)
        if out.size == 0:                                 # no rows, or a zero-width array (a model with no pool: Y (W, 0)):
            return out                                    # nothing to copy, and CUDA refuses a 0 grid dimension
        if d.ndim == 1:
            gather1[(n + 127) // 128, 128](d, idx_d, out)
        else:
            gather2[((n + 7) // 8, (d.shape[1] + 31) // 32), (8, 32)](d, idx_d, out)
        return out

    def warm(self, st=None):
        """Compile the device gathers for every state dtype (B / I) outside any timed loop."""
        if not self._gpu():
            return
        src = st if st is not None else self.init(1, np.zeros(self.S, np.int64), 0, np.zeros(self.tab.P, np.int64), 1)
        for k in STATE:
            a = self._to_dev(np.asarray(src[k])[:1])
            self._gather(a, np.zeros(1, np.int64))
        from ._cuda import cuda
        cuda.synchronize()

    def push(self, st):
        """Host -> working state (resident): every state array in st's (original) order; the permutation is reset."""
        self._sync(st)
        st["_dev"] = {k: self._to_dev(st[k]) for k in STATE}
        st["_perm"] = None
        st["_evprev"] = None
        st["_fresh"] = set(STATE)
        return st

    def pull(self, st, keys=None):
        """Working state -> st's host arrays (resident), in the original colony order; keys: a subset (NC / Y / EV for
        WE's weights). Non-resident: a no-op."""
        if not self.resident or "_dev" not in st:
            return st
        keys = STATE if keys is None else tuple(keys)
        perm = st.get("_perm")
        for k in keys:
            h = self._to_host(st["_dev"][k])
            if perm is not None:
                out = np.empty_like(h)
                out[perm] = h                              # device row r holds original colony perm[r]
                h = out
            st[k] = h
        st["_fresh"] = set(st.get("_fresh", ())) | set(keys)
        return st

    def _sync(self, st):
        if self.resident and "_dev" in st:
            miss = [k for k in STATE if k not in st.get("_fresh", ())]
            if miss:
                self.pull(st, miss)

    def resample(self, st, parents, ss=None):
        """(B) WE's split / merge: new colony j = colony parents[j] (original order), every state array; SS = ss when
        given. Resident: a gather on the device (only parents / ss go up); else numpy take on the host."""
        parents = np.ascontiguousarray(parents, np.int64)
        if ss is None and len(np.unique(parents)) < len(parents):   # review of 6 Dec 2026
            warnings.warn("ColonyEngine.resample: a parent is copied more than once with ss=None, so its copies share "
                          "the generator state (SS) and stay identical: pass ss= (fresh streams) for a split",
                          RuntimeWarning, stacklevel=2)
        if not self.resident or "_dev" not in st:
            self._sync(st)
            for k in STATE:
                st[k] = np.ascontiguousarray(st[k][parents])
            if ss is not None:
                st["SS"] = np.ascontiguousarray(ss, np.uint64)
            return st
        perm = st.get("_perm")
        idx = parents
        if perm is not None:
            inv = np.empty_like(perm)
            inv[perm] = np.arange(len(perm), dtype=np.int64)
            idx = inv[parents]
        idx_d = None
        if self._gpu():
            from ._cuda import cuda
            idx_d = cuda.to_device(idx)
        d = st["_dev"]
        for k in STATE:
            d[k] = self._gather(d[k], idx, idx_d)
        if ss is not None:
            d["SS"] = self._to_dev(np.asarray(ss, np.uint64))
        ev = st.get("_evprev")
        st["_evprev"] = None if ev is None else ev[idx]
        st["_perm"] = None
        st["_fresh"] = set()
        return st

    def _order(self, st):
        """(I) permute the working state by the last launch's events, descending (stable); flagged colonies last."""
        d = st["_dev"]
        evnow = self._to_host(d["EV"])
        prev = st.get("_evprev")
        if prev is not None and len(prev) == len(evnow):
            dev = np.where((evnow < 0) | (prev < 0), -1, evnow - prev)
            idx = np.argsort(-dev, kind="stable").astype(np.int64)
            if not np.array_equal(idx, np.arange(len(idx))):
                idx_d = None
                if self._gpu():
                    from ._cuda import cuda
                    idx_d = cuda.to_device(idx)
                for k in STATE:
                    d[k] = self._gather(d[k], idx, idx_d)
                perm = st.get("_perm")
                st["_perm"] = idx if perm is None else perm[idx]
                evnow = evnow[idx]
        st["_evprev"] = evnow

    def rebuild(self, st):
        """H_f and the block sums from the cells (host, numpy). Resident: push(st) afterwards."""
        self._sync(st)
        W = st["X"].shape[0]; S, C, nbk = self.S, self.C, self.nbk; tb = self.tab
        Xc = st["X"].reshape(W, C, S).astype(np.uint64)
        HS = np.zeros((W, tb.nf), np.uint64); BS = np.zeros((W, tb.nf * nbk), np.uint64)
        live = (np.arange(C)[None, :] < st["NC"][:, None])
        pad = nbk * 16 - C
        for g in range(tb.nf):
            k = tb.fk[g]
            if k == 0:
                continue
            xa = Xc[:, :, tb.fa[g]]
            if k >= KIND_TAB:                              # version 2: a cell table (x x_b)
                L = int(tb.tlen[g])
                xi = st["X"].reshape(W, C, S)[:, :, tb.fa[g]].astype(np.int64)
                if tb.tstrict[g] and (np.where(live, xi, 0) >= L).any():
                    raise ValueError("family %r: a live cell's count is >= its strict table's length %d"
                                     % (tb.m.fam[g]["name"], L))
                h = tb.tab[tb.toff[g] + np.clip(xi, 0, L - 1)]
                if k == KIND_TABX:
                    h = h * Xc[:, :, tb.fb[g]]
            else:
                h = xa if k == 1 else (xa * Xc[:, :, tb.fb[g]] if k == 2 else (xa * (xa - np.uint64(1))) >> np.uint64(1))
            h = np.where(live, h, np.uint64(0))
            if pad:
                h = np.concatenate([h, np.zeros((W, pad), np.uint64)], axis=1)
            b = h.reshape(W, nbk, 16).sum(axis=2, dtype=np.uint64)
            BS[:, g * nbk:(g + 1) * nbk] = b
            HS[:, g] = b.sum(axis=1, dtype=np.uint64)
        st["HS"], st["BS"] = HS, BS
        return st

    def consistent(self, st):
        """True if the maintained H_f / block sums equal those recomputed from the cells, and every free slot is zero."""
        self._sync(st)
        W = st["X"].shape[0]
        chk = dict(X=st["X"], NC=st["NC"])
        self.rebuild(chk)                                  # chk has no working state: host arrays only
        free_zero = all((st["X"][w, st["NC"][w] * self.S:] == 0).all() for w in range(W))
        return bool((chk["HS"] == st["HS"]).all() and (chk["BS"] == st["BS"]).all() and free_zero)

    def run(self, st, tau, count=True):
        tb = self.tab
        args = (np.float64(tau), np.int64(1 if count else 0), np.int64(self.C), np.int64(self.S), np.int64(self.nbk), tb.invs)
        if self.resident:
            if "_dev" not in st:
                self.push(st)
            if self.order == "dev":
                self._order(st)
            d = st["_dev"]
            dev = [d[k] for k in STATE]
            W = int(d["NC"].shape[0])
            if self._gpu():
                from ._cuda import cuda
                if self._dtabs is None:
                    self._dtabs = tuple(cuda.to_device(a) if isinstance(a, np.ndarray) and a.ndim > 0 else a for a in tb.args())
                self.kern[(W + self.tpb - 1) // self.tpb, self.tpb](*dev, *args, *self._dtabs)
                cuda.synchronize()
            else:
                self.kern(*dev, *args, *tb.args())
            st["_fresh"] = set()
            return st
        hostargs = (st["X"], st["NC"], st["Y"], st["HS"], st["BS"], st["SS"], st["EV"], st["CNT"]) + args + tb.args()
        if self.device == "gpu":
            from ._cuda import cuda
            dev = [cuda.to_device(st[k]) for k in STATE]
            W = st["NC"].shape[0]
            blocks = (W + self.tpb - 1) // self.tpb
            if self._dtabs is None:                        # version 3: copied once per engine (a 2-D table is MBs)
                self._dtabs = tuple(cuda.to_device(a) if isinstance(a, np.ndarray) and a.ndim > 0 else a for a in tb.args())
            self.kern[blocks, self.tpb](*dev, *args, *self._dtabs)
            cuda.synchronize()
            for k, d in zip(STATE, dev):
                st[k] = d.copy_to_host()
        else:
            self.kern(*hostargs)
        neg = (st["X"] < 0).any(axis=1) & (st["EV"] >= 0)       # version 3's host test (the kernel now does it too)
        if neg.any():
            st["EV"][neg] = XOVERFLOW
        return st

    def class_rates(self, st):
        """Version 3 (checks): (OUT, CODE) = the walker's own integer class propensities at each colony's current state
        (pool reactions, then families; rates_kernel), CPU, from the maintained H_f. OUT / 2^bits is the rate."""
        self._sync(st)
        tb = self.tab
        W = st["NC"].shape[0]
        OUT = np.zeros((W, self.ncls), np.uint64); CODE = np.zeros(W, np.int64)
        rates_kernel(tb.features())(st["NC"], st["Y"], st["HS"], OUT, CODE, tb.pr_K, tb.pr_in, tb.fK, tb.fpool, tb.fk,
                                    tb.fpk, tb.ptab, tb.poff, tb.plen, tb.pstrict, tb.pcol)
        return OUT, CODE

    def flags(self, st):
        self._sync(st)
        ev = st["EV"]
        return {FLAGS.get(int(v), str(int(v))): int((ev == v).sum()) for v in np.unique(ev[ev < 0])}

    def cells(self, st, w):
        """(n, S) array of colony w's live cells."""
        self._sync(st)
        return st["X"][w, :st["NC"][w] * self.S].reshape(-1, self.S)

    def bytes_per_walker(self):
        return self.C * self.S * 4 + 8 + self.tab.P * 8 + self.tab.nf * 8 * (1 + self.nbk) + 16 + (self.ncls + 1) * 8
