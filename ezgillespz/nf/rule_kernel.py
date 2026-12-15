"""
Rule-level population kernel (prototype).

State of a walker: the copy number of each species present, and for each reactant pattern of each rule the
number of ways it matches the current mixture (a running sum over the species present). Rates are computed
per rule from those sums; no list of reactions is consulted to get a rate.

An event:
  1. every rule's rate from its pattern sums (a one-pattern rule: k * M; a two-pattern rule: k * (M1 * M2 - D),
     D being the pairs that would lie in one and the same complex), and their running total;
  2. waiting time and choice of rule;
  3. choice of the reacting species: one per pattern, by copy number times number of matches, scanning the
     species present (drawn again if both picks are the same copy of the same species);
  4. the products: looked up in a dictionary keyed by (rule, species, species);
  5. copy numbers changed, and the pattern sums of the species that changed.

Here the dictionary and the match counts are filled in advance from a network BioNetGen generated, which stands
in for a rule engine: the kernel uses them exactly as it would use entries worked out on demand.

Same exact arithmetic as the other kernels: 64-bit fixed-point rates, splitmix64, single-precision waiting time.
The kernel functions compile for the CPU (Numba) and the GPU (Numba CUDA) from one source, which is written out per
variant (see the list above walk_source): how the rule rates are computed, how the species is found, how the sums are
updated, how much state a walker carries and how it is laid out in memory.
"""
import json, math, os, re, time
import numpy as np
import numba as nb
from .._cuda import cuda                           # the stand-in when numba-cuda cannot load
from .. import network as nbm
from ..species_kernel import _mulhi, _mix, _nlog, seeds_for, U, F, T, GAMMA, S40, UZERO, U1, LIMIT, HALF, INV24, OVERFLOW, BADSEL

I64 = np.int64
OVERCAP = -(1 << 42)
MISS = -(1 << 43)                     # a (rule, species, species) combination not in the dictionary: a rule engine would be called here
EMPTY = np.uint64(0xFFFFFFFFFFFFFFFF)
BUDGET = np.uint64(0xFFFFFFFFFFFFFFFE)  # returned as the "missing key" when a walker stopped at its launch's event budget
KEY_SP = 27                           # dictionary keys: rule << KEY_RULE | species << KEY_SP | species (rbe 0.5.0 on: 10 bits of
                                      # rule, 27 of each species; rbe 0.4: 8 and 28)
KEY_RULE = 2 * KEY_SP
NONE = (1 << KEY_SP) - 1              # "no second species" in a dictionary key
FLIMF = np.float32(2.0e18)            # single-precision guard on the total rate (just under 2^61)


# A two-pattern rule's count m1 x m2 reached 2^64 (sweep 29 Nov R2): a count overflow, which a lower fixed-point
# scale cannot clear (flag "count"; the scale overflow stays "overflow"). COUNTOVF is its bit in the kernels' ovf.
COUNTFLAG = -(1 << 44)
COUNTOVF = 2


def flag_of(events):
    m = int(events.min()) if len(events) else 0
    if m >= 0:
        return None
    for name, code in (("count", COUNTFLAG), ("miss", MISS), ("capacity", OVERCAP), ("badsel", BADSEL)):
        if m < code // 2 + code // 4:
            return name
    return "overflow"


# ----------------------------------------------------------------------------- the model, read as rules
def _weight_q(w, r):
    """The smallest q in 1, 2, 3, 4, 6, 12 that makes rule r's reaction weights w whole numbers (sweep 29 Nov R5: a
    bare StopIteration before)."""
    for v in (1, 2, 3, 4, 6, 12):
        if np.allclose(w * v, np.rint(w * v), atol=1e-9):
            return v
    raise ValueError("rule %d: reaction weights %s are not multiples of 1/1, 1/2, 1/3, 1/4, 1/6 or 1/12"
                     % (r, np.unique(w).tolist()))


def _parameters(text):
    env = {}
    for l in text[text.index("begin parameters"):text.index("end parameters")].split("\n")[1:]:
        l = l.split("#")[0].split()
        if len(l) >= 3:
            env[l[1]] = nbm.param_value(" ".join(l[2:]), _lookup(env))     # BioNetGen's grammar, no eval (audit 1 Dec A1)
    return env


def _lookup(env):
    def get(nm):
        try:
            return env[nm]
        except KeyError:
            raise NameError(nm) from None
    return get


class RuleModel:
    """net_text: a BioNetGen network whose groups include one observable per rule reactant pattern.
    rules: list of [rule name as BioNetGen labels its reactions, [observable name per reactant pattern], rate text]."""
    def __init__(self, net_text, rules, name):
        self.name = name
        self.net = m = nbm.NetModel(net_text, name)
        env = _parameters(net_text)
        blk = net_text[net_text.index("begin reactions"):net_text.index("end reactions")].split("\n")[1:]
        labels = [l.split("#")[-1].strip() for l in blk if l.strip()]
        assert len(labels) == m.nr
        k_all = [nbm.param_value(rate, _lookup(env)) for _, _, rate in rules]
        keep = [k for k in range(len(rules)) if k_all[k] > 0]                 # a rule with a zero rate constant never fires
        self.rule_names = [rules[k][0] for k in keep]
        self.k = np.array([k_all[k] for k in keep])
        self.R = R = len(keep)
        rid = {rules[k][0]: i for i, k in enumerate(keep)}
        cols, self.p1, self.p2 = [], np.full(R, -1, np.int32), np.full(R, -1, np.int32)
        for i, k in enumerate(keep):
            pats = rules[k][1]
            if not 1 <= len(pats) <= 2:
                raise ValueError("%s: rule %s has %d reactant patterns; one or two are handled" % (name, rules[k][0], len(pats)))
            for pos, pn in enumerate(pats):
                (self.p1 if pos == 0 else self.p2)[i] = len(cols); cols.append(np.rint(m.groups[pn]).astype(np.int64))
        self.mm = np.array(cols).T.copy()                                    # [species, pattern] number of matches
        self.P = self.mm.shape[1]
        self.rule_of = np.full(m.nr, -1, np.int32); self.c = np.zeros(m.nr)
        for j in range(m.nr):
            if labels[j] in rid:
                self.rule_of[j] = rid[labels[j]]; self.c[j] = m.rates[j] / self.k[rid[labels[j]]]
            elif m.rates[j] != 0.0:
                raise ValueError("%s: reaction %d belongs to no rule" % (name, j + 1))
        # One-pattern rules: each species' number of matches is taken from the network's own multiplicities (for a
        # pattern with a symmetry BioNetGen's rules and observables count differently), scaled to whole numbers.
        self.q = np.ones(R); self.half = np.zeros(R, np.int32)
        self.shift = np.zeros(R, np.int32)                      # per-rule extra fixed-point shift (set_scale)
        for r in range(R):
            if self.p2[r] >= 0:
                continue
            js = np.nonzero(self.rule_of == r)[0]
            q = _weight_q(self.c[js], r)
            col = np.zeros(m.ns)
            for j in js:
                col[m.reactants[j][0]] += self.c[j] * q
            self.mm[:, self.p1[r]] = np.rint(col).astype(np.int64); self.q[r] = q
        self.k_eff = self.k / self.q                                         # rate per counted match
        self._calibrate()
        self._dictionary()
        self.scale_bits = None

    @classmethod
    def load(cls, folder, name):
        rules = json.load(open(os.path.join(folder, name + "_rules.json")))
        return cls(open(os.path.join(folder, name + "_pat.net")).read(), rules, name)

    # ---- the two ways of counting how often each rule can fire
    def rule_counts(self, x):
        x = np.asarray(x, np.int64); M = x @ self.mm; out = np.zeros(self.R)
        for r in range(self.R):
            if self.p2[r] < 0:
                out[r] = M[self.p1[r]] / self.q[r]
            else:
                D = int((x * self.mm[:, self.p1[r]] * self.mm[:, self.p2[r]]).sum())
                out[r] = (int(M[self.p1[r]]) * int(M[self.p2[r]]) - D) / (2.0 if self.half[r] else 1.0)
        return out

    def reaction_counts(self, x):
        m = self.net; x = np.asarray(x, np.int64); out = np.zeros(self.R)
        for j in range(m.nr):
            r = self.rule_of[j]
            if r < 0:
                continue
            a, prev, rep = self.c[j], -1, 0
            for s in m.reactants[j]:
                rep = rep + 1 if s == prev else 0; prev = s
                a *= max(int(x[s]) - rep, 0)
            out[r] += a
        return out

    def _calibrate(self):
        """For each two-pattern rule: does BioNetGen count ordered pairs or unordered ones? Then the rule-level count
        must equal the network's reaction-level count in every test state."""
        m = self.net; rng = np.random.default_rng(1); states = [m.x0.astype(np.int64)]
        for t in range(30):
            x = np.zeros(m.ns, np.int64); idx = rng.choice(m.ns, size=min(m.ns, int(rng.integers(2, 60))), replace=False)
            x[idx] = rng.integers(1, [3, 20, 2000][t % 3], size=len(idx)); states.append(x)
        A = [(self.rule_counts(x), self.reaction_counts(x)) for x in states]
        self.mismatch = []
        for r in range(self.R):
            q = np.array([b[r] / a[r] for a, b in A if a[r] > 0] or [1.0])
            if np.allclose(q, 0.5, rtol=1e-9):
                self.half[r] = 1
            elif not np.allclose(q, 1.0, rtol=1e-9) or any(a[r] == 0 and b[r] > 0 for a, b in A):
                self.mismatch.append(self.rule_names[r])
        if self.mismatch:
            raise ValueError("%s: rule-level counts disagree with the network for %s" % (self.name, ", ".join(self.mismatch[:6])))

    def _dictionary(self):
        """(rule, species, species) -> the reactions it can produce, with whole-number weights. An open-addressing hash table."""
        m = self.net; groups = {}
        for j in np.nonzero(self.rule_of >= 0)[0]:
            rs = m.reactants[j]
            key = (int(self.rule_of[j]), int(rs[0]), int(rs[1]) if len(rs) > 1 else NONE)
            groups.setdefault(key, []).append(int(j))
        if m.ns >= NONE:
            raise ValueError("too many species for the dictionary key")
        size = 1 << max(4, int(math.ceil(math.log2(2 * len(groups) + 1))))
        self.H_key = np.full(size, EMPTY, np.uint64); self.H_e0 = np.zeros(size, np.int32); self.H_tot = np.zeros(size, np.uint32)
        e_cum, e_rx = [], []
        mask = size - 1
        for (r, a, b), js in groups.items():
            w = self.c[js]; q = _weight_q(w, r)
            w = np.rint(w * q).astype(np.int64)
            key = (r << KEY_RULE) | (a << KEY_SP) | b
            h = int(_mix_py(key)) & mask
            while self.H_key[h] != EMPTY:
                h = (h + 1) & mask
            self.H_key[h] = key; self.H_e0[h] = len(e_cum); self.H_tot[h] = int(w.sum())
            e_cum += list(np.cumsum(w)); e_rx += js
        self.e_cum = np.array(e_cum, np.uint32); self.e_rx = np.array(e_rx, np.int32)
        self.n_keys = len(groups)

    def set_scale(self, bits):
        """Fixed point: a rate is stored in units of 2^-bits events per unit time (see rule_constants)."""
        self.K, self.shift, self.L, self.rate_rounding = rule_constants(self.k_eff, bits)
        self.scale_bits = int(bits)

    def static(self):
        """The tables the kernels read. Everything but the rate constants and their limits is built once and kept."""
        if getattr(self, "_fixed", None) is None:
            self._fixed = self._static_fixed()
        f = self._fixed
        return f[:2] + (np.ascontiguousarray(self.K), half_and_shift(f[2], self.shift), np.ascontiguousarray(self.L)) + f[3:] + self.net_change() + (pattern_rules(self.p1, self.p2, self.P),)

    def _static_fixed(self):
        m = self.net
        sig_ptr, sig_pat, sig_m, dg_ptr, dg_rule, dg_w = [0], [], [], [0], [], []
        for s in range(m.ns):
            nz = np.nonzero(self.mm[s])[0]
            sig_pat += list(nz); sig_m += list(self.mm[s, nz]); sig_ptr.append(len(sig_pat))
            for r in range(self.R):
                if self.p2[r] >= 0:
                    w = int(self.mm[s, self.p1[r]]) * int(self.mm[s, self.p2[r]])
                    if w:
                        dg_rule.append(r); dg_w.append(w)
            dg_ptr.append(len(dg_rule))
        if self.mm.max() > 65535:
            raise ValueError("a pattern matches one species more than 65,535 times")
        arr = lambda a, t: np.ascontiguousarray(np.array(a if len(a) else [0], t))
        return (np.ascontiguousarray(self.p1), np.ascontiguousarray(self.p2), np.ascontiguousarray(self.half),
                np.ascontiguousarray(self.mm.astype(np.uint16)), arr(sig_ptr, np.int32), arr(sig_pat, np.int32), arr(sig_m, np.int32),
                arr(dg_ptr, np.int32), arr(dg_rule, np.int32), arr(dg_w, np.int32),
                self.H_key, self.H_e0, self.H_tot, self.e_cum, self.e_rx,
                np.ascontiguousarray(m.sp), np.ascontiguousarray(m.si), np.ascontiguousarray(m.sv))

    def net_change(self):
        """For every reaction, the net change of the pattern sums and of the corrections when it fires: the changes of
        its species added up, with the entries that cancel left out. (A rule engine would store this with the products.)"""
        if getattr(self, "_net", None) is None:
            m = self.net; two = np.nonzero(self.p2 >= 0)[0]
            dgw = self.mm[:, self.p1[two]] * self.mm[:, self.p2[two]] if len(two) else np.zeros((m.ns, 0), np.int64)
            dm_ptr, dm_pat, dm_val, dd_ptr, dd_rule, dd_val = [0], [], [], [0], [], []
            for j in range(m.nr):
                cs = m.si[m.sp[j]:m.sp[j + 1]]; dv = m.sv[m.sp[j]:m.sp[j + 1]].astype(np.int64)
                a = dv @ self.mm[cs]; nz = np.nonzero(a)[0]
                dm_pat += list(nz); dm_val += list(a[nz]); dm_ptr.append(len(dm_pat))
                b = dv @ dgw[cs]; nz = np.nonzero(b)[0]
                dd_rule += list(two[nz]); dd_val += list(b[nz]); dd_ptr.append(len(dd_rule))
            arr = lambda a, t: np.ascontiguousarray(np.array(a if len(a) else [0], t))
            self._net = (arr(dm_ptr, np.int32), arr(dm_pat, np.int32), arr(dm_val, np.int32), arr(dd_ptr, np.int32), arr(dd_rule, np.int32), arr(dd_val, np.int32))
        return self._net


def _mix_py(z):
    z = int(z) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)


# ----------------------------------------------------------------------------- kernels: source written per variant
# Variants (with the same slot order all give identical results from the same seeds; they differ in how the work is done):
#   rules   "table":     every rule's rate is computed in a loop over the rules, reading the rule's pattern numbers, rate
#                        constant and flags from tables and storing the running total per rule in memory;
#           "generated": the same arithmetic written out for this model, pattern numbers and rate constants as literals,
#                        each pattern sum read once, running totals kept in local variables (nothing stored);
#   species "scan":      the species for a pattern is found by walking over every slot;
#           "bitmap":    each walker keeps, for every pattern, a bitmap of the slots whose species match it, and only
#                        those slots are visited;
#           "blocks":    each walker keeps, for every pattern, the weight of every block of 16 slots; the block is found
#                        first, then the slot within it (only with update "species" and state "wide");
#   update  "species":   after an event every pattern sum of every species that changed is rewritten;
#           "net":       the net change of the sums is stored once per reaction (entries that cancel left out) and applied;
#   state   "wide":      per walker a table from every species of the network to its slot, and 64-bit copy numbers;
#           "lean":      per walker a small hash index from species to slot (twice the slot capacity), 32-bit copy numbers:
#                        nothing in a walker's state is as long as the network;
#   layout  "aos":       one row per walker (walker, item);
#           "soa":       one row per item (item, walker), so that walkers side by side on the GPU read side by side in
#                        memory when they read the same item (GPU only);
#           "sums":      only the pattern sums and corrections are stored (item, walker): every walker reads those at the
#                        same positions; slots, hash index and bitmaps stay one row per walker (GPU only);
#           "slots":     the sums and the slots (item, walker); hash index and bitmaps one row per walker (GPU only);
#   stage   5: the full event. 0-4 stop each event earlier and leave the state untouched (for timing the parts):
#           0 clock only (rates computed once), 1 + all rule rates every event, 2 + choice of rule,
#           3 + choice of species, 4 + dictionary lookup.
# The order of the slots is set when a segment starts (engine option `order`): "index" by species number, "count" by copy
# number, largest first. A different order chooses differently from the same random numbers: results then agree in
# distribution, not walker for walker.
# ----------------------------------------------------------------------------- fixed-point rate constants
# A rate is a whole number in units of 2^-bits events per unit time; the scale is capped by the largest total rate
# (below 2^62), so a small rate constant can be badly rounded (BCR's 1e-10 by 16%; fixed-point-rates.md). A rule whose
# constant would be rounded by more than RATE_TOL on the common scale gets its own extra shift s: its constant is kept
# with about RATE_PREC significant bits, K = round(k x 2^(bits + s)), and the kernel forms count x K exactly in 128 bits
# and shifts it down by s once (krate below). Its rate is then rounded once, by at most half a unit of the common
# scale: relative to the rule's current rate, not to its constant. Rules that do not need it keep the plain product.
# RK_RATE_TOL=off (or inf) turns it off: every rule as before.
_tol = os.environ.get("RK_RATE_TOL", "1e-6").strip().lower()
RATE_TOL = float("inf") if _tol in ("off", "inf", "none") else float(_tol)
RATE_PREC = 40


def rule_constants(k_eff, bits, tol=None):
    """(K, shift, L, rounding) for rate constants k_eff on the scale 2^bits. shift[r] = 0 for the rules that do not
    need one. L[r]: the largest count for which the rule's rate (count x K >> shift, rounded) stays below 2^62.
    rounding: the largest relative rounding of a constant (per rule, |K / 2^(bits + shift) / k - 1|)."""
    tol = RATE_TOL if tol is None else tol
    k_eff = np.asarray(k_eff, float)
    K0 = np.rint(k_eff * 2.0 ** bits)                     # the plain constants, exactly as before
    R = len(k_eff)
    K = np.zeros(R, np.uint64); S = np.zeros(R, np.int32); L = np.zeros(R, np.uint64)
    worst = 0.0
    for r in range(R):
        x = float(k_eff[r]) * 2.0 ** bits
        s = 0
        if math.isfinite(tol) and (K0[r] < 1 or 0.5 / max(x, 1e-300) > tol):
            s = min(63, max(1, RATE_PREC - int(math.floor(math.log2(x)))))
        Ki = int(K0[r]) if s == 0 else int(round(x * 2.0 ** s))
        if Ki < 1:
            raise ValueError("fixed-point scale 2^%d cannot hold the smallest rate constant" % bits)
        if Ki >= 1 << 64:
            raise ValueError("fixed-point scale 2^%d: a rate constant does not fit 64 bits" % bits)
        K[r] = Ki; S[r] = s
        L[r] = min((((1 << 62) - 1) << s) // Ki, (1 << 64) - 1)
        worst = max(worst, abs(Ki / 2.0 ** (bits + s) / float(k_eff[r]) - 1.0))
    return K, S, L, worst


def half_and_shift(half, shift):
    """The kernels' per-rule flag array: bit 0 = halve the count (symmetric two-pattern rules), bits 1-6 = the rule's
    extra shift (rule_constants)."""
    return np.ascontiguousarray((np.asarray(half, np.int32) & 1) | (np.asarray(shift, np.int32) << 1))


# The rate of a rule in common units (written into every generated module, CPU and GPU): count x K, or, for a rule
# with an extra shift sh, round(count x K / 2^sh) from the exact 128-bit product, never 0 for a nonzero count.
KRATE_SRC = """
def krate(a, k, sh):
    if sh == 0:
        return a * k
    lo = a * k
    hi = mulhi(a, k)
    h = U1 << U(sh - 1)
    lo2 = lo + h
    if lo2 < lo:
        hi = hi + U1
    out = (hi << U(64 - sh)) | (lo2 >> U(sh))
    if out == UZERO and a != UZERO:
        out = U1
    return out
"""


# The engines' defaults are the variants that measured fastest (results_rule_gpu.txt, results_rule_gpu2.txt): generated
# rates, net update, lean state, slots by copy number; on the GPU the layout is chosen from the slot capacity ("auto").
# Whether the bitmap helps depends on the model: pick_engine() times both and returns the faster.
# The kernel as first ported is rules "table", species "scan", update "species", state "wide", order "index", layout "aos".
STATIC_NAMES = ("r_p1, r_p2, r_K, r_half, r_L, mm, sig_ptr, sig_pat, sig_m, dg_ptr, dg_rule, dg_w, "
                "H_key, H_e0, H_tot, e_cum, e_rx, sp, si, sv, dm_ptr, dm_pat, dm_val, dd_ptr, dd_rule, dd_val, p_rule")
INCR_BLOCK = 16                                      # rules per block in the incremental rate table
PC_CHUNK = 32                                        # indexed core: entries of a pattern's core list per chunk sum


def cum_columns(rules, R):
    """Columns of the per-walker array CUM: running totals per rule ("table"), rule rates and block sums ("incr")."""
    return R if rules == "table" else R + (R + INCR_BLOCK - 1) // INCR_BLOCK if rules == "incr" else 0


def pattern_rules(p1, p2, P):
    """The rule each pattern column belongs to (every column belongs to exactly one rule)."""
    out = np.full(max(int(P), 1), -1, np.int32)
    for r in range(len(p1)):
        out[p1[r]] = r
        if p2[r] >= 0:
            out[p2[r]] = r
    return out
HOME = "I64((U(%s) * GAMMA) >> U(ISHIFT))"          # where a species sits in the hash index, before probing
_ind = lambda lines, k: [" " * k + l for l in lines]


def _popc(v):
    v = v - ((v >> U(1)) & U(0x5555555555555555))
    v = (v & U(0x3333333333333333)) + ((v >> U(2)) & U(0x3333333333333333))
    v = (v + (v >> U(4))) & U(0x0F0F0F0F0F0F0F0F)
    return (v * U(0x0101010101010101)) >> U(56)


def _rates_lines(rm, rules):
    """Every rule's rate and the running total. Overflow guard in whole numbers: a rule's count must not exceed its
    limit (so count x constant stays below 2^62) and the running total must never decrease (no wrap-around)."""
    if rules == "incr":                                     # rule rates kept up to date by the update: the total from the block sums
        return ["tot = UZERO", "for b in range(NB):", "    c = tot + CUM[U(i), U(R + b)]", "    ovf |= int(c < tot)", "    tot = c"]
    if rules == "table":
        return ["tot = UZERO", "ovf = 0", "for r in range(R):",
                "    a = U(M[U(i), U(r_p1[U(r)])])", "    p2 = I64(r_p2[U(r)])", "    if p2 >= 0:",
                "        m2 = U(M[U(i), U(p2)])", "        ovf |= COUNTOVF * int(mulhi(a, m2) != UZERO)",
                "        a = a * m2 - U(D[U(i), U(r)])", "        if (r_half[U(r)] & 1) != 0:", "            a = a >> U1",
                "    c = tot + krate(a, r_K[U(r)], I64(r_half[U(r)]) >> 1)", "    ovf |= int(a > r_L[U(r)]) | int(c < tot)", "    tot = c", "    CUM[U(i), U(r)] = tot"]
    L = ["m%d = U(M[U(i), U(%d)])" % (p, p) for p in range(rm.P)] + ["ovf = 0"]
    for r in range(rm.R):
        if rm.p2[r] < 0:
            L.append("a = m%d" % rm.p1[r])
        else:
            L.append("ovf |= COUNTOVF * int(mulhi(m%d, m%d) != UZERO)" % (rm.p1[r], rm.p2[r]))   # m1 m2 >= 2^64 (sweep R2)
            L.append("a = m%d * m%d - U(D[U(i), U(%d)])" % (rm.p1[r], rm.p2[r], r))
            if rm.half[r]:
                L.append("a = a >> U1")
        sh = int(getattr(rm, "shift", np.zeros(rm.R, np.int32))[r])
        L.append("c%d = %s%s" % (r, "" if r == 0 else "c%d + " % (r - 1), ("a * K%d" % r) if sh == 0 else ("krate(a, K%d, %d)" % (r, sh))))
        L.append("ovf |= int(a > L%d)%s" % (r, "" if r == 0 else " | int(c%d < c%d)" % (r, r - 1)))
    L.append("tot = c%d" % (rm.R - 1))
    return L


def _pick_lines(species, var, pat):
    """Lines choosing the slot `var` for pattern `pat` (weight: copy number times matches), or setting bad = 1."""
    if species == "scan":
        return ["s = s + GAMMA", "w = mulhi(mix(s), U(M[U(i), U(%s)]))" % pat, "%s = 0" % var, "while %s < n:" % var,
                "    v = U(XC[U(i), U(%s)]) * U(mm[U(SID[U(i), U(%s)]), U(%s)])" % (var, var, pat),
                "    if w < v:", "        break", "    w -= v", "    %s += 1" % var,
                "if %s >= n:" % var, "    bad = 1", "    break"]
    if species == "blocks":
        return ["s = s + GAMMA", "w = mulhi(mix(s), U(M[U(i), U(%s)]))" % pat, "b = 0",
                "while b < W - 1:",                         # the last block needs no test
                "    v = BM[U(i), U(%s * W + b)]" % pat, "    if w < v:", "        break", "    w -= v", "    b += 1",
                "%s = b << 4" % var, "end = min(%s + 16, n)" % var,
                "while %s < end:" % var,
                "    v = U(XC[U(i), U(%s)]) * U(mm[U(SID[U(i), U(%s)]), U(%s)])" % (var, var, pat),
                "    if w < v:", "        break", "    w -= v", "    %s += 1" % var,
                "if %s >= end:" % var, "    bad = 1", "    break"]
    return ["s = s + GAMMA", "w = mulhi(mix(s), U(M[U(i), U(%s)]))" % pat, "%s = -1" % var, "wd = 0",
            "while wd < W and %s < 0:" % var,
            "    bits = BM[U(i), U(%s * W + wd)]" % pat,
            "    while bits != UZERO:",
            "        lb = bits & (~bits + U1)",
            "        sl0 = (wd << 6) + I64(popc(lb - U1))",
            "        v = U(XC[U(i), U(sl0)]) * U(mm[U(SID[U(i), U(sl0)]), U(%s)])" % pat,
            "        if w < v:", "            %s = sl0" % var, "            break", "        w -= v", "        bits ^= lb",
            "    wd += 1",
            "if %s < 0:" % var, "    bad = 1", "    break"]


def _core_pick_lines(sl, ci, sp_, x_, pat):
    """Dense core (core=True): the species for pattern pat, from the shared list of core species matching it (their
    copy numbers in BM at fixed positions), then the walker's own slots (the tail). Sets ci (core species, or -1), sl
    (tail slot, or -1), sp_ (species id) and x_ (its copy number), or bad = 1."""
    return ["s = s + GAMMA", "w = mulhi(mix(s), U(M[U(i), U(%s)]))" % pat, "%s = I64(-1)" % ci,
            "e = I64(pc_ptr[U(%s)])" % pat, "e1 = I64(pc_ptr[U(%s + 1)])" % pat,
            "while e < e1:", "    v = U(BM[U(i), U(pc_c[U(e)])]) * U(pc_m[U(e)])", "    if w < v:", "        %s = I64(pc_c[U(e)])" % ci, "        break",
            "    w -= v", "    e += 1",
            "%s = I64(-1)" % sl, "if %s < 0:" % ci, "    %s = I64(0)" % sl, "    while %s < n:" % sl,
            "        v = U(XC[U(i), U(%s)]) * U(mm[U(SID[U(i), U(%s)]), U(%s)])" % (sl, sl, pat),
            "        if w < v:", "            break", "        w -= v", "        %s += 1" % sl,
            "    if %s >= n:" % sl, "        bad = 1", "        break",
            "    %s = I64(SID[U(i), U(%s)])" % (sp_, sl), "    %s = U(XC[U(i), U(%s)])" % (x_, sl),
            "else:", "    %s = %s" % (sp_, ci), "    %s = U(BM[U(i), U(%s)])" % (x_, ci)]


def _icore_pick_lines(sl, ci, sp_, x_, pat):
    """Indexed core (core=2): as _core_pick_lines, but the walker's chunk sums CS (one per PC_CHUNK consecutive entries
    of each pattern's core list) are scanned first, then the entries of the chunk the draw falls in. Running totals
    are the same as the plain scan's, so the same species (core or tail) is chosen."""
    return ["s = s + GAMMA", "w = mulhi(mix(s), U(M[U(i), U(%s)]))" % pat, "%s = I64(-1)" % ci,
            "kp = I64(pk_ptr[U(%s)])" % pat, "kq = kp", "k1 = I64(pk_ptr[U(%s + 1)])" % pat,
            "while kq < k1:", "    v = CS[U(i), U(kq)]", "    if w < v:", "        break", "    w -= v", "    kq += 1",
            "if kq < k1:",
            "    e = I64(pc_ptr[U(%s)]) + (kq - kp) * PCK" % pat, "    e1 = I64(pc_ptr[U(%s + 1)])" % pat, "    if e1 > e + PCK:", "        e1 = e + PCK",
            "    while e < e1:", "        v = U(BM[U(i), U(pc_c[U(e)])]) * U(pc_m[U(e)])", "        if w < v:", "            %s = I64(pc_c[U(e)])" % ci, "            break",
            "        w -= v", "        e += 1",
            "    if %s < 0:" % ci, "        bad = 1", "        break",
            "%s = I64(-1)" % sl, "if %s < 0:" % ci, "    %s = I64(0)" % sl, "    while %s < n:" % sl,
            "        v = U(XC[U(i), U(%s)]) * U(mm[U(SID[U(i), U(%s)]), U(%s)])" % (sl, sl, pat),
            "        if w < v:", "            break", "        w -= v", "        %s += 1" % sl,
            "    if %s >= n:" % sl, "        bad = 1", "        break",
            "    %s = I64(SID[U(i), U(%s)])" % (sp_, sl), "    %s = U(XC[U(i), U(%s)])" % (x_, sl),
            "else:", "    %s = %s" % (sp_, ci), "    %s = U(BM[U(i), U(%s)])" % (x_, ci)]


def _setbit(sp_, slot):
    return ["for e2 in range(sig_ptr[U(%s)], sig_ptr[U(%s + 1)]):" % (sp_, sp_),
            "    BM[U(i), U(I64(sig_pat[U(e2)]) * W + (%s >> 6))] |= (U1 << U(%s & 63))" % (slot, slot)]


def _clrbit(sp_, slot):
    return ["for e2 in range(sig_ptr[U(%s)], sig_ptr[U(%s + 1)]):" % (sp_, sp_),
            "    BM[U(i), U(I64(sig_pat[U(e2)]) * W + (%s >> 6))] &= ~(U1 << U(%s & 63))" % (slot, slot)]


def _update_first(species):
    """Copy numbers, slots and sums after reaction j: the first version (update "species", state "wide"; all species choices)."""
    bm = species == "bitmap"
    blk = species == "blocks"
    up = ["full = 0", "for p in range(sp[U(j)], sp[U(j + 1)]):", "    c = I64(si[U(p)])", "    dv = I64(sv[U(p)])",
          "    sl = I64(SLOT[U(i), U(c)])", "    if sl == 0:", "        if n >= C:", "            full = 1", "            break",
          "        SID[U(i), U(n)] = c", "        XC[U(i), U(n)] = dv"]
    up += _ind(_setbit("c", "n"), 8) if bm else []
    up += ["        q = n", "        n += 1", "        SLOT[U(i), U(c)] = n", "    else:", "        x = I64(XC[U(i), U(sl - 1)]) + dv",
           "        XC[U(i), U(sl - 1)] = x", "        q = sl - 1", "        if x == 0:", "            last = n - 1"]
    up += _ind(_clrbit("c", "q"), 12) if bm else []
    up += ["            if q != last:", "                cl = I64(SID[U(i), U(last)])", "                SID[U(i), U(q)] = cl",
           "                XC[U(i), U(q)] = XC[U(i), U(last)]", "                SLOT[U(i), U(cl)] = sl"]
    up += _ind(_clrbit("cl", "last") + _setbit("cl", "q"), 16) if bm else []
    up += _ind(["xl = U(XC[U(i), U(q)])",                 # the moved species' weight goes from the last slot's block to this one
                "for e2 in range(sig_ptr[U(cl)], sig_ptr[U(cl + 1)]):",
                "    wv = xl * U(sig_m[U(e2)])",
                "    BM[U(i), U(I64(sig_pat[U(e2)]) * W + (last >> 4))] -= wv",
                "    BM[U(i), U(I64(sig_pat[U(e2)]) * W + (q >> 4))] += wv"], 16) if blk else []
    up += ["            SLOT[U(i), U(c)] = 0", "            n = last",
           "    for e2 in range(sig_ptr[U(c)], sig_ptr[U(c + 1)]):", "        M[U(i), U(sig_pat[U(e2)])] += dv * I64(sig_m[U(e2)])"]
    up += ["        BM[U(i), U(I64(sig_pat[U(e2)]) * W + (q >> 4))] += U(dv * I64(sig_m[U(e2)]))"] if blk else []
    up += ["    for e2 in range(dg_ptr[U(c)], dg_ptr[U(c + 1)]):", "        D[U(i), U(dg_rule[U(e2)])] += dv * I64(dg_w[U(e2)])",
           "if full == 1:", "    ev = OVERCAP", "    break", "if (do_count & 1) != 0:", "    CNT[U(i), U(j)] += 1"]
    return up


def _update_lines(species, update, state, core=False):
    """Copy numbers, slots and sums after reaction j. Slots are handled as in the first version (a new species takes the
    next slot; when one runs out the last slot moves into its place), so the slot order, and with it every choice, is the same."""
    if update == "species" and state == "wide":
        return _update_first(species)
    if species == "blocks":
        raise ValueError('species "blocks" is available only with update "species" and state "wide"')
    bm = species == "bitmap"
    wide = state == "wide"
    L = ["full = 0", "for p in range(sp[U(j)], sp[U(j + 1)]):", "    c = I64(si[U(p)])", "    dv = I64(sv[U(p)])"]
    if core:                                                # a core species (id below W): its copy number, in place
        L += ["    if c < W:", "        BM[U(i), U(c)] = U(I64(BM[U(i), U(c)]) + dv)"]
        if core == 2:                                       # indexed core: the chunk sums of the core lists it is in
            L += ["        for e2 in range(cs_ptr[U(c)], cs_ptr[U(c + 1)]):",
                  "            CS[U(i), U(cs_k[U(e2)])] = U(I64(CS[U(i), U(cs_k[U(e2)])]) + dv * I64(cs_m[U(e2)]))"]
        L += ["        continue"]
    if wide:
        L += ["    sl = I64(SLOT[U(i), U(c)]) - 1"]
    else:                                                   # look the species up in the walker's hash index
        L += ["    ih = " + HOME % "c", "    sl = -1", "    while True:", "        hv = I64(SLOT[U(i), U(ih)])", "        if hv == 0:", "            break",
              "        if I64(SID[U(i), U(hv - 1)]) == c:", "            sl = hv - 1", "            break", "        ih = (ih + 1) & IMASK"]
    L += ["    if sl < 0:", "        if n >= C:", "            full = 1", "            break", "        SID[U(i), U(n)] = c", "        XC[U(i), U(n)] = dv"]
    L += _ind(_setbit("c", "n"), 8) if bm else []
    L += ["        SLOT[U(i), U(%s)] = n + 1" % ("c" if wide else "ih"), "        n += 1", "    else:", "        x = I64(XC[U(i), U(sl)]) + dv"]
    if not wide:                                            # lean copy numbers are uint32: past 2^32 - 1 the slot wrapped
        L += ["        if x > 4294967295:", "            full = 2", "            break"]   # (sweep 1 Dec L3): flag "count"
    L += ["        XC[U(i), U(sl)] = x", "        if x == 0:", "            last = n - 1"]
    L += _ind(_clrbit("c", "sl"), 12) if bm else []
    L += ["            if sl != last:", "                cl = I64(SID[U(i), U(last)])", "                SID[U(i), U(sl)] = cl",
          "                XC[U(i), U(sl)] = XC[U(i), U(last)]"]
    if wide:
        L += ["                SLOT[U(i), U(cl)] = sl + 1"]
    else:                                                   # the moved species' index entry now names its new slot
        L += ["                ih2 = " + HOME % "cl", "                while I64(SLOT[U(i), U(ih2)]) != last + 1:", "                    ih2 = (ih2 + 1) & IMASK",
              "                SLOT[U(i), U(ih2)] = sl + 1"]
    L += _ind(_clrbit("cl", "last") + _setbit("cl", "sl"), 16) if bm else []
    if wide:
        L += ["            SLOT[U(i), U(c)] = 0"]
    else:                                                   # remove the entry at ih and close the gap (later entries move back if they may)
        L += ["            ig = ih", "            while True:", "                ig = (ig + 1) & IMASK", "                hv = I64(SLOT[U(i), U(ig)])",
              "                if hv == 0:", "                    break", "                kk = " + HOME % "I64(SID[U(i), U(hv - 1)])",
              "                if ((ig - kk) & IMASK) >= ((ig - ih) & IMASK):", "                    SLOT[U(i), U(ih)] = hv", "                    ih = ig",
              "            SLOT[U(i), U(ih)] = 0"]
    L += ["            n = last"]
    if update == "species":
        L += ["    for e2 in range(sig_ptr[U(c)], sig_ptr[U(c + 1)]):", "        M[U(i), U(sig_pat[U(e2)])] += dv * I64(sig_m[U(e2)])",
              "    for e2 in range(dg_ptr[U(c)], dg_ptr[U(c + 1)]):", "        D[U(i), U(dg_rule[U(e2)])] += dv * I64(dg_w[U(e2)])"]
    L += ["if full == 2:", "    ev = COUNTFLAG", "    break", "if full == 1:", "    ev = OVERCAP", "    break"]
    if update == "net":
        L += ["for e2 in range(dm_ptr[U(j)], dm_ptr[U(j + 1)]):", "    M[U(i), U(dm_pat[U(e2)])] += I64(dm_val[U(e2)])",
              "for e2 in range(dd_ptr[U(j)], dd_ptr[U(j + 1)]):", "    D[U(i), U(dd_rule[U(e2)])] += I64(dd_val[U(e2)])"]
    L += ["if (do_count & 1) != 0:", "    CNT[U(i), U(j)] += 1"]
    return L


# Which per-walker arrays are stored transposed, (item, walker) instead of (walker, item), under each layout.
AUTO_SOA_SLOTS = 160
LAYOUTS = {"aos": (), "soa": ("SID", "XC", "SLOT", "M", "D", "CUM", "BM"),
           "sums": ("M", "D", "CUM"),                       # only what every walker reads at the same position: the sums
           "slots": ("M", "D", "CUM", "SID", "XC")}         # the sums and the slots; the hash index and the bitmaps stay per walker


def _transpose(src, names):
    """NAME[U(i), item] -> NAME[item, U(i)] for the arrays named."""
    if not names:
        return src
    pat = re.compile(r"(?<![A-Za-z0-9_])(%s)\[U\(i\), " % "|".join(names))
    out, pos = [], 0
    while True:
        mt = pat.search(src, pos)
        if mt is None:
            out.append(src[pos:]); break
        out.append(src[pos:mt.start()])
        k, depth = mt.end(), 1
        while depth:
            depth += (src[k] == "[") - (src[k] == "]"); k += 1
        out.append("%s[%s, U(i)]" % (mt.group(1), _transpose(src[mt.end():k - 1], names)))
        pos = k
    return "".join(out)


DYNAMIC_MAP = True        # the species map's size read from SLOT at run time (one compiled kernel for every slot count)


def _dynamic_map(src, axis):
    """Every function of src that uses the species map's size (HCAP, IMASK, ISHIFT) reads it from SLOT's shape on entry
    instead of having it written in: the same arithmetic, so the same results, and the source no longer depends on the
    slot count."""
    chunks, cur = [], []
    for line in src.split("\n"):
        if line.startswith("def ") and cur:
            chunks.append(cur); cur = []
        cur.append(line)
    chunks.append(cur)
    out = []
    for ch in chunks:
        txt = "\n".join(ch)
        if ch and ch[0].startswith("def ") and any(t in txt for t in ("HCAP", "IMASK", "ISHIFT")):
            end = next(k for k, l in enumerate(ch) if l.rstrip().endswith("):"))
            pro = ["    hcap_ = I64(SLOT.shape[%d])" % axis, "    imask_ = hcap_ - 1", "    ishift_ = I64(64) - I64(popc(U(imask_)))"]
            ch = ch[:end + 1] + pro + ch[end + 1:]
            txt = "\n".join(ch).replace("ISHIFT", "ishift_").replace("IMASK", "imask_").replace("HCAP", "hcap_")
        out.append(txt)
    return "\n".join(out)


def _finish(src, hc, layout):
    if hc:
        if DYNAMIC_MAP:
            src = _dynamic_map(src, 0 if "SLOT" in LAYOUTS[layout] else 1)
        else:
            bits = hc.bit_length() - 1
            src = src.replace("ISHIFT", str(64 - bits)).replace("IMASK", str(hc - 1)).replace("HCAP", str(hc))
    return _transpose(src, LAYOUTS[layout])


def _fn_of(rm, rules, layout="aos"):
    """The model's functional rate laws (fn_kernel.FnLaws), if any; they need rules "incr" and one row per walker."""
    fn = getattr(rm, "fn", None)
    if fn is None:
        return None
    if rules != "incr" or layout != "aos":
        raise ValueError('functional rate laws: rules "incr" and layout "aos" only')
    return fn


def walk_source(rm, rules="table", species="scan", stage=5, update="species", state="wide", hc=0, layout="aos", resume=False, core=False):
    """resume=True: a dictionary miss leaves the walker exactly as it was before the event (copy numbers, time, random
    state) and returns the missing key and the time used before the event, so that the walker repeats the same event
    once the entry is filled. The walker then also returns (key, time used); otherwise as before."""
    fn = _fn_of(rm, rules, layout) is not None
    L = ["def walk(i, SID, XC, SLOT, M, D, CUM, BM, s, n, tau, CNT, do_count, C, R, W, invs, hmask,",
         "         r_p1, r_p2, r_K, r_half, r_L, mm, sig_ptr, sig_pat, sig_m, dg_ptr, dg_rule, dg_w,",
         "         H_key, H_e0, H_tot, e_cum, e_rx, sp, si, sv, dm_ptr, dm_pat, dm_val, dd_ptr, dd_rule, dd_val, p_rule):",
         "    t = T(0.0)", "    ev = 0", "    mx = UZERO", "    chk = UZERO"]
    if resume:                                              # do_count >> 1: events per launch (0: no limit); bit 0: count firings
        L += ["    kmiss = UZERO", "    tmiss = T(-1.0)", "    eb = do_count >> 1"]
    if rules == "incr":
        if update != "net":
            raise ValueError('rules "incr" needs update "net" (the net change lists name the patterns an event changes)')
        L += _ind(_incr_init_lines(fn), 4)
    rates = _rates_lines(rm, rules)
    if stage == 0:
        L += _ind(rates, 4)
    L.append("    while True:")
    if resume:
        L += ["        s0 = s", "        t0 = t"]
    if stage >= 1:
        L += _ind(rates, 8)
    L += _ind(["if ovf >= COUNTOVF:", "    ev = COUNTFLAG", "    break",
               "if ovf != 0 or tot >= LIMIT:", "    ev = OVERFLOW", "    break", "if tot == UZERO:", "    break",
               "if tot > mx:", "    mx = tot", "s = s + GAMMA", "z1 = mix(s)",
               "t = t + T(nlog(z1 >> S40) / (F(tot) * invs))", "if t > tau:", "    break"], 8)
    if stage >= 2:                                          # ---- the rule
        L += _ind(["s = s + GAMMA", "rr = mulhi(mix(s), tot)", "r = 0"], 8)
        if rules == "table":
            L += _ind(["while r < R - 1 and rr >= CUM[U(i), U(r)]:", "    r += 1"], 8)
        elif rules == "incr":                               # block first, then the rule in it: the same rule as a scan of running totals
            L += _ind(["b = 0", "while b < NB - 1:", "    v = CUM[U(i), U(R + b)]", "    if rr < v:", "        break", "    rr -= v", "    b += 1",
                       "r = b * BLK", "rl = r + BLK - 1", "if rl > R - 1:", "    rl = R - 1",
                       "while r < rl:", "    v = CUM[U(i), U(r)]", "    if rr < v:", "        break", "    rr -= v", "    r += 1"], 8)
        else:
            L += _ind(["r += int(rr >= c%d)" % q for q in range(rm.R - 1)], 8)
        L += _ind(["p1 = I64(r_p1[U(r)])", "p2 = I64(r_p2[U(r)])"], 8)
        if stage == 2:
            L.append("        chk += U(r)")
    if stage >= 3 and core:                                 # ---- the species, dense core then tail (see _core_pick_lines)
        if species != "scan" or state != "lean":
            raise ValueError("core: species scan and state lean only")
        L += _ind(["a_sl = I64(-1)", "b_sl = I64(-1)", "a_ci = I64(-1)", "b_ci = I64(-1)", "a_sp = I64(-1)", "b_sp = I64(-1)",
                   "a_x = UZERO", "b_x = UZERO", "bad = 0", "while True:"], 8)
        cpl = _icore_pick_lines if core == 2 else _core_pick_lines
        L += _ind(cpl("a_sl", "a_ci", "a_sp", "a_x", "p1"), 12)
        L += _ind(["if p2 < 0:", "    break"], 12)
        L += _ind(cpl("b_sl", "b_ci", "b_sp", "b_x", "p2"), 12)
        L += _ind(["if a_sp != b_sp:", "    break",
                   "s = s + GAMMA", "if mulhi(mix(s), a_x) != UZERO:", "    break"], 12)
        L += _ind(["if bad == 1:", "    ev = BADSEL", "    break"], 8)
    elif stage >= 3:                                        # ---- the species: one per pattern
        L += _ind(["a_sl = -1", "b_sl = -1", "bad = 0", "while True:"], 8)
        L += _ind(_pick_lines(species, "a_sl", "p1"), 12)
        L += _ind(["if p2 < 0:", "    break"], 12)
        L += _ind(_pick_lines(species, "b_sl", "p2"), 12)
        L += _ind(["if a_sl != b_sl:", "    break",
                   "s = s + GAMMA", "if mulhi(mix(s), U(XC[U(i), U(a_sl)])) != UZERO:", "    break"], 12)
        L += _ind(["if bad == 1:", "    ev = BADSEL", "    break"], 8)
        if stage == 3:
            L.append("        chk += U(a_sl + 1) + U(b_sl + 1)")
    if stage >= 4:                                          # ---- the products, from the dictionary
        L += _ind(["sa = %s" % ("a_sp" if core else "I64(SID[U(i), U(a_sl)])"), "sb = I64(NONE)", "if p2 >= 0:",
                   "    sb = %s" % ("b_sp" if core else "I64(SID[U(i), U(b_sl)])"),
                   "    if sb < sa:", "        sa, sb = sb, sa",
                   "key = (U(r) << U(%d)) | (U(sa) << U(%d)) | U(sb)" % (KEY_RULE, KEY_SP), "h = I64(mix(key) & U(hmask))",
                   "while H_key[U(h)] != key and H_key[U(h)] != EMPTY:", "    h = (h + 1) & hmask",
                   "if H_key[U(h)] != key:"] + (["    kmiss = key", "    tmiss = t0", "    s = s0", "    break"] if resume else ["    ev = MISS", "    break"]) + [
                   "e = I64(H_e0[U(h)])", "ctot = U(H_tot[U(h)])", "if ctot > U1:",
                   "    s = s + GAMMA", "    w = mulhi(mix(s), ctot)", "    while w >= U(e_cum[U(e)]):", "        e += 1",
                   "j = I64(e_rx[U(e)])"], 8)
        if stage == 4:
            L.append("        chk += U(j)")
    if stage >= 5:                                          # ---- copy numbers, slots and pattern sums
        L += _ind(_update_lines(species, update, state, core), 8)
        if rules == "incr":                                 # ---- the rates of the rules whose sums changed
            L += _ind(_incr_update_lines(fn), 8)
    L.append("        ev += 1")
    if resume:                                              # the launch's event budget: stop after an event (exact: the next
        L += ["        if eb > 0 and ev >= eb:", "            kmiss = BUDGET", "            tmiss = t", "            break"]   # waiting time is drawn afresh)
    L.append("    return s, ev, mx%s, n%s" % ("" if stage >= 5 else " ^ chk", ", kmiss, tmiss" if resume else ""))
    return _finish("\n".join(L), hc if state == "lean" else 0, layout)


def _incr_rate(r):
    """Rule r's count from the sums, as in the generated rates. A rule's rate is held below 2^60 (a quarter of what
    the other modes allow), so that a block sum of 16 rates is exact in 64 bits; above that the walker stops with the
    overflow flag and the caller lowers the fixed-point scale, as for the total passing 2^62."""
    return ["a = U(M[U(i), U(r_p1[U(%s)])])" % r, "pq = I64(r_p2[U(%s)])" % r, "if pq >= 0:",
            "    m2 = U(M[U(i), U(pq)])", "    ovf |= COUNTOVF * int(mulhi(a, m2) != UZERO)",
            "    a = a * m2 - U(D[U(i), U(%s)])" % r, "    if (r_half[U(%s)] & 1) != 0:" % r, "        a = a >> U1",
            "if a > (r_L[U(%s)] >> U(2)):" % r, "    ovf |= 1", "    a = UZERO"]


def _rate_lines(r, fn=False, out="an"):
    """Rule r's rate from its count a: count x constant (krate), or, for a rule with a functional rate law (fn: the
    model has some; r_fn[r] >= 0), the function's value at the walker's observables (fn_kernel), rounded once."""
    kl = "%s = krate(a, r_K[U(%s)], I64(r_half[U(%s)]) >> 1)" % (out, r, r)
    if not fn:
        return [kl]
    return ["fq = I64(r_fn[U(%s)])" % r, "if fq < 0:", "    " + kl, "else:",
            "    xf = fnrate(fq >> 1, fq & 1, a, M, i, r_g[U(%s)], invs)" % r,
            "    if xf >= FLIM60:", "        ovf |= 1", "        %s = UZERO" % out, "    else:", "        %s = U(math.floor(xf + 0.5))" % out]


def _incr_init_lines(fn=False):
    """Every rule's rate and the block sums, from the pattern sums, at the start of a launch."""
    return (["ovf = 0", "NB = (R + BLK - 1) // BLK", "for b in range(NB):", "    CUM[U(i), U(R + b)] = UZERO", "for rq in range(R):"]
            + _ind(_incr_rate("rq") + _rate_lines("rq", fn) + ["CUM[U(i), U(rq)] = an", "CUM[U(i), U(R + rq // BLK)] += an"], 4))


def _incr_rule_lines(r, fn=False):
    """Rule r's rate again after an event changed its sums; its block sum changes by the difference."""
    return _incr_rate(r) + _rate_lines(r, fn) + ["ao = CUM[U(i), U(%s)]" % r, "if an != ao:", "    CUM[U(i), U(%s)] = an" % r,
                                                 "    bq = R + %s // BLK" % r, "    CUM[U(i), U(bq)] = CUM[U(i), U(bq)] - ao + an"]


def _incr_update_lines(fn=False):
    """After an event: the rates of the rules whose pattern sums (dm entries) or pair counts (dd) reaction j changed;
    with functional rate laws also the rules whose functions read an observable column it changed (o_ptr, o_rule)."""
    if not fn:
        return (["for e2 in range(dm_ptr[U(j)], dm_ptr[U(j + 1)]):", "    rq = I64(p_rule[U(dm_pat[U(e2)])])"] + _ind(_incr_rule_lines("rq"), 4) +
                ["for e2 in range(dd_ptr[U(j)], dd_ptr[U(j + 1)]):", "    rq = I64(dd_rule[U(e2)])"] + _ind(_incr_rule_lines("rq"), 4))
    return (["for e2 in range(dm_ptr[U(j)], dm_ptr[U(j + 1)]):", "    pc = I64(dm_pat[U(e2)])", "    rq = I64(p_rule[U(pc)])", "    if rq >= 0:"] +
            _ind(_incr_rule_lines("rq", True), 8) +
            ["    for e3 in range(o_ptr[U(pc)], o_ptr[U(pc + 1)]):", "        rq = I64(o_rule[U(e3)])"] + _ind(_incr_rule_lines("rq", True), 8) +
            ["for e2 in range(dd_ptr[U(j)], dd_ptr[U(j + 1)]):", "    rq = I64(dd_rule[U(e2)])"] + _ind(_incr_rule_lines("rq", True), 4))


def init_source(state="wide", hc=0, layout="aos"):
    L = ["def init(i, SID, XC, SLOT, M, D, BM, n, ns, P, R, W, use_bm, sig_ptr, sig_pat, sig_m, dg_ptr, dg_rule, dg_w):",
         "    for c in range(%s):" % ("ns" if state == "wide" else "HCAP"), "        SLOT[U(i), U(c)] = 0",
         "    for p in range(P):", "        M[U(i), U(p)] = 0", "    for r in range(R):", "        D[U(i), U(r)] = 0",
         "    if use_bm != 0:", "        for b in range(P * W):", "            BM[U(i), U(b)] = UZERO",
         "    for s in range(n):", "        c = I64(SID[U(i), U(s)])"]
    if state == "wide":
        L += ["        SLOT[U(i), U(c)] = s + 1"]
    else:
        L += ["        ih = " + HOME % "c", "        while I64(SLOT[U(i), U(ih)]) != 0:", "            ih = (ih + 1) & IMASK", "        SLOT[U(i), U(ih)] = s + 1"]
    L += ["        x = I64(XC[U(i), U(s)])",
          "        for e in range(sig_ptr[U(c)], sig_ptr[U(c + 1)]):",
          "            M[U(i), U(sig_pat[U(e)])] += x * I64(sig_m[U(e)])",
          "            if use_bm == 1:",
          "                BM[U(i), U(I64(sig_pat[U(e)]) * W + (s >> 6))] |= (U1 << U(s & 63))",
          "            if use_bm == 2:",
          "                BM[U(i), U(I64(sig_pat[U(e)]) * W + (s >> 4))] += U(x * I64(sig_m[U(e)]))",
          "        for e in range(dg_ptr[U(c)], dg_ptr[U(c + 1)]):",
          "            D[U(i), U(dg_rule[U(e)])] += x * I64(dg_w[U(e)])"]
    return _finish("\n".join(L), hc if state == "lean" else 0, layout)


def build(jit, rm, rules="table", species="scan", stage=5, popc=None, update="species", state="wide", hc=0, layout="aos", resume=False):
    """The device functions init and walk for one variant (see the list above)."""
    env = {"math": math, "U": U, "F": F, "T": T, "I64": I64, "GAMMA": GAMMA, "S40": S40, "UZERO": UZERO, "U1": U1, "LIMIT": LIMIT,
           "HALF": HALF, "INV24": INV24, "OVERFLOW": OVERFLOW, "BADSEL": BADSEL, "OVERCAP": OVERCAP, "MISS": MISS, "EMPTY": EMPTY,
           "COUNTOVF": COUNTOVF, "COUNTFLAG": COUNTFLAG,
           "NONE": NONE, "FLIMF": FLIMF, "BLK": INCR_BLOCK, "mulhi": jit(_mulhi), "mix": jit(_mix), "nlog": jit(_nlog), "popc": popc if popc is not None else jit(_popc)}
    if rules == "generated":
        for r in range(rm.R):
            env["K%d" % r] = U(int(rm.K[r])); env["L%d" % r] = U(int(rm.L[r]))
    exec(KRATE_SRC, env)
    env["krate"] = jit(env["krate"])
    exec(init_source(state, hc, layout), env)
    exec(walk_source(rm, rules, species, stage, update, state, hc, layout, resume), env)
    return jit(env["init"]), jit(env["walk"])


_COMPILED = {}
_INIT_ARGS = "SID, XC, SLOT, M, D, BM, N, ns, P, R, W, use_bm, sig_ptr, sig_pat, sig_m, dg_ptr, dg_rule, dg_w"
_WALK_ARGS = "SID, XC, SLOT, M, D, CUM, BM, N, S, EV, MX, tau, CNT, do_count, C, R, W, invs, hmask, " + STATIC_NAMES
_CALLS = ("init(i, SID, XC, SLOT, M, D, BM, N[i], ns, P, R, W, use_bm, sig_ptr, sig_pat, sig_m, dg_ptr, dg_rule, dg_w)",
          "s, ev, mx, n = walk(i, SID, XC, SLOT, M, D, CUM, BM, S[i], N[i], tau, CNT, do_count, C, R, W, invs, hmask, " + STATIC_NAMES + ")")
_CPU_WRAP = """def run_init(%s):
    for i in prange(N.shape[0]):
        %s
def run_walk(%s):
    for i in prange(N.shape[0]):
        if EV[i] < 0:
            continue
        %s
        S[i] = s
        if ev < 0:
            EV[i] = ev
        else:
            EV[i] += ev
        N[i] = n
        if mx > MX[i]:
            MX[i] = mx
""" % (_INIT_ARGS, _CALLS[0], _WALK_ARGS, _CALLS[1])
_GPU_WRAP = """def k_init(%s):
    i = cuda.grid(1)
    if i < N.shape[0]:
        %s
def k_walk(%s):
    i = cuda.grid(1)
    if i < N.shape[0]:
        if EV[i] >= 0:
            %s
            S[i] = s
            if ev < 0:
                EV[i] = ev
            else:
                EV[i] += ev
            N[i] = n
            if mx > MX[i]:
                MX[i] = mx
""" % (_INIT_ARGS, _CALLS[0], _WALK_ARGS, _CALLS[1])


_RESUME_BODY = """        if EV[i] < 0 or TAU[i] <= 0.0:
            continue
        ti = TAU[i] if TAU[i] < CH else CH
        s, ev, mx, n, km, tm = walk(i, SID, XC, SLOT, M, D, CUM, BM, S[i], N[i], ti, CNT, do_count, C, R, W, invs, hmask, %s)
        S[i] = s
        N[i] = n
        if mx > MX[i]:
            MX[i] = mx
        MF[i] = 0
        if ev < 0:
            EV[i] = ev
        else:
            EV[i] += ev
            if tm >= 0.0:
                if km != BUDGET:
                    KM[i] = km
                    MF[i] = 1
                TAU[i] = TAU[i] - tm
            else:
                TAU[i] = TAU[i] - ti
""" % STATIC_NAMES
_RESUME_ARGS = "SID, XC, SLOT, M, D, CUM, BM, N, S, EV, MX, TAU, KM, MF, CH, CNT, do_count, C, R, W, invs, hmask, " + STATIC_NAMES
# A walker runs for at most CH (time) per launch, and stops before a dictionary miss: MF[i] = 1, KM[i] = the missing key,
# TAU[i] = time it still has to run. Finished walkers have TAU[i] = 0.
_CPU_WRAP_RESUME = "def run_walk(%s):\n    for i in prange(N.shape[0]):\n%s" % (_RESUME_ARGS, _RESUME_BODY)
_GPU_WRAP_RESUME = "def k_walk(%s):\n    i = cuda.grid(1)\n    for _ in range(1):\n        if i >= N.shape[0]:\n            break\n%s" % (
    _RESUME_ARGS, _RESUME_BODY.replace("            continue", "            break"))


from .. import species_kernel as _sk
_MOD_HEADER = """import math
import numpy as np
from ezgillespz.species_kernel import _mulhi as _mulhi_py, _mix as _mix_py, """ + ("_nlog_libm" if _sk.CLOCK == "libm" else "_nlog_int") + """ as _nlog_py
from ezgillespz.nf.rule_kernel import U, F, T, I64, GAMMA, S40, UZERO, U1, LIMIT, HALF, INV24, OVERFLOW, BADSEL, OVERCAP, MISS, EMPTY, NONE, FLIMF, BUDGET
from ezgillespz.nf.rule_kernel import COUNTOVF, COUNTFLAG
from ezgillespz.nf.rule_kernel import INCR_BLOCK as BLK, PC_CHUNK as PCK, _popc as _popc_py
CACHE = True
"""
_MOD_CPU = """import numba as nb
from numba import prange
_H = nb.njit(error_model="numpy")
_J = nb.njit(error_model="numpy", cache=CACHE)
_P = nb.njit(parallel=True, error_model="numpy", cache=CACHE)
mulhi = _H(_mulhi_py)
mix = _H(_mix_py)
popc = _H(_popc_py)
nlog = _H(_nlog_py)
""" + KRATE_SRC + """
krate = _H(krate)
"""
# RK_LINEINFO=1 compiles the GPU kernels with line information (for a profiler's source view); the results do not change,
# and the kernels so compiled are cached separately (the module text differs).
_LINEINFO = os.environ.get("RK_LINEINFO", "") not in ("", "0")
_MOD_GPU = """from numba import cuda
_D = cuda.jit(device=True""" + (", lineinfo=True" if _LINEINFO else "") + """)
try:
    _K = cuda.jit(cache=CACHE""" + (", lineinfo=True" if _LINEINFO else "") + """)
except TypeError:                     # a CUDA without kernel caching (or the simulator)
    _K = cuda.jit
mulhi = _D(_mulhi_py)
mix = _D(_mix_py)
nlog = _D(_nlog_py)


def popc(v):
    return cuda.popc(v)                # one instruction on the GPU


popc = _D(popc)
""" + KRATE_SRC + """
krate = _D(krate)
"""


def _constants(rm, rules):
    if rules != "generated":
        return ""
    return "".join("K%d = U(%d)\nL%d = U(%d)\n" % (r, int(rm.K[r]), r, int(rm.L[r])) for r in range(rm.R))


CORE_TABLES = "pc_ptr, pc_c, pc_m"     # the dense core's shared lists: per pattern, the core species matching it and their counts
ICORE_TABLES = CORE_TABLES + ", CS, pk_ptr, cs_ptr, cs_k, cs_m"   # indexed core: the walkers' chunk sums, and where each core species counts


def module_text(target, rm, rules, species, stage, update, state, hc, layout, resume, core=False):
    """The complete source of one variant as a module: target "cpu" defines run_init and run_walk (parallel over
    walkers), "gpu" k_init and k_walk; both also init and walk (one walker)."""
    fn = _fn_of(rm, rules, layout) if stage >= 5 else None
    parts = [_MOD_HEADER, _MOD_CPU if target == "cpu" else _MOD_GPU, _constants(rm, rules)]
    if fn is not None:                                      # the functional rate laws' evaluator (fn_kernel)
        from . import fn_kernel
        parts.append(fn_kernel.module_source(fn, "_H" if target == "cpu" else "_D"))
    parts += [init_source(state, hc, layout), "", walk_source(rm, rules, species, stage, update, state, hc, layout, resume, core), ""]
    if target == "cpu":
        parts += ["init = _J(init)", "walk = _J(walk)", ""]
        parts += [_CPU_WRAP.split("def run_walk")[0] + _CPU_WRAP_RESUME if resume else _CPU_WRAP]
        parts += ["run_init = _P(run_init)", "run_walk = _P(run_walk)", ""]
    else:
        parts += ["init = _D(init)", "walk = _D(walk)", ""]
        parts += [_GPU_WRAP.split("def k_walk")[0] + _finish(_GPU_WRAP_RESUME, 0, layout) if resume else _GPU_WRAP]
        parts += ["k_init = _K(k_init)", "k_walk = _K(k_walk)", ""]
    text = "\n".join(parts)
    if fn is not None:                                      # the functional rate laws' tables after the static ones (and the core's)
        from . import fn_kernel
        n0 = text.count("dd_val, p_rule")
        text = text.replace("dd_val, p_rule", "dd_val, p_rule, " + fn_kernel.FN_TABLES)
        assert n0 >= 3, n0
    if core:                                                # the core's tables after the static ones, in every definition and call
        n0 = text.count("dd_val, p_rule")
        text = text.replace("dd_val, p_rule", "dd_val, p_rule, " + (ICORE_TABLES if core == 2 else CORE_TABLES))
        assert n0 >= 3, n0
    return text


def _kernels(target, rm, rules, species, stage, update, state, hc, layout, resume, core=False):
    from . import kcache
    text = module_text(target, rm, rules, species, stage, update, state, hc, layout, resume, core)
    if text not in _COMPILED:
        fn = getattr(rm, "fn", None) is not None and rules == "incr"
        if fn and target == "gpu":
            from . import fn_kernel
            fn_kernel.install_nofma()
        mod = kcache.module(text, "%s_%s_%s%s%s" % (target, rules, species, "_icore" if core == 2 else "_core" if core else "", "_fn" if fn else ""))
        _COMPILED[text] = (mod.run_init, mod.run_walk) if target == "cpu" else (mod.k_init, mod.k_walk)
    return _COMPILED[text]


def cpu_kernels_resume(rm, rules="generated", species="scan", update="net", state="lean", hc=0, core=False):
    """CPU kernels whose walkers stop before a dictionary miss and can repeat that event (see walk_source, resume=True).
    run_walk takes per-walker time left (TAU, reduced in place), a time budget per launch (CH), and returns missing
    keys in KM with flags in MF. Compiled once per variant and kept on disk (kcache.py)."""
    return _kernels("cpu", rm, rules, species, 5, update, state, hc, "aos", True, core)


def gpu_kernels_resume(rm, rules="generated", species="scan", update="net", state="lean", hc=0, layout="aos"):
    """GPU kernels with resumable misses: as cpu_kernels_resume, one thread per walker."""
    return _kernels("gpu", rm, rules, species, 5, update, state, hc, layout, True)


def _key(backend, rm, rules, species, stage, update, state, hc, layout):
    return (backend, init_source(state, hc, layout), walk_source(rm, rules, species, stage, update, state, hc, layout),
            rm.K.tobytes() if rules == "generated" else b"")


def cpu_kernels(rm, rules="table", species="scan", stage=5, update="species", state="wide", hc=0):
    return _kernels("cpu", rm, rules, species, stage, update, state, hc, "aos", False)


def gpu_kernels(rm, rules="table", species="scan", stage=5, update="species", state="wide", hc=0, layout="aos"):
    return _kernels("gpu", rm, rules, species, stage, update, state, hc, layout, False)


# ----------------------------------------------------------------------------- host side
@nb.njit(parallel=True, cache=True)
def _sort_slots(SID, XC, N):
    """Each walker's slots in order of copy number, largest first; equal copy numbers keep their order. An insertion
    sort: the slots come back from the previous segment nearly sorted, so this is close to one pass."""
    for i in nb.prange(len(N)):
        for a in range(1, N[i]):
            x = XC[i, a]
            if XC[i, a - 1] >= x:
                continue
            s = SID[i, a]; b = a - 1
            while b >= 0 and XC[i, b] < x:
                SID[i, b + 1] = SID[i, b]; XC[i, b + 1] = XC[i, b]; b -= 1
            SID[i, b + 1] = s; XC[i, b + 1] = x


class _Common:
    def _setup(self, rm, C, rules="generated", species="scan", stage=5, update="net", state="lean", order="count"):
        self.rm, self.m = rm, rm.net
        self.rules, self.species, self.stage, self.update, self.state, self.order = rules, species, stage, update, state, order
        self.C = int(min(max(C, 8), rm.net.ns))
        self.use_bm = {"scan": 0, "bitmap": 1, "blocks": 2}[species]
        self.W = (self.C + 15) >> 4 if self.use_bm == 2 else (self.C + 63) >> 6     # block sums, or bitmap words, per pattern
        self.slot_dtype = np.uint16
        if self.C >= 65535:
            raise ValueError("more than 65,534 slots")
        self.hc = 1 << max(4, int(math.ceil(math.log2(2 * self.C)))) if state == "lean" else 0   # hash index: at most half full
        self.map_len = self.hc if state == "lean" else rm.net.ns
        self.count_dtype = np.uint32 if state == "lean" else np.int64
        self.invs = F(2.0 ** -rm.scale_bits)
        self._static = rm.static()
        self._tail = self._static[6:12]                     # sig_ptr ... dg_w, as init wants them
        self.hmask = len(rm.H_key) - 1

    def bytes_per_walker(self):
        rm = self.rm
        return (self.C * (4 + np.dtype(self.count_dtype).itemsize) + self.map_len * 2 + rm.P * 8 + rm.R * 8
                + cum_columns(self.rules, rm.R) * 8 + (rm.P * self.W * 8 if self.use_bm else 0) + 28)

    def bm_shape(self, n):
        return (n, self.rm.P * self.W) if self.use_bm else (1, 1)

    def pack(self, X):
        from .._inputs import rule_counts_args
        rule_counts_args(X, self.m.ns, self.state == "wide")
        C = self.C; X = np.asarray(X); n = len(X)
        rr, cc = np.nonzero(X > 0)
        cnt = np.bincount(rr, minlength=n)
        if cnt.max(initial=0) > C:
            raise ValueError("a starting state has %d species present; capacity is %d" % (cnt.max(), C))
        vals = X[rr, cc]
        if self.order == "count":                           # within each walker: largest copy number first
            o = np.lexsort((cc, -vals.astype(np.int64), rr)); cc, vals = cc[o], vals[o]
        if self.state == "lean" and vals.max(initial=0) >= 1 << 31:
            raise ValueError("a copy number above 2^31: use state 'wide'")
        start = np.concatenate(([0], np.cumsum(cnt)[:-1])); pos = np.arange(len(rr)) - start[rr]
        SID = np.zeros((n, C), np.int32); XC = np.zeros((n, C), self.count_dtype)
        SID[rr, pos] = cc; XC[rr, pos] = vals
        return SID, XC, cnt.astype(np.int32)

    def fit(self, SID, CNT):
        """Slot tables from a run with a different capacity, padded or trimmed to this engine's."""
        c = SID.shape[1]
        if c == self.C:
            return SID, CNT
        if c > self.C:
            return np.ascontiguousarray(SID[:, :self.C]), np.ascontiguousarray(CNT[:, :self.C])
        pad = ((0, 0), (0, self.C - c))
        return np.pad(SID, pad), np.pad(CNT, pad)

    def _own(self, SID, CNT, N):
        """The caller's slot tables copied into this engine's types (the kernel changes them in place), and put in
        order of copy number if that is the engine's slot order."""
        SID = np.array(SID, dtype=np.int32, order="C"); N = np.array(N, dtype=np.int32)
        if len(N) and int(N.max()) > self.C:
            raise ValueError("a walker holds %d species; capacity is %d" % (int(N.max()), self.C))
        if self.state == "lean" and CNT.size and int(CNT.max()) >= 1 << 31:
            raise ValueError("a copy number above 2^31: use state 'wide'")
        XC = np.array(CNT, dtype=self.count_dtype, order="C")
        if self.order == "count":
            _sort_slots(SID, XC, N)
        return SID, XC, N

    def unpack(self, SID, XC, N):
        """Dense counts: int32, as every engine's "X", unless a copy number reached 2^31 (state "wide", or "lean"
        past 2^31): then int64, rather than wrapping to a negative count (sweep 29 Nov R1)."""
        n = len(N)
        rr, ss = np.nonzero(np.arange(SID.shape[1])[None, :] < N[:, None])
        v = XC[rr, ss]
        big = len(v) and int(v.max()) >= 1 << 31
        X = np.zeros((n, self.m.ns), np.int64 if big else np.int32)
        X[rr, SID[rr, ss]] = v
        return X


class CpuEngineR(_Common):
    def __init__(self, rm, C, rules="generated", species="scan", stage=5, update="net", state="lean", order="count"):
        self._setup(rm, C, rules, species, stage, update, state, order)
        self._init, self._walk = cpu_kernels(rm, rules, species, stage, update, state, self.hc)

    def segment(self, X, seed, tau, chunks=1, count=False):
        """One segment from dense counts (walkers x species); the result's "X" is dense again."""
        o = self.segment_slots(*self.pack(X), seed, tau, chunks, count)
        o["X"] = self.unpack(o["SID"], o["CNT"], o["N"]) if o["flag"] is None else None
        return o

    def segment_slots(self, SID, CNT, N, seed, tau, chunks=1, count=False):
        """One segment from slot tables (species ids, copy numbers, slots used per walker): nothing as long as the list of
        species is built per walker. Returns the same tables afterwards ("SID", "CNT", "N")."""
        from .._inputs import segment_args
        segment_args(None, 0, tau, chunks)               # tau NaN never returned (sweep 29 Nov R3, as 28 Nov N2)
        rm, m, C = self.rm, self.m, self.C
        t0 = time.perf_counter()
        SID, XC, N = self._own(SID, CNT, N); n = len(N)
        t_own = time.perf_counter() - t0
        SLOT = np.empty((n, self.map_len), self.slot_dtype); M = np.empty((n, rm.P), np.int64); D = np.empty((n, rm.R), np.int64)
        CUM = np.empty((n, max(cum_columns(self.rules, rm.R), 1)), np.uint64); BM = np.zeros(self.bm_shape(n), np.uint64)
        S = seeds_for(n, seed); EV = np.zeros(n, np.int64); MX = np.zeros(n, np.uint64)
        CN = np.zeros((n, m.nr) if count else (1, 1), np.int32)
        t0 = time.perf_counter()
        self._init(SID, XC, SLOT, M, D, BM, N, m.ns, rm.P, rm.R, self.W, self.use_bm, *self._tail)
        t_init = time.perf_counter() - t0 + t_own
        t0 = time.perf_counter()
        for _ in range(chunks):
            self._walk(SID, XC, SLOT, M, D, CUM, BM, N, S, EV, MX, tau / chunks, CN, int(count), C, rm.R, self.W, self.invs, self.hmask, *self._static)
        dt = time.perf_counter() - t0
        flag = flag_of(EV)
        return {"SID": SID, "CNT": XC, "N": N, "events": EV, "max_total": MX, "counts": CN, "seconds": dt,
                "init_seconds": t_init, "flag": flag, "present_max": int(N.max()) if n else 0, "M": M, "D": D, "BM": BM,
                "XC": XC, "SLOT": SLOT}


class GpuEngineR(_Common):
    def __init__(self, rm, C, rules="generated", species="scan", stage=5, update="net", state="lean", order="count", layout="auto", tpb=128):
        self._setup(rm, C, rules, species, stage, update, state, order)
        if layout == "auto":                                 # measured on the RTX 5060: everything transposed wins up to about 34 species present,
            layout = "soa" if self.C <= AUTO_SOA_SLOTS else "sums"   # only the sums from about 111 (capacity taken as 2 x present + 16)
        self.tpb, self.layout = tpb, layout
        self._init, self._walk = gpu_kernels(rm, rules, species, stage, update, state, self.hc, layout)
        self.dev = [cuda.to_device(a) for a in self._static]
        self.dev_tail = self.dev[6:12]

    def segment(self, X, seed, tau, chunks=1, count=False):
        """One segment from dense counts (walkers x species); the result's "X" is dense again."""
        o = self.segment_slots(*self.pack(X), seed, tau, chunks, count)
        o["X"] = self.unpack(o["SID"], o["CNT"], o["N"]) if o["flag"] is None else None
        return o

    def segment_slots(self, SID, CNT, N, seed, tau, chunks=1, count=False):
        """One segment from slot tables (species ids, copy numbers, slots used per walker). Returns the same tables afterwards."""
        from .._inputs import segment_args
        segment_args(None, 0, tau, chunks)               # tau NaN never returned (sweep 29 Nov R3, as 28 Nov N2)
        rm, m, C = self.rm, self.m, self.C
        SID, XC, N = self._own(SID, CNT, N); n = len(N)
        tr = LAYOUTS[self.layout]                                           # the arrays stored (item, walker)
        shp = lambda name, k: (k, n) if name in tr else (n, k)             # a per-walker array holding k items
        put = lambda name, a: cuda.to_device(np.ascontiguousarray(a.T) if name in tr else a)
        get = lambda name, d: np.ascontiguousarray(d.copy_to_host().T) if name in tr else d.copy_to_host()
        dSID = put("SID", SID); dXC = put("XC", XC); dN = cuda.to_device(N)
        dSLOT = cuda.device_array(shp("SLOT", self.map_len), self.slot_dtype); dM = cuda.device_array(shp("M", rm.P), np.int64)
        dD = cuda.device_array(shp("D", rm.R), np.int64); dCUM = cuda.device_array(shp("CUM", cum_columns(self.rules, rm.R)) if cum_columns(self.rules, rm.R) else (1, 1), np.uint64)
        dBM = cuda.device_array(shp("BM", rm.P * self.W) if self.use_bm else (1, 1), np.uint64)
        dS = cuda.to_device(seeds_for(n, seed)); dEV = cuda.to_device(np.zeros(n, np.int64)); dMX = cuda.to_device(np.zeros(n, np.uint64))
        dC = cuda.to_device(np.zeros((n, m.nr) if count else (1, 1), np.int32))
        blocks = (n + self.tpb - 1) // self.tpb
        cuda.synchronize()
        t0 = time.perf_counter()
        self._init[blocks, self.tpb](dSID, dXC, dSLOT, dM, dD, dBM, dN, m.ns, rm.P, rm.R, self.W, self.use_bm, *self.dev_tail)
        cuda.synchronize()
        t_init = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(chunks):
            self._walk[blocks, self.tpb](dSID, dXC, dSLOT, dM, dD, dCUM, dBM, dN, dS, dEV, dMX, tau / chunks, dC, int(count), C, rm.R, self.W, self.invs, self.hmask, *self.dev)
        cuda.synchronize()
        dt = time.perf_counter() - t0
        EV = dEV.copy_to_host(); N1 = dN.copy_to_host(); flag = flag_of(EV)
        out = {"SID": get("SID", dSID), "CNT": get("XC", dXC), "N": N1, "events": EV,
               "max_total": dMX.copy_to_host(), "counts": dC.copy_to_host(), "seconds": dt, "init_seconds": t_init, "flag": flag,
               "present_max": int(N1.max()) if n else 0, "N": N1}
        del dSID, dXC, dSLOT, dM, dD, dCUM, dBM
        return out


def choose_scale(rm, tau, headroom_bits=5, walkers=64):
    """Pick the fixed-point scale from a short CPU pilot: the largest total rate seen, plus headroom."""
    m = rm.net
    a0 = float((rm.rule_counts(m.x0) * rm.k).sum())
    if not (a0 > 0.0):                     # bits would be ~1000: 2.0 ** bits raised OverflowError (sweep 29 Nov R4)
        raise ValueError("choose_scale: the total rate at x0 is %r; no reaction can fire from the seed state" % (a0,))
    bits = 62 - 16 - int(math.ceil(math.log2(max(a0, 1e-300))))
    while True:
        try:
            rm.set_scale(bits); break
        except ValueError:
            bits += 1
    o = CpuEngineR(rm, m.ns).segment(np.tile(m.x0, (walkers, 1)), 99, tau, 1)
    if o["flag"] is not None:
        raise OverflowError("pilot run stopped: %s" % o["flag"])
    peak = float(o["max_total"].max()) / 2.0 ** rm.scale_bits
    rm.set_scale(62 - headroom_bits - int(math.ceil(math.log2(max(peak, 1e-300)))))
    return peak, float(o["events"].mean())


def pick_engine(rm, C, X, tau, gpu=False, species=("scan", "bitmap"), sample=16000, **kw):
    """Times a short piece of a segment with each way of finding the species and returns the faster engine and the
    measured rates (million events per second). X: the ensemble (a sample of it is used); tau: the segment length."""
    Eng = GpuEngineR if gpu else CpuEngineR
    Xs = X[:sample]; rates, best = {}, None
    for sp_ in species:
        e = Eng(rm, C, species=sp_, **kw)
        e.segment(Xs[:256], 3, tau / 20, 1)                  # compiles
        r = 0.0
        for rnd in range(2):
            o = e.segment(Xs, 5, tau / 20, 1)
            if o["flag"] is not None:
                raise RuntimeError("kernel flag %r" % o["flag"])
            r = max(r, o["events"].sum() / o["seconds"] / 1e6)
        rates[sp_] = r
        if best is None or r > rates[best.species]:
            best = e
    return best, rates
