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
from . import network as nbm
from .species_kernel import _mulhi, _mix, _nlog, make_nlog_clz, seeds_for, U, F, T, GAMMA, S40, UZERO, U1, LIMIT, HALF, INV24, OVERFLOW, BADSEL
from .species_kernel import parallel_chunks, cpu_intrinsics

I64 = np.int64
OVERCAP = -(1 << 42)
MISS = -(1 << 43)                     # a (rule, species, species) combination not in the dictionary: a rule engine would be called here
EMPTY = np.uint64(0xFFFFFFFFFFFFFFFF)
KEY_SP = 27                           # dictionary keys: rule << KEY_RULE | species << KEY_SP | species (10 bits of rule,
KEY_RULE = 2 * KEY_SP                 # 27 of each species: the layout the rule engine rbe uses from 0.5.0 on)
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
        return (f[:2] + (np.ascontiguousarray(self.K), half_and_shift(f[2], self.shift), np.ascontiguousarray(self.L)) + f[3:]
                + self.net_change() + (pattern_rules(self.p1, self.p2, self.P),))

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

    def affected_rules(self):
        """Deduplicated CSR (dr_ptr, dr_rule) of unique rules whose rate may change when reaction j fires."""
        if getattr(self, "_affected", None) is None:
            dm_ptr, dm_pat, _, dd_ptr, dd_rule, _ = self.net_change()
            pr = pattern_rules(self.p1, self.p2, self.P)
            nr = self.net.nr
            dr_ptr, dr_rule = [0], []
            for j in range(nr):
                seen = set()
                for e in range(dm_ptr[j], dm_ptr[j + 1]):
                    r = int(pr[dm_pat[e]])
                    if r >= 0 and r not in seen:
                        seen.add(r); dr_rule.append(r)
                for e in range(dd_ptr[j], dd_ptr[j + 1]):
                    r = int(dd_rule[e])
                    if r not in seen:
                        seen.add(r); dr_rule.append(r)
                dr_ptr.append(len(dr_rule))
            arr = lambda a, t: np.ascontiguousarray(np.array(a if len(a) else [0], t))
            self._affected = (arr(dr_ptr, np.int32), arr(dr_rule, np.int32))
        return self._affected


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
#           "incr":      every rule's rate kept per walker (in CUM, with a sum per block of INCR_BLOCK rules) and
#                        recomputed after an event only for the rules whose sums it changed; the rule is found block
#                        first, then within the block: the same rule as a scan of running totals (update "net" only);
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
# (below 2^62), so a small rate constant can be badly rounded (BCR's 1e-10 by 16%). A rule whose constant would be
# rounded by more than RATE_TOL on the common scale gets its own extra shift s: its constant is kept with about
# RATE_PREC significant bits, K = round(k x 2^(bits + s)), and the kernel forms count x K exactly in 128 bits and
# shifts it down by s once (krate below). Its rate is then rounded once, by at most half a unit of the common scale:
# relative to the rule's current rate, not to its constant. Rules that do not need it keep the plain product.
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


# The engines' defaults are the variants that measured fastest (results/archive_rtx5060/results_rule_gpu.txt, results_rule_gpu2.txt): generated
# rates, net update, lean state, slots by copy number; on the GPU the layout is chosen from the slot capacity ("auto").
# Whether the bitmap helps depends on the model: pick_engine() times both and returns the faster.
# The kernel as first ported is rules "table", species "scan", update "species", state "wide", order "index", layout "aos".
STATIC_NAMES = ("r_p1, r_p2, r_K, r_half, r_L, mm, sig_ptr, sig_pat, sig_m, dg_ptr, dg_rule, dg_w, "
                "H_key, H_e0, H_tot, e_cum, e_rx, sp, si, sv, dm_ptr, dm_pat, dm_val, dd_ptr, dd_rule, dd_val, p_rule")
INCR_BLOCK = 16                                      # rules per block in the incremental rate table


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


def _ctz(v):
    lb = v & (~v + U1)
    return _popc(lb - U1)


def _has_diag(rm):
    st = rm._fixed if getattr(rm, "_fixed", None) is not None else rm._static_fixed()
    return int(st[7][-1]) > 0


def _rates_lines(rm, rules, opt_incr=False, opt_gen=False):
    """Every rule's rate and the running total. Overflow guard in whole numbers: a rule's count must not exceed its
    limit (so count x constant stays below 2^62) and the running total must never decrease (no wrap-around)."""
    if rules == "incr":                                     # rule rates kept up to date by the update: the total from the block sums
        nb = (rm.R + INCR_BLOCK - 1) // INCR_BLOCK
        if opt_incr and nb <= 8:
            L = ["tot = bs0"]
            for b in range(1, nb):
                L += ["c = tot + bs%d" % b, "ovf |= int(c < tot)", "tot = c"]
            return L
        return ["tot = UZERO", "for b in range(NB):", "    c = tot + CUM[U(i), U(R + b)]", "    ovf |= int(c < tot)", "    tot = c"]
    if rules == "table":
        return ["tot = UZERO", "ovf = 0", "for r in range(R):",
                "    a = U(M[U(i), U(r_p1[U(r)])])", "    p2 = I64(r_p2[U(r)])", "    if p2 >= 0:",
                "        m2 = U(M[U(i), U(p2)])", "        ovf |= COUNTOVF * int(mulhi(a, m2) != UZERO)",
                "        a = a * m2 - U(D[U(i), U(r)])", "        if (r_half[U(r)] & 1) != 0:", "            a = a >> U1",
                "    c = tot + krate(a, r_K[U(r)], I64(r_half[U(r)]) >> 1)", "    ovf |= int(a > r_L[U(r)]) | int(c < tot)", "    tot = c", "    CUM[U(i), U(r)] = tot"]
    has_d = _has_diag(rm) if opt_gen else True
    if opt_gen:
        L = ["ovf = 0"]
        for r in range(rm.R):
            if rm.p2[r] < 0:
                L.append("a = U(M[U(i), U(%d)])" % rm.p1[r])
            else:
                if has_d:
                    L.append("a = U(M[U(i), U(%d)]) * U(M[U(i), U(%d)]) - U(D[U(i), U(%d)])" % (rm.p1[r], rm.p2[r], r))
                else:
                    L.append("a = U(M[U(i), U(%d)]) * U(M[U(i), U(%d)])" % (rm.p1[r], rm.p2[r]))
                if rm.half[r]:
                    L.append("a = a >> U1")
            sh = int(rm.shift[r])
            L.append("c%d = %s%s" % (r, "" if r == 0 else "c%d + " % (r - 1), ("a * K%d" % r) if sh == 0 else ("krate(a, K%d, %d)" % (r, sh))))
            L.append("ovf |= int(a > L%d)%s" % (r, "" if r == 0 else " | int(c%d < c%d)" % (r, r - 1)))
        L.append("tot = c%d" % (rm.R - 1))
        return L
    L = ["m%d = U(M[U(i), U(%d)])" % (p, p) for p in range(rm.P)] + ["ovf = 0"]
    for r in range(rm.R):
        if rm.p2[r] < 0:
            L.append("a = m%d" % rm.p1[r])
        else:
            L.append("ovf |= COUNTOVF * int(mulhi(m%d, m%d) != UZERO)" % (rm.p1[r], rm.p2[r]))   # m1 m2 >= 2^64 (sweep R2)
            L.append("a = m%d * m%d - U(D[U(i), U(%d)])" % (rm.p1[r], rm.p2[r], r))
            if rm.half[r]:
                L.append("a = a >> U1")
        sh = int(rm.shift[r])
        L.append("c%d = %s%s" % (r, "" if r == 0 else "c%d + " % (r - 1), ("a * K%d" % r) if sh == 0 else ("krate(a, K%d, %d)" % (r, sh))))
        L.append("ovf |= int(a > L%d)%s" % (r, "" if r == 0 else " | int(c%d < c%d)" % (r, r - 1)))
    L.append("tot = c%d" % (rm.R - 1))
    return L


def _pick_lines(species, var, pat, opt_bm=False):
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
    if opt_bm:
        return ["s = s + GAMMA", "w = mulhi(mix(s), U(M[U(i), U(%s)]))" % pat, "%s = -1" % var, "wd = 0",
                "while wd < W and %s < 0:" % var,
                "    bits = BM[U(i), U(%s * W + wd)]" % pat,
                "    while bits != UZERO:",
                "        sl0 = (wd << 6) + I64(ctz(bits))",
                "        v = U(XC[U(i), U(sl0)]) * U(mm[U(SID[U(i), U(sl0)]), U(%s)])" % pat,
                "        if w < v:", "            %s = sl0" % var, "            break", "        w -= v", "        bits = bits & (bits - U1)",
                "    wd += 1",
                "if %s < 0:" % var, "    bad = 1", "    break"]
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


def _setbit(sp_, slot):
    return ["for e2 in range(sig_ptr[U(%s)], sig_ptr[U(%s + 1)]):" % (sp_, sp_),
            "    BM[U(i), U(I64(sig_pat[U(e2)]) * W + (%s >> 6))] |= (U1 << U(%s & 63))" % (slot, slot)]


def _clrbit(sp_, slot):
    return ["for e2 in range(sig_ptr[U(%s)], sig_ptr[U(%s + 1)]):" % (sp_, sp_),
            "    BM[U(i), U(I64(sig_pat[U(e2)]) * W + (%s >> 6))] &= ~(U1 << U(%s & 63))" % (slot, slot)]


def _movebit(sp_, src_slot, dst_slot):
    return ["bm_w0 = %s >> 6" % src_slot, "bm_w1 = %s >> 6" % dst_slot,
            "bm_m0 = ~(U1 << U(%s & 63))" % src_slot, "bm_m1 = U1 << U(%s & 63)" % dst_slot,
            "if bm_w0 == bm_w1:",
            "    for e2 in range(sig_ptr[U(%s)], sig_ptr[U(%s + 1)]):" % (sp_, sp_),
            "        bm_idx = I64(sig_pat[U(e2)]) * W + bm_w0",
            "        BM[U(i), U(bm_idx)] = (BM[U(i), U(bm_idx)] & bm_m0) | bm_m1",
            "else:",
            "    for e2 in range(sig_ptr[U(%s)], sig_ptr[U(%s + 1)]):" % (sp_, sp_),
            "        bm_base = I64(sig_pat[U(e2)]) * W",
            "        BM[U(i), U(bm_base + bm_w0)] &= bm_m0",
            "        BM[U(i), U(bm_base + bm_w1)] |= bm_m1"]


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


def _update_lines(species, update, state, opt_bm=False, has_diag=True):
    """Copy numbers, slots and sums after reaction j. Slots are handled as in the first version (a new species takes the
    next slot; when one runs out the last slot moves into its place), so the slot order, and with it every choice, is the same."""
    if update == "species" and state == "wide":
        return _update_first(species)
    if species == "blocks":
        raise ValueError('species "blocks" is available only with update "species" and state "wide"')
    bm = species == "bitmap"
    wide = state == "wide"
    L = ["full = 0", "for p in range(sp[U(j)], sp[U(j + 1)]):", "    c = I64(si[U(p)])", "    dv = I64(sv[U(p)])"]
    if wide:
        L += ["    sl = I64(SLOT[U(i), U(c)]) - 1"]
    else:                                                   # look the species up in the walker's hash index
        L += ["    ih = " + HOME % "c", "    sl = -1", "    while True:", "        hv = I64(SLOT[U(i), U(ih)])", "        if hv == 0:", "            break",
              "        if I64(SID[U(i), U(hv - 1)]) == c:", "            sl = hv - 1", "            break", "        ih = (ih + 1) & IMASK"]
    L += ["    if sl < 0:", "        if n >= C:", "            full = 1", "            break", "        SID[U(i), U(n)] = c", "        XC[U(i), U(n)] = dv"]
    L += _ind(_setbit("c", "n"), 8) if bm else []
    L += ["        SLOT[U(i), U(%s)] = n + 1" % ("c" if wide else "ih"), "        n += 1", "    else:", "        x = I64(XC[U(i), U(sl)]) + dv",
          "        XC[U(i), U(sl)] = x", "        if x == 0:", "            last = n - 1"]
    L += _ind(_clrbit("c", "sl"), 12) if bm else []
    L += ["            if sl != last:", "                cl = I64(SID[U(i), U(last)])", "                SID[U(i), U(sl)] = cl",
          "                XC[U(i), U(sl)] = XC[U(i), U(last)]"]
    if wide:
        L += ["                SLOT[U(i), U(cl)] = sl + 1"]
    else:                                                   # the moved species' index entry now names its new slot
        L += ["                ih2 = " + HOME % "cl", "                while I64(SLOT[U(i), U(ih2)]) != last + 1:", "                    ih2 = (ih2 + 1) & IMASK",
              "                SLOT[U(i), U(ih2)] = sl + 1"]
    if bm:
        L += _ind(_movebit("cl", "last", "sl") if opt_bm else (_clrbit("cl", "last") + _setbit("cl", "sl")), 16)
    if wide:
        L += ["            SLOT[U(i), U(c)] = 0"]
    else:                                                   # remove the entry at ih and close the gap (later entries move back if they may)
        L += ["            ig = ih", "            while True:", "                ig = (ig + 1) & IMASK", "                hv = I64(SLOT[U(i), U(ig)])",
              "                if hv == 0:", "                    break", "                kk = " + HOME % "I64(SID[U(i), U(hv - 1)])",
              "                if ((ig - kk) & IMASK) >= ((ig - ih) & IMASK):", "                    SLOT[U(i), U(ih)] = hv", "                    ih = ig",
              "            SLOT[U(i), U(ih)] = 0"]
    L += ["            n = last"]
    if update == "species":
        L += ["    for e2 in range(sig_ptr[U(c)], sig_ptr[U(c + 1)]):", "        M[U(i), U(sig_pat[U(e2)])] += dv * I64(sig_m[U(e2)])"]
        if has_diag:
            L += ["    for e2 in range(dg_ptr[U(c)], dg_ptr[U(c + 1)]):", "        D[U(i), U(dg_rule[U(e2)])] += dv * I64(dg_w[U(e2)])"]
    L += ["if full == 1:", "    ev = OVERCAP", "    break"]
    if update == "net":
        L += ["for e2 in range(dm_ptr[U(j)], dm_ptr[U(j + 1)]):", "    M[U(i), U(dm_pat[U(e2)])] += I64(dm_val[U(e2)])"]
        if has_diag:
            L += ["for e2 in range(dd_ptr[U(j)], dd_ptr[U(j + 1)]):", "    D[U(i), U(dd_rule[U(e2)])] += I64(dd_val[U(e2)])"]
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


def _finish(src, hc, layout):
    if hc:
        bits = hc.bit_length() - 1
        src = src.replace("ISHIFT", str(64 - bits)).replace("IMASK", str(hc - 1)).replace("HCAP", str(hc))
    return _transpose(src, LAYOUTS[layout])


def _bs_add_lines(nb, bq_expr, delta_expr):
    if nb == 1:
        return ["bs0 = bs0 + (%s)" % delta_expr]
    L = ["bq = %s" % bq_expr, "bd = %s" % delta_expr]
    for b in range(nb):
        L.append("bs%d = bs%d + (bd if bq == %d else UZERO)" % (b, b, b))
    return L


def walk_source(rm, rules="table", species="scan", stage=5, update="species", state="wide", hc=0, layout="aos",
                opt_incr=False, opt_gen=False, opt_bm=False):
    use_dr = bool(opt_incr and rules == "incr")
    nb = (rm.R + INCR_BLOCK - 1) // INCR_BLOCK
    reg_bs = bool(opt_incr and rules == "incr" and nb <= 8)
    has_diag = _has_diag(rm) if (opt_incr or opt_gen) else True
    no_shift = bool(opt_incr and int(rm.shift.max(initial=0)) == 0)
    extra_args = ", dr_ptr, dr_rule" if use_dr else ""
    L = ["def walk(i, SID, XC, SLOT, M, D, CUM, BM, s, n, tau, CNT, do_count, C, R, W, invs, hmask,",
         "         r_p1, r_p2, r_K, r_half, r_L, mm, sig_ptr, sig_pat, sig_m, dg_ptr, dg_rule, dg_w,",
         "         H_key, H_e0, H_tot, e_cum, e_rx, sp, si, sv, dm_ptr, dm_pat, dm_val, dd_ptr, dd_rule, dd_val, p_rule%s):" % extra_args,
         "    t = T(0.0)", "    ev = 0", "    mx = UZERO", "    chk = UZERO"]
    if rules == "incr":
        if update != "net":
            raise ValueError('rules "incr" needs update "net" (the net change lists name the patterns an event changes)')
        L += _ind(_incr_init_lines(opt_incr=opt_incr, nb=nb, reg_bs=reg_bs, has_diag=has_diag, no_shift=no_shift), 4)
    rates = _rates_lines(rm, rules, opt_incr=opt_incr, opt_gen=opt_gen)
    if stage == 0:
        L += _ind(rates, 4)
    L.append("    while True:")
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
            if reg_bs:
                bsel = ["b = 0"]
                for q in range(nb - 1):
                    bsel += ["if b == %d and rr >= bs%d:" % (q, q), "    rr -= bs%d" % q, "    b = %d" % (q + 1)]
                bsel += ["r = b << 4", "rl = r + 15", "if rl > R - 1:", "    rl = R - 1",
                         "while r < rl:", "    v = CUM[U(i), U(r)]", "    if rr < v:", "        break", "    rr -= v", "    r += 1"]
                L += _ind(bsel, 8)
            else:
                L += _ind(["b = 0", "while b < NB - 1:", "    v = CUM[U(i), U(R + b)]", "    if rr < v:", "        break", "    rr -= v", "    b += 1",
                           "r = b << 4" if opt_incr else "r = b * BLK", "rl = r + BLK - 1", "if rl > R - 1:", "    rl = R - 1",
                           "while r < rl:", "    v = CUM[U(i), U(r)]", "    if rr < v:", "        break", "    rr -= v", "    r += 1"], 8)
        else:
            L += _ind(["r += int(rr >= c%d)" % q for q in range(rm.R - 1)], 8)
        L += _ind(["p1 = I64(r_p1[U(r)])", "p2 = I64(r_p2[U(r)])"], 8)
        if stage == 2:
            L.append("        chk += U(r)")
    if stage >= 3:                                          # ---- the species: one per pattern
        L += _ind(["a_sl = -1", "b_sl = -1", "bad = 0", "while True:"], 8)
        L += _ind(_pick_lines(species, "a_sl", "p1", opt_bm=opt_bm), 12)
        L += _ind(["if p2 < 0:", "    break"], 12)
        L += _ind(_pick_lines(species, "b_sl", "p2", opt_bm=opt_bm), 12)
        L += _ind(["if a_sl != b_sl:", "    break",
                   "s = s + GAMMA", "if mulhi(mix(s), U(XC[U(i), U(a_sl)])) != UZERO:", "    break"], 12)
        L += _ind(["if bad == 1:", "    ev = BADSEL", "    break"], 8)
        if stage == 3:
            L.append("        chk += U(a_sl + 1) + U(b_sl + 1)")
    if stage >= 4:                                          # ---- the products, from the dictionary
        L += _ind(["sa = I64(SID[U(i), U(a_sl)])", "sb = I64(NONE)", "if p2 >= 0:", "    sb = I64(SID[U(i), U(b_sl)])",
                   "    if sb < sa:", "        sa, sb = sb, sa",
                   "key = (U(r) << U(%d)) | (U(sa) << U(%d)) | U(sb)" % (KEY_RULE, KEY_SP), "h = I64(mix(key) & U(hmask))",
                   "while H_key[U(h)] != key and H_key[U(h)] != EMPTY:", "    h = (h + 1) & hmask",
                   "if H_key[U(h)] != key:", "    ev = MISS", "    break",
                   "e = I64(H_e0[U(h)])", "ctot = U(H_tot[U(h)])", "if ctot > U1:",
                   "    s = s + GAMMA", "    w = mulhi(mix(s), ctot)", "    while w >= U(e_cum[U(e)]):", "        e += 1",
                   "j = I64(e_rx[U(e)])"], 8)
        if stage == 4:
            L.append("        chk += U(j)")
    if stage >= 5:                                          # ---- copy numbers, slots and pattern sums
        L += _ind(_update_lines(species, update, state, opt_bm=opt_bm, has_diag=has_diag), 8)
        if rules == "incr":                                 # ---- the rates of the rules whose sums changed
            L += _ind(_incr_update_lines(opt_incr=opt_incr, nb=nb, reg_bs=reg_bs, has_diag=has_diag, no_shift=no_shift), 8)
    L.append("        ev += 1")
    L.append("    return s, ev, mx%s, n" % ("" if stage >= 5 else " ^ chk"))
    return _finish("\n".join(L), hc if state == "lean" else 0, layout)


def _incr_rate(r, has_diag=True):
    """Rule r's count from the sums, as in the generated rates. A rule's rate is held below 2^60 (a quarter of what
    the other modes allow), so that a block sum of 16 rates is exact in 64 bits; above that the walker stops with the
    overflow flag and the caller lowers the fixed-point scale, as for the total passing 2^62."""
    sub_d = " - U(D[U(i), U(%s)])" % r if has_diag else ""
    return ["a = U(M[U(i), U(r_p1[U(%s)])])" % r, "pq = I64(r_p2[U(%s)])" % r, "if pq >= 0:",
            "    m2 = U(M[U(i), U(pq)])", "    ovf |= COUNTOVF * int(mulhi(a, m2) != UZERO)",
            "    a = a * m2%s" % sub_d, "    if (r_half[U(%s)] & 1) != 0:" % r, "        a = a >> U1",
            "if a > (r_L[U(%s)] >> U(2)):" % r, "    ovf |= 1", "    a = UZERO"]


def _rate_lines(r, out="an", no_shift=False):
    """Rule r's rate from its count a: count x constant (krate)."""
    if no_shift:
        return ["%s = a * r_K[U(%s)]" % (out, r)]
    return ["%s = krate(a, r_K[U(%s)], I64(r_half[U(%s)]) >> 1)" % (out, r, r)]


def _incr_init_lines(opt_incr=False, nb=0, reg_bs=False, has_diag=True, no_shift=False):
    """Every rule's rate and the block sums, from the pattern sums, at the start of a launch."""
    if reg_bs:
        L = ["ovf = 0"] + ["bs%d = UZERO" % b for b in range(nb)] + ["for rq in range(R):"]
        body = _incr_rate("rq", has_diag=has_diag) + _rate_lines("rq", no_shift=no_shift) + ["CUM[U(i), U(rq)] = an"] + _bs_add_lines(nb, "rq >> 4", "an")
        return L + _ind(body, 4)
    div_blk = "(rq >> 4)" if opt_incr else "rq // BLK"
    return (["ovf = 0", "NB = (R + BLK - 1) >> 4" if opt_incr else "NB = (R + BLK - 1) // BLK",
             "for b in range(NB):", "    CUM[U(i), U(R + b)] = UZERO", "for rq in range(R):"]
            + _ind(_incr_rate("rq", has_diag=has_diag) + _rate_lines("rq", no_shift=no_shift) + ["CUM[U(i), U(rq)] = an", "CUM[U(i), U(R + %s)] += an" % div_blk], 4))


def _incr_rule_lines(r, opt_incr=False, nb=0, reg_bs=False, has_diag=True, no_shift=False):
    """Rule r's rate again after an event changed its sums; its block sum changes by the difference."""
    if reg_bs:
        return (_incr_rate(r, has_diag=has_diag) + _rate_lines(r, no_shift=no_shift)
                + ["ao = CUM[U(i), U(%s)]" % r, "if an != ao:", "    CUM[U(i), U(%s)] = an" % r]
                + _ind(_bs_add_lines(nb, "%s >> 4" % r, "an - ao"), 4))
    div_blk = "(%s >> 4)" % r if opt_incr else "%s // BLK" % r
    return _incr_rate(r, has_diag=has_diag) + _rate_lines(r, no_shift=no_shift) + ["ao = CUM[U(i), U(%s)]" % r, "if an != ao:", "    CUM[U(i), U(%s)] = an" % r,
                                             "    bq = R + %s" % div_blk, "    CUM[U(i), U(bq)] = CUM[U(i), U(bq)] - ao + an"]


def _incr_update_lines(opt_incr=False, nb=0, reg_bs=False, has_diag=True, no_shift=False):
    """After an event: the rates of the rules whose pattern sums (dm entries) or pair counts (dd) reaction j changed."""
    if opt_incr:
        return (["for e2 in range(dr_ptr[U(j)], dr_ptr[U(j + 1)]):", "    rq = I64(dr_rule[U(e2)])"]
                + _ind(_incr_rule_lines("rq", opt_incr=True, nb=nb, reg_bs=reg_bs, has_diag=has_diag, no_shift=no_shift), 4))
    return (["for e2 in range(dm_ptr[U(j)], dm_ptr[U(j + 1)]):", "    rq = I64(p_rule[U(dm_pat[U(e2)])])"] + _ind(_incr_rule_lines("rq"), 4) +
            ["for e2 in range(dd_ptr[U(j)], dd_ptr[U(j + 1)]):", "    rq = I64(dd_rule[U(e2)])"] + _ind(_incr_rule_lines("rq"), 4))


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


def build(jit, rm, rules="table", species="scan", stage=5, popc=None, update="species", state="wide", hc=0, layout="aos",
          opt_incr=False, opt_gen=False, opt_bm=False, mulhi=None, clz=None):
    """The device functions init and walk for one variant (see the list above)."""
    env = {"math": math, "U": U, "F": F, "T": T, "I64": I64, "GAMMA": GAMMA, "S40": S40, "UZERO": UZERO, "U1": U1, "LIMIT": LIMIT,
           "HALF": HALF, "INV24": INV24, "OVERFLOW": OVERFLOW, "BADSEL": BADSEL, "OVERCAP": OVERCAP, "MISS": MISS, "EMPTY": EMPTY,
           "COUNTOVF": COUNTOVF, "COUNTFLAG": COUNTFLAG,
           "NONE": NONE, "FLIMF": FLIMF, "BLK": INCR_BLOCK,
           "mulhi": mulhi if mulhi is not None else jit(_mulhi), "mix": jit(_mix),
           "nlog": jit(make_nlog_clz(clz) if clz is not None else _nlog),
           "popc": popc if popc is not None else jit(_popc), "ctz": jit(_ctz)}
    if rules == "generated":
        for r in range(rm.R):
            env["K%d" % r] = U(int(rm.K[r])); env["L%d" % r] = U(int(rm.L[r]))
    exec(KRATE_SRC, env)                      # krate reads mulhi, U, U1, UZERO from env
    env["krate"].__ezg_src__ = KRATE_SRC
    env["krate"] = jit(env["krate"])
    isrc = init_source(state, hc, layout)
    wsrc = walk_source(rm, rules, species, stage, update, state, hc, layout,
                       opt_incr=opt_incr, opt_gen=opt_gen, opt_bm=opt_bm)
    exec(isrc, env)
    exec(wsrc, env)
    env["init"].__ezg_src__ = isrc            # so the Metal backend can read the source back
    env["walk"].__ezg_src__ = wsrc
    env["walk"].__ezg_env__ = {k: v for k, v in env.items() if k not in ("init", "walk")}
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



def _key(backend, rm, rules, species, stage, update, state, hc, layout):
    return (backend, init_source(state, hc, layout), walk_source(rm, rules, species, stage, update, state, hc, layout),
            rm.K.tobytes() + rm.shift.tobytes() if rules == "generated" else b"")


def cpu_kernels(rm, rules="table", species="scan", stage=5, update="species", state="wide", hc=0):
    key = _key("cpu", rm, rules, species, stage, update, state, hc, "aos")
    if key not in _COMPILED:
        popc, mulhi = cpu_intrinsics()
        init, walk = build(nb.njit(error_model="numpy"), rm, rules, species, stage, popc, update, state, hc, mulhi=mulhi)
        env = {"init": init, "walk": walk, "prange": nb.prange}
        exec(_CPU_WRAP, env)
        par = nb.njit(parallel=True, error_model="numpy")
        _COMPILED[key] = (par(env["run_init"]), par(env["run_walk"]))
    return _COMPILED[key]


# ----------------------------------------------------------------------------- host side
@nb.njit
def _sort_slots_serial(SID, XC, N):
    for i in range(len(N)):
        for a in range(1, N[i]):
            x = XC[i, a]
            if XC[i, a - 1] >= x:
                continue
            s = SID[i, a]; b = a - 1
            while b >= 0 and XC[i, b] < x:
                SID[i, b + 1] = SID[i, b]; XC[i, b + 1] = XC[i, b]; b -= 1
            SID[i, b + 1] = s; XC[i, b + 1] = x


@nb.njit(parallel=True)
def _sort_slots_par(SID, XC, N):
    for i in nb.prange(len(N)):
        for a in range(1, N[i]):
            x = XC[i, a]
            if XC[i, a - 1] >= x:
                continue
            s = SID[i, a]; b = a - 1
            while b >= 0 and XC[i, b] < x:
                SID[i, b + 1] = SID[i, b]; XC[i, b + 1] = XC[i, b]; b -= 1
            SID[i, b + 1] = s; XC[i, b + 1] = x


def _sort_slots(SID, XC, N):
    """Each walker's slots in order of copy number, largest first; equal copy numbers keep their order. An insertion
    sort: the slots come back from the previous segment nearly sorted, so this is close to one pass."""
    if len(N) <= 256:
        _sort_slots_serial(SID, XC, N)
    else:
        _sort_slots_par(SID, XC, N)


@nb.njit(parallel=True)
def _transpose_into_2d(src, dst):
    """Parallel cache-friendly 2D transpose dst[j, i] = src[i, j]."""
    r, c = src.shape
    for i in nb.prange(r):
        for j in range(c):
            dst[j, i] = src[i, j]


@nb.njit(parallel=True)
def _pack_dense_numba(X, SID, XC, N, C, sort_count, check_lean):
    n, ns = X.shape
    err_cap = np.zeros(n, np.int32)
    err_big = np.zeros(n, np.int8)
    for i in nb.prange(n):
        k = 0
        for s in range(ns):
            v = X[i, s]
            if v > 0:
                if check_lean and v >= 2147483648:
                    err_big[i] = 1
                if k < C:
                    SID[i, k] = s
                    XC[i, k] = v
                k += 1
        if k > C:
            err_cap[i] = k
            N[i] = C
        else:
            N[i] = k
            for s in range(k, C):
                SID[i, s] = 0
                XC[i, s] = 0
        if sort_count and k <= C:
            # Stable descending insertion sort by XC (preserves ascending SID on ties)
            for a in range(1, k):
                x = XC[i, a]
                if XC[i, a - 1] >= x:
                    continue
                sid_a = SID[i, a]
                b = a - 1
                while b >= 0 and XC[i, b] < x:
                    SID[i, b + 1] = SID[i, b]
                    XC[i, b + 1] = XC[i, b]
                    b -= 1
                SID[i, b + 1] = sid_a
                XC[i, b + 1] = x
    max_over = 0
    has_big = 0
    for i in range(n):
        if err_cap[i] > max_over:
            max_over = err_cap[i]
        if err_big[i]:
            has_big = 1
    return max_over, has_big


@nb.njit(parallel=True)
def _unpack_slots_numba(SID, XC, N, X):
    """Dense counts into X (int32, or int64 when a count reached 2^31: sweep 29 Nov R1)."""
    n, ns = X.shape
    for i in nb.prange(n):
        for s in range(ns):
            X[i, s] = 0
        ni = N[i]
        for s in range(ni):
            X[i, SID[i, s]] = XC[i, s]


@nb.njit
def _used_max_numba(XC, N):
    """The largest copy number in a used slot (slots past N[i] may hold stale values)."""
    m = 0
    for i in range(len(N)):
        for s in range(N[i]):
            v = np.int64(XC[i, s])
            if v > m:
                m = v
    return m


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
        from ._inputs import rule_counts_args
        rule_counts_args(X, self.m.ns, self.state == "wide")      # sweep 29 Nov R3: negative / fractional / shape
        C = self.C; X = np.ascontiguousarray(X); n = len(X)
        if n == 0:
            return np.zeros((0, C), np.int32), np.zeros((0, C), self.count_dtype), np.zeros(0, np.int32)
        SID = np.empty((n, C), np.int32); XC = np.empty((n, C), self.count_dtype)
        N = np.empty(n, np.int32)
        max_over, has_big = _pack_dense_numba(X, SID, XC, N, C, self.order == "count", self.state == "lean")
        if max_over > 0:
            raise ValueError("a starting state has %d species present; capacity is %d" % (max_over, C))
        if has_big:
            raise ValueError("a copy number above 2^31: use state 'wide'")
        return SID, XC, N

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
        if n == 0:
            return np.zeros((0, self.m.ns), np.int32)
        SID = np.ascontiguousarray(SID); XC = np.ascontiguousarray(XC); N = np.ascontiguousarray(N)
        big = _used_max_numba(XC, N) >= 1 << 31
        X = np.empty((n, self.m.ns), np.int64 if big else np.int32)
        _unpack_slots_numba(SID, XC, N, X)
        return X


class CpuEngineR(_Common):
    def __init__(self, rm, C, rules="generated", species="scan", stage=5, update="net", state="lean", order="count"):
        self._setup(rm, C, rules, species, stage, update, state, order)
        self._init, self._walk = cpu_kernels(rm, rules, species, stage, update, state, self.hc)

    def segment(self, X, seed, tau, chunks=1, count=False):
        """One segment from dense counts (walkers x species); the result's "X" is dense again."""
        from ._inputs import segment_args
        segment_args(None, 0, tau, chunks)               # sweep 29 Nov R3
        o = self._segment_slots(*self.pack(X), seed, tau, chunks, count, _owned=True)
        o["X"] = self.unpack(o["SID"], o["CNT"], o["N"]) if o["flag"] is None else None
        return o

    def segment_slots(self, SID, CNT, N, seed, tau, chunks=1, count=False):
        """One segment from slot tables (species ids, copy numbers, slots used per walker): nothing as long as the list of
        species is built per walker. Returns the same tables afterwards ("SID", "CNT", "N")."""
        from ._inputs import segment_args
        segment_args(None, 0, tau, chunks)               # tau NaN never returned (sweep 29 Nov R3, as 28 Nov N2)
        return self._segment_slots(SID, CNT, N, seed, tau, chunks, count, _owned=False)

    def _segment_slots(self, SID, CNT, N, seed, tau, chunks=1, count=False, _owned=False):
        rm, m, C = self.rm, self.m, self.C
        t0 = time.perf_counter()
        if _owned:
            XC = CNT
        else:
            SID, XC, N = self._own(SID, CNT, N)
        n = len(N)
        t_own = time.perf_counter() - t0
        SLOT = np.empty((n, self.map_len), self.slot_dtype); M = np.empty((n, rm.P), np.int64); D = np.empty((n, rm.R), np.int64)
        CUM = np.empty((n, max(cum_columns(self.rules, rm.R), 1)), np.uint64); BM = np.zeros(self.bm_shape(n), np.uint64)
        S = seeds_for(n, seed); EV = np.zeros(n, np.int64); MX = np.zeros(n, np.uint64)
        CN = np.zeros((n, m.nr) if count else (1, 1), np.int32)
        t0 = time.perf_counter()
        self._init(SID, XC, SLOT, M, D, BM, N, m.ns, rm.P, rm.R, self.W, self.use_bm, *self._tail)
        t_init = time.perf_counter() - t0 + t_own
        t0 = time.perf_counter()
        with parallel_chunks(n):
            for _ in range(chunks):
                self._walk(SID, XC, SLOT, M, D, CUM, BM, N, S, EV, MX, tau / chunks, CN, int(count), C, rm.R, self.W, self.invs,
                           self.hmask, *self._static)
        dt = time.perf_counter() - t0
        flag = flag_of(EV)
        return {"SID": SID, "CNT": XC, "N": N, "events": EV, "max_total": MX, "counts": CN, "seconds": dt,
                "init_seconds": t_init, "flag": flag, "present_max": int(N.max()) if n else 0, "M": M, "D": D, "BM": BM,
                "XC": XC, "SLOT": SLOT}


_NARROW_UNSIGNED = {"mm", "r_p1", "p_rule", "sig_pat", "sig_m", "dg_rule", "dg_w", "dm_pat", "dd_rule", "dr_rule", "H_tot", "si"}
_NARROW_SIGNED = {"r_p2", "r_half", "sv", "dm_val", "dd_val"}


def _narrow_table(name, arr):
    """Narrow a read-only static integer table to uint8/uint16/int8/int16 when values fit (exact widening on load)."""
    a = np.asarray(arr)
    if a.size == 0 or a.dtype.itemsize <= 1:
        return a
    lo, hi = int(a.min()), int(a.max())
    if name in _NARROW_UNSIGNED and lo >= 0:
        if hi <= 255:
            return np.ascontiguousarray(a, dtype=np.uint8)
        if hi <= 65535 and a.dtype.itemsize > 2:
            return np.ascontiguousarray(a, dtype=np.uint16)
    elif name in _NARROW_SIGNED or name in _NARROW_UNSIGNED:
        if -128 <= lo and hi <= 127:
            return np.ascontiguousarray(a, dtype=np.int8)
        if -32768 <= lo and hi <= 32767 and a.dtype.itemsize > 2:
            return np.ascontiguousarray(a, dtype=np.int16)
    return a


class GpuEngineR(_Common):
    """Rule-level population kernel on a GPU (CUDA or Metal; see ezgillespz._backend).

    The device functions are generated per model and per variant, then compiled by the backend: Numba CUDA wraps
    them in @cuda.jit, Metal transpiles them to MSL.  The per-walker arrays follow the chosen layout — the
    generated source already indexes them accordingly — and a transposed array's row stride is the walker count,
    which is why the strides are passed at launch.
    """

    def __init__(self, rm, C, rules="generated", species="scan", stage=5, update="net", state="lean",
                 order="count", layout="auto", tpb=128, backend=None, reuse_workspace=False,
                 opt_incr=None, opt_gen=None, opt_bm=None, narrow_tables=False, index32=None,
                 prefer_aosoa=False):
        import threading
        from ._backend import GpuKernelSpec, KernelSpec, get_backend
        from . import species_kernel as sk
        self._setup(rm, C, rules, species, stage, update, state, order)
        self.backend = backend or get_backend("auto")
        if self.backend is None:
            from ._backend import no_gpu_error
            raise no_gpu_error()
        is_metal = self.backend.name == "metal"
        if layout == "auto":                                 # measured on RTX 5060 (<=160) and Apple Silicon Metal (<=512)
            soa_lim = 512 if is_metal else AUTO_SOA_SLOTS
            layout = "soa" if self.C <= soa_lim else "sums"
        self.tpb, self.layout = tpb, layout
        self._tr = tr = LAYOUTS[layout]                       # the arrays stored (item, walker)
        self.reuse_workspace = bool(reuse_workspace)
        self._workspace = None
        self._workspace_lock = threading.RLock()
        self.opt_incr = bool(is_metal if opt_incr is None else opt_incr)
        self.opt_gen = bool(is_metal if opt_gen is None else opt_gen)
        self.opt_bm = bool(is_metal if opt_bm is None else opt_bm)
        self.narrow_tables = bool(narrow_tables)
        self.index32 = bool(is_metal if index32 is None else index32)

        use_native_metal = (
            is_metal
            and os.environ.get("EZG_METAL_RK_NATIVE", "1") != "0"
            and sk.CLOCK != "libm"
            and stage == 5 and update == "net" and state == "lean"
            and rules in ("incr", "generated") and species in ("scan", "bitmap")
            and self.opt_incr and self.opt_bm
        )
        if use_native_metal:
            from ._metal_rule import build_metal_rk_pair
            self._kernels = build_metal_rk_pair(
                self.backend, rm, self.C, self.hc, self.W, rules, species, layout, tpb,
                prefer_aosoa=bool(prefer_aosoa)
            )
            return

        jit = self.backend.device_function
        native_popc, native_mulhi = getattr(self.backend, "integer_intrinsics", lambda: (None, None))()
        native_clz = getattr(self.backend, "clz_intrinsic", lambda: None)()
        init, walk = build(jit, rm, rules, species, stage, native_popc, update, state, self.hc, layout,
                           opt_incr=self.opt_incr, opt_gen=self.opt_gen, opt_bm=self.opt_bm,
                           mulhi=native_mulhi, clz=native_clz)

        names = [nm.strip() for nm in STATIC_NAMES.split(",")]
        static_arrs = list(self._static)
        assert len(names) == len(static_arrs)
        if self.opt_incr and rules == "incr":
            dr_ptr, dr_rule = rm.affected_rules()
            names += ["dr_ptr", "dr_rule"]
            static_arrs += [dr_ptr, dr_rule]
        if self.narrow_tables and self.backend.name == "metal":
            static_arrs = [_narrow_table(nm, a) for nm, a in zip(names, static_arrs)]
        tables = list(zip(names, static_arrs))
        all_scalars = {"ns": np.int64, "P": np.int64, "R": np.int64, "W": np.int64, "use_bm": np.int64,
                       "hmask": np.int64, "C": np.int64, "invs": np.float32, "tau": np.float64,
                       "do_count": np.int64}
        gbl = dict(globals())
        # the generated walker reads its rate constants (K0, L0, ...) and the sentinels from the environment
        # it was exec'd with
        constants = getattr(walk, "constants", {}) or {}

        def taken(fn):
            code = getattr(fn, "py_func", getattr(fn, "fn", fn)).__code__   # real CUDA: .py_func; simulator and Metal: .fn
            return {nm: all_scalars[nm] for nm in code.co_varnames[:code.co_argcount] if nm in all_scalars}

        def arrays(items):
            k = {"SID": self.C, "XC": self.C, "SLOT": self.map_len, "M": rm.P, "D": rm.R,
                 "CUM": max(cum_columns(rules, rm.R), 1), "BM": rm.P * self.W if self.use_bm else 1,
                 "N": 1, "S": 1, "EV": 1, "MX": 1, "CNT": max(rm.net.nr, 1)}
            d = {"SID": np.int32, "XC": self.count_dtype, "SLOT": self.slot_dtype, "M": np.int64,
                 "D": np.int64, "CUM": np.uint64, "BM": np.uint64, "N": np.int32, "S": np.uint64,
                 "EV": np.int64, "MX": np.uint64, "CNT": np.int32}
            return {nm: (d[nm], "nwalkers" if nm in tr else k[nm]) for nm in items}

        init_names = ("SID", "XC", "SLOT", "M", "D", "BM", "N")
        walk_names = ("SID", "XC", "SLOT", "M", "D", "CUM", "BM", "N", "S", "EV", "MX", "CNT")
        i_spec = KernelSpec("k_init", init, scalars=taken(init), tables=tables,
                            arrays=arrays(init_names), subs={"i": None, "n": "N"},
                            constants=constants, module_globals=gbl)
        w_spec = KernelSpec("k_walk", walk, scalars=taken(walk), tables=tables, arrays=arrays(walk_names),
                            subs={"i": None, "s": "S", "n": "N"},
                            writeback=[("set", "S", 0), ("add_or_set", "EV", 1),
                                       ("max", "MX", 2), ("set", "N", 3)],
                            constants=constants, skip_if_negative="EV", module_globals=gbl)
        self._kernels = self.backend.build(GpuKernelSpec(
            (rm.scale_bits, rules, species, stage, update, state, self.hc, layout,
             self.opt_incr, self.opt_gen, self.opt_bm, self.narrow_tables,
             tuple(a.dtype.str for a in static_arrs)),
            self.backend.finish_spec(i_spec), self.backend.finish_spec(w_spec), index32=self.index32))

    def release(self):
        """Drop the retained segment workspace, if reuse_workspace=True."""
        with self._workspace_lock:
            self._workspace = None
            self._metal_scratch = None

    @staticmethod
    def _write_array(dst, src, transpose=False):
        if hasattr(dst, "_mapped_view"):
            if transpose:
                _transpose_into_2d(np.ascontiguousarray(src, dst.dtype), dst._mapped_view())
            else:
                dst.copy_from(src)
        elif hasattr(dst, "copy_to_device"):
            dst.copy_to_device(np.ascontiguousarray(src.T if transpose else src))
        else:
            dst.copy_from(np.ascontiguousarray(src.T if transpose else src))

    @staticmethod
    def _zero_array(dst, shape, dtype):
        if hasattr(dst, "zero"):
            dst.zero()
        elif hasattr(dst, "_mapped_view"):
            dst._mapped_view().fill(0)
        elif hasattr(dst, "copy_to_device"):
            dst.copy_to_device(np.zeros(shape, dtype))
        else:
            dst.copy_from(np.zeros(shape, dtype))

    def _workspace_for(self, n, count):
        reuse = self.reuse_workspace and not count
        key = (int(n), bool(count))
        if reuse and self._workspace is not None and self._workspace["key"] == key:
            return self._workspace
        be, rm, m, C, tr = self.backend, self.rm, self.m, self.C, self._tr
        is_metal = (be.name == "metal")
        if is_metal:
            from . import _metal as _mt
            alloc = lambda sh, dt: _mt.device_array(sh, dt, zero=False)
        else:
            alloc = be.device_array
        use_aosoa = bool(getattr(self._kernels, "use_aosoa", False))
        slot_dt = getattr(self._kernels, "slot_dtype", self.slot_dtype)
        bm_cols = getattr(self._kernels, "bm_cols", rm.P * self.W)
        bm_dt = getattr(self._kernels, "bm_dtype", np.uint64)
        n_diag = getattr(self._kernels, "n_diag", rm.R)
        nc = cum_columns(self.rules, rm.R)
        alloc_scratch = getattr(be, "scratch_array", be.device_array)
        if use_aosoa:
            ntiles = (n + 31) // 32
            slab_bytes = max(ntiles * int(self._kernels.tile_stride), 128)
            arrs = {
                "SID": alloc((n, C), np.int32),
                "XC": alloc((n, C), self.count_dtype),
                "SLAB": alloc_scratch((slab_bytes,), np.uint8),
                "N": alloc(n, np.int32),
                "S": alloc(n, np.uint64),
                "EV": alloc(n, np.int64),
                "MX": alloc(n, np.uint64),
                "CNT": alloc((n, m.nr) if count else (1, 1), np.int32),
            }
        else:
            shape = lambda name, k: (k, n) if name in tr else (n, k)
            arrs = {
                "SID": alloc(shape("SID", C), np.int32),
                "XC": alloc(shape("XC", C), self.count_dtype),
                "N": alloc(n, np.int32),
                "SLOT": alloc_scratch(shape("SLOT", self.map_len), slot_dt),
                "M": alloc_scratch(shape("M", rm.P), np.int64),
                "D": alloc_scratch(shape("D", n_diag), np.int64),
                "CUM": alloc_scratch(shape("CUM", nc) if nc else (1, 1), np.uint64),
                "BM": alloc_scratch(shape("BM", bm_cols) if self.use_bm else (1, 1), bm_dt),
                "S": alloc(n, np.uint64),
                "EV": alloc(n, np.int64),
                "MX": alloc(n, np.uint64),
                "CNT": alloc((n, m.nr) if count else (1, 1), np.int32),
            }
        ws = {"key": key, "arrays": arrs}
        if reuse:
            self._workspace = ws
        return ws

    def segment(self, X, seed, tau, chunks=1, count=False):
        """One segment from dense counts (walkers x species); the result's "X" is dense again (the CPU engine's path:
        pack, segment_slots, unpack)."""
        from ._inputs import segment_args, rule_counts_args
        segment_args(None, 0, tau, chunks)               # sweep 29 Nov R3
        be, C, tr = self.backend, self.C, self._tr
        use_aosoa = bool(getattr(self._kernels, "use_aosoa", False))
        X_c = np.ascontiguousarray(X)
        if be.name == "metal":                           # the direct pack below skips pack()'s check
            rule_counts_args(X_c, self.m.ns, self.state == "wide")
        n = len(X_c)
        mc = int(getattr(self._kernels, "max_cols", 0) or 0)
        if be.name == "metal" and mc and n * mc > 1 << 32:       # the last index is n * cols - 1
            # sweep 1 Dec M5: the row-major Metal rule kernel forms gid * cols in 32 bits; walkers past 2^32 / cols
            # would alias other walkers' rows
            raise ValueError("Metal rule kernel (row layout): %d walkers x %d columns passes 2^32; run at most %d walkers "
                             "per segment" % (n, mc, (1 << 32) // mc))
        if be.name == "metal" and n > 0 and (use_aosoa or ("SID" not in tr and "XC" not in tr)):
            # Unified-memory direct pack into dSID/dXC/dN: zero intermediate arrays, zero H2D copy, zero _own()!
            with self._workspace_lock:
                ws = self._workspace_for(n, count)
                d = ws["arrays"]
                max_over, has_big = _pack_dense_numba(
                    X_c, d["SID"]._mapped_view(), d["XC"]._mapped_view(), d["N"]._mapped_view(),
                    C, self.order == "count", self.state == "lean",
                )
                if max_over > 0:
                    raise ValueError("a starting state has %d species present; capacity is %d" % (max_over, C))
                if has_big:
                    raise ValueError("a copy number above 2^31: use state 'wide'")
                o = self._run_workspace(ws, n, seed, tau, chunks, count)
            o["X"] = self.unpack(o["SID"], o["CNT"], o["N"]) if o["flag"] is None else None
            return o
        o = self._segment_slots(*self.pack(X_c), seed, tau, chunks, count, _owned=True)
        o["X"] = self.unpack(o["SID"], o["CNT"], o["N"]) if o["flag"] is None else None
        return o

    def segment_slots(self, SID, CNT, N, seed, tau, chunks=1, count=False):
        """One segment from slot tables (species ids, copy numbers, slots used per walker), as CpuEngineR.segment_slots:
        the weighted-ensemble loop hands walkers over in this form. Returns the same tables afterwards ("SID", "CNT",
        "N")."""
        from ._inputs import segment_args
        segment_args(None, 0, tau, chunks)               # tau NaN never returned (sweep 29 Nov R3, as 28 Nov N2)
        return self._segment_slots(SID, CNT, N, seed, tau, chunks, count, _owned=False)

    def _segment_slots(self, SID, CNT, N, seed, tau, chunks=1, count=False, _owned=False):
        be, tr = self.backend, self._tr
        use_aosoa = bool(getattr(self._kernels, "use_aosoa", False))
        direct_row = (be.name == "metal" and (use_aosoa or ("SID" not in tr and "XC" not in tr)))
        if direct_row and not _owned:
            N_c = np.ascontiguousarray(N, dtype=np.int32)
            n = len(N_c)
            if n and int(N_c.max()) > self.C:
                raise ValueError("a walker holds %d species; capacity is %d" % (int(N_c.max()), self.C))
            CNT_a = np.asarray(CNT)
            if self.state == "lean" and CNT_a.size and int(CNT_a.max()) >= 1 << 31:
                raise ValueError("a copy number above 2^31: use state 'wide'")
            with self._workspace_lock:
                ws = self._workspace_for(n, count)
                d = ws["arrays"]
                d["SID"].copy_from(np.ascontiguousarray(SID, dtype=np.int32))
                d["XC"].copy_from(np.ascontiguousarray(CNT_a, dtype=self.count_dtype))
                d["N"].copy_from(N_c)
                if self.order == "count" and n > 0:
                    _sort_slots(d["SID"]._mapped_view(), d["XC"]._mapped_view(), d["N"]._mapped_view())
                return self._run_workspace(ws, n, seed, tau, chunks, count)
        if _owned:
            XC = CNT
        else:
            SID, XC, N = self._own(SID, CNT, N)
        n = len(N)
        with self._workspace_lock:
            ws = self._workspace_for(n, count)
            d = ws["arrays"]
            self._write_array(d["SID"], SID, transpose=(not use_aosoa and "SID" in tr))
            self._write_array(d["XC"], XC, transpose=(not use_aosoa and "XC" in tr))
            self._write_array(d["N"], N)
            return self._run_workspace(ws, n, seed, tau, chunks, count)

    def _run_workspace(self, ws, n, seed, tau, chunks, count):
        be, rm, m, C, tr = self.backend, self.rm, self.m, self.C, self._tr
        d = ws["arrays"]
        use_aosoa = bool(getattr(self._kernels, "use_aosoa", False))
        dSID, dXC, dN = d["SID"], d["XC"], d["N"]
        dS, dEV, dMX, dC = d["S"], d["EV"], d["MX"], d["CNT"]

        self._write_array(dS, seeds_for(n, seed))
        self._zero_array(dEV, n, np.int64)
        self._zero_array(dMX, n, np.uint64)
        if count:
            self._zero_array(dC, (n, m.nr), np.int32)
        blocks = (n + self.tpb - 1) // self.tpb

        def scalars(chunk_tau, count_flag):
            return {"ns": m.ns, "P": rm.P, "R": rm.R, "W": self.W, "use_bm": self.use_bm,
                    "hmask": self.hmask, "C": C, "invs": np.float32(self.invs),
                    "tau": float(chunk_tau), "do_count": int(count_flag), "nwalkers": n}

        if use_aosoa:
            init_arrays = dict(SID=dSID, XC=dXC, SLAB=d["SLAB"], N=dN)
            arrays = dict(SID=dSID, XC=dXC, SLAB=d["SLAB"], N=dN, S=dS, EV=dEV, MX=dMX, CNT=dC)
        else:
            dSLOT, dM, dD, dCUM, dBM = d["SLOT"], d["M"], d["D"], d["CUM"], d["BM"]
            init_arrays = dict(SID=dSID, XC=dXC, SLOT=dSLOT, M=dM, D=dD, BM=dBM, N=dN)
            arrays = dict(SID=dSID, XC=dXC, SLOT=dSLOT, M=dM, D=dD, CUM=dCUM, BM=dBM, N=dN,
                          S=dS, EV=dEV, MX=dMX, CNT=dC)

        if hasattr(self._kernels, "launch_init_and_walk"):
            t0 = time.perf_counter()
            self._kernels.launch_init_and_walk(blocks, self.tpb, init_arrays, arrays,
                                               scalars(tau / chunks, count), chunks=chunks)
            be.synchronize()
            dt = time.perf_counter() - t0
            t_init = 0.0
        else:
            be.synchronize()
            t0 = time.perf_counter()
            self._kernels.launch_init(blocks, self.tpb, init_arrays, scalars(tau / chunks, count))
            t_init = time.perf_counter() - t0
            t0 = time.perf_counter()
            if chunks > 1 and hasattr(self._kernels, "launch_walk_chunks"):
                self._kernels.launch_walk_chunks(blocks, self.tpb, arrays, scalars(tau / chunks, count), chunks)
            else:
                for _ in range(chunks):
                    self._kernels.launch_walk(blocks, self.tpb, arrays, scalars(tau / chunks, count))
            be.synchronize()
            dt = time.perf_counter() - t0

        can_take = (be.name == "metal" and (not self.reuse_workspace or count))

        def get(name, arr):
            trans = (not use_aosoa and name in tr)
            if not trans:
                if can_take and hasattr(arr, "take_host"):
                    return arr.take_host()
                return arr.copy_to_host()
            if hasattr(arr, "_mapped_view"):
                mv = arr._mapped_view()
                out = np.empty((mv.shape[1], mv.shape[0]), mv.dtype)
                _transpose_into_2d(mv, out)
                return out
            return np.ascontiguousarray(arr.copy_to_host().T)

        take1d = (lambda a: a.take_host()) if can_take else (lambda a: a.copy_to_host())
        EV = take1d(dEV)
        N1 = take1d(dN)
        MX = take1d(dMX)
        CN = take1d(dC) if count else np.zeros((1, 1), np.int32)
        flag = flag_of(EV)
        return {"SID": get("SID", dSID).astype(np.int32, copy=False), "CNT": get("XC", dXC), "N": N1,
                "events": EV, "max_total": MX, "counts": CN, "seconds": dt,
                "init_seconds": t_init, "flag": flag, "present_max": int(N1.max()) if n else 0}

    def _inplace_scratch(self, n):
        """Persistent Metal scratch buffers (StorageModePrivate for GPU-only state) of capacity >= n."""
        sc = getattr(self, "_metal_scratch", None)
        if sc is not None and sc["cap"] >= n:
            return sc
        cap = max(int(n), 256)
        if sc is not None:
            cap = max(cap, int(sc["cap"] * 1.25))
        be, rm, tr = self.backend, self.rm, self._tr
        use_aosoa = bool(getattr(self._kernels, "use_aosoa", False))
        alloc_scratch = getattr(be, "scratch_array", be.device_array)
        dS = be.device_array(cap, np.uint64)
        dEV = be.device_array(cap, np.int64)
        dMX = be.device_array(cap, np.uint64)
        dCNT = be.device_array((1, 1), np.int32)
        sc = {
            "cap": cap, "use_aosoa": use_aosoa,
            "S": dS, "EV": dEV, "MX": dMX, "CNT": dCNT,
            "S_v": dS._mapped_view(), "EV_v": dEV._mapped_view(), "MX_v": dMX._mapped_view(),
        }
        if use_aosoa:
            ntiles = (cap + 31) // 32
            slab_bytes = max(ntiles * int(self._kernels.tile_stride), 128)
            sc["SLAB"] = alloc_scratch((slab_bytes,), np.uint8)
        else:
            slot_dt = getattr(self._kernels, "slot_dtype", self.slot_dtype)
            bm_cols = getattr(self._kernels, "bm_cols", rm.P * self.W)
            bm_dt = getattr(self._kernels, "bm_dtype", np.uint64)
            n_diag = getattr(self._kernels, "n_diag", rm.R)
            nc = cum_columns(self.rules, rm.R)
            shape = lambda name, k: (k, cap) if name in tr else (cap, k)
            sc["SLOT"] = alloc_scratch(shape("SLOT", self.map_len), slot_dt)
            sc["M"] = alloc_scratch(shape("M", rm.P), np.int64)
            sc["D"] = alloc_scratch(shape("D", n_diag), np.int64)
            sc["CUM"] = alloc_scratch(shape("CUM", nc) if nc else (1, 1), np.uint64)
            sc["BM"] = alloc_scratch(shape("BM", bm_cols) if self.use_bm else (1, 1), bm_dt)
        self._metal_scratch = sc
        return sc

    def run_metal_slots_inplace(self, dSID, dXC, dN, n, seed, tau, chunks=1):
        """Zero-copy unified-memory Metal segment on row-major (dSID, dXC, dN) slot buffers."""
        use_aosoa = bool(getattr(self._kernels, "use_aosoa", False))
        assert use_aosoa or ("SID" not in self._tr and "XC" not in self._tr), (
            "run_metal_slots_inplace requires AoSoA or row-major SID/XC"
        )
        assert self.state == "lean", "run_metal_slots_inplace requires state='lean'"
        n = int(n)
        if self.order == "count" and n > 0:
            _sort_slots(dSID._mapped_view()[:n], dXC._mapped_view()[:n], dN._mapped_view()[:n])
        with self._workspace_lock:
            sc = self._inplace_scratch(n)
            sc["S_v"][:n] = seeds_for(n, seed)
            sc["EV_v"][:n] = 0
            sc["MX_v"][:n] = 0
            blocks = (n + self.tpb - 1) // self.tpb
            scal = {"ns": self.m.ns, "P": self.rm.P, "R": self.rm.R, "W": self.W, "use_bm": self.use_bm,
                    "hmask": self.hmask, "C": self.C, "invs": np.float32(self.invs),
                    "tau": float(tau / chunks), "do_count": 0, "nwalkers": n}
            if use_aosoa:
                init_arrs = dict(SID=dSID, XC=dXC, SLAB=sc["SLAB"], N=dN)
                walk_arrs = dict(SID=dSID, XC=dXC, SLAB=sc["SLAB"], N=dN,
                                 S=sc["S"], EV=sc["EV"], MX=sc["MX"], CNT=sc["CNT"])
            else:
                init_arrs = dict(SID=dSID, XC=dXC, SLOT=sc["SLOT"], M=sc["M"],
                                 D=sc["D"], BM=sc["BM"], N=dN)
                walk_arrs = dict(SID=dSID, XC=dXC, SLOT=sc["SLOT"], M=sc["M"],
                                 D=sc["D"], CUM=sc["CUM"], BM=sc["BM"], N=dN,
                                 S=sc["S"], EV=sc["EV"], MX=sc["MX"], CNT=sc["CNT"])
            t0 = time.perf_counter()
            if hasattr(self._kernels, "launch_init_and_walk"):
                self._kernels.launch_init_and_walk(blocks, self.tpb, init_arrs, walk_arrs, scal, chunks=chunks)
            else:
                self._kernels.launch_init(blocks, self.tpb, init_arrs, scal)
                for _ in range(chunks):
                    self._kernels.launch_walk(blocks, self.tpb, walk_arrs, scal)
            dt = time.perf_counter() - t0
            ev = sc["EV_v"][:n]
            n_v = dN._mapped_view()[:n]
            return {"events": ev, "max_total": sc["MX_v"][:n], "seconds": dt, "init_seconds": 0.0,
                    "flag": flag_of(ev), "present_max": int(n_v.max()) if n else 0}


# ----------------------------------------------------------------------------- helpers used by the benchmarks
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
