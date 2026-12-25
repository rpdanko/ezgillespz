"""
gstore - the graph store: exact network-free simulation of rule-based models whose rules are local, on the CPU and
the GPU, walker for walker. It runs multivalent binding through the gel point (TLBR-type gelation), where a species
dictionary cannot: a gel is one species that changes at every event.

What it samples is the local-rules continuous-time Markov chain (BioNetGen's network-free semantics): images of reactant
patterns counted as maps on the reaction centre at k_r / g_r (g_r = rbengine's centre_group), a two-pattern rule
joining two DIFFERENT complexes, its count M1 M2 - D_r. The store keeps, per walker, a labelled site graph - each
component's state and bond partner, each molecule's complex - and per pattern the list of its images, so a rule's
rate is an integer count times its fixed-point constant (the same krate / block scan / OVERFLOW rule as the other
kernels) and an event's cost does not grow with the number of species.

The class it runs (anything else is refused when the model is compiled, by name, with the reason):
  * molecule types: any number of components, repeated names allowed (L(r,r,r)); states and bond sites.
  * reactant patterns: ONE molecule with tests on its own components, or ONE bond (two molecules joined by exactly
    one bond, tests at each end); operations bond / unbond / state on the reaction centre only.
  * seeds: single free molecules, not fixed (the molecule pool is static).
  * refused: creating or deleting molecules or species, 3+ molecules or 2+ bonds in a pattern, ring closure / ring
    opening, functional or non-elementary rate laws, include / exclude, product checks, DeleteMolecules.
  Under these rules every reachable state is a forest and every unbinding splits a complex.

One event: the rule by the fixed-point cumulative sum; one image uniformly for a one-pattern rule; for a two-pattern
rule, rejection in selection - draw a from p1's images and b from p2's, accept iff different complexes - which is
exact whatever the number of trials (the trial count is a stopping time); after JMAX trials an exact direct sampler
(pair_exact) takes over. A bond merges two complexes (the smaller relabelled); an unbond runs an interleaved search
from the two ends to find the smaller piece. Then the images of the touched molecules and their neighbours are
re-tested and the rates recomputed. Words per event: 1 (clock) + 1 (rule) + 1 or 2J (choice), J the trials (2 more
past JMAX).

GPU = CPU: one kernel source (KSRC) compiled by numba for the CPU (prange over walkers) and by numba.cuda for the
GPU; integer arithmetic, splitmix64, the integer -ln clock; the same seeds give the same walkers on both, bit for
bit (tests/test_gstore.py, benchmarks/repro_hash.py). Variants compiled in: `coop` (GPU: a connectivity search over
BUD = GSTORE_BUD molecules, default 64, is finished by the walker's whole warp), `uf` (union-find complexes), `leaf`,
`delta`; all but `delta` leave every state array the law is about identical to `base`.

    from ezgillespz.nf import gstore
    gm = gstore.GStoreModel("ft_tlbr.xml")                   # BioNetGen XML (writeXML)
    e = gstore.Engine(gm, n=4096, seed=1, device="gpu")      # variant: base+coop on the GPU, base on the CPU
    e.run(100.0)                                            # advance every walker by 100 time units
    e.largest(), e.bonds(), e.complexes(), e.flags()

examples/11_gelation_tlbr.py is the minimal example; docs/RESULTS.md has the speed table.
"""
VERSION = "gstore 6 (30 Oct 2026): BioNetGen XML input on the package's rbengine (XmlRules); KSRC unchanged from gstore 5; gstore 5 (30 Oct 2026): exact fallback at JMAX - the pair-rejection loop hands over to pair_exact instead of flagging BADSEL (release condition 2a); trajectories that accept within JMAX unchanged bit for bit; gstore 4 (30 Oct 2026): compact image lists - IMG / IPOS span only the sites of each pattern's centre class (README item 3; 2 x P x NM x NC int32 -> 2 x sum |class(p)|); every list keeps its contents and order, so walkers are bit for bit gstore 3's (KSRC changed); gstore 3 (30 Oct 2026): variant `coop` - a connectivity search over BUD molecules is parked and finished by the walker's whole warp (README item 4; base unchanged, KSRC unchanged); gstore 2 (30 Oct 2026): CPU kernels compiled with numba's NRT off (no array refcounting: KSRC unchanged, bit-identical, 1.7-2.3x per event); gstore 1 (29 Oct 2026): labelled site-graph store for local rules (v1a: bond/unbond/state, static molecule pool); prototype"
# CPU only. The kernel allocates nothing, so numba's reference counting (NRT) is pure overhead: with it on, every
# call to a helper that takes arrays increfs / decrefs each array with a locked atomic (~120 call sites in `match`
# alone, ~150 in `walk`): about half of the per-event time at small molecule counts (check_nrt.py). CUDA has no
# NRT. GSTORE_NRT=1 restores it, for the A/B only.

import copy
import hashlib
import math
import os
import sys

import numpy as np

NRT = os.environ.get("GSTORE_NRT", "0") == "1"   # see VERSION: CPU kernels compile with refcounting off
BUD = int(os.environ.get("GSTORE_BUD", "64"))     # coop: molecules a search may scan inline before it is parked
C_EV, C_DONE, C_PARK, C_NULL, C_THIN = 0, 1, 2, 3, 7  # coop: step() / resume() codes; C_THIN = Lewis-Shedler thinning null

from ezgillespz.nf import rbengine as rbe                                  # the package's own reader
from ezgillespz.nf import rule_kernel as rk                                # the package's primitives, unchanged
from ezgillespz.species_kernel import _mulhi, _mix, _nlog, U, F, T, GAMMA, S40, UZERO, U1, LIMIT, OVERFLOW
PNONE = U((1 << 64) - 1)                              # thinning sentinel: p_acc == 1 (skip uniform draw)

I64 = np.int64
I32 = np.int32
BLK = rk.INCR_BLOCK
BADSEL = rk.BADSEL
# Trials in the pair-rejection loop before the exact fallback (pair_exact) takes over; the loop terminates
# a.s., so the cap only bounds the work. GSTORE_JMAX overrides it - for the fallback's own check only.
JMAX = int(os.environ.get("GSTORE_JMAX", str(1 << 24)))

P_MOL, P_BOND = 0, 1                 # pattern kinds
A_NONE, A_BOND, A_UNBOND = 0, 1, 2   # what a rule does to the graph
OP_STATE, OP_BOND, OP_UNBOND = 1, 2, 3
BK_ANY, BK_FREE, BK_BOUND = 0, 1, 2


_KENV = {"U": U, "U1": U1, "UZERO": UZERO, "mulhi": _mulhi}
exec(rk.KRATE_SRC, _KENV)
krate_py = _KENV["krate"]            # the kernel fixed-point rate, un-jitted: what the checks compare against


class Refused(ValueError):
    """The rules block is outside the class the graph store runs; the message names the construct."""


def _ptr(ls):
    out = [0]
    for x in ls:
        out.append(out[-1] + len(x))
    return out


def _flat(ls):
    return [q for x in ls for q in x] or [0]


def _bond_kind(b):
    if b in ("0", 0, None):
        return BK_FREE
    if b == "+":
        return BK_BOUND
    if b == "?":
        return BK_ANY
    if isinstance(b, tuple) and b[0] == "b":
        return BK_BOUND
    raise Refused("graph store: bond specification %r" % (b,))


# ---------------------------------------------------------------------------------------------------- model input
class _RuleRow:
    """What a script reads of a rule: name, rate ("const", k), order."""
    __slots__ = ("name", "rate", "order")

    def __init__(self, name, k, order):
        self.name, self.rate, self.order = name, ("const", float(k)), int(order)


class XmlRules:
    """A BioNetGen XML model (writeXML) as gstore's input, through the package's own reader (rbengine.Model): rate
    constants evaluated from the parameters with the package's bng_expr, seed amounts rounded to integers (x amount),
    and the rbengine rule objects handed to GStoreModel directly.

    scaled(S, kfx): every seed amount x S and every two-reactant rate constant x kfx / S, for the size scans."""

    def __init__(self, path, amount=1.0, name=None):
        m = rbe.Model(path)
        bad = list(m.unsupported)
        for r in m.rules:
            if getattr(r, "product_checks", None):
                bad.append("include/exclude_products (rule %s)" % r.name)
        if bad:
            raise Refused("graph store: %s is outside the local-rules class: %s" % (os.path.basename(path), sorted(set(bad))))
        try:
            from ezgillespz import bng_expr as bx
        except ImportError:
            bx = None
        env = {}
        for k, v in m.params.items():
            try:
                env[k] = float(v)
            except (TypeError, ValueError):
                if bx is None:
                    raise Refused("graph store: parameter %s = %r needs the package's bng_expr" % (k, v))
                t = bx.parse(str(v), lambda nm, called: ("num", float(env[nm])) if nm in env else None)
                if t[0] != "num":
                    raise Refused("graph store: cannot evaluate parameter %s = %r" % (k, v))
                env[k] = float(t[1])

        def number(text):
            try:
                return float(text)
            except (TypeError, ValueError):
                if str(text) in env:
                    return env[str(text)]
                return float(bx.parse(str(text), lambda nm, c: ("num", env[nm]) if nm in env else None)[1])
        self.path = path
        self.name = name or os.path.splitext(os.path.basename(path))[0]
        self.model_id = "%s xml %s" % (self.name, hashlib.md5(open(path, "rb").read()).hexdigest()[:12])
        self.molecules = [(t, tuple((n, tuple(sts)) for n, sts in comps)) for t, comps in m.mol_types.items()
                          if t != rbe.SOURCE]
        self._seed_rows = []                       # (text, mols, bonded, amount, fixed)
        for cx, conc, _ in m.seeds:
            if cx.mols and cx.mols[0][0] == rbe.SOURCE:
                continue
            text = rbe.to_bngl(cx)
            mols = [(t, [(cn, st, "0" if pr is None else "+") for cn, st, pr in comps]) for t, comps in cx.mols]
            bonded = any(pr is not None for _, comps in cx.mols for _, _, pr in comps)
            self._seed_rows.append((text, mols, bonded, int(round(number(conc) * amount)), text in m.fixed))
        self._rb = []
        for r in m.rules:
            rr = copy.copy(r)
            rr.k = number(r.k) if r.k is not None else 0.0
            # The XML's symmetry_factor is not used, as the package's engines do not use it (rbengine.rule_automorphisms:
            # BioNetGen writes 0.5 on BOTH directions of a symmetric rule, but the reverse direction's reactions carry
            # no factor 0.5); the symmetry is rule.centre_group's, g_r, which GStoreModel divides k by.
            rr.symmetry_factor = 1.0
            self._rb.append(rr)

    @property
    def seeds(self):
        return [(t, n, fx) for t, _, _, n, fx in self._seed_rows]

    @property
    def rules(self):
        return [_RuleRow(r.name, r.k, 0 if getattr(r, "source", False) else len(r.reactants)) for r in self._rb]

    def seed_patterns(self):
        return list(self._seed_rows)

    def _rb_objects(self):
        return list(self._rb)

    def validate(self):
        return self

    def scaled(self, S=1, kfx=1.0):
        out = copy.copy(self)
        out._seed_rows = [(t, ms, b, int(round(n * S)), fx) for t, ms, b, n, fx in self._seed_rows]
        out._rb = []
        for r in self._rb:
            rr = copy.copy(r)
            if len(r.reactants) == 2 and not getattr(r, "source", False):
                rr.k = r.k * kfx / S
            out._rb.append(rr)
        if S != 1 or kfx != 1.0:
            out.model_id = "%s S %g kfx %g" % (self.model_id, S, kfx)
        return out


# ---------------------------------------------------------------------------------------------------- compile
class GStoreModel:
    """The tables of one local rules block (the module docstring has the class). bits: the fixed-point scale; by
    default from rate_bound (an upper bound on any walker's total rate per time unit)."""

    def __init__(self, R, rate_bound=1.0e6, bits=None):
        """R: a BioNetGen XML path or an XmlRules. `self.source` keeps the XmlRules (its .rules / .seeds)."""
        if isinstance(R, str):
            R = XmlRules(R)
        if isinstance(R, XmlRules):
            self.source, self.name, self.model_id = R, R.name, R.model_id
        else:
            raise Refused("graph store: the model must be local rules given as BioNetGen XML or an XmlRules; got %s"
                          % type(R).__name__)
        self._types(R)
        self._rules(R)            # rules first: a model outside the class is refused before its pool is built
        self._seeds(R)
        if bits is None:
            bits = 62 - 16 - int(math.ceil(math.log2(max(rate_bound, 2.0))))
        self.bits = int(bits)
        self.K, self.SH, self.L, self.rounding = rk.rule_constants(self.k_eff, self.bits)
        self.invs = F(2.0 ** -self.bits)
        self._tables()

    # .................................................................... types and the molecule pool
    def _types(self, R):
        self.tnames = [t for t, _ in R.molecules]
        self.ti = {t: q for q, t in enumerate(self.tnames)}
        self.comps = {t: [(c, list(st)) for c, st in comps] for t, comps in R.molecules}
        self.NC = max([len(self.comps[t]) for t in self.tnames] + [1])
        names = sorted({c for t in self.tnames for c, _ in self.comps[t]})
        self.ni = {c: q for q, c in enumerate(names)}
        for t in self.tnames:
            for c, st in self.comps[t]:
                if len(st) > 63:
                    raise Refused("graph store: component %s of %s has more than 63 states" % (c, t))

    def _seeds(self, R):
        mt, st0 = [], []
        rows = [(text, mols, bonded, n, fx) for text, mols, bonded, n, fx in R.seed_patterns()]
        for text, mols, bonds, n, fx in rows:
            if int(n) == 0:                     # BNG2 lists every network species after generate_network (sweep 1 Dec L6b)
                continue
            if fx:
                raise Refused("graph store: seed %s is fixed (a clamped species: the pool is static here)" % text)
            if len(mols) != 1 or bonds:
                raise Refused("graph store: seed %s is a complex of %d molecules (v1a seeds one free molecule)" % (text, len(mols)))
            t, comps = mols[0]
            if len(comps) != len(self.comps[t]):
                raise Refused("graph store: seed %s must list every component of %s" % (text, t))
            row = np.zeros(self.NC, np.int8)
            # components by name, in order among equal names: BNG2's XML lists a species' components sorted by name,
            # the molecule type keeps the declared order (sweep 1 Dec L2: reading by position seeded A(x~P,y~U) as
            # A(y~P,x~U) on a type A(y,x))
            free = [c for c, _ in self.comps[t]]
            for q0, (cn, sv, b) in enumerate(comps):
                if _bond_kind(b) != BK_FREE:
                    raise Refused("graph store: seed %s has a bonded component (v1a seeds free molecules)" % text)
                if cn not in free:
                    raise Refused("graph store: seed %s: %s has no (further) component %s" % (text, t, cn))
                q = free.index(cn)
                free[q] = None
                sts = self.comps[t][q][1]
                if sv is not None:
                    if sv not in sts:
                        raise Refused("graph store: seed %s: state %s not of %s" % (text, sv, cn))
                    row[q] = sts.index(sv)
            if int(n) < 0:
                raise Refused("graph store: seed %s has a negative amount (%d)" % (text, int(n)))
            mt.append((self.ti[t], int(n))); st0.append(row)
        nm = sum(n for _, n in mt)
        if not nm:
            raise Refused("graph store: no seed molecules")
        # A walker holds every molecule, and a site index (molecule x NC + component) is an int32 in PR / IMG / IPOS:
        # bound it before anything of that size is built (review of 6 Dec 2026: a seed of 1.2e10 molecules ran a
        # per-molecule Python loop here that never returned).
        if nm * self.NC >= (1 << 31):
            raise Refused("graph store: %d seed molecules x %d components passes the int32 site index (2^31): scale the "
                          "seed amounts down (XmlRules.scaled) or use the lazy engine (ezgillespz.nf.lazy_model) if the "
                          "model does not gel" % (nm, self.NC))
        reps = [n for _, n in mt]
        self.mtype = np.repeat(np.array([t for t, _ in mt], I32), reps)
        self.NM = int(nm)
        self.st0 = np.ascontiguousarray(np.repeat(np.array(st0, np.int8).reshape(len(mt), self.NC), reps, axis=0)
                                        .reshape(self.NM * self.NC))
        self.NSITE = self.NM * self.NC

    # .................................................................... patterns
    def _pattern(self, rname, P, centre):
        """(key, the centre's (molecule, component) per end, in end order) for one reactant pattern; centre: the
        rsites (p, i, c) of this pattern."""
        if len(P.mols) == 1 and not P.bonds:
            kind = P_MOL
        elif len(P.mols) == 2 and len(P.bonds) == 1:
            kind = P_BOND
        elif len(P.mols) >= 2 and not P.bonds:
            raise Refused("graph store: rule %s - a disconnected reactant pattern (ring closure is v1b)" % rname)
        elif len(P.mols) > 2:
            raise Refused("graph store: rule %s - a reactant pattern with %d molecules (v1a: 1, or 2 joined by one bond)" % (rname, len(P.mols)))
        else:
            raise Refused("graph store: rule %s - a reactant pattern with %d bonds (v1a: at most one)" % (rname, len(P.bonds)))
        if kind == P_MOL:
            if len(centre) != 1:
                raise Refused("graph store: rule %s - a one-molecule pattern whose reaction centre is %d components (v1a: one)" % (rname, len(centre)))
            order = [(0, centre[0][2])]
        else:
            (i0, c0), (i1, c1) = P.bonds[0]
            if sorted((c[1], c[2]) for c in centre) != sorted([(i0, c0), (i1, c1)]):
                raise Refused("graph store: rule %s - a bond pattern whose reaction centre is not the bond's two ends" % rname)
            order = [(i0, c0), (i1, c1)]
        tab = []
        for (mi, ci) in order:
            t, comps = P.mols[mi]
            cn, sv, b = comps[ci]
            tt = self.ti[t]
            if cn not in dict(self.comps[t]):
                raise Refused("graph store: rule %s - %s has no component %s" % (rname, t, cn))
            sm = self._smask(rname, t, cn, sv)
            bk = BK_BOUND if kind == P_BOND else _bond_kind(b)
            ctx = {}
            for cj, (cn2, sv2, b2) in enumerate(comps):
                if cj == ci:
                    continue
                e = (self._smask(rname, t, cn2, sv2), _bond_kind(b2))
                if cn2 in ctx and ctx[cn2][0] != e:
                    raise Refused("graph store: rule %s - two context components named %s with different tests in one pattern molecule" % (rname, cn2))
                ctx[cn2] = (e, ctx.get(cn2, (e, 0))[1] + 1)
            tab.append((tt, self.ni[cn], sm, bk, tuple(sorted((self.ni[k], v[0][0], v[0][1], v[1]) for k, v in ctx.items()))))
        key = (kind,) + tuple(tab)
        return key, order

    def _smask(self, rname, t, cn, sv):
        sts = dict(self.comps[t])[cn]
        if sv is None:
            return (1 << max(len(sts), 1)) - 1
        if sv not in sts:
            raise Refused("graph store: rule %s - state %s not of %s(%s)" % (rname, sv, t, cn))
        return 1 << sts.index(sv)

    # .................................................................... rules
    def _rules(self, R):
        rb = R._rb_objects()
        bad = [r.name for r in rb if not (float(r.k) >= 0.0 and math.isfinite(float(r.k)))]
        if bad:                                    # never a raw math error from the constants 
            raise Refused("graph store: rule(s) %s have a negative or non-finite rate constant" % ", ".join(bad))
        rb = [r for r in rb if float(r.k) > 0.0]   # a rule with rate constant 0 never fires: dropped, as lazy_model does
        if not rb:                                 # (rule_constants(0) raised 'math domain error')
            raise Refused("graph store: no rule with a nonzero rate constant")
        self.rb, self.rule_names = rb, [r.name for r in rb]
        self.pkeys, self.pats, self.prep = [], {}, []
        self.r_pat, self.r_npat, self.r_act, self.cent, self.ops, self.nprod, self.r_bop = [], [], [], [], [], [], []
        k_eff = []
        for r in rb:
            nm = r.name
            if r.ratelaw.get("type") != "Ele" or r.ratelaw.get("totalrate"):
                raise Refused("graph store: rule %s - rate law %s (elementary only; functional rates are not in v1a)" % (nm, r.ratelaw.get("type")))
            if r.include or r.exclude or getattr(r, "product_checks", None) or r.delete_molecules:
                raise Refused("graph store: rule %s - include / exclude / product checks / DeleteMolecules" % nm)
            if r.symmetry_factor != 1.0:
                raise Refused("graph store: rule %s - symmetry factor %s (1 only)" % (nm, r.symmetry_factor))
            if r.new_mols:
                raise Refused("graph store: rule %s - makes a molecule (`new`): v1b, the molecule pool is static in v1a" % nm)
            if getattr(r, "source", False) or not r.reactants:
                raise Refused("graph store: rule %s - synthesis from nothing: v1b, the molecule pool is static in v1a" % nm)
            for x in r.centre:
                if not (isinstance(x, tuple) and len(x) == 3 and all(isinstance(v, int) for v in x)):
                    raise Refused("graph store: rule %s - deletes a molecule or a species (%r): v1b, the molecule pool is static in v1a" % (nm, x))
            if len(r.reactants) not in (1, 2):
                raise Refused("graph store: rule %s - %d reactant patterns (1 or 2)" % (nm, len(r.reactants)))
            slots, cents = [], []
            for pi, P in enumerate(r.reactants):
                cen = [x for x in r.centre if x[0] == pi]
                if not cen:
                    raise Refused("graph store: rule %s - reactant pattern %d has no reaction centre" % (nm, pi))
                key, order = self._pattern(nm, P, cen)
                if key not in self.pats:
                    self.pats[key] = len(self.pkeys); self.pkeys.append(key); self.prep.append((P, order))
                slots.append(self.pats[key])
                cents.append(order)
            # the rule's centre elements, as (slot, end)
            jof, cj = {}, []
            for pi, order in enumerate(cents):
                for e, (mi, ci) in enumerate(order):
                    jof[(pi, mi, ci)] = len(cj); cj.append((pi, e))
            ops, nb, nu = [], 0, 0
            for op in r.ops:
                if op[0] == "add":
                    for s in (op[1], op[2]):
                        if tuple(s) not in jof:
                            raise Refused("graph store: rule %s - bonds a site outside its reaction centre" % nm)
                    ops.append((OP_BOND, jof[tuple(op[1])], jof[tuple(op[2])])); nb += 1
                elif op[0] == "del":
                    for s in (op[1], op[2]):
                        if tuple(s) not in jof:
                            raise Refused("graph store: rule %s - unbonds a site outside its reaction centre" % nm)
                    ops.append((OP_UNBOND, jof[tuple(op[1])], jof[tuple(op[2])])); nu += 1
                elif op[0] == "state":
                    if tuple(op[1]) not in jof:
                        raise Refused("graph store: rule %s - changes the state of a site outside its reaction centre" % nm)
                    pi, mi, ci = op[1]
                    t, comps = r.reactants[pi].mols[mi]
                    cn = comps[ci][0]
                    sts = dict(self.comps[t])[cn]
                    if op[2] not in sts:
                        raise Refused("graph store: rule %s - state %s not of %s(%s)" % (nm, op[2], t, cn))
                    ops.append((OP_STATE, jof[tuple(op[1])], sts.index(op[2])))
                else:
                    raise Refused("graph store: rule %s - operation %r" % (nm, op[0]))
            if nb + nu > 1:
                raise Refused("graph store: rule %s - %d bond and %d unbond operations (v1a: one, or neither)" % (nm, nb, nu))
            act = A_BOND if nb else (A_UNBOND if nu else A_NONE)
            if act == A_BOND:
                if len(r.reactants) != 2:
                    raise Refused("graph store: rule %s - a bond rule with one reactant pattern (ring closure): v1b" % nm)
                if len(r.products) != 1:
                    raise Refused("graph store: rule %s - a bond rule with %d product patterns (1: the merged complex)" % (nm, len(r.products)))
            if act == A_UNBOND:
                if len(r.reactants) != 1 or self.pkeys[slots[0]][0] != P_BOND:
                    raise Refused("graph store: rule %s - an unbond rule whose reactant is not one bond pattern" % nm)
                if len(r.products) != 2:
                    raise Refused("graph store: rule %s - an unbond rule with %d product patterns (ring opening is v1b)" % (nm, len(r.products)))
            if act == A_NONE and len(r.reactants) == 2:
                raise Refused("graph store: rule %s - two reactant patterns and no bond operation" % nm)
            self.r_pat.append((slots + [slots[0]])[:2])
            self.r_npat.append(len(r.reactants))
            self.r_act.append(act)
            self.r_bop.append(next((q for q, o in enumerate(ops) if o[0] in (OP_BOND, OP_UNBOND)), 0))
            self.cent.append(cj)
            self.ops.append(ops)
            self.nprod.append(len(r.products))
            k_eff.append(float(r.k) / float(r.centre_group))
        self.R = len(rb)
        self.g = [float(r.centre_group) for r in rb]
        self.k_eff = np.array(k_eff, float)
        self.P = len(self.pkeys)

    # .................................................................... affected lists (README item 1)
    def _affected(self):
        """Which patterns an event can change the membership of, per rule - what `tstore` keeps in a_ptr / a_rule.
        A rule writes the bond status or the state of the component at each of its centre sites; a pattern reads
        its centre component's name plus its context names (both ends, for a bond pattern). So:
          at[r]  the patterns to re-test on a molecule the rule WROTE: those that read a name it writes, plus
                 every bond pattern when it makes or breaks a bond (the topology changed under them);
          an[r]  the patterns to re-test on a molecule that is merely BONDED to a written one: only bond patterns
                 can see the far end, so one-molecule patterns never need looking at - which is where most of the
                 saving is, since the dirty set is mostly neighbours.
        Conservative in both directions: it only ever adds patterns that cannot matter, never drops one that can."""
        reads, bondpat = [], []
        for p, key in enumerate(self.pkeys):
            nm = set()
            ends = (1, 2) if key[0] == P_BOND else (1,)
            for e in ends:
                nm.add(key[e][1])
                nm.update(c[0] for c in key[e][4])
            reads.append(nm)
            if key[0] == P_BOND:
                bondpat.append(p)
        self.at, self.an = [], []
        for r in range(self.R):
            wr, wb = set(), False
            for (code, j, b) in self.ops[r]:
                js = [j, b] if code in (OP_BOND, OP_UNBOND) else [j]   # a bond op writes BOTH of its sites
                for jj in js:
                    slot, end = self.cent[r][jj]
                    pk = self.pkeys[self.r_pat[r][slot]]
                    wr.add(pk[1 + end][1])
                if code in (OP_BOND, OP_UNBOND):
                    wb = True
            at = {p for p in range(self.P) if reads[p] & wr}
            an = {p for p in bondpat if (reads[p] & wr)}
            if wb:
                at |= set(bondpat)
                an |= set(bondpat)
            self.at.append(sorted(at))
            self.an.append(sorted(an))

    # .................................................................... flat tables
    def _tables(self):
        self._affected()
        R, P, NC = self.R, self.P, self.NC
        self.NB = (R + BLK - 1) // BLK
        c_name = -np.ones((len(self.tnames), NC), I32)
        t_nc = np.zeros(len(self.tnames), I32)
        for t, q in self.ti.items():
            t_nc[q] = len(self.comps[t])
            for c, (cn, _) in enumerate(self.comps[t]):
                c_name[q, c] = self.ni[cn]
        p_kind = np.zeros(P, I32)
        p_t = np.zeros((P, 2), I32); p_cn = np.zeros((P, 2), I32)
        p_sm = np.zeros((P, 2), U); p_bk = np.zeros((P, 2), I32)
        xp, xn, xs, xb, xq = [0], [], [], [], []
        for p, key in enumerate(self.pkeys):
            p_kind[p] = key[0]
            for e in range(2):
                tab = key[1 + e] if (key[0] == P_BOND or e == 0) else key[1]
                p_t[p, e], p_cn[p, e], p_sm[p, e], p_bk[p, e] = tab[0], tab[1], tab[2], tab[3]
                for (nid, sm, bk, q) in tab[4]:
                    xn.append(nid); xs.append(sm); xb.append(bk); xq.append(q)
                xp.append(len(xn))
        r_pat = np.array(self.r_pat, I32).reshape(R, 2)
        r_kind = np.array(self.r_npat, I32)
        r_act = np.array(self.r_act, I32)
        jp, js, je = [0], [], []
        for cj in self.cent:
            for (slot, end) in cj:
                js.append(slot); je.append(end)
            jp.append(len(js))
        op_, oc, o1, o2 = [0], [], [], []
        for ops in self.ops:
            for o in ops:
                oc.append(o[0]); o1.append(o[1]); o2.append(o[2])
            op_.append(len(oc))
        self.CMAX = max(len(c) for c in self.cent)
        self.DMAX = 2 * self.CMAX * (NC + 1) + 4
        # Compact image lists (gstore 4, README item 3). A pattern's image is the site of its centre (a bond
        # pattern's first end), which match() only accepts on molecule type p_t[p, 0] and component name
        # p_cn[p, 0]: a site CLASS. Site s gets its class s_cls[s] and its rank s_rank[s] among the sites of that
        # class (molecule order, then component order); pattern p's IMG / IPOS span its class's sites at p_off[p].
        # So IMG / IPOS are sum over p of |class(p)| per walker instead of P x NM x NC; the lists' contents and
        # order are unchanged (every write lands at the same list position), so walkers are bit for bit the old ones.
        cls, csize = {}, []
        s_cls = -np.ones(self.NSITE, I32)
        s_rank = -np.ones(self.NSITE, I32)
        for m in range(self.NM):
            t = int(self.mtype[m])
            for c in range(int(t_nc[t])):
                k = cls.setdefault((t, int(c_name[t, c])), len(cls))
                if k == len(csize):
                    csize.append(0)
                s_cls[m * NC + c] = k
                s_rank[m * NC + c] = csize[k]
                csize[k] += 1
        p_cls = -np.ones(P, I32)
        p_off = np.zeros(P + 1, I64)
        for p in range(P):
            k = cls.get((int(p_t[p, 0]), int(p_cn[p, 0])), -1)
            p_cls[p] = k
            p_off[p + 1] = p_off[p] + (csize[k] if k >= 0 else 0)
        self.NIMGS = int(p_off[P])                                  # image slots per walker (IMG and IPOS each)
        self.p_off_list = [int(x) for x in p_off]
        self.tab = dict(
            mtype=self.mtype, c_name=np.ascontiguousarray(c_name), t_nc=t_nc,
            p_kind=p_kind, p_t=np.ascontiguousarray(p_t), p_cn=np.ascontiguousarray(p_cn),
            p_sm=np.ascontiguousarray(p_sm), p_bk=np.ascontiguousarray(p_bk),
            x_ptr=np.array(xp, I32), x_name=np.array(xn or [0], I32), x_sm=np.array(xs or [0], U),
            x_bk=np.array(xb or [0], I32), x_q=np.array(xq or [0], I32),
            r_pat=r_pat, r_kind=r_kind, r_act=r_act, r_nprod=np.array(self.nprod, I32),
            r_bop=np.array(self.r_bop, I32),
            r_K=np.ascontiguousarray(self.K, U), r_sh=np.array(self.SH, I32), r_L=np.ascontiguousarray(self.L, U),
            j_ptr=np.array(jp, I32), j_slot=np.array(js or [0], I32), j_end=np.array(je or [0], I32),
            o_ptr=np.array(op_, I32), o_code=np.array(oc or [0], I32), o_a=np.array(o1 or [0], I32),
            o_b=np.array(o2 or [0], I32),
            at_ptr=np.array(_ptr(self.at), I32), at_pat=np.array(_flat(self.at), I32),
            an_ptr=np.array(_ptr(self.an), I32), an_pat=np.array(_flat(self.an), I32),
            at_msk=np.array([sum(1 << q for q in x) for x in self.at], U),
            an_msk=np.array([sum(1 << q for q in x) for x in self.an], U),
            s_cls=s_cls, s_rank=s_rank, p_cls=p_cls, p_off=p_off)

    def summary(self):
        kinds = {P_MOL: "molecule", P_BOND: "bond"}
        return ("%s: %d molecules (%s), %d components max, %d rules, %d patterns (%s); centre groups %s; "
                "fixed-point 2^%d, worst constant rounding %.2e"
                % (self.model_id, self.NM, " ".join("%s %d" % (t, int((self.mtype == q).sum())) for t, q in self.ti.items()),
                   self.NC, self.R, self.P, " ".join(kinds[k[0]] for k in self.pkeys),
                   ",".join("%g" % g for g in self.g), self.bits, self.rounding))


STATIC = ("mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q, "
          "r_pat, r_kind, r_act, r_nprod, r_bop, r_K, r_sh, r_L, j_ptr, j_slot, j_end, o_ptr, o_code, o_a, o_b, "
          "at_ptr, at_pat, an_ptr, an_pat, at_msk, an_msk, s_cls, s_rank, p_cls, p_off")
# IMG / IPOS (gstore 4): pattern p's list is IMG[w, p_off[p] : p_off[p] + NIMG[w, p]]; IPOS[w, p_off[p] + s_rank[s]]
# is site s's position in it (-1 absent). Read them through Engine.images / Engine.ipos_full, not by hand.
STATE = ("ST, PR, CX, CS, CM, MK, IMG, IPOS, NIMG, DD, CUM, LF, NLF, QQ, MKS, STM, DIR, SEL, JS, "
         "VIS, VMX, VHI, UPS, NCP, NMT")
DIMS = "NM, NC, P, R, NB, invs"

# Which arrays carry the state the law is about, which are scratch, and which are instrumentation. A variant that
# changes HOW the connectivity search runs (the leaf fast path, a budgeted or cooperative search) leaves the
# semantic arrays bit for bit identical and the scratch arrays different - the search consumes no random words and
# CX is only ever read through equality. "new = old" is therefore checked on SEMANTIC (check_gstore G6), while
# GPU = CPU for one variant is checked on everything (G5).
SEMANTIC = ("S, EV, MX, NUL, DRW, ST, PR, CX, CS, CM, MK, IMG, IPOS, NIMG, DD, CUM, LF, NLF")
SCRATCH = "QQ, MKS, STM, DIR, SEL, JS"
INSTRUMENT = "VIS, VMX, VHI, NCP, NMT"
# What the `uf` variant (O(1) merges, README item 3) may legitimately change: a complex's identity becomes an
# indirect slot, so the labels, the per-slot counts and the free list all differ. Everything the law is about -
# the molecular graph, the per-molecule counts, the image lists, D_r, the rates and the seed stream -
# must still be bit for bit identical, because the search consumes no random words and a label is only ever read
# through equality. That is a far stronger check than "same law" and it is what check_gstore G6 uses for `uf`.
SEMANTIC_NOLABEL = "S, EV, MX, NUL, DRW, ST, PR, MK, IMG, IPOS, NIMG, DD, CUM"
LABEL_ONLY = "CX, CS, CM, LF, NLF, UPS"

# Variants, compiled in as frozen globals (numba folds the branches away, so the base variant pays nothing):
#   leaf  - the leaf fast path in split_bfs (README item 1): a cut whose endpoint has no other bond needs no search
#   instr - count the molecules each connectivity search scans, per walker: total, the worst single event, and a
#           log2 histogram (README item 0). It changes the timing, so it is never on in a baseline measurement.
#   uf    - O(1) merges: a complex is an indirect slot with union by size, so a merge no longer walks the
#           smaller side (README item 3; measured at 50 % of searches and ~1/3 of all search work). Dead slots are
#           reclaimed by a sweep when the free list runs out, which is O(NM) and amortises to O(1) per merge.
#   delta - static affected lists plus membership DELTAS instead of strip-then-refill (README item 1): re-test
#           only the patterns the event can have changed, and touch a list only when membership actually flips.
#           It permutes the image lists, so it is "same law, different trajectories" , not new = old.
#   coop  - README item 4 (30 Oct): a search over BUD molecules is parked and the walker's warp finishes it with 32
#           lanes (GPU); on the CPU the same park / resume path with a one-thread finish. Every semantic array equals
#           base's (labels excepted with uf); see KSRC_COOP. Not combined with instr (it counts only inline searches).
VARIANTS = {}
for _lf in (0, 1):
    for _in in (0, 1):
        for _uf in (0, 1):
            for _dl in (0, 1):
                for _co in (0, 1):
                    if _co and _in:
                        continue
                    _n = "+".join(["base" if not _lf else "leaf"] + (["delta"] if _dl else [])
                                  + (["uf"] if _uf else []) + (["coop"] if _co else []) + (["instr"] if _in else []))
                    VARIANTS[_n] = (_lf, _in, _uf, _dl, _co)

# ---------------------------------------------------------------------------------------------------- the kernel source
_KSRC_TMPL = '''
def ctxok(i, m, excl, e0, e1, ST, PR, NC, mtype, c_name, t_nc, x_ptr, x_name, x_sm, x_bk, x_q):
    """The pattern end's context components on molecule m: for each name group, enough components of that name pass
    its test (the centre site `excl` excluded). Images are maps on the centre, so only existence is asked."""
    t = I64(mtype[m])
    nc = I64(t_nc[t])
    for e in range(e0, e1):
        want = I64(x_q[e])
        nid = I32(x_name[e])
        sm = x_sm[e]
        bk = I64(x_bk[e])
        got = I64(0)
        for c in range(nc):
            s = m * NC + c
            if s == excl:
                continue
            if c_name[t, c] != nid:
                continue
            if ((sm >> U(I64(ST[i, s]))) & U1) == UZERO:
                continue
            if bk == 1:
                if PR[i, s] >= 0:
                    continue
            elif bk == 2:
                if PR[i, s] < 0:
                    continue
            got += 1
            if got >= want:
                break
        if got < want:
            return 0
    return 1


def match(i, p, s, ST, PR, NC, mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk,
          x_ptr, x_name, x_sm, x_bk, x_q):
    """Is site s an image of pattern p? (the site of the centre component, or of a bond pattern's first end)"""
    m = s // NC
    c = s - m * NC
    t = I64(mtype[m])
    if t != I64(p_t[p, 0]):
        return 0
    if c_name[t, c] != p_cn[p, 0]:
        return 0
    if ((p_sm[p, 0] >> U(I64(ST[i, s]))) & U1) == UZERO:
        return 0
    bk = I64(p_bk[p, 0])
    if bk == 1:
        if PR[i, s] >= 0:
            return 0
    elif bk == 2:
        if PR[i, s] < 0:
            return 0
    if ctxok(i, m, s, I64(x_ptr[2 * p]), I64(x_ptr[2 * p + 1]), ST, PR, NC, mtype, c_name, t_nc,
             x_ptr, x_name, x_sm, x_bk, x_q) == 0:
        return 0
    if p_kind[p] == 1:
        s1 = I64(PR[i, s])
        if s1 < 0:
            return 0
        m1 = s1 // NC
        if m1 == m:
            return 0
        c1 = s1 - m1 * NC
        t1 = I64(mtype[m1])
        if t1 != I64(p_t[p, 1]):
            return 0
        if c_name[t1, c1] != p_cn[p, 1]:
            return 0
        if ((p_sm[p, 1] >> U(I64(ST[i, s1]))) & U1) == UZERO:
            return 0
        if ctxok(i, m1, s1, I64(x_ptr[2 * p + 1]), I64(x_ptr[2 * p + 2]), ST, PR, NC, mtype, c_name, t_nc,
                 x_ptr, x_name, x_sm, x_bk, x_q) == 0:
            return 0
    return 1


def cxof(i, m, CX, UPS):
    """The complex of molecule m. With UF a complex is an indirect SLOT: the molecule names a slot and slots are
    unioned by size, so a merge touches two slots instead of a whole side. Resolved with path halving and written
    back, so the chain stays short; without UF the label is the slot and this is one read."""
    if UF == 0:
        return I64(CX[i, m])
    a = I64(CX[i, m])
    while I64(UPS[i, a]) != a:
        g = I64(UPS[i, I64(UPS[i, a])])
        UPS[i, a] = I32(g)
        a = g
    CX[i, m] = I32(a)
    return a


def slot_free(i, CX, CS, UPS, LF, NLF, NCP, NM):
    """Reclaim the slots that merges killed: resolve every molecule to its live slot, then put every slot with no
    molecules on the free list and make it its own root again. O(NM), run only when the free list is empty, which
    is at most once per reclaimed slot - so O(1) per merge amortised. Deterministic, so GPU = CPU is unaffected."""
    for m in range(NM):
        cxof(i, m, CX, UPS)
    n = I64(0)
    for a in range(NM):
        UPS[i, a] = I32(a)
        if CS[i, a] == 0:
            LF[i, n] = I32(a)
            n += 1
    NLF[i] = I32(n)
    if INSTR == 1:
        NCP[i] += 1


def merge_uf(i, ra, rb, CX, CS, CM, DD, UPS, P, R, r_pat, r_kind):
    """Union two complexes by size, O(1): the smaller slot points at the bigger and its counts move across. The
    slot it leaves behind is dead until slot_free reclaims it - it must NOT go on the free list now, because
    molecules may still name it until they are next resolved."""
    small = ra
    big = rb
    if CS[i, ra] > CS[i, rb] or (CS[i, ra] == CS[i, rb] and ra < rb):
        small = rb
        big = ra
    for p in range(P):
        v = I64(CM[i, small * P + p])
        if v != 0:
            cm_add(i, small, p, -v, CM, DD, P, R, r_pat, r_kind)
            cm_add(i, big, p, v, CM, DD, P, R, r_pat, r_kind)
    CS[i, big] = CS[i, big] + CS[i, small]
    CS[i, small] = 0
    UPS[i, small] = I32(big)
    return big


def cm_add(i, lab, p, d, CM, DD, P, R, r_pat, r_kind):
    """CM[lab, p] += d, with D_r kept exact (D_r = sum over complexes of m1 m2)."""
    if d == 0:
        return
    cur = I64(CM[i, lab * P + p])
    for r in range(R):
        if r_kind[r] != 2:
            continue
        p1 = I64(r_pat[r, 0])
        p2 = I64(r_pat[r, 1])
        if p1 == p and p2 == p:
            DD[i, r] += d * (2 * cur + d)
        elif p1 == p:
            DD[i, r] += d * I64(CM[i, lab * P + p2])
        elif p2 == p:
            DD[i, r] += d * I64(CM[i, lab * P + p1])
    CM[i, lab * P + p] = I32(cur + d)


def pair_exact(i, s, r, p1, p2, IMG, CX, CM, DD, UPS, NIMG, NC, P, p_off):
    """The exact sampler the rejection loop falls back to at JMAX trials (the exact fallback). The valid ordered pairs of a two-pattern rule are (a, b), a an image of p1, b one of
    p2, in different complexes; a's share is w(a) = NIMG[p2] - CM[cx(a), p2] (a's own complex excluded - for a
    homotypic rule that excludes a itself), and the shares sum to NIMG[p1] NIMG[p2] - DD[r], the rule's own integer
    count. So: one draw picks a by its share over a scan of p1's list, one draw picks b uniformly among
    p2's images outside cx(a). Integers only; uniform over the valid pairs to multiply-shift's bias, as the rejection
    loop is. Two words. A walker that accepts within JMAX trials never comes here, so its trajectory is the
    same bit for bit as before the fallback existed."""
    n1 = I64(NIMG[i, p1])
    n2 = I64(NIMG[i, p2])
    W = n1 * n2 - I64(DD[i, r])
    o1 = I64(p_off[p1])
    o2 = I64(p_off[p2])
    s = s + GAMMA
    u = I64(mulhi(mix(s), U(W)))
    a = I64(-1)
    la = I64(-1)
    wa = I64(0)
    for k in range(n1):
        a = I64(IMG[i, o1 + k])
        la = cxof(i, a // NC, CX, UPS)
        wa = n2 - I64(CM[i, la * P + p2])
        if u < wa:
            break
        u -= wa
    s = s + GAMMA
    v = I64(mulhi(mix(s), U(wa)))
    bb = I64(-1)
    for k in range(n2):
        bb = I64(IMG[i, o2 + k])
        if cxof(i, bb // NC, CX, UPS) != la:
            if v == 0:
                break
            v -= 1
    return s, a, bb


def strip(i, m, ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD, UPS, NMT, NM, NC, P, R, r_pat, r_kind, mtype, t_nc, s_cls, s_rank, p_cls, p_off):
    """Remove every image owned by molecule m from the lists, by IPOS (never by a re-test). IMG / IPOS are compact
    (gstore 4, README item 3): pattern p's lists span only the sites of its centre's class, at p_off[p]; a site of
    another class can never be an image of p, so it is skipped (its full-layout IPOS entry was always -1)."""
    nc = I64(t_nc[I64(mtype[m])])
    lab = cxof(i, m, CX, UPS)
    for p in range(P):
        po = I64(p_off[p])
        pc = I32(p_cls[p])
        for c in range(nc):
            s = m * NC + c
            if s_cls[s] != pc:
                continue
            k = I64(IPOS[i, po + I64(s_rank[s])])
            if k < 0:
                continue
            n = I64(NIMG[i, p]) - 1
            last = I64(IMG[i, po + n])
            IMG[i, po + k] = I32(last)
            IPOS[i, po + I64(s_rank[last])] = I32(k)
            IMG[i, po + n] = -1
            IPOS[i, po + I64(s_rank[s])] = -1
            NIMG[i, p] = I32(n)
            if INSTR == 1:
                NMT[i, 1] += 1
            MK[i, m * P + p] = MK[i, m * P + p] - 1
            cm_add(i, lab, p, -1, CM, DD, P, R, r_pat, r_kind)


def fill(i, m, ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD, UPS, NMT, NM, NC, P, R, r_pat, r_kind,
         mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q, s_cls, s_rank, p_cls, p_off):
    """Test every (site of m, pattern) and add the images."""
    nc = I64(t_nc[I64(mtype[m])])
    lab = cxof(i, m, CX, UPS)
    for p in range(P):
        for c in range(nc):
            s = m * NC + c
            if INSTR == 1:
                NMT[i, 0] += 1
            if match(i, p, s, ST, PR, NC, mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk,
                     x_ptr, x_name, x_sm, x_bk, x_q) == 1:
                if INSTR == 1:
                    NMT[i, 2] += 1
                n = I64(NIMG[i, p])
                IMG[i, I64(p_off[p]) + n] = I32(s)
                IPOS[i, I64(p_off[p]) + I64(s_rank[s])] = I32(n)
                NIMG[i, p] = I32(n + 1)
                MK[i, m * P + p] = MK[i, m * P + p] + 1
                cm_add(i, lab, p, 1, CM, DD, P, R, r_pat, r_kind)


def delta_mol(i, m, msk, ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD, UPS, NMT, NM, NC, P, R, r_pat, r_kind,
              mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q, s_cls, s_rank, p_cls, p_off):
    """Re-test only the patterns at_pat[p0:p1] on molecule m, and touch a list only where membership FLIPPED -
    `was` costs nothing (IPOS already says it), so this is one match per candidate and no churn on the rest. The
    image lists end up permuted against strip-then-refill, which is why this is "same law, different
    trajectories": the set is the same (G2 checks that exactly), the order a uniform draw sees is not."""
    nc = I64(t_nc[I64(mtype[m])])
    lab = cxof(i, m, CX, UPS)
    for p in range(P):
        if ((msk >> U(p)) & U1) == UZERO:
            continue
        po = I64(p_off[p])
        for c in range(nc):
            s = m * NC + c
            k = I64(-1)
            if s_cls[s] == p_cls[p]:
                k = I64(IPOS[i, po + I64(s_rank[s])])
            if INSTR == 1:
                NMT[i, 0] += 1
            now = match(i, p, s, ST, PR, NC, mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk,
                        x_ptr, x_name, x_sm, x_bk, x_q)
            if now == 1 and k < 0:
                n = I64(NIMG[i, p])
                IMG[i, po + n] = I32(s)
                IPOS[i, po + I64(s_rank[s])] = I32(n)
                NIMG[i, p] = I32(n + 1)
                MK[i, m * P + p] = MK[i, m * P + p] + 1
                cm_add(i, lab, p, 1, CM, DD, P, R, r_pat, r_kind)
                if INSTR == 1:
                    NMT[i, 2] += 1
            elif now == 0 and k >= 0:
                n = I64(NIMG[i, p]) - 1
                last = I64(IMG[i, po + n])
                IMG[i, po + k] = I32(last)
                IPOS[i, po + I64(s_rank[last])] = I32(k)
                IMG[i, po + n] = -1
                IPOS[i, po + I64(s_rank[s])] = -1
                NIMG[i, p] = I32(n)
                MK[i, m * P + p] = MK[i, m * P + p] - 1
                cm_add(i, lab, p, -1, CM, DD, P, R, r_pat, r_kind)
                if INSTR == 1:
                    NMT[i, 1] += 1


def collect(i, m0, PR, CX, QQ, MKS, stamp, NM, NC, mtype, t_nc, at):
    """Breadth-first over the bonds of m0's complex; the molecules land in QQ[at:at+n]. Returns n."""
    QQ[i, at] = I32(m0)
    MKS[i, m0] = stamp
    n = I64(1)
    h = I64(0)
    while h < n:
        m = I64(QQ[i, at + h])
        h += 1
        nc = I64(t_nc[I64(mtype[m])])
        for c in range(nc):
            s1 = I64(PR[i, m * NC + c])
            if s1 < 0:
                continue
            m1 = s1 // NC
            if MKS[i, m1] != stamp:
                MKS[i, m1] = stamp
                QQ[i, at + n] = I32(m1)
                n += 1
    return n


def degree(i, m, PR, NC, mtype, t_nc):
    """Bonds on molecule m."""
    d = I64(0)
    nc = I64(t_nc[I64(mtype[m])])
    for c in range(nc):
        if PR[i, m * NC + c] >= 0:
            d += 1
    return d


def note_visits(i, n, kind, VIS, VMX, VHI):
    """One connectivity search: its molecules scanned, the worst single event so far, and a log2 histogram - bins
    0-15 for the merge relabel, 16-31 for the split (the two cost the same, which is why the
    split is worth counting apart). The cut sizes are heavy-tailed, P(min piece > s) ~ s^(-1/2) in the gel, so the
    shape is the point and not the mean."""
    VIS[i] += n
    if n > VMX[i]:
        VMX[i] = n
    b = I64(0)
    v = n
    while v > 1 and b < 15:
        v = v >> I64(1)
        b += 1
    VHI[i, b + I64(16) * kind] += 1


def split_bfs(i, ma, mb, PR, QQ, MKS, stamp, NM, NC, mtype, t_nc):
    """Interleaved breadth-first from ma and from mb after the bond between them has gone . Side A
    grows from QQ[0] up, side B from QQ[NM-1] down. Returns (w, visits): w > 0 (side A finished first: QQ[0:w] is
    the piece), w < 0 (side B finished: QQ[NM+w:NM] is the piece), or 0 - the two sides met, still one complex;
    visits = the molecules whose components were scanned, which is what the GPU warp waits on.

    With LEAF (README item 1): if an endpoint has no other bond its side is that molecule alone, and no search is
    needed. The answer is the same one the interleaved search gives - with ma a leaf it exhausts side A first
    (returns 1), and with only mb a leaf it exhausts side B on the next turn (returns -1), ma first on a tie - so
    the semantic state is identical; only QQ and MKS, which are scratch, differ."""
    if LEAF == 1:
        if degree(i, ma, PR, NC, mtype, t_nc) == 0:
            QQ[i, 0] = I32(ma)
            return I64(1), I64(1)
        if degree(i, mb, PR, NC, mtype, t_nc) == 0:
            QQ[i, NM - 1] = I32(mb)
            return I64(-1), I64(2)
    QQ[i, 0] = I32(ma)
    MKS[i, ma] = stamp
    na = I64(1)
    ha = I64(0)
    QQ[i, NM - 1] = I32(mb)
    MKS[i, mb] = stamp + 1
    nb = I64(1)
    hb = I64(0)
    while True:
        if ha >= na:
            return na, ha + hb
        m = I64(QQ[i, ha])
        ha += 1
        nc = I64(t_nc[I64(mtype[m])])
        for c in range(nc):
            s1 = I64(PR[i, m * NC + c])
            if s1 < 0:
                continue
            m1 = s1 // NC
            if MKS[i, m1] == stamp + 1:
                return I64(0), ha + hb
            if MKS[i, m1] != stamp:
                MKS[i, m1] = stamp
                QQ[i, na] = I32(m1)
                na += 1
        if hb >= nb:
            return -nb, ha + hb
        m = I64(QQ[i, NM - 1 - hb])
        hb += 1
        nc = I64(t_nc[I64(mtype[m])])
        for c in range(nc):
            s1 = I64(PR[i, m * NC + c])
            if s1 < 0:
                continue
            m1 = s1 // NC
            if MKS[i, m1] == stamp:
                return I64(0), ha + hb
            if MKS[i, m1] != stamp + 1:
                MKS[i, m1] = stamp + 1
                QQ[i, NM - 1 - nb] = I32(m1)
                nb += 1


def relabel(i, at, n, newlab, CX, CS, CM, MK, DD, QQ, UPS, P, R, r_pat, r_kind):
    """Move the n molecules in QQ[at:at+n] to complex newlab, carrying their pattern counts."""
    old = cxof(i, I64(QQ[i, at]), CX, UPS)
    for e in range(n):
        m = I64(QQ[i, at + e])
        CX[i, m] = I32(newlab)
        for p in range(P):
            d = I64(MK[i, m * P + p])
            if d != 0:
                cm_add(i, old, p, -d, CM, DD, P, R, r_pat, r_kind)
                cm_add(i, newlab, p, d, CM, DD, P, R, r_pat, r_kind)
    CS[i, old] = CS[i, old] - I32(n)
    CS[i, newlab] = CS[i, newlab] + I32(n)


def set_rates(i, %(p_arg)sNIMG, DD, CUM, P, R, NB, r_pat, r_kind, r_K, r_sh, r_L):
    """Every rule's fixed-point rate from the image lists (A2); the block sums and the total after."""
    %(p_rbase)sovf = 0
    for r in range(R):
        if r_kind[r] == 1:
            a = U(I64(NIMG[i, I64(r_pat[r, 0])]))
        else:
            n1 = I64(NIMG[i, I64(r_pat[r, 0])])
            n2 = I64(NIMG[i, I64(r_pat[r, 1])])
            v = n1 * n2 - DD[i, r]
            if v < 0:
                return 2
            a = U(v)
        if a > (r_L[%(r_idx)s] >> U(2)):
            ovf = 1
            a = UZERO
        CUM[i, r] = krate(a, r_K[%(r_idx)s], I64(r_sh[%(r_idx)s]))
    for b in range(NB):
        t = UZERO
        q0 = b * BLK
        q1 = q0 + BLK
        if q1 > R:
            q1 = R
        for q in range(q0, q1):
            t = t + CUM[i, q]
        CUM[i, R + b] = t
    g = UZERO
    for b in range(NB):
        g = g + CUM[i, R + b]
    CUM[i, R + NB] = g
    return ovf


def thin_accept(pi, r, t0, t, s, M_segs, R, T_BREAK, THIN_THR):
    """Exact Lewis-Shedler thinning check at t_abs = t0 + t against sorted T_BREAK[0..M_segs-1].
    Returns (1, s) accept, (0, s) reject/null, or (-1, s) if t_abs < T_BREAK[0]."""
    t_abs = t0 + t
    lo = I64(0)
    hi = M_segs
    while lo < hi:
        mid = (lo + hi) >> I64(1)
        if T_BREAK[mid] <= t_abs:
            lo = mid + 1
        else:
            hi = mid
    seg = lo - 1
    if seg < 0:
        return I64(-1), s
    thr = THIN_THR[(pi * M_segs + seg) * R + r]
    if thr == UZERO:
        return I64(0), s
    if thr != PNONE:
        s = s + GAMMA
        if mix(s) >= thr:
            return I64(0), s
    return I64(1), s


def dirty(i, PR, DIR, NC, mtype, t_nc, nt):
    """The event's dirty molecules: the nt touched ones in DIR[0:nt] and their bond neighbours appended. Nothing
    else can change the membership of a site in a pattern (a bond pattern reads only the two bonded molecules)."""
    n = nt
    for e in range(nt):
        m = I64(DIR[i, e])
        nc = I64(t_nc[I64(mtype[m])])
        for c in range(nc):
            s1 = I64(PR[i, m * NC + c])
            if s1 < 0:
                continue
            m1 = s1 // NC
            dup = 0
            for q in range(n):
                if I64(DIR[i, q]) == m1:
                    dup = 1
                    break
            if dup == 0:
                DIR[i, n] = I32(m1)
                n += 1
    return n


def walk(i, s, tau, %(tv_arg)s%(p_arg)sST, PR, CX, CS, CM, MK, IMG, IPOS, NIMG, DD, CUM, LF, NLF, QQ, MKS, STM, DIR, SEL, JS,
         VIS, VMX, VHI, UPS, NCP, NMT,
         NM, NC, P, R, NB, invs,
         mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q,
         r_pat, r_kind, r_act, r_nprod, r_bop, r_K, r_sh, r_L, j_ptr, j_slot, j_end, o_ptr, o_code, o_a, o_b,
         at_ptr, at_pat, an_ptr, an_pat, at_msk, an_msk, s_cls, s_rank, p_cls, p_off):
    t = T(0.0)
    ev = 0
    mx = UZERO
    nulls = I64(0)
    draws = I64(0)
    TOT = R + NB
    while True:
        tot = CUM[i, TOT]
        if tot >= LIMIT:
            ev = OVERFLOW
            break
        if tot == UZERO:
            break
        if tot > mx:
            mx = tot
        s = s + GAMMA
        z1 = mix(s)
        t = t + T(nlog(z1 >> S40) / (F(tot) * invs))
        if t > tau:
            break
        s = s + GAMMA
        rr = mulhi(mix(s), tot)
        b = 0
        while b < NB - 1:
            v = CUM[i, R + b]
            if rr < v:
                break
            rr -= v
            b += 1
        r = b * BLK
        rl = r + BLK - 1
        if rl > R - 1:
            rl = R - 1
        while r < rl:
            v = CUM[i, r]
            if rr < v:
                break
            rr -= v
            r += 1
        %(thin_walk)s# ---- the images: one per reactant pattern
        if r_kind[r] == 1:
            p = I64(r_pat[r, 0])
            n = U(I64(NIMG[i, p]))
            u = UZERO
            if n > U1:
                s = s + GAMMA
                u = mulhi(mix(s), n)
            SEL[i, 0] = IMG[i, I64(p_off[p]) + I64(u)]
            draws += 1
        else:
            p1 = I64(r_pat[r, 0])
            p2 = I64(r_pat[r, 1])
            n1 = U(I64(NIMG[i, p1]))
            n2 = U(I64(NIMG[i, p2]))
            j = I64(0)
            a = I64(-1)
            bb = I64(-1)
            acc = 0
            while j < JMAX:
                s = s + GAMMA
                a = I64(IMG[i, I64(p_off[p1]) + I64(mulhi(mix(s), n1))])
                s = s + GAMMA
                bb = I64(IMG[i, I64(p_off[p2]) + I64(mulhi(mix(s), n2))])
                j += 1
                if cxof(i, a // NC, CX, UPS) != cxof(i, bb // NC, CX, UPS):
                    acc = 1
                    break
            draws += 2 * j
            if acc == 0:                                  # JMAX trials rejected: the exact sampler
                s, a, bb = pair_exact(i, s, r, p1, p2, IMG, CX, CM, DD, UPS, NIMG, NC, P, p_off)
                draws += 2
            SEL[i, 0] = I32(a)
            SEL[i, 1] = I32(bb)
        # ---- the centre sites
        nj = I64(j_ptr[r + 1] - j_ptr[r])
        for e in range(nj):
            q = I64(j_ptr[r]) + e
            ss = I64(SEL[i, I64(j_slot[q])])
            if j_end[q] == 1:
                ss = I64(PR[i, ss])
            JS[i, e] = I32(ss)
        # ---- the touched molecules, then the dirty set (before the ops)
        nt = I64(0)
        for e in range(nj):
            m = I64(JS[i, e]) // NC
            dup = 0
            for q in range(nt):
                if I64(DIR[i, q]) == m:
                    dup = 1
                    break
            if dup == 0:
                DIR[i, nt] = I32(m)
                nt += 1
        nd = dirty(i, PR, DIR, NC, mtype, t_nc, nt)
        act = I64(r_act[r])
        # ---- a bond: merge the two complexes first (union by size), on the pre-op graph
        if act == 1:
            bo = I64(o_ptr[r]) + I64(r_bop[r])
            ca = cxof(i, I64(JS[i, I64(o_a[bo])]) // NC, CX, UPS)
            cb = cxof(i, I64(JS[i, I64(o_b[bo])]) // NC, CX, UPS)
            if ca != cb:
                if UF == 1:                                    # O(1): union the two slots by size
                    merge_uf(i, ca, cb, CX, CS, CM, DD, UPS, P, R, r_pat, r_kind)
                else:                                          # walk the smaller side and relabel it
                    small = ca
                    big = cb
                    if CS[i, ca] > CS[i, cb] or (CS[i, ca] == CS[i, cb] and ca < cb):
                        small = cb
                        big = ca
                    m0 = I64(JS[i, I64(o_a[bo])]) // NC
                    if I64(CX[i, m0]) != small:
                        m0 = I64(JS[i, I64(o_b[bo])]) // NC
                    STM[i] = STM[i] + 2
                    nsm = collect(i, m0, PR, CX, QQ, MKS, STM[i], NM, NC, mtype, t_nc, I64(0))
                    if INSTR == 1:
                        note_visits(i, nsm, I64(0), VIS, VMX, VHI)
                    relabel(i, I64(0), nsm, big, CX, CS, CM, MK, DD, QQ, UPS, P, R, r_pat, r_kind)
                    NLF[i] = NLF[i] + 1
                    LF[i, I64(NLF[i]) - 1] = I32(small)
        # ---- the ops
        for e in range(I64(o_ptr[r]), I64(o_ptr[r + 1])):
            oc = o_code[e]
            if oc == 1:
                ST[i, I64(JS[i, I64(o_a[e])])] = np.int8(o_b[e])
            elif oc == 2:
                s1 = I64(JS[i, I64(o_a[e])])
                s2 = I64(JS[i, I64(o_b[e])])
                PR[i, s1] = I32(s2)
                PR[i, s2] = I32(s1)
            else:
                s1 = I64(JS[i, I64(o_a[e])])
                s2 = I64(JS[i, I64(o_b[e])])
                PR[i, s1] = -1
                PR[i, s2] = -1
        # ---- an unbond: did the complex split? (if not, the product count is wrong - a null event)
        if act == 2:
            bo = I64(o_ptr[r]) + I64(r_bop[r])
            ma = I64(JS[i, I64(o_a[bo])]) // NC
            mb = I64(JS[i, I64(o_b[bo])]) // NC
            STM[i] = STM[i] + 2
            w, nvis = split_bfs(i, ma, mb, PR, QQ, MKS, STM[i], NM, NC, mtype, t_nc)
            if INSTR == 1:
                note_visits(i, nvis, I64(1), VIS, VMX, VHI)
            if w == 0:
                if r_nprod[r] == 2:                         # a ring bond: null, put it back
                    s1 = I64(JS[i, I64(o_a[bo])])
                    s2 = I64(JS[i, I64(o_b[bo])])
                    PR[i, s1] = I32(s2)
                    PR[i, s2] = I32(s1)
                    nulls += 1
                    ev += 1
                    continue
            else:
                at = I64(0)
                npc = w
                if w < 0:
                    npc = -w
                    at = NM - npc
                if NLF[i] <= 0:
                    slot_free(i, CX, CS, UPS, LF, NLF, NCP, NM)
                nl = I64(LF[i, I64(NLF[i]) - 1])
                NLF[i] = NLF[i] - 1
                relabel(i, at, npc, nl, CX, CS, CM, MK, DD, QQ, UPS, P, R, r_pat, r_kind)
                if UF == 1:
                    UPS[i, nl] = I32(nl)
        # ---- the images of every dirty molecule: strip by IPOS, then re-test
        if DELTA == 1:
            for e in range(nd):
                m = I64(DIR[i, e])
                msk = at_msk[r] if e < nt else an_msk[r]
                delta_mol(i, m, msk, ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD,
                          UPS, NMT, NM, NC, P, R, r_pat, r_kind, mtype, c_name, t_nc, p_kind, p_t, p_cn,
                          p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q, s_cls, s_rank, p_cls, p_off)
        else:
            for e in range(nd):
                strip(i, I64(DIR[i, e]), ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD, UPS, NMT, NM, NC, P, R, r_pat, r_kind, mtype, t_nc, s_cls, s_rank, p_cls, p_off)
            for e in range(nd):
                fill(i, I64(DIR[i, e]), ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD, UPS, NMT, NM, NC, P, R, r_pat, r_kind,
                     mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q, s_cls, s_rank, p_cls, p_off)
        if set_rates(i, %(p_arg)sNIMG, DD, CUM, P, R, NB, r_pat, r_kind, r_K, r_sh, r_L) != 0:
            ev = OVERFLOW
            break
        ev += 1
    return s, ev, mx, nulls, draws


def run_init(i, %(p_arg)sST, PR, CX, CS, CM, MK, IMG, IPOS, NIMG, DD, CUM, LF, NLF, QQ, MKS, STM, DIR, SEL, JS,
             VIS, VMX, VHI, UPS, NCP, NMT,
             NM, NC, P, R, NB, invs,
             mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q,
             r_pat, r_kind, r_act, r_nprod, r_bop, r_K, r_sh, r_L, j_ptr, j_slot, j_end, o_ptr, o_code, o_a, o_b,
         at_ptr, at_pat, an_ptr, an_pat, at_msk, an_msk, s_cls, s_rank, p_cls, p_off):
    for p in range(P):
        NIMG[i, p] = 0
    for k in range(I64(p_off[P])):
        IPOS[i, k] = -1
        IMG[i, k] = -1
    for m in range(NM):
        fill(i, m, ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD, UPS, NMT, NM, NC, P, R, r_pat, r_kind,
             mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q, s_cls, s_rank, p_cls, p_off)
    return set_rates(i, %(p_arg)sNIMG, DD, CUM, P, R, NB, r_pat, r_kind, r_K, r_sh, r_L)
'''

# The cooperative search (variant coop): the park / resume path, shared by both devices
_KSRC_COOP_TMPL = '''
# ---------------------------------------------------------------------------------------------- the cooperative search
# README item 4 (30 Oct 2026): the GPU warp waits for the slowest of its 32 walkers'
# connectivity searches (E[max of 32] = 3.5-7x the mean, results_cut_profile.txt). `coop` runs each search inline up
# to a budget of BUD molecules; a search over budget is PARKED, and the walker's whole warp finishes it together -
# 32 lanes on one frontier, then 32 lanes on the relabel - before the walker resumes the same event. Every lane
# does one event per round, so a warp's round costs one event plus its parked searches / 32, not its worst search.
#
# Why this keeps every semantic array bit for bit (G5c in check_coop.py checks it, it is not assumed):
#  * the merge relabels the smaller complex - chosen by CS before any search, so the SET relabelled is fixed;
#  * the interleaved split (split_bfs) returns side A iff a <= b (a, b the two pieces' sizes; A is ma's side), and 0
#    iff the two ends are still connected: side A's check runs at iteration a + 1, side B's at iteration b + 1, and
#    A's comes first within an iteration. So WHICH piece gets the fresh label is a function of the sizes alone,
#    not of the visit order - the README's "correctness trap" (29 Oct) does not bite. coop_split reproduces exactly
#    that rule from 32-wide chunks;
#  * the relabel's final CX / CS / CM / DD depend only on the set moved: cm_add keeps D_r exact for any increment,
#    so moving each pattern's total once (coop_relabel) ends where moving molecule by molecule (relabel) does;
#  * the search consumes no random words. Only the scratch arrays (QQ, MKS, STM) see a different order.
# With `uf` the relabel resolves the old slot from a different piece molecule, so the slot chains (UPS, CX) differ:
# label-only, as for `uf` itself (SEMANTIC_NOLABEL).
# Every walker graph is a forest (v1a refuses ring closure), so two lanes of one chunk never discover the
# same molecule and plain marks are race-free; the meeting test (still one complex) is kept for the general case.

def split_bfs_b(i, ma, mb, PR, QQ, MKS, stamp, NM, NC, mtype, t_nc):
    """split_bfs with a budget: the same answer whenever it finishes within BUD scanned molecules, else over = 1
    (the caller parks the event; nothing semantic has been written)."""
    if LEAF == 1:
        if degree(i, ma, PR, NC, mtype, t_nc) == 0:
            QQ[i, 0] = I32(ma)
            return I64(1), I64(0)
        if degree(i, mb, PR, NC, mtype, t_nc) == 0:
            QQ[i, NM - 1] = I32(mb)
            return I64(-1), I64(0)
    QQ[i, 0] = I32(ma)
    MKS[i, ma] = stamp
    na = I64(1)
    ha = I64(0)
    QQ[i, NM - 1] = I32(mb)
    MKS[i, mb] = stamp + 1
    nb = I64(1)
    hb = I64(0)
    while True:
        if ha >= na:
            return na, I64(0)
        if ha + hb >= BUD:
            return I64(0), I64(1)
        m = I64(QQ[i, ha])
        ha += 1
        nc = I64(t_nc[I64(mtype[m])])
        for c in range(nc):
            s1 = I64(PR[i, m * NC + c])
            if s1 < 0:
                continue
            m1 = s1 // NC
            if MKS[i, m1] == stamp + 1:
                return I64(0), I64(0)
            if MKS[i, m1] != stamp:
                MKS[i, m1] = stamp
                QQ[i, na] = I32(m1)
                na += 1
        if hb >= nb:
            return -nb, I64(0)
        m = I64(QQ[i, NM - 1 - hb])
        hb += 1
        nc = I64(t_nc[I64(mtype[m])])
        for c in range(nc):
            s1 = I64(PR[i, m * NC + c])
            if s1 < 0:
                continue
            m1 = s1 // NC
            if MKS[i, m1] == stamp:
                return I64(0), I64(0)
            if MKS[i, m1] != stamp + 1:
                MKS[i, m1] = stamp + 1
                QQ[i, NM - 1 - nb] = I32(m1)
                nb += 1


def apply_ops(i, r, ST, PR, JS, o_ptr, o_code, o_a, o_b):
    """The rule's ops on the centre sites (walk's '---- the ops', verbatim)."""
    for e in range(I64(o_ptr[r]), I64(o_ptr[r + 1])):
        oc = o_code[e]
        if oc == 1:
            ST[i, I64(JS[i, I64(o_a[e])])] = np.int8(o_b[e])
        elif oc == 2:
            s1 = I64(JS[i, I64(o_a[e])])
            s2 = I64(JS[i, I64(o_b[e])])
            PR[i, s1] = I32(s2)
            PR[i, s2] = I32(s1)
        else:
            s1 = I64(JS[i, I64(o_a[e])])
            s2 = I64(JS[i, I64(o_b[e])])
            PR[i, s1] = -1
            PR[i, s2] = -1


def unsplit_null(i, r, PR, JS, o_ptr, o_a, o_b, r_bop, r_nprod):
    """The unbond did not split (w = 0): a ring bond with two products is a null event - the bond goes back
    Returns 1 for a null event."""
    if r_nprod[r] == 2:
        bo = I64(o_ptr[r]) + I64(r_bop[r])
        s1 = I64(JS[i, I64(o_a[bo])])
        s2 = I64(JS[i, I64(o_b[bo])])
        PR[i, s1] = I32(s2)
        PR[i, s2] = I32(s1)
        return 1
    return 0


def split_relabel(i, w, CX, CS, CM, MK, DD, LF, NLF, QQ, UPS, NCP, NM, P, R, r_pat, r_kind):
    """The piece split_bfs left in QQ gets a fresh label (walk's split branch, verbatim)."""
    at = I64(0)
    npc = w
    if w < 0:
        npc = -w
        at = NM - npc
    if NLF[i] <= 0:
        slot_free(i, CX, CS, UPS, LF, NLF, NCP, NM)
    nl = I64(LF[i, I64(NLF[i]) - 1])
    NLF[i] = NLF[i] - 1
    relabel(i, at, npc, nl, CX, CS, CM, MK, DD, QQ, UPS, P, R, r_pat, r_kind)
    if UF == 1:
        UPS[i, nl] = I32(nl)


def tail(i, %(p_arg)sr, nd, nt, ST, PR, CX, CS, CM, MK, IMG, IPOS, NIMG, DD, CUM, DIR, UPS, NMT,
         NM, NC, P, R, NB, mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q,
         r_pat, r_kind, r_K, r_sh, r_L, at_msk, an_msk, s_cls, s_rank, p_cls, p_off):
    """The images of every dirty molecule, then the rates (walk's last two steps, verbatim). Returns set_rates'
    code: 0, or non-zero for an overflow."""
    if DELTA == 1:
        for e in range(nd):
            m = I64(DIR[i, e])
            msk = at_msk[r] if e < nt else an_msk[r]
            delta_mol(i, m, msk, ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD,
                      UPS, NMT, NM, NC, P, R, r_pat, r_kind, mtype, c_name, t_nc, p_kind, p_t, p_cn,
                      p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q, s_cls, s_rank, p_cls, p_off)
    else:
        for e in range(nd):
            strip(i, I64(DIR[i, e]), ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD, UPS, NMT, NM, NC, P, R, r_pat, r_kind, mtype, t_nc, s_cls, s_rank, p_cls, p_off)
        for e in range(nd):
            fill(i, I64(DIR[i, e]), ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD, UPS, NMT, NM, NC, P, R, r_pat, r_kind,
                 mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q, s_cls, s_rank, p_cls, p_off)
    return set_rates(i, %(p_arg)sNIMG, DD, CUM, P, R, NB, r_pat, r_kind, r_K, r_sh, r_L)


def step(i, s, t, tau, %(tv_arg)s%(p_arg)sST, PR, CX, CS, CM, MK, IMG, IPOS, NIMG, DD, CUM, LF, NLF, QQ, MKS, STM, DIR, SEL, JS,
         VIS, VMX, VHI, UPS, NCP, NMT,
         NM, NC, P, R, NB, invs,
         mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q,
         r_pat, r_kind, r_act, r_nprod, r_bop, r_K, r_sh, r_L, j_ptr, j_slot, j_end, o_ptr, o_code, o_a, o_b,
         at_ptr, at_pat, an_ptr, an_pat, at_msk, an_msk, s_cls, s_rank, p_cls, p_off):
    """ONE event of walk(), the same words in the same order, stopping instead at a connectivity search over the
    budget. Returns (code, s, t, tot, draws, kind, r, nd, nt, a1, a2, a3): code C_EV / C_NULL (an event was
    applied), C_DONE (the clock passed tau or the total rate is 0: this launch is over for the walker), C_PARK (kind
    1 = a merge, a1 m0 / a2 small / a3 big; kind 2 = a split, a1 ma / a2 mb - resume() finishes the event after
    coop_finish or cpu_finish has done the search), or OVERFLOW / BADSEL. tot is the total rate read (for MX)."""
    Z = I64(0)
    TOT = R + NB
    draws = I64(0)
    tot = CUM[i, TOT]
    if tot >= LIMIT:
        return I64(OVERFLOW), s, t, UZERO, draws, Z, Z, Z, Z, Z, Z, Z
    if tot == UZERO:
        return C_DONE, s, t, tot, draws, Z, Z, Z, Z, Z, Z, Z
    s = s + GAMMA
    z1 = mix(s)
    t = t + T(nlog(z1 >> S40) / (F(tot) * invs))
    if t > tau:
        return C_DONE, s, t, tot, draws, Z, Z, Z, Z, Z, Z, Z
    s = s + GAMMA
    rr = mulhi(mix(s), tot)
    b = 0
    while b < NB - 1:
        v = CUM[i, R + b]
        if rr < v:
            break
        rr -= v
        b += 1
    r = b * BLK
    rl = r + BLK - 1
    if rl > R - 1:
        rl = R - 1
    while r < rl:
        v = CUM[i, r]
        if rr < v:
            break
        rr -= v
        r += 1
    r = I64(r)
    %(thin_step)sif r_kind[r] == 1:
        p = I64(r_pat[r, 0])
        n = U(I64(NIMG[i, p]))
        u = UZERO
        if n > U1:
            s = s + GAMMA
            u = mulhi(mix(s), n)
        SEL[i, 0] = IMG[i, I64(p_off[p]) + I64(u)]
        draws += 1
    else:
        p1 = I64(r_pat[r, 0])
        p2 = I64(r_pat[r, 1])
        n1 = U(I64(NIMG[i, p1]))
        n2 = U(I64(NIMG[i, p2]))
        j = I64(0)
        a = I64(-1)
        bb = I64(-1)
        acc = 0
        while j < JMAX:
            s = s + GAMMA
            a = I64(IMG[i, I64(p_off[p1]) + I64(mulhi(mix(s), n1))])
            s = s + GAMMA
            bb = I64(IMG[i, I64(p_off[p2]) + I64(mulhi(mix(s), n2))])
            j += 1
            if cxof(i, a // NC, CX, UPS) != cxof(i, bb // NC, CX, UPS):
                acc = 1
                break
        draws += 2 * j
        if acc == 0:                                      # JMAX trials rejected: the exact sampler
            s, a, bb = pair_exact(i, s, r, p1, p2, IMG, CX, CM, DD, UPS, NIMG, NC, P, p_off)
            draws += 2
        SEL[i, 0] = I32(a)
        SEL[i, 1] = I32(bb)
    nj = I64(j_ptr[r + 1] - j_ptr[r])
    for e in range(nj):
        q = I64(j_ptr[r]) + e
        ss = I64(SEL[i, I64(j_slot[q])])
        if j_end[q] == 1:
            ss = I64(PR[i, ss])
        JS[i, e] = I32(ss)
    nt = I64(0)
    for e in range(nj):
        m = I64(JS[i, e]) // NC
        dup = 0
        for q in range(nt):
            if I64(DIR[i, q]) == m:
                dup = 1
                break
        if dup == 0:
            DIR[i, nt] = I32(m)
            nt += 1
    nd = I64(dirty(i, PR, DIR, NC, mtype, t_nc, nt))
    act = I64(r_act[r])
    if act == 1:
        bo = I64(o_ptr[r]) + I64(r_bop[r])
        ca = cxof(i, I64(JS[i, I64(o_a[bo])]) // NC, CX, UPS)
        cb = cxof(i, I64(JS[i, I64(o_b[bo])]) // NC, CX, UPS)
        if ca != cb:
            if UF == 1:
                merge_uf(i, ca, cb, CX, CS, CM, DD, UPS, P, R, r_pat, r_kind)
            else:
                small = ca
                big = cb
                if CS[i, ca] > CS[i, cb] or (CS[i, ca] == CS[i, cb] and ca < cb):
                    small = cb
                    big = ca
                m0 = I64(JS[i, I64(o_a[bo])]) // NC
                if I64(CX[i, m0]) != small:
                    m0 = I64(JS[i, I64(o_b[bo])]) // NC
                if I64(CS[i, small]) > BUD:
                    return C_PARK, s, t, tot, draws, I64(1), r, nd, nt, m0, I64(small), I64(big)
                STM[i] = STM[i] + 2
                nsm = collect(i, m0, PR, CX, QQ, MKS, STM[i], NM, NC, mtype, t_nc, I64(0))
                relabel(i, I64(0), nsm, big, CX, CS, CM, MK, DD, QQ, UPS, P, R, r_pat, r_kind)
                NLF[i] = NLF[i] + 1
                LF[i, I64(NLF[i]) - 1] = I32(small)
    apply_ops(i, r, ST, PR, JS, o_ptr, o_code, o_a, o_b)
    code = C_EV
    if act == 2:
        bo = I64(o_ptr[r]) + I64(r_bop[r])
        ma = I64(JS[i, I64(o_a[bo])]) // NC
        mb = I64(JS[i, I64(o_b[bo])]) // NC
        STM[i] = STM[i] + 2
        w, over = split_bfs_b(i, ma, mb, PR, QQ, MKS, STM[i], NM, NC, mtype, t_nc)
        if over == 1:
            return C_PARK, s, t, tot, draws, I64(2), r, nd, nt, ma, mb, Z
        if w == 0:
            if unsplit_null(i, r, PR, JS, o_ptr, o_a, o_b, r_bop, r_nprod) == 1:
                return C_NULL, s, t, tot, draws, Z, r, nd, nt, Z, Z, Z
        else:
            split_relabel(i, w, CX, CS, CM, MK, DD, LF, NLF, QQ, UPS, NCP, NM, P, R, r_pat, r_kind)
    if tail(i, %(p_arg)sr, nd, nt, ST, PR, CX, CS, CM, MK, IMG, IPOS, NIMG, DD, CUM, DIR, UPS, NMT,
            NM, NC, P, R, NB, mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q,
            r_pat, r_kind, r_K, r_sh, r_L, at_msk, an_msk, s_cls, s_rank, p_cls, p_off) != 0:
        return I64(OVERFLOW), s, t, tot, draws, Z, r, nd, nt, Z, Z, Z
    return code, s, t, tot, draws, Z, r, nd, nt, Z, Z, Z


def resume(i, %(p_arg)skind, r, nd, nt, w, ST, PR, CX, CS, CM, MK, IMG, IPOS, NIMG, DD, CUM, LF, NLF, QQ, MKS, STM, DIR, SEL, JS,
           VIS, VMX, VHI, UPS, NCP, NMT,
           NM, NC, P, R, NB, invs,
           mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q,
           r_pat, r_kind, r_act, r_nprod, r_bop, r_K, r_sh, r_L, j_ptr, j_slot, j_end, o_ptr, o_code, o_a, o_b,
           at_ptr, at_pat, an_ptr, an_pat, at_msk, an_msk, s_cls, s_rank, p_cls, p_off):
    """The rest of a parked event, once its search is done (the merge's collect + relabel, or the split's search +
    relabel; w is the split's answer). Returns C_EV, C_NULL or OVERFLOW."""
    if kind == 1:
        apply_ops(i, r, ST, PR, JS, o_ptr, o_code, o_a, o_b)
    elif w == 0:
        if unsplit_null(i, r, PR, JS, o_ptr, o_a, o_b, r_bop, r_nprod) == 1:
            return C_NULL
    if tail(i, %(p_arg)sr, nd, nt, ST, PR, CX, CS, CM, MK, IMG, IPOS, NIMG, DD, CUM, DIR, UPS, NMT,
            NM, NC, P, R, NB, mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q,
            r_pat, r_kind, r_K, r_sh, r_L, at_msk, an_msk, s_cls, s_rank, p_cls, p_off) != 0:
        return I64(OVERFLOW)
    return C_EV


def cpu_finish(i, kind, a1, a2, a3, PR, CX, CS, CM, MK, DD, LF, NLF, QQ, MKS, STM, UPS, NCP,
               NM, NC, P, R, mtype, t_nc, r_pat, r_kind):
    """A parked search done by one thread, as walk() would have done it inline: what the CPU driver of `coop` runs
    (it checks the park / resume bookkeeping against base on the CPU; the 32-lane version is coop_finish)."""
    STM[i] = STM[i] + 2
    NCP[i] += 1                                       # coop: NCP counts the parked searches (instr is never on with coop)
    if kind == 1:
        nsm = collect(i, a1, PR, CX, QQ, MKS, STM[i], NM, NC, mtype, t_nc, I64(0))
        relabel(i, I64(0), nsm, a3, CX, CS, CM, MK, DD, QQ, UPS, P, R, r_pat, r_kind)
        NLF[i] = NLF[i] + 1
        LF[i, I64(NLF[i]) - 1] = I32(a2)
        return I64(1)
    w, nv = split_bfs(i, a1, a2, PR, QQ, MKS, STM[i], NM, NC, mtype, t_nc)
    if w != 0:
        split_relabel(i, w, CX, CS, CM, MK, DD, LF, NLF, QQ, UPS, NCP, NM, P, R, r_pat, r_kind)
    return w
'''

# The 32-lane finish of a parked search (GPU only)
KSRC_WARP = '''
# ------------------------------------------------------------------- 32 lanes on one walker's search (GPU only)
# Every function here is entered by all 32 lanes of a warp with the same arguments (j, the walker; the lane differs)
# and keeps the lanes converged: every branch on a shared value, every loop bound shared. wballot / wshfl / wsum /
# wsync are the warp primitives (ballot_sync / shfl_sync / a butterfly / syncwarp; under the CUDA simulator, which has
# no warp intrinsics, the same four on block shared memory with one warp per block).

def coop_chunk(j, lane, h, n, side, own, oth, QQ, MKS, PR, NM, NC, mtype, t_nc):
    """Pop up to 32 molecules of one side's queue (side 0 grows from QQ[0] up, side 1 from QQ[NM-1] down), one per
    lane, and append their unmarked bond neighbours in lane order. Returns (n, h, met): met = a neighbour carries
    the other side's mark (the two ends are still one complex)."""
    n0 = n
    k = h + lane
    m = I64(0)
    nc = I64(0)
    if k < n0:
        if side == 0:
            m = I64(QQ[j, k])
        else:
            m = I64(QQ[j, NM - 1 - k])
        nc = I64(t_nc[I64(mtype[m])])
    lt = (I64(1) << lane) - I64(1)
    meet = 0
    for c in range(NC):
        ch = I64(-1)
        if c < nc:
            s1 = I64(PR[j, m * NC + c])
            if s1 >= 0:
                m1 = s1 // NC
                mk = MKS[j, m1]
                if mk == oth:
                    meet = 1
                elif mk != own:
                    ch = m1
        bal = wballot(ch >= 0)
        if ch >= 0:
            pos = n + I64(cuda.popc(bal & lt))
            MKS[j, ch] = own
            if side == 0:
                QQ[j, pos] = I32(ch)
            else:
                QQ[j, NM - 1 - pos] = I32(ch)
        n = n + I64(cuda.popc(bal))
    met = wballot(meet == 1)
    wsync()
    hn = h + I64(32)
    if hn > n0:
        hn = n0
    return n, hn, met


def coop_collect(j, lane, m0, st, QQ, MKS, PR, NM, NC, mtype, t_nc):
    """collect() with 32 lanes: m0's complex into QQ[j, 0:n]. Returns n."""
    if lane == 0:
        QQ[j, 0] = I32(m0)
        MKS[j, m0] = st
    wsync()
    n = I64(1)
    h = I64(0)
    while h < n:
        n, h, met = coop_chunk(j, lane, h, n, I64(0), st, I64(-7), QQ, MKS, PR, NM, NC, mtype, t_nc)
    return n


def coop_split(j, lane, ma, mb, st, QQ, MKS, PR, NM, NC, mtype, t_nc):
    """split_bfs's answer with 32 lanes: side A (ma's) iff a <= b, side B otherwise, 0 if the ends still meet - the
    rule the one-thread interleaved search follows (see the block comment above). The two sides grow by 32-wide
    chunks in turn; once a side is exhausted its size is known, and the other grows only until the comparison is
    decided (the other side's DISCOVERED count is a lower bound on its size). Piece layout as split_bfs: w > 0 in
    QQ[j, 0:w], w < 0 in QQ[j, NM+w:NM]."""
    if lane == 0:
        QQ[j, 0] = I32(ma)
        MKS[j, ma] = st
        QQ[j, NM - 1] = I32(mb)
        MKS[j, mb] = st + 1
    wsync()
    na = I64(1)
    ha = I64(0)
    nb = I64(1)
    hb = I64(0)
    turn = 0
    while True:
        exa = ha >= na
        exb = hb >= nb
        if exa and exb:
            if na <= nb:
                return na
            return -nb
        if exa and nb >= na:
            return na
        if exb and na > nb:
            return -nb
        side = turn
        if exa:
            side = 1
        elif exb:
            side = 0
        if side == 0:
            na, ha, met = coop_chunk(j, lane, ha, na, I64(0), st, st + 1, QQ, MKS, PR, NM, NC, mtype, t_nc)
        else:
            nb, hb, met = coop_chunk(j, lane, hb, nb, I64(1), st + 1, st, QQ, MKS, PR, NM, NC, mtype, t_nc)
        if met != 0:
            return I64(0)
        turn = 1 - turn


def coop_relabel(j, lane, at, n, newlab, CX, CS, CM, MK, DD, QQ, UPS, P, R, r_pat, r_kind):
    """relabel() with 32 lanes: QQ[j, at:at+n] to complex newlab. Each pattern's count over the piece moves in ONE
    cm_add pair (D_r stays exact for any increment, so the end state is relabel()'s)."""
    old = I64(0)
    if lane == 0:
        old = cxof(j, I64(QQ[j, at]), CX, UPS)
    old = wshfl(old, 0)
    wsync()
    for p in range(P):
        acc = I64(0)
        k = lane
        while k < n:
            acc += I64(MK[j, I64(QQ[j, at + k]) * P + p])
            k += 32
        acc = wsum(acc)
        if lane == 0:
            if acc != 0:
                cm_add(j, old, p, -acc, CM, DD, P, R, r_pat, r_kind)
                cm_add(j, newlab, p, acc, CM, DD, P, R, r_pat, r_kind)
    k = lane
    while k < n:
        CX[j, I64(QQ[j, at + k])] = I32(newlab)
        k += 32
    wsync()
    if lane == 0:
        CS[j, old] = CS[j, old] - I32(n)
        CS[j, newlab] = CS[j, newlab] + I32(n)
    wsync()


def coop_finish(j, lane, kind, a1, a2, a3, PR, CX, CS, CM, MK, DD, LF, NLF, QQ, MKS, STM, UPS, NCP,
                NM, NC, P, R, mtype, t_nc, r_pat, r_kind):
    """cpu_finish with 32 lanes. Returns the split's w (1 for a merge), the same on every lane."""
    if lane == 0:
        STM[j] = STM[j] + 2
        NCP[j] += 1                                   # the parked searches (instr is never on with coop)
    wsync()
    st = I64(STM[j])
    wsync()
    if kind == 1:
        nsm = coop_collect(j, lane, a1, st, QQ, MKS, PR, NM, NC, mtype, t_nc)
        coop_relabel(j, lane, I64(0), nsm, a3, CX, CS, CM, MK, DD, QQ, UPS, P, R, r_pat, r_kind)
        if lane == 0:
            NLF[j] = NLF[j] + 1
            LF[j, I64(NLF[j]) - 1] = I32(a2)
        wsync()
        return I64(1)
    w = coop_split(j, lane, a1, a2, st, QQ, MKS, PR, NM, NC, mtype, t_nc)
    if w != 0:
        at = I64(0)
        npc = w
        if w < 0:
            npc = -w
            at = NM - npc
        nl = I64(0)
        if lane == 0:
            if NLF[j] <= 0:
                slot_free(j, CX, CS, UPS, LF, NLF, NCP, NM)
            nl = I64(LF[j, I64(NLF[j]) - 1])
            NLF[j] = NLF[j] - 1
        nl = wshfl(nl, 0)
        wsync()
        coop_relabel(j, lane, at, npc, nl, CX, CS, CM, MK, DD, QQ, UPS, P, R, r_pat, r_kind)
        if lane == 0:
            if UF == 1:
                UPS[j, nl] = I32(nl)
        wsync()
    return w
'''

# the warp primitives: on the GPU the intrinsics, all 32 lanes (the coop kernel keeps every lane in the loop)
WPRIM_GPU = '''
def wballot(pred):
    return I64(cuda.ballot_sync(0xFFFFFFFF, pred)) & I64(0xFFFFFFFF)


def wshfl(v, src):
    return I64(cuda.shfl_sync(0xFFFFFFFF, I64(v), src))


def wsum(v):
    v = I64(v)
    for o in (16, 8, 4, 2, 1):
        v += I64(cuda.shfl_xor_sync(0xFFFFFFFF, v, o))
    return v


def wsync():
    cuda.syncwarp(0xFFFFFFFF)
'''
# under NUMBA_ENABLE_CUDASIM (no warp intrinsics there): the same four on shared memory, one warp per block
WPRIM_SIM = '''
def wballot(pred):
    sh = cuda.shared.array(32, np.int64)
    sh[cuda.threadIdx.x % 32] = I64(1) if pred else I64(0)
    cuda.syncthreads()
    b = I64(0)
    for k in range(32):
        b |= sh[k] << I64(k)
    cuda.syncthreads()
    return b


def wshfl(v, src):
    sh = cuda.shared.array(32, np.int64)
    sh[cuda.threadIdx.x % 32] = I64(v)
    cuda.syncthreads()
    x = sh[src]
    cuda.syncthreads()
    return I64(x)


def wsum(v):
    sh = cuda.shared.array(32, np.int64)
    sh[cuda.threadIdx.x % 32] = I64(v)
    cuda.syncthreads()
    x = I64(0)
    for k in range(32):
        x += sh[k]
    cuda.syncthreads()
    return x


def wsync():
    cuda.syncthreads()
'''

_ARGS = "%s, %s, %s" % (STATE, DIMS, STATIC)

_THIN_WALK_CODE = (
    "ok_th, s = thin_accept(I64(PI[i]), I64(r), t0, t, s, M_segs, R, T_BREAK, THIN_THR)\n"
    "        if ok_th < 0:\n"
    "            ev = BADSEL\n"
    "            break\n"
    "        if ok_th == 0:\n"
    "            nulls += 1\n"
    "            continue\n"
    "        "
)
_THIN_STEP_CODE = (
    "ok_th, s = thin_accept(I64(PI[i]), r, t0, t, s, M_segs, R, T_BREAK, THIN_THR)\n"
    "    if ok_th < 0:\n"
    "        return I64(BADSEL), s, t, tot, draws, Z, Z, Z, Z, Z, Z, Z\n"
    "    if ok_th == 0:\n"
    "        return C_THIN, s, t, tot, draws, Z, Z, Z, Z, Z, Z, Z\n"
    "    "
)


def _ksrc_subs(params=0, has_tv=0):
    p = bool(params)
    tv = bool(has_tv)
    if tv and not p:
        raise ValueError("has_tv=1 requires params=1")
    return {
        "a": _ARGS,
        "p_arg": "PI, " if p else "",
        "p_rbase": "rbase = I64(PI[i]) * R\n    " if p else "",
        "r_idx": "rbase + r" if p else "r",
        "tv_arg": "t0, T_BREAK, THIN_THR, M_segs, " if tv else "",
        "thin_walk": _THIN_WALK_CODE if tv else "",
        "thin_step": _THIN_STEP_CODE if tv else "",
        "cpu_thin_branch": "\n            if code == C_THIN:\n                nu += 1\n                continue" if tv else "",
        "gpu_thin_branch": "\n            elif code == C_THIN:\n                nu += 1" if tv else "",
    }


def _render_ksrc(tmpl, params=0, has_tv=0):
    return tmpl % _ksrc_subs(params=params, has_tv=has_tv)


KSRC = _render_ksrc(_KSRC_TMPL, 0, 0)
KSRC_COOP = _render_ksrc(_KSRC_COOP_TMPL, 0, 0)

_CPU_DRIVER_TMPL = '''
def cpu_walk(S, EV, MX, NUL, DRW, tau, %(tv_arg)s%(p_arg)s%(a)s):
    for i in prange(S.shape[0]):
        if EV[i] < 0:
            continue
        s, ev, mx, nu, dr = walk(i, S[i], tau, %(tv_arg)s%(p_arg)s%(a)s)
        S[i] = s
        if ev < 0:
            EV[i] = ev
        else:
            EV[i] += ev
        if mx > MX[i]:
            MX[i] = mx
        NUL[i] += nu
        DRW[i] += dr


def cpu_init(EV, %(p_arg)s%(a)s):
    for i in prange(EV.shape[0]):
        if run_init(i, %(p_arg)s%(a)s) != 0:
            EV[i] = OVERFLOW
'''
_GPU_DRIVER_TMPL = '''
def k_walk(S, EV, MX, NUL, DRW, tau, %(tv_arg)s%(p_arg)s%(a)s):
    i = cuda.grid(1)
    if i < S.shape[0]:
        if EV[i] >= 0:
            s, ev, mx, nu, dr = walk(i, S[i], tau, %(tv_arg)s%(p_arg)s%(a)s)
            S[i] = s
            if ev < 0:
                EV[i] = ev
            else:
                EV[i] += ev
            if mx > MX[i]:
                MX[i] = mx
            NUL[i] += nu
            DRW[i] += dr
'''

_CPU_DRIVER_COOP_TMPL = '''
def cpu_walk(S, EV, MX, NUL, DRW, tau, %(tv_arg)s%(p_arg)s%(a)s):
    for i in prange(S.shape[0]):
        if EV[i] < 0:
            continue
        s = S[i]
        t = T(0.0)
        ev = I64(0)
        mx = UZERO
        nu = I64(0)
        dr = I64(0)
        fl = I64(0)
        while True:
            code, s, t, tot, d1, kind, r, nd, nt, a1, a2, a3 = step(i, s, t, tau, %(tv_arg)s%(p_arg)s%(a)s)
            dr += d1
            if tot > mx:
                mx = tot
            if code == C_DONE:
                break
            if code < 0:
                fl = code
                break%(cpu_thin_branch)s
            if code == C_PARK:
                w = cpu_finish(i, kind, a1, a2, a3, PR, CX, CS, CM, MK, DD, LF, NLF, QQ, MKS, STM, UPS, NCP,
                               NM, NC, P, R, mtype, t_nc, r_pat, r_kind)
                code = resume(i, %(p_arg)skind, r, nd, nt, w, %(a)s)
                if code < 0:
                    fl = code
                    break
            ev += 1
            if code == C_NULL:
                nu += 1
        S[i] = s
        if fl < 0:
            EV[i] = fl
        else:
            EV[i] += ev
        if mx > MX[i]:
            MX[i] = mx
        NUL[i] += nu
        DRW[i] += dr


def cpu_init(EV, %(p_arg)s%(a)s):
    for i in prange(EV.shape[0]):
        if run_init(i, %(p_arg)s%(a)s) != 0:
            EV[i] = OVERFLOW
'''

# One walker per lane, as k_walk; but every lane does ONE event per round, and the round ends with the warp
# finishing its parked searches together. A lane whose launch is over (or past the last walker) stays in the loop
# to help: the warp leaves only when no lane is live.
_GPU_DRIVER_COOP_TMPL = '''
def k_walk(S, EV, MX, NUL, DRW, tau, %(tv_arg)s%(p_arg)s%(a)s):
    i = cuda.grid(1)
    lane = I64(cuda.threadIdx.x %% 32)
    live = 0
    s = UZERO
    if i < S.shape[0]:
        s = S[i]
        if EV[i] >= 0:
            live = 1
    t = T(0.0)
    ev = I64(0)
    mx = UZERO
    nu = I64(0)
    dr = I64(0)
    fl = I64(0)
    while True:
        park = 0
        kind = I64(0)
        r = I64(0)
        nd = I64(0)
        nt = I64(0)
        a1 = I64(0)
        a2 = I64(0)
        a3 = I64(0)
        if live == 1:
            code, s, t, tot, d1, kind, r, nd, nt, a1, a2, a3 = step(i, s, t, tau, %(tv_arg)s%(p_arg)s%(a)s)
            dr += d1
            if tot > mx:
                mx = tot
            if code == C_DONE:
                live = 0
            elif code < 0:
                fl = code
                live = 0%(gpu_thin_branch)s
            elif code == C_PARK:
                park = 1
            else:
                ev += 1
                if code == C_NULL:
                    nu += 1
        pm = wballot(park == 1)
        wres = I64(0)
        while pm != 0:
            L = I64(cuda.popc((pm & (-pm)) - I64(1)))
            pm = pm & (pm - I64(1))
            jj = wshfl(i, L)
            kj = wshfl(kind, L)
            b1 = wshfl(a1, L)
            b2 = wshfl(a2, L)
            b3 = wshfl(a3, L)
            w = coop_finish(jj, lane, kj, b1, b2, b3, PR, CX, CS, CM, MK, DD, LF, NLF, QQ, MKS, STM, UPS, NCP,
                            NM, NC, P, R, mtype, t_nc, r_pat, r_kind)
            if lane == L:
                wres = w
        if park == 1:
            code = resume(i, %(p_arg)skind, r, nd, nt, wres, %(a)s)
            if code < 0:
                fl = code
                live = 0
            else:
                ev += 1
                if code == C_NULL:
                    nu += 1
        if wballot(live == 1) == 0:
            break
    if i < S.shape[0]:
        S[i] = s
        if fl < 0:
            EV[i] = fl
        elif EV[i] >= 0:
            EV[i] += ev
        if mx > MX[i]:
            MX[i] = mx
        NUL[i] += nu
        DRW[i] += dr
'''

_RECALC_CPU = '''
def cpu_recalc(EV, PI, NIMG, DD, CUM, P, R, NB, r_pat, r_kind, r_K, r_sh, r_L):
    for i in prange(EV.shape[0]):
        if EV[i] < 0:
            continue
        if set_rates(i, PI, NIMG, DD, CUM, P, R, NB, r_pat, r_kind, r_K, r_sh, r_L) != 0:
            EV[i] = OVERFLOW
'''

_RECALC_GPU = '''
def k_recalc(EV, PI, NIMG, DD, CUM, P, R, NB, r_pat, r_kind, r_K, r_sh, r_L):
    i = cuda.grid(1)
    if i < EV.shape[0]:
        if EV[i] >= 0:
            if set_rates(i, PI, NIMG, DD, CUM, P, R, NB, r_pat, r_kind, r_K, r_sh, r_L) != 0:
                EV[i] = OVERFLOW
'''

_CPU_DRIVER = _render_ksrc(_CPU_DRIVER_TMPL, 0, 0)
_GPU_DRIVER = _render_ksrc(_GPU_DRIVER_TMPL, 0, 0)
_CPU_DRIVER_COOP = _render_ksrc(_CPU_DRIVER_COOP_TMPL, 0, 0)
_GPU_DRIVER_COOP = _render_ksrc(_GPU_DRIVER_COOP_TMPL, 0, 0)

_KERNELS = {}


def _env(jit, flags=(0, 0, 0, 0, 0), gpu=False, params=0, has_tv=0):
    leaf, instr, uf, delta, coop = flags
    env = {"LEAF": int(leaf), "INSTR": int(instr), "UF": int(uf), "DELTA": int(delta),                  # frozen globals: numba folds the branches away
           "COOP": int(coop), "BUD": I64(BUD), "C_EV": I64(C_EV), "C_DONE": I64(C_DONE), "C_PARK": I64(C_PARK),
           "C_NULL": I64(C_NULL), "C_THIN": I64(C_THIN), "PNONE": PNONE,
           "math": math, "np": np, "U": U, "F": F, "T": T, "I64": I64, "I32": I32, "GAMMA": GAMMA, "S40": S40,
           "UZERO": UZERO, "U1": U1, "LIMIT": LIMIT, "OVERFLOW": OVERFLOW, "BADSEL": BADSEL, "BLK": BLK,
           "JMAX": JMAX, "mulhi": jit(_mulhi), "mix": jit(_mix), "nlog": jit(_nlog)}
    exec(rk.KRATE_SRC, env)
    env["krate"] = jit(env["krate"])
    exec(_render_ksrc(_KSRC_TMPL, params=params, has_tv=has_tv), env)
    fs = ["ctxok", "match", "cxof", "slot_free", "merge_uf", "cm_add", "pair_exact", "strip", "fill", "delta_mol",
          "collect", "degree", "note_visits", "split_bfs", "relabel", "set_rates", "thin_accept", "dirty", "walk", "run_init"]
    if coop:
        exec(_render_ksrc(_KSRC_COOP_TMPL, params=params, has_tv=has_tv), env)
        fs += ["split_bfs_b", "apply_ops", "unsplit_null", "split_relabel", "tail", "step", "resume", "cpu_finish"]
        if gpu:
            from numba import config, cuda
            env["cuda"] = cuda
            exec(WPRIM_SIM if config.ENABLE_CUDASIM else WPRIM_GPU, env)
            exec(KSRC_WARP, env)
            fs += ["wballot", "wshfl", "wsum", "wsync", "coop_chunk", "coop_collect", "coop_split", "coop_relabel",
                   "coop_finish"]
    for f in fs:
        env[f] = jit(env[f])
    return env


def cpu_kernels(flags=(0, 0, 0, 0, 0), params=0, has_tv=0):
    p = int(bool(params))
    tv = int(bool(has_tv))
    k = ("cpu", NRT, BUD, p, tv) + tuple(flags)
    if k not in _KERNELS:
        import numba as nb
        env = _env(nb.njit(error_model="numpy", _nrt=NRT), flags, params=p, has_tv=tv)
        env["prange"] = nb.prange
        tmpl = _CPU_DRIVER_COOP_TMPL if flags[4] else _CPU_DRIVER_TMPL
        exec(_render_ksrc(tmpl, params=p, has_tv=tv), env)
        cw = nb.njit(parallel=True, error_model="numpy", _nrt=NRT)(env["cpu_walk"])
        ci = nb.njit(parallel=True, error_model="numpy", _nrt=NRT)(env["cpu_init"])
        if p:
            exec(_RECALC_CPU, env)
            cr = nb.njit(parallel=True, error_model="numpy", _nrt=NRT)(env["cpu_recalc"])
            _KERNELS[k] = (cw, ci, cr)
        else:
            _KERNELS[k] = (cw, ci)
    return _KERNELS[k]


def gpu_kernels(flags=(0, 0, 0, 0, 0), params=0, has_tv=0):
    p = int(bool(params))
    tv = int(bool(has_tv))
    k = ("gpu", BUD, p, tv) + tuple(flags)
    if k not in _KERNELS:
        from ezgillespz._cuda import cuda, kernel_nofma
        env = _env(cuda.jit(device=True), flags, gpu=True, params=p, has_tv=tv)
        env["cuda"] = cuda
        tmpl = _GPU_DRIVER_COOP_TMPL if flags[4] else _GPU_DRIVER_TMPL
        exec(_render_ksrc(tmpl, params=p, has_tv=tv), env)
        kw = cuda.jit(env["k_walk"])
        if tv:
            kw = kernel_nofma(kw)
        if p:
            exec(_RECALC_GPU, env)
            _KERNELS[k] = (kw, cuda.jit(env["k_recalc"]))
        else:
            _KERNELS[k] = kw
    return _KERNELS[k]


def _resolve_gpu_backend(device, hip=False):
    """'cuda', 'metal', 'hip' or None (the CPU) for an engine's device; hip: the engine has an AMD path."""
    d = (device or "cpu").lower()
    if d == "cpu":
        return None
    if d == "gpu" and os.environ.get("EZG_BACKEND", "").strip().lower() in ("hip", "amd", "rocm"):
        d = "hip"
    if d in ("hip", "amd", "rocm"):
        if not hip:
            from ezgillespz._backend import refuse_hip
            refuse_hip("hip", "this gstore engine")
        return "hip"
    if d == "cuda":
        return "cuda"
    if d == "metal":
        return "metal"
    if d == "gpu":
        from ezgillespz._backend import CudaBackend, MetalBackend
        if CudaBackend.is_available():
            return "cuda"
        if MetalBackend.is_available():
            return "metal"
        raise RuntimeError("device='gpu' requested, but neither CUDA nor Metal is available")
    raise ValueError("device %r: one of 'cpu', 'gpu', 'cuda', 'metal', 'hip'" % (device,))


def _metal_runtime(gpu_be, what):
    """(runtime, kernel, wrote) of the Metal host path. On Metal: `_metal`, kernels as they are, nothing to declare. On
    AMD (HIP) the same calls from `_hip_nf`: kernels converted, and the host says which arrays it wrote (its views are
    copies)."""
    if gpu_be == "metal":
        from ezgillespz import _metal
        return _metal, lambda k: k, lambda *arrays: None
    from ezgillespz.nf import _hip_nf
    _hip_nf.check_device(what)
    return _hip_nf, _hip_nf.kernel, _hip_nf.wrote


def _keep_views(gpu_be, *arrays):
    """The host keeps views of these arrays and reads them after a run: on HIP they are copied back after each one."""
    if gpu_be == "hip":
        for a in arrays:
            a.eager = True


# ---------------------------------------------------------------------------------------------------- the engine
class Engine:
    """n walkers of a GStoreModel, all at the same time t (each launch advances every walker by the same tau; the
    waiting time after a launch's end is drawn afresh in the next - exact, waiting times are memoryless).
    device "cpu", "gpu" (CUDA if available else Metal), "cuda", "metal", or "hip" (AMD, opt-in; EZG_BACKEND=hip makes
    "gpu" mean it); it runs the Metal kernels, converted. seeds per walker: seeds_for(n, seed).
    variant: None (the default) is "base+coop" on the GPU and "base" on the CPU (31 Oct 2026: coop is what
    keeps the GPU ahead of the CPU on large gels; on the CPU it gains nothing). Both give the same walkers bit for bit."""

    def __init__(self, gm, n, seed=1, device="cpu", tpb=None, variant=None):
        gpu_be = _resolve_gpu_backend(device, hip=True)
        is_gpu = gpu_be is not None
        if tpb is None:
            tpb = 32 if gpu_be in ("metal", "hip") else 128
        if variant is None:
            variant = "base+coop" if is_gpu else "base"
        if variant not in VARIANTS:
            raise ValueError("variant %r: one of %s" % (variant, ", ".join(sorted(VARIANTS))))
        self.gm, self.n, self.device, self.tpb = gm, int(n), device, tpb
        self._gpu_backend = gpu_be
        self.variant, self.vflags = variant, VARIANTS[variant]
        if self.vflags[4] and is_gpu and tpb % 32:
            raise ValueError("coop: tpb must be a multiple of 32 (a warp finishes its own walkers' searches)")
        NM, NC, P, R, NB = gm.NM, gm.NC, gm.P, gm.R, gm.NB
        self.t = 0.0
        self.kernel_seconds = 0.0
        self.gpu_seconds = 0.0
        self._static = tuple(gm.tab[k.strip()] for k in STATIC.split(","))
        self._dims = (I64(NM), I64(NC), I64(P), I64(R), I64(NB), gm.invs)
        if gpu_be in ("metal", "hip"):
            from ezgillespz.nf import _gstore_metal as gm_metal
            _metal, self._kernel, self._wrote = _metal_runtime(gpu_be, "gstore.Engine")
            self._metal = _metal
            self._gm_metal = gm_metal
            self._m_compact = gm_metal.can_use_compact(gm)
            self._m_state, views, self._m_state_offs = gm_metal.alloc_packed_state(
                gm, self.n, zero=(not self._m_compact or self.n == 0), rt=_metal
            )
            _keep_views(gpu_be, self._m_state)
            for k, v in views.items():
                setattr(self, k, v)
            self.S[:] = rk.seeds_for(self.n, seed)
            if self._m_compact:
                self._m_cstate, self._m_cstate_offs = gm_metal.alloc_compact_private_state(gm, self.n, rt=_metal)
            else:
                self._m_cstate, self._m_cstate_offs = None, None
            self._m_tbl, self._m_tbl_offs = gm_metal.pack_static_tables(gm, rt=_metal)
            self._m_prm = _metal.device_array(gm_metal._PARAM_STRUCT_BYTES, np.uint8, zero=False)
            self._m_prm_view = self._m_prm._mapped_view()
            self._m_run_cache = None
            if self.n > 0:
                if self._m_compact:
                    pbytes = gm_metal.pack_params(
                        self._m_cstate_offs, self._m_tbl_offs, gm, self.n, 0.0, host_offs=self._m_state_offs
                    )
                    self._m_prm_view[:] = np.frombuffer(pbytes, dtype=np.uint8)
                    self._wrote(self._m_prm)
                    k_init, _, k_export = map(self._kernel, gm_metal.metal_kernels(
                        self.vflags, BUD, JMAX, compact=1, gm=gm))
                    blocks = (self.n + self.tpb - 1) // self.tpb
                    exp_blocks = (self.n * 32 + 127) // 128
                    _metal.dispatch_batch([
                        {"pipe": k_init.pipeline(), "blocks": blocks, "tpb": self.tpb,
                         "arrays": (self._m_cstate, self._m_tbl, self._m_prm, self._m_state)},
                        {"pipe": k_export.pipeline(), "blocks": exp_blocks, "tpb": 128,
                         "arrays": (self._m_cstate, self._m_state, self._m_prm)},
                    ], single_encoder=True)
                else:
                    pbytes = gm_metal.pack_params(self._m_state_offs, self._m_tbl_offs, gm, self.n, 0.0)
                    self._m_prm_view[:] = np.frombuffer(pbytes, dtype=np.uint8)
                    self._wrote(self._m_prm)
                    k_init, _ = map(self._kernel, gm_metal.metal_kernels(self.vflags, BUD, JMAX, compact=0, gm=gm))
                    blocks = (self.n + self.tpb - 1) // self.tpb
                    k_init[blocks, self.tpb](self._m_state, self._m_tbl, self._m_prm, self._m_state)
            return
        self.ST = np.tile(gm.st0, (self.n, 1))
        self.PR = -np.ones((self.n, NM * NC), I32)
        self.CX = np.tile(np.arange(NM, dtype=I32), (self.n, 1))
        self.CS = np.ones((self.n, NM), I32)
        self.CM = np.zeros((self.n, NM * P), I32)
        self.MK = np.zeros((self.n, NM * P), I32)
        self.IMG = -np.ones((self.n, max(gm.NIMGS, 1)), I32)     # compact (gstore 4): sum over p of |class(p)|
        self.IPOS = -np.ones((self.n, max(gm.NIMGS, 1)), I32)
        self.NIMG = np.zeros((self.n, P), I32)
        self.DD = np.zeros((self.n, R), I64)
        self.CUM = np.zeros((self.n, R + NB + 1), U)
        self.LF = np.zeros((self.n, NM), I32)
        self.NLF = np.zeros(self.n, I32)
        self.QQ = np.zeros((self.n, NM), I32)
        self.MKS = np.zeros((self.n, NM), I64)
        self.STM = np.zeros(self.n, I64)
        self.DIR = np.zeros((self.n, gm.DMAX), I32)
        self.SEL = np.zeros((self.n, 2), I32)
        self.JS = np.zeros((self.n, gm.CMAX), I32)
        self.VIS = np.zeros(self.n, I64)
        self.VMX = np.zeros(self.n, I64)
        self.VHI = np.zeros((self.n, 32), I64)
        self.UPS = np.tile(np.arange(NM, dtype=I32), (self.n, 1))
        self.NCP = np.zeros(self.n, I64)
        self.NMT = np.zeros((self.n, 3), I64)
        self.S = rk.seeds_for(self.n, seed)
        self.EV = np.zeros(self.n, I64)
        self.MX = np.zeros(self.n, U)
        self.NUL = np.zeros(self.n, I64)
        self.DRW = np.zeros(self.n, I64)
        _, cpu_init = cpu_kernels(self.vflags)
        cpu_init(self.EV, *self._st(), *self._dims, *self._static)
        if gpu_be == "cuda":
            from numba import cuda
            self._cuda = cuda
            self._d = {k: cuda.to_device(getattr(self, k)) for k in self.state_names()}
            self._dstatic = tuple(cuda.to_device(a) if isinstance(a, np.ndarray) else a for a in self._static)

    def _st(self):
        return [getattr(self, k.strip()) for k in STATE.split(",")]

    def images(self, w, p):
        """Pattern p's image list of walker w, in list order (site indices)."""
        o = self.gm.p_off_list[p]
        return self.IMG[w, o:o + int(self.NIMG[w, p])]

    def img_full(self, w=None):
        """IMG in gstore 1-3's layout (P x NM x NC per walker, -1 padded): for comparisons with older results."""
        gm = self.gm
        ws = range(self.n) if w is None else [w]
        out = -np.ones((len(ws), gm.P * gm.NSITE), I32)
        for q, ww in enumerate(ws):
            for p in range(gm.P):
                o0, o1 = gm.p_off_list[p], gm.p_off_list[p + 1]
                out[q, p * gm.NSITE:p * gm.NSITE + (o1 - o0)] = self.IMG[ww, o0:o1]
        return out if w is None else out[0]

    def ipos_full(self, w=None):
        """IPOS in gstore 1-3's layout (entry p x NSITE + s, -1 where s is not in p's class or not an image)."""
        gm = self.gm
        sc, sr, pc = gm.tab["s_cls"], gm.tab["s_rank"], gm.tab["p_cls"]
        ws = range(self.n) if w is None else [w]
        out = -np.ones((len(ws), gm.P * gm.NSITE), I32)
        for q, ww in enumerate(ws):
            for p in range(gm.P):
                sel = np.nonzero(sc == pc[p])[0]
                out[q, p * gm.NSITE + sel] = self.IPOS[ww, gm.p_off_list[p] + sr[sel]]
        return out if w is None else out[0]

    def state_names(self):
        return ("S", "EV", "MX", "NUL", "DRW") + tuple(x.strip() for x in STATE.split(","))

    def semantic_names(self, labels=True):
        """The arrays the law is about: what 'new = old' compares across variants. labels=False drops the ones a
        change of complex identity may legitimately permute (SEMANTIC_NOLABEL) - what the `uf` variant is checked
        on, since there a label is a slot."""
        return tuple(x.strip() for x in (SEMANTIC if labels else SEMANTIC_NOLABEL).split(","))

    def labels(self, w=0):
        """The complex of every molecule, with `uf`'s indirection resolved: the partition means something, the
        numbers are internal."""
        lab = self.CX[w].astype(np.int64).copy()
        if self.vflags[2]:
            up = self.UPS[w].astype(np.int64)
            for _ in range(64):
                nxt = up[lab]
                if np.array_equal(nxt, lab):
                    break
                lab = nxt
        return lab

    def sizes(self, w=0):
        """Molecules per complex label, for this walker (resolves `uf`)."""
        return np.bincount(self.labels(w), minlength=self.gm.NM)

    def _cs(self):
        """Complex sizes per walker. `uf` keeps CS at the slot root, which is the same multiset either way; this
        rebuilds it from the resolved labels so every read below is variant-independent."""
        if not self.vflags[2]:
            return self.CS
        return np.stack([self.sizes(w) for w in range(self.n)])

    def cut_hist(self):
        """(searches, mean molecules scanned per search, worst single search, merge log2 histogram, split log2
        histogram) - all zero unless the variant instruments (VARIANTS: '...+instr')."""
        h = self.VHI.sum(axis=0)
        n = int(h.sum())
        return n, float(self.VIS.sum()) / max(n, 1), int(self.VMX.max()), h[:16], h[16:]

    def warp_max(self, width=32):
        """The worst single search in each group of `width` consecutive walkers - what a GPU warp waits for, since
        walker i runs in warp i // 32 under the one-walker-per-thread layout."""
        n = (self.n // width) * width
        if n == 0:
            return np.zeros(0, I64)
        return self.VMX[:n].reshape(-1, width).max(axis=1)

    def run(self, tau, chunks=1):
        """Advance every walker by tau (chunks launches of tau / chunks each)."""
        from .._inputs import segment_args
        segment_args(None, 0, tau, chunks)   # sweep 1 Dec F2: tau NaN hung, chunks -2 did nothing, tau -1 set t
        import time
        chunks = int(chunks)
        h = float(tau) / chunks
        if self._gpu_backend in ("metal", "hip"):
            t0 = time.perf_counter()
            if self.n > 0 and chunks > 0:
                lanes = self._gm_metal.choose_lanes(self.vflags, self.n, self.gm.NM, hip=self._gpu_backend == "hip")
                rkey = (lanes, BUD, JMAX, self._m_compact)
                rc = self._m_run_cache
                if rc is None or rc[0] != rkey:
                    blocks = (self.n * lanes + self.tpb - 1) // self.tpb
                    if self._m_compact:
                        _, k_walk, k_export = map(self._kernel, self._gm_metal.metal_kernels(
                            self.vflags, BUD, JMAX, compact=1, gm=self.gm, lanes=lanes
                        ))
                        exp_blocks = (self.n * 32 + 127) // 128
                        rc = (rkey, blocks, k_walk.pipeline(), k_export.pipeline(), exp_blocks)
                    else:
                        _, k_walk = map(self._kernel, self._gm_metal.metal_kernels(
                            self.vflags, BUD, JMAX, compact=0, gm=self.gm, lanes=lanes
                        ))
                        rc = (rkey, blocks, k_walk.pipeline(), None, 0)
                    self._m_run_cache = rc
                _, blocks, walk_pipe, exp_pipe, exp_blocks = rc
                self._gm_metal.update_params_tau(self._m_prm_view, h)
                self._wrote(self._m_prm)
                if self._m_compact:
                    ops = [
                        {"pipe": walk_pipe, "blocks": blocks, "tpb": self.tpb,
                         "arrays": (self._m_cstate, self._m_tbl, self._m_prm), "repeat": chunks},
                        {"pipe": exp_pipe, "blocks": exp_blocks, "tpb": 128,
                         "arrays": (self._m_cstate, self._m_state, self._m_prm)},
                    ]
                    gs = self._metal.dispatch_batch(ops, single_encoder=True)
                else:
                    ops = [
                        {"pipe": walk_pipe, "blocks": blocks, "tpb": self.tpb,
                         "arrays": (self._m_state, self._m_tbl, self._m_prm), "repeat": chunks},
                    ]
                    gs = self._metal.dispatch_batch(ops, single_encoder=True)
                if gs is not None:
                    self.gpu_seconds += gs
            self.kernel_seconds += time.perf_counter() - t0
            self.t += float(tau)
            return
        for _ in range(chunks):
            t0 = time.perf_counter()
            if self._gpu_backend is None:
                cpu_walk, _ = cpu_kernels(self.vflags)
                cpu_walk(self.S, self.EV, self.MX, self.NUL, self.DRW, T(h), *self._st(), *self._dims, *self._static)
            else:
                k = gpu_kernels(self.vflags)
                d = self._d
                blocks = (self.n + self.tpb - 1) // self.tpb
                k[blocks, self.tpb](d["S"], d["EV"], d["MX"], d["NUL"], d["DRW"], T(h),
                                    *[d[x.strip()] for x in STATE.split(",")], *self._dims, *self._dstatic)
                self._cuda.synchronize()
            self.kernel_seconds += time.perf_counter() - t0
            self.t += h
        if self._gpu_backend == "cuda":
            for k in self.state_names():
                self._d[k].copy_to_host(getattr(self, k))

    # .................................................................... reads
    def flags(self):
        return int((self.EV < 0).sum())

    def bonds(self):
        return (self.PR >= 0).sum(axis=1) // 2

    def complexes(self):
        return (self._cs() > 0).sum(axis=1)

    def largest(self):
        return self._cs().max(axis=1)

    def size_hist(self, smax):
        """(n, smax + 1): complexes of each size 1..smax, sizes above smax in the last bin."""
        out = np.zeros((self.n, smax + 1), I64)
        cs = self._cs()
        for w in range(self.n):
            c = cs[w][cs[w] > 0]
            out[w, :smax] = np.bincount(np.minimum(c, smax + 1), minlength=smax + 2)[1:smax + 1]
            out[w, smax] = int((c > smax).sum())
        return out

    def free_sites(self, type_name, comp_name):
        gm = self.gm
        t = gm.ti[type_name]
        cs = [c for c, (cn, _) in enumerate(gm.comps[type_name]) if cn == comp_name]
        ms = np.nonzero(gm.mtype == t)[0]
        idx = np.array([m * gm.NC + c for m in ms for c in cs], np.int64)
        return (self.PR[:, idx] < 0).sum(axis=1)

    def species(self, w=0):
        """The walker's complexes as rbengine Complex objects."""
        return [c for c, _, _ in self.species_map(w)]

    def species_map(self, w=0):
        """[(rbengine Complex, its complex label, the global molecule index of each of its molecules)] - the map the
        checks need to translate rbengine's embeddings back to this walker's sites."""
        rb = rbe
        gm = self.gm
        out = []
        lab_of = self.labels(w)
        for lab in np.unique(lab_of):
            ms = np.nonzero(lab_of == lab)[0]
            ix = {int(m): q for q, m in enumerate(ms)}
            mols = []
            for m in ms:
                t = gm.tnames[int(gm.mtype[m])]
                comps = []
                for c, (cn, sts) in enumerate(gm.comps[t]):
                    s = int(m) * gm.NC + c
                    p = int(self.PR[w, s])
                    pr = None if p < 0 else (ix[p // gm.NC], p - (p // gm.NC) * gm.NC)
                    comps.append([cn, sts[int(self.ST[w, s])] if sts else None, pr])
                mols.append([t, comps])
            out.append((rb.Complex(mols), int(lab), [int(m) for m in ms]))
        return out

    def bytes_per_walker(self):
        return sum(getattr(self, k).nbytes for k in self.state_names()) // self.n
