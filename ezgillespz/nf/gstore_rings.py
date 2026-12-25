"""
gstore_rings - the graph store with ring closure and ring opening (EXPERIMENTAL: gstore 12, beside nf/gstore.py; docs/GSTORE_LATTICE.md).

Everything nf/gstore.py runs, this runs with the same walkers. New: a model closes rings if it says so, in BNGL

    close: L(r).R(l) -> L(r!1).R(l!1)  k_ring      one pattern, two molecules of ONE complex, no bond between the two sites
    open:  L(r!1).R(l!1) -> L(r).R(l)  k_open      one product: a ring bond opens and the complex stays whole

k_ring is a unimolecular constant of its own. L(r) + R(l) -> ... joins two DIFFERENT complexes only. An unbinding with two
products on a ring bond, and an opening on a bond that holds the complex together, are null events.
GStoreModel(xml, one_bond_per_pair=True): a closure never adds a second bond between two molecules already bonded to each other.
Refused: creating or
deleting molecules, 3+ molecules or 2+ bonds in one pattern, functional rates. Well mixed: positions are in gstore_lattice.
CPU, and NVIDIA GPUs through CUDA. No Metal yet: on a Mac use device="cpu".

    from ezgillespz.nf import gstore_rings as gr
    e = gr.Engine(gr.GStoreModel("rings.xml"), n=256, seed=1)
    e.run(100.0); e.largest(), e.rings(), e.flags()
"""
VERSION = "gstore 12 (24 Dec 2026): ring closure and opening as rules, option one_bond_per_pair, sparse updates for models with many patterns; experimental"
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
C_EV, C_DONE, C_PARK, C_NULL = 0, 1, 2, 3     # coop: step() / resume() codes

from ezgillespz.nf import rbengine as rbe                                  # the package's own reader
from ezgillespz.nf import rule_kernel as rk                                # the package's primitives, unchanged
from ezgillespz.species_kernel import _mulhi, _mix, _nlog, U, F, T, GAMMA, S40, UZERO, U1, LIMIT, OVERFLOW

I64 = np.int64
I32 = np.int32
BLK = rk.INCR_BLOCK
SPARSE_MIN = 8                                     # patterns from which Engine picks the sparse updates
BADSEL = rk.BADSEL
# Trials in the pair-rejection loop before the exact fallback (pair_exact) takes over; the loop terminates
# a.s., so the cap only bounds the work. GSTORE_JMAX overrides it - for the fallback's own check only.
JMAX = int(os.environ.get("GSTORE_JMAX", str(1 << 24)))
# Ring closure: trials drawn from the two image lists before the exact scan (ring_pair) takes over. The acceptance is
# D / (M1 M2) - near 1 in a gel, small in the sol - so the cap is short. Any value samples the same law.
RTRY = int(os.environ.get("GSTORE_RTRY", "16"))

P_MOL, P_BOND = 0, 1                 # pattern kinds
K_ONE, K_TWO, K_RING = 1, 2, 3       # rule kinds: one pattern; two patterns, two complexes; ring closure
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

    def __init__(self, R, rate_bound=1.0e6, bits=None, one_bond_per_pair=False):
        """R: a BioNetGen XML path or an XmlRules. `self.source` keeps the XmlRules (its .rules / .seeds).
        one_bond_per_pair=True: a ring closure never adds a second bond between two molecules already bonded to each
        other, which BNGL cannot say in a pattern when the sites differ. Such a pair is drawn and counted as a null
        event, so every other pair keeps its rate."""
        self.one = int(bool(one_bond_per_pair))
        if isinstance(R, str):
            R = XmlRules(R)
        if isinstance(R, XmlRules):
            self.source, self.name, self.model_id = R, R.name, R.model_id
        else:
            raise Refused("graph store: the model must be local rules given as BioNetGen XML or an XmlRules; got %s"
                          % type(R).__name__)
        self._types(R)
        self._seeds(R)
        self._rules(R)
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
            raise Refused("graph store: rule %s - a disconnected reactant pattern of %d molecules (only ring closure, two "
                          "molecules and one new bond between them, is admitted)" % (rname, len(P.mols)))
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

    @staticmethod
    def _is_closure(r):
        """Ring closure: ONE reactant pattern of two molecules with no bond between them."""
        return len(r.reactants) == 1 and len(r.reactants[0].mols) == 2 and not r.reactants[0].bonds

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
        rb = [r for r in rb if float(r.k) > 0.0]   # a rule with rate constant 0 never fires: dropped, as nf.gstore does
        if not rb:                                 # (rule_constants(0) raised 'math domain error')
            raise Refused("graph store: no rule with a nonzero rate constant")
        self.rb, self.rule_names = rb, [r.name for r in rb]
        self.pkeys, self.pats, self.prep = [], {}, []
        self.r_pat, self.r_npat, self.r_act, self.cent, self.ops, self.nprod, self.r_bop = [], [], [], [], [], [], []
        self.r_kind = []                           # K_ONE / K_TWO / K_RING (r_npat stays the number of patterns)
        k_eff = []
        for r in rb:
            nm = r.name
            if r.ratelaw.get("type") != "Ele" or r.ratelaw.get("totalrate"):
                raise Refused("graph store: rule %s - rate law %s (elementary only; functional rates are not supported)" % (nm, r.ratelaw.get("type")))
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
            closure = self._is_closure(r)
            if closure:
                # each molecule of the pattern is a one-molecule pattern with its own image list; the rule's images are
                # the ordered pairs (image of molecule 0, image of molecule 1) on two molecules of ONE complex
                for mi, mol in enumerate(r.reactants[0].mols):
                    cen = [(0, 0, x[2]) for x in r.centre if x[1] == mi]
                    if len(cen) != 1:
                        raise Refused("graph store: rule %s - a disconnected pattern with %d centre components on molecule %d "
                                      "(ring closure: one on each of the two molecules)" % (nm, len(cen), mi))
                    P1 = rbe.Pattern([mol], [])
                    key, order = self._pattern(nm, P1, cen)
                    if key not in self.pats:
                        self.pats[key] = len(self.pkeys); self.pkeys.append(key); self.prep.append((P1, order))
                    slots.append(self.pats[key])
                    cents.append([(mi, order[0][1])])
            for pi, P in enumerate([] if closure else r.reactants):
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
                    jof[(0 if closure else pi, mi, ci)] = len(cj); cj.append((pi, e))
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
            if closure and act != A_BOND:
                raise Refused("graph store: rule %s - a disconnected reactant pattern that makes no bond (only ring closure is admitted)" % nm)
            if act == A_BOND:
                if len(r.reactants) != 2 and not closure:
                    raise Refused("graph store: rule %s - a bond rule on one connected reactant pattern (ring closure is written "
                                  "with no bond between its two molecules: L(r).R(l) -> L(r!1).R(l!1))" % nm)
                if len(r.products) != 1:
                    raise Refused("graph store: rule %s - a bond rule with %d product patterns (1: the merged complex)" % (nm, len(r.products)))
            if act == A_UNBOND:
                if len(r.reactants) != 1 or self.pkeys[slots[0]][0] != P_BOND:
                    raise Refused("graph store: rule %s - an unbond rule whose reactant is not one bond pattern" % nm)
                if len(r.products) not in (1, 2):          # 2: a bridge splits; 1: a ring bond opens
                    raise Refused("graph store: rule %s - an unbond rule with %d product patterns (1 or 2)" % (nm, len(r.products)))
            if act == A_NONE and len(r.reactants) == 2:
                raise Refused("graph store: rule %s - two reactant patterns and no bond operation" % nm)
            self.r_pat.append((slots + [slots[0]])[:2])
            self.r_npat.append(len(r.reactants))
            self.r_kind.append(K_RING if closure else (K_TWO if len(r.reactants) == 2 else K_ONE))
            self.r_act.append(act)
            self.r_bop.append(next((q for q, o in enumerate(ops) if o[0] in (OP_BOND, OP_UNBOND)), 0))
            self.cent.append(cj)
            self.ops.append(ops)
            self.nprod.append(len(r.products))
            k_eff.append(float(r.k) / float(r.centre_group))
        self.R = len(rb)
        # RINGS compiles the ring code in: a closure rule makes cycles; an opening rule alone still needs its null on a
        # bridge. With neither, the kernel is gstore 8's.
        self.rings = int(any(k == K_RING for k in self.r_kind)
                         or any(a == A_UNBOND and n == 1 for a, n in zip(self.r_act, self.nprod)))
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
        r_kind = np.array(self.r_kind, I32)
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
        # sparse updates (gstore 12). c_ptr[k] = start of site class k's own pointers; the patterns a site of class k in state v
        # can match, in order, are c_pat[c_ptr[b] : c_ptr[b + 1]] with b = c_ptr[k] + v. q_rule: the rules that read a pattern.
        nst = [max(1, len(dict(self.comps[self.tnames[tt]])[next(cn for cn, nid in self.ni.items() if nid == nm)])) for (tt, nm) in cls]
        cp, cq, at0 = [0] * len(cls), [], len(cls)
        for k in range(len(cls)):
            cp[k] = at0
            at0 += nst[k] + 1
        for k in range(len(cls)):
            for v in range(nst[k]):
                cp.append(len(cq))
                cq += [p for p in range(P) if p_cls[p] == k and (int(p_sm[p, 0]) >> v) & 1]
            cp.append(len(cq))
        rules = [[q for q in range(R) if p in (int(r_pat[q, 0]), int(r_pat[q, 1]))] for p in range(P)]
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
            at_msk=np.array([sum(1 << q for q in x) if P <= 64 else 0 for x in self.at], U),     # delta only; refused above 64
            an_msk=np.array([sum(1 << q for q in x) if P <= 64 else 0 for x in self.an], U),
            c_ptr=np.array(cp, I32), c_pat=np.array(cq or [0], I32), q_ptr=np.array(_ptr(rules), I32), q_rule=np.array(_flat(rules) or [0], I32),
            s_cls=s_cls, s_rank=s_rank, p_cls=p_cls, p_off=p_off)

    def summary(self):
        kinds = {P_MOL: "molecule", P_BOND: "bond"}
        return ("%s: %d molecules (%s), %d components max, %d rules, %d patterns (%s); centre groups %s; "
                "fixed-point 2^%d, worst constant rounding %.2e%s"
                % (self.model_id, self.NM, " ".join("%s %d" % (t, int((self.mtype == q).sum())) for t, q in self.ti.items()),
                   self.NC, self.R, self.P, " ".join(kinds[k[0]] for k in self.pkeys),
                   ",".join("%g" % g for g in self.g), self.bits, self.rounding,
                   "; one bond per pair" if self.one else ""))


STATIC = ("mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q, "
          "r_pat, r_kind, r_act, r_nprod, r_bop, r_K, r_sh, r_L, j_ptr, j_slot, j_end, o_ptr, o_code, o_a, o_b, "
          "at_msk, an_msk, s_cls, s_rank, p_cls, p_off, c_ptr, c_pat, q_ptr, q_rule")
# IMG / IPOS (gstore 4): pattern p's list is IMG[w, p_off[p] : p_off[p] + NIMG[w, p]]; IPOS[w, p_off[p] + s_rank[s]]
# is site s's position in it (-1 absent). Read them through Engine.images / Engine.ipos_full, not by hand.
STATE = ("ST, PR, CX, CS, CM, MK, IMG, IPOS, NIMG, DD, CUM, LF, NLF, QQ, MKS, STM, DIR, SEL, JS, "
         "VIS, VMX, VHI, UPS, NCP, NMT, TCH")
DIMS = "NM, NC, P, R, NB, invs"

# Which arrays carry the state the law is about, which are scratch, and which are instrumentation. A variant that
# changes HOW the connectivity search runs (the leaf fast path, a budgeted or cooperative search) leaves the
# semantic arrays bit for bit identical and the scratch arrays different - the search consumes no random words and
# CX is only ever read through equality. "new = old" is therefore checked on SEMANTIC (check_gstore G6), while
# GPU = CPU for one variant is checked on everything (G5).
SEMANTIC = ("S, EV, MX, NUL, DRW, ST, PR, CX, CS, CM, MK, IMG, IPOS, NIMG, DD, CUM, LF, NLF")
SCRATCH = "QQ, MKS, STM, DIR, SEL, JS, TCH"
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
#           It permutes the image lists, so it is "same law, different trajectories", not new = old.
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
KSRC = '''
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


def merge_uf(i, ra, rb, CX, CS, CM, DD, UPS, P, R, r_pat, r_kind, q_ptr, q_rule, TCH):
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
            cm_add(i, small, p, -v, CM, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
            cm_add(i, big, p, v, CM, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
    CS[i, big] = CS[i, big] + CS[i, small]
    CS[i, small] = 0
    UPS[i, small] = I32(big)
    return big


def cm_add(i, lab, p, d, CM, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH):
    """CM[lab, p] += d, with D_r kept exact (D_r = sum over complexes of m1 m2)."""
    if d == 0:
        return
    cur = I64(CM[i, lab * P + p])
    e0 = I64(0)
    e1 = I64(R)
    if SPARSE == 1:                                            # note the pattern for upd_rates; visit its own rules only
        if TCH[i, p] == 0:
            n = I64(TCH[i, 2 * P])
            TCH[i, p] = 1
            TCH[i, P + n] = I32(p)
            TCH[i, 2 * P] = I32(n + 1)
        e0 = I64(q_ptr[p])
        e1 = I64(q_ptr[p + 1])
    for e in range(e0, e1):
        r = I64(e)
        if SPARSE == 1:
            r = I64(q_rule[e])
        if r_kind[r] < 2:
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


def ring_mol(i, m, p, d, MK, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH):
    """Ring closure: DD[r] = sum over complexes of m1 m2 - sum over molecules of k1 k2, the ordered image
    pairs in one complex on two DISTINCT molecules. cm_add keeps the first sum; this keeps the second, and is called
    just before MK[m, p] += d. A relabel moves whole molecules, so it leaves the second sum alone."""
    e0 = I64(0)
    e1 = I64(R)
    if SPARSE == 1:
        e0 = I64(q_ptr[p])
        e1 = I64(q_ptr[p + 1])
    for e in range(e0, e1):
        r = I64(e)
        if SPARSE == 1:
            r = I64(q_rule[e])
        if r_kind[r] != 3:
            continue
        p1 = I64(r_pat[r, 0])
        p2 = I64(r_pat[r, 1])
        if p1 == p and p2 == p:
            DD[i, r] -= d * (2 * I64(MK[i, m * P + p]) + d)
        elif p1 == p:
            DD[i, r] -= d * I64(MK[i, m * P + p2])
        elif p2 == p:
            DD[i, r] -= d * I64(MK[i, m * P + p1])


def ring_pair(i, s, r, p1, p2, IMG, CX, CM, MK, DD, UPS, NIMG, NC, P, p_off):
    """One ordered pair of a ring closure, uniform over the DD[r] admitted pairs (a an image of p1, b of p2, one
    complex, two molecules). First up to RTRY trials from the two lists - given acceptance, uniform. If all fail, an
    exact draw over a scan of the lists: a by its share CM[cx(a), p2] - MK[mol(a), p2], then b uniformly among its
    partners. Both branches are uniform and which one runs is independent of the pair, so the mixture is too. Integers
    only. Returns (s, a, b, words)."""
    n1 = I64(NIMG[i, p1])
    n2 = I64(NIMG[i, p2])
    o1 = I64(p_off[p1])
    o2 = I64(p_off[p2])
    j = I64(0)
    while j < RTRY:
        s = s + GAMMA
        a = I64(IMG[i, o1 + I64(mulhi(mix(s), U(n1)))])
        s = s + GAMMA
        b = I64(IMG[i, o2 + I64(mulhi(mix(s), U(n2)))])
        j += 1
        if a // NC != b // NC and cxof(i, a // NC, CX, UPS) == cxof(i, b // NC, CX, UPS):
            return s, a, b, 2 * j
    s = s + GAMMA
    u = I64(mulhi(mix(s), U(I64(DD[i, r]))))
    a = I64(-1)
    la = I64(-1)
    wa = I64(0)
    for k in range(n1):
        a = I64(IMG[i, o1 + k])
        la = cxof(i, a // NC, CX, UPS)
        wa = I64(CM[i, la * P + p2]) - I64(MK[i, (a // NC) * P + p2])
        if u < wa:
            break
        u -= wa
    s = s + GAMMA
    v = I64(mulhi(mix(s), U(wa)))
    b = I64(-1)
    for k in range(n2):
        b = I64(IMG[i, o2 + k])
        if b // NC != a // NC and cxof(i, b // NC, CX, UPS) == la:
            if v == 0:
                break
            v -= 1
    return s, a, b, 2 * j + 2


def paired(i, ma, mb, PR, NC, mtype, t_nc):
    """Are two molecules bonded to each other? (one_bond_per_pair: a closure between them is then a null event)"""
    for c in range(I64(t_nc[I64(mtype[ma])])):
        q = I64(PR[i, ma * NC + c])
        if q >= 0 and q // NC == mb:
            return 1
    return 0


def pair_exact(i, s, r, p1, p2, IMG, CX, CM, DD, UPS, NIMG, NC, P, p_off):
    """The exact sampler the rejection loop falls back to at JMAX trials. The valid ordered pairs of a two-pattern rule are (a, b), a an image of p1, b one of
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


def strip(i, m, ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD, UPS, NMT, NM, NC, P, R, r_pat, r_kind, q_ptr, q_rule, TCH, mtype, t_nc, s_cls, s_rank, p_cls, p_off, c_ptr, c_pat):
    """Remove every image owned by molecule m from the lists, by IPOS (never by a re-test). IMG / IPOS are compact
    (gstore 4, README item 3): pattern p's lists span only the sites of its centre's class, at p_off[p]; a site of
    another class can never be an image of p, so it is skipped (its full-layout IPOS entry was always -1)."""
    nc = I64(t_nc[I64(mtype[m])])
    lab = cxof(i, m, CX, UPS)
    if SPARSE == 1:                                            # sites outside, patterns inside: each list sees the same order
        for c in range(nc):
            s = m * NC + c
            b = I64(c_ptr[I64(s_cls[s])]) + I64(ST[i, s])
            for e in range(I64(c_ptr[b]), I64(c_ptr[b + 1])):
                p = I64(c_pat[e])
                po = I64(p_off[p])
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
                if RINGS == 1:
                    ring_mol(i, m, p, I64(-1), MK, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
                MK[i, m * P + p] = MK[i, m * P + p] - 1
                cm_add(i, lab, p, I64(-1), CM, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
        return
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
            if RINGS == 1:
                ring_mol(i, m, p, I64(-1), MK, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
            MK[i, m * P + p] = MK[i, m * P + p] - 1
            cm_add(i, lab, p, -1, CM, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)


def fill(i, m, ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD, UPS, NMT, NM, NC, P, R, r_pat, r_kind, q_ptr, q_rule, TCH,
         mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q, s_cls, s_rank, p_cls, p_off, c_ptr, c_pat):
    """Test every (site of m, pattern) and add the images."""
    nc = I64(t_nc[I64(mtype[m])])
    lab = cxof(i, m, CX, UPS)
    if SPARSE == 1:
        for c in range(nc):
            s = m * NC + c
            b = I64(c_ptr[I64(s_cls[s])]) + I64(ST[i, s])
            for e in range(I64(c_ptr[b]), I64(c_ptr[b + 1])):
                p = I64(c_pat[e])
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
                    if RINGS == 1:
                        ring_mol(i, m, p, I64(1), MK, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
                    MK[i, m * P + p] = MK[i, m * P + p] + 1
                    cm_add(i, lab, p, I64(1), CM, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
        return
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
                if RINGS == 1:
                    ring_mol(i, m, p, I64(1), MK, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
                MK[i, m * P + p] = MK[i, m * P + p] + 1
                cm_add(i, lab, p, 1, CM, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)


def delta_mol(i, m, msk, ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD, UPS, NMT, NM, NC, P, R, r_pat, r_kind, q_ptr, q_rule, TCH,
              mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q, s_cls, s_rank, p_cls, p_off, c_ptr, c_pat):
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
                if RINGS == 1:
                    ring_mol(i, m, p, I64(1), MK, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
                MK[i, m * P + p] = MK[i, m * P + p] + 1
                cm_add(i, lab, p, 1, CM, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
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
                if RINGS == 1:
                    ring_mol(i, m, p, I64(-1), MK, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
                MK[i, m * P + p] = MK[i, m * P + p] - 1
                cm_add(i, lab, p, -1, CM, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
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
    """Interleaved breadth-first from ma and from mb after the bond between them has gone. Side A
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


def relabel(i, at, n, newlab, CX, CS, CM, MK, DD, QQ, UPS, P, R, r_pat, r_kind, q_ptr, q_rule, TCH, ST, IPOS, NC, mtype, t_nc, s_cls, s_rank, p_off, c_ptr, c_pat):
    """Move the n molecules in QQ[at:at+n] to complex newlab, carrying their pattern counts."""
    old = cxof(i, I64(QQ[i, at]), CX, UPS)
    for e in range(n):
        m = I64(QQ[i, at + e])
        CX[i, m] = I32(newlab)
        if SPARSE == 1:                                        # its images one by one (the lists and states are still the old ones)
            for c in range(I64(t_nc[I64(mtype[m])])):
                s = m * NC + c
                b = I64(c_ptr[I64(s_cls[s])]) + I64(ST[i, s])
                for q in range(I64(c_ptr[b]), I64(c_ptr[b + 1])):
                    p = I64(c_pat[q])
                    if IPOS[i, I64(p_off[p]) + I64(s_rank[s])] >= 0:
                        cm_add(i, old, p, I64(-1), CM, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
                        cm_add(i, newlab, p, I64(1), CM, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
            continue
        for p in range(P):
            d = I64(MK[i, m * P + p])
            if d != 0:
                cm_add(i, old, p, -d, CM, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
                cm_add(i, newlab, p, d, CM, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
    CS[i, old] = CS[i, old] - I32(n)
    CS[i, newlab] = CS[i, newlab] + I32(n)


def set_rates(i, NIMG, DD, CUM, P, R, NB, r_pat, r_kind, r_K, r_sh, r_L):
    """Every rule's fixed-point rate from the image lists (A2); the block sums and the total after."""
    ovf = 0
    for r in range(R):
        if r_kind[r] == 1:
            a = U(I64(NIMG[i, I64(r_pat[r, 0])]))
        elif RINGS == 1 and r_kind[r] == 3:
            if DD[i, r] < 0:
                return 2
            a = U(I64(DD[i, r]))
        else:
            n1 = I64(NIMG[i, I64(r_pat[r, 0])])
            n2 = I64(NIMG[i, I64(r_pat[r, 1])])
            v = n1 * n2 - DD[i, r]
            if v < 0:
                return 2
            a = U(v)
        if a > (r_L[r] >> U(2)):
            ovf = 1
            a = UZERO
        CUM[i, r] = krate(a, r_K[r], I64(r_sh[r]))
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


def upd_rates(i, NIMG, DD, CUM, P, R, NB, r_pat, r_kind, r_K, r_sh, r_L, q_ptr, q_rule, TCH):
    """set_rates for the rules of the patterns cm_add noted since the last call: every other rule's counts, so its rate, are
    what they were. The block sums and the total move by the difference (integers, exact)."""
    ovf = 0
    TOT = R + NB
    for k in range(I64(TCH[i, 2 * P])):
        p = I64(TCH[i, P + k])
        TCH[i, p] = 0
        for e in range(I64(q_ptr[p]), I64(q_ptr[p + 1])):
            r = I64(q_rule[e])
            if r_kind[r] == 1:
                a = U(I64(NIMG[i, p]))
            else:
                v = I64(DD[i, r])
                if not (RINGS == 1 and r_kind[r] == 3):
                    v = I64(NIMG[i, I64(r_pat[r, 0])]) * I64(NIMG[i, I64(r_pat[r, 1])]) - v
                if v < 0:
                    ovf = 2
                    v = I64(0)
                a = U(v)
            if a > (r_L[r] >> U(2)):
                ovf = 1
                a = UZERO
            new = krate(a, r_K[r], I64(r_sh[r]))
            old = CUM[i, r]
            if new != old:
                b = R + r // BLK
                CUM[i, r] = new
                CUM[i, b] = CUM[i, b] - old + new
                CUM[i, TOT] = CUM[i, TOT] - old + new
    TCH[i, 2 * P] = 0
    return ovf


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


def apply_states(i, r, ST, JS, o_ptr, o_code, o_a, o_b):
    """The rule's state changes, once the event is known to happen: a null event must leave the states alone."""
    for e in range(I64(o_ptr[r]), I64(o_ptr[r + 1])):
        if o_code[e] == 1:
            ST[i, I64(JS[i, I64(o_a[e])])] = np.int8(o_b[e])


def walk(i, s, tau, ST, PR, CX, CS, CM, MK, IMG, IPOS, NIMG, DD, CUM, LF, NLF, QQ, MKS, STM, DIR, SEL, JS,
         VIS, VMX, VHI, UPS, NCP, NMT, TCH,
         NM, NC, P, R, NB, invs,
         mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q,
         r_pat, r_kind, r_act, r_nprod, r_bop, r_K, r_sh, r_L, j_ptr, j_slot, j_end, o_ptr, o_code, o_a, o_b,
         at_msk, an_msk, s_cls, s_rank, p_cls, p_off, c_ptr, c_pat, q_ptr, q_rule):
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
        # ---- the images: one per reactant pattern
        if r_kind[r] == 1:
            p = I64(r_pat[r, 0])
            n = U(I64(NIMG[i, p]))
            u = UZERO
            if n > U1:
                s = s + GAMMA
                u = mulhi(mix(s), n)
            SEL[i, 0] = IMG[i, I64(p_off[p]) + I64(u)]
            draws += 1
        elif RINGS == 1 and r_kind[r] == 3:
            s, a, bb, nw = ring_pair(i, s, r, I64(r_pat[r, 0]), I64(r_pat[r, 1]), IMG, CX, CM, MK, DD, UPS, NIMG, NC, P, p_off)
            draws += nw
            SEL[i, 0] = I32(a)
            SEL[i, 1] = I32(bb)
            if ONEB == 1:                                      # one bond per pair: already bonded, a null event
                if paired(i, a // NC, bb // NC, PR, NC, mtype, t_nc) == 1:
                    nulls += 1
                    ev += 1
                    continue
        else:
            p1 = I64(r_pat[r, 0])
            p2 = I64(r_pat[r, 1])
            n1 = U(I64(NIMG[i, p1]))
            n2 = U(I64(NIMG[i, p2]))
            j = I64(0)
            a = I64(-1)
            bb = I64(-1)
            while j < JMAX:
                s = s + GAMMA
                a = I64(IMG[i, I64(p_off[p1]) + I64(mulhi(mix(s), n1))])
                s = s + GAMMA
                bb = I64(IMG[i, I64(p_off[p2]) + I64(mulhi(mix(s), n2))])
                j += 1
                if cxof(i, a // NC, CX, UPS) != cxof(i, bb // NC, CX, UPS):
                    break
            draws += 2 * j
            # gstore 8: the loop is gstore 4's (no loop-carried flag); the fallback test runs once, after the loop
            if j >= JMAX and (j == 0 or cxof(i, a // NC, CX, UPS) == cxof(i, bb // NC, CX, UPS)):   # all JMAX trials rejected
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
                    merge_uf(i, ca, cb, CX, CS, CM, DD, UPS, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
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
                    relabel(i, I64(0), nsm, big, CX, CS, CM, MK, DD, QQ, UPS, P, R, r_pat, r_kind, q_ptr, q_rule, TCH, ST, IPOS, NC, mtype, t_nc, s_cls, s_rank, p_off, c_ptr, c_pat)
                    NLF[i] = NLF[i] + 1
                    LF[i, I64(NLF[i]) - 1] = I32(small)
        # ---- the ops
        for e in range(I64(o_ptr[r]), I64(o_ptr[r + 1])):
            oc = o_code[e]
            if oc == 1:                                        # after the null test below (gstore 10)
                continue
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
            if RINGS == 1 and w != 0 and r_nprod[r] == 1:   # a ring opening on a bridge: null, put it back
                s1 = I64(JS[i, I64(o_a[bo])])
                s2 = I64(JS[i, I64(o_b[bo])])
                PR[i, s1] = I32(s2)
                PR[i, s2] = I32(s1)
                nulls += 1
                ev += 1
                continue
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
                relabel(i, at, npc, nl, CX, CS, CM, MK, DD, QQ, UPS, P, R, r_pat, r_kind, q_ptr, q_rule, TCH, ST, IPOS, NC, mtype, t_nc, s_cls, s_rank, p_off, c_ptr, c_pat)
                if UF == 1:
                    UPS[i, nl] = I32(nl)
        if DELTA == 0:                                         # strip by the old states (gstore 12: before the state change)
            for e in range(nd):
                strip(i, I64(DIR[i, e]), ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD, UPS, NMT, NM, NC, P, R, r_pat, r_kind, q_ptr, q_rule, TCH, mtype, t_nc, s_cls, s_rank, p_cls, p_off, c_ptr, c_pat)
        apply_states(i, r, ST, JS, o_ptr, o_code, o_a, o_b)
        # ---- the images of every dirty molecule: strip by IPOS, then re-test
        if DELTA == 1:
            for e in range(nd):
                m = I64(DIR[i, e])
                msk = at_msk[r] if e < nt else an_msk[r]
                delta_mol(i, m, msk, ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD,
                          UPS, NMT, NM, NC, P, R, r_pat, r_kind, q_ptr, q_rule, TCH, mtype, c_name, t_nc, p_kind, p_t, p_cn,
                          p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q, s_cls, s_rank, p_cls, p_off, c_ptr, c_pat)
        else:
            for e in range(nd):
                fill(i, I64(DIR[i, e]), ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD, UPS, NMT, NM, NC, P, R, r_pat, r_kind, q_ptr, q_rule, TCH,
                     mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q, s_cls, s_rank, p_cls, p_off, c_ptr, c_pat)
        if SPARSE == 1:
            bad = upd_rates(i, NIMG, DD, CUM, P, R, NB, r_pat, r_kind, r_K, r_sh, r_L, q_ptr, q_rule, TCH)
        else:
            bad = set_rates(i, NIMG, DD, CUM, P, R, NB, r_pat, r_kind, r_K, r_sh, r_L)
        if bad != 0:
            ev = OVERFLOW
            break
        ev += 1
    return s, ev, mx, nulls, draws


def run_init(i, ST, PR, CX, CS, CM, MK, IMG, IPOS, NIMG, DD, CUM, LF, NLF, QQ, MKS, STM, DIR, SEL, JS,
             VIS, VMX, VHI, UPS, NCP, NMT, TCH,
             NM, NC, P, R, NB, invs,
             mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q,
             r_pat, r_kind, r_act, r_nprod, r_bop, r_K, r_sh, r_L, j_ptr, j_slot, j_end, o_ptr, o_code, o_a, o_b,
         at_msk, an_msk, s_cls, s_rank, p_cls, p_off, c_ptr, c_pat, q_ptr, q_rule):
    for p in range(P):
        NIMG[i, p] = 0
    for k in range(I64(p_off[P])):
        IPOS[i, k] = -1
        IMG[i, k] = -1
    for m in range(NM):
        fill(i, m, ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD, UPS, NMT, NM, NC, P, R, r_pat, r_kind, q_ptr, q_rule, TCH,
             mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q, s_cls, s_rank, p_cls, p_off, c_ptr, c_pat)
    for k in range(2 * P + 1):
        TCH[i, k] = 0
    return set_rates(i, NIMG, DD, CUM, P, R, NB, r_pat, r_kind, r_K, r_sh, r_L)
'''

# The cooperative search (variant coop): the park / resume path, shared by both devices
KSRC_COOP = '''
# ---------------------------------------------------------------------------------------------- the cooperative search
# Cooperative searches: the GPU warp waits for the slowest of its 32 walkers'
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
# Without ring rules every walker graph is a forest, so two lanes of one chunk never discover the same
# molecule and plain marks are race-free. With them (RINGS, gstore 9) two lanes can: coop_chunk then has each lane claim
# its molecule in MKS and read the claim back, and only the lane that holds it appends. Which lane wins changes the
# queue ORDER only (scratch); the set, the sizes and so every semantic array do not depend on it.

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


def apply_ops(i, r, PR, JS, o_ptr, o_code, o_a, o_b):
    """The rule's bond ops on the centre sites (walk's '---- the ops', verbatim); the states follow in apply_states."""
    for e in range(I64(o_ptr[r]), I64(o_ptr[r + 1])):
        oc = o_code[e]
        if oc == 1:
            continue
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


def unsplit_null(i, r, w, PR, JS, o_ptr, o_a, o_b, r_bop, r_nprod):
    """Is the unbond a null event? The two-product rule on a ring bond (w = 0), or the ring opening on a
    bridge (w != 0 with one product): the bond goes back. Returns 1 for a null event."""
    if (w == 0 and r_nprod[r] == 2) or (RINGS == 1 and w != 0 and r_nprod[r] == 1):
        bo = I64(o_ptr[r]) + I64(r_bop[r])
        s1 = I64(JS[i, I64(o_a[bo])])
        s2 = I64(JS[i, I64(o_b[bo])])
        PR[i, s1] = I32(s2)
        PR[i, s2] = I32(s1)
        return 1
    return 0


def split_relabel(i, w, CX, CS, CM, MK, DD, LF, NLF, QQ, UPS, NCP, NM, P, R, r_pat, r_kind, q_ptr, q_rule, TCH, ST, IPOS, NC, mtype, t_nc, s_cls, s_rank, p_off, c_ptr, c_pat):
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
    relabel(i, at, npc, nl, CX, CS, CM, MK, DD, QQ, UPS, P, R, r_pat, r_kind, q_ptr, q_rule, TCH, ST, IPOS, NC, mtype, t_nc, s_cls, s_rank, p_off, c_ptr, c_pat)
    if UF == 1:
        UPS[i, nl] = I32(nl)


def tail(i, r, nd, nt, ST, PR, CX, CS, CM, MK, IMG, IPOS, NIMG, DD, CUM, DIR, UPS, NMT, TCH,
         NM, NC, P, R, NB, mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q,
         r_pat, r_kind, r_K, r_sh, r_L, at_msk, an_msk, s_cls, s_rank, p_cls, p_off, c_ptr, c_pat, q_ptr, q_rule):
    """The images of every dirty molecule, then the rates (walk's last two steps, verbatim). Returns set_rates'
    code: 0, or non-zero for an overflow."""
    if DELTA == 1:
        for e in range(nd):
            m = I64(DIR[i, e])
            msk = at_msk[r] if e < nt else an_msk[r]
            delta_mol(i, m, msk, ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD,
                      UPS, NMT, NM, NC, P, R, r_pat, r_kind, q_ptr, q_rule, TCH, mtype, c_name, t_nc, p_kind, p_t, p_cn,
                      p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q, s_cls, s_rank, p_cls, p_off, c_ptr, c_pat)
    else:
        for e in range(nd):
            fill(i, I64(DIR[i, e]), ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD, UPS, NMT, NM, NC, P, R, r_pat, r_kind, q_ptr, q_rule, TCH,
                 mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q, s_cls, s_rank, p_cls, p_off, c_ptr, c_pat)
    if SPARSE == 1:
        return upd_rates(i, NIMG, DD, CUM, P, R, NB, r_pat, r_kind, r_K, r_sh, r_L, q_ptr, q_rule, TCH)
    return set_rates(i, NIMG, DD, CUM, P, R, NB, r_pat, r_kind, r_K, r_sh, r_L)


def step(i, s, t, tau, ST, PR, CX, CS, CM, MK, IMG, IPOS, NIMG, DD, CUM, LF, NLF, QQ, MKS, STM, DIR, SEL, JS,
         VIS, VMX, VHI, UPS, NCP, NMT, TCH,
         NM, NC, P, R, NB, invs,
         mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q,
         r_pat, r_kind, r_act, r_nprod, r_bop, r_K, r_sh, r_L, j_ptr, j_slot, j_end, o_ptr, o_code, o_a, o_b,
         at_msk, an_msk, s_cls, s_rank, p_cls, p_off, c_ptr, c_pat, q_ptr, q_rule):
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
    if r_kind[r] == 1:
        p = I64(r_pat[r, 0])
        n = U(I64(NIMG[i, p]))
        u = UZERO
        if n > U1:
            s = s + GAMMA
            u = mulhi(mix(s), n)
        SEL[i, 0] = IMG[i, I64(p_off[p]) + I64(u)]
        draws += 1
    elif RINGS == 1 and r_kind[r] == 3:
        s, a, bb, nw = ring_pair(i, s, r, I64(r_pat[r, 0]), I64(r_pat[r, 1]), IMG, CX, CM, MK, DD, UPS, NIMG, NC, P, p_off)
        draws += nw
        SEL[i, 0] = I32(a)
        SEL[i, 1] = I32(bb)
        if ONEB == 1:
            if paired(i, a // NC, bb // NC, PR, NC, mtype, t_nc) == 1:
                return C_NULL, s, t, tot, draws, Z, r, Z, Z, Z, Z, Z
    else:
        p1 = I64(r_pat[r, 0])
        p2 = I64(r_pat[r, 1])
        n1 = U(I64(NIMG[i, p1]))
        n2 = U(I64(NIMG[i, p2]))
        j = I64(0)
        a = I64(-1)
        bb = I64(-1)
        while j < JMAX:
            s = s + GAMMA
            a = I64(IMG[i, I64(p_off[p1]) + I64(mulhi(mix(s), n1))])
            s = s + GAMMA
            bb = I64(IMG[i, I64(p_off[p2]) + I64(mulhi(mix(s), n2))])
            j += 1
            if cxof(i, a // NC, CX, UPS) != cxof(i, bb // NC, CX, UPS):
                break
        draws += 2 * j
        # gstore 8: the loop is gstore 4's (no loop-carried flag); the fallback test runs once, after the loop
        if j >= JMAX and (j == 0 or cxof(i, a // NC, CX, UPS) == cxof(i, bb // NC, CX, UPS)):   # all JMAX trials rejected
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
                merge_uf(i, ca, cb, CX, CS, CM, DD, UPS, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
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
                relabel(i, I64(0), nsm, big, CX, CS, CM, MK, DD, QQ, UPS, P, R, r_pat, r_kind, q_ptr, q_rule, TCH, ST, IPOS, NC, mtype, t_nc, s_cls, s_rank, p_off, c_ptr, c_pat)
                NLF[i] = NLF[i] + 1
                LF[i, I64(NLF[i]) - 1] = I32(small)
    apply_ops(i, r, PR, JS, o_ptr, o_code, o_a, o_b)
    code = C_EV
    if act == 2:
        bo = I64(o_ptr[r]) + I64(r_bop[r])
        ma = I64(JS[i, I64(o_a[bo])]) // NC
        mb = I64(JS[i, I64(o_b[bo])]) // NC
        STM[i] = STM[i] + 2
        w, over = split_bfs_b(i, ma, mb, PR, QQ, MKS, STM[i], NM, NC, mtype, t_nc)
        if over == 1:
            # a3 = 1: a ring opening - the finish answers bridge or ring bond, and never relabels
            return C_PARK, s, t, tot, draws, I64(2), r, nd, nt, ma, mb, (I64(1) if RINGS == 1 and r_nprod[r] == 1 else Z)
        if w == 0 or (RINGS == 1 and r_nprod[r] == 1):
            if unsplit_null(i, r, w, PR, JS, o_ptr, o_a, o_b, r_bop, r_nprod) == 1:
                return C_NULL, s, t, tot, draws, Z, r, nd, nt, Z, Z, Z
        else:
            split_relabel(i, w, CX, CS, CM, MK, DD, LF, NLF, QQ, UPS, NCP, NM, P, R, r_pat, r_kind, q_ptr, q_rule, TCH, ST, IPOS, NC, mtype, t_nc, s_cls, s_rank, p_off, c_ptr, c_pat)
    if DELTA == 0:
        for e in range(nd):
            strip(i, I64(DIR[i, e]), ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD, UPS, NMT, NM, NC, P, R, r_pat, r_kind, q_ptr, q_rule, TCH, mtype, t_nc, s_cls, s_rank, p_cls, p_off, c_ptr, c_pat)
    apply_states(i, r, ST, JS, o_ptr, o_code, o_a, o_b)
    if tail(i, r, nd, nt, ST, PR, CX, CS, CM, MK, IMG, IPOS, NIMG, DD, CUM, DIR, UPS, NMT, TCH,
            NM, NC, P, R, NB, mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q,
            r_pat, r_kind, r_K, r_sh, r_L, at_msk, an_msk, s_cls, s_rank, p_cls, p_off, c_ptr, c_pat, q_ptr, q_rule) != 0:
        return I64(OVERFLOW), s, t, tot, draws, Z, r, nd, nt, Z, Z, Z
    return code, s, t, tot, draws, Z, r, nd, nt, Z, Z, Z


def resume(i, kind, r, nd, nt, w, ST, PR, CX, CS, CM, MK, IMG, IPOS, NIMG, DD, CUM, LF, NLF, QQ, MKS, STM, DIR, SEL, JS,
           VIS, VMX, VHI, UPS, NCP, NMT, TCH,
           NM, NC, P, R, NB, invs,
           mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q,
           r_pat, r_kind, r_act, r_nprod, r_bop, r_K, r_sh, r_L, j_ptr, j_slot, j_end, o_ptr, o_code, o_a, o_b,
           at_msk, an_msk, s_cls, s_rank, p_cls, p_off, c_ptr, c_pat, q_ptr, q_rule):
    """The rest of a parked event, once its search is done (the merge's collect + relabel, or the split's search +
    relabel; w is the split's answer). Returns C_EV, C_NULL or OVERFLOW."""
    if kind == 1:
        apply_ops(i, r, PR, JS, o_ptr, o_code, o_a, o_b)
    elif w == 0 or (RINGS == 1 and r_nprod[r] == 1):
        if unsplit_null(i, r, w, PR, JS, o_ptr, o_a, o_b, r_bop, r_nprod) == 1:
            return C_NULL
    if DELTA == 0:
        for e in range(nd):
            strip(i, I64(DIR[i, e]), ST, PR, CX, CM, MK, IMG, IPOS, NIMG, DD, UPS, NMT, NM, NC, P, R, r_pat, r_kind, q_ptr, q_rule, TCH, mtype, t_nc, s_cls, s_rank, p_cls, p_off, c_ptr, c_pat)
    apply_states(i, r, ST, JS, o_ptr, o_code, o_a, o_b)
    if tail(i, r, nd, nt, ST, PR, CX, CS, CM, MK, IMG, IPOS, NIMG, DD, CUM, DIR, UPS, NMT, TCH,
            NM, NC, P, R, NB, mtype, c_name, t_nc, p_kind, p_t, p_cn, p_sm, p_bk, x_ptr, x_name, x_sm, x_bk, x_q,
            r_pat, r_kind, r_K, r_sh, r_L, at_msk, an_msk, s_cls, s_rank, p_cls, p_off, c_ptr, c_pat, q_ptr, q_rule) != 0:
        return I64(OVERFLOW)
    return C_EV


def cpu_finish(i, kind, a1, a2, a3, PR, CX, CS, CM, MK, DD, LF, NLF, QQ, MKS, STM, UPS, NCP,
               NM, NC, P, R, mtype, t_nc, r_pat, r_kind, q_ptr, q_rule, TCH,
               ST, IPOS, s_cls, s_rank, p_off, c_ptr, c_pat):
    """A parked search done by one thread, as walk() would have done it inline: what the CPU driver of `coop` runs
    (it checks the park / resume bookkeeping against base on the CPU; the 32-lane version is coop_finish)."""
    STM[i] = STM[i] + 2
    NCP[i] += 1                                       # coop: NCP counts the parked searches (instr is never on with coop)
    if kind == 1:
        nsm = collect(i, a1, PR, CX, QQ, MKS, STM[i], NM, NC, mtype, t_nc, I64(0))
        relabel(i, I64(0), nsm, a3, CX, CS, CM, MK, DD, QQ, UPS, P, R, r_pat, r_kind, q_ptr, q_rule, TCH, ST, IPOS, NC, mtype, t_nc, s_cls, s_rank, p_off, c_ptr, c_pat)
        NLF[i] = NLF[i] + 1
        LF[i, I64(NLF[i]) - 1] = I32(a2)
        return I64(1)
    w, nv = split_bfs(i, a1, a2, PR, QQ, MKS, STM[i], NM, NC, mtype, t_nc)
    if w != 0 and (RINGS == 0 or a3 == 0):
        split_relabel(i, w, CX, CS, CM, MK, DD, LF, NLF, QQ, UPS, NCP, NM, P, R, r_pat, r_kind, q_ptr, q_rule, TCH, ST, IPOS, NC, mtype, t_nc, s_cls, s_rank, p_off, c_ptr, c_pat)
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
        if RINGS == 1:
            # rings: several lanes may hold the same molecule. All reads of MKS above are done (the ballot), each lane
            # writes its claim (<= -100: never a stamp, nor coop_collect's -7), and the one that reads its own back keeps it
            if wballot(ch >= 0) != 0:
                if ch >= 0:
                    MKS[j, ch] = -I64(100) - lane
                wsync()
                if ch >= 0:
                    if MKS[j, ch] != -I64(100) - lane:
                        ch = I64(-1)
                wsync()
        bal = wballot(ch >= 0)
        if ch >= 0:
            pos = n + I64(cuda.popc(bal & lt))
            MKS[j, ch] = own
            if side == 0:
                QQ[j, pos] = I32(ch)
            else:
                QQ[j, NM - 1 - pos] = I32(ch)
        if RINGS == 1:
            wsync()                                   # the winners' marks stand before the next component is read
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


def coop_relabel(j, lane, at, n, newlab, CX, CS, CM, MK, DD, QQ, UPS, P, R, r_pat, r_kind, q_ptr, q_rule, TCH):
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
                cm_add(j, old, p, -acc, CM, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
                cm_add(j, newlab, p, acc, CM, DD, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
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
                NM, NC, P, R, mtype, t_nc, r_pat, r_kind, q_ptr, q_rule, TCH,
               ST, IPOS, s_cls, s_rank, p_off, c_ptr, c_pat):
    """cpu_finish with 32 lanes. Returns the split's w (1 for a merge), the same on every lane."""
    if lane == 0:
        STM[j] = STM[j] + 2
        NCP[j] += 1                                   # the parked searches (instr is never on with coop)
    wsync()
    st = I64(STM[j])
    wsync()
    if kind == 1:
        nsm = coop_collect(j, lane, a1, st, QQ, MKS, PR, NM, NC, mtype, t_nc)
        coop_relabel(j, lane, I64(0), nsm, a3, CX, CS, CM, MK, DD, QQ, UPS, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
        if lane == 0:
            NLF[j] = NLF[j] + 1
            LF[j, I64(NLF[j]) - 1] = I32(a2)
        wsync()
        return I64(1)
    w = coop_split(j, lane, a1, a2, st, QQ, MKS, PR, NM, NC, mtype, t_nc)
    if w != 0 and (RINGS == 0 or a3 == 0):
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
        coop_relabel(j, lane, at, npc, nl, CX, CS, CM, MK, DD, QQ, UPS, P, R, r_pat, r_kind, q_ptr, q_rule, TCH)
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
_CPU_DRIVER = '''
def cpu_walk(S, EV, MX, NUL, DRW, tau, %s):
    for i in prange(S.shape[0]):
        if EV[i] < 0:
            continue
        s, ev, mx, nu, dr = walk(i, S[i], tau, %s)
        S[i] = s
        if ev < 0:
            EV[i] = ev
        else:
            EV[i] += ev
        if mx > MX[i]:
            MX[i] = mx
        NUL[i] += nu
        DRW[i] += dr


def cpu_init(EV, %s):
    for i in prange(EV.shape[0]):
        if run_init(i, %s) != 0:
            EV[i] = OVERFLOW
''' % (_ARGS, _ARGS, _ARGS, _ARGS)
_GPU_DRIVER = '''
def k_walk(S, EV, MX, NUL, DRW, tau, %s):
    i = cuda.grid(1)
    if i < S.shape[0]:
        if EV[i] >= 0:
            s, ev, mx, nu, dr = walk(i, S[i], tau, %s)
            S[i] = s
            if ev < 0:
                EV[i] = ev
            else:
                EV[i] += ev
            if mx > MX[i]:
                MX[i] = mx
            NUL[i] += nu
            DRW[i] += dr
''' % (_ARGS, _ARGS)

_CPU_DRIVER_COOP = '''
def cpu_walk(S, EV, MX, NUL, DRW, tau, %(a)s):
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
            code, s, t, tot, d1, kind, r, nd, nt, a1, a2, a3 = step(i, s, t, tau, %(a)s)
            dr += d1
            if tot > mx:
                mx = tot
            if code == C_DONE:
                break
            if code < 0:
                fl = code
                break
            if code == C_PARK:
                w = cpu_finish(i, kind, a1, a2, a3, PR, CX, CS, CM, MK, DD, LF, NLF, QQ, MKS, STM, UPS, NCP,
                               NM, NC, P, R, mtype, t_nc, r_pat, r_kind, q_ptr, q_rule, TCH,
               ST, IPOS, s_cls, s_rank, p_off, c_ptr, c_pat)
                code = resume(i, kind, r, nd, nt, w, %(a)s)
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


def cpu_init(EV, %(a)s):
    for i in prange(EV.shape[0]):
        if run_init(i, %(a)s) != 0:
            EV[i] = OVERFLOW
''' % {"a": _ARGS}

# One walker per lane, as k_walk; but every lane does ONE event per round, and the round ends with the warp
# finishing its parked searches together. A lane whose launch is over (or past the last walker) stays in the loop
# to help: the warp leaves only when no lane is live.
_GPU_DRIVER_COOP = '''
def k_walk(S, EV, MX, NUL, DRW, tau, %(a)s):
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
            code, s, t, tot, d1, kind, r, nd, nt, a1, a2, a3 = step(i, s, t, tau, %(a)s)
            dr += d1
            if tot > mx:
                mx = tot
            if code == C_DONE:
                live = 0
            elif code < 0:
                fl = code
                live = 0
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
                            NM, NC, P, R, mtype, t_nc, r_pat, r_kind, q_ptr, q_rule, TCH,
               ST, IPOS, s_cls, s_rank, p_off, c_ptr, c_pat)
            if lane == L:
                wres = w
        if park == 1:
            code = resume(i, kind, r, nd, nt, wres, %(a)s)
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
''' % {"a": _ARGS}

_KERNELS = {}


def _env(jit, flags=(0, 0, 0, 0, 0), gpu=False, rings=0, one=0, sparse=0):
    leaf, instr, uf, delta, coop = flags
    env = {"LEAF": int(leaf), "INSTR": int(instr), "UF": int(uf), "DELTA": int(delta),                  # frozen globals: numba folds the branches away
           "RINGS": int(rings), "ONEB": int(one), "SPARSE": int(sparse), "RTRY": RTRY,
           "COOP": int(coop), "BUD": I64(BUD), "C_EV": I64(C_EV), "C_DONE": I64(C_DONE), "C_PARK": I64(C_PARK),
           "C_NULL": I64(C_NULL),
           "math": math, "np": np, "U": U, "F": F, "T": T, "I64": I64, "I32": I32, "GAMMA": GAMMA, "S40": S40,
           "UZERO": UZERO, "U1": U1, "LIMIT": LIMIT, "OVERFLOW": OVERFLOW, "BADSEL": BADSEL, "BLK": BLK,
           "JMAX": JMAX, "mulhi": jit(_mulhi), "mix": jit(_mix), "nlog": jit(_nlog)}
    exec(rk.KRATE_SRC, env)
    env["krate"] = jit(env["krate"])
    exec(KSRC, env)
    fs = ["ctxok", "match", "cxof", "slot_free", "merge_uf", "cm_add", "ring_mol", "ring_pair", "paired", "pair_exact", "strip", "fill", "delta_mol",
          "collect", "degree", "note_visits", "split_bfs", "relabel", "set_rates", "upd_rates", "dirty", "apply_states", "walk", "run_init"]
    if coop:
        exec(KSRC_COOP, env)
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


def cpu_kernels(flags=(0, 0, 0, 0, 0), rings=0, one=0, sparse=0):
    k = ("cpu", NRT, BUD, int(rings), int(one), int(sparse)) + tuple(flags)
    if k not in _KERNELS:
        import numba as nb
        env = _env(nb.njit(error_model="numpy", _nrt=NRT), flags, rings=rings, one=one, sparse=sparse)
        env["prange"] = nb.prange
        exec(_CPU_DRIVER_COOP if flags[4] else _CPU_DRIVER, env)
        _KERNELS[k] = (nb.njit(parallel=True, error_model="numpy", _nrt=NRT)(env["cpu_walk"]),
                       nb.njit(parallel=True, error_model="numpy", _nrt=NRT)(env["cpu_init"]))
    return _KERNELS[k]


def gpu_kernels(flags=(0, 0, 0, 0, 0), rings=0, one=0, sparse=0):
    k = ("gpu", BUD, int(rings), int(one), int(sparse)) + tuple(flags)
    if k not in _KERNELS:
        from numba import cuda
        env = _env(cuda.jit(device=True), flags, gpu=True, rings=rings, one=one, sparse=sparse)
        env["cuda"] = cuda
        exec(_GPU_DRIVER_COOP if flags[4] else _GPU_DRIVER, env)
        _KERNELS[k] = cuda.jit(env["k_walk"])
    return _KERNELS[k]


# ---------------------------------------------------------------------------------------------------- the engine
def _need_cuda():
    try:
        from numba import cuda
        ok = bool(cuda.is_available())
    except Exception:
        ok = False
    if not ok:
        raise RuntimeError("this store runs on the CPU and on NVIDIA GPUs (CUDA); no CUDA device here - use device='cpu'")


class Engine:
    """n walkers of a GStoreModel, all at the same time t (each launch advances every walker by the same tau; the
    waiting time after a launch's end is drawn afresh in the next - exact, waiting times are memoryless).
    device "cpu" or "gpu"; seeds per walker: the package's seeds_for(n, seed).
    variant: None (the default) is "base+coop" on the GPU and "base" on the CPU (coop is what
    keeps the GPU ahead of the CPU on large gels; on the CPU it gains nothing). Both give the same walkers bit for bit."""

    def __init__(self, gm, n, seed=1, device="cpu", tpb=128, variant=None, sparse=None):
        if variant is None:
            variant = "base+coop" if device == "gpu" else "base"
        if variant not in VARIANTS:
            raise ValueError("variant %r: one of %s" % (variant, ", ".join(sorted(VARIANTS))))
        self.gm, self.n, self.device, self.tpb = gm, int(n), device, tpb
        self.variant, self.vflags = variant, VARIANTS[variant]
        if self.vflags[4] and device == "gpu" and tpb % 32:
            raise ValueError("coop: tpb must be a multiple of 32 (a warp finishes its own walkers' searches)")
        if self.vflags[3] and gm.P > 64:
            raise Refused("graph store: the delta variant takes 64 patterns at most, this model has %d" % gm.P)
        # sparse: an event visits only the patterns and rules it can change; the walkers are the same either way
        self.sparse = int(gm.P >= SPARSE_MIN if sparse is None else bool(sparse))
        NM, NC, P, R, NB = gm.NM, gm.NC, gm.P, gm.R, gm.NB
        self.ST = np.tile(gm.st0, (n, 1))
        self.PR = -np.ones((n, NM * NC), I32)
        self.CX = np.tile(np.arange(NM, dtype=I32), (n, 1))
        self.CS = np.ones((n, NM), I32)
        self.CM = np.zeros((n, NM * P), I32)
        self.MK = np.zeros((n, NM * P), I32)
        self.IMG = -np.ones((n, max(gm.NIMGS, 1)), I32)          # compact (gstore 4): sum over p of |class(p)|
        self.IPOS = -np.ones((n, max(gm.NIMGS, 1)), I32)
        self.NIMG = np.zeros((n, P), I32)
        self.DD = np.zeros((n, R), I64)
        self.CUM = np.zeros((n, R + NB + 1), U)
        self.LF = np.zeros((n, NM), I32)
        self.NLF = np.zeros(n, I32)
        self.QQ = np.zeros((n, NM), I32)
        self.MKS = np.zeros((n, NM), I64)
        self.STM = np.zeros(n, I64)
        self.DIR = np.zeros((n, gm.DMAX), I32)
        self.SEL = np.zeros((n, 2), I32)
        self.JS = np.zeros((n, gm.CMAX), I32)
        self.VIS = np.zeros(n, I64)
        self.VMX = np.zeros(n, I64)
        self.VHI = np.zeros((n, 32), I64)
        self.UPS = np.tile(np.arange(NM, dtype=I32), (n, 1))
        self.NCP = np.zeros(n, I64)
        self.NMT = np.zeros((n, 3), I64)
        self.TCH = np.zeros((n, 2 * P + 1), I32)               # sparse: patterns touched (flags, list, count)
        self.S = rk.seeds_for(n, seed)
        self.EV = np.zeros(n, I64)
        self.MX = np.zeros(n, U)
        self.NUL = np.zeros(n, I64)
        self.DRW = np.zeros(n, I64)
        self.t = 0.0
        self.kernel_seconds = 0.0
        self._static = tuple(gm.tab[k.strip()] for k in STATIC.split(","))
        self._dims = (I64(NM), I64(NC), I64(P), I64(R), I64(NB), gm.invs)
        _, cpu_init = cpu_kernels(self.vflags, gm.rings, gm.one, self.sparse)
        cpu_init(self.EV, *self._st(), *self._dims, *self._static)
        if device == "gpu":
            _need_cuda()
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
        import time
        h = float(tau) / chunks
        for _ in range(chunks):
            t0 = time.perf_counter()
            if self.device == "cpu":
                cpu_walk, _ = cpu_kernels(self.vflags, self.gm.rings, self.gm.one, self.sparse)
                cpu_walk(self.S, self.EV, self.MX, self.NUL, self.DRW, T(h), *self._st(), *self._dims, *self._static)
            else:
                k = gpu_kernels(self.vflags, self.gm.rings, self.gm.one, self.sparse)
                d = self._d
                blocks = (self.n + self.tpb - 1) // self.tpb
                k[blocks, self.tpb](d["S"], d["EV"], d["MX"], d["NUL"], d["DRW"], T(h),
                                    *[d[x.strip()] for x in STATE.split(",")], *self._dims, *self._dstatic)
                self._cuda.synchronize()
            self.kernel_seconds += time.perf_counter() - t0
            self.t += h
        if self.device == "gpu":
            for k in self.state_names():
                self._d[k].copy_to_host(getattr(self, k))

    # .................................................................... reads
    def flags(self):
        return int((self.EV < 0).sum())

    def bonds(self):
        return (self.PR >= 0).sum(axis=1) // 2

    def complexes(self):
        return (self._cs() > 0).sum(axis=1)

    def rings(self):
        """Independent cycles per walker: bonds - molecules + complexes (0 on a forest; a double bond counts one)."""
        return self.bonds() - self.gm.NM + self.complexes()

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
