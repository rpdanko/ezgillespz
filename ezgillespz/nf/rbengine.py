"""
A rule engine for BioNetGen models (prototype, pure Python).

What it does
  - complexes (species) as graphs: molecules with components; a component has a state and at most one bond
  - canonical keys, so that two graphs of the same complex get the same key
  - pattern matching: every embedding of a pattern (a reactant pattern of a rule, or an observable) into a complex
  - rule application: a rule applied to given complexes through given embeddings, giving the product complexes
  - the factor BioNetGen writes in front of a reaction's rate constant: embeddings summed over the reactions that give
    the same products, times the rule's symmetry factor, divided by the automorphisms of the rule's reactant patterns
    that leave its operations unchanged

What it reads
  - BioNetGen's XML model files (writeXML, the files NFsim reads): molecule types, seed species, rules, observables
  - species written in BioNetGen's language, as in .net files: A(b!1,c~P).B(a!1)

Scope so far: the rule operations AddBond, DeleteBond and StateChange; elementary rate laws. Not yet: adding or
deleting molecules, rate-law functions, include/exclude reactants, compartments, components with more than one bond.
"""
import math
import re
import xml.etree.ElementTree as ET
import os as _os
import sys as _sys
from collections import defaultdict


# ----------------------------------------------------------------------------- complexes
class Complex:
    """A complex: mols[m] = [type, [[name, state, partner], ...]] where partner is (m2, c2) or None."""
    __slots__ = ("mols", "_key")

    def __init__(self, mols):
        self.mols = mols
        self._key = None

    def copy(self):
        return Complex([[t, [list(c) for c in comps]] for t, comps in self.mols])

    def key(self):
        if self._key is None:
            self._key = canonical_key(self)
        return self._key

    def __repr__(self):
        return to_bngl(self)


_COLOR = {}


def _color(label):
    c = _COLOR.get(label)
    if c is None:
        c = _COLOR[label] = len(_COLOR)
    return c


def canonical_key(cx):
    """A string that is the same for every graph of the same complex: molecules in canonical order, components in
    molecule-type order (identical-named components ordered canonically), bonds numbered by first appearance."""
    labels, edges, comp_vertex = [], [], {}
    for m, (t, comps) in enumerate(cx.mols):
        labels.append(("M", t))
    v = len(cx.mols)
    for m, (t, comps) in enumerate(cx.mols):
        for c, (name, state, partner) in enumerate(comps):
            labels.append(("C", t, name, state))
            comp_vertex[(m, c)] = v
            edges.append((m, v))
            v += 1
    for (m, c), u in comp_vertex.items():
        p = cx.mols[m][1][c][2]
        if p is not None and comp_vertex[p] > u:
            edges.append((u, comp_vertex[p]))
    import igraph                                  # only the Python engine's keys need it
    g = igraph.Graph(n=len(labels), edges=edges)
    order = g.canonical_permutation(color=[_color(l) for l in labels])
    perm = [0] * len(order)                        # igraph returns, for each canonical position, the vertex placed there
    for k, v_ in enumerate(order):                 # (the reverse of what its documentation says; checked by relabelling tests)
        perm[v_] = k
    # molecules in canonical order; components of a molecule: by name in type order, ties by canonical index
    mol_order = sorted(range(len(cx.mols)), key=lambda m: perm[m])
    pos = {m: i for i, m in enumerate(mol_order)}
    bond_no, parts, nb = {}, [], 0
    for m in mol_order:
        t, comps = cx.mols[m]
        order = sorted(range(len(comps)), key=lambda c: (comps[c][0], perm[comp_vertex[(m, c)]]))
        cs = []
        for c in order:
            name, state, partner = comps[c]
            s = name + ("~" + state if state is not None else "")
            if partner is not None:
                pair = frozenset(((m, c), partner))
                if pair not in bond_no:
                    nb += 1
                    bond_no[pair] = nb
                s += "!%d" % bond_no[pair]
            cs.append(s)
        parts.append("%s(%s)" % (t, ",".join(cs)))
    return ".".join(parts)


def to_bngl(cx):
    out, bond_no, nb = [], {}, 0
    for m, (t, comps) in enumerate(cx.mols):
        cs = []
        for c, (name, state, partner) in enumerate(comps):
            s = name + ("~" + state if state is not None else "")
            if partner is not None:
                pair = frozenset(((m, c), partner))
                if pair not in bond_no:
                    nb += 1
                    bond_no[pair] = nb
                s += "!%d" % bond_no[pair]
            cs.append(s)
        out.append("%s(%s)" % (t, ",".join(cs)))
    return ".".join(out)


def parse_species(s):
    """A species in BioNetGen's language, e.g. Lig(l!1,l).Rec(a!1,b~Y,g~Y,g~pY)."""
    s = s.strip()
    s = re.sub(r"^(\$|@\w+::?)+", "", s)
    mols, ends = [], defaultdict(list)
    for m, ms in enumerate(_split_top(s, ".")):
        t, rest = ms.split("(", 1)
        rest = rest.rsplit(")", 1)[0]
        comps = []
        for c, cs in enumerate([x for x in rest.split(",") if x]):
            parts = cs.split("!")
            head, bonds = parts[0], parts[1:]
            name, state = (head.split("~", 1) + [None])[:2]
            comps.append([name, state, None])
            if len(bonds) > 1:
                raise ValueError("component with more than one bond: " + cs)
            for bl in bonds:
                ends[bl].append((m, c))
        mols.append([t, comps])
    for bl, e in ends.items():
        if len(e) != 2:
            raise ValueError("bond %s does not join two components in %s" % (bl, s))
        (m1, c1), (m2, c2) = e
        mols[m1][1][c1][2] = (m2, c2); mols[m2][1][c2][2] = (m1, c1)
    return Complex(mols)


def _split_top(s, sep):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == sep and depth == 0:
            out.append(cur); cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


def split_complexes(mols):
    """Connected parts of a set of molecules (bonds through components) as separate complexes."""
    n = len(mols)
    seen = [-1] * n
    groups = []
    for s in range(n):
        if seen[s] >= 0:
            continue
        stack, g = [s], []
        seen[s] = len(groups)
        while stack:
            m = stack.pop(); g.append(m)
            for name, state, p in mols[m][1]:
                if p is not None and seen[p[0]] < 0:
                    seen[p[0]] = len(groups); stack.append(p[0])
        groups.append(sorted(g))
    out = []
    for g in groups:
        idx = {m: i for i, m in enumerate(g)}
        out.append(Complex([[mols[m][0], [[nm, st, (idx[p[0]], p[1]) if p is not None else None] for nm, st, p in mols[m][1]]] for m in g]))
    return out


# ----------------------------------------------------------------------------- patterns
class Pattern:
    """mols[i] = (type, [(name, state or None, bond), ...]); bond is '0' (free), '+' (bound to anything), '?' (either),
    or ('b', j) for a bond listed in the pattern (j indexes self.bonds). bonds[j] = ((i, c), (i2, c2))."""

    def __init__(self, mols, bonds):
        self.mols, self.bonds = mols, bonds
        self.partner = {}
        for a, b in bonds:
            self.partner[a] = b; self.partner[b] = a
        # an order of molecules in which each after the first is bonded to an earlier one where possible
        order, left = [], list(range(len(mols)))
        while left:
            nxt = None
            for i in left:
                if any(a[0] == i and self.partner[a][0] in order for a in self.partner):
                    nxt = i; break
            if nxt is None:
                nxt = left[0]
            order.append(nxt); left.remove(nxt)
        self.order = order

    def __repr__(self):
        out = []
        for i, (t, comps) in enumerate(self.mols):
            cs = []
            for c, (name, state, bond) in enumerate(comps):
                s = name + ("~" + state if state is not None else "")
                if bond == "+":
                    s += "!+"
                elif bond == "?":
                    s += "!?"
                elif bond != "0":
                    s += "!%d" % (bond[1] + 1)
                cs.append(s)
            out.append("%s(%s)" % (t, ",".join(cs)))
        return ".".join(out)


def embeddings(p, cx):
    """Every embedding of pattern p into complex cx: tuples (mol_map, comp_map), mol_map[i] = molecule of cx,
    comp_map[(i, c)] = component of that molecule. Molecules and, within a molecule, components are mapped one to one."""
    out = []
    mol_map, comp_map, used = {}, {}, set()
    mols = cx.mols

    def comp_ok(pc, sc):
        name, state, bond = pc
        sname, sstate, spart = sc
        if name != sname:
            return False
        if state is not None and state != sstate and not (state == "?" and sstate is not None):
            return False
        if bond == "0":
            return spart is None
        if bond == "?":
            return True
        return spart is not None                       # '+' or a listed bond (checked when both ends are mapped)

    def assign_comps(i, m, c, comps, taken):
        if c == len(comps):
            yield
            return
        for sc in range(len(mols[m][1])):
            if sc in taken or not comp_ok(comps[c], mols[m][1][sc]):
                continue
            a = (i, c)
            if a in p.partner:                         # listed bond: the other end, if mapped, must be its partner
                b = p.partner[a]
                if b in comp_map and mols[m][1][sc][2] != (mol_map[b[0]], comp_map[b]):
                    continue
                if b[0] == i and b in comp_map:        # bond within the molecule handled above
                    pass
            comp_map[a] = sc; taken.add(sc)
            yield from assign_comps(i, m, c + 1, comps, taken)
            taken.discard(sc); del comp_map[a]

    def rec(k):
        if k == len(p.order):
            out.append((dict(mol_map), dict(comp_map)))
            return
        i = p.order[k]
        t, comps = p.mols[i]
        cands = None
        for c in range(len(comps)):                    # a listed bond to an already-mapped molecule fixes the candidate
            a = (i, c)
            if a in p.partner and p.partner[a][0] in mol_map:
                b = p.partner[a]
                sp = mols[mol_map[b[0]]][1][comp_map[b]][2]
                cands = [sp[0]] if sp is not None else []
                break
        if cands is None:
            cands = range(len(mols))
        for m in cands:
            if m in used or mols[m][0] != t:
                continue
            mol_map[i] = m; used.add(m)
            for _ in assign_comps(i, m, 0, comps, set()):
                # listed bonds between components already mapped must be present
                good = True
                for c in range(len(comps)):
                    a = (i, c)
                    if a in p.partner:
                        b = p.partner[a]
                        if b[0] in mol_map and b in comp_map:
                            if mols[m][1][comp_map[a]][2] != (mol_map[b[0]], comp_map[b]):
                                good = False; break
                if good:
                    rec(k + 1)
            used.discard(m); del mol_map[i]

    rec(0)
    return out


# ----------------------------------------------------------------------------- rules
class Rule:
    """A reaction rule. ops: ("add", s1, s2) AddBond, ("del", s1, s2) DeleteBond, ("state", s, state) StateChange,
    ("newmol", k) AddMolecule (new_mols[k]), ("delmol", ("m", p, i)) DeleteMolecule, ("delsp", ("s", p)) delete the
    whole species matched by reactant pattern p. Sites: (p, i, c) a component of reactant pattern p, ("n", k, c)
    component c (molecule-type order) of new molecule k. new_mols[k] = (type, [[name, state, None], ...]) in type order.
    The reaction centre (as BioNetGen's RxnRule::find_reaction_center): components whose bond or state the rule
    changes, deleted molecules ("m", p, i), deleted species ("s", p); never components of new molecules."""

    def __init__(self, name, reactants, products, ops, k, symmetry_factor, site, rate_type, new_mols=(), delete_molecules=False,
                 include=None, exclude=None, ratelaw=None):
        self.name, self.reactants, self.products, self.ops = name, reactants, products, ops
        self.k, self.symmetry_factor, self.site, self.rate_type = k, symmetry_factor, site, rate_type
        self.new_mols, self.delete_molecules = list(new_mols), bool(delete_molecules)
        self.include = include or {}                   # reactant pattern -> patterns, at least one of which the species must contain
        self.exclude = exclude or {}                   # reactant pattern -> patterns none of which the species may contain
        self.ratelaw = ratelaw or {"type": rate_type, "constants": [k] if k is not None else [], "totalrate": False}
        centre = set()
        for op in ops:
            for x in op[1:]:
                if _is_centre_site(x):
                    centre.add(x)
        self.centre = sorted(centre, key=_centre_order)  # what the operations touch: (p, i, c), ("m", p, i), ("s", p)
        self.aut = rule_automorphisms(self)            # symmetries of the rule, and the distinct permutations they
                                                       # induce on the reaction centre (self.centre_group)

    def __repr__(self):
        return "%s: %s -> %s  (%s)" % (self.name, " + ".join(map(repr, self.reactants)), " + ".join(map(repr, self.products)), self.k)


def _is_rsite(x):
    return isinstance(x, tuple) and len(x) == 3 and all(isinstance(v, int) for v in x)


def _is_centre_site(x):
    return _is_rsite(x) or (isinstance(x, tuple) and len(x) >= 2 and x[0] in ("m", "s"))


def _centre_order(x):
    if _is_rsite(x):
        return (0,) + x
    return (1,) + x[1:] + (0,) * (3 - len(x)) if x[0] == "m" else (2, x[1], 0, 0)


def _pattern_isos(p, q):
    """Isomorphisms from pattern p onto pattern q: maps of molecules and components keeping types, names, states,
    bond requirements and listed bonds."""
    out = []
    n = len(p.mols)
    if n != len(q.mols) or len(p.bonds) != len(q.bonds):
        return out

    def rec(i, mm, cm):
        if i == n:
            for a, b in p.partner.items():
                if q.partner.get((mm[a[0]], cm[a])) != (mm[b[0]], cm[b]):
                    return
            out.append((dict(mm), dict(cm)))
            return
        t, comps = p.mols[i]
        for j in range(n):
            if j in mm.values() or q.mols[j][0] != t or len(q.mols[j][1]) != len(comps):
                continue
            target = q.mols[j][1]

            def assign(c, taken):
                if c == len(comps):
                    yield
                    return
                for d in range(len(target)):
                    if d in taken:
                        continue
                    (n1, s1, b1), (n2, s2, b2) = comps[c], target[d]
                    if n1 != n2 or s1 != s2 or (b1 if isinstance(b1, str) else "b") != (b2 if isinstance(b2, str) else "b"):
                        continue
                    cm[(i, c)] = d; taken.add(d)
                    yield from assign(c + 1, taken)
                    taken.discard(d); del cm[(i, c)]

            mm[i] = j
            for _ in assign(0, set()):
                rec(i + 1, mm, cm)
            del mm[i]

    rec(0, {}, {})
    return out


def rule_automorphisms(rule):
    """Number of symmetries of the rule: one-to-one maps of its reactant patterns onto themselves (a pattern may go to
    an identical one) under which its operations are unchanged. BioNetGen's factor in front of a reaction's rate
    constant is the number of embeddings giving that reaction (up to the reaction centre) divided by the number of
    distinct permutations these symmetries induce on the reaction centre (rule.centre_group; BioNetGen's |RG|/|Stab|)
    and by the permutations of identical context patterns (reactant patterns with no reaction centre; BioNetGen's
    crg_permutations), both folded into rule.centre_group (checked against its networks; the symmetry_factor attribute
    of the XML file is not used: BioNetGen writes 0.5 on both directions of a symmetric rule but the reverse direction's
    reactions carry no factor 0.5). Components of new molecules are compared by molecule type and component name, so
    any product automorphism may go with the reactant one - the CTMC's factor. BNG2's network differs for a rule that
    creates a molecule with repeated identical components bonded across a symmetric pair of reactants
    (A(a) + A(a) -> A(a!1).B(x!1,x!2).A(a!2): k per unordered pair here, 2k in BNG2, whose induced-permutation check
    fixes created molecules); KNOWN_ISSUES #67 (sweep 1 Dec 2026 L1)."""
    from itertools import permutations
    from collections import Counter
    R = len(rule.reactants)
    isos = {(r, s): _pattern_isos(rule.reactants[r], rule.reactants[s]) for r in range(R) for s in range(R)}

    def newlabel(x):
        t, comps = rule.new_mols[x[1]]
        return ("n", t, comps[x[2]][0], comps[x[2]][1])

    def image(mp):
        out = Counter()
        for op in rule.ops:
            k = op[0]
            if k == "state":
                out[("state", mp(op[1]), op[2])] += 1
            elif k in ("add", "del"):
                out[(k, frozenset((mp(op[1]), mp(op[2]))))] += 1
            elif k == "newmol":
                out[("newmol", rule.new_mols[op[1]][0])] += 1
            else:
                out[(k, mp(op[1]))] += 1
        return out

    def ident(x):
        return newlabel(x) if isinstance(x, tuple) and x and x[0] == "n" else x

    old = image(ident)
    count = 0
    induced = set()
    for sigma in permutations(range(R)):
        if any(not isos[(r, sigma[r])] for r in range(R)):
            continue

        def rec(r, chosen):
            nonlocal count
            if r == R:
                def mp(site):
                    if site[0] == "n":
                        return newlabel(site)
                    if site[0] == "s":
                        return ("s", sigma[site[1]])
                    if site[0] == "m":
                        mm, cm = chosen[site[1]]
                        return ("m", sigma[site[1]], mm[site[2]])
                    pi, i, c = site
                    mm, cm = chosen[pi]
                    return (sigma[pi], mm[i], cm[(i, c)])
                if image(mp) == old:
                    count += 1
                    induced.add(tuple(mp(x) for x in rule.centre))
                return
            for a in isos[(r, sigma[r])]:
                rec(r + 1, chosen + [a])

        rec(0, [])
    # identical context patterns (no reaction centre): BioNetGen divides by the permutations of each class
    ctx = [r for r in range(R) if not any(_centre_pattern(x) == r for x in rule.centre)]
    crg, left = 1, list(ctx)
    while left:
        a = left.pop(0)
        same = [b for b in left if isos[(a, b)]]
        for b in same:
            left.remove(b)
        crg *= math.factorial(len(same) + 1)
    rule.crg = crg
    rule.centre_group = len(induced) * crg
    return count


def _centre_pattern(x):
    return x[0] if _is_rsite(x) else x[1]


def apply_rule(rule, cxs, embs):
    """Apply rule to complexes cxs (one per reactant pattern) through embeddings embs. Returns the product complexes,
    or None if the result does not have as many complexes as the rule has product patterns (with DeleteMolecules,
    more are allowed: the pieces left by deleting molecules, as in BioNetGen's RxnRule::build_reaction)."""
    mols, offset = [], []
    for cx in cxs:
        offset.append(len(mols))
        base = len(mols)
        for t, comps in cx.mols:
            mols.append([t, [[nm, st, (p[0] + base, p[1]) if p is not None else None] for nm, st, p in comps]])
    new_at = []
    for k, (t, comps) in enumerate(rule.new_mols):      # new molecules after the reactants'
        new_at.append(len(mols))
        mols.append([t, [[nm, st, None] for nm, st, _ in comps]])
        for ci, (pi, i, c) in getattr(rule, "inherit", [{}] * len(rule.new_mols))[k].items():
            mm, cm = embs[pi]
            mols[-1][1][ci][1] = mols[offset[pi] + mm[i]][1][cm[(i, c)]][1]
    if getattr(rule, "product_checks", None):
        raise NotImplementedError("include/exclude_products in the Python engine (the Rust engine has them)")

    def site(s):
        if s[0] == "n":
            return (new_at[s[1]], s[2])
        pi, i, c = s
        mm, cm = embs[pi]
        return (offset[pi] + mm[i], cm[(i, c)])

    # Molecules the rule deletes are marked first: a new bond may go to a site whose old partner is being deleted, as
    # BioNetGen writes a molecule replaced by a new one (Add, AddBond to the old one's partner, Delete). The Rust
    # engine (nfengine/rust/src/engine.rs apply) does the same; until 28 Oct 2026 this engine raised there.
    dead = set()
    for op in rule.ops:
        if op[0] == "delmol":
            _, pi, i = op[1]
            dead.add(offset[pi] + embs[pi][0][i])
        elif op[0] == "delsp":
            pi = op[1][1]
            dead.update(range(offset[pi], offset[pi] + len(cxs[pi].mols)))

    for op in rule.ops:
        if op[0] == "add":
            (m1, c1), (m2, c2) = site(op[1]), site(op[2])
            if dead:
                for m, c in ((m1, c1), (m2, c2)):
                    q = mols[m][1][c][2]
                    if q is not None and q[0] in dead:          # the old partner is deleted by this rule: free both ends
                        mols[m][1][c][2] = None
                        mols[q[0]][1][q[1]][2] = None
            if mols[m1][1][c1][2] is not None or mols[m2][1][c2][2] is not None:
                raise RuntimeError("AddBond on a bound site in rule %s" % rule.name)
            mols[m1][1][c1][2] = (m2, c2); mols[m2][1][c2][2] = (m1, c1)
        elif op[0] == "del":
            (m1, c1), (m2, c2) = site(op[1]), site(op[2])
            if mols[m1][1][c1][2] != (m2, c2):
                raise RuntimeError("DeleteBond on a missing bond in rule %s" % rule.name)
            mols[m1][1][c1][2] = None; mols[m2][1][c2][2] = None
        elif op[0] == "state":
            m, c = site(op[1])
            mols[m][1][c][1] = op[2]
        elif op[0] in ("newmol", "delmol", "delsp"):                # deletions were marked above
            pass
        else:
            raise NotImplementedError(op[0])
    if dead:
        keep = [m for m in range(len(mols)) if m not in dead]
        idx = {m: k for k, m in enumerate(keep)}
        mols = [[mols[m][0], [[nm, st, (idx[p[0]], p[1]) if p is not None and p[0] in idx else None] for nm, st, p in mols[m][1]]] for m in keep]
    prods = split_complexes(mols) if mols else []
    if len(prods) != len(rule.products) and not (rule.delete_molecules and len(prods) > len(rule.products)):
        return None
    return prods


def _centre_image1(x, emb):
    mm, cm = emb
    if x[0] == "s":
        return ("s",)
    if x[0] == "m":
        return ("m", mm[x[2]])
    return (mm[x[1]], cm[(x[1], x[2])])


def centre_image(rule, embs):
    """Where an embedding puts the rule's reaction centre: per centre element, (molecule of the complex, component),
    ("m", molecule) or ("s",), tagged with its pattern."""
    return tuple((_centre_pattern(x),) + _centre_image1(x, embs[_centre_pattern(x)]) for x in rule.centre)


def species_allowed(rule, pi, cx):
    """include_reactants / exclude_reactants: may complex cx stand for reactant pattern pi?"""
    inc = rule.include.get(pi)
    if inc and not any(embeddings(p, cx) for p in inc):
        return False
    return not any(embeddings(p, cx) for p in rule.exclude.get(pi, ()))


def centre_count(rule, pi, cx, embs=None):
    """How many distinct places pattern pi of the rule can put its part of the reaction centre in complex cx. For a
    two-reactant rule the reactions' multiplicities factor into these counts (divided by rule.centre_group), which is
    what the rule-level kernel's pattern sums need."""
    if not species_allowed(rule, pi, cx):
        return 0
    if embs is None:
        embs = embeddings(rule.reactants[pi], cx)
    sites = [s for s in rule.centre if _centre_pattern(s) == pi]
    return len(set(tuple(_centre_image1(s, emb) for s in sites) for emb in embs))


def rule_reactions(rule, cxs, embs_per_pattern=None):
    """Reactions of a rule on the given complexes (one per reactant pattern; the same complex may be given twice for
    two copies of it). Returns {product keys (sorted tuple): (multiplicity, product complexes)}. As BioNetGen counts:
    embeddings that put the reaction centre in the same place give one reaction (they differ only in context), and the
    count is divided by the number of ways the rule's symmetries permute its reaction centre."""
    from itertools import product as cartesian
    if embs_per_pattern is None:
        embs_per_pattern = [embeddings(p, cx) if species_allowed(rule, pi, cx) else [] for pi, (p, cx) in enumerate(zip(rule.reactants, cxs))]
    seen = set()
    out = {}
    for embs in cartesian(*embs_per_pattern):
        img = centre_image(rule, embs)
        if img in seen:
            continue
        seen.add(img)
        prods = apply_rule(rule, cxs, list(embs))
        if prods is None:
            continue
        k = tuple(sorted(p.key() for p in prods))
        if k in out:
            out[k] = (out[k][0] + 1, out[k][1])
        else:
            out[k] = (1, prods)
    g = rule.centre_group
    return {k: (m / g, prods) for k, (m, prods) in out.items()}


# ----------------------------------------------------------------------------- model files
def _tag(e):
    return e.tag.split("}")[-1]


def _child(e, name):
    for x in e:
        if _tag(x) == name:
            return x
    return None


def _children(e, name):
    lst = _child(e, name)
    return [] if lst is None else list(lst)


SOURCE = "__Source"           # the hidden molecule standing in for "0" on the reactant side of synthesis rules


class Model:
    """A BioNetGen model read from its XML file, or from the root element of such XML (bngl_reader.xml_tree).

    Rules with no reactant patterns (0 -> X) are given one: a hidden species __Source() with one copy that no rule
    changes (fixed), whose molecule every such rule matches as pure context, so the rule fires at its constant rate
    and adds its molecules. Fixed species ($ in BioNetGen) are listed in self.fixed (their BioNetGen strings)."""

    def __init__(self, path):
        root = path if isinstance(path, ET.Element) else ET.parse(path).getroot()
        model = _child(root, "model")
        # parameters: BioNetGen 2's XML rounds "value" to 8 significant digits (1/7 -> 0.14285714) while its networks use
        # the exact expression, so "expr" is evaluated (in order, as BioNetGen does) and "value" used only if it cannot be
        self.params = {}
        env = {}
        for p in _children(model, "ListOfParameters"):
            pid, expr, val = p.get("id"), p.get("expr"), p.get("value")
            x = None
            if expr is not None:
                try:
                    from .. import bng_expr
                    t = bng_expr.parse(expr, lambda n, c: ("num", env[n]) if n in env else None)
                    x = t[1] if t[0] == "num" else None
                except Exception:
                    x = None
            if x is None:
                try:
                    x = float(val)
                except (TypeError, ValueError):
                    x = None
            if x is not None:
                env[pid] = x
                self.params[pid] = repr(float(x))
            else:
                self.params[pid] = val
        self.mol_types = {}
        for mt in _children(model, "ListOfMoleculeTypes"):
            comps = []
            for ct in _children(mt, "ListOfComponentTypes"):
                comps.append((ct.get("id"), [s.get("id") for s in _children(ct, "ListOfAllowedStates")]))
            self.mol_types[mt.get("id")] = comps
        self.seeds, self.fixed = [], []
        for sp in _children(model, "ListOfSpecies"):
            cx = self._complex(sp)
            self.seeds.append((cx, sp.get("concentration"), sp.get("name")))
            if sp.get("Fixed") == "1":
                self.fixed.append(to_bngl(cx))
        self.functions = {}
        for fn in _children(model, "ListOfFunctions"):
            ex = _child(fn, "Expression")
            self.functions[fn.get("id")] = {"args": [a.get("id") for a in _children(fn, "ListOfArguments")],
                                            "refs": [(r.get("name"), r.get("type")) for r in _children(fn, "ListOfReferences")],
                                            "expr": (ex.text or "").strip() if ex is not None else ""}
        self.rules = [self._rule(r) for r in _children(model, "ListOfReactionRules")]
        if any(not r.reactants for r in self.rules):
            self.mol_types[SOURCE] = []
            src = Complex([[SOURCE, []]])
            self.seeds.append((src, "1", SOURCE + "()"))
            self.fixed.append(to_bngl(src))
            for r in self.rules:
                if not r.reactants:
                    p = Pattern([(SOURCE, [])], [])
                    r.reactants = [p]
                    r.products = list(r.products) + [p]
                    r.source = True
                    r.aut = rule_automorphisms(r)
        self.observables = []
        for ob in _children(model, "ListOfObservables"):
            self.observables.append((ob.get("name"), ob.get("type"), [self._pattern(p)[0] for p in _children(ob, "ListOfPatterns")]))
        # energy patterns (energy BNGL): (pattern, free-energy expression, id); they set the rates of Arrhenius rules
        self.energy = [(self._pattern(_child(ep, "Pattern"))[0], ep.get("expression"), ep.get("id"))
                       for ep in _children(model, "ListOfEnergyPatterns")]
        unsupported = []
        for e in root.iter():
            t = _tag(e)
            if t == "ListOfCompartments" and len(e):
                unsupported.append("compartments")
            elif t == "ListOfPopulationMaps" and len(e):
                unsupported.append(t)
        for r in self.rules:
            if len(r.reactants) > 2:
                unsupported.append("rule %s has %d reactant patterns" % (r.name, len(r.reactants)))
            lt = r.ratelaw["type"]
            if lt not in ("Ele",):
                unsupported.append("rate law %s (rule %s)" % (lt, r.name))
            if r.ratelaw["totalrate"]:
                unsupported.append("TotalRate (rule %s)" % r.name)
        self.unsupported = sorted(set(unsupported))

    def _complex(self, sp):
        ids, mols = {}, []
        for m, mol in enumerate(_children(sp, "ListOfMolecules")):
            comps = []
            for c, comp in enumerate(_children(mol, "ListOfComponents")):
                comps.append([comp.get("name"), comp.get("state"), None])
                ids[comp.get("id")] = (m, c)
            mols.append([mol.get("name"), comps])
        for b in _children(sp, "ListOfBonds"):
            a, c = ids[b.get("site1")], ids[b.get("site2")]
            if mols[a[0]][1][a[1]][2] is not None or mols[c[0]][1][c[1]][2] is not None:
                raise ValueError("species %s: a component with more than one bond (not supported)" % sp.get("name"))
            mols[a[0]][1][a[1]][2] = c; mols[c[0]][1][c[1]][2] = a
        return Complex(mols)

    def _pattern(self, pe):
        ids, mols, bonds = {}, [], []
        for i, mol in enumerate(_children(pe, "ListOfMolecules")):
            ids[mol.get("id")] = (i,)
            comps = []
            for c, comp in enumerate(_children(mol, "ListOfComponents")):
                nb = comp.get("numberOfBonds")
                st = comp.get("state")                 # "?" (~?): any state, but the component must have one
                comps.append([comp.get("name"), st, {"0": "0", "+": "+", "?": "?"}.get(nb, nb)])
                ids[comp.get("id")] = (i, c)
            mols.append((mol.get("name"), comps))
        for b in _children(pe, "ListOfBonds"):
            a, c = ids[b.get("site1")], ids[b.get("site2")]
            j = len(bonds)
            bonds.append((a, c))
            mols[a[0]][1][a[1]][2] = ("b", j); mols[c[0]][1][c[1]][2] = ("b", j)
        for t, comps in mols:                          # a bond count with no listed bond: any bond
            for cp in comps:
                if isinstance(cp[2], str) and cp[2] not in ("0", "+", "?"):
                    cp[2] = "+"
        mols = [(t, [tuple(c) for c in comps]) for t, comps in mols]
        p = Pattern(mols, bonds)
        p.rel = (pe.get("relation"), int(pe.get("quantity"))) if pe.get("relation") else None
        return p, ids

    @staticmethod
    def _labels(pe, ids, pi):
        """{label: reactant site} for components carrying a label (%1 in BioNetGen) in a reactant pattern."""
        out = {}
        for mol in _children(pe, "ListOfMolecules"):
            for comp in _children(mol, "ListOfComponents"):
                if comp.get("label"):
                    out[comp.get("label")] = (pi,) + ids[comp.get("id")]
        return out

    def _new_molecule(self, mol):
        """A molecule a rule creates, from its product pattern: every component of its type, in type order, with the
        state given (else the type's first allowed state) and no bond (bonds come from AddBond operations).
        Returns (type, comps, {product component id: component index})."""
        t = mol.get("name")
        given = [(c.get("name"), c.get("state"), c.get("id")) for c in _children(mol, "ListOfComponents")]
        comps, where, used = [], {}, set()
        for ci, (name, states) in enumerate(self.mol_types[t]):
            comps.append([name, states[0] if states else None, None])
        for name, state, cid in given:
            ci = next(j for j, (n, _) in enumerate(self.mol_types[t]) if n == name and j not in used)
            used.add(ci)
            if state is not None:
                comps[ci][1] = state
            where[cid] = ci
        return t, comps, where

    def _rule(self, re_):
        reactants, site, rp_ids, labels = [], {}, {}, {}
        for pi, rp in enumerate(_children(re_, "ListOfReactantPatterns")):
            p, ids = self._pattern(rp)
            reactants.append(p)
            rp_ids[rp.get("id")] = pi
            labels.update(self._labels(rp, ids, pi))
            for k, v in ids.items():
                site[k] = (pi,) + v
        products, pmol, pp_ids, pmol_of = [], {}, {}, []
        for k, pp in enumerate(_children(re_, "ListOfProductPatterns")):
            products.append(self._pattern(pp)[0])
            pp_ids[pp.get("id")] = k
            pmol_of.append([mol.get("id") for mol in _children(pp, "ListOfMolecules")])
            for mol in _children(pp, "ListOfMolecules"):
                pmol[mol.get("id")] = mol
        fwd = {}                                       # product molecule or component id -> reactant one (BioNetGen's Map)
        for mi in _children(re_, "Map"):
            if mi.get("targetID"):
                fwd[mi.get("targetID")] = mi.get("sourceID")
        ops, new_mols, new_site, dm = [], [], {}, False
        listed = list(_children(re_, "ListOfOperations"))
        new_of, inherit = {}, []
        for op in listed:                              # molecules first, so that bonds to them can be resolved
            if _tag(op) == "Add":
                t, comps, where = self._new_molecule(pmol[op.get("id")])
                k = len(new_mols)
                new_mols.append((t, comps))
                new_of[op.get("id")] = k
                inh = {}
                clabel = {c.get("id"): c.get("label") for c in _children(pmol[op.get("id")], "ListOfComponents")}
                for cid, ci in where.items():
                    new_site[cid] = ("n", k, ci)
                    if cid in fwd and fwd[cid] in site:  # a component mapped from a reactant's: its state is inherited
                        inh[ci] = site[fwd[cid]]
                    elif clabel.get(cid) in labels:      # or carrying the label (%n) of a reactant's component
                        inh[ci] = labels[clabel[cid]]
                inherit.append(inh)
                ops.append(("newmol", k))

        def anysite(i):
            return site[i] if i in site else new_site[i]

        for op in listed:
            t = _tag(op)
            if t == "AddBond":
                ops.append(("add", anysite(op.get("site1")), anysite(op.get("site2"))))
            elif t == "DeleteBond":
                ops.append(("del", site[op.get("site1")], site[op.get("site2")]))
            elif t == "StateChange":
                ops.append(("state", anysite(op.get("site")), op.get("finalState")))
            elif t == "Delete":
                i = op.get("id")
                dm = dm or op.get("DeleteMolecules") == "1"
                if i in rp_ids:
                    ops.append(("delsp", ("s", rp_ids[i])))
                else:
                    ops.append(("delmol", ("m",) + site[i]))
            elif t == "Add":
                pass
            else:
                raise ValueError("operation %s not understood (rule %s)" % (t, re_.get("name")))
        if any(o[0] == "state" and o[1][0] == "n" for o in ops):
            raise ValueError("StateChange on a new molecule (rule %s)" % re_.get("name"))
        include, exclude, pinclude, pexclude = {}, {}, {}, {}
        for tagname, dst, ids_ in (("ListOfIncludeReactants", include, rp_ids), ("ListOfExcludeReactants", exclude, rp_ids),
                                   ("ListOfIncludeProducts", pinclude, pp_ids), ("ListOfExcludeProducts", pexclude, pp_ids)):
            for e in re_:
                if _tag(e) == tagname:
                    dst.setdefault(ids_[e.get("id")], []).extend(self._pattern(p)[0] for p in e)
        prep = {}                                      # product pattern -> a molecule that ends up in its complex
        for k in set(pinclude) | set(pexclude):
            rep = None
            for mid in pmol_of[k]:
                if mid in new_of:
                    rep = ("n", new_of[mid]); break
                if mid in fwd and fwd[mid] in site:
                    rep = ("m",) + site[fwd[mid]]; break
            if rep is None:
                raise ValueError("include/exclude_products: no molecule of product pattern %d traced (rule %s)" % (k, re_.get("name")))
            prep[k] = rep
        rl = _child(re_, "RateLaw")
        ks = [rc.get("value") for rc in _children(rl, "ListOfRateConstants")]
        ratelaw = {"type": rl.get("type"), "constants": ks, "totalrate": rl.get("totalrate") == "1", "name": rl.get("name"),
                   "args": [(a.get("id"), a.get("type"), a.get("value")) for a in _children(rl, "ListOfArguments")],
                   "name1": rl.get("name1"), "name2": rl.get("name2"),             # FunctionProduct
                   "args1": [(a.get("id"), a.get("type"), a.get("value")) for a in _children(rl, "ListOfArguments1")],
                   "args2": [(a.get("id"), a.get("type"), a.get("value")) for a in _children(rl, "ListOfArguments2")]}
        r = Rule(re_.get("name"), reactants, products, ops, ks[0] if ks else None, float(re_.get("symmetry_factor", "1")), site,
                 rl.get("type"), new_mols, dm, include, exclude, ratelaw)
        r.source = False
        r.tags = {k: v for k, v in site.items() if len(v) == 2}      # XML molecule id -> (pattern, molecule)
        r.tags.update({k: (v,) for k, v in rp_ids.items()})           # XML pattern id -> (pattern,): the species
        r.inherit = inherit                             # per new molecule: {component: reactant site whose state it takes}
        r.product_checks = [(prep[k], pinclude.get(k, []), pexclude.get(k, [])) for k in sorted(prep)]
        return r


def rate_factor(expr):
    """'2*kp1' -> (2.0, 'kp1')."""
    f, names = 1.0, []
    for part in expr.split("*"):
        try:
            f *= float(part)
        except ValueError:
            names.append(part)
    return f, "*".join(names)


def read_net(path):
    """Species (index -> BNGL string) and reactions (reactant indices, product indices, factor, constant, rule) of a .net file."""
    species, reactions, block = {}, [], None
    for line in open(path):
        s = line.split("#")[0].strip() if not line.strip().startswith("begin") else line.strip()
        if line.strip().startswith("begin "):
            block = line.split()[1]; continue
        if line.strip().startswith("end "):
            block = None; continue
        if not s:
            continue
        if block == "species":
            parts = s.split()
            species[int(parts[0])] = parts[1]
        elif block == "reactions":
            parts = s.split()
            rule = line.split("#")[1].strip() if "#" in line else ""
            r = [int(x) for x in parts[1].split(",") if x != "0"]
            p = [int(x) for x in parts[2].split(",") if x != "0"]
            f, k = rate_factor(parts[3])
            reactions.append((r, p, f, k, rule))
    return species, reactions
