"""
BNGL read without BioNetGen: the model text as the XML BioNetGen 2 writes for it (writeXML), as an ElementTree.

    from ezgillespz.nf import bngl_reader, rbengine
    root = bngl_reader.xml_tree(open("model.bngl").read())       # the model's blocks; actions already removed
    model = rbengine.Model(root)                                  # what the rule engines take

The rules of the language are BioNetGen 2.9.3's, taken from its reader (Perl2/BNGModel.pm, SpeciesGraph.pm,
Molecule.pm, Component.pm, RxnRule.pm): how a pattern is written, which product molecule a reactant molecule becomes
(RxnRule::findMap, SpeciesGraph::buildLabelMap) and so which bonds, states and molecules a rule changes, and how
unnamed rules, rates and starting amounts are named (_R1, _rateLaw1, _InitialConc1).

It reads all of a model or none: whatever it does not read as BioNetGen does raises Unsupported, with the reason, and
the caller gives the file to BioNetGen. Unsupported covers mistakes in the file too, so that BioNetGen words the error.
Not read: compartments, energy patterns, population maps, functions with arguments (local functions), TotalRate, the
rate laws MM / Sat / Hill / Arrhenius / FunctionProduct, MatchOnce, rule priorities, components with several bonds.
validation/nf/bngl_reader_check.py compares it with BioNetGen's own XML on the corpus.
"""
import re
import xml.etree.ElementTree as ET

__all__ = ["Unsupported", "xml_tree"]


class Unsupported(ValueError):
    """Something in the file this reader leaves to BioNetGen; the message says what and, where known, in which line."""


_W = re.ASCII                                          # \w as BioNetGen's Perl reads it: A-Z a-z 0-9 _
_NAME = re.compile(r"[A-Za-z_]\w*", _W)
_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?(?![\w.])", _W)
_BINARY = re.compile(r"\s*(\*\*|&&|\|\||>=|<=|==|!=|[-+*/^<>])")
# BioNetGen's functions (Expression.pm) that the package's expression reader has with the same meaning
_BUILTIN = {"exp", "ln", "log10", "log2", "abs", "rint", "sqrt", "cos", "sin", "tan", "asin", "acos", "atan", "sinh", "cosh",
            "tanh", "asinh", "acosh", "atanh", "if", "min", "max"}
_BUILTIN_OTHER = {"time", "sum", "avg", "mratio", "TFUN"}
_CONSTANTS = {"_pi", "_e"}


# ---- expressions

class _Expr:
    """An expression's text, the names it uses, and its form: "num", "var" (one name), "call" (a name with ()), "other"
    (a function's value) or "op" (an operator's; put in brackets inside another expression). The text is what
    BioNetGen writes into its networks (Expression::toString), with its grouping spelled out: && and || rank equally,
    and - before a name binds tighter than ^."""

    def __init__(self, text, names, form):
        self.text, self.names, self.form = text, names, form

    def inner(self):
        return "(%s)" % self.text if self.form == "op" else self.text


_RANKS = (("**", "^"), ("*", "/"), ("+", "-"), ("<", ">", "==", "!=", ">=", "<="), ("&&", "||"))


def _group(items):
    """[operand, operator, operand, ...] as one expression (Expression.pm, arrayToExpression)."""
    for ops in _RANKS:
        out = items[:1]
        for op, x in zip(items[1::2], items[2::2]):
            if op in ops:
                a = out.pop()
                out.append(_Expr(a.inner() + op + x.inner(), a.names | x.names, "op"))
            else:
                out += [op, x]
        items = out
    return items[0]


def _blanks(s, i):
    while i < len(s) and s[i].isspace():
        i += 1
    return i


def _operand(s, i):
    m = _NUMBER.match(s, i)
    if m:
        t = re.match(r"([+-]?\d+)\.(?!\d)(.*)$", m.group())      # "5." is written 5.0
        return _Expr("%s.0%s" % t.groups() if t else m.group(), frozenset(), "num"), m.end()
    if i < len(s) and s[i] in "+-!":                      # a sign belongs to the operand after it
        if _NUMBER.match(s, _blanks(s, i + 1)):
            raise Unsupported("a sign apart from its number in %r" % s[i:].strip())
        x, j = _operand(s, _blanks(s, i + 1))
        return _Expr(s[i] + x.inner(), x.names, "op"), j
    if i < len(s) and s[i] == "(":
        x, j = _expression(s, i + 1)
        j = _blanks(s, j)
        if s[j:j + 1] != ")":
            raise Unsupported("missing ) in %r" % s[i:].strip())
        return x, j + 1
    m = _NAME.match(s, i)
    if not m:
        raise Unsupported("cannot read the expression %r" % s[i:].strip())
    name, j = m.group(), _blanks(s, m.end())
    if name in _BUILTIN_OTHER:
        raise Unsupported("the function %s" % name)
    if s[j:j + 1] != "(":
        if name in _BUILTIN:
            raise Unsupported("the function name %s used as a variable" % name)
        return (_Expr(name, frozenset(), "other") if name in _CONSTANTS else _Expr(name, frozenset((name,)), "var")), m.end()
    args, j = [], _blanks(s, j + 1)
    while s[j:j + 1] != ")":
        x, j = _expression(s, j)
        args.append(x)
        j = _blanks(s, j)
        if s[j:j + 1] == ",":
            j = _blanks(s, j + 1)
        elif s[j:j + 1] != ")":
            raise Unsupported("cannot read the expression %r" % s[i:].strip())
    names = frozenset().union(*(x.names for x in args))
    if name in _BUILTIN:
        return _Expr("%s(%s)" % (name, ",".join(x.inner() for x in args)), names, "other"), j + 1
    if args:
        raise Unsupported("%s(...) with an argument (a local function)" % name)
    return _Expr(name + "()", frozenset((name,)), "call"), j + 1


def _expression(s, i=0):
    """(the expression that starts at s[i], the position after it), read as Expression::readString does: operands and
    operators in turn, up to the first thing after an operand that is no operator."""
    items = []
    while True:
        x, i = _operand(s, _blanks(s, i))
        items.append(x)
        m = _BINARY.match(s, i)
        if not m:
            return _group(items), i
        items.append(m.group(1))
        i = m.end()


def _whole_expression(s):
    e, i = _expression(s)
    if s[i:].strip():
        raise Unsupported("%r after an expression" % s[i:].strip())
    return e


# ---- patterns

class _Comp:
    __slots__ = ("name", "state", "bond", "label")

    def __init__(self, name):
        self.name, self.state, self.bond, self.label = name, None, None, None     # bond: None, "+", "?" or its label


class _Mol:
    __slots__ = ("name", "comps", "label")

    def __init__(self, name):
        self.name, self.comps, self.label = name, [], None


class _Pat:
    """A pattern: molecules, the bonds between them ((m, c), (m2, c2)), label, fixed ($), quantifier (relation, number)."""

    def __init__(self):
        self.mols, self.bonds, self.label, self.fixed, self.rel = [], [], None, False, None


_ATTR = re.compile(r"([~%!@])(\w+|\+|\?)", _W)
_HEAD = re.compile(r"([\w\s%@*]+)(::|:)\s*", _W)
_HEAD_PARTS = re.compile(r"(?:\w+\s*)?(?:%(\w+))?$", _W)
_NULL = re.compile(r"0(?=$|\s|\+|<->|->|,)")
_QUANT = re.compile(r"(==|=|<=|>=|<|>)(\d+)")


def _molecule(s, i):
    m = _NAME.match(s, i)
    if not m:
        raise Unsupported("cannot read a molecule at %r" % s[i:i + 40])
    mol, i, seen = _Mol(m.group()), m.end(), False
    while i < len(s):
        if s[i] == "(":
            if seen:
                raise Unsupported("two component lists on molecule %s" % mol.name)
            seen, i = True, i + 1
            while True:
                if i >= len(s):
                    raise Unsupported("missing ) after molecule %s" % mol.name)
                if s[i] == ",":
                    i += 1
                    continue
                if s[i] == ")":
                    i += 1
                    break
                m = _NAME.match(s, i)
                if not m:
                    raise Unsupported("cannot read a component of %s at %r" % (mol.name, s[i:i + 40]))
                c, i = _Comp(m.group()), m.end()
                while i < len(s) and s[i] not in ",)":
                    m = _ATTR.match(s, i)
                    if not m:
                        raise Unsupported("cannot read component %s of %s at %r" % (c.name, mol.name, s[i:i + 40]))
                    kind, arg, i = m.group(1), m.group(2), m.end()
                    if kind == "@":
                        raise Unsupported("compartments")
                    field = {"~": "state", "!": "bond", "%": "label"}[kind]
                    if getattr(c, field) is not None or (kind != "!" and arg == "+") or (kind == "%" and arg == "?"):
                        raise Unsupported("component %s of %s has two %ss, or one that cannot be read" % (c.name, mol.name, field))
                    setattr(c, field, arg)
                mol.comps.append(c)
            continue
        m = _ATTR.match(s, i)
        if m:
            if m.group(1) == "@":
                raise Unsupported("compartments")
            if m.group(1) != "%" or mol.label is not None or m.group(2) in "+?":
                raise Unsupported("%r on molecule %s" % (m.group(), mol.name))
            mol.label, i = m.group(2), m.end()
            continue
        if s[i] == "{":
            raise Unsupported("an attribute in {} on molecule %s" % mol.name)
        break
    return mol, i


def _pattern(s, i, stop):
    """(pattern, or None for the null pattern 0; the position after it). stop: the regular expression that ends one
    (SpeciesGraph::readString)."""
    while i < len(s) and s[i].isspace():
        i += 1
    if i >= len(s) or stop.match(s, i):
        raise Unsupported("a pattern is missing at %r" % s[i:i + 40])
    m = _NULL.match(s, i)
    if m:
        return None, m.end()
    p = _Pat()
    m = _HEAD.match(s, i)
    if m:
        if "@" in m.group(1):
            raise Unsupported("compartments")
        h = _HEAD_PARTS.match(m.group(1))
        if not h:
            raise Unsupported("cannot read %r before a pattern" % m.group())
        p.label, i = h.group(1), m.end()
    while i < len(s) and not stop.match(s, i):
        if s[i] == ".":
            i += 1
        elif s[i] == "$":
            p.fixed, i = True, i + 1
        elif s[i] == "{":
            raise Unsupported("an attribute in {} on a pattern")
        elif s[i] == "@":
            raise Unsupported("compartments")
        else:
            m = _QUANT.match(s, i)
            if m:
                if p.rel:
                    raise Unsupported("two quantifiers on a pattern")
                p.rel, i = ("==" if m.group(1) == "=" else m.group(1), m.group(2)), m.end()
            else:
                mol, i = _molecule(s, i)
                p.mols.append(mol)
    if not p.mols:
        raise Unsupported("a pattern without molecules")
    ends = {}
    for m_, mol in enumerate(p.mols):
        for c_, c in enumerate(mol.comps):
            if c.bond is not None and c.bond not in "+?":
                ends.setdefault(c.bond, []).append((m_, c_))
    for lab, e in ends.items():
        if len(e) != 2:
            raise Unsupported("bond !%s has %d end%s in a pattern" % (lab, len(e), "" if len(e) == 1 else "s"))
    p.bonds = sorted(tuple(e) for e in ends.values())
    return p, i


def _connected(p):
    seen, todo = {0}, [0]
    while todo:
        i = todo.pop()
        for a, b in p.bonds:
            for x, y in ((a[0], b[0]), (b[0], a[0])):
                if x == i and y not in seen:
                    seen.add(y)
                    todo.append(y)
    return len(seen) == len(p.mols)


# ---- which product molecule and component each reactant one becomes

def _label_map(mols):
    """{label: index} over the molecules of one side of a rule, in order (SpeciesGraph::buildLabelMap): a molecule is
    known by its %label, else by its name, its components' names and its place among those alike; a component by its
    %label, else by its molecule, its name and its place among those alike. An index is (m,) or (m, c)."""
    out, count = {}, {}

    def nth(key):
        count[key] = count.get(key, 0) + 1
        return "%s%d" % (key, count[key])
    for m, mol in enumerate(mols):
        cl = ["%" + c.label if c.label is not None else c.name for c in mol.comps]
        ml = "%" + mol.label if mol.label is not None else nth("%s_%s_" % (mol.name, "_".join(sorted(cl))))
        for key, at in [(ml, (m,))] + [(c if c[0] == "%" else nth("%s|%s_" % (ml, c)), (m, k)) for k, c in enumerate(cl)]:
            if key in out:
                raise Unsupported("the label %s is used twice" % key)
            out[key] = at
    return out


class _Rule:
    """One direction of a rule with its operations, as RxnRule::findMap derives them."""

    def __init__(self, name, reac, prod, rate, delete_molecules, tests):
        self.name, self.reac, self.prod, self.rate, self.delete_molecules = name, reac, prod, rate, delete_molecules
        self.tests = tests                              # {"IncludeReactants": {pattern index: [patterns]}, ...}
        rid = [(p, m) for p, pat in enumerate(reac) for m in range(len(pat.mols))]
        pid = [(p, m) for p, pat in enumerate(prod) for m in range(len(pat.mols))]
        rmol, pmol = [reac[p].mols[m] for p, m in rid], [prod[p].mols[m] for p, m in pid]
        lr, lp = _label_map(rmol), _label_map(pmol)

        def out(ids, at):                               # aggregate index -> (pattern, molecule[, component])
            return None if at is None else ids[at[0]] + at[1:]
        self.fwd = {out(rid, at): out(pid, lp.get(k)) for k, at in lr.items()}
        back = {out(pid, at): out(rid, lr.get(k)) for k, at in lp.items()}
        self.back = back
        self.state, self.unbind, self.new, self.bind, self.delete = [], [], [], [], []

        for p, pat in enumerate(reac):
            gone = [m for m in range(len(pat.mols)) if self.fwd[(p, m)] is None]
            if delete_molecules or len(gone) < len(pat.mols):
                self.delete += [(p, m) for m in gone]
            else:
                self.delete.append((p,))                # every molecule of the pattern gone: the whole species
        for at, mol in zip(pid, pmol):
            if back[at] is None:
                self.new.append(at)
                for c, comp in enumerate(mol.comps):
                    if comp.bond in ("+", "?") or comp.state == "?":
                        raise Unsupported("a wildcard on a molecule that rule %s creates" % name)
        for (p, m), mol in zip(rid, rmol):
            to = self.fwd[(p, m)]
            if to is None:
                continue
            other = prod[to[0]].mols[to[1]]
            if other.name != mol.name or len(other.comps) != len(mol.comps):
                raise Unsupported("the two sides of rule %s name different components of molecule %s" % (name, mol.name))
            for c, a in enumerate(mol.comps):
                t = self.fwd[(p, m, c)]
                if t is None or t[:2] != to:
                    raise Unsupported("the two sides of rule %s name different components of molecule %s" % (name, mol.name))
                b = other.comps[t[2]]
                if b.name != a.name:
                    raise Unsupported("a label in rule %s joins components %s and %s" % (name, a.name, b.name))
                if a.state != b.state:
                    if b.state is None or b.state == "?":
                        raise Unsupported("the state of %s in rule %s is given before and not after" % (a.name, name))
                    self.state.append(((p, m, c), b.state))
                wa, wb = a.bond if a.bond in ("+", "?") else None, b.bond if b.bond in ("+", "?") else None
                if wa != wb:
                    raise Unsupported("a bond wildcard on one side only of rule %s" % name)

        def bonds(pats):
            return [((p,) + a, (p,) + b) for p, pat in enumerate(pats) for a, b in pat.bonds]
        rb, pb = bonds(reac), bonds(prod)
        pset, kept = {frozenset(b) for b in pb}, set()
        for a, b in rb:
            x, y = self.fwd[a], self.fwd[b]
            if x is None or y is None:
                continue
            if frozenset((x, y)) in pset:
                kept.add(frozenset((x, y)))
            else:
                self.unbind.append((a, b, x[0] == y[0]))
        self.bind = [b for b in pb if frozenset(b) not in kept]


# ---- the model

_BLOCKS = {"parameters", "functions", "molecule types", "species", "seed species", "observables", "reaction rules"}
_RSEP = re.compile(r"\s*\+\s*|\s*(<?->)\s*")
_PSEP = re.compile(r"\s*(\+)\s*|\s+")
_OSEP = re.compile(r"\s*,\s*|\s+")
_CSEP = re.compile(r",")
_SSEP = re.compile(r"\s+")
_OTHER_LAW = re.compile(r"(Sat|MM|Hill|FunctionProduct|Arrhenius)\(")
_LINE_LABEL = re.compile(r"\s*(\w+)\s*:\s+", _W)
_INDEX = re.compile(r"\s*\d+\s+")


class _Model:
    def __init__(self, text):
        self.params, self.functions = {}, {}            # name -> _Expr, in file order
        self.types, self.strict = {}, False             # name -> [(component, [states])]
        self.seeds, self.observables, self.rules = [], [], []
        self.kind = {}                                  # every name in use -> "parameter", "function", "observable"
        self.uses = []                                  # (names used, where, which kinds may be there)
        block, line = None, ""
        read = {"parameters": self._parameter, "functions": self._function, "molecule types": self._type,
                "species": self._seed, "seed species": self._seed, "observables": self._observable, "reaction rules": self._rule}
        try:
            for line in _lines(text):
                m = re.match(r"\s*(begin|end)\s+(\S.*?)\s*$", line)
                what = " ".join(m.group(2).split()) if m else None
                if m and what == "model" and block is None:
                    continue
                if m and m.group(1) == "begin":
                    if block is not None or what not in _BLOCKS:
                        raise Unsupported("a block '%s'" % what if block is None else "a block inside another")
                    block = what
                    self.strict = self.strict or what == "molecule types"
                elif m:
                    if what != block:
                        raise Unsupported("'end %s' where '%s' was open" % (what, block))
                    block = None
                elif block is None:
                    if not re.match(r"\s*(version|substanceUnits|setModelName)\s*\(", line) \
                            and not re.match(r"\s*setOption\s*\(\s*[\"']SpeciesLabel[\"']\s*,", line):
                        raise Unsupported("this line outside the blocks")
                else:
                    read[block](line)
        except Unsupported as e:
            raise Unsupported("%s (in the line: %s)" % (e, " ".join(line.split())[:120])) from None
        if block is not None:
            raise Unsupported("the block '%s' has no end" % block)
        if not self.seeds:
            raise Unsupported("no seed species")
        for names, where, kinds in self.uses:
            for n in sorted(names):
                k = self.kind.get(n)
                if k is None:
                    raise Unsupported("%s uses %s, which is not defined" % (where, n))
                if k not in kinds:
                    raise Unsupported("%s uses the %s %s" % (where, k, n))

    def _define(self, name, kind):
        if name in self.kind or name in _BUILTIN | _BUILTIN_OTHER | _CONSTANTS:
            raise Unsupported("the name %s is defined twice" % name)
        self.kind[name] = kind

    def _unused(self, base):
        i = 1
        while base + str(i) in self.kind:
            i += 1
        return base + str(i)

    @staticmethod
    def _bare(line, index=True):
        s = line.strip()
        if index:
            s = _INDEX.sub("", s, count=1) if _INDEX.match(s) else s
        m = _LINE_LABEL.match(s)
        if m:
            if m.group(1)[0].isdigit():
                raise Unsupported("a label that begins with a number")
            s = s[m.end():]
        return s

    def _parameter(self, line):
        m = re.match(r"([A-Za-z_]\w*)\s*(?:=(?!=)\s*)?(.+)$", self._bare(line), _W)
        if not m:
            raise Unsupported("cannot read a parameter")
        e = _whole_expression(m.group(2))
        self._define(m.group(1), "parameter")
        self.params[m.group(1)] = e
        self.uses.append((e.names, "parameter " + m.group(1), ("parameter",)))

    def _function(self, line):
        m = re.match(r"([A-Za-z_]\w*)\s*(?:\(\s*([^()]*)\))?\s*(?:=(?!=)\s*)?(.+)$", self._bare(line), _W)
        if not m:
            raise Unsupported("cannot read a function")
        if m.group(2) and m.group(2).strip():
            raise Unsupported("a function with arguments (a local function)")
        e = _whole_expression(m.group(3))
        self._define(m.group(1), "function")
        self.functions[m.group(1)] = e
        self.uses.append((e.names, "function " + m.group(1), ("parameter", "function", "observable")))

    def _type(self, line):
        s = self._bare(line)
        m = re.match(r"([A-Za-z_]\w*)\s*(?:\(([^()]*)\))?\s*$", s, _W)
        if not m:
            raise Unsupported("cannot read a molecule type")
        comps = []
        for part in filter(None, re.split(r"[,.]", m.group(2) or "")):
            c = re.match(r"\s*([A-Za-z_]\w*)((?:~\w+)*)\s*$", part, _W)
            if not c:
                raise Unsupported("cannot read component %r of a molecule type" % part)
            comps.append((c.group(1), c.group(2).split("~")[1:]))
        for name, states in comps:                      # BioNetGen sorts the states of components of one name
            if sum(n == name for n, _ in comps) > 1:
                states.sort()
                if any(n == name and sorted(st) != states for n, st in comps):
                    raise Unsupported("components %s with different states" % name)
        if m.group(1) in self.types:
            raise Unsupported("molecule type %s is defined twice" % m.group(1))
        self.types[m.group(1)] = comps

    def _check(self, p, whole=False, inherits=(), seed=False):
        """The pattern's molecules against their types (MoleculeType::check); without a block of types, the first
        molecule of a name defines its type (in a seed species, its components sorted by name). whole: a species, every component given. inherits: components (molecule
        index, component index) whose state comes from elsewhere."""
        for mi, mol in enumerate(p.mols):
            if mol.name not in self.types:
                if self.strict:
                    raise Unsupported("molecule %s has no type" % mol.name)
                states = {}
                for c in mol.comps:
                    states.setdefault(c.name, [])
                    if c.state not in (None, "?") and c.state not in states[c.name]:
                        states[c.name].append(c.state)
                self.types[mol.name] = [(c.name, states[c.name]) for c in
                                        (sorted(mol.comps, key=lambda c: c.name) if seed else mol.comps)]
            left = list(self.types[mol.name])
            for ci, c in enumerate(mol.comps):
                k = next((j for j, t in enumerate(left) if t[0] == c.name), None)
                if k is None:
                    raise Unsupported("molecule %s has no component %s to spare" % (mol.name, c.name))
                states = left.pop(k)[1]
                if c.state is None:
                    if whole and states and (mi, ci) not in inherits:
                        raise Unsupported("the state of %s in %s must be given" % (c.name, mol.name))
                elif c.state != "?" and c.state not in states:
                    if self.strict or not states:
                        raise Unsupported("%s is no state of component %s of %s" % (c.state, c.name, mol.name))
                    states.append(c.state)
                if whole and (c.state == "?" or c.bond in ("+", "?")):
                    raise Unsupported("a wildcard in a species")
            if whole and left:
                raise Unsupported("component %s of %s is missing" % (left[0][0], mol.name))

    def _seed(self, line):
        s = self._bare(line)
        p, i = _pattern(s, 0, _SSEP)
        if p is None:
            raise Unsupported("the null pattern as a species")
        if p.rel or not _connected(p):
            raise Unsupported("a species that is not one complex")
        self._check(p, whole=True, seed=True)
        e = _whole_expression(s[i:])
        self.uses.append((e.names, "a starting amount", ("parameter",)))
        if e.form in ("num", "var"):
            amount = e.text
        else:
            amount = self._unused("_InitialConc")
            self._define(amount, "parameter")
            self.params[amount] = e
        self.seeds.append((p, amount))

    def _observable(self, line):
        s = self._bare(line, index=False)
        m = re.match(r"(Molecules|Species)\s+([A-Za-z_]\w*)\s+(?=\S)", s, _W)
        if not m:
            raise Unsupported("cannot read an observable")
        self._define(m.group(2), "observable")
        i, pats = m.end(), []
        while i < len(s):
            p, i = _pattern(s, i, _OSEP)
            sep = _OSEP.match(s, i)
            i = sep.end() if sep else i
            if p is not None:
                if p.fixed:
                    raise Unsupported("$ in an observable")
                self._check(p)
                pats.append(p)
        self.observables.append((m.group(2), m.group(1), pats))

    def _side(self, s, i, sep):
        """(patterns, position, the separator that ended the side): reactants up to the arrow, products up to a blank."""
        pats = []
        while True:
            p, i = _pattern(s, i, sep)
            if p is not None:
                if p.fixed or p.rel:
                    raise Unsupported("$ or a quantifier in a rule")
                self._check(p)
                pats.append(p)
            m = sep.match(s, i)
            if not m:
                raise Unsupported("the rule ends too early")
            i = m.end()
            if (sep is _RSEP) == bool(m.group(1)):       # the arrow; or, in products, a blank and no +
                return pats, i, m.group(1)

    def _rate(self, s, i):
        """(kind "Ele" or "Function", the parameter's or function's name, position after it) (RateLaw::newRateLaw)."""
        if _OTHER_LAW.match(s, i):
            raise Unsupported("the rate law %s" % _OTHER_LAW.match(s, i).group(1))
        e, i = _expression(s, i)
        if re.match(r"\s*=", s[i:]):
            raise Unsupported("= in a rate law")
        for n in e.names:
            if n not in self.kind:
                raise Unsupported("the rate uses %s, which is not defined before the rule" % n)
        kinds = {self.kind[n] for n in e.names}
        if e.form in ("var", "call"):
            name = next(iter(e.names))
            if self.kind[name] == "observable" or (e.form == "call" and self.kind[name] == "parameter"):
                raise Unsupported("the %s %s as a rate law" % (self.kind[name], name))
            return "Function" if self.kind[name] == "function" else "Ele", name, i
        name = self._unused("_rateLaw")
        if kinds & {"function", "observable"}:
            self._define(name, "function")
            self.functions[name] = e
            return "Function", name, i
        self._define(name, "parameter")
        self.params[name] = e
        return "Ele", name, i

    def _rule(self, line):
        s, name = line.strip(), None
        m = re.match(r"([\w\s]*\w)\s*:\s*", s, _W)
        if m:
            name = m.group(1)
            if re.search(r"\s|^\d", name):
                raise Unsupported("the rule name %r" % name)
            s = s[m.end():]
        elif not re.match(r"0\s*(\+|->|<->)", s) and _INDEX.match(s):
            m = _INDEX.match(s)
            name, s = m.group().strip(), s[m.end():]
        reac, i, arrow = self._side(s, 0, _RSEP)
        prod, i, _ = self._side(s, i, _PSEP)
        if len(reac) > 2 or (arrow == "<->" and len(prod) > 2):
            raise Unsupported("a rule with more than two reactants")
        if re.search(r"(^|\s)TotalRate(\s|$)", s[i:]):
            raise Unsupported("TotalRate")
        rates = [self._rate(s, i)]
        rest = s[rates[0][2]:].strip()
        if arrow == "<->":
            if not rest.startswith(","):
                raise Unsupported("no second rate for a reversible rule")
            rest = rest[1:].strip()
            rates.append(self._rate(rest, 0))
            rest = rest[rates[1][2]:].strip()
        delete = False
        tests = {k: {} for k in ("IncludeReactants", "ExcludeReactants", "IncludeProducts", "ExcludeProducts")}
        for word in rest.split():
            m = re.match(r"(include|exclude)_(reactants|products)\((\d+),(.+)\)$", word)
            if word == "DeleteMolecules":
                delete = True
            elif word == "MoveConnected":
                pass                                    # about compartments, of which there are none
            elif m:
                k, side = int(m.group(3)) - 1, reac if m.group(2) == "reactants" else prod
                if not 0 <= k < len(side):
                    raise Unsupported("%s with pattern number %s" % (m.group(1), m.group(3)))
                j, arg = 0, m.group(4)
                while j < len(arg):
                    p, j = _pattern(arg, j, _CSEP)
                    if p is None or p.fixed or p.rel:
                        raise Unsupported("this argument of %s" % m.group(1))
                    self._check(p)
                    tests[m.group(1).capitalize() + m.group(2).capitalize()].setdefault(k, []).append(p)
                    j += 1                              # the comma
            else:
                raise Unsupported("%r after the rate" % word)
        names = {r.name for r in self.rules}
        if name is None:
            n = sum(r.name.startswith("_R") and r.name[2:].isdigit() for r in self.rules) + 1
            while "_R%d" % n in names:
                n += 1
            name = "_R%d" % n
        if name in names or "_reverse_" + name in names:
            raise Unsupported("two rules named %s" % name)
        new = [_Rule(name, reac, prod, rates[0], delete, tests)]
        if arrow == "<->":
            swap = {"IncludeReactants": "IncludeProducts", "ExcludeReactants": "ExcludeProducts",
                    "IncludeProducts": "IncludeReactants", "ExcludeProducts": "ExcludeReactants"}
            new.append(_Rule("_reverse_" + name, prod, reac, rates[1], delete, {k: tests[swap[k]] for k in tests}))
        for r in new:
            for p, m_ in r.new:                         # a molecule a rule makes is whole; its states may be inherited
                one = _Pat()
                one.mols = [r.prod[p].mols[m_]]
                self._check(one, whole=True, inherits={(0, c) for c in range(len(one.mols[0].comps)) if r.back[(p, m_, c)]})
            self.rules.append(r)


def _lines(text):
    """The lines as BioNetGen joins them: comments off first, then a final backslash continues the line."""
    part = ""
    for raw in text.splitlines():
        s = part + raw.split("#", 1)[0]
        if s.rstrip().endswith("\\"):
            part = s.rstrip()[:-1]
            continue
        part = ""
        if s.strip():
            yield s
    if part.strip():
        yield part


# ---- the XML

def _pattern_xml(parent, tag, pid, p):
    e = ET.SubElement(parent, tag, id=pid)
    if p.label:
        e.set("label", p.label)
    if p.fixed:
        e.set("Fixed", "1")
    if p.rel:
        e.set("relation", p.rel[0])
        e.set("quantity", p.rel[1])
    lm = ET.SubElement(e, "ListOfMolecules")
    for m, mol in enumerate(p.mols):
        me = ET.SubElement(lm, "Molecule", id=_id(pid, m), name=mol.name)
        if mol.label is not None:
            me.set("label", mol.label)
        if mol.comps:
            lc = ET.SubElement(me, "ListOfComponents")
            for c, comp in enumerate(mol.comps):
                ce = ET.SubElement(lc, "Component", id=_id(pid, m, c), name=comp.name)
                if comp.state is not None:
                    ce.set("state", comp.state)
                if comp.label is not None:
                    ce.set("label", comp.label)
                ce.set("numberOfBonds", "0" if comp.bond is None else comp.bond if comp.bond in "+?" else "1")
    if p.bonds:
        lb = ET.SubElement(e, "ListOfBonds")
        for j, (a, b) in enumerate(p.bonds):
            ET.SubElement(lb, "Bond", id="%s_B%d" % (pid, j + 1), site1=_id(pid, *a), site2=_id(pid, *b))
    return e


def _id(pid, m=None, c=None):
    return pid + ("" if m is None else "_M%d" % (m + 1)) + ("" if c is None else "_C%d" % (c + 1))


def _text(p):
    """A species in BNGL."""
    num = {end: j + 1 for j, b in enumerate(p.bonds) for end in b}
    return ".".join("%s(%s)" % (mol.name, ",".join(
        c.name + ("~" + c.state if c.state is not None else "") + ("!%d" % num[(m, k)] if (m, k) in num else "")
        for k, c in enumerate(mol.comps))) for m, mol in enumerate(p.mols))


def _rule_xml(parent, n, r):
    rr = "RR%d" % n
    e = ET.SubElement(parent, "ReactionRule", id=rr, name=r.name)
    rid = lambda at: _id("%s_RP%d" % (rr, at[0] + 1), *at[1:])
    pid = lambda at: _id("%s_PP%d" % (rr, at[0] + 1), *at[1:])
    for tag, one, side, name in (("ListOfReactantPatterns", "ReactantPattern", r.reac, rid),
                                 ("ListOfProductPatterns", "ProductPattern", r.prod, pid)):
        le = ET.SubElement(e, tag)
        for k, p in enumerate(side):
            _pattern_xml(le, one, name((k,)), p)
    for what, by in r.tests.items():
        name = rid if what.endswith("Reactants") else pid
        for k in sorted(by):
            le = ET.SubElement(e, "ListOf" + what, id=name((k,)))
            for j, p in enumerate(by[k]):
                _pattern_xml(le, "Pattern", "%s_%s%d" % (name((k,)), what[:7], j + 1), p)
    kind, rate, _ = r.rate
    if kind == "Ele":
        rl = ET.SubElement(e, "RateLaw", id=rr + "_RateLaw", type="Ele", totalrate="0")
        ET.SubElement(ET.SubElement(rl, "ListOfRateConstants"), "RateConstant", value=rate)
    else:
        rl = ET.SubElement(e, "RateLaw", id=rr + "_RateLaw", type="Function", name=rate, totalrate="0")
        ET.SubElement(rl, "ListOfArguments")
    me = ET.SubElement(e, "Map")
    for a in sorted(r.fwd):
        it = ET.SubElement(me, "MapItem", sourceID=rid(a))
        if r.fwd[a] is not None:
            it.set("targetID", pid(r.fwd[a]))
    ops = ET.SubElement(e, "ListOfOperations")
    for at, state in r.state:
        ET.SubElement(ops, "StateChange", site=rid(at), finalState=state)
    for a, b, together in r.unbind:
        o = ET.SubElement(ops, "DeleteBond", site1=rid(a), site2=rid(b))
        if together:
            o.set("ensureConnected", "1")
    for at in r.new:
        ET.SubElement(ops, "Add", id=pid(at))
    site = lambda at: rid(r.back[at]) if r.back[at] is not None else pid(at)
    for a, b in r.bind:
        ET.SubElement(ops, "AddBond", site1=site(a), site2=site(b))
    for at in r.delete:
        ET.SubElement(ops, "Delete", id=rid(at), DeleteMolecules="1" if r.delete_molecules else "0")


def xml_tree(text):
    """The <sbml> element of the XML BioNetGen 2 writes for the model in `text` (BNGL without actions). Parameters carry
    their expressions, not values. Raises Unsupported (see the module's text)."""
    m = _Model(text)
    root = ET.Element("sbml")
    e = ET.SubElement(root, "model", id="model")
    lp = ET.SubElement(e, "ListOfParameters")
    for name, x in _in_order(m.params):
        ET.SubElement(lp, "Parameter", id=name, type="ConstantExpression" if x.names else "Constant", expr=x.text)
    lt = ET.SubElement(e, "ListOfMoleculeTypes")
    for name, comps in m.types.items():
        te = ET.SubElement(lt, "MoleculeType", id=name)
        if comps:
            lc = ET.SubElement(te, "ListOfComponentTypes")
            for c, states in comps:
                ce = ET.SubElement(lc, "ComponentType", id=c)
                if states:
                    ls = ET.SubElement(ce, "ListOfAllowedStates")
                    for st in states:
                        ET.SubElement(ls, "AllowedState", id=st)
    ET.SubElement(e, "ListOfCompartments")
    ls = ET.SubElement(e, "ListOfSpecies")
    for n, (p, amount) in enumerate(m.seeds):
        se = _pattern_xml(ls, "Species", "S%d" % (n + 1), p)
        se.set("concentration", amount)
        se.set("name", _text(p))
    lr = ET.SubElement(e, "ListOfReactionRules")
    for n, r in enumerate(m.rules):
        _rule_xml(lr, n + 1, r)
    lo = ET.SubElement(e, "ListOfObservables")
    for n, (name, kind, pats) in enumerate(m.observables):
        oe = ET.SubElement(lo, "Observable", id="O%d" % (n + 1), name=name, type=kind)
        le = ET.SubElement(oe, "ListOfPatterns")
        for k, p in enumerate(pats):
            _pattern_xml(le, "Pattern", "O%d_P%d" % (n + 1, k + 1), p)
    lf = ET.SubElement(e, "ListOfFunctions")
    for name, x in m.functions.items():
        fe = ET.SubElement(lf, "Function", id=name)
        le = ET.SubElement(fe, "ListOfReferences")
        kinds = {"parameter": "ConstantExpression", "function": "Function", "observable": "Observable"}
        for ref in sorted(x.names):
            ET.SubElement(le, "Reference", name=ref, type=kinds[m.kind[ref]])
        ET.SubElement(fe, "Expression").text = x.text
    return root


def _in_order(params):
    """The parameters with each after those it uses (as BioNetGen writes them)."""
    done, out, todo = set(), [], list(params)
    while todo:
        ready = [n for n in todo if params[n].names <= done]
        if not ready:
            raise Unsupported("parameters defined through each other: %s" % ", ".join(todo[:5]))
        done |= set(ready)
        out += ready
        todo = [n for n in todo if n not in done]
    return [(n, params[n]) for n in out]
