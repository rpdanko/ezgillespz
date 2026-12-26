"""
ka2bngl.py - a Kappa model (KaSim 4 syntax, or Kappa 3 syntax run with `KaSim -syntax 3`) as a BioNetGen model whose
law is KaSim's, or a refusal with its reason. Standard library only.

The reverse of
ka_translate.py (BNGL -> Kappa, used for the BNGL-origin models). Every difference between the two languages that
changes the law is either made exact here or refused:

  1. Rate convention. KaSim fires a rule at k per *ordered* embedding (no automorphism division; checked
     against exact answers). BioNetGen divides by the rule's symmetry group, so the BNGL
     rate is k x |Aut(rule)| (agent permutations preserving both sides; ka_translate fix 2 is the inverse).
  2. Molecularity. A Kappa rule whose left-hand side has two connected components applies whether or not they lie in
     one complex (rate k, or k_uni when `{k_uni}` is given); BioNetGen's `A + B` only applies to two complexes. Each
     such rule becomes two BNGL rules: `A + B` at k and `A.B` (same complex) at k_uni (dropped when k_uni is 0).
  3. Product molecularity. BioNetGen applies a rule only when the products form as many complexes as it has product
     patterns; Kappa does not check. A rule whose right-hand side has two components becomes `c1 + c2` and `c1.c2`
     variants at the same rate (exactly one applies to any embedding).
  4. Kappa's site-without-link: "don't care" in Kappa 4, "free" in Kappa 3. Bond
     types `[s.B]` are expanded to an explicit partner `B(s!n)` (one partner per bond, so the count is unchanged).
  5. Deletion removes one agent (BNGL `DeleteMolecules`); creation adds agents (BNGL products not in the reactants).
  6. Seeds are full agents: omitted sites free, omitted states the first state declared (KaSim's default).

Refused, by class (the reason names the rule): tokens, counters, INF rates, rates or seeds that depend on observables
or time, state-changing perturbations ($ADD/$DEL/$UPDATE/$APPLY), three or more components on either side, a
pure-context component in a same-complex rule (BioNetGen counts it once per complex, Kappa per embedding), unbinding a
wildcard bond, deletion with two or more product components, non-integer seeds, molecules of one type listed in a
different order on the two sides (BioNetGen's molecule mapping).
Dropped on both sides (no effect on the law): output-only perturbations ($DIN, $FLUX, $PRINT, $SNAPSHOT, $STOP,
$TRACK, $PLOTENTRY, ...), observables that are not sums of single-component patterns.

  python ka2bngl.py model.ka [more.ka ...] outdir     (writes outdir/m.bngl, outdir/m_kasim.ka; prints the record)
"""
import copy, itertools, json, math, os, re, sys

VERSION = "ka2bngl 2 (28 Nov 2026): a +/. variant that joins a closed component (every signature site written, free or bonded inside) by '.' is not written - it never fires (KA2BNGL_KEEP_CLOSED=1 restores 1) | ka2bngl 1 (24 Nov 2026): Kappa 3/4 -> BNGL; rate x |Aut|, +/. variants on both sides, bond types expanded, DeleteMolecules"
MAX_AUT_PERMS = 40320


class Refuse(Exception):
    def __init__(self, cls, why):
        Exception.__init__(self, "%s: %s" % (cls, why))
        self.cls, self.why = cls, why


# ----------------------------------------------------------------------------- text
def strip_comments(s):
    """// and /* */ comments; '#' to the end of the line outside [] {} and quotes (Kappa 3 comments; '#' inside
    brackets is Kappa 4's don't-care)."""
    out, i, n = [], 0, len(s)
    inq, indq, depth = False, False, 0
    while i < n:
        c = s[i]
        if c == '"' and not inq:
            indq = not indq; out.append(c); i += 1; continue
        if indq:
            out.append(c); i += 1; continue
        if c == "'" :
            inq = not inq; out.append(c); i += 1; continue
        if not inq and c in "[{":
            depth += 1
        elif not inq and c in "]}":
            depth = max(0, depth - 1)
        if not inq and depth == 0 and c == "#":
            j = s.find("\n", i); i = n if j < 0 else j; continue
        if not inq and s.startswith("//", i):
            j = s.find("\n", i); i = n if j < 0 else j; continue
        if not inq and s.startswith("/*", i):
            j = s.find("*/", i + 2); k = n if j < 0 else j + 2
            out.append("\n" * s.count("\n", i, k)); i = k; continue
        if c == "\n":
            inq, depth = False, 0
        out.append(c); i += 1
    return "".join(out)


def statements(text):
    """Split into statements: a line starting with % or a quoted label starts one; a rule ends at the line holding its
    rate (after @) unless the next line continues an expression. Returns [(kind, body, raw)]."""
    text = re.sub(r"\\[ \t]*\r?\n", " ", strip_comments(text))          # '\' at the end of a line continues it
    lines = text.split("\n")
    st, cur = [], []

    def unq(x):                                                          # the text outside quotes
        return re.sub(r"'[^']*'|\"[^\"]*\"", "''", x)

    def flush():
        if cur:
            raw = " ".join(x.strip() for x in cur).strip()
            if raw:
                st.append(raw)
            cur[:] = []

    def incomplete(prev):
        p = unq(prev).strip()
        if p.count("(") > p.count(")") or p.count("[") > p.count("]") or p.count("{") > p.count("}"):
            return True
        if p.endswith(("@", ",", "+", "-", "*", "/", "{", "(", "->", "<->", ":")):
            return True
        if re.fullmatch(r"%(obs|var|plot):\s*''\s*", p) or re.fullmatch(r"''", p):        # a name or label alone
            return True
        if p.startswith("%init:") and "(" not in p:
            return True
        return False
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if cur and (incomplete(" ".join(cur)) or s.startswith(("|", "+", "*", "/", "$", "(", "[", "{", ",", "@"))
                    or re.match(r"(do|repeat|until)\b", s)):
            cur.append(s); continue
        if s.startswith(("%", "'")):
            flush()
        elif cur:
            prev = unq(" ".join(cur))
            if prev.lstrip().startswith("%") or "@" in prev:
                flush()
        cur.append(s)
    flush()
    return st


# ----------------------------------------------------------------------------- patterns
NAME = r"[A-Za-z_][A-Za-z0-9_\-+']*?"


def split_top(s, sep=","):
    out, d, cur = [], 0, ""
    for ch in s:
        if ch in "([{":
            d += 1
        elif ch in ")]}":
            d -= 1
        if ch == sep and d == 0:
            out.append(cur); cur = ""
        else:
            cur += ch
    out.append(cur)
    return [x.strip() for x in out]


def parse_link(tok, k3):
    """-> None (don't care), '.', int, '_', ('t', site, agent)."""
    t = tok.strip()
    if t in ("#", "?"):
        return None
    if t == ".":
        return "."
    if t == "_":
        return "_"
    if re.fullmatch(r"\d+", t):
        return int(t)
    m = re.fullmatch(r"([A-Za-z0-9_\-+']+)\.([A-Za-z_][A-Za-z0-9_\-+']*)", t)
    if m:
        return ("t", m.group(1), m.group(2))
    raise Refuse("syntax", "link %r" % tok)


def parse_agent(s, k3):
    """One agent (possibly with edits). Returns (name, {site: [state_l, state_r, link_l, link_r, given]}, agent_edit)
    agent_edit: None, '+' (created) or '-' (deleted)."""
    s = s.strip()
    m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_\-']*)\s*\((.*)\)\s*([+-]?)", s, re.S)
    if not m:
        raise Refuse("syntax", "agent %r" % s[:60])
    name, body, ed = m.group(1), m.group(2), (m.group(3) or None)
    sites = {}
    if k3:
        for item in [x for x in split_top(body, ",") if x]:
            mm = re.fullmatch(r"([A-Za-z0-9_\-+']+)((?:~[A-Za-z0-9_\-+]+)?)((?:!\s*[^~!?]+|\?)?)", item.replace(" ", ""))
            if not mm:
                raise Refuse("syntax", "site %r" % item)
            st = mm.group(2)[1:] if mm.group(2) else None
            ln = mm.group(3)
            link = "." if not ln else (None if ln == "?" else parse_link(ln[1:], True))
            sites[mm.group(1)] = [st, st, link, link, True]
        return name, sites, ed
    pos, n = 0, len(body)
    while pos < n:
        while pos < n and body[pos] in " ,\t":
            pos += 1
        if pos >= n:
            break
        mm = re.match(r"[A-Za-z0-9_\-+']+", body[pos:])
        if not mm:
            raise Refuse("syntax", "site in %r" % body)
        sn = mm.group(0); pos += len(sn)
        st_l = st_r = None; ln_l = ln_r = None
        while pos < n and body[pos] in "{[":
            close = "}" if body[pos] == "{" else "]"
            j = body.index(close, pos)
            inner = body[pos + 1:j].strip()
            if body[pos] == "{":
                if re.match(r"^[=<>+]|^-=", inner) or "=" in inner:
                    raise Refuse("counter", "counter on %s.%s" % (name, sn))
                if "/" in inner:
                    a, b = [x.strip() for x in inner.split("/", 1)]
                    st_l, st_r = (None if a == "#" else a), b
                else:
                    st_l = st_r = None if inner == "#" else inner
            else:
                if "/" in inner:
                    a, b = [x.strip() for x in inner.split("/", 1)]
                    ln_l, ln_r = parse_link(a, False), parse_link(b, False)
                    if ln_r == "_" or isinstance(ln_r, tuple):
                        raise Refuse("syntax", "edit to a wildcard link on %s.%s" % (name, sn))
                else:
                    ln_l = ln_r = parse_link(inner, False)
            pos = j + 1
        sites[sn] = [st_l, st_r, ln_l, ln_r, True]
    return name, sites, ed


def parse_side(s, k3):
    """A comma-separated agent list; '.' is an empty slot. -> list of (name, sites) or None."""
    s = s.strip()
    if s in ("", "."):
        return [None] if s == "." else []
    out = []
    for a in split_top(s, ","):
        if a in (".", "0", ""):
            out.append(None); continue
        nm, sites, ed = parse_agent(a, k3)
        if ed:
            raise Refuse("syntax", "agent edit inside arrow notation")
        out.append((nm, {k: (v[0], v[2]) for k, v in sites.items()}))
    return out


# ----------------------------------------------------------------------------- expressions
FUN = {"exp": "math.exp", "log": "math.log", "sin": "math.sin", "cos": "math.cos", "tan": "math.tan", "sqrt": "math.sqrt",
       "int": "math.floor", "pi": "math.pi", "inf": "math.inf", "max": "max", "min": "min"}


class Env:
    def __init__(self):
        self.vars, self.order = {}, []

    def value(self, expr, what):
        """A constant expression's value; Refuse('functional', ...) when it reads observables, time, events, tokens."""
        e = expr.strip()
        if "|" in e or re.search(r"\[(T|E|Tsim|Tmax|Emax|E\+|E-|true|false|not)\]", e):
            raise Refuse("functional", "%s reads observables / time: %s" % (what, e[:80]))
        if re.fullmatch(r"INF|\[inf\]", e):
            raise Refuse("INF rate", "%s is INF" % what)

        def var(m):
            nm = m.group(1)
            if nm not in self.vars:
                raise Refuse("syntax", "%s: unknown variable '%s'" % (what, nm))
            v = self.vars[nm]
            if isinstance(v, str):
                v = self.value(v, "variable '%s'" % nm)
                self.vars[nm] = v
            return "(%r)" % v
        py = re.sub(r"'([^']*)'", var, e)
        py = re.sub(r"(?<![\w.\[])([A-Za-z_]\w*)(?![\w(\]])", lambda m: var(m) if m.group(1) in self.vars else m.group(1), py)
        py = re.sub(r"\[(\w+)\]", lambda m: FUN.get(m.group(1), "__bad__"), py)
        py = py.replace("^", "**")
        py = re.sub(r"\bINF\b", "math.inf", py)
        if "__bad__" in py or re.search(r"[A-Za-z_]\w*", re.sub(r"math\.\w+|\bmax\b|\bmin\b|\d[eE][+-]?\d", "", py)):
            raise Refuse("syntax", "%s: expression %r" % (what, e[:80]))
        try:
            v = float(eval(py, {"__builtins__": {}, "math": math, "max": max, "min": min}))
        except Exception as ex:
            raise Refuse("syntax", "%s: %r (%s)" % (what, e[:80], ex))
        if math.isinf(v):
            raise Refuse("INF rate", "%s is infinite" % what)
        return v


# ----------------------------------------------------------------------------- the model
class Model:
    def __init__(self):
        self.sig = {}            # agent -> {site: [states]}
        self.sig_order = []
        self.env = Env()
        self.rules = []          # (label, lhs slots, rhs slots, k_bi expr, k_uni expr or None)
        self.inits = []          # (count expr, pattern text)
        self.obs = []            # (name, expr)
        self.dropped_mods, self.dropped_obs = [], []
        self.k3 = False
        self.tokens = []


def detect_k3(text):
    t = re.sub(r"'[^'\n]*'|\"[^\"\n]*\"", "''", strip_comments(text))       # labels and names may hold ~ or !
    body = "\n".join(l for l in t.split("\n") if not l.strip().startswith(("%var", "%def", "%mod")))
    return bool(re.search(r"\(\s*[^)]*[~!?][^)]*\)", body))


INIT_ADD = re.compile(r"%mod:\s*\[true\]\s*do\s*\$ADD\s+([^A-Za-z(]+?|'[^']*')\s*([A-Za-z_].*?)\s*;?\s*")
STATE_MODS = ("$ADD", "$DEL", "$UPDATE", "$APPLY", "$SPECIES_OFF")


def parse_model(texts):
    M = Model()
    full = "\n".join(texts)
    M.k3 = detect_k3(full)
    stmts = []
    for t in texts:
        stmts += statements(t)
    plot_n = 0
    for s in stmts:
        if s.startswith("%agent:"):
            body = s[len("%agent:"):].strip()
            nm, sites, _ = parse_agent_sig(body, M.k3)
            M.sig[nm] = sites; M.sig_order.append(nm)
        elif s.startswith("%var:"):
            m = re.match(r"%var:\s*'([^']*)'\s*(.*)$", s)
            if not m:
                raise Refuse("syntax", s[:80])
            M.env.vars[m.group(1)] = m.group(2).strip(); M.env.order.append(m.group(1))
        elif s.startswith("%token:"):
            M.tokens.append(s.split(":", 1)[1].strip())
        elif s.startswith("%init:"):
            body = s[len("%init:"):].strip()
            pm = None
            for mm in re.finditer(r"[A-Za-z_][A-Za-z0-9_\-']*\s*\(", body):
                pre = body[:mm.start()]
                if pre.count("'") % 2 == 0 and not pre.rstrip().endswith("]") and pre.strip():
                    pm = mm; break
            if pm is None:
                raise Refuse("token", "init of a token (or no agent pattern): %s" % s[:60])
            cnt, pat = body[:pm.start()].strip(), body[pm.start():].strip()
            while cnt.endswith("(") and pat.endswith(")"):                  # %init: 1 (A(x))
                cnt, pat = cnt[:-1].strip(), pat[:-1].strip()
            M.inits.append((cnt, pat))
        elif s.startswith("%obs:") or s.startswith("%plot:"):
            if s.startswith("%obs:"):
                m = re.match(r"%obs:\s*'([^']*)'\s*(.*)$", s)
                if not m:
                    raise Refuse("syntax", s[:80])
                M.obs.append((m.group(1), m.group(2).strip()))
                M.env.vars.setdefault(m.group(1), "|obs|")
            else:
                plot_n += 1
                M.obs.append(("plot%d" % plot_n, s[len("%plot:"):].strip()))
        elif s.startswith("%mod:"):
            m0 = INIT_ADD.fullmatch(s)
            if m0:                                                 # fires once, before the first event: an initial state
                M.inits.append((m0.group(1).strip(), m0.group(2).strip())); continue
            if any(x in s for x in STATE_MODS):
                raise Refuse("perturbation", "state-changing %%mod: %s" % s[:80])
            M.dropped_mods.append(s)
        elif s.startswith("%def:") or s.startswith("%"):
            continue
        else:
            parse_rule(M, s)
    if not M.sig:
        raise Refuse("syntax", "no %agent declarations")
    return M


def parse_agent_sig(body, k3):
    m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_\-']*)\s*\((.*)\)", body.strip(), re.S)
    if not m:
        raise Refuse("syntax", "%%agent %r" % body[:60])
    nm, inner = m.group(1), m.group(2)
    sites = {}
    if k3:
        for item in [x for x in split_top(inner, ",") if x]:
            parts = item.replace(" ", "").split("~")
            sites[parts[0]] = parts[1:]
        return nm, sites, None
    pos, n = 0, len(inner)
    while pos < n:
        while pos < n and inner[pos] in " ,\t":
            pos += 1
        if pos >= n:
            break
        mm = re.match(r"[A-Za-z0-9_\-+']+", inner[pos:])
        if not mm:
            raise Refuse("syntax", "%%agent site in %r" % inner)
        sn = mm.group(0); pos += len(sn)
        states = []
        while pos < n and inner[pos] in "{[":
            close = "}" if inner[pos] == "{" else "]"
            j = inner.index(close, pos)
            part = inner[pos + 1:j].strip()
            if inner[pos] == "{":
                if "=" in part:
                    raise Refuse("counter", "counter %s.%s" % (nm, sn))
                states = [x for x in re.split(r"[\s,]+", part) if x]
            pos = j + 1
        sites[sn] = states
    return nm, sites, None


def parse_rule(M, s):
    label = None
    m = re.match(r"'([^']*)'\s*(.*)$", s, re.S)
    if m:
        label, s = m.group(1), m.group(2)
    if "@" not in s:
        raise Refuse("syntax", "rule without rate: %s" % s[:80])
    body, rate = s.rsplit("@", 1) if s.count("@") == 1 else s.split("@", 1)
    tok = None
    if "|" in body:
        body, tok = body.split("|", 1)
        if tok.strip():
            raise Refuse("token", "rule %s changes tokens" % (label or body.strip()[:40]))
    rev = "<->" in body
    rates = split_top(rate.strip(), ",")
    if rev and len(rates) != 2:
        raise Refuse("syntax", "reversible rule %s needs two rates" % label)

    def rate_pair(r):
        r = r.strip()
        mm = re.fullmatch(r"(.*?)\s*[{(]\s*([^{}():]*?)\s*(?::\s*[^{}()]*)?\s*[})]\s*", r, re.S) if r.endswith(("}", ")")) and not r.startswith("(") else None
        if mm and mm.group(1).strip():
            return mm.group(1).strip(), mm.group(2).strip()
        return r, None
    if "->" in body:
        lhs_t, rhs_t = re.split(r"<->|->", body, maxsplit=1)
        L, R = parse_side(lhs_t, M.k3), parse_side(rhs_t, M.k3)
        n = max(len(L), len(R))
        L = L + [None] * (n - len(L)); R = R + [None] * (n - len(R))
        # alignment: Kappa 3 keeps the longest prefix of same-name agents, everything after it is deleted / created;
        # Kappa 4 aligns by position ('.' for an empty slot) and an agent replaced by another is deleted + created
        cut = n
        if M.k3:
            cut = next((i for i in range(n) if L[i] is None or R[i] is None or L[i][0] != R[i][0]), n)
        L2, R2, extra = [], [], []
        for i in range(n):
            if L[i] is not None and R[i] is not None and (i >= cut or L[i][0] != R[i][0]):
                L2.append(L[i]); R2.append(None); extra.append(R[i])
            elif i >= cut and L[i] is not None and R[i] is None:
                L2.append(L[i]); R2.append(None)
            elif i >= cut and R[i] is not None and L[i] is None:
                L2.append(None); R2.append(R[i])
            else:
                L2.append(L[i]); R2.append(R[i])
        L, R = L2 + [None] * len(extra), R2 + extra
        M.rules.append((label or "r%d" % (len(M.rules) + 1), L, R) + rate_pair(rates[0]))
        if rev:
            M.rules.append(((label or "r%d" % len(M.rules)) + "_op", list(R), list(L)) + rate_pair(rates[1]))
    else:
        if M.k3:
            raise Refuse("syntax", "rule without arrow in Kappa 3 syntax")
        L, R = [], []
        for a in split_top(body.strip(), ","):
            if not a:
                continue
            nm, sites, ed = parse_agent(a, False)
            l = (nm, {k: (v[0], v[2]) for k, v in sites.items()})
            r = (nm, {k: (v[1], v[3]) for k, v in sites.items()})
            L.append(None if ed == "+" else l); R.append(None if ed == "-" else r)
        M.rules.append((label or "r%d" % (len(M.rules) + 1), L, R) + rate_pair(rates[0]))


# ----------------------------------------------------------------------------- BNGL
def bname(s):
    return re.sub(r"[^A-Za-z0-9_]", "_", s)


def components(slots):
    """Connected components of a side: list of lists of slot indices (bonds by label; '_' / None do not connect)."""
    idx = [i for i, a in enumerate(slots) if a is not None]
    par = {i: i for i in idx}

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    where = {}
    for i in idx:
        for sn, (st, ln) in slots[i][1].items():
            if isinstance(ln, int):
                where.setdefault(ln, []).append(i)
    for lab, xs in where.items():
        if len(xs) != 2:
            raise Refuse("syntax", "bond %d appears %d times" % (lab, len(xs)))
        par[f(xs[0])] = f(xs[1])
    g = {}
    for i in idx:
        g.setdefault(f(i), []).append(i)
    return sorted(g.values(), key=min)


def closed(slots, comp, sig):
    """2: True when the pattern component `comp` (slot indices of one side) can only match a WHOLE complex: every agent
    in it writes every site of its signature, each free ('.') or bonded by a label (components() already put both ends
    of a label in one component). Such a component never shares a complex with anything else, so a variant that joins it
    with another component by '.' has no embedding in any mixture (exact to drop: it never fires; our engine only paid
    for it as rejected attempts)."""
    for i in comp:
        nm, sites = slots[i][0], slots[i][1]
        if set(sig.get(nm, {})) - set(sites):
            return False
        if any(not (ln == "." or isinstance(ln, int)) for st, ln in sites.values()):
            return False
    return True


KEEP_CLOSED = os.environ.get("KA2BNGL_KEEP_CLOSED") == "1"      # 2: v1 behaviour (every variant written), for the check


def expand_types(L, R, sig):
    """Bond types [s.B] -> an explicit partner agent; returns new (L, R)."""
    L, R = list(L), list(R)
    used = set()
    for side in (L, R):
        for a in side:
            if a:
                used |= {ln for st, ln in a[1].values() if isinstance(ln, int)}
    nxt = max(used | {0}) + 1
    for i in range(len(L)):
        if L[i] is None:
            continue
        for sn, (st, ln) in list(L[i][1].items()):
            if isinstance(ln, tuple):
                ps, pa = ln[1], ln[2]
                rl = R[i][1].get(sn, (None, None))[1] if R[i] else None
                b = nxt; nxt += 1
                L[i] = (L[i][0], dict(L[i][1])); L[i][1][sn] = (st, b)
                L.append((pa, {ps: (None, b)}))
                if R[i] is not None and rl == ln:
                    R[i] = (R[i][0], dict(R[i][1])); R[i][1][sn] = (R[i][1][sn][0], b)
                    R.append((pa, {ps: (None, b)}))
                elif R[i] is not None and rl == ".":
                    R.append((pa, {ps: (None, ".")}))
                elif R[i] is None:
                    R.append((pa, {ps: (None, ".")}))
                else:
                    raise Refuse("syntax", "bond type %s.%s changed to %r" % (L[i][0], sn, rl))
    for i in range(len(R)):
        if R[i] is not None and any(isinstance(ln, tuple) for st, ln in R[i][1].values()):
            raise Refuse("syntax", "bond type on the right-hand side only")
    return L, R


def mol_str(a, k3, sig, seed=False):
    nm, sites = a
    if nm not in sig:
        raise Refuse("syntax", "agent %s not declared" % nm)
    parts = []
    order = list(sig[nm]) if seed else [s for s in sig[nm] if s in sites] + [s for s in sites if s not in sig[nm]]
    for sn in order:
        if sn not in sig[nm]:
            raise Refuse("syntax", "site %s.%s not declared" % (nm, sn))
        st, ln = sites.get(sn, (None, "."))
        if seed:
            if st is None and sig[nm][sn]:
                st = sig[nm][sn][0]
            if ln is None:
                ln = "."
        p = bname(sn)
        if st is not None:
            p += "~" + bname(st)
        if ln == ".":
            pass
        elif ln is None:
            if st is None:
                continue
            p += "!?"
        elif ln == "_":
            p += "!+"
        elif isinstance(ln, int):
            p += "!%d" % ln
        else:
            raise Refuse("syntax", "link %r in BNGL" % (ln,))
        parts.append(p)
    return "%s(%s)" % (bname(nm), ",".join(parts))


def side_str(slots, groups, sig, k3, full=()):
    """full: slots of created agents, written with every site (free unless bound) and default states, as KaSim
    creates them and as BioNetGen requires of a created molecule."""
    return " + ".join(".".join(mol_str(slots[i], k3, sig, seed=(i in full)) for i in g) for g in groups) if groups else "0"


def k3_free(slots, k3):
    """Kappa 3: a site written without a link is free (already '.'); nothing to do. Kappa 4: None stays don't care."""
    return slots


def automorphisms(L, R):
    """Number of slot permutations mapping each agent to one of the same name, preserving both sides up to bond labels."""
    n = len(L)

    def local(side, i):                       # the agent with bond labels replaced by "bound"
        a = side[i]
        if a is None:
            return None
        return (a[0], tuple(sorted((sn, st, "b" if isinstance(ln, int) else ln) for sn, (st, ln) in a[1].items())))

    def partners(side):                       # (slot, site) -> (slot, site) across each bond
        ends, out = {}, {}
        for i, a in enumerate(side):
            if a is None:
                continue
            for sn, (st, ln) in a[1].items():
                if isinstance(ln, int):
                    ends.setdefault(ln, []).append((i, sn))
        for e in ends.values():
            if len(e) == 2:
                out[e[0]] = e[1]; out[e[1]] = e[0]
        return out
    sig_ = [(local(L, i), local(R, i)) for i in range(n)]
    PL, PR = partners(L), partners(R)
    perm, used, count = [None] * n, [False] * n, [0]

    def consistent(i):
        j = perm[i]
        for P in (PL, PR):
            for (a, sa), (b, sb) in P.items():
                if a == i and perm[b] is not None:
                    if P.get((j, sa)) != (perm[b], sb):
                        return False
        return True

    def bt(i):
        if count[0] > MAX_AUT_PERMS:
            raise Refuse("size", "more than %d rule automorphisms" % MAX_AUT_PERMS)
        if i == n:
            count[0] += 1; return
        for j in range(n):
            if not used[j] and sig_[j] == sig_[i]:
                perm[i] = j; used[j] = True
                if consistent(i):
                    bt(i + 1)
                perm[i] = None; used[j] = False
    bt(0)
    return count[0]


def centre_sites(L, R):
    """Slots whose agent changes (created, deleted, a site's state or link differs)."""
    c = set()
    for i, (l, r) in enumerate(zip(L, R)):
        if l is None or r is None:
            c.add(i); continue
        for sn in set(l[1]) | set(r[1]):
            if l[1].get(sn) != r[1].get(sn):
                c.add(i)
    for i, (l, r) in enumerate(zip(L, R)):       # partners of changed bonds are in the centre too
        if l is None or r is None:
            continue
        for sn in l[1]:
            if l[1].get(sn) != r[1].get(sn):
                for side in (L, R):
                    ln = side[i][1].get(sn, (None, None))[1] if side[i] else None
                    if isinstance(ln, int):
                        for j, a in enumerate(side):
                            if a and j != i and any(x[1] == ln for x in a[1].values()):
                                c.add(j)
    return c


def order_ok(L, R, gl, gr):
    """BioNetGen maps product molecules to reactant molecules of the same type in order: same-type agents must be
    listed in the same relative order on both sides."""
    ol = [i for g in gl for i in g]
    orr = [i for g in gr for i in g]
    for nm in set(a[0] for a in L + R if a):
        a = [i for i in ol if L[i][0] == nm and R[i] is not None]
        b = [i for i in orr if R[i][0] == nm and L[i] is not None]
        if a != b:
            return False
    return True


def translate(texts, outdir=None, name="m"):
    """-> record dict: 'bngl' (path) and 'kasim' (the KaSim copy) or 'refused' + 'class'."""
    rec = {"version": VERSION}
    try:
        M = parse_model(texts)
        rec["syntax"] = 3 if M.k3 else 4
        sig = {nm: dict(s) for nm, s in M.sig.items()}
        lines_mt = ["begin molecule types"]
        for nm in M.sig_order:
            lines_mt.append("  %s(%s)" % (bname(nm), ",".join(bname(s) + "".join("~" + bname(x) for x in st) for s, st in sig[nm].items())))
        lines_mt.append("end molecule types")
        # seeds
        seeds = {}
        for cnt_e, pat in M.inits:
            v = M.env.value(cnt_e if not cnt_e.startswith("'") else cnt_e, "init count")
            if abs(v - round(v)) > 1e-9:
                raise Refuse("non-integer seed", "%s %s" % (v, pat[:40]))
            v = int(round(v))
            slots = []
            for a in split_top(pat, ","):
                nm, sites, ed = parse_agent(a, M.k3)
                slots.append((nm, {k: (x[0], x[2]) for k, x in sites.items()}))
            for sl in slots:
                for sn, (st, ln) in sl[1].items():
                    if ln == "_" or isinstance(ln, tuple):
                        raise Refuse("syntax", "seed with a wildcard bond")
            for g in components(slots):
                s = ".".join(mol_str(slots[i], M.k3, sig, seed=True) for i in g)
                seeds[s] = seeds.get(s, 0) + v
        rec["seed_molecules"] = sum(v * (s.count("(")) for s, v in seeds.items())
        # rules
        out_rules, n_var = [], 0
        stats = {"kappa_rules": len(M.rules), "bngl_rules": 0, "split_lhs": 0, "split_rhs": 0, "aut_gt1": 0, "uni_zero_dropped": 0, "deletions": 0}
        for lab, L0, R0, kb_e, ku_e in M.rules:
            L, R = expand_types(copy.deepcopy(L0), copy.deepcopy(R0), sig)
            if all(a is None for a in L) and all(a is None for a in R):
                continue
            if all((l is None and r is None) or (l is not None and r is not None and l == r) for l, r in zip(L, R)):
                continue                                          # a rule that changes nothing
            for i, (l, r) in enumerate(zip(L, R)):
                if l and r and l[0] != r[0]:
                    raise Refuse("syntax", "rule %s: agent %s becomes %s" % (lab, l[0], r[0]))
                if l and r:
                    for sn in r[1]:
                        if sn not in l[1]:
                            l[1][sn] = (None, None)
                    for sn, (st, ln) in l[1].items():
                        rs = r[1].get(sn, (st, ln))
                        if ln == "_" and rs[1] != "_":
                            raise Refuse("wildcard unbinding", "rule %s unbinds %s.%s bound to anything" % (lab, l[0], sn))
                        if sn not in r[1]:
                            r[1][sn] = (st, ln)
            kb = M.env.value(kb_e, "rate of %s" % lab)
            ku = M.env.value(ku_e, "unimolecular rate of %s" % lab) if ku_e is not None else kb
            cl = components(L); cr = components(R)
            if len(cl) > 2:
                raise Refuse("3+ components", "rule %s: %d reactant components" % (lab, len(cl)))
            dele = any(l is not None and r is None for l, r in zip(L, R))
            if dele:
                stats["deletions"] += 1
                if len(cr) > 1:
                    raise Refuse("deletion", "rule %s deletes an agent and has %d product components" % (lab, len(cr)))
            aut = automorphisms(L, R)
            if aut > 1:
                stats["aut_gt1"] += 1
            cen = centre_sites(L, R)
            lvars = [(cl, kb)] if len(cl) < 2 else [([cl[0], cl[1]], kb), ([sorted(cl[0] + cl[1])], ku)]
            if len(cl) == 2:
                stats["split_lhs"] += 1
                if ku == 0:
                    stats["uni_zero_dropped"] += 1
                elif any(not (set(g) & cen) for g in cl):
                    raise Refuse("pure context", "rule %s: a component with no changed site, in one complex" % lab)
            if len(cl) == 2 and any(not (set(g) & cen) for g in cl) and kb != 0:
                raise Refuse("pure context", "rule %s: a reactant component with no changed site" % lab)
            # product molecularity: BioNetGen (and our engine) apply a rule only when the products form as many complexes
            # as it has product patterns, and check nothing else about the grouping; so one variant per count g = 1..m
            # (the first g-1 components alone, the rest joined by '.') covers every outcome exactly once.
            m_ = len(cr)
            rvars = [cr] if m_ < 2 or dele else [[sorted(c) for c in cr[:g - 1]] + [sorted(i for c in cr[g - 1:] for i in c)]
                                                   for g in range(m_, 0, -1)]
            if m_ >= 2 and not dele:
                stats["split_rhs"] += 1
            # 2: a variant joining a closed component (closed()) with another by '.' never fires: not written
            dead_l = set() if KEEP_CLOSED or len(cl) < 2 or not any(closed(L, g, sig) for g in cl) else {1}
            dead_r = set() if KEEP_CLOSED else {ri for ri, gr in enumerate(rvars)
                                                if len(gr) < m_ and any(closed(R, c, sig) for c in cr[len(gr) - 1:])}
            stats["closed_dropped"] = stats.get("closed_dropped", 0)
            for li, (gl, k) in enumerate(lvars):
                if k == 0:
                    continue
                for ri, gr in enumerate(rvars):
                    if li in dead_l or ri in dead_r:
                        stats["closed_dropped"] += 1
                        continue
                    if not order_ok(L, R, gl, gr):
                        raise Refuse("molecule order", "rule %s: same-type agents in a different order on the two sides" % lab)
                    n_var += 1
                    rl = "%s_%d%d" % (bname(lab)[:40], li, ri)
                    txt = "  %s: %s -> %s %r%s" % ("r%d_%s" % (n_var, rl), side_str(L, gl, sig, M.k3), side_str(R, gr, sig, M.k3, full={i for i in range(len(L)) if L[i] is None}),
                                                    k * aut, " DeleteMolecules" if dele else "")
                    out_rules.append(txt)
        stats["bngl_rules"] = len(out_rules)
        # observables
        obs_lines, obs_names = [], []
        for nm, e in M.obs:
            terms = [x.strip() for x in e.split("+")] if "|" in e else []
            pats = []
            ok = bool(terms)
            for t in terms:
                mm = re.fullmatch(r"\|(.*)\|", t, re.S)
                if not mm:
                    ok = False; break
                inner = mm.group(1).strip()
                try:
                    slots = [ (a[0], {k: (x[0], x[2]) for k, x in a[1].items()}) for a in (parse_agent(z, M.k3)[:2] for z in split_top(inner, ","))]
                except Refuse:
                    ok = False; break
                L, _ = expand_types(slots, [None] * len(slots), sig) if any(isinstance(ln, tuple) for a in slots for st, ln in a[1].values()) else (slots, None)
                g = components(L)
                if len(g) != 1:
                    ok = False; break
                pats.append(".".join(mol_str(L[i], M.k3, sig) for i in g[0]))
            if not ok:
                M.dropped_obs.append(nm); continue
            bn = "o_" + bname(nm)
            obs_lines.append("  Molecules %s %s" % (bn, " ".join(pats)))
            obs_names.append((nm, bn, e))
        if not obs_names:
            for nm in M.sig_order:
                for sn, sts in sig[nm].items():
                    for x in (sts or [None]):
                        if len(obs_names) >= 60:
                            break
                        if x is None:
                            ke = "|%s(%s)|" % (nm, sn) if M.k3 else "|%s(%s[.])|" % (nm, sn)
                            bp = "%s(%s)" % (bname(nm), bname(sn))
                            bn = "a_%s_%s_free" % (bname(nm), bname(sn))
                        else:
                            ke = "|%s(%s~%s?)|" % (nm, sn, x) if M.k3 else "|%s(%s{%s})|" % (nm, sn, x)
                            bp = "%s(%s~%s!?)" % (bname(nm), bname(sn), bname(x))
                            bn = "a_%s_%s_%s" % (bname(nm), bname(sn), bname(x))
                        obs_lines.append("  Molecules %s %s" % (bn, bp))
                        obs_names.append((bn, bn, ke))
            rec["auto_observables"] = len(obs_names)
        if not obs_names:
            raise Refuse("no observable", "no observable is a sum of single-component patterns")
        rec.update(stats)
        rec["observables"] = [b for _, b, _ in obs_names]
        rec["dropped_observables"] = M.dropped_obs
        rec["dropped_mods"] = len(M.dropped_mods)
        bngl = ["begin model", "\n".join(lines_mt), "begin seed species"] + ["  %s %d" % (s, v) for s, v in seeds.items()] + \
               ["end seed species", "begin observables"] + obs_lines + ["end observables", "begin reaction rules"] + out_rules + \
               ["end reaction rules", "end model", "", "writeXML()"]
        bngl_text = "# %s\n%s\n" % (VERSION, "\n".join(bngl))
        # KaSim's copy: the same text, dropped %mod and %obs/%plot removed, the checked observables under our names
        ka = []
        for t in texts:
            tt = strip_comments(t)
            tt = re.sub(r"(?m)^\s*%mod:.*$", lambda m: m.group(0) if INIT_ADD.fullmatch(m.group(0).strip()) else "", tt)
            ka.append(tt)
        for nm, bn, e in obs_names:
            ka.append("%%obs: '%s' %s" % (bn, e))
        ka_text = "\n".join(ka) + "\n"
        rec["kasim_extra"] = ["-syntax", "3"] if M.k3 else []
        if outdir:
            os.makedirs(outdir, exist_ok=True)
            p = os.path.join(outdir, name + ".bngl"); open(p, "w").write(bngl_text); rec["bngl"] = p
            p = os.path.join(outdir, name + "_kasim.ka"); open(p, "w").write(ka_text); rec["kasim"] = p
        else:
            rec["bngl_text"], rec["kasim_text"] = bngl_text, ka_text
    except Refuse as r:
        rec["refused"], rec["class"] = r.why, r.cls
    return rec


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(2)
    *ins, out = sys.argv[1:]
    r = translate([open(f, encoding="utf-8", errors="replace").read() for f in ins], out)
    print(json.dumps({k: v for k, v in r.items() if not k.endswith("_text")}, indent=1))
