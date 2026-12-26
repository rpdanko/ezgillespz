"""
ka_translate.py - a BioNetGen model (BNG-XML, the file every other comparison here starts from) as a Kappa
model KaSim runs, with every step that can change the law either made exact or refused with its reason.

The route, per model:
  1. integer seeds: nf_corpus_check.integer_seeds (seed amounts rounded to the nearest integer, as our
     engine and BioNetGen's SSA do; the copy both tools are given);
  2. Species observables -> Molecules observables in that copy (Kappa has only embedding counts; TRuML would otherwise
     print a Species observable as a Molecules one on the Kappa side only, so the two tools would report different
     quantities). Both tools then report the same observable; nothing about the dynamics changes;
  3. XML -> BNGL with molecule types (bng_referee.to_bngl, actions dropped, an observable's patterns
     separated by spaces, which is what TRuML's reader splits on);
  4. TRuML (lanl/TRuML 32906bf, ported to Python 3 here: truml_py3/, BSD-3, its LICENSE.md) run in WSL
     (~/venvs/kappa: pyparsing 3.3.3, networkx 3.7, deepdiff 9.2.1) -> .ka;
  5. post-fixes on the .ka, each one counted in the returned record:
     - `{0}` on every rule whose left-hand side has two connected components: BioNetGen's `A + B` binds two
       *separate* complexes only (our engine and NFsim -bscb do the same); Kappa's `@ k` alone would also close a
       ring inside one complex. Kappa's `@ k_bi {k_uni}` with k_uni 0 is BioNetGen's meaning.
  Refused (reason returned, no .ka): three or more reactant patterns, a reactant pattern with disconnected molecules
  (BioNetGen's `A.B` in one pattern), local functions, TotalRate, include/exclude patterns, compartments, TRuML errors.

Rate conventions (symmetry factors) are TRuML's; whether they match KaSim's is measured, not assumed:
the per-model law check in kappa_bench.py.

  python ka_translate.py model.xml outdir        (writes outdir/<name>.bngl, outdir/<name>.ka, prints the record)
"""
import json, math, os, re, subprocess, sys, time
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
TRUML_DIR = os.path.join(HERE, "truml_py3")
WSL_PY = os.environ.get("KAPPA_WSL_PY", "~/venvs/kappa/bin/python")
VERSION = "ka_translate 5 (27 Nov 2026): observables on repeated sites written exactly (sum over copy assignments; TRuML over-counted from 3 copies); 4 (24 Nov 2026): function names lose TRuML's (), created-agent dots not counted as components; 3: states starting with a digit renamed ~0 -> ~s0, names starting with _ renamed u_; 2: rate x 1/|Aut(rule)| (BioNetGen symmetry factor; TRuML missed unimolecular ones), bonds renumbered per side; 1: integer seeds, Species->Molecules observables, TRuML 32906bf (py3 port), {0} on two-component LHS"
NS = {"s": "http://www.sbml.org/sbml/level3"}


def _bench_suite():
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import bng_referee as br
    import nf_corpus_check as nc
    return br, nc


def wsl_path(p):
    p = os.path.abspath(p).replace("\\", "/")
    m = re.match(r"([A-Za-z]):/(.*)", p)
    return "/mnt/%s/%s" % (m.group(1).lower(), m.group(2)) if m else p


def split_top(s):
    """Split a pattern list at commas outside parentheses."""
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur); cur = ""
        else:
            cur += ch
    out.append(cur)
    return [x for x in out if x]


def species_to_molecules(xml_path):
    """Rewrite Species observables as Molecules in place; returns their names."""
    t = open(xml_path, encoding="utf-8").read()
    names = re.findall(r'<Observable id="[^"]*" name="([^"]*)" type="Species"', t)
    t = re.sub(r'(<Observable id="[^"]*" name="[^"]*" type=")Species(")', r"\1Molecules\2", t)
    open(xml_path, "w", encoding="utf-8").write(t)
    return names


def refusals(xml_path):
    """What this route will not translate exactly (empty list = go)."""
    root = ET.parse(xml_path).getroot()
    why = []
    if root.findall(".//s:ListOfCompartments/s:Compartment", NS):
        why.append("compartments")
    for f in root.findall(".//s:ListOfFunctions/s:Function", NS):
        if f.findall(".//s:Argument", NS):
            why.append("local function %s" % f.get("id"))
    for r in root.findall(".//s:ListOfReactionRules/s:ReactionRule", NS):
        rp = r.findall(".//s:ReactantPattern", NS)
        if len(rp) > 2:
            why.append("rule %s: %d reactant patterns" % (r.get("name"), len(rp)))
        for p in rp:
            mols = p.findall("./s:ListOfMolecules/s:Molecule", NS)
            if len(mols) > 1:
                bonds = p.findall("./s:ListOfBonds/s:Bond", NS)
                adj = {m.get("id"): set() for m in mols}
                for b in bonds:
                    a, c = b.get("site1").rsplit("_C", 1)[0], b.get("site2").rsplit("_C", 1)[0]
                    if a in adj and c in adj:
                        adj[a].add(c); adj[c].add(a)
                seen, stack = set(), [mols[0].get("id")]
                while stack:
                    x = stack.pop()
                    if x not in seen:
                        seen.add(x); stack += list(adj[x])
                if len(seen) < len(mols):
                    why.append("rule %s: a reactant pattern with disconnected molecules" % r.get("name"))
        rl = r.find(".//s:RateLaw", NS)
        if rl is not None and rl.get("totalrate") == "1":
            why.append("rule %s: TotalRate" % r.get("name"))
    return sorted(set(why))


def to_bngl(xml_path):
    br, _ = _bench_suite()
    t = br.to_bngl(xml_path, 1.0, 0, 1).split("end model")[0] + "end model\n"
    out, inobs = [], False
    for line in t.splitlines():
        if line.startswith("begin observables"):
            inobs = True
        elif line.startswith("end observables"):
            inobs = False
        elif inobs and line.strip():
            typ, name, pats = line.split(None, 2)
            line = "  %s %s %s" % (typ, name, " ".join(split_top(pats)))
        elif "->" in line and ":" in line and not inobs:
            line = renumber_rule(line)
        out.append(line)
    return "\n".join(out) + "\n"


def _renumber_side(side):
    """Bond numbers unique across the ' + '-separated patterns of one rule side (TRuML joins the patterns of a side
    into one Kappa mixture without renumbering, so `A(x!1).B(y!1) + C(z!1).D(w!1)` would read as one bond used 4x)."""
    pats, out, nxt = side.split(" + "), [], 1
    for p in pats:
        m = {}
        for b in re.findall(r"!(\d+)", p):
            if b not in m:
                m[b] = str(nxt); nxt += 1
        out.append(re.sub(r"!(\d+)", lambda g: "!" + m[g.group(1)], p))
    return " + ".join(out)


def renumber_rule(line):
    head, body = line.split(":", 1)
    lhs, rest = body.split("->", 1)
    rhs, rate = rest.strip().split(" ", 1) if " + " not in rest else (None, None)
    if rhs is None:                        # products contain ' + ': split off the rate after the last pattern
        toks = rest.strip().split(" ")
        i = max(k for k, t in enumerate(toks) if "(" in t or t == "0")
        rhs, rate = " ".join(toks[:i + 1]), " ".join(toks[i + 1:])
    return "%s: %s -> %s %s" % (head, _renumber_side(lhs.strip()), _renumber_side(rhs.strip()), rate)


def lhs_components(lhs):
    """Connected components of a Kappa left-hand side (agents joined by numbered links)."""
    agents = [a for a in split_top(lhs.strip()) if a.strip() != "."]          # "." = an agent created by the rule
    parent = list(range(len(agents)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    first = {}
    for i, a in enumerate(agents):
        for link in re.findall(r"\[(\d+)\]", a):
            if link in first:
                parent[find(i)] = find(first[link])
            else:
                first[link] = i
    return len({find(i) for i in range(len(agents))})


def _agent(a):
    """'egfr(l[_],r[1],Y{pY}[.])' -> ('egfr', {site: (state, link)})."""
    a = a.strip()
    if a == ".":
        return (".", {})
    m = re.match(r"([A-Za-z_][\w+-]*)\((.*)\)$", a)
    if not m:
        raise ValueError("agent not parsed: " + a)
    sites = {}
    for s in [x for x in re.split(r"\s*,\s*|\s+", m.group(2).strip()) if x]:
        mm = re.match(r"([\w+-]+)(\{[^}]*\})?(\[[^\]]*\])?(\{[^}]*\})?$", s)
        if not mm:
            raise ValueError("site not parsed: " + s)
        sites[mm.group(1)] = ((mm.group(2) or mm.group(4) or ""), (mm.group(3) or ""))
    return (m.group(1), sites)


def rule_automorphisms(lhs, rhs):
    """Permutations of agent positions that map the rule to itself (names, states, link kinds and bonds on both
    sides). BioNetGen divides a rule's propensity by this number (its symmetry factor); KaSim counts every embedding
    (probe 24 Nov: 2A -> 0 fires at c x (x - 1)), so the Kappa rate carries 1 / |Aut|."""
    import itertools
    L, Rr = [_agent(a) for a in split_top(lhs)], [_agent(a) for a in split_top(rhs)]
    if len(L) != len(Rr):
        raise ValueError("left and right sides not aligned (%d vs %d agents)" % (len(L), len(Rr)))
    n = len(L)

    def bonds(side):
        ends = {}
        for i, (_, ss) in enumerate(side):
            for s, (_, lk) in ss.items():
                m = re.match(r"\[(\d+)\]$", lk)
                if m:
                    ends.setdefault(m.group(1), []).append((i, s))
        return {frozenset(v) for v in ends.values()}
    BL, BR = bonds(L), bonds(Rr)

    def kind(lk):
        return "#n" if re.match(r"\[\d+\]$", lk) else lk

    def sig(i):
        return (L[i][0], Rr[i][0], tuple(sorted((s, st, kind(lk)) for s, (st, lk) in L[i][1].items())),
                tuple(sorted((s, st, kind(lk)) for s, (st, lk) in Rr[i][1].items())))
    sigs = [sig(i) for i in range(n)]
    groups = {}
    for i, s in enumerate(sigs):
        groups.setdefault(s, []).append(i)
    if math.prod(math.factorial(len(g)) for g in groups.values()) > 50000:
        raise ValueError("rule too symmetric to enumerate")
    count = 0
    gl = list(groups.values())
    for perms in itertools.product(*[itertools.permutations(g) for g in gl]):
        pi = {}
        for g, p in zip(gl, perms):
            pi.update(dict(zip(g, p)))
        mp = lambda B: {frozenset((pi[i], s) for i, s in b) for b in B}
        if mp(BL) == BL and mp(BR) == BR:
            count += 1
    return count


RATE = re.compile(r"^(?P<base>.*?)(?:\s*\*\s*(?P<f>[0-9.]+(?:[eE][-+]?\d+)?))?\s*$")


def symmetry_fix(lhs, rhs, rate):
    """(new rate expression, |Aut|, TRuML's factor) - the rate as base x 1/|Aut|."""
    a = rule_automorphisms(lhs, rhs)
    m = RATE.match(rate.strip())
    base, f = m.group("base").strip(), float(m.group("f")) if m.group("f") else 1.0
    if a == 1:
        return base, a, f
    return "(%s) / %d" % (base, a), a, f


RULE = re.compile(r"^(?P<label>'[^']*'\s*)?(?P<lhs>.*?)\s*(?P<arrow><->|->)\s*(?P<rhs>.*?)\s*@\s*(?P<rate>.*)$")


def postfix(ka_text):
    """{0} on two-component left-hand sides, rate x 1/|Aut|, function names without (). Returns (text, counts)."""
    ka_text = re.sub(r"'(\w+)\(\)'", r"'\1'", ka_text)        # TRuML keeps a BNGL function's () in its Kappa name
    out, n_bi, n_rules, sym = [], 0, 0, []
    for line in ka_text.splitlines():
        s = line.strip()
        m = RULE.match(s) if s and not s.startswith("%") and not s.startswith("#") and "@" in s else None
        if m:
            n_rules += 1
            if m.group("arrow") == "<->":
                raise ValueError("reversible Kappa rule from TRuML (not handled): " + s)
            if "{" in m.group("rate"):
                raise ValueError("rule already carries a unimolecular rate: " + s)
            rate, a, f = symmetry_fix(m.group("lhs"), m.group("rhs"), m.group("rate"))
            if a != 1 or f != 1.0:
                sym.append({"rule": n_rules, "aut": a, "truml_factor": f})
            nc = lhs_components(m.group("lhs"))
            if nc > 2:
                raise ValueError("Kappa rule with more than two components: " + s)
            line = "%s%s %s %s @ %s%s" % (m.group("label") or "", m.group("lhs"), m.group("arrow"), m.group("rhs"), rate,
                                          " {0}" if nc == 2 else "")
            n_bi += nc == 2
        out.append(line)
    return "\n".join(out) + "\n", {"rules": n_rules, "bimolecular_{0}": n_bi, "symmetric_rules": sym,
                                   "symmetry_changed_from_truml": sum(1 for x in sym if abs(x["truml_factor"] - 1.0 / x["aut"]) > 1e-12)}


def bngl_pattern(p):
    """'Rec(a!1,g~pY!?).Lig(l!1,l)' -> [(molecule, [(site, state, bond), ...]), ...]; state '' = not given (or ~?),
    bond '' = free (BNGL: a site named without '!'), '+' = bound, '?' = either, else the bond number."""
    mols = []
    for m in [x for x in p.strip().split(".") if x]:
        mm = re.match(r"([A-Za-z_]\w*)(?:\((.*)\))?$", m.strip())
        if not mm:
            raise ValueError("BNGL molecule not parsed: " + m)
        sites = []
        for s in [x for x in (mm.group(2) or "").split(",") if x.strip()]:
            ms = re.match(r"(\w+)(?:~(\w+|\?))?(?:!(\+|\?|\d+))?$", s.strip())
            if not ms:
                raise ValueError("BNGL site not parsed: " + s)
            sites.append((ms.group(1), "" if ms.group(2) in (None, "?") else ms.group(2), ms.group(3) or ""))
        mols.append((mm.group(1), sites))
    return mols


def repeated_sites(bngl):
    """{molecule: {site: copies}} for the sites a BNGL molecule type lists more than once."""
    mt = re.search(r"begin molecule types(.*?)end molecule types", bngl, re.S)
    reps = {}
    for line in (mt.group(1) if mt else "").splitlines():
        m = re.match(r"\s*(\w+)\((.*)\)\s*$", line)
        if m:
            sites = [x.split("~")[0].strip() for x in m.group(2).split(",") if x.strip()]
            r = {x: sites.count(x) for x in sites if sites.count(x) > 1}
            if r:
                reps[m.group(1)] = r
    return reps


def observables_fix(bngl, ka_text):
    """Observables on molecules with repeated sites, written exactly (ka_translate 5).
    TRuML expands such a pattern into full assignments of every copy with its own weight, and the weight is wrong from
    3 copies up (ft_tlbr: L(r!+) on L(r,r,r) -> 2/2/6 for 1/2/3 bound sites; BioNetGen counts 1/2/3). A BioNetGen
    Molecules count is the number of embeddings: a map of the pattern's molecules to the mixture's, and of each
    molecule's site mentions to distinct sites of the same name. Fixing which copy each repeated-site mention takes
    (sigma) leaves a Kappa pattern P_sigma with named copies, and the embeddings split exactly by sigma, so
    count = sum over sigma of |P_sigma| (KaSim's |P| counts embeddings). Every observable that mentions a repeated site
    is rewritten that way (2 copies too, where TRuML happened to be right); the others keep TRuML's line.
    Returns (text, [observable names rewritten])."""
    import itertools
    reps = repeated_sites(bngl)
    if not reps:
        return ka_text, []
    agents = {m.group(1): [x.strip() for x in split_top(re.sub(r"{[^}]*}", "", m.group(2)))]
              for m in re.finditer(r"^%agent:\s*(\w+)\((.*)\)\s*$", ka_text, re.M)}
    copies = {}
    for mol, r in reps.items():
        for s, c in r.items():
            cs = ["%s%d" % (s, i) for i in range(c)]
            if not all(x in agents.get(mol, []) for x in cs):
                raise ValueError("repeated site %s.%s: Kappa agent has no copies %s" % (mol, s, ",".join(cs)))
            copies[(mol, s)] = cs
    obs = re.search(r"begin observables(.*?)end observables", bngl, re.S)
    done = []
    for line in (obs.group(1) if obs else "").splitlines():
        if not line.strip():
            continue
        typ, name, pats = line.split(None, 2)
        pats = [bngl_pattern(p) for p in pats.split()]
        if not any((mol, s) in copies for P in pats for mol, ss in P for s, _, _ in ss):
            continue
        if typ != "Molecules":
            raise ValueError("observable %s (%s) on a repeated site: not handled" % (name, typ))
        terms = {}
        for P in pats:
            choices = []                       # per (molecule position, repeated site): injective copy tuples
            for i, (mol, ss) in enumerate(P):
                for s in sorted({s for s, _, _ in ss if (mol, s) in copies}):
                    k = sum(1 for x, _, _ in ss if x == s)
                    choices.append((i, s, list(itertools.permutations(copies[(mol, s)], k))))
            for pick in itertools.product(*[c for _, _, c in choices]):
                take = {(i, s): list(t) for (i, s, _), t in zip(choices, pick)}
                ag = []
                for i, (mol, ss) in enumerate(P):
                    out = []
                    for s, st, b in ss:
                        nm = take[(i, s)].pop(0) if (i, s) in take else s
                        out.append("%s%s[%s]" % (nm, "{%s}" % st if st else "", {"": ".", "+": "_", "?": "#"}.get(b, b)))
                    ag.append("%s(%s)" % (mol, ",".join(out)))
                key = "|%s|" % ",".join(ag)
                terms[key] = terms.get(key, 0) + 1
        expr = "+".join(("%d*" % c if c > 1 else "") + k for k, c in terms.items()) or "0"
        ka_text, n = re.subn(r"^%%obs:\s*'%s'\s.*$" % re.escape(name), lambda _: "%%obs: '%s' %s" % (name, expr),
                             ka_text, flags=re.M)
        if n != 1:
            raise ValueError("observable %s: %d %%obs lines in TRuML's output" % (name, n))
        done.append(name)
    return ka_text, done


def translate(xml_in, outdir, name=None):
    """Returns a record dict; record['ka'] is the .ka path when the model translated, else record['refused']."""
    _, nc = _bench_suite()
    name = name or os.path.splitext(os.path.basename(xml_in))[0]
    os.makedirs(outdir, exist_ok=True)
    xml, n_round = nc.integer_seeds(xml_in, outdir)
    rec = {"name": name, "xml": xml, "seeds_rounded": n_round, "translator": VERSION}
    rec["species_obs_as_molecules"] = species_to_molecules(xml)
    why = refusals(xml)
    if why:
        rec["refused"] = "; ".join(why[:4]) + (" (+%d more)" % (len(why) - 4) if len(why) > 4 else "")
        return rec
    try:
        bngl = to_bngl(xml)
    except ValueError as e:
        rec["refused"] = "to BNGL: %s" % e
        return rec
    # Kappa forbids internal states that start with a digit (TCR: ~0, ~1): rename every one uniformly (~0 -> ~s0) -
    # a relabelling, the law is unchanged; observables keep their names
    bngl, n_st = re.subn(r"~(\d\w*)", r"~s\1", bngl)
    rec["states_renamed"] = n_st
    # TRuML's reader rejects names that start with '_' (BioNetGen's own _rateLaw1 parameters, _R13 rule labels):
    # rename those parameter / function names and labels u_<name> wherever they occur as whole words
    under = set(re.findall(r"^\s+(_\w+)\s", bngl.split("end parameters")[0], re.M))
    under |= set(re.findall(r"^\s+(_\w+)\s*\(\)\s*=", bngl, re.M)) | set(re.findall(r"^\s+(_\w+):", bngl, re.M))
    for u in sorted(under, key=len, reverse=True):
        bngl = re.sub(r"(?<![\w~!])%s\b" % re.escape(u), "u" + u, bngl)
    rec["names_renamed"] = len(under)
    bpath = os.path.join(outdir, name + ".bngl")
    open(bpath, "w", newline="\n").write(bngl)
    cmd = "cd %s && PYTHONPATH=%s %s -W ignore -m truml -b %s" % (wsl_path(outdir), wsl_path(TRUML_DIR), WSL_PY, name + ".bngl")
    p = subprocess.run((["wsl", "-e"] if os.name == "nt" else []) + ["bash", "-lc", cmd], capture_output=True, text=True, timeout=600)
    kpath = os.path.join(outdir, name + ".ka")
    for _ in range(3):                     # wsl.exe sometimes fails to start (NUL output, no traceback): retry
        if (p.returncode == 0 and os.path.exists(kpath)) or "Traceback" in (p.stdout + p.stderr):
            break
        time.sleep(2)
        p = subprocess.run((["wsl", "-e"] if os.name == "nt" else []) + ["bash", "-lc", cmd], capture_output=True, text=True, timeout=600)
    if p.returncode or not os.path.exists(kpath):
        tail = (p.stdout + p.stderr).strip().splitlines()
        rec["refused"] = "TRuML: %s" % (tail[-1][:200] if tail else "exit %d" % p.returncode)
        return rec
    warn = [l for l in (p.stdout + p.stderr).splitlines() if "WARNING" in l.upper()]
    rec["truml_warnings"] = warn[:20]
    try:
        text, counts = postfix(open(kpath).read())
        text, counts["observables_rewritten"] = observables_fix(bngl, text)
    except ValueError as e:
        rec["refused"] = str(e)[:200]
        return rec
    open(kpath, "w", newline="\n").write(text)
    rec.update(counts)
    rec["ka"] = kpath
    rec["bngl"] = bpath
    return rec


if __name__ == "__main__":
    r = translate(sys.argv[1], sys.argv[2])
    print(json.dumps(r, indent=1))
