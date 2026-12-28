"""
BNGL front end: model files read with BNG3's own grammar, and the engine's XML from BNG3.

The parser is BNG3's ANTLR grammar (RuleWorld/bng3 cpp/parser/*.g4) generated as pure Python (bngl_antlr/, see
bngl_grammar/README.txt), so it runs on any machine without a compiler (pip: antlr4-python3-runtime 4.13). It gives the
model's actions in order (its protocol: simulate, setConcentration, setParameter, ...), its parameters, and the model
text without its actions. The XML the engine reads (rbengine.Model) comes from the first of:
  1. BNG3's Python package (bionetgen 3.x): load the model, write_xml;
  2. BNG3's command-line program bng_cpp (environment BNG3_CPP, or tools/bng_cpp[.exe] next to this project);
  3. BioNetGen 2 (BNG2.pl from the bionetgen 0.x package; needs Perl), as before.

  doc = parse("model.bngl")        doc.actions, doc.parameters, doc.errors, doc.model_text
  doc.protocol()                   the actions with numeric arguments evaluated against the parameters
  xml_text, how = model_xml("model.bngl")
"""
import os
import re
import glob
import shutil
import tempfile
import subprocess

_HERE = os.path.dirname(os.path.abspath(__file__))


class Action:
    """One action: name as written (simulate, setConcentration, ...), args {name: value}, scope ("actions" or
    "protocol" for a begin protocol block), line in the file."""

    def __init__(self, name, args, scope, line):
        self.name, self.args, self.scope, self.line = name, args, scope, line

    def __repr__(self):
        return "%s(%s)" % (self.name, ", ".join("%s=%r" % kv for kv in self.args.items()))


class Bngl:
    def __init__(self, path, text):
        self.path, self.text = path, text
        self.errors = []              # (line, column, message) from the grammar
        self.actions = []             # [Action]
        self.parameters = []          # [(name, expression text)] in file order
        self.model_text = text        # the file without its actions
        self._env = None

    def env(self):
        """Parameter values (name -> float), evaluated in order as BioNetGen does."""
        if self._env is None:
            from .. import bng_expr
            env = {}
            while True:                                # passes until none resolves more (BNG2 allows forward
                before = len(env)                      # references, ParamList setAllowForward): a chain of any depth
                for name, expr in self.parameters:
                    if name in env:
                        continue
                    try:
                        t = bng_expr.parse(expr, lambda n, c: ("num", float(env[n])) if n in env else None)
                        if t[0] == "num":
                            env[name] = t[1]
                    except Exception:
                        pass
                if len(env) == before:
                    break
            self._env = env
        return self._env

    def value(self, v):
        """An action argument as a number where it is one (an expression of numbers and parameters)."""
        if isinstance(v, (int, float)) or not isinstance(v, str):
            return v
        try:
            return float(v)
        except ValueError:
            pass
        from .. import bng_expr
        env = self.env()
        try:
            t = bng_expr.parse(v, lambda n, c: ("num", float(env[n])) if n in env else None)
            return t[1] if t[0] == "num" else v
        except Exception:
            return v

    def protocol(self):
        """The actions with their numeric arguments evaluated (t_end=>tf gives tf's value)."""
        out = []
        for a in self.actions:
            args = {k: (self.value(v) if not isinstance(v, (list, dict)) and k not in _NAMES else v) for k, v in a.args.items()}
            out.append(Action(a.name, args, a.scope, a.line))
        return out

    def t_end(self):
        """The first simulate action's t_end (None if there is none)."""
        for a in self.protocol():
            if a.name.lower().startswith("simulate") and isinstance(a.args.get("t_end"), float):
                return a.args["t_end"]
        return None


_NAMES = {"target", "method", "prefix", "suffix", "file", "netfile", "parameter", "format", "type"}   # stay as written


def _unquote(s):
    return s[1:-1] if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'" else s


def parse(path, text=None):
    """Parse a BNGL file with BNG3's grammar."""
    from antlr4 import InputStream, CommonTokenStream
    from antlr4.error.ErrorListener import ErrorListener
    from .bngl_antlr.BNGLexer import BNGLexer
    from .bngl_antlr.BNGParser import BNGParser

    if text is None:
        text = open(path, encoding="utf-8", errors="replace").read()
    doc = Bngl(path, text)

    class Errors(ErrorListener):
        def syntaxError(self, recognizer, symbol, line, column, msg, e):
            doc.errors.append((line, column, msg))

    lexer = BNGLexer(InputStream(text))
    lexer.removeErrorListeners(); lexer.addErrorListener(Errors())
    parser = BNGParser(CommonTokenStream(lexer))
    parser.removeErrorListeners(); parser.addErrorListener(Errors())
    from .._deep import deep_recursion
    with deep_recursion(force=True):                # counted with the compiles: neither resets the other's limit
        tree = parser.prog()

    P = BNGParser
    cuts = []                                     # character spans of the actions (and action blocks)

    def src(ctx):
        return text[ctx.start.start:ctx.stop.stop + 1] if ctx is not None and ctx.stop is not None else ""

    def arg_value(v):
        """action_arg_value -> str (an expression or word, as written), list or dict."""
        if v.quoted_string():
            return _unquote(v.quoted_string(0).getText()) if not v.LSBRACKET() else [_unquote(q.getText()) for q in v.quoted_string()]
        if v.LSBRACKET():
            return [src(e) for e in v.expression_list().expression()]
        if v.LBRACKET():
            h = v.nested_hash_list()
            out = {}
            if h is not None:
                for it in h.nested_hash_item():
                    key = it.getChild(0).getText()
                    out[_unquote(key)] = arg_value(it.action_arg_value())
            return out
        return src(v)

    def action(ctx, scope):
        c = ctx.getChild(0)
        name = c.getChild(0).getText()
        args = {}
        if isinstance(c, P.Set_cmdContext):
            args = {"target": _unquote(c.quoted_string().getText()), "value": arg_value(c.action_arg_value())}
        else:
            aa = c.action_args() if hasattr(c, "action_args") else None
            if aa is not None and aa.action_arg_list() is not None:
                for a in aa.action_arg_list().action_arg():
                    args[a.arg_name().getText()] = arg_value(a.action_arg_value())
            elif hasattr(c, "action_arg_value") and c.action_arg_value() is not None:
                args["value"] = arg_value(c.action_arg_value())
        doc.actions.append(Action(name, args, scope, ctx.start.line))
        cuts.append((ctx.start.start, ctx.stop.stop + 1))

    # an iterative walk in file order (expressions can nest deeper than Python's recursion allows; their insides are
    # not walked)
    from antlr4.tree.Tree import TerminalNode
    stack = [(tree, "actions")]
    while stack:
        ctx, scope = stack.pop()
        if isinstance(ctx, TerminalNode) or isinstance(ctx, P.ExpressionContext):
            continue
        if isinstance(ctx, P.Action_commandContext):
            action(ctx, scope)
            continue
        if isinstance(ctx, P.Parameter_defContext):
            names = ctx.param_name()
            if names and ctx.expression() is not None:
                doc.parameters.append((names[-1].getText(), src(ctx.expression())))
            continue
        if isinstance(ctx, (P.Protocol_blockContext, P.Wrapped_actions_blockContext, P.Begin_actions_blockContext)) and ctx.stop is not None:
            cuts.append((ctx.start.start, ctx.stop.stop + 1))
            if isinstance(ctx, P.Protocol_blockContext):
                scope = "protocol"
        n = ctx.getChildCount()
        for i in range(n - 1, -1, -1):
            stack.append((ctx.getChild(i), scope))
    # the model without its actions (cut spans, outermost first; nested spans fall inside an outer one)
    keep, last = [], 0
    for a, b in sorted(cuts):
        if a < last:
            continue
        keep.append(text[last:a]); last = b
    keep.append(text[last:])
    doc.model_text = "".join(keep)
    return doc


# ---- XML for the engine

def _bng3_python():
    try:
        import bionetgen
        v = getattr(bionetgen, "__version__", "0")
        return bionetgen if int(str(v).split(".")[0]) >= 3 else None
    except Exception:
        return None


def _bng3_cpp():
    for p in [os.environ.get("BNG3_CPP")] + [os.path.join(os.path.dirname(_HERE), "tools", n) for n in ("bng_cpp.exe", "bng_cpp")]:
        if p and os.path.exists(p):
            return p
    return shutil.which("bng_cpp")


def _bng2():
    try:
        import importlib.util
        spec = importlib.util.find_spec("bionetgen")
        root = list(spec.submodule_search_locations)[0]
        for sub in ("bng-win", "bng-linux", "bng-mac"):
            p = os.path.join(root, sub, "BNG2.pl")
            if os.path.exists(p):
                return p
    except Exception:
        pass
    return None


def model_xml(path, prefer=None, timeout=600, check=True):
    """(XML text, backend) for the model in `path`: its actions are removed and the model written as XML by BNG3 (or
    BioNetGen 2 as the fallback). prefer: "bng3-python", "bng3-cpp" or "bng2" to force one. check=False: no screening
    of BNG3's XML (for validation runs that compare it with BioNetGen 2's networks)."""
    doc = parse(path)
    model = doc.model_text if not doc.errors else _strip_actions_regex(doc.text)
    name = os.path.splitext(os.path.basename(path))[0]
    if prefer:
        order = [prefer]
    elif bng3_verified(doc.text):
        order = ["bng3-python", "bng3-cpp", "bng2"]          # BNG3's XML for this exact model passed the network check
    else:
        order = ["bng2", "bng3-python", "bng3-cpp"]          # otherwise BioNetGen 2 first (BNG3 then only if it is
                                                             # the only one, and only without a known bad pattern)
    verified = bng3_verified(doc.text)
    tried = []
    for how in order:
        with tempfile.TemporaryDirectory() as d:
            for extra in glob.glob(os.path.join(os.path.dirname(os.path.abspath(path)), "*.tfun")) + \
                    glob.glob(os.path.join(os.path.dirname(os.path.abspath(path)), "*.dat")):
                shutil.copy(extra, d)
            bngl = os.path.join(d, name + ".bngl")
            out = os.path.join(d, name + ".xml")
            if how == "bng3-python":
                bng = _bng3_python()
                if bng is None:
                    tried.append("bng3-python: not installed"); continue
                open(bngl, "w").write(model)
                bng.load(bngl).write_xml(out)
            elif how == "bng3-cpp":
                exe = _bng3_cpp()
                if exe is None:
                    tried.append("bng3-cpp: bng_cpp not found (BNG3_CPP)"); continue
                open(bngl, "w").write(model + "\nwriteXML()\n")
                r = subprocess.run([exe, bngl], cwd=d, capture_output=True, text=True, timeout=timeout)
                if not os.path.exists(out):
                    tried.append("bng3-cpp: %s" % (r.stderr or r.stdout).strip()[-300:]); continue
            elif how == "bng2":
                pl = _bng2()
                if pl is None or shutil.which("perl") is None:
                    tried.append("bng2: BNG2.pl or perl not found"); continue
                open(bngl, "w").write(model + "\nwriteXML()\n")
                r = subprocess.run(["perl", pl, bngl], cwd=d, capture_output=True, text=True, timeout=timeout)
                if not os.path.exists(out):
                    tried.append("bng2: %s" % (r.stderr or r.stdout).strip()[-300:]); continue
            else:
                raise ValueError(how)
            xml = open(out).read()
            if how.startswith("bng3") and not verified and check:
                bad = bng3_xml_suspect(xml)
                if bad:
                    tried.append("%s: XML not trusted (%s)" % (how, "; ".join(bad[:3]))); continue
                how += " (unverified)"
            return xml, how
    raise RuntimeError("no BNGL front end could write the model's XML: " + "; ".join(tried))


_VERIFIED = None


def bng3_verified(text):
    """Whether BNG3's XML for exactly this model text passed the exact network check (bng3_verified.json)."""
    global _VERIFIED
    if _VERIFIED is None:
        import json, hashlib
        p = os.path.join(_HERE, "bng3_verified.json")
        _VERIFIED = (set(json.load(open(p))["models"]) if os.path.exists(p) else set(), hashlib)
    keys, hashlib = _VERIFIED
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20] in keys


def bng3_xml_suspect(xml_text):
    """Reasons to distrust an XML file BNG3 wrote (patterns found by front_check.py against BioNetGen 2's networks),
    or [] if none are seen. BNG3 3.0.0a1 writes the deletion of one molecule from a complex as the deletion of the
    whole reactant pattern while its map still sends molecules of that pattern to the products, and writes pattern
    quantifiers (R==2) into molecule names."""
    import xml.etree.ElementTree as ET
    out = []
    root = ET.fromstring(xml_text)
    ns = ""
    for rr in root.iter():
        if not rr.tag.endswith("ReactionRule"):
            continue
        mapped = set()
        for mi in rr.iter():
            if mi.tag.endswith("MapItem") and mi.get("targetID"):
                mapped.add(mi.get("sourceID"))
        for de in rr.iter():
            if de.tag.endswith("Delete"):
                pid = de.get("id") or ""
                if "_M" not in pid.rsplit("_", 1)[-1] and any(m.startswith(pid + "_M") for m in mapped):
                    out.append("rule %s deletes reactant pattern %s whose molecules also go to the products"
                               % (rr.get("name"), pid))
    for m in root.iter():
        if m.tag.endswith("Molecule") and re.search(r"[=<>]", m.get("name") or ""):
            out.append("molecule name %r (a pattern quantifier written into the name)" % m.get("name"))
            break
    return out


def _strip_actions_regex(text):
    """Fallback when the grammar rejects a file: drop action lines and action blocks (as survey_xml.py did)."""
    text = re.sub(r"(?ms)^\s*begin\s+(actions|protocol)\b.*?^\s*end\s+\1\b[^\n]*", "", text)
    pat = re.compile(r"^\s*(simulate\w*|generate_network|generate_hybrid_model|writeXML|writeSBML\w*|writeNetwork|writeModel|"
                     r"writeMfile|writeMexfile|writeFile|writeLatex|writeMDL|writeCPYfile|writeCPPfile|setConcentration|"
                     r"addConcentration|saveConcentrations|resetConcentrations|setParameter|saveParameters|resetParameters|"
                     r"parameter_scan|bifurcate|readFile|visualize|setVolume|quit)\b")
    return "\n".join(l for l in text.splitlines() if not pat.match(l))
