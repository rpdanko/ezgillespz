"""BioNetGen rule files (.bngl) as input: the network is made from the rules, and load_net / simulate read it.

    import ezgillespz as gg
    tc = gg.simulate("model.bngl", n=10_000, times=[0, 1, 10])
    text = gg.bngl.network_text("model.bngl")                       # the .net text itself

Two things can make the network. The package's own reader (nf.bngl_reader, nf.bngl_net) needs the Rust rule engine rbe
(nfengine/README.md) and nothing else; it is used for every model it reads exactly as BioNetGen 2 does. The rest go to
BioNetGen 2: compartments, energy patterns, local functions, TotalRate, the rate laws MM / Sat / Hill, a
generate_network limit that cuts the network off, and files with mistakes in them (BioNetGen says what is wrong). Both
give the same network, with species and reactions in another order, so the same seed gives other walkers of the same
law; network_text(path, by="bionetgen") asks for BioNetGen's.

BioNetGen 2 is not part of this package. It is looked for in this order: the environment variable BNG2 (the path of
BNG2.pl), BNGPATH (the folder that holds BNG2.pl), the bionetgen Python package (pip install bionetgen), the PATH. It
needs Perl.

What is read from the file is the model, not its actions. simulate, parameter_scan, writeXML, ... are never run. The
limits of the model's own generate_network (max_iter, max_stoich, max_agg) are kept, since they are part of which
network the author meant; a warning says so when they are there. Actions that change the state or a parameter
(setConcentration, setParameter, ...) are not applied either, with a warning: the run starts from the seed species.

BioNetGen's network is kept in a cache folder (EZGILLESPZ_CACHE, or the user's cache folder), under a key made of the
model text and the BioNetGen version, so a second run does not call BioNetGen.
"""
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import warnings

__all__ = ["BnglError", "BioNetGenNotFound", "find_bng2", "find_perl", "split_actions", "network_text", "cache_dir"]

TIMEOUT = 600.0                 # seconds BioNetGen may take (load_net's bng_timeout)
_CACHE_FORMAT = "1"             # part of the cache key: change it when what is stored or sent to BioNetGen changes

INSTALL = ("Install BioNetGen 2 with `pip install bionetgen` (it also needs Perl), or set BNG2 to the path of BNG2.pl. "
           "A .net file that BioNetGen has already written needs neither.")


class BnglError(ValueError):
    """A .bngl file that cannot be turned into a network; the message is one line."""


class BioNetGenNotFound(BnglError):
    """BioNetGen 2 or Perl is not on this machine; the message says how to install it."""


# ---- where BioNetGen is

def find_bng2():
    """The path of BNG2.pl, or None. A BNG2 / BNGPATH that is set but holds no BNG2.pl is an error, never skipped."""
    for var in ("BNG2", "BNGPATH"):
        p = os.environ.get(var)
        if p:
            for cand in (p, os.path.join(p, "BNG2.pl")):
                if os.path.isfile(cand):
                    return cand
            raise BioNetGenNotFound("the environment variable %s is %r, and there is no BNG2.pl there" % (var, p))
    try:
        import importlib.util
        spec = importlib.util.find_spec("bionetgen")         # located, not imported (its import is slow)
        roots = list(spec.submodule_search_locations or []) if spec else []
    except (ImportError, ValueError):
        roots = []
    here = "bng-win" if os.name == "nt" else "bng-mac" if sys.platform == "darwin" else "bng-linux"
    for root in roots:
        for sub in (here, "bng-linux", "bng-mac", "bng-win"):
            p = os.path.join(root, sub, "BNG2.pl")
            if os.path.isfile(p):
                return p
    return shutil.which("BNG2.pl")


def find_perl():
    """The Perl program, or None: the PATH, then on Windows the Perl that Git or Strawberry Perl installed."""
    p = shutil.which("perl")
    if p or os.name != "nt":
        return p
    cands = [r"C:\Strawberry\perl\bin\perl.exe"]
    git = shutil.which("git")
    if git:                                                   # ...\Git\cmd\git.exe -> ...\Git\usr\bin\perl.exe
        cands.insert(0, os.path.join(os.path.dirname(os.path.dirname(git)), "usr", "bin", "perl.exe"))
    return next((c for c in cands if os.path.isfile(c)), None)


def _bng_version(bng2):
    try:
        with open(os.path.join(os.path.dirname(bng2), "VERSION")) as f:
            return f.read().strip()
    except OSError:
        return "unknown:" + os.path.abspath(bng2)


# ---- the model without its actions

# outside every block these belong to the model; anything else written there as a command is an action
_MODEL_COMMANDS = {"version", "setoption", "setmodelname", "substanceunits"}
_ACTION = re.compile(r"\s*(?:([A-Za-z_]\w*)\s*\(|(generate_network|simulate\w*|saveConcentrations|resetConcentrations|"
                     r"saveParameters|resetParameters|write[A-Z]\w*|quit)\b)")
_CHANGES_MODEL = re.compile(r"\b(setConcentration|addConcentration|setParameter|setVolume)\s*\(")


def _logical_lines(text):
    """The file's lines, those continued with a final backslash joined. As in BioNetGen a comment ends its line first:
    a backslash inside a comment continues nothing."""
    out, part = [], ""
    for line in text.splitlines():
        code = line.split("#")[0].rstrip()
        if code.endswith("\\"):
            part += code[:-1] + " "
        else:
            out.append(part + line)
            part = ""
    return out + ([part] if part else [])


def split_actions(text):
    """(model text without its actions, [action lines]) of a BNGL file."""
    model, actions, stack = [], [], []
    for line in _logical_lines(text):
        bare = line.split("#")[0]
        m = re.match(r"\s*(begin|end)\s+(\w+(?:[ \t]+\w+)*)", bare)
        if m:
            what = " ".join(m.group(2).split())
            in_actions = bool(stack) and stack[-1] in ("actions", "protocol")
            if m.group(1) == "begin":
                stack.append(what)
            elif stack:
                stack.pop()
            if not in_actions and what not in ("actions", "protocol"):
                model.append(line)
        elif stack and stack[-1] in ("actions", "protocol"):
            if bare.strip():
                actions.append(bare.strip())
        elif not stack or stack == ["model"]:
            a = _ACTION.match(bare)
            if a and (a.group(1) or a.group(2)).lower() not in _MODEL_COMMANDS:
                actions.append(bare.strip())
            else:
                model.append(line)
        else:
            model.append(line)
    return "\n".join(model) + "\n", actions


def _network_limits(actions):
    """The limits of the model's first generate_network: {"max_iter": n, "max_agg": n, "max_stoich": {molecule: n}}, those
    that are there. Only whole numbers and molecule names are taken: BioNetGen runs an action's text as Perl."""
    for a in actions:
        m = re.search(r"\bgenerate_network\s*\((.*)", a)
        if not m:
            continue
        s, out = m.group(1), {}
        for key in ("max_iter", "max_agg"):
            v = re.search(r"\b%s\b[\"']?\s*=>\s*[\"']?(\d+)" % key, s)
            if v:
                out[key] = int(v.group(1))
        v = re.search(r"\bmax_stoich\b[\"']?\s*=>\s*\{([^{}]*)\}", s)
        if v:
            pairs = re.findall(r"[\"']?(\w+)[\"']?\s*=>\s*[\"']?(\d+)", v.group(1))
            if pairs:
                out["max_stoich"] = {k: int(n) for k, n in pairs}
        return out
    return {}


def _limits_text(limits):
    """The limits as arguments of generate_network."""
    return ",".join("max_stoich=>{%s}" % ",".join('"%s"=>%d' % p for p in v.items()) if k == "max_stoich" else "%s=>%d" % (k, v)
                    for k, v in limits.items())


# ---- the network

def cache_dir():
    """The folder networks are kept in: EZGILLESPZ_CACHE, or ezgillespz/bngl in the user's cache folder."""
    p = os.environ.get("EZGILLESPZ_CACHE")
    if p:
        return p
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    elif sys.platform == "darwin":
        base = os.path.expanduser("~/Library/Caches")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(base, "ezgillespz", "bngl")


def _store(path, text):
    """Write the cache file whole or not at all; a cache that cannot be written is no error."""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            os.replace(tmp, path)
        except OSError:
            os.unlink(tmp)
            raise
    except OSError:
        pass


_NF_HINT = ("If the model's complexes can grow without limit it has no finite network: run it network-free "
            "(ezgillespz.nf), or give its generate_network a max_iter or max_stoich")


def _why(output):
    """BioNetGen's own error message, on one line."""
    lines = [l.strip() for l in output.splitlines()]
    for i, l in enumerate(lines):
        if re.match(r"(ERROR|ABORT)\b", l):
            more = lines[i + 1] if i + 1 < len(lines) and re.match(r"(at|in) line\b", lines[i + 1]) else ""
            return " ".join((l + " " + more).split())[:400]
    rest = [l for l in lines if l and not l.startswith("Possible precedence problem")]
    return rest[-1][:400] if rest else "it wrote no message"


def _still_growing(output):
    """True if BioNetGen stopped at its iteration limit while the last iteration was still adding species."""
    n = [int(x) for x in re.findall(r"^Iteration\s+\d+:\s+(\d+) species", output, re.M)]
    return len(n) >= 2 and n[-1] > n[-2]


def _command(perl, bng2):
    """(command, environment) that runs BNG2.pl: with forward slashes, since Git's Perl finds no modules beside a
    path written with backslashes, and with BNGPATH at this BNG2.pl, so it loads its own modules and no other copy's."""
    bng2 = os.path.abspath(bng2)
    if os.name == "nt":
        bng2 = bng2.replace("\\", "/")
    return [perl, bng2], dict(os.environ, BNGPATH=os.path.dirname(bng2))


def _run_bng(perl, bng2, text, name, timeout):
    """(network text, BioNetGen's output) for a BNGL text ending in its generate_network."""
    with tempfile.TemporaryDirectory(prefix="ezgillespz_bngl_", ignore_cleanup_errors=True) as d:
        with open(os.path.join(d, "model.bngl"), "w", encoding="utf-8", errors="surrogateescape", newline="\n") as f:
            f.write(text)
        cmd, env = _command(perl, bng2)
        try:
            r = subprocess.run(cmd + ["model.bngl"], cwd=d, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise BnglError("%s: BioNetGen had not finished the network after %g s. %s; or allow longer with "
                            "load_net(path, bng_timeout=seconds)" % (name, timeout, _NF_HINT)) from None
        except OSError as e:
            raise BnglError("%s: BioNetGen could not be started (%s)" % (name, e)) from None
        out = r.stdout.decode("utf-8", "replace")
        net = os.path.join(d, "model.net")
        if r.returncode != 0 or not os.path.isfile(net):
            raise BnglError("%s: BioNetGen could not write the network: %s" % (name, _why(out)))
        with open(net, encoding="utf-8", errors="replace") as f:
            return f.read(), out


def _own_network(model, name, timeout, limits):
    """(the network made by the package itself, "") or (None, why BioNetGen is needed)."""
    from .nf import rbe_version
    if rbe_version() is None:
        return None, "the package's own reader needs the rule engine rbe (nfengine/README.md)"
    from .nf import bngl_net, bngl_reader
    try:
        return bngl_net.network_text(model, timeout, limits), ""
    except bngl_reader.Unsupported as e:
        return None, "the package's own reader does not take it: %s" % e
    except bngl_net.Growing as e:
        raise BnglError("%s: %s. %s; or allow longer with load_net(path, bng_timeout=seconds)" % (name, e, _NF_HINT)) from None


def network_text(path, timeout=None, cache=True, by=None):
    """The .net text of the model in the BNGL file `path`.

    timeout  seconds making it may take (default TIMEOUT); cache=False neither reads nor writes the cache.
    by       None: the package's own reader where it takes the model, else BioNetGen 2; "ezgillespz" or "bionetgen":
             that one only.
    Raises BioNetGenNotFound (with how to install it), or BnglError with the reason."""
    if by not in (None, "ezgillespz", "bionetgen"):
        raise ValueError("by must be None, 'ezgillespz' or 'bionetgen', got %r" % (by,))
    timeout = TIMEOUT if timeout is None else float(timeout)
    name = os.path.basename(os.fspath(path))
    with open(path, encoding="utf-8-sig", errors="surrogateescape") as f:
        model, actions = split_actions(f.read())
    if any(re.match(r"readFile\b", a) for a in actions):
        raise BnglError("%s reads its model from another file (readFile): give that file instead" % name)
    if not re.search(r"^\s*begin\s+(seed\s+)?species\b", model, re.M):
        raise BnglError("%s has no 'begin seed species' block, so it is not a model that can be run" % name)
    changed = [a for a in actions if _CHANGES_MODEL.search(a)]
    if changed:
        warnings.warn("%s: its actions are not run, and %d of them would change the model (first: %s): this run starts "
                      "from the seed species and parameters as written" % (name, len(changed), changed[0][:80]),
                      stacklevel=3)
    limits, why = _network_limits(actions), ""
    if by != "bionetgen":
        net, why = _own_network(model, name, timeout, limits)
        if net is not None:
            return net
        if by == "ezgillespz":
            raise BnglError("%s: %s" % (name, why))
    return _bng_network(model, name, timeout, cache, limits, why)


def _bng_network(model, name, timeout, cache, limits, why):
    """BioNetGen's network, from the cache if it is there. why: the reason the package's own reader was not used."""
    perl, bng2 = find_perl(), find_bng2()
    if bng2 is None or perl is None:
        raise BioNetGenNotFound("%s is a BioNetGen rule file%s, and %s is not on this machine. %s"
                                % (name, " (%s)" % why if why else "",
                                   "BioNetGen 2" if bng2 is None else "Perl, which BioNetGen 2 needs,", INSTALL))
    limits = _limits_text(limits)
    text = model + "generate_network({overwrite=>1%s})\n" % ("," + limits if limits else "")
    key = "\0".join((_CACHE_FORMAT, _bng_version(bng2), text)).encode("utf-8", "surrogateescape")
    stored = os.path.join(cache_dir(), hashlib.sha256(key).hexdigest()[:32] + ".net")
    net = None
    if cache:
        try:
            with open(stored, encoding="utf-8") as f:
                net = f.read()
        except (OSError, UnicodeDecodeError):
            pass
    if net is None:
        net, out = _run_bng(perl, bng2, text, name, timeout)
        if _still_growing(out) and "max_iter" not in limits:
            raise BnglError("%s: the network was still growing when BioNetGen reached its iteration limit. %s"
                            % (name, _NF_HINT))
        if cache:
            _store(stored, net)
    if limits:
        warnings.warn("%s: the network is limited as the model's own generate_network asks (%s); species beyond the "
                      "limit are left out" % (name, limits), stacklevel=4)
    return net
