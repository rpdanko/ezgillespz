"""
Generated kernels kept on disk, so that Numba compiles each variant once and later runs load it.

The kernels are written as source text per variant (rule_kernel.py, coop_rule_kernel.py). Numba's own cache only works
for functions defined in a file, so each variant's complete source goes into a module file in kernel_cache/ (next to
this file), named by a hash of its text and of the files it imports from; it is imported from there and its entry
points are compiled with cache=True. Numba keeps the compiled code beside it (kernel_cache/__pycache__), keyed by the
file and the argument types; a different Numba version, CPU or GPU compiles again by itself.

Set the environment variable RK_KERNEL_CACHE=off to compile in memory as before (no files written), or to a folder to
keep the cache there.
"""
import hashlib, importlib.util, os, sys, types

HERE = os.path.dirname(os.path.abspath(__file__))
_SETTING = os.environ.get("RK_KERNEL_CACHE", "")
ENABLED = _SETTING.lower() not in ("off", "0", "no", "false")
DIR = (_SETTING if ENABLED and _SETTING and _SETTING.lower() not in ("on", "1", "yes", "true")
       else os.path.join(os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
                         "ezgillespz", "kernel_cache"))     # outside the package: an installed package may be read-only
_SALT = None


def _salt():
    """The files every generated module imports from: a change in any of them gives new module names."""
    global _SALT
    if _SALT is None:
        h = hashlib.sha1()
        for f in ("rule_kernel.py", os.path.join("..", "species_kernel.py"), "coop_rule_kernel.py", "kcache.py"):
            p = os.path.join(HERE, f)
            if os.path.exists(p):
                with open(p, "rb") as fh:
                    h.update(fh.read())
        _SALT = h.hexdigest()
    return _SALT


def module(text, tag):
    """The module holding this source text (a template with CACHE in it: True when kept on disk). Imported once per
    process; the file is written only if missing, so Numba's cache, which checks the file's time stamp, stays valid."""
    h = hashlib.sha1((_salt() + "\n" + text).encode()).hexdigest()[:20]
    name = "rkc_%s_%s" % (tag, h)
    if name in sys.modules:
        return sys.modules[name]
    if not ENABLED:
        mod = types.ModuleType(name)
        exec(compile(text.replace("CACHE = True", "CACHE = False"), name, "exec"), mod.__dict__)
        sys.modules[name] = mod
        return mod
    os.makedirs(DIR, exist_ok=True)
    path = os.path.join(DIR, name + ".py")
    if not os.path.exists(path):
        tmp = "%s.%d.tmp" % (path, os.getpid())
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        try:
            os.replace(tmp, path)
        except OSError:                       # another process wrote it first (same text)
            if os.path.exists(tmp):
                os.remove(tmp)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        del sys.modules[name]
        raise
    return mod
