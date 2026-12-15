"""What the GPU really runs, checked for the instructions that would break GPU = CPU.

The GPU reproduces the CPU walker for walker only if every floating-point operation the device performs is the one
IEEE operation the CPU performs, and if the reaction choice is integer arithmetic (docs/KNOWN_ISSUES.md #19). Three
things in compiled code break that silently -- the identity tests can pass for thousands of walkers and still miss a
last-bit difference -- so this module reads the PTX instead:

  forbidden      fused multiply-add (fma.*), flush-to-zero (*.ftz*) and approximate (*.approx*) instructions.
                 Numba CUDA contracts a*b + c into fma.rn.f64 by default, without fastmath.
  int_as_float   an integer comparison carried out in floating point: a setp.*.f64 whose operands were both converted
                 from integers.  Numba does this when an int64 meets a uint64 (registry §8); exact only below 2^53,
                 while fixed-point rate totals go up to 2^62.  This is how floating point enters a choice loop.
  loop_float     floating-point instructions inside an innermost loop.  The choice scans, the slot scans and the
                 update loops are innermost loops; the clock (one -ln and a division per event) is in the outer event
                 loop.  A kernel without functional rate laws has none.
  typed_int_as_float   int_as_float read from Numba's typed IR (typed_int_as_float()): names the source line, and
                 covers the device functions a case compiled (the report's "(device functions)" entry).

The PTX checked is the code that runs: with link-time optimisation (numba-cuda's default when nvJitLink is installed)
that is the PTX after LTO, which nvJitLink generates with its own FMA setting -- an `fma=False` given to NVVM for the
LTO-IR does not reach it.  `inspect_asm()` shows the PTX before LTO.

    from ezgillespz import ptx_audit
    eng.segment(X, 1, tau)                       # kernels compile on first launch
    for name, disp in ptx_audit.kernels():
        print(ptx_audit.audit(disp))

The loop finder treats a backward branch as closing a loop that spans the lines from its target label to the branch.
NVVM lays out structured loops that way; a loop block placed after its back edge would be missed, not invented.
"""
import gc
import re

_TYPE = re.compile(r"\.(?:f16|bf16|f32|f64)(?:x2)?\b")
_PRED = re.compile(r"^@!?%\w+\s+")
_CVT_FROM_INT = re.compile(r"^cvt\.rn\.f(?:32|64)\.[su](?:8|16|32|64)$")


def _instructions(ptx):
    """(line number, opcode, operands, text) for each instruction of one PTX text."""
    out = []
    for n, raw in enumerate(ptx.splitlines()):
        ln = raw.split("//", 1)[0].strip()
        if not ln or ln.startswith((".", "{", "}", "$", ")", "(")) or ln.endswith(":"):
            continue
        ln = _PRED.sub("", ln).rstrip(";").strip()
        if not ln:                                       # a lone ";" (the end of a forward .func declaration): PX1
            continue
        parts = ln.split(None, 1)
        ops = [o.strip() for o in parts[1].split(",")] if len(parts) > 1 else []
        out.append((n, parts[0], ops, raw.strip()))
    return out


def is_float(opcode):
    """A floating-point instruction: one whose type suffix is a float type (cvt to or from a float included)."""
    return bool(_TYPE.search(opcode)) and not opcode.startswith(("ld.param", "st.param"))


def forbidden(ptx):
    """Lines with fused multiply-add (fma, and a float mad - fused on sm_20+), flush-to-zero, or approximate
    instructions (.approx, and div.full.f32: about 2 ulp). Sweep 29 Nov PX2: mad.rn.f64 / mad.rn.f32 / div.full.f32
    were not reported."""
    return [t for _n, op, _o, t in _instructions(ptx)
            if op.startswith("fma.") or (op.startswith("mad.") and is_float(op)) or op.startswith("div.full.")
            or ".ftz" in op or ".approx" in op]


def int_as_float(ptx):
    """Comparisons in floating point of two values that were both converted from integers."""
    ins = _instructions(ptx)
    from_int = set()
    out = []
    for _n, op, ops, t in ins:
        if _CVT_FROM_INT.match(op) and ops:
            from_int.add(ops[0])
        if op.startswith("setp.") and is_float(op) and len(ops) >= 3 and ops[-2] in from_int and ops[-1] in from_int:
            out.append(t)
    return out


_CMP = ("lt", "le", "gt", "ge", "eq", "ne")


def typed_int_as_float(dispatcher):
    """The same defect read from Numba's typed IR instead of the PTX (INVARIANTS B7): each comparison whose two operands
    are integers but which Numba resolved as a float64 comparison -- an int64 meeting a uint64 -- as
    'function:line  lhs-type vs rhs-type'.  It names the source line, needs no PTX, and reads CPU (numba) and CUDA
    (numba-cuda) dispatchers alike, device functions included.  The operand types are the ones the call site gave, so
    the CPU and the GPU copy of one source can differ: a scalar launched as a Python int is int64 on the GPU."""
    out = []
    name = getattr(dispatcher.py_func, "__name__", "?")
    for cres in dispatcher.overloads.values():
        ta = getattr(cres, "type_annotation", None)
        if not hasattr(ta, "calltypes"):               # loaded from Numba's disk cache: no typed IR to read
            out.append("%s: no typed IR (loaded from a cache; compile with an empty NUMBA_CACHE_DIR)" % name)
            continue
        for e, sig in ta.calltypes.items():          # duck-typed: numba-cuda has its own copy of numba.core.ir
            if getattr(e, "op", None) != "binop" or sig is None:
                continue
            if getattr(e._kws.get("fn"), "__name__", None) not in _CMP:
                continue
            ts = [ta.typemap.get(e.lhs.name), ta.typemap.get(e.rhs.name)]
            if (all(type(t).__name__ in ("Integer", "IntegerLiteral") for t in ts)
                    and any(type(t).__name__ == "Float" for t in sig.args)):
                out.append("%s:%d  %s vs %s" % (name, e.loc.line, ts[0], ts[1]))
    return sorted(set(out))


def innermost_loops(ptx):
    """(first line, last line) of each innermost loop: a backward branch to a label, containing no other one."""
    lines = ptx.splitlines()
    label_at = {}
    spans = []
    for n, raw in enumerate(lines):
        s = raw.split("//", 1)[0].strip()
        if s.endswith(":") and s.startswith("$"):
            label_at[s[:-1]] = n
        m = re.match(r"^(?:@!?%\w+\s+)?bra(?:\.uni)?\s+(\$[\w$]+)\s*;", s)
        if m and m.group(1) in label_at and label_at[m.group(1)] < n:
            spans.append((label_at[m.group(1)], n))
    return [a for a in spans if not any(b != a and a[0] <= b[0] and b[1] <= a[1] for b in spans)]


def loop_float(ptx):
    """Floating-point instructions inside an innermost loop."""
    loops = innermost_loops(ptx)
    return [t for n, op, _o, t in _instructions(ptx) if is_float(op) and any(a < n < b for a, b in loops)]


def executed_ptx(dispatcher):
    """The PTX of every compiled specialisation of a CUDA kernel, as it runs: after link-time optimisation when the
    kernel is linked with LTO.  Returns (lto, [ptx, ...])."""
    lto = False
    texts = []
    for ovl in dispatcher.overloads.values():
        lib = getattr(ovl, "library", None) or getattr(ovl, "_codelibrary", None)
        if getattr(lib, "_lto", False):
            lto = True
            texts.append(lib.get_lto_ptx())
        else:
            texts.append(lib.get_asm_str())
    return lto, texts


def kernels(device=False):
    """(name, dispatcher) for every CUDA kernel (with device=True: every device function instead) compiled in this
    process so far."""
    try:
        from numba.cuda.dispatcher import CUDADispatcher
    except Exception:                                      # pragma: no cover - no numba-cuda
        return []
    out = []
    for o in gc.get_objects():
        try:
            ok = isinstance(o, CUDADispatcher) and o.overloads and bool(o.targetoptions.get("device", False)) == device
        except Exception:
            continue
        if ok:
            f = o.py_func
            out.append(("%s.%s" % (getattr(f, "__module__", None) or "?", f.__qualname__), o))
    return sorted(out, key=lambda t: (t[0], id(t[1])))


def audit(dispatcher):
    """The checks on one kernel: {'lto', 'lines', 'forbidden', 'int_as_float', 'loop_float', 'typed_int_as_float'}
    (lists of lines; the last from the typed IR, the others from the PTX)."""
    lto, texts = executed_ptx(dispatcher)
    return {"lto": lto, "lines": sum(len(t.splitlines()) for t in texts),
            "forbidden": [x for t in texts for x in forbidden(t)],
            "int_as_float": [x for t in texts for x in int_as_float(t)],
            "loop_float": [x for t in texts for x in loop_float(t)],
            "typed_int_as_float": typed_int_as_float(dispatcher)}


DEVICE = "(device functions)"   # the report's entry for the typed-IR check of the device functions a case compiled


# ------------------------------------------------------------------------------------- the package's own kernels


def _network(name, kind, **kw):
    def run():
        import ezgillespz as gg
        m = gg.load_net(name)
        tau = gg.prepare(m, 30)
        gg.make_engine(m, kind, "gpu", **kw).segment(gg.tile(m.x0, 8), 1, tau)
    return run


def _rules(species, rules):
    def run():
        import os
        import numpy as np
        import ezgillespz as gg
        from ezgillespz import rule_kernel as rk
        rm = rk.RuleModel.load(os.path.join(gg.MODELS_DIR, "rules"), "bcr")
        m = rm.net
        tau = 30.0 / m.propensities(m.x0)[0].sum()
        rk.choose_scale(rm, tau, 6)
        rk.GpuEngineR(rm, m.ns, species=species, rules=rules).segment(np.tile(m.x0, (16, 1)).astype(np.int32), 3, tau, 1)
    return run


def _nf(model, lanes=1):
    def run():
        import math
        import os
        import ezgillespz as gg
        from ezgillespz.nf import lazy_model as lz
        lm = lz.LazyRuleModel(os.path.join(gg.MODELS_DIR, "features", model + ".xml"))
        lm.set_scale(62 - 16 - int(math.ceil(math.log2(max(lm.total_rate(lm.x0), 1e-3)))))
        if lanes > 1:
            e = lz.LazyGpuEngine(lm, 48, rules="incr", lanes=lanes, species="scan", tail=0)
        else:
            e = lz.LazyGpuEngine(lm, 48, rules="incr", species="scan", layout="aos", tail=0)
        S = e.start(8)
        e.segment(*S, 5, 5.0, chunks=1, defer=True, budget=200)
    return run


def _growth(device):
    def run():
        import ezgillespz as gg
        from ezgillespz.growth import GrowthEngine
        m = gg.load_net("growing_cell")
        tau = gg.prepare(m, 30)
        GrowthEngine(m, mass="Mass", m_ref=40, divide_at=80, device=device).segment(gg.tile(m.x0, 8), 1, tau)
    return run


# name -> (builds and launches the kernels, the model has functional rate laws, needs the rule engine rbe)
CASES = {
    "generated/exmisa": (_network("exmisa", "generated"), False, False),
    "compact/exmisa": (_network("exmisa", "compact"), False, False),
    "species-centred/exmisa": (_network("exmisa", "species-centred"), False, False),
    "reaction-centred/exmisa": (_network("exmisa", "reaction-centred"), False, False),
    "generated/toggle2_fn": (_network("toggle2_fn", "generated"), True, False),
    "compact/toggle2_fn": (_network("toggle2_fn", "compact"), True, False),
    "compact-sort-scan-u/Motivating_example": (_network("Motivating_example", "compact", sort=True, layout="scan",
                                                        unsigned=True), False, False),
    "compact-core-u/Motivating_example": (_network("Motivating_example", "compact", layout="core", unsigned=True),
                                          False, False),
    "rule-scan-generated/bcr": (_rules("scan", "generated"), False, False),
    "rule-bitmap-incr/bcr": (_rules("bitmap", "incr"), False, False),
    "nf/ft_synthesis_degradation": (_nf("ft_synthesis_degradation"), False, True),
    "nf-lanes8/ft_synthesis_degradation": (_nf("ft_synthesis_degradation", 8), False, True),
    "nf/ft_functional_rate": (_nf("ft_functional_rate"), True, True),
    "nf-lanes8/ft_functional_rate": (_nf("ft_functional_rate", 8), True, True),
    "nf/ft_mm_ratelaw": (_nf("ft_mm_ratelaw"), True, True),      # an evaluator with a*b + c: 4 fma.rn.f64 under LTO before #28
    "growth/growing_cell": (_growth("gpu"), False, False),
}


def run_cases(names=None):
    """Compile and launch each case's kernels (a fresh process sees every kernel compiled; a case whose kernels an
    earlier case compiled reports none of its own) and audit them: {case: {kernel name: audit} or {'error': ...}}."""
    from . import nf
    out = {}
    for case in names or CASES:
        run, _fn, needs_rbe = CASES[case]
        if needs_rbe and not nf.available():
            out[case] = {"skipped": "the rule engine rbe is not installed"}
            continue
        before = {id(d) for dev in (False, True) for _n, d in kernels(dev)}
        try:
            run()
        except Exception as e:                            # reported, not raised: the other cases still run
            out[case] = {"error": "%s: %s" % (type(e).__name__, e)}
            continue
        out[case] = {n: audit(d) for n, d in kernels() if id(d) not in before}
        if out[case]:
            out[case][DEVICE] = {"typed_int_as_float": [x for _n, d in kernels(True) if id(d) not in before
                                                        for x in typed_int_as_float(d)]}
    return out


def _cpu(name, kind):
    def run():
        import os
        import numpy as np
        import ezgillespz as gg
        from ezgillespz import rule_kernel as rk
        if name == "bcr":
            rm = rk.RuleModel.load(os.path.join(gg.MODELS_DIR, "rules"), "bcr")
            m = rm.net
            tau = 30.0 / m.propensities(m.x0)[0].sum()
            rk.choose_scale(rm, tau, 6)
            species, rules = kind.split("-")[1:]
            rk.CpuEngineR(rm, m.ns, species=species, rules=rules).segment(np.tile(m.x0, (8, 1)).astype(np.int32), 3, tau, 1)
        else:
            m = gg.load_net(name)
            tau = gg.prepare(m, 30)
            gg.make_engine(m, kind, "cpu").segment(gg.tile(m.x0, 8), 1, tau)
    return run


# the CPU copies of the same kernels, for typed_int_as_float without a GPU
CPU_CASES = {"%s/%s" % (k, n): _cpu(n, k) for n, k in (
    ("exmisa", "generated"), ("exmisa", "compact"), ("exmisa", "species-centred"), ("exmisa", "reaction-centred"),
    ("toggle2_fn", "compact"), ("bcr", "rule-scan-generated"), ("bcr", "rule-bitmap-incr"))}
CPU_CASES["growth/growing_cell"] = _growth("cpu")


def run_cpu_cases(names=None):
    """typed_int_as_float on every function each CPU case compiled: {case: {function: [findings]}, or {'error': ...}}.
    Run it in a process with an empty NUMBA_CACHE_DIR: a function loaded from the disk cache has no typed IR (and is
    reported as such, never passed)."""
    from numba.core.registry import CPUDispatcher
    from .nf import kcache
    kcache.ENABLED = False

    def compiled():
        out = {}
        for o in gc.get_objects():
            try:                                       # gc also holds dead weak proxies
                if isinstance(o, CPUDispatcher) and o.overloads and not (o.py_func.__module__ or "").startswith("numba"):
                    out[id(o)] = o
            except ReferenceError:
                continue
        return out
    out = {}
    for case in names or CPU_CASES:
        before = set(compiled())
        try:
            CPU_CASES[case]()
        except Exception as e:
            out[case] = {"error": "%s: %s" % (type(e).__name__, e)}
            continue
        after = compiled()
        fresh = {i: d for i, d in after.items() if i not in before}
        if not fresh:
            # The case's kernels may already have been compiled by an earlier case in this process: prepare() pilots
            # with the reaction-centred kernel, so its dispatchers can predate the reaction-centred case itself.
            # Auditing every compiled CPU function is still a valid check of that case's kernels.
            fresh = after
        out[case] = {d.py_func.__qualname__: typed_int_as_float(d) for d in fresh.values()}
    return out


def main(argv=None):
    """python -m ezgillespz.ptx_audit [--json FILE] [--cpu] [case ...]: the four checks on every kernel of the reference
    cases; with --cpu, typed_int_as_float on the CPU copies (no GPU needed)."""
    import argparse
    import json
    import os
    import sys
    import warnings
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cases", nargs="*", help="case names (default: all of %s)" % ", ".join(CASES))
    ap.add_argument("--json", help="write the full report (every offending line) to this file")
    ap.add_argument("--cpu", action="store_true", help="typed_int_as_float on the CPU copies instead (CPU_CASES; no GPU)")
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    if a.cpu:
        rep = run_cpu_cases(a.cases or None)
        bad = 0
        for case, fs in rep.items():
            found = [fs["error"]] if "error" in fs else [x for v in fs.values() for x in v]
            walks = [f for f in fs if f.split(".")[-1].startswith(("walk", "run_walk", "walker"))]
            bad += bool(found) or not walks
            print("%-42s functions=%3d walks=%d typed_int_as_float=%d  %s"
                  % (case, len(fs), len(walks), len(found), "FAIL" if found or not walks else "ok"))
            for x in found:
                print("    " + x)
        if a.json:
            with open(a.json, "w") as f:
                json.dump(rep, f, indent=1)
        return 1 if bad else 0
    from .nf import kcache
    kcache.ENABLED = False          # compile in memory: a kernel loaded from Numba's disk cache has no LTO input to relink
    rep = run_cases(a.cases or None)
    bad = 0
    for case, ks in rep.items():
        fn = CASES[case][1]
        if "error" in ks or "skipped" in ks:
            print("%-42s %s" % (case, ks.get("error") or "skipped: " + ks["skipped"]))
            bad += "error" in ks
            continue
        for name, r in ks.items():
            if name == DEVICE:
                viol = len(r["typed_int_as_float"])
                bad += viol > 0
                print("%-42s %-28s typed_int_as_float=%d  %s" % (case, name, viol, "FAIL" if viol else "ok"))
                continue
            viol = len(r["forbidden"]) + (0 if fn else len(r["int_as_float"])) + len(r["typed_int_as_float"])
            bad += viol > 0
            print("%-42s %-28s lto=%d lines=%5d  forbidden=%d int_as_float=%d%s loop_float=%d typed_int_as_float=%d  %s"
                  % (case, name.rsplit(".", 1)[-1][:28], r["lto"], r["lines"], len(r["forbidden"]), len(r["int_as_float"]),
                     " (functional: not checked)" if fn else "", len(r["loop_float"]), len(r["typed_int_as_float"]),
                     "FAIL" if viol else "ok"))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
