"""
ezgillespz: exact stochastic simulation (Gillespie's direct method) of BioNetGen reaction networks for large
ensembles of independent walkers, on NVIDIA GPUs (Numba CUDA) and on all CPU cores (Numba), from one source.

Built to propagate the walkers of a weighted-ensemble run (WESTPA / WEBNG) all at once instead of one process per
walker. Every kernel uses 64-bit fixed-point propensities, so the choice of reaction is exact integer arithmetic and
the GPU reproduces the CPU walker for walker from the same seeds.

Modules
  network            NetModel (reads .net files), fixed-point scale, reaction-centred kernels, bngsim helpers
  codegen_kernel     generated-code kernel: one function written per model, counts in registers (small networks)
  species_kernel     species-centred kernel (partial-propensity direct method), state for every species
  compact_kernel     species-centred kernel storing only the species present (large networks; functional rates)
  rule_kernel        rule-level population kernel (prototype; products looked up in a dictionary)
  weighted_ensemble  weighted-ensemble loop (WESTPA split/merge resampling, recycling, bins) on top of the kernels
  bngl               BioNetGen rule files (.bngl): BioNetGen writes the network, which is cached
  bng_expr           BioNetGen function expressions: parse, evaluate, emit kernel source
  kernel_variant     the compact kernel with unsigned array indices (a measured CPU speed-up)

Quick start
    import ezgillespz as gg
    model = gg.load_net("exmisa")                      # a file path, or a model name from the models folder
    tau = gg.prepare(model, target_events=2000)        # segment length and fixed-point scale
    eng = gg.make_engine(model, "compact", "cpu")      # or "gpu"
    out = eng.segment(gg.tile(model.x0, 1000), seed=1, tau=tau)
    out["X"]       # final counts, one row per walker
    out["events"]  # reaction events per walker
"""
import os as _os
import numpy as _np

from .network import NetModel, choose_scale, seeds_for
from ._cuda import CUDA_IMPORT_ERROR

__version__ = "0.2.0"
__all__ = ["NetModel", "choose_scale", "seeds_for", "load_net", "prepare", "make_engine", "tile",
           "gpu_available", "gpu_backend", "CUDA_IMPORT_ERROR", "ENGINES", "GENERATED_MAX_REACTIONS", "MODELS_DIR",
           "simulate", "TimeCourse", "bngl", "list_models", "why_no_gpu", "scale_for_bound"]

_REPO_MODELS = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "models")
_PACKAGED_MODELS = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "models")
# a source checkout (or an editable install) reads the repository's models folder; a pip-installed package reads the
# example models shipped inside it (ezgillespz/models: the top-level .net and .xml files of the repository's folder)
MODELS_DIR = _REPO_MODELS if _os.path.isdir(_REPO_MODELS) else _PACKAGED_MODELS
ENGINES = ("generated", "compact", "species-centred", "reaction-centred")
GENERATED_MAX_REACTIONS = 1000      # make_engine refuses kind="generated" above this: the compile grows faster than the
                                    # network (desktop CPU: 47 s at 354 reactions, 413 s at 600; egfr_net, 3,749, ran
                                    # 5 h 40 min without finishing)


def _generated_too_big(model):
    return ("kind='generated' compiles one function for the whole network, and that compile grows faster than the "
            "network (about 7 minutes on a CPU at 600 reactions; hours at a few thousand), so make_engine refuses it "
            "above %d reactions (this model has %d). Use kind='compact' (any size, functional rate laws) or "
            "'species-centred' (no functional rate laws); for a model you have as rules (BNGL), the network-free "
            "engine ezgillespz.nf builds only the part of the network the walkers reach. "
            "(codegen_kernel.CpuEngineG / GpuEngineG still compile it if you mean to wait.)"
            % (GENERATED_MAX_REACTIONS, model.nr))


def gpu_available():
    """True if a GPU is usable: numba-cuda sees a CUDA GPU, or the Metal backend sees an Apple GPU; with
    EZG_BACKEND set, checks the requested backend ('cpu' returns False)."""
    from ._backend import gpu_available as _available
    return _available()


def why_no_gpu():
    """Why device="gpu" finds no GPU on this machine (a sentence), or None if it finds one."""
    from ._backend import why_no_gpu as _why
    return _why()


def gpu_backend():
    """The backend device="gpu" resolves to on this machine ("cuda", "metal", "hip"), or None if there is no GPU."""
    from ._backend import get_backend
    b = get_backend("auto")
    return b.name if b else None


def list_models():
    """The names of the example models load_net finds by name ("exmisa", "schlogl", ...)."""
    if not _os.path.isdir(MODELS_DIR):
        return []
    return sorted(f[:-4] for f in _os.listdir(MODELS_DIR) if f.endswith(".net"))


def _not_a_net(path, text):
    """Why a file that load_net was given is not a BioNetGen network, or None if it looks like one."""
    import re
    has = lambda what: re.search(r"^\s*begin\s+%s\b" % what, text, re.M)
    if has("reactions") or (has("species") and not has(r"reaction\s+rules")):
        return None
    nm = _os.path.basename(path)
    if has(r"reaction\s+rules") or has(r"seed\s+species") or has(r"molecule\s+types"):
        return "%s holds BioNetGen rules, not a network: name it .bngl and BioNetGen is called for you" % nm
    if "<sbml" in text[:4096]:
        return "%s is an SBML file: read it with ezgillespz.sbml" % nm
    if text.lstrip("\ufeff \t\r\n").startswith("<"):
        return "%s is an XML file, not a BioNetGen network: BioNetGen XML is read by ezgillespz.nf" % nm
    return "%s is not a BioNetGen network (.net) or rule file (.bngl): it has no 'begin species' block" % nm


def load_net(path, name=None, params=None, bng_timeout=None):
    """A NetModel from a BioNetGen .net file, or from a .bngl rule file, whose network is then made by the package's own
    reader or by BioNetGen 2 (ezgillespz.bngl says which, where BioNetGen is looked for, and what is done with the
    file's actions). bng_timeout: seconds that may take (default 600). A bare model name ("exmisa", or "exmisa.net") that is not a file is
    looked up among the example models (list_models()).
    params: {parameter name: value} overrides (NetModel)."""
    path = _os.fspath(path)
    if not _os.path.exists(path):
        for cand in (_os.path.join(MODELS_DIR, path), _os.path.join(MODELS_DIR, path + ".net")):
            if _os.path.dirname(path) == "" and _os.path.isfile(cand):
                path = cand
                break
        else:
            if _os.path.dirname(path) == "":
                raise FileNotFoundError("no file %r, and no example model of that name; the example models are: %s"
                                        % (path, ", ".join(list_models()) or "(none found in %s)" % MODELS_DIR))
    if _os.path.isdir(path):
        raise ValueError("%s is a folder: give a .net or .bngl file" % path)
    if path.lower().endswith(".bngl"):
        from .bngl import network_text
        text = network_text(path, timeout=bng_timeout)
    else:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        why = _not_a_net(path, text)
        if why:
            raise ValueError(why)
    return NetModel(text, name or _os.path.splitext(_os.path.basename(path))[0], params=params)


def tile(x, n):
    """n copies of one state, as the contiguous int32 array the engines take."""
    return _np.ascontiguousarray(_np.tile(_np.asarray(x, dtype=_np.int32), (int(n), 1)))


def _pilot_engine(model):
    # Do not use generated code here. prepare() may try several fixed-point
    # scales, and generated kernels bake every scaled K into their source, so
    # every trial triggers another model-specific JIT.  The reaction-centred
    # kernel passes K as data and shares one generic compiled kernel across all
    # scales; for functional rates use compact, whose compiled code likewise
    # does not bake the scaled mass-action constants into the source.
    from . import compact_kernel as ck
    from .network import CpuEngine2
    if model.has_functions:
        return lambda m: ck.CpuEngine5(m, ck.capacity_for(m.ns, m.ns))
    return lambda m: CpuEngine2(m, 6)


def prepare(model, target_events=2000.0, headroom_bits=6, rounds=6):
    """Choose a segment length tau giving about `target_events` events per walker from the initial state, and set the
    model's fixed-point scale from a short CPU pilot over that length. Returns tau.

    This is the pattern every benchmark here follows. A weighted-ensemble run re-chooses the scale as the ensemble
    evolves (weighted_ensemble.WeightedEnsemble does this for you)."""
    a0 = float(model.propensities(model.x0)[0].sum())
    if not a0 > 0:
        raise ValueError("no reaction can fire from the initial state")
    tau = target_events / a0
    pilot = _pilot_engine(model)
    for _ in range(rounds):
        peak, ev_mean = choose_scale(model, tau, headroom_bits, pilot, rounding="ignore")
        if ev_mean <= 0 or 0.7 <= ev_mean / target_events <= 1.4:
            break
        tau *= target_events / ev_mean
    model.check_rounding(stacklevel=3)                    # the final scale's rounded constants, once (network.RATE_TOL)
    return tau


def scale_for_bound(model, max_total=None, states=None, headroom_bits=1, rounding=None, subunit=None):
    """Set the model's fixed-point scale from a known bound on the total rate instead of a pilot from x0: the finest
    scale at which the largest total rate, in fixed point with every constant rounded UP (as a thinned engine runs
    it), stays at or below 2^(62 - headroom_bits). Returns the bits chosen.

    max_total  an upper bound on the total rate (model units) over every state the walkers can reach; or
    states     rows of states (n, ns) whose largest total rate is that bound (e.g. every state of a finite chain;
               for a one-molecule chain, the unit rows). Exactly one of the two.
    subunit    passed to set_scale ("up": constants below one unit rounded up and thinned; make_engine(thin=True)).
    The check uses integers: sum over reactions of (ceil(k 2^bits) or 1) h(x) for each row of `states` (or the
    float bound times 2^bits, rounded up, plus one unit per reaction); the scale is coarsened until it holds."""
    import math
    from fractions import Fraction
    from .network import SCALE_MIN, SCALE_MAX
    if (max_total is None) == (states is None):
        raise ValueError("give exactly one of max_total and states")
    if states is not None:
        X = _np.atleast_2d(_np.asarray(states, dtype=_np.float64))
        if X.shape[1] != model.ns:
            raise ValueError("states has %d columns, the model %d species" % (X.shape[1], model.ns))
        if model.has_functions:
            raise ValueError("states: constant rate laws only (functional rates are rounded per state); give max_total")
        H = model.propensities(X) / _np.where(model.rates > 0, model.rates, 1.0)[None, :]   # h(x): the combinatorial factor
        H = _np.rint(H)
        top = float((model.propensities(X)).sum(axis=1).max())
    else:
        H, top = None, float(max_total)
    if not top > 0:
        raise ValueError("the bound on the total rate must be positive")
    lim = 1 << (62 - int(headroom_bits))
    bits = min(SCALE_MAX, 62 - int(headroom_bits) - int(math.ceil(math.log2(top))))
    kmax = float(model.rates.max())
    if kmax > 0:
        bits = min(bits, 61 - int(math.floor(math.log2(kmax))))
    while bits >= SCALE_MIN:
        Kup = [0 if not k > 0 else max(1, math.ceil(Fraction(float(k)) * Fraction(2) ** bits)) for k in model.rates]
        if H is not None:
            worst = max(sum(Kup[j] * int(h[j]) for j in range(model.nr) if h[j] > 0) for h in H)
        else:
            worst = math.ceil(Fraction(top) * Fraction(2) ** bits) + model.nr
        if worst <= lim:
            break
        bits -= 1
    model.set_scale(bits, rounding=rounding, subunit=subunit)
    return bits


def make_engine(model, kind="compact", device="cpu", capacity=None, thin=False, exact_choice=False, **kw):
    """An engine whose .segment(X, seed, tau, chunks=1, count=False) runs every row of X for time tau and returns a
    dict with "X" (final counts), "events" (per walker), "max_total", "seconds", "flag" and more. "flag" is None, or
    what stopped some walker (its events < 0, its X not a count): "count" (a count passed 2^31 - 1, which int32 counts
    cannot hold), "overflow" (the total rate reached the fixed-point range), "badsel", or compact's "capacity". Check
    it before reading X (docs/KNOWN_ISSUES.md #68). count=True adds "counts"
    (firings per walker and reaction) on every kind except "generated", which accepts count and returns no "counts".
    segment raises ValueError unless X is (n, model.ns) of whole numbers 0 <= x < 2^31, tau >= 0 and chunks >= 1.

    kind      "compact" (default) see below
              "auto"              generated up to 130 reactions on the CPU (400 on the GPU), compact above; an option
                                  the chosen engine does not take is left out (with a warning unless it is None or
                                  False); an option neither engine takes is a TypeError
              "generated"         one function compiled per model, counts in registers; fastest up to a few hundred
                                  reactions, compile time grows faster than the network: refused above
                                  GENERATED_MAX_REACTIONS (1000) reactions, with a pointer to "compact" / ezgillespz.nf
              "compact"           any size; stores only the species present; handles functional rate laws
              "species-centred"   state for every species; no functional rate laws
              "reaction-centred"  bngsim's dependency graph + sum tree; small networks only; no functional rate laws
    device    "cpu" (all threads) or "gpu"
    capacity  slots per walker for the compact kernel (default: every species of the network; for a big network pass
              compact_kernel.capacity_for(most species present, model.ns))
    **kw      passed to the engine (when kind="auto", as described there).
              For "compact": unsigned (default True on the CPU, False on the GPU), sort (default False) and, on the
              GPU, layout ("auto" chooses core/scan under CUDA and rows under Metal); see compact_kernel and
              docs/RESULTS.md §12.
              For "generated": style, block_size, simd (CPU, default False; None = auto, True = force), guard, counts.
              For GPU "generated", unguarded "species-centred", and "reaction-centred": reuse_workspace (default False)
              retains one exact-size segment workspace until engine.release().
              For "species-centred"/"reaction-centred": unsigned, guard (species), counts (species); the exact
              uint64-wrap guard (KNOWN_ISSUES #35).
    thin      False (default): every constant is simulated as rounded to the scale, K / 2^bits (docs/KNOWN_ISSUES.md
              #34). True: constants rounded by more than model.rate_tol (default network.RATE_TOL, 1e-6) are rounded
              up and their firings thinned, which makes them exact to about 1e-19 (ezgillespz.thinning); a float is
              that tolerance (0 thins every rounded constant). On kind="compact", functional-rate groups are thinned too,
              whenever thin is on: their values are rounded per state, so the tolerance does not select them (exact
              (Kup, P64) pairs, host-precomputed FT/FT_P for 1D/2D tables plus dynamic FKP). Other kinds thin constants
              only, as before; kind="auto" picks the engine as it does without thin. Same walkers as thin=False when no
              constant exceeds the tolerance and no functional group is thinned (the same engine is returned).
    exact_choice  False (default) | True: the reaction choice exactly uniform (a redraw while the multiply-shift
              draw's low word is below (2^64 - total) mod total); same law, different trajectories for the walkers
              that meet a redraw. Both options work on CPU, CUDA, and Metal; engine.plan says what was thinned.

    Build the engine after prepare() (or model.set_scale): the scale is read when the engine is built."""
    from . import codegen_kernel as cg, compact_kernel as ck, species_kernel as sk, network as nw
    if getattr(model, "scale_bits", None) is None:
        raise ValueError("set the fixed-point scale first (ezgillespz.prepare or model.set_scale)")
    sub_q = tuple(getattr(model, "subunit_q", ()) or ())
    if sub_q and (thin is None or thin is False):
        raise ValueError("%d rate constants are below one fixed-point unit at scale 2^%d and were rounded up to one "
                         "unit (set_scale(..., subunit='up')): only a thinned engine runs them exactly; use thin=True"
                         % (len(sub_q), model.scale_bits))
    if device not in ("cpu", "gpu", "metal", "cuda", "hip"):
        raise ValueError("device must be 'cpu', 'gpu' (CUDA if present, Metal otherwise; EZG_BACKEND overrides), 'cuda', 'metal' or 'hip'")
    from ._backend import get_backend
    backend = get_backend("auto" if device == "gpu" else device)
    if device != "cpu" and backend is None:
        from ._backend import no_gpu_error
        raise no_gpu_error("device=%r" % device)
    is_auto = (kind == "auto")
    if is_auto:
        kind = "generated" if model.nr <= (400 if backend else 130) else "compact"
    if kind == "generated" and model.nr > GENERATED_MAX_REACTIONS:
        raise ValueError(_generated_too_big(model))
    if thin is not False or exact_choice:          # thin=0 / 0.0 is a tolerance (thin every rounded constant), not off
        from . import thinning as th
        if kind not in ENGINES:
            raise ValueError("unknown engine %r; one of auto, %s" % (kind, ", ".join(ENGINES)))
        off = thin is None or thin is False
        pl = th.plan(model, None if thin is True else float("inf") if off else float(thin), fn=(kind == "compact"))
        if sub_q:                                   # every sub-unit constant thinned, and exact within the tolerance
            miss = [q for q in sub_q if q not in pl.thin]
            if miss or pl.rounding_thinned > pl.tol:
                raise ValueError("sub-unit constants: %d not thinned at tolerance %g, largest thinned rounding %.3g; "
                                 "a finer scale (more bits) or thin=True" % (len(miss), pl.tol, pl.rounding_thinned))
        if pl.thin or (kind == "compact" and pl.thin_fn) or exact_choice:
            return th.make_engine(model, kind, backend, pl, bool(exact_choice), capacity=capacity, **kw)
        eng = make_engine(model, kind, device, capacity, **kw)      # nothing to thin: the trunk engine itself
        eng.plan, eng.exact_choice = pl, False
        return eng

    def _call(cls, *args, **fixed):
        if is_auto:
            import inspect
            import warnings
            params = lambda c: inspect.signature(c.__init__).parameters
            accepted = params(cls)
            either = set(params(cg.GpuEngineG if backend else cg.CpuEngineG)) | set(
                params(ck.GpuEngine5 if backend else ck.CpuEngine5))
            unknown = sorted(k for k in kw if k not in either)
            if unknown:                    # a misspelled option is an error, as with an explicit kind
                raise TypeError("make_engine(kind='auto'): no engine takes the option(s) %s" % ", ".join(unknown))
            dropped = sorted(k for k, v in kw.items() if k not in accepted and v not in (None, False))
            if dropped:                    # e.g. guard=True when 'auto' chose compact: say so, never silently
                warnings.warn("make_engine(kind='auto') chose %r, which does not take %s: left out"
                              % (kind, ", ".join("%s=%r" % (k, kw[k]) for k in dropped)), stacklevel=3)
            return cls(*args, **fixed, **{k: v for k, v in kw.items() if k in accepted})
        return cls(*args, **fixed, **kw)

    if kind == "generated":
        return _call(cg.GpuEngineG, model, backend=backend) if backend else _call(cg.CpuEngineG, model)
    if kind == "compact":
        cap = capacity or ck.capacity_for(model.ns, model.ns)
        return _call(ck.GpuEngine5, model, cap, backend=backend) if backend else _call(ck.CpuEngine5, model, cap)
    if kind == "species-centred":
        return _call(sk.GpuEngine3, model, backend=backend) if backend else _call(sk.CpuEngine3, model, 6)
    if kind == "reaction-centred":
        if backend:
            return _call(nw.GpuEngine2, model, 6, backend=backend)
        if "reuse_workspace" in kw:
            raise TypeError("reuse_workspace is a GPU engine option")
        if kw:                                     # the CPU reaction-centred engine has no options: none is dropped
            raise TypeError("the CPU reaction-centred engine takes no options (got %s)" % ", ".join(sorted(kw)))
        return _call(nw.CpuEngine2, model, 6)
    raise ValueError("unknown engine %r; one of auto, %s" % (kind, ", ".join(ENGINES)))


from . import bngl                               # noqa: E402
from .timecourse import simulate, TimeCourse     # noqa: E402  (needs load_net, prepare, make_engine above)
