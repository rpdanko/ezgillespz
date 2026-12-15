"""
Run an imported SBML model (ezgillespz.sbml.SbmlModel) exactly: n walkers to each output time, with its events.

  no events, time events   the package's own engines (ezgillespz.make_engine, kind "auto" by default: "generated" up to
                           130 reactions on the CPU and 400 on the GPU, "compact" above; or any kind that takes the
                           model): one launch per interval between breakpoints (output times and event times); at an event time the assignments are applied to every walker before the output at
                           that time (as SBML and the test suite's expected results have it)
  state events             ezgillespz.sbml.EventEngine: a walker stops right after the reaction that makes a trigger
                           true, the host applies the assignments, and the walker goes on for the rest of the
                           interval (exact: the process is Markov in the counts)

    from ezgillespz import sbml
    sm = sbml.load_sbml("model.xml")
    sbml.prepare(sm, 5.0)
    for t, X in sbml.simulate(sm, 10000, [0, 1, 2, 5], device="cpu", seed=1):
        print(t, sm.values(X, "X").mean())
"""
import math

import numpy as np

import ezgillespz as gg
from .. import network as nbm
from .. import _inputs
from . import importer as si


def prepare(sm, T, headroom_bits=6):
    """The fixed-point scale of the model for a run to T (a CPU pilot from the initial state)."""
    m = sm.model
    a0 = float(m.propensities(m.x0)[0].sum())
    gg.prepare(m, target_events=max(100.0, a0 * float(T)), headroom_bits=headroom_bits)
    nbm.choose_scale(m, float(T), headroom_bits, gg._pilot_engine(m))
    return m.scale_bits


def _time_event_at_zero(e):
    """Whether a time event fires at t = 0. Its trigger is time >= T (or time > T): it fires when that goes from
    false to true. For T > 0 that is at T (simulate's stops). For T < 0, or T = 0 with >=, the trigger is already
    true at t = 0, so it fires then only if its initialValue is false; for T = 0 with >, it is false at 0 and true
    just after, so it fires at 0 whatever its initialValue."""
    if e.T > 0:
        return False
    strict = (e.trigger[1] == ">" and e.trigger[2] == ("time",)) or (e.trigger[1] == "<" and e.trigger[3] == ("time",))
    if e.T == 0 and strict:
        return True
    return not e.initial_value


def simulate(sm, n, times, device="cpu", seed=1, kind=None, engine=None, stats=None):
    """Yield (t, X) at each output time: X (n, S) int32 state amounts (SBML species: sm.values(X, id)). The scale
    must be set (prepare). stats, if a dict, gets "events" (total) and "seconds" (kernel time). kind=None: make_engine's
    "auto" ("generated" up to 130 reactions on the CPU, 400 on the GPU; "compact" above). Until 4 Dec 2026 it was
    "generated" up to gg.GENERATED_MAX_REACTIONS (1,000); pass kind="generated" for that."""
    times = [float(t) for t in times]
    # (audit 1 Dec) an empty list gave IndexError, a NaN passed the order check, a repeated time was yielded once
    if not times:
        raise ValueError("output times: give at least one time")
    if not all(math.isfinite(t) for t in times):
        raise ValueError("output times must be finite numbers, got %r" % ([t for t in times if not math.isfinite(t)][0],))
    if sorted(times) != times or times[0] < 0:
        raise ValueError("output times must be non-decreasing from >= 0")
    m = sm.model
    tev = [e for e in sm.time_events if e.T > 0 and e.T <= times[-1]]
    stops = sorted(set(times) | {e.T for e in tev})
    if sm.state_events:
        from . import events as ce
        eng = engine or ce.EventEngine(sm, device=device)
        run = lambda X, k, span, t0: eng.segment(X, _inputs.step_seed(seed, k), span, t0)
    else:
        if kind is None:
            kind = "auto"
        eng = engine or gg.make_engine(m, kind, device)
        run = lambda X, k, span, t0: eng.segment(X, _inputs.step_seed(seed, k), span)
    X = gg.tile(m.x0, n)
    for e in sm.time_events:                     # a time trigger already true at t = 0, or true just after it
        if _time_event_at_zero(e):
            sm.apply(e, X, 0.0)
    for e in sm.state_events:                    # a trigger already true at t = 0 fires then if its initialValue is false
        if not e.initial_value:
            _amt, env = sm.env_of(X, 0.0)
            on = np.broadcast_to(np.asarray(si.evaluate(e.trigger, env)) != 0, (n,))
            if on.any():
                sub = X[on]
                sm.apply(e, sub, 0.0)
                X[on] = sub
    if stats is not None:
        stats.update(events=0.0, seconds=0.0)
    t_prev = 0.0
    for k, t in enumerate(stops):
        if t > t_prev:
            o = run(X, k, t - t_prev, t_prev)
            if (o["events"] < 0).any():
                raise RuntimeError("a walker overflowed its fixed-point total; lower the scale")
            X = np.ascontiguousarray(o["X"], dtype=np.int32)
            if stats is not None:
                stats["events"] += float(o["events"].sum()); stats["seconds"] += o["seconds"]
        for e in tev:
            if e.T == t:
                sm.apply(e, X, t)
        t_prev = t
        for _ in range(times.count(t)):             # a time listed twice is yielded twice
            yield t, X


def dsmts_z(x, mu, sd):
    """The SBML Test Suite / DSMTS statistics of n samples x against the exact mean and standard deviation:
    Z = sqrt(n) (mean - mu) / sd, Y = sqrt(n / 2) (s^2 / sd^2 - 1) (Evans, Gillespie & Wilkinson 2008).
    Where sd = 0 the samples must all equal mu: Z, Y = 0 if so, inf otherwise."""
    n = len(x)
    x = np.asarray(x, np.float64)
    m = x.mean()
    if sd == 0:
        ok = np.all(x == mu)
        return (0.0, 0.0) if ok else (math.inf, math.inf)
    s2 = x.var(ddof=1)
    return math.sqrt(n) * (m - mu) / sd, math.sqrt(n / 2.0) * (s2 / sd ** 2 - 1.0)
