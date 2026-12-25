"""simulate(): an ensemble's time course in one call, for a BioNetGen network (.net) or rule file (.bngl).

    import ezgillespz as gg
    tc = gg.simulate("schlogl", n=10_000, times=[0, 1, 2, 5, 10], seed=1)
    tc.names            # species and groups (BioNetGen observables) the time course holds
    tc["X"]             # (len(times), n) counts of X() at each time, one column per walker ("X()" works too)
    tc.mean("X")        # the ensemble mean at each time

simulate() does what the README's segment loop does by hand: it sets the fixed-point scale if the model has none
(prepare), builds an engine, runs every walker from one output time to the next, and gives each of those steps its own
seed (a seed repeated across steps would replay the same random numbers and give the wrong distribution with no
error). A walker the engine flags (a count past 2^31 - 1, or a total rate past the fixed-point range) stops the run
with an error instead of returning its counts.
"""
import math

import numpy as np

from . import _inputs

__all__ = ["simulate", "TimeCourse"]

_MAX_BYTES = 2 << 30            # refuse a time course larger than this unless observe= narrows it
_AUTO_GENERATED_MAX = 130       # kind="auto": "generated" up to this many reactions, "compact" above


class TimeCourse:
    """The states of n walkers at each output time.

    t       (T,) the output times, as given
    names   the columns kept: species names (as in the .net file, without "$") and group names
    data    (T, n, len(names)) array: int32 when every column is a species, float64 when a group is kept
    events  total reaction events over the run; seconds: time spent in the engine"""

    def __init__(self, t, names, data, events, seconds, model):
        self.t, self.names, self.data = np.asarray(t, float), list(names), data
        self.events, self.seconds, self.model = events, seconds, model
        self._col = _with_short_names({nm: j for j, nm in enumerate(self.names)})

    def __getitem__(self, name):
        """(T, n): the column `name` (a species or a group) at each output time, one entry per walker."""
        try:
            return self.data[:, :, self._col[name]]
        except KeyError:
            raise KeyError("%r is not in this time course; it holds: %s" % (name, ", ".join(self.names[:20])
                           + (" ..." if len(self.names) > 20 else ""))) from None

    def mean(self, name):
        """(T,): the ensemble mean of `name` at each output time."""
        return self[name].mean(axis=1, dtype=np.float64)

    def std(self, name):
        """(T,): the ensemble standard deviation of `name` at each output time (ddof = 1)."""
        return self[name].std(axis=1, ddof=1, dtype=np.float64)

    def __repr__(self):
        return "TimeCourse(%s: %d times x %d walkers x %d columns, %.3g events)" % (
            self.model.name, len(self.t), self.data.shape[1], len(self.names), self.events)


def _with_short_names(d):
    """d plus, for each species written "X()" (a molecule with no sites), the key "X" where that is not taken."""
    out = dict(d)
    for nm, v in d.items():
        if nm.endswith("()") and nm[:-2] not in d:
            out.setdefault(nm[:-2], v)
    return out


def _check_times(times):
    times = [float(t) for t in np.atleast_1d(np.asarray(times, dtype=float))]
    if not times:
        raise ValueError("times: give at least one output time")
    if not all(math.isfinite(t) for t in times):
        raise ValueError("times must be finite numbers")
    if times[0] < 0 or any(b < a for a, b in zip(times, times[1:])):
        raise ValueError("times must be non-decreasing and >= 0")
    return times


def _columns(model, observe):
    """(names, [(column, species index)], [(column, group name)]) for observe=None (every species) or a list of
    species and group names."""
    if observe is None:
        return list(model.species), list(enumerate(range(model.ns))), []
    if isinstance(observe, str):
        observe = [observe]
    sp = _with_short_names({s: i for i, s in enumerate(model.species)})
    names, spc, grc = [], [], []
    for nm in observe:
        if nm in sp:
            spc.append((len(names), sp[nm]))
        elif nm in model.groups:
            grc.append((len(names), nm))
        else:
            raise KeyError("observe: %r is neither a species nor a group of %s (groups: %s)"
                           % (nm, model.name, ", ".join(model.groups) or "none"))
        names.append(nm)
    return names, spc, grc


_FLAGS = {"count": "a species count passed 2^31 - 1, which int32 counts cannot hold",
          "overflow": "a walker's total rate reached the fixed-point range: set a coarser scale "
                      "(model.set_scale with fewer bits) or call prepare() on a state nearer the one that overflowed",
          "capacity": "a walker held more distinct species than the compact engine's capacity (pass capacity=)"}


def simulate(model, n, times, seed=1, device="cpu", kind="auto", observe=None, engine=None, **engine_options):
    """The time course of n independent walkers started from the model's initial state: a TimeCourse holding the
    state at each of `times`.

    model    a NetModel, the path of a .net or .bngl file, or the name of an example model (ezgillespz.list_models());
             for a .bngl file BioNetGen writes the network and the file's own actions are not run (ezgillespz.bngl)
    n        number of walkers (independent trajectories)
    times    output times, non-decreasing, >= 0; a time 0 gives the initial state; a time listed twice is kept twice
    seed     the run's seed (an int >= 0); step k between output times uses its own seed derived from it, so the
             same (model, n, times, seed) gives the same walkers again, on the CPU and on an NVIDIA GPU alike
    device   "cpu" (every CPU thread) or "gpu"
    kind     the engine: "auto" (default: "generated" up to 130 reactions, "compact" above, on every device), or one of
             ezgillespz.ENGINES; ignored when engine= is given
    observe  None (every species) or a list of species and group names to keep; a group is the weighted sum its
             .net "groups" line defines. Narrowing it saves memory on large networks
    engine   an engine already built for this model (make_engine), to reuse its compiled kernel across calls
    **engine_options  passed to make_engine (capacity=, thin=, ...)

    If the model has no fixed-point scale yet, prepare(model) sets one first. The time course is refused if it would
    take more than 2 GiB (narrow it with observe=)."""
    from . import load_net, prepare, make_engine, NetModel
    if not isinstance(model, NetModel):
        model = load_net(model)
    n = int(n)
    if n < 1:
        raise ValueError("n: give at least one walker")
    seed = _inputs.check_seed(seed)
    times = _check_times(times)
    names, spc, grc = _columns(model, observe)
    is_int = not grc
    nbytes = len(times) * n * len(names) * (4 if is_int else 8)
    if nbytes > _MAX_BYTES:
        raise MemoryError("this time course would take %.1f GiB (%d times x %d walkers x %d columns); keep fewer "
                          "columns with observe=[...], or fewer times or walkers" % (nbytes / 2 ** 30, len(times), n,
                                                                                     len(names)))
    if getattr(model, "scale_bits", None) is None:
        prepare(model)
    if engine is None and kind == "auto":
        # the same kind on every device, so a seed gives the same walkers on the CPU and the GPU (make_engine's own
        # "auto" draws the line at 130 reactions on the CPU and 400 on the GPU)
        kind = "generated" if model.nr <= _AUTO_GENERATED_MAX else "compact"
    eng = engine if engine is not None else make_engine(model, kind, device, **engine_options)
    data = np.empty((len(times), n, len(names)), np.int32 if is_int else np.float64)
    scol, sidx = [c for c, _ in spc], [j for _, j in spc]
    gcol = [c for c, _ in grc]
    W = np.stack([model.groups[g] for _, g in grc], axis=1) if grc else None

    def record(i, X):
        row = data[i]                                   # (n, columns) view
        if spc:
            row[:, scol] = X[:, sidx]
        if grc:
            row[:, gcol] = X @ W

    X = np.ascontiguousarray(np.tile(np.asarray(model.x0, np.int32), (n, 1)))
    events, seconds, t_prev, k = 0.0, 0.0, 0.0, 0
    for i, t in enumerate(times):
        if t > t_prev:
            o = eng.segment(X, _inputs.step_seed(seed, k), t - t_prev)
            k += 1
            flag = o.get("flag")
            if flag is not None or (np.asarray(o["events"]) < 0).any():
                raise RuntimeError("simulate: %s between t = %g and t = %g (flag %r); no time course is returned"
                                   % (_FLAGS.get(flag, "a walker was flagged"), t_prev, t, flag))
            X = np.ascontiguousarray(o["X"], dtype=np.int32)
            events += float(np.asarray(o["events"], np.float64).sum())
            seconds += float(o.get("seconds", 0.0))
            t_prev = t
        record(i, X)
    return TimeCourse(times, names, data, events, seconds, model)
