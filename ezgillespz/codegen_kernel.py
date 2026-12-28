"""
Generated-code kernel for small networks: one Python function is written per model and compiled for
CPU and GPU. A walker's counts live in local variables (registers on the GPU), every propensity is
recomputed each event with the rate constants as literals, and there is no per-walker memory other
than the counts read at the start and written at the end.

Functional rate laws (BioNetGen functions of observables) give a fixed-point rate each event that is then
used like a rate constant. A rate expression of one or two observables is read from a table over their
values (built on the host in double precision); other expressions are evaluated in double precision in the
kernel, scaled and rounded.

Arithmetic and conventions are those of the other kernels: 64-bit fixed-point propensities
(BioNetGen falling-factorial form), exact integer choice of reaction, single-precision waiting time
accumulated in double precision, splitmix64 random numbers (two per event here).

Styles (all give the same walkers; _resolved_style picks one per target for style="auto"):
  stored               every propensity and running sum recomputed each event; the reaction is the number of running
                       sums at or below one random integer; a decision tree over the reaction index updates the state
  twopass              the total first, the running sums again; the compiler reduces it to "stored" (reference)
  tree                 "stored", with the selection fused into the update tree (O(log R) comparisons)
  blocked              block sums recomputed each event; select a block, then a reaction inside it
  incremental          propensities cached across events; only the fired reaction's dependents are recomputed
  incremental_chain    cached, selected by a residual chain (one nested branch per reaction: at most 96 reactions)
  incremental_blocked  cached, with cached block sums; a block, then a residual chain inside it
The cached styles do the least work per event but write out every firing's refresh, so their code, and Numba's
compile time, grow with the dependency graph (AUTO_CACHED_EDGES).

Cost per event grows with the number of reactions, and so does compile time (seconds up to about
100 reactions, about a minute at 350), so this kernel is for small networks.

guard=True (option, default off) adds an exact, integer-only guard against uint64 wrap (KNOWN_ISSUES #35): without
it, OVERFLOW is flagged when the total reaches 2^62 provided no propensity term or running sum reaches 2^64
(hypothesis H2); with it, OVERFLOW is flagged iff the true total reaches 2^62 or a count reaches 2^31 (with its condition (C) checked by the count line; counts=False drops that line and leaves (C) a
hypothesis). Walkers that are not flagged are the unguarded walker's bit for bit. See _guarded.
"""
import math, re, sys, time, warnings
import numpy as np
from . import _inputs
import numba as nb
from .species_kernel import seeds_for, U, F, T, GAMMA, M1, M2, S30, S27, S31, S32, S40, M32, UZERO, LIMIT, HALF, INV24, OVERFLOW, _nlog, make_nlog_clz
from .species_kernel import parallel_chunks, cpu_intrinsics
from . import species_kernel as _sk


def _term(model, q):
    """Source text for the fixed-point propensity of reaction q."""
    parts, prev, m = ["K%d" % q if model.rfun[q] < 0 else "kf%d" % model.rfun[q]], -1, 0
    for s in model.reactants[q]:                      # reactant lists are sorted, so repeats are adjacent
        m = m + 1 if s == prev else 0
        prev = s
        parts.append("U(x%d)" % s if m == 0 else "(U(x%d) - U(%d))" % (s, m))
    return " * ".join(parts)



def _block_reaction_lines(model, start, stop, ind, out):
    """Select inside one propensity block using residual rr."""
    pad = " " * ind
    out.append(pad + "j = %d" % start)
    if stop - start <= 1:
        return
    out.append(pad + "c = %s" % _term(model, start))
    for q in range(start + 1, stop):
        out.append(pad + "j += int(rr >= c)")
        if q < stop - 1:
            out.append(pad + "c += %s" % _term(model, q))


def _blocked_select_tree(model, blocks, lo, hi, ind, out):
    """Dispatch to the selected propensity block, then select/update only within it."""
    pad = " " * ind
    if hi - lo == 1:
        start, stop = blocks[lo]
        out.append(pad + ("rr = r - bc%d" % (lo - 1) if lo else "rr = r"))
        _block_reaction_lines(model, start, stop, ind, out)
        _update_tree(model, start, stop, ind, out)
        return
    mid = (lo + hi) // 2
    out.append(pad + "if b < %d:" % mid)
    _blocked_select_tree(model, blocks, lo, mid, ind + 4, out)
    out.append(pad + "else:")
    _blocked_select_tree(model, blocks, mid, hi, ind + 4, out)


AUTO_CACHED_EDGES = 256            # "auto": cached propensities only up to this many dependency edges (compile time)
GPU_CACHED_MARGIN = 0.8            # GPU "auto": cached propensities only if estimated below this fraction of the alternative

# instruction counts in SASS terms for _warp_costs: 64-bit multiply, add/subtract, compare; a divergent branch node
# (compare, branch, reconvergence); the two draws, the clock and the multiply-high, common to every style
_W_MUL, _W_ADD, _W_CMP, _W_NODE, _W_COMMON = 3, 2, 2, 4, 122


def _warp_costs(model, styles, block_size, lanes=32, warps=2, events=150, seed=12345):
    """Estimated instructions per warp step of the GPU styles in `styles`, from `warps` simulated warps of `lanes`
    walkers started at x0 (host Gillespie in floating point, a fixed seed, so the choice is deterministic). A warp
    executes every path that any of its active lanes takes, one after another: the decision trees' visited nodes,
    the residual chain up to the farthest lane in each block, and the refresh of every distinct fired reaction."""
    nr = model.nr
    D = np.zeros((nr, model.ns), np.int64)
    for q in range(nr):
        for p in range(model.sp[q], model.sp[q + 1]):
            D[q, model.si[p]] += model.sv[p]
    rng = np.random.default_rng(seed)
    L = lanes * warps                                    # all lanes advance together (one propensity call per step)
    X = np.tile(np.asarray(model.x0, np.int64), (L, 1))
    alive = np.ones(L, bool)
    trajs = [[] for _ in range(L)]
    for _ in range(events):
        A = model.propensities(X)
        cum = np.cumsum(A, axis=1)
        tot = cum[:, -1]
        alive &= tot > 0
        if not alive.any():
            break
        u = rng.random(L) * tot
        q = np.minimum((cum <= u[:, None]).sum(1), nr - 1)
        for l in np.nonzero(alive)[0]:
            trajs[l].append(int(q[l]))
        X[alive] += D[q[alive]]

    def tcost(q):
        c, prev, mm = _W_MUL * len(model.reactants[q]), -1, 0
        for s in model.reactants[q]:
            mm = mm + 1 if s == prev else 0
            prev = s
            c += _W_ADD if mm else 0
        return c

    def nodes(leaves, lo, hi):
        if hi - lo <= 1 or not leaves:
            return 0
        mid = (lo + hi) // 2
        return 1 + nodes([q for q in leaves if q < mid], lo, mid) + nodes([q for q in leaves if q >= mid], mid, hi)
    deps = _reaction_dependencies(model)
    nch = [int(model.sp[q + 1] - model.sp[q]) for q in range(nr)]
    blocks = [(q, min(q + block_size, nr)) for q in range(0, nr, block_size)]
    nb, blk = len(blocks), [q // block_size for q in range(nr)]
    allterms = sum(tcost(q) for q in range(nr))
    tot = dict((s, 0.0) for s in styles)
    steps = 0
    for w in range(warps):
        tw = trajs[w * lanes:(w + 1) * lanes]
        for k in range(max([len(t) for t in tw] + [0])):
            R = sorted({t[k] for t in tw if len(t) > k})
            if not R:
                continue
            steps += 1
            upd = sum(nch[q] for q in R)
            RB = sorted({blk[q] for q in R})
            if "stored" in tot:
                tot["stored"] += (_W_COMMON + allterms + (nr - 1) * _W_ADD + (nr - 1) * (_W_CMP + 1) +
                                  _W_NODE * nodes(R, 0, nr) + upd)
            if "blocked" in tot:
                c = _W_COMMON + allterms + (nr - 1) * _W_ADD + (nb - 1) * (_W_CMP + 1) + _W_NODE * nodes(RB, 0, nb)
                for b in RB:
                    a, z = blocks[b]
                    c += (_W_ADD + sum(tcost(q) for q in range(a, z)) + (z - a - 1) * (_W_CMP + 1 + _W_ADD) +
                          _W_NODE * nodes([q for q in R if a <= q < z], a, z))
                tot["blocked"] += c + upd
            if "incremental_blocked" in tot:
                c = _W_COMMON + (nb - 1) * _W_ADD + (nb - 1) * (_W_CMP + 1) + _W_NODE * nodes(RB, 0, nb)
                for b in RB:
                    a, z = blocks[b]
                    far = max(q for q in R if a <= q < z)
                    c += _W_ADD + (min(far + 1, z - 1) - a) * (_W_CMP + 3 + _W_ADD)
                for q in R:
                    ds = deps[q]
                    c += nch[q] + sum(tcost(d) for d in ds) + 2 * len(ds) * _W_ADD + 2 * len({blk[d] for d in ds}) * _W_ADD
                tot["incremental_blocked"] += c
    return dict((s, v / max(steps, 1)) for s, v in tot.items())


def _resolved_style(model, style, block_size, target=None):
    if style == "auto":
        # Generated incremental refresh duplicates a model-specific refresh
        # body at each firing leaf.  Reaction count alone is therefore a poor
        # predictor of compile size: a dense 60-reaction dependency graph can
        # generate more IR than a sparse 100-reaction one.  Gate the cached
        # style by both dimensions; fall back to the compact generated forms
        # when dependency fan-out would make compilation/code size explode.
        dep_edges = None
        if not model.has_functions and model.nr <= 2000:
            dep_edges = sum(len(x) for x in _reaction_dependencies(model))
        if target == "cpu":
            # Cached propensities do the least work per event, but every firing's refresh is written out and Numba's
            # compile time grows steeply with it. Measured under Numba: erk_activation (65 reactions,
            # 442 dependency edges) 35 s with the cached chain against 8 s with "tree"; sir_ring_20 (120, 760) 94 s
            # with cached blocks against 18 s; a 98-reaction network with 1597 edges 123 s. A weighted-ensemble
            # rescale recompiles. So "auto" caches only small dependency graphs (AUTO_CACHED_EDGES); for long runs
            # pass style="incremental_chain" or "incremental_blocked", whose events are faster (C versions on one
            # core, ns per event: ERK 17.1 against 47.9 for "tree", sir_ring_20 21.5 against 52.6).
            if dep_edges is not None and model.nr <= 96 and dep_edges <= AUTO_CACHED_EDGES:
                style = "incremental_chain"
            elif model.nr <= 160:
                style = "tree"
            else:
                style = "blocked"
        elif target == "gpu":
            # Cached propensities have the same order of persistent register state as the cumulative selector up to
            # ~80 reactions and avoid almost all propensity recomputation, but on a GPU the refresh of each reaction
            # fired in a warp runs one after another. Whether that pays depends on how many different reactions a
            # warp fires per step, a property of the dynamics: _warp_costs estimates it from simulated warps, and the
            # cached form is chosen only when clearly cheaper. Estimated instructions per warp step, against
            # "stored": ExMISA 1.95x (about 8 different reactions per step), ERK 0.41x, sir_ring_20 0.25x (about 2).
            # The compile-time budget of the CPU (AUTO_CACHED_EDGES) applies here too.
            style = "stored" if model.nr <= 32 else "blocked"
            if dep_edges is not None and model.nr <= 80 and dep_edges <= AUTO_CACHED_EDGES:
                bs = block_size if block_size is not None else 8
                est = _warp_costs(model, (style, "incremental_blocked"), bs)
                if est["incremental_blocked"] < GPU_CACHED_MARGIN * est[style]:
                    style = "incremental_blocked"
        else:
            style = "stored" if model.nr <= 32 else "blocked"
    if block_size is None:
        # Keep the number of live block sums modest without recomputing too
        # many propensities in the chosen block.
        # Empirically tuned on the bundled 65/120/240-reaction models.
        # Keeping about 8 block totals live strikes a better balance between
        # register pressure and recomputing the chosen block.
        if model.nr <= 80:
            block_size = 8
        elif model.nr <= 160:
            block_size = 16
        else:
            block_size = 32
    return style, int(block_size)

def _emit_update(model, q, ind, out):
    """Emit the state update for one reaction."""
    pad = " " * ind
    ups = ["x%d += %d" % (model.si[p], model.sv[p]) for p in range(model.sp[q], model.sp[q + 1])]
    out += [pad + u for u in (ups or ["pass"])]


def _cumulative_select_update_tree(model, lo, hi, ind, out):
    """Select from already-computed cumulative c<q> values and update directly.

    This fuses reaction selection with the update tree: O(log R) comparisons on
    scalar CPUs instead of R-1 branchless comparisons followed by another tree.
    """
    pad = " " * ind
    if hi - lo == 1:
        _emit_update(model, lo, ind, out)
        return
    mid = (lo + hi) // 2
    out.append(pad + "if r < c%d:" % (mid - 1))
    _cumulative_select_update_tree(model, lo, mid, ind + 4, out)
    out.append(pad + "else:")
    _cumulative_select_update_tree(model, mid, hi, ind + 4, out)


def _update_tree(model, lo, hi, ind, out):
    """Decision tree on j over reactions lo..hi-1; leaves apply the stoichiometry."""
    pad = " " * ind
    if hi - lo == 1:
        _emit_update(model, lo, ind, out)
        return
    mid = (lo + hi) // 2
    out.append(pad + "if j < %d:" % mid)
    _update_tree(model, lo, mid, ind + 4, out)
    out.append(pad + "else:")
    _update_tree(model, mid, hi, ind + 4, out)


def _reaction_dependencies(model):
    """Reactions whose propensity can change after each fired reaction."""
    by_species = [set() for _ in range(model.ns)]
    for q in range(model.nr):
        for c in set(model.reactants[q]):
            by_species[c].add(q)
    out = []
    for q in range(model.nr):
        changed = {int(model.si[p]) for p in range(model.sp[q], model.sp[q + 1])}
        dep = set()
        for c in changed:
            dep.update(by_species[c])
        out.append(tuple(sorted(dep)))
    return out


def _incremental_leaf(model, q, deps, ind, out):
    """Apply q and refresh only propensities that depend on changed counts."""
    _emit_update(model, q, ind, out)
    pad = " " * ind
    ds = deps[q]
    if not ds:
        return
    out.append(pad + "tot -= (%s)" % " + ".join("a%d" % r for r in ds))
    for r in ds:
        out.append(pad + "a%d = %s" % (r, _term(model, r)))
    out.append(pad + "tot += (%s)" % " + ".join("a%d" % r for r in ds))


def _incremental_block_leaf(model, q, deps, block_of, ind, out):
    """Apply q and maintain cached propensities, block totals, and total."""
    _emit_update(model, q, ind, out)
    pad = " " * ind
    ds = deps[q]
    if not ds:
        return
    groups = {}
    for r in ds:
        groups.setdefault(block_of[r], []).append(r)
    all_old = " + ".join("a%d" % r for r in ds)
    out.append(pad + "tot -= (%s)" % all_old)
    for b, rs in groups.items():
        out.append(pad + "bs%d -= (%s)" % (b, " + ".join("a%d" % r for r in rs)))
    for r in ds:
        out.append(pad + "a%d = %s" % (r, _term(model, r)))
    all_new = " + ".join("a%d" % r for r in ds)
    out.append(pad + "tot += (%s)" % all_new)
    for b, rs in groups.items():
        out.append(pad + "bs%d += (%s)" % (b, " + ".join("a%d" % r for r in rs)))


def _incremental_block_chain(model, q, stop, deps, block_of, ind, out):
    pad = " " * ind
    if q == stop - 1:
        _incremental_block_leaf(model, q, deps, block_of, ind, out)
        return
    out.append(pad + "if rr < a%d:" % q)
    _incremental_block_leaf(model, q, deps, block_of, ind + 4, out)
    out.append(pad + "else:")
    out.append(pad + "    rr -= a%d" % q)
    _incremental_block_chain(model, q + 1, stop, deps, block_of, ind + 4, out)


def _incremental_block_dispatch(model, blocks, deps, block_of, lo, hi, ind, out):
    pad = " " * ind
    if hi - lo == 1:
        start, stop = blocks[lo]
        out.append(pad + ("rr = r - bc%d" % (lo - 1) if lo else "rr = r"))
        _incremental_block_chain(model, start, stop, deps, block_of, ind, out)
        return
    mid = (lo + hi) // 2
    out.append(pad + "if b < %d:" % mid)
    _incremental_block_dispatch(model, blocks, deps, block_of, lo, mid, ind + 4, out)
    out.append(pad + "else:")
    _incremental_block_dispatch(model, blocks, deps, block_of, mid, hi, ind + 4, out)


def _incremental_chain(model, deps, q, stop, ind, out):
    """Residual-propensity chain; CPU-only experiment for cached propensities."""
    pad = " " * ind
    if q == stop - 1:
        _incremental_leaf(model, q, deps, ind, out)
        return
    out.append(pad + "if r < a%d:" % q)
    _incremental_leaf(model, q, deps, ind + 4, out)
    out.append(pad + "else:")
    out.append(pad + "    r -= a%d" % q)
    _incremental_chain(model, deps, q + 1, stop, ind + 4, out)


def _incremental_update_tree(model, deps, lo, hi, ind, out):
    pad = " " * ind
    if hi - lo == 1:
        _incremental_leaf(model, lo, deps, ind, out)
        return
    mid = (lo + hi) // 2
    out.append(pad + "if j < %d:" % mid)
    _incremental_update_tree(model, deps, lo, mid, ind + 4, out)
    out.append(pad + "else:")
    _incremental_update_tree(model, deps, mid, hi, ind + 4, out)


def _function_lines(model, det=False):
    """Each event: every functional rate as a fixed-point integer kf<k>.
    An expression of one or two observables is looked up in the model's table (FT) by the observables' values;
    beyond the table (an observable below zero included: weights may be negative), and for other expressions, the
    observables and functions are evaluated in double precision
    and the value is scaled and rounded (zero if negative or undefined)."""
    if not model.has_functions:
        return []

    def obs_int(o):
        w = model.obs_w[o]
        terms = ["x%d" % s if w[s] == 1 else "%d * x%d" % (w[s], s) for s in np.nonzero(w)[0]]
        return " + ".join(terms) if terms else "0"

    def obs_src(o):
        return "float(%s)" % obs_int(o)

    def scaled(k, pad):
        return [pad + "g%d = g%d * FSCALE" % (k, k),
                pad + "kf%d = LIMIT if g%d >= FLIM else (U(g%d + 0.5) if g%d > 0.0 else UZERO)" % (k, k, k, k)]
    computed = [k for k in range(model.nfn) if model.ft_obs[k] < 0]
    L = ["        " + l for l in model.rate_code(computed, obs_src, det)]
    for k in computed:
        L += scaled(k, "        ")
    for k in range(model.nfn):
        if model.ft_obs[k] < 0:
            continue
        if model.ft_obs2[k] < 0:
            L += ["        q%d = %s" % (k, obs_int(model.ft_obs[k])),
                  "        if 0 <= q%d < %d:" % (k, model.ft_len[k]),
                  "            kf%d = FT[%d + q%d]" % (k, model.ft_off[k], k),
                  "        else:"]
        else:
            L += ["        q%d = %s" % (k, obs_int(model.ft_obs[k])),
                  "        r%d = %s" % (k, obs_int(model.ft_obs2[k])),
                  "        if 0 <= q%d < %d and 0 <= r%d < %d:" % (k, model.ft_len[k], k, model.ft_len2[k]),
                  "            kf%d = FT[%d + q%d * %d + r%d]" % (k, model.ft_off[k], k, model.ft_len2[k], k),
                  "        else:"]
        L += ["            " + l for l in model.rate_code([k], obs_src, det)] + scaled(k, "            ")
    for k in range(model.nfn):
        L += ["        if kf%d >= LIMIT:" % k, "            ev = OVERFLOW", "            break"]
    return L


def walker_source(model, style="auto", block_size=None, native_mulhi=False, guard=False, counts=True, det=False):
    """The walker's Python source. det: functional rates' transcendental functions and powers by nf.dmath (the CPU and
    CUDA engines' setting; see make_walker)."""
    style, block_size = _resolved_style(model, style, block_size)
    src = _plain_source(model, style, block_size, native_mulhi, det)
    return _guarded(model, style, src, counts)[0] if guard else src


def _plain_source(model, style, block_size=None, native_mulhi=False, det=False):
    if model.nr == 0:                                  # sweep 1 Dec K4: a RecursionError from the selection tree
        raise ValueError("%s has no reactions: the generated kernel needs at least one (the compact and species-centred "
                         "kernels return x0)" % model.name)
    if block_size is None:
        if model.nr <= 80:
            block_size = 8
        elif model.nr <= 160:
            block_size = 16
        else:
            block_size = 32
    ns, nr = model.ns, model.nr
    L = ["def walker(X, i, s, tau, FT):"]
    L += ["    x%d = X[i, %d]" % (k, k) for k in range(ns)]
    L += ["    t = T(0.0)", "    ev = 0", "    mx = UZERO"]
    deps = None
    if style in ("incremental", "incremental_chain", "incremental_blocked"):
        if model.has_functions:
            raise ValueError("incremental generated style does not support functional rate laws")
        deps = _reaction_dependencies(model)
        L += ["    a%d = %s" % (q, _term(model, q)) for q in range(nr)]
        if style == "incremental_blocked":
            blocks = [(q, min(q + block_size, nr)) for q in range(0, nr, block_size)]
            block_of = [q // block_size for q in range(nr)]
            for bi, (a, b_) in enumerate(blocks):
                L.append("    bs%d = %s" % (bi, " + ".join("a%d" % q for q in range(a, b_))))
            L += ["    tot = UZERO"] + ["    tot += bs%d" % bi for bi in range(len(blocks))]
        else:
            L += ["    tot = UZERO"] + ["    tot += a%d" % q for q in range(nr)]
    L += ["    while True:"]
    L += _function_lines(model, det)
    if style in ("stored", "tree"):
        for q in range(nr):
            L.append("        c%d = %s%s" % (q, "" if q == 0 else "c%d + " % (q - 1), _term(model, q)))
        L.append("        tot = c%d" % (nr - 1))
    elif style == "blocked":
        blocks = [(q, min(q + block_size, nr)) for q in range(0, nr, block_size)]
        for bi, (a, b_) in enumerate(blocks):
            expr = " + ".join(_term(model, q) for q in range(a, b_)) or "UZERO"
            # Store only cumulative block totals.  Keeping both bs<k> and bc<k>
            # needlessly extends the live range of one uint64 per block on GPUs.
            if bi == 0:
                L.append("        bc0 = %s" % expr)
            else:
                L.append("        bc%d = bc%d + (%s)" % (bi, bi - 1, expr))
        L.append("        tot = bc%d" % (len(blocks) - 1))
    elif style in ("incremental", "incremental_chain", "incremental_blocked"):
        pass
    else:
        L.append("        tot = UZERO")
        L += ["        tot += %s" % _term(model, q) for q in range(nr)]
    L += ["        if tot == UZERO:", "            break",
          "        if tot >= LIMIT:", "            ev = OVERFLOW", "            break",
          "        if tot > mx:", "            mx = tot"]
    for name in ("z1", "z2"):
        L += ["        s = s + GAMMA", "        z = s", "        z = (z ^ (z >> S30)) * M1",
              "        z = (z ^ (z >> S27)) * M2", "        %s = z ^ (z >> S31)" % name]
    L += ["        t = t + T(nlog(z1 >> S40) / (F(tot) * INVS))",
          "        if t > tau:", "            break"]
    if native_mulhi:
        L += ["        r = mulhi(z2, tot)"]
    else:
        L += ["        zl = z2 & M32", "        zh = z2 >> S32", "        tl = tot & M32", "        th = tot >> S32",
              "        ll = zl * tl", "        lh = zl * th", "        hl = zh * tl",
              "        r = zh * th + (lh >> S32) + (hl >> S32) + (((ll >> S32) + (lh & M32) + (hl & M32)) >> S32)"]
    L += ["        j = 0"]
    if style == "stored":
        L += ["        j += int(r >= c%d)" % q for q in range(nr - 1)]
        _update_tree(model, 0, nr, 8, L)
    elif style == "tree":
        _cumulative_select_update_tree(model, 0, nr, 8, L)
    elif style == "blocked":
        L += ["        b = 0"]
        L += ["        b += int(r >= bc%d)" % bi for bi in range(len(blocks) - 1)]
        _blocked_select_tree(model, blocks, 0, len(blocks), 8, L)
    elif style == "incremental":
        L += ["        c = a0"]
        for q in range(1, nr):
            L += ["        j += int(r >= c)"]
            if q < nr - 1:
                L += ["        c += a%d" % q]
        _incremental_update_tree(model, deps, 0, nr, 8, L)
    elif style == "incremental_chain":
        _incremental_chain(model, deps, 0, nr, 8, L)
    elif style == "incremental_blocked":
        # Rebuild only a handful of cumulative block totals; the block sums
        # themselves are maintained incrementally with the propensities.
        for bi in range(len(blocks)):
            if bi == 0:
                L.append("        bc0 = bs0")
            else:
                L.append("        bc%d = bc%d + bs%d" % (bi, bi - 1, bi))
        L += ["        b = 0"]
        L += ["        b += int(r >= bc%d)" % bi for bi in range(len(blocks) - 1)]
        _incremental_block_dispatch(model, blocks, deps, block_of, 0, len(blocks), 8, L)
    else:
        L.append("        c = UZERO")
        for q in range(nr - 1):
            L += ["        c += %s" % _term(model, q), "        j += int(r >= c)"]
        _update_tree(model, 0, nr, 8, L)
    L += ["        ev += 1"]
    L += ["    X[i, %d] = x%d" % (k, k) for k in range(ns)]
    L += ["    return s, ev, mx"]
    return "\n".join(L)


def make_walker(model, style="auto", nlog=None, block_size=None, mulhi=None, guard=False, counts=True, det=False,
                djit=None, dkey="cpu"):
    """The plain-Python walker for this model at its current fixed-point scale (rate constants are literals).
    nlog: the clock's waiting-time function compiled for the target (default: for the CPU). guard, counts: the wrap
    guard (module docstring); its bounds are literals too (L<q>, T<s>, X<q>, XG<q>_<j>, M31). mulhi: native mulhi fn.
    det: functional rates by nf.dmath (IEEE + - * / only) instead of libm / libdevice, so CPU and GPU compute the same
    bits; djit compiles dmath for the target (default: njit for the CPU), cached under dkey."""
    if guard and style == "auto":
        style, block_size = "stored", None
    else:
        style, block_size = _resolved_style(model, style, block_size)
    env = {"math": math, "F": F, "T": T, "U": U, "I64": np.int64, "GAMMA": GAMMA, "M1": M1, "M2": M2, "S30": S30, "S27": S27, "S31": S31,
           "S32": S32, "S40": S40, "M32": M32, "UZERO": UZERO, "LIMIT": LIMIT, "HALF": HALF, "INV24": INV24,
           "OVERFLOW": OVERFLOW, "INVS": F(2.0 ** -model.scale_bits),
           "FSCALE": float(model.fscale), "FLIM": 4.0e18, "NAN": math.nan, "INF": math.inf,
           "nlog": nlog if nlog is not None else nb.njit(_nlog)}
    if det and model.has_functions:
        from .nf import dmath
        env.update(dmath.compiled(djit if djit is not None else nb.njit(error_model="numpy"), dkey))
    for q in range(model.nr):
        env["K%d" % q] = U(int(model.K[q]))
    native_mulhi = mulhi is not None
    src = _plain_source(model, style, block_size, native_mulhi, det)
    if mulhi is not None:
        env["mulhi"] = mulhi
    if guard:
        src, lits = _guarded(model, style, src, counts)
        env.update({k: U(v) for k, v in lits.items()})
        env["M31"] = U(_M31)
    try:
        exec(src, env)
    except SyntaxError as e:                      # IndentationError: Python allows at most 100 nested blocks
        if "indentation" not in str(e):
            raise
        raise ValueError("style %r with %d reactions (block_size %s) nests more than Python's 100 levels; "
                         "use style='incremental_blocked' with a block_size well under 90, or 'tree' / 'blocked'"
                         % (style, model.nr, block_size)) from None
    fn = env["walker"]
    fn.__ezg_src__ = src                       # so the Metal backend can read the source back
    fn.__ezg_env__ = {k: v for k, v in env.items() if k not in ("walker", "mulhi")}
    return fn



# ----------------------------------------------------------------------------- the wrap guard (guard=True)
# Prototype wrapguard 3 (16 Oct 2026; desktop check 94 PASS / 0 FAIL).
# One uint64 accumulator h per event and one compare, placed before `if tot == UZERO` (a total that wrapped to exactly 0
# would otherwise end the walker as if absorbed). Every line ORs into h a value whose bits 62-63 are set iff a true
# quantity crossed its bound, by one fact: for u, v < 2^62, u - v (mod 2^64) has bit 63 set iff v > u, and is < 2^62
# otherwise.
#   per species   constant-rate channels on ONE species (K x, K x (x-1), K (x)_m) grow with x: one literal T_s (the
#                 smallest, over them, largest count whose term is <= 2^62 - 1, in Python integers) and h |= T_s - U(x_s)
#   per channel   several species: the integer count a_q (no K), exact (a pair) or by a 31-bit split of the true product
#                 per further single count (hi >= 2^31 iff the product is >= 2^62), then h |= L_q - a_q, L_q = (2^62-1)//K_q;
#                 gate G1: a chain with two or more splits ORs its split words in only if every count >= 1
#   functional    kf x (order 1): kf < 2^62 (the function guard), the same split
#   fallback      two or more pairs, m >= 3 among others, functional order >= 2: checked 128-bit products (four-limb
#                 mulhi), counted only if every x_j >= m_j (and kf != 0: gate G2)
#   running sums  h |= c_q for q = 2, 5, 8, ...: with every term < 2^62, a partial below 2^62 plus three terms cannot wrap
#   count line    (counts=True) h |= M31 - U(x_s) for every species an event can change and no T_s line bounds: the count
#                 locals are int64, so a count can pass 2^31 - 1 within a segment (the int32 store would truncate it)
# Terms are computed as K_q * a_q (the unguarded walker: ((K_q * U(x)) * U(y)) ...): multiplication mod 2^64 is
# associative and commutative, so every partial sum, and every walker that is not flagged, is the unguarded one's.
_LIM1 = (1 << 62) - 1                   # the largest admissible term
_M31 = (1 << 31) - 1


def _ff(x, m):
    """(x)_m = x (x-1) ... (x-m+1) in Python integers (0 if x < m)."""
    p = 1
    for k in range(m):
        p *= max(x - k, 0)
    return p


def _xmax(K, m):
    """The largest x >= 0 with K (x)_m <= 2^62 - 1 (K >= 1, m >= 1); (x)_m is 0 for x < m and increasing above."""
    lo, hi = m - 1, 1 << 32                                    # counts are int32 (< 2^31)
    if K * _ff(hi, m) <= _LIM1:
        return hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if K * _ff(mid, m) <= _LIM1:
            lo = mid
        else:
            hi = mid
    return lo


def _groups(model, q):
    """[(species, multiplicity)] of channel q, in the generator's order (reactant lists are sorted)."""
    out = []
    for s in model.reactants[q]:
        if out and out[-1][0] == s:
            out[-1][1] += 1
        else:
            out.append([s, 1])
    return [tuple(g) for g in out]


def _fall(s, m):
    return " * ".join(["U(x%d)" % s] + ["(U(x%d) - U(%d))" % (s, k) for k in range(1, m)])


def _split(a, x, acc="h"):
    """a_new = a * x with a < 2^62 exact and x a count (< 2^31): acc gets bit 63 iff the true product is >= 2^62."""
    return ["        hi = (%s >> S31) * %s + (((%s & M31) * %s) >> S31)" % (a, x, a, x),
            "        %s |= M31 - hi" % acc,
            "        %s = %s * %s" % (a, a, x)]


def _channel_lines(model, q, lits, tsp):
    """(lines that compute a_q and update h for channel q, the term expression); literals go to lits, per-species
    bounds of single-species constant-rate channels to tsp (those keep the unguarded term text)."""
    gs = _groups(model, q)
    order = sum(m for _, m in gs)
    func = model.rfun[q] >= 0
    Kname = "kf%d" % model.rfun[q] if func else "K%d" % q
    if order == 0:
        return [], Kname                                       # K < 2^62 (set_scale; kf: the function guard)
    K = None if func else int(model.K[q])
    if not func and K == 0:
        return [], "%s * %s" % (Kname, " * ".join(_fall(s, m) for s, m in gs))   # a zero constant: term 0
    a = "a%d" % q
    if not func and len(gs) == 1:
        s, m = gs[0]
        tsp[s] = min(tsp.get(s, 1 << 32), _xmax(K, m))
        return [], _term(model, q)
    if not func:
        if order <= 2:                                         # a pair: a < 2^62 exact
            lits["L%d" % q] = _LIM1 // K
            return (["        %s = %s" % (a, " * ".join(_fall(s, m) for s, m in gs)), "        h |= L%d - %s" % (q, a)],
                    "%s * %s" % (Kname, a))
        big = [g for g in gs if g[1] >= 2]
        if all(m <= 2 for _, m in gs) and len(big) <= 1:      # one pair at most, the rest single counts: split chain
            rest = [g for g in gs if g[1] == 1]
            first = big[0] if big else rest.pop(0)
            L = []
            if first[1] == 1 and rest:
                s2 = rest.pop(0)[0]
                L.append("        %s = U(x%d) * U(x%d)" % (a, first[0], s2))
            else:
                L.append("        %s = %s" % (a, _fall(*first)))
            acc = "wgg%d" % q if len(rest) >= 2 else "h"       # G1 (g<k> is _function_lines' name)
            if acc != "h":
                L.append("        %s = UZERO" % acc)
            for s, _ in rest:
                L += _split(a, "U(x%d)" % s, acc)
            if acc != "h":
                L.append("        h |= %s * U(%s)" % (acc, " & ".join("int(x%d >= 1)" % s for s, _ in gs)))
            lits["L%d" % q] = _LIM1 // K
            L.append("        h |= L%d - %s" % (q, a))
            return L, "%s * %s" % (Kname, a)
    elif order == 1:                                           # kf x
        s = gs[0][0]
        return ["        %s = %s" % (a, Kname)] + _split(a, "U(x%d)" % s), a
    L = []                                                     # fallback: checked 128-bit products, gated on the counts
    nbig = 0
    for j, (s, m) in enumerate(gs):
        L.append("        g%d_%d = %s" % (q, j, _fall(s, m)))
        if m >= 3:
            lits["XG%d_%d" % (q, j)] = _xmax(1, m)
            # the first species with m >= 3 sets ovf, every later one ORs into it (KNOWN_ISSUES #47: an
            # assignment here let the second test erase the first, so a wrapped factorial went unflagged)
            L.append("        ovf_%d %s int(U(x%d) > XG%d_%d)" % (q, "|=" if nbig else "=", s, q, j))
            nbig += 1
    if not any(m >= 3 for _, m in gs):
        L.append("        ovf_%d = 0" % q)
    L.append("        p%d = %s" % (q, Kname))
    for j in range(len(gs)):
        g, p = "g%d_%d" % (q, j), "p%d" % q
        L += ["        hl = (%s >> S32) * (%s & M32)" % (p, g), "        lh = (%s & M32) * (%s >> S32)" % (p, g),
              "        ll = (%s & M32) * (%s & M32)" % (p, g),
              "        hi = (%s >> S32) * (%s >> S32) + (hl >> S32) + (lh >> S32) + (((ll >> S32) + (hl & M32) + (lh & M32)) >> S32)" % (p, g),
              "        %s = %s * %s" % (p, p, g),
              "        ovf_%d |= int(hi != UZERO) | int(%s >= LIMIT)" % (q, p)]
    gate = ["int(x%d >= %d)" % (s, m) for s, m in gs]           # the term is 0 iff some x < m (test the counts)
    if func:
        gate.insert(0, "int(%s != UZERO)" % Kname)              # G2
    L.append("        h |= LIMIT * U(ovf_%d & %s)" % (q, " & ".join(gate)))
    return L, "p%d" % q


def _gain(model):
    """species_kernel.max_gain, kept on the model (the stoichiometry does not change with the scale)."""
    g = getattr(model, "_max_gain", None)
    if g is None:
        g = model._max_gain = _sk.max_gain(model)
    return g


def flagged_segment(segment):
    """Wrap an engine's segment(X, ...) so that its result carries what CpuEngineG.segment's does: walkers whose int32
    counts wrapped are flagged "count" (species_kernel.count_wraps, exact: audit 1 Dec 2026 A2) and out["flag"] names
    the failure (A3). For the generated kernel's forks (codegen_params' GP engines, codegen_timevar's GT engines),
    which count in int64 and store int32 as CpuEngineG does; they had neither (review of 6 Dec 2026)."""
    import functools

    @functools.wraps(segment)
    def run(self, X, *args, **kw):
        try:
            X0 = np.asarray(X)
            x0max = (X0.max(axis=1) if X0.ndim == 2 and X0.shape[0] and X0.shape[1]
                     else np.zeros(len(X0) if X0.ndim else 0, np.int64))
        except (TypeError, ValueError):
            x0max = None                                  # segment's own argument check reports it
        out = segment(self, X, *args, **kw)
        EV = out["events"]
        if x0max is not None and len(EV):
            _sk.count_wraps(x0max, out["X"], EV, _gain(self.m))
        out["flag"] = _sk.flag_of(EV)
        return out
    return run


def _changing_species(model):
    """Species whose count an event can change (a nonzero net stoichiometry entry): only those can leave int32."""
    sp, si, sv = np.asarray(model.sp), np.asarray(model.si), np.asarray(model.sv)
    return sorted({int(si[k]) for k in range(len(si)) if int(sv[k]) != 0})


def _guarded(model, style, src, counts=True):
    """(the guarded source, its literals) from the unguarded source: the term lines c0 .. tot are replaced."""
    if style != "stored":
        raise NotImplementedError("codegen_kernel: guard=True needs the stored style (the default)")
    lits, tsp, tlines = {}, {}, set()
    L = src.split("\n")
    # Promote count locals to int64 explicitly: Numba already widens `x += dv` to int64, whereas MSL
    # keeps `x = X[i, k]` as int32 and would wrap 2^31 - 1 + 1 to -2^31, bypassing M31 - U(x).
    for k in range(model.ns):
        old_load = "    x%d = X[i, %d]" % (k, k)
        if old_load in L:
            L[L.index(old_load)] = "    x%d = I64(X[i, %d])" % (k, k)
    i0 = L.index("        c0 = %s" % _term(model, 0))
    i1 = L.index("        tot = c%d" % (model.nr - 1))
    body = ["        h = UZERO"]
    chan = [_channel_lines(model, q, lits, tsp) for q in range(model.nr)]
    for s in sorted(tsp):
        if tsp[s] < (1 << 31):                                 # an int32 count cannot pass 2^31 - 1: no line needed
            lits["T%d" % s] = tsp[s]
            body.append("        h |= T%d - U(x%d)" % (s, s))
            tlines.add(s)
    if counts:
        body += ["        h |= M31 - U(x%d)" % s for s in _changing_species(model) if s not in tlines]
    for q in range(model.nr):
        pre, term = chan[q]
        body += pre
        body.append("        c%d = %s%s" % (q, "" if q == 0 else "c%d + " % (q - 1), term))
        if q % 3 == 2:
            body.append("        h |= c%d" % q)
    body.append("        tot = c%d" % (model.nr - 1))
    body += ["        if h >= LIMIT:", "            ev = OVERFLOW", "            break"]
    L[i0:i1 + 1] = body
    return "\n".join(L), lits


_CACHE = {}


_WIN_STACK_MAX = (256 << 20) - 1


def _stack_bytes(stack_mb, platform=None):
    size = int(stack_mb) << 20
    if (sys.platform if platform is None else platform) == "win32":
        size = min(size, _WIN_STACK_MAX & ~0xFFFF)
    return size


def _on_big_stack(fn, big=None, stack_mb=255):
    from ._deep import deep_recursion
    with deep_recursion():                         # numba's SSA pass recurses along the walker's chain of blocks
        return _run_big_stack(fn, big, stack_mb)


def _run_big_stack(fn, big, stack_mb):
    if not (sys.platform == "win32" if big is None else big):
        return fn()
    import threading
    out = {}

    def target():
        try:
            out["value"] = fn()
        except BaseException as e:
            out["error"] = e
    old = threading.stack_size(_stack_bytes(stack_mb))
    try:
        t = threading.Thread(target=target, name="ezgillespz-compile")
        t.start()
    finally:
        threading.stack_size(old)
    t.join()
    if "error" in out:
        raise out["error"]
    return out.get("value")


def _key(model, style, backend, block_size=None, native_mulhi=False, native_clz=False, guard=False, counts=True,
         det=False):
    ft_sig = ()
    if backend != "cpu" and getattr(model, "has_functions", False):
        import hashlib
        ft_sig = (hashlib.blake2b(np.ascontiguousarray(model.FT, np.uint64).tobytes(), digest_size=16).digest(),)
    clk_sig = ()
    if backend == "metal":
        from . import species_kernel as sk
        clk_sig = (sk.CLOCK,)
    return (backend, style, block_size, bool(native_mulhi), bool(native_clz), bool(guard), bool(counts), model.scale_bits,
            walker_source(model, style, block_size, native_mulhi, guard, counts, det), model.K.tobytes()) + ft_sig + clk_sig


_SIMD = {}


# ----------------------------------------------------------------------------- Metal direct MSL generators
def _metal_agx_clock_defs():
    from ._py2msl import agx_nlog_msl_helpers, agx_clock_msl_helpers
    return agx_nlog_msl_helpers() + agx_clock_msl_helpers(u64_to_f32=True, fast_ticks=True)


def _coalesce_stoich_groups(model):
    """Merge adjacent reactions with identical net stoichiometry (bit-exact for choice & state updates)."""
    groups = []
    for q in range(model.nr):
        net = {}
        for p in range(model.sp[q], model.sp[q + 1]):
            v = int(model.sv[p])
            if v != 0:
                s = int(model.si[p])
                net[s] = net.get(s, 0) + v
        st = tuple(sorted((s, v) for s, v in net.items() if v != 0))
        if groups and groups[-1][0] == st:
            groups[-1][1].append(q)
        else:
            groups.append((st, [q]))
    return groups


def _emit_small_update_msl(ns, groups, c_names, pad, x_is_long=False):
    """Return (const_decls, update_lines) for small Metal kernels.
    Uses branchless arithmetic for ns<=4, ng<=8; branchless binary-search + packed int8 ulong table
    for ns<=8 with |dv|<=127; and fused binary decision tree otherwise."""
    ng = len(groups)
    ct = "long" if x_is_long else "int"
    if ns <= 4 and ng <= 8:
        out = [f"{pad}uint j = 0u;"]
        for gi in range(ng - 1):
            out.append(f"{pad}j += (uint)(r >= {c_names[gi]});")
        for s in range(ns):
            terms = []
            for gi, (st, _) in enumerate(groups):
                dv = sum(v for sp, v in st if sp == s)
                if dv == 1:
                    terms.append(f"({ct})(j == {gi}u)")
                elif dv == -1:
                    terms.append(f"-({ct})(j == {gi}u)")
                elif dv != 0:
                    terms.append(f"({dv}{'L' if x_is_long else ''} * ({ct})(j == {gi}u))")
            if terms:
                out.append(f"{pad}x{s} += " + " + ".join(terms) + ";")
        return [], out

    can_pack = ns <= 8 and all(-128 <= v <= 127 for st, _ in groups for _, v in st)
    if can_pack:
        st_words = []
        for st, _ in groups:
            w = 0
            for s, v in st:
                w |= (v & 0xFF) << (8 * s)
            st_words.append(f"0x{w:016X}UL")
        decls = [f"constant ulong ST_PACK[{ng}] = {{{', '.join(st_words)}}};"]

        def bsel(lo, hi):
            if hi - lo == 1:
                return f"{lo}u"
            mid = (lo + hi) // 2
            return f"((r < {c_names[mid - 1]}) ? {bsel(lo, mid)} : {bsel(mid, hi)})"

        out = [f"{pad}uint j = {bsel(0, ng)};", f"{pad}ulong _st = ST_PACK[j];"]
        for s in range(ns):
            if any(sp == s for st, _ in groups for sp, _ in st):
                sh = f"(_st >> {8 * s}u)" if s > 0 else "_st"
                out.append(f"{pad}x{s} += ({ct})(char){sh};")
        return decls, out

    def emit_tree(lo, hi, ind):
        p = " " * ind
        if hi - lo == 1:
            st = groups[lo][0]
            ups = " ".join(f"x{s} += {v}{'L' if x_is_long else ''};" for s, v in st)
            return [f"{p}{ups}"] if ups else []
        mid = (lo + hi) // 2
        o = [f"{p}if (r < {c_names[mid - 1]}) {{"]
        o.extend(emit_tree(lo, mid, ind + 4))
        o.append(f"{p}}} else {{")
        o.extend(emit_tree(mid, hi, ind + 4))
        o.append(f"{p}}}")
        return o

    return [], emit_tree(0, ng, len(pad))


def _emit_msl_guard_terms(model, pad, counts=True):
    """Emit exact wrap-guard propensity computation in MSL (for x0..x_{ns-1} as long).
    Matches `_guarded` bit-for-bit, using native Metal `mulhi` for fallback 128-bit checks."""
    nr = int(model.nr)
    tsp = {}
    tlines = set()

    def fall_u64(s, m):
        return " * ".join([f"(ulong)x{s}"] + [f"((ulong)x{s} - {k}UL)" for k in range(1, m)])

    def split_msl(a, ux, acc="h"):
        return [
            f"{pad}{{ ulong _hi = ({a} >> 31UL) * {ux} + ((({a} & 0x7FFFFFFFUL) * {ux}) >> 31UL);",
            f"{pad}  {acc} |= 0x7FFFFFFFUL - _hi;",
            f"{pad}  {a} = {a} * {ux}; }}",
        ]

    chan = []
    for q in range(nr):
        gs = _groups(model, q)
        order = sum(m for _, m in gs)
        func = int(model.rfun[q]) >= 0
        Kname = f"kf{int(model.rfun[q])}" if func else f"0x{int(model.K[q]):016X}UL"
        if order == 0:
            chan.append(([], Kname))
            continue
        K = None if func else int(model.K[q])
        if not func and K == 0:
            chan.append(([], "0UL"))
            continue
        a = f"_a{q}"
        if not func and len(gs) == 1:
            s, m = gs[0]
            tsp[s] = min(tsp.get(s, 1 << 32), _xmax(K, m))
            chan.append(([], f"({Kname} * {fall_u64(s, m)})"))
            continue
        if not func:
            if order <= 2:
                Lq = _LIM1 // K
                pre = [
                    f"{pad}ulong {a} = {' * '.join(fall_u64(s, m) for s, m in gs)};",
                    f"{pad}h |= 0x{Lq:016X}UL - {a};",
                ]
                chan.append((pre, f"({Kname} * {a})"))
                continue
            big = [g for g in gs if g[1] >= 2]
            if all(m <= 2 for _, m in gs) and len(big) <= 1:
                rest = [g for g in gs if g[1] == 1]
                first = big[0] if big else rest.pop(0)
                pre = []
                if first[1] == 1 and rest:
                    s2 = rest.pop(0)[0]
                    pre.append(f"{pad}ulong {a} = (ulong)x{first[0]} * (ulong)x{s2};")
                else:
                    pre.append(f"{pad}ulong {a} = {fall_u64(*first)};")
                acc = f"_wgg{q}" if len(rest) >= 2 else "h"
                if acc != "h":
                    pre.append(f"{pad}ulong {acc} = 0UL;")
                for s, _ in rest:
                    pre.extend(split_msl(a, f"(ulong)x{s}", acc))
                if acc != "h":
                    gate = " & ".join(f"(uint)(x{s} >= 1L)" for s, _ in gs)
                    pre.append(f"{pad}h |= {acc} * (ulong)({gate});")
                Lq = _LIM1 // K
                pre.append(f"{pad}h |= 0x{Lq:016X}UL - {a};")
                chan.append((pre, f"({Kname} * {a})"))
                continue
        elif order == 1:
            s = gs[0][0]
            pre = [f"{pad}ulong {a} = {Kname};"] + split_msl(a, f"(ulong)x{s}")
            chan.append((pre, a))
            continue

        # Fallback: exact 128-bit product via native Metal mulhi, gated on counts (and kf != 0)
        pre = [f"{pad}uint _ovf{q} = 0u;", f"{pad}ulong _p{q} = {Kname};"]
        for j, (s, m) in enumerate(gs):
            pre.append(f"{pad}ulong _g{q}_{j} = {fall_u64(s, m)};")
            if m >= 3:
                xg = _xmax(1, m)
                pre.append(f"{pad}_ovf{q} |= (uint)((ulong)x{s} > 0x{xg:016X}UL);")
        for j in range(len(gs)):
            pre.append(f"{pad}{{ ulong _hi = mulhi(_p{q}, _g{q}_{j}); _p{q} = _p{q} * _g{q}_{j}; "
                       f"_ovf{q} |= (uint)(_hi != 0UL) | (uint)(_p{q} >= 0x4000000000000000UL); }}")
        gate = [f"(uint)(x{s} >= {m}L)" for s, m in gs]
        if func:
            gate.insert(0, f"(uint)({Kname} != 0UL)")
        pre.append(f"{pad}h |= 0x4000000000000000UL * (ulong)(_ovf{q} & {' & '.join(gate)});")
        chan.append((pre, f"_p{q}"))

    body = [f"{pad}ulong h = 0UL;"]
    for s in sorted(tsp):
        if tsp[s] < (1 << 31):
            body.append(f"{pad}h |= 0x{tsp[s]:016X}UL - (ulong)x{s};")
            tlines.add(s)
    if counts:
        for s in _changing_species(model):
            if s not in tlines:
                body.append(f"{pad}h |= 0x7FFFFFFFUL - (ulong)x{s};")
    for q in range(nr):
        pre, term = chan[q]
        body.extend(pre)
        prev = "" if q == 0 else f"c_raw{q - 1} + "
        body.append(f"{pad}ulong c_raw{q} = {prev}{term};")
        if q % 3 == 2:
            body.append(f"{pad}h |= c_raw{q};")
    body.append(f"{pad}ulong tot = c_raw{nr - 1};")
    body.append(f"{pad}if (h >= 0x4000000000000000UL) {{ ev = {int(OVERFLOW)}L; break; }}")
    return body


def _metal_small_msl(model, guard=False, counts=True, include_sched=False):
    """Metal MSL for small non-functional networks (nr <= 32): register-resident counts, coalesced
    adjacent identical stoichiometries, falling-factorial CSE, Apple AGX bit-exact clock, native mulhi,
    exact wrap guard when guard=True, and branchless/packed or binary-tree stoichiometry."""
    ns, nr = int(model.ns), int(model.nr)

    # CSE shared falling-factorial pairs x_s * (x_s - 1) used in >= 2 reactions (unguarded path)
    ff2_use = {}
    if not guard:
        for q in range(nr):
            rs = list(model.reactants[q])
            for i in range(len(rs) - 1):
                if rs[i] == rs[i + 1]:
                    ff2_use[rs[i]] = ff2_use.get(rs[i], 0) + 1
                    break
    cse_species = sorted(s for s, cnt in ff2_use.items() if cnt >= 2)
    cse_set = set(cse_species)

    def msl_term(q):
        rs = list(model.reactants[q])
        parts = [f"0x{int(model.K[q]):016X}UL"]
        i = 0
        while i < len(rs):
            s = rs[i]
            j = i
            while j < len(rs) and rs[j] == s:
                j += 1
            mult = j - i
            if mult >= 2 and s in cse_set:
                parts.append(f"ff2_{s}")
                for m in range(2, mult):
                    parts.append(f"(ulong)(uint)(x{s} - {m})")
            else:
                for m in range(mult):
                    parts.append(f"(ulong)(uint)(x{s})" if m == 0 else f"(ulong)(uint)(x{s} - {m})")
            i = j
        return "(" + " * ".join(parts) + ")"

    groups = _coalesce_stoich_groups(model)
    ng = len(groups)
    c_names = [f"c_raw{qs[-1]}" for _st, qs in groups] if guard else [f"c{gi}" for gi in range(ng)]
    st_decls, upd_main = _emit_small_update_msl(ns, groups, c_names, "        ", x_is_long=guard)

    lines = ["#include <metal_stdlib>\nusing namespace metal;\n", _metal_agx_clock_defs()]
    lines.extend(st_decls)
    lines.append(f"""kernel void kern(
    device int* X [[buffer(0)]],
    device ulong* S [[buffer(1)]],
    device long* EV [[buffer(2)]],
    device ulong* MX [[buffer(3)]],
    constant uchar* tbl [[buffer(4)]],
    constant uchar* scl [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{{
    (void)tbl;
    long nwalkers = *(constant long*)(scl + 8UL);
    if ((long)gid >= nwalkers) return;
    long tauticks = *(constant long*)(scl + 24UL);
    float clkscale_eff = *(constant float*)(scl + 32UL);
    long base = (long)gid * {ns}L;""")
    if guard:
        for k in range(ns):
            lines.append(f"    long x{k} = (long)X[base + {k}];")
    else:
        for k in range(ns):
            lines.append(f"    int x{k} = X[base + {k}];")
    lines.append("    ulong s = S[gid]; long t = 0L, ev = 0L; ulong mx = 0UL;")
    lines.append("    while (true) {")
    if guard:
        lines.extend(_emit_msl_guard_terms(model, "        ", counts=counts))
    else:
        for s in cse_species:
            lines.append(f"        ulong ff2_{s} = (ulong)(uint)x{s} * (ulong)(uint)(x{s} - 1);")
        for gi, (_st, qs) in enumerate(groups):
            terms = " + ".join(msl_term(q) for q in qs)
            prev = "" if gi == 0 else f"c{gi - 1} + "
            lines.append(f"        ulong c{gi} = {prev}({terms});")
        lines.append(f"        ulong tot = c{ng - 1};")
    lines.append(f"""        if (tot == 0UL) break;
        if (tot >= 0x4000000000000000UL) {{ ev = {int(OVERFLOW)}L; break; }}
        if (tot > mx) mx = tot;
        s += 0x9E3779B97F4A7C15UL;
        ulong z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z1 = z ^ (z >> 31UL);
        s += 0x9E3779B97F4A7C15UL;
        float _clkt = (_nlog_rawE(z1 >> 40UL) / _u64_to_f32_lt62(tot)) * clkscale_eff;
        t += _f32_clock_ticks(_clkt);
        if (t > tauticks) break;
        z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z2 = z ^ (z >> 31UL);
        ulong r = mulhi(z2, tot);""")
    lines.extend(upd_main)
    lines.append("        ev += 1L;")
    lines.append("    }")
    if guard:
        for k in range(ns):
            lines.append(f"    X[base + {k}] = (int)x{k};")
    else:
        for k in range(ns):
            lines.append(f"    X[base + {k}] = x{k};")
    lines.append("    S[gid] = s; EV[gid] += ev; if (mx > MX[gid]) MX[gid] = mx;")
    lines.append("}\n")

    if not include_sched:
        return "\n".join(lines)

    _, upd_refill = _emit_small_update_msl(ns, groups, c_names, "                ", x_is_long=guard)
    # Opt-in initial propensity kernel (for 256-bucket CLZ LPT gpu_sort=True)
    lines.append(f"""kernel void kern_prop(
    const device int* X [[buffer(0)]],
    device ulong* TOT [[buffer(1)]],
    constant uchar* scl [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{{
    long nwalkers = *(constant long*)(scl + 8UL);
    if ((long)gid >= nwalkers) return;
    long base = (long)gid * {ns}L;""")
    for k in range(ns):
        lines.append(f"    int x{k} = X[base + {k}];")
    for s in cse_species:
        lines.append(f"    ulong ff2_{s} = (ulong)(uint)x{s} * (ulong)(uint)(x{s} - 1);")
    for gi, (_st, qs) in enumerate(groups):
        terms = " + ".join(msl_term(q) for q in qs)
        prev = "" if gi == 0 else f"c{gi - 1} + "
        lines.append(f"    ulong c{gi} = {prev}({terms});")
    lines.append(f"    TOT[gid] = c{ng - 1};")
    lines.append("}\n")

    # Opt-in ordered walk kernel (for gpu_sort=True)
    lines.append(f"""kernel void kern_ord(
    device int* X [[buffer(0)]],
    device ulong* S [[buffer(1)]],
    device long* EV [[buffer(2)]],
    device ulong* MX [[buffer(3)]],
    constant uchar* tbl [[buffer(4)]],
    constant uchar* scl [[buffer(5)]],
    const device uint* ORD [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{{
    (void)tbl;
    long nwalkers = *(constant long*)(scl + 8UL);
    if ((long)gid >= nwalkers) return;
    uint wid = ORD[gid];
    long tauticks = *(constant long*)(scl + 24UL);
    float clkscale_eff = *(constant float*)(scl + 32UL);
    long base = (long)wid * {ns}L;""")
    for k in range(ns):
        lines.append(f"    int x{k} = X[base + {k}];")
    lines.append("    ulong s = S[wid]; long t = 0L, ev = 0L; ulong mx = 0UL;")
    lines.append("    while (true) {")
    for s in cse_species:
        lines.append(f"        ulong ff2_{s} = (ulong)(uint)x{s} * (ulong)(uint)(x{s} - 1);")
    for gi, (_st, qs) in enumerate(groups):
        terms = " + ".join(msl_term(q) for q in qs)
        prev = "" if gi == 0 else f"c{gi - 1} + "
        lines.append(f"        ulong c{gi} = {prev}({terms});")
    lines.append(f"        ulong tot = c{ng - 1};")
    lines.append(f"""        if (tot == 0UL) break;
        if (tot >= 0x4000000000000000UL) {{ ev = {int(OVERFLOW)}L; break; }}
        if (tot > mx) mx = tot;
        s += 0x9E3779B97F4A7C15UL;
        ulong z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z1 = z ^ (z >> 31UL);
        s += 0x9E3779B97F4A7C15UL;
        float _clkt = (_nlog_rawE(z1 >> 40UL) / _u64_to_f32_lt62(tot)) * clkscale_eff;
        t += _f32_clock_ticks(_clkt);
        if (t > tauticks) break;
        z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z2 = z ^ (z >> 31UL);
        ulong r = mulhi(z2, tot);""")
    lines.extend(upd_main)
    lines.append("        ev += 1L;")
    lines.append("    }")
    for k in range(ns):
        lines.append(f"    X[base + {k}] = x{k};")
    lines.append("    S[wid] = s; EV[wid] += ev; if (mx > MX[wid]) MX[wid] = mx;")
    lines.append("}\n")

    # Opt-in persistent active-lane refill kernel (schedule="refill", optionally paired with gpu_sort=True)
    lines.append(f"""kernel void kern_refill(
    device int* X [[buffer(0)]],
    device ulong* S [[buffer(1)]],
    device long* EV [[buffer(2)]],
    device ulong* MX [[buffer(3)]],
    constant uchar* tbl [[buffer(4)]],
    constant uchar* scl [[buffer(5)]],
    device atomic_uint* CTR [[buffer(6)]],
    const device uint* ORD [[buffer(7)]],
    uint _lane [[thread_index_in_simdgroup]])
{{
    (void)tbl; (void)_lane;
    uint nw = (uint)(*(constant long*)(scl + 8UL));
    long tauticks = *(constant long*)(scl + 24UL);
    float clkscale_eff = *(constant float*)(scl + 32UL);
    int rf_K = (int)atomic_load_explicit(CTR + 1, memory_order_relaxed);
    if (rf_K <= 0) rf_K = 64;
    uint use_ord = atomic_load_explicit(CTR + 2, memory_order_relaxed);""")
    for k in range(ns):
        lines.append(f"    int x{k} = 0;")
    lines.append("    uint wid = 0u; long base = 0L; ulong s = 0UL; long t = 0L, ev = 0L; ulong mx = 0UL;")
    lines.append("    bool _rf_active = false, _rf_exhausted = false;")
    lines.append("    while (true) {")
    lines.append("        uint _need = (!_rf_active && !_rf_exhausted) ? 1u : 0u;")
    lines.append("        uint _nneed = simd_sum(_need);")
    lines.append("        if (_nneed > 0u) {")
    lines.append("            uint _off = simd_prefix_exclusive_sum(_need);")
    lines.append("            uint _base = 0u;")
    lines.append("            if (simd_is_first()) _base = atomic_fetch_add_explicit(CTR, _nneed, memory_order_relaxed);")
    lines.append("            _base = simd_broadcast_first(_base);")
    lines.append("            if (_need != 0u) {")
    lines.append("                uint _cand = _base + _off;")
    lines.append("                if (_cand < nw) {")
    lines.append("                    wid = use_ord ? ORD[_cand] : _cand;")
    lines.append(f"                    base = (long)wid * {ns}L;")
    for k in range(ns):
        lines.append(f"                    x{k} = X[base + {k}];")
    lines.append("                    s = S[wid]; t = 0L; ev = 0L; mx = 0UL; _rf_active = true;")
    lines.append("                } else { _rf_exhausted = true; }")
    lines.append("            }")
    lines.append("        }")
    lines.append("        if (!simd_any(_rf_active)) break;")
    lines.append("        if (_rf_active) {")
    lines.append("            bool _rf_done = false;")
    lines.append("            for (int _rf_s = 0; _rf_s < rf_K; ++_rf_s) {")
    for s in cse_species:
        lines.append(f"                ulong ff2_{s} = (ulong)(uint)x{s} * (ulong)(uint)(x{s} - 1);")
    for gi, (_st, qs) in enumerate(groups):
        terms = " + ".join(msl_term(q) for q in qs)
        prev = "" if gi == 0 else f"c{gi - 1} + "
        lines.append(f"                ulong c{gi} = {prev}({terms});")
    lines.append(f"                ulong tot = c{ng - 1};")
    lines.append(f"""                if (tot == 0UL) {{ _rf_done = true; break; }}
                if (tot >= 0x4000000000000000UL) {{ ev = {int(OVERFLOW)}L; _rf_done = true; break; }}
                if (tot > mx) mx = tot;
                s += 0x9E3779B97F4A7C15UL;
                ulong z = s;
                z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
                z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
                ulong z1 = z ^ (z >> 31UL);
                s += 0x9E3779B97F4A7C15UL;
                float _clkt = (_nlog_rawE(z1 >> 40UL) / _u64_to_f32_lt62(tot)) * clkscale_eff;
                t += _f32_clock_ticks(_clkt);
                if (t > tauticks) {{ _rf_done = true; break; }}
                z = s;
                z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
                z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
                ulong z2 = z ^ (z >> 31UL);
                ulong r = mulhi(z2, tot);""")
    lines.extend(upd_refill)
    lines.append("                ev += 1L;")
    lines.append("            }")
    lines.append("            if (_rf_done) {")
    for k in range(ns):
        lines.append(f"                X[base + {k}] = x{k};")
    lines.append("                S[wid] = s; EV[wid] += ev; if (mx > MX[wid]) MX[wid] = mx;")
    lines.append("                _rf_active = false;")
    lines.append("            }")
    lines.append("        }")
    lines.append("    }")
    lines.append("}\n")
    return "\n".join(lines)


def _metal_small_fn_msl(model, guard=False, counts=True):
    """Metal MSL for small functional networks (nr <= 32, has_functions): constant-cache FT lookups
    with single-fast-path bounds intersection, combined bitwise-OR overflow check, Apple AGX bit-exact
    clock, exact IEEE-754 soft-FP64 out-of-table fallback, #pragma clang fp contract(off), optional
    exact wrap guard, and branchless/packed or binary-tree stoichiometry."""
    import ast
    from ._py2msl import Transpiler, F64, I32, I64
    from .nf import _f64_msl

    ns, nr, nfn = int(model.ns), int(model.nr), int(model.nfn)
    fscale_bits = _f64_msl.f64_bits(float(model.fscale))
    flim_bits = _f64_msl.f64_bits(4.0e18)
    half_bits = _f64_msl.f64_bits(0.5)
    x_msl_t = I64 if guard else I32

    used_dmath = set()

    def _py_expr_to_msl(expr_py: str) -> list[str]:
        tree = ast.parse(expr_py)
        tp = Transpiler({"math": math, "F": F, "T": T, "NAN": math.nan, "INF": math.inf}, {},
                        float_type=F64, soft_f64=True)
        types = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if node.id.startswith("_fo"):
                    types[node.id] = I64
                elif node.id.startswith("x"):
                    types[node.id] = x_msl_t
                elif node.id not in ("math", "float", "min", "max", "abs", "NAN", "INF"):
                    types[node.id] = F64
        out = []
        for stmt in tree.body:
            tp._emit_stmt(stmt, types, out, indent=0, declared=set(types.keys()))
        used_dmath.update(tp._soft_f64_dmath)
        return out

    def obs_int_msl(o):
        w = model.obs_w[o]
        terms = [f"(long)x{s}" if w[s] == 1 else f"({int(w[s])}L * (long)x{s})" for s in np.nonzero(w)[0]]
        return "(" + " + ".join(terms) + ")" if terms else "0L"

    def obs_src(o):
        return f"float(_fo{o})"

    def emit_fallback_fn(k, pad):
        py_lines = model.rate_code([k], obs_src)
        msl_lines = _py_expr_to_msl("\n".join(py_lines))
        vars_needed = {ln.split("=")[0].strip() for ln in msl_lines if ln.split("=")[0].strip().isidentifier()}
        used_obs = sorted({int(m.group(1)) for ln in py_lines for m in re.finditer(r"\b_fo(\d+)\b", ln)})
        out = [f"{pad}{{"]
        for o in used_obs:
            out.append(f"{pad}  long _fo{o} = {obs_int_msl(o)};")
        if vars_needed:
            out.append(pad + "  f64_t " + ", ".join(sorted(vars_needed)) + ";")
        out.extend(pad + "  " + ln for ln in msl_lines)
        out.append(f"{pad}  g{k} = f64_mul(g{k}, {fscale_bits});")
        out.append(f"{pad}  kf{k} = f64_ge(g{k}, {flim_bits}) ? 0x4000000000000000UL : (f64_gt(g{k}, 0UL) ? f64_to_u64(f64_add(g{k}, {half_bits})) : 0UL);")
        out.append(f"{pad}}}")
        return out

    all_tab = all(int(model.ft_obs[k]) >= 0 for k in range(nfn))
    obs_bounds = {}
    if all_tab:
        for k in range(nfn):
            o1, l1 = int(model.ft_obs[k]), int(model.ft_len[k])
            obs_bounds[o1] = min(obs_bounds.get(o1, l1), l1)
            if int(model.ft_obs2[k]) >= 0:
                o2, l2 = int(model.ft_obs2[k]), int(model.ft_len2[k])
                obs_bounds[o2] = min(obs_bounds.get(o2, l2), l2)

    def emit_all_fns(pad):
        out = []
        if all_tab and obs_bounds:
            obs_sorted = sorted(obs_bounds.keys())
            for o in obs_sorted:
                out.append(f"{pad}long _o{o} = {obs_int_msl(o)};")
            cond = " && ".join(f"((ulong)_o{o} < {obs_bounds[o]}UL)" for o in obs_sorted)
            out.append(f"{pad}if ({cond}) {{")
            for k in range(nfn):
                o1, off = int(model.ft_obs[k]), int(model.ft_off[k])
                if int(model.ft_obs2[k]) < 0:
                    out.append(f"{pad}    kf{k} = FT[{off}UL + (ulong)_o{o1}];")
                else:
                    o2, l2 = int(model.ft_obs2[k]), int(model.ft_len2[k])
                    out.append(f"{pad}    kf{k} = FT[{off}UL + (ulong)_o{o1} * {l2}UL + (ulong)_o{o2}];")
            out.append(f"{pad}}} else {{")
            p2 = pad + "    "
        else:
            p2 = pad

        for k in range(nfn):
            if int(model.ft_obs[k]) < 0:
                out.extend(emit_fallback_fn(k, p2))
            elif int(model.ft_obs2[k]) < 0:
                o1, l1, off = int(model.ft_obs[k]), int(model.ft_len[k]), int(model.ft_off[k])
                out.append(f"{p2}{{ long _q = {obs_int_msl(o1)}; if ((ulong)_q < {l1}UL) {{ kf{k} = FT[{off}UL + (ulong)_q]; }} else {{")
                out.extend(emit_fallback_fn(k, p2 + "    "))
                out.append(f"{p2}  }} }}")
            else:
                o1, o2 = int(model.ft_obs[k]), int(model.ft_obs2[k])
                l1, l2, off = int(model.ft_len[k]), int(model.ft_len2[k]), int(model.ft_off[k])
                out.append(f"{p2}{{ long _q = {obs_int_msl(o1)}; long _r = {obs_int_msl(o2)}; if (((ulong)_q < {l1}UL) && ((ulong)_r < {l2}UL)) {{")
                out.append(f"{p2}    kf{k} = FT[{off}UL + (ulong)_q * {l2}UL + (ulong)_r];")
                out.append(f"{p2}  }} else {{")
                out.extend(emit_fallback_fn(k, p2 + "    "))
                out.append(f"{p2}  }} }}")
        if all_tab and obs_bounds:
            out.append(f"{pad}}}")
        return out

    def msl_term(q):
        parts = [f"0x{int(model.K[q]):016X}UL" if model.rfun[q] < 0 else f"kf{model.rfun[q]}"]
        prev, m = -1, 0
        for s in model.reactants[q]:
            m = m + 1 if s == prev else 0
            prev = s
            parts.append(f"(ulong)(uint)(x{s})" if m == 0 else f"(ulong)(uint)(x{s} - {m})")
        return "(" + " * ".join(parts) + ")"

    groups = _coalesce_stoich_groups(model)
    ng = len(groups)
    c_names = [f"c_raw{qs[-1]}" for _st, qs in groups] if guard else [f"c{gi}" for gi in range(ng)]
    st_decls, upd_main = _emit_small_update_msl(ns, groups, c_names, "        ", x_is_long=guard)

    fn_lines = emit_all_fns("        ")
    from ._py2msl import soft_f64_dmath_msl
    soft_f64_defs = _f64_msl.F64_CLOCK_MSL + "\n" + _f64_msl.F64_MATH_MSL + "\n" + soft_f64_dmath_msl(used_dmath)
    kf_or = " | ".join(f"kf{k}" for k in range(nfn))
    lines = [
        "#include <metal_stdlib>\n#pragma clang fp contract(off)\nusing namespace metal;\n",
        _metal_agx_clock_defs(),
        soft_f64_defs,
    ]
    lines.extend(st_decls)
    lines.append(f"""kernel void kern(
    device int* X [[buffer(0)]],
    device ulong* S [[buffer(1)]],
    device long* EV [[buffer(2)]],
    device ulong* MX [[buffer(3)]],
    constant uchar* tbl [[buffer(4)]],
    constant uchar* scl [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{{
    long nwalkers = *(constant long*)(scl + 8UL);
    if ((long)gid >= nwalkers) return;
    long tauticks = *(constant long*)(scl + 24UL);
    float clkscale_eff = *(constant float*)(scl + 32UL);
    constant ulong* FT = (constant ulong*)tbl;
    (void)FT;
    long base = (long)gid * {ns}L;""")
    if guard:
        for k in range(ns):
            lines.append(f"    long x{k} = (long)X[base + {k}];")
    else:
        for k in range(ns):
            lines.append(f"    int x{k} = X[base + {k}];")
    lines.append("    ulong " + ", ".join(f"kf{k} = 0UL" for k in range(nfn)) + ";")
    lines.append("    ulong s = S[gid]; long t = 0L, ev = 0L; ulong mx = 0UL;")
    lines.append("    while (true) {")
    lines.extend(fn_lines)
    lines.append(f"        if (({kf_or}) >= 0x4000000000000000UL) {{ ev = {int(OVERFLOW)}L; break; }}")
    if guard:
        lines.extend(_emit_msl_guard_terms(model, "        ", counts=counts))
    else:
        for gi, (_st, qs) in enumerate(groups):
            terms = " + ".join(msl_term(q) for q in qs)
            prev = "" if gi == 0 else f"c{gi - 1} + "
            lines.append(f"        ulong c{gi} = {prev}({terms});")
        lines.append(f"        ulong tot = c{ng - 1};")
    lines.append(f"""        if (tot == 0UL) break;
        if (tot >= 0x4000000000000000UL) {{ ev = {int(OVERFLOW)}L; break; }}
        if (tot > mx) mx = tot;
        s += 0x9E3779B97F4A7C15UL;
        ulong z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z1 = z ^ (z >> 31UL);
        s += 0x9E3779B97F4A7C15UL;
        float _clkt = (_nlog_rawE(z1 >> 40UL) / _u64_to_f32_lt62(tot)) * clkscale_eff;
        t += _f32_clock_ticks(_clkt);
        if (t > tauticks) break;
        z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z2 = z ^ (z >> 31UL);
        ulong r = mulhi(z2, tot);""")
    lines.extend(upd_main)
    lines.append("        ev += 1L;")
    lines.append("    }")
    if guard:
        for k in range(ns):
            lines.append(f"    X[base + {k}] = (int)x{k};")
    else:
        for k in range(ns):
            lines.append(f"    X[base + {k}] = x{k};")
    lines.append("    S[gid] = s; EV[gid] += ev; if (mx > MX[gid]) MX[gid] = mx;")
    lines.append("}\n")
    return "\n".join(lines)


def _can_use_metal_block_incr(model):
    if model.has_functions or model.nr <= 32 or model.ns >= 65535 or model.nr >= 65535:
        return False
    if max((len(r) for r in model.reactants), default=0) > 3:
        return False
    sv = np.asarray(model.sv)
    if sv.size and (int(sv.min()) < -32768 or int(sv.max()) > 32767):
        return False
    return True


def _metal_block_incr_layout(nr, avg_deg, guard=False):
    """Apple Silicon optimal (block_shift, super_shift) for block-incremental kernels.
    Superblocks only pay off once nblocks > 48 on sparse networks; below that, maintaining SB[]
    in the inner SD update loop costs more than scanning B[0..nblocks-1]."""
    if guard:
        return 2, 0
    if nr <= 160:
        return 2, 0
    if nr <= 384:
        return 3, 0
    if avg_deg <= 4.0:
        return (2 if nr <= 768 else 3 if nr <= 1536 else 4), 3
    return (4 if nr <= 768 else 5 if nr <= 1536 else 6 if nr <= 3072 else 7), 0


def _metal_block_incr_msl(model, guard=False, counts=True):
    """Metal MSL for medium/large non-functional networks (nr > 32): exact block-incremental
    propensity maintenance without per-reaction propensity storage a[nr]. Keeps per-thread working
    set tiny, uses Apple AGX bit-exact clock, unit-stoich branchless negation, r-=v scan, adaptive
    2-level superblock hierarchy for large sparse networks, int16 stoichiometry deltas, constant-buffer
    tables for nr > 400, and optional exact wrap guard (guard=True, counts=True)."""
    ns, nr = int(model.ns), int(model.nr)
    max_ord = max((len(r) for r in model.reactants), default=0)

    deg_cnt = 0
    for rs in model.reactants:
        if len(rs) == 1:
            deg_cnt += 1
        elif len(rs) == 2 and rs[0] != rs[1]:
            deg_cnt += 2
    avg_deg = deg_cnt / max(ns, 1)

    block_shift, super_shift = _metal_block_incr_layout(nr, avg_deg, guard=guard)
    bs = 1 << block_shift
    nblocks = (nr + bs - 1) // bs
    nsuper = (nblocks + (1 << super_shift) - 1) >> super_shift if super_shift > 0 else 0
    if nsuper <= 1:
        super_shift = 0
        nsuper = 0
    unit_stoich = all(abs(int(v)) <= 1 for v in model.sv)
    skip_zero_partner = (avg_deg >= 8.0 and nr >= 1000)
    use_tbl_buf = nr > 400

    r0, r1, r2, sub1, sub2 = [], [], [], [], []
    sp_lin = [{} for _ in range(ns)]
    sp_gen = [[] for _ in range(ns)]

    # Exact guard metadata (used when guard=True)
    tsp = {}
    chk2_map = [{} for _ in range(ns)]   # partner -> min L_q across 2-species reactions
    chk3_by_sp = [[] for _ in range(ns)] # 3-body multi-species / homodimer gen_q touching sp
    chk3_all = []
    init_k0_ovf = False

    for q in range(nr):
        rs = list(model.reactants[q])
        s_list, m_list = [], []
        prev, m = -1, 0
        for s in rs:
            m = m + 1 if s == prev else 0
            prev = s
            s_list.append(int(s))
            m_list.append(int(m))
        while len(s_list) < 3:
            s_list.append(ns)
            m_list.append(0)
        r0.append(s_list[0]); r1.append(s_list[1]); r2.append(s_list[2])
        sub1.append(m_list[1]); sub2.append(m_list[2])

        Kq = int(model.K[q])
        blk = q >> block_shift
        if len(rs) == 0:
            if guard and Kq >= (1 << 62):
                init_k0_ovf = True
        elif len(rs) == 1:
            s = rs[0]
            key = (ns, blk)
            sp_lin[s][key] = (sp_lin[s].get(key, 0) + Kq) & 0xFFFFFFFFFFFFFFFF
            if guard and Kq > 0:
                tsp[s] = min(tsp.get(s, 1 << 32), _xmax(Kq, 1))
        elif len(rs) == 2 and rs[0] != rs[1]:
            s0, s1 = rs[0], rs[1]
            sp_lin[s0][(s1, blk)] = (sp_lin[s0].get((s1, blk), 0) + Kq) & 0xFFFFFFFFFFFFFFFF
            sp_lin[s1][(s0, blk)] = (sp_lin[s1].get((s0, blk), 0) + Kq) & 0xFFFFFFFFFFFFFFFF
            if guard and Kq > 0:
                Lq = _LIM1 // Kq
                if Lq < ((1 << 31) - 1) ** 2:
                    chk2_map[s0][s1] = min(chk2_map[s0].get(s1, _LIM1), Lq)
                    chk2_map[s1][s0] = min(chk2_map[s1].get(s0, _LIM1), Lq)
        elif len(rs) > 0:
            gs = _groups(model, q)
            for s in sorted(set(rs)):
                sp_gen[s].append(q)
            if guard and Kq > 0:
                if len(gs) == 1:
                    s, mult = gs[0]
                    tsp[s] = min(tsp.get(s, 1 << 32), _xmax(Kq, mult))
                else:
                    chk3_all.append(q)
                    for s in sorted(set(rs)):
                        chk3_by_sp[s].append(q)

    sd_ptr, sd_k, sd_pb = [0], [], []
    gen_ptr, gen_q = [0], []
    for s in range(ns):
        for (partner, blk), ksum in sorted(sp_lin[s].items()):
            if ksum != 0:
                sd_k.append(ksum)
                sd_pb.append(partner | (blk << 16))
        sd_ptr.append(len(sd_k))
        for q in sp_gen[s]:
            gen_q.append(q)
        gen_ptr.append(len(gen_q))

    has_gen = len(gen_q) > 0
    st_ptr, st_sv = [0], []
    changing = set()
    for q in range(nr):
        net = {}
        for p in range(model.sp[q], model.sp[q + 1]):
            v = int(model.sv[p])
            if v != 0:
                s = int(model.si[p])
                net[s] = net.get(s, 0) + v
        for s, v in sorted(net.items()):
            if v != 0:
                st_sv.append(s | ((v & 0xFFFF) << 16))
                changing.add(s)
        st_ptr.append(len(st_sv))

    t_sp = []
    chk2_ptr, chk2_p, chk2_l = [0], [], []
    chk3_ptr, chk3_q = [0], []
    has_chk2 = False
    has_chk3 = False
    x_is_long = bool(guard and not counts)
    if guard:
        for s in range(ns):
            if counts:
                lim = tsp.get(s, _LIM1)
                if s in changing:
                    lim = min(lim, _M31)
            else:
                lim = tsp[s] if (s in tsp and tsp[s] < (1 << 31)) else _LIM1
            t_sp.append(lim)
            for partner, Lq in sorted(chk2_map[s].items()):
                chk2_p.append(partner)
                chk2_l.append(Lq)
            chk2_ptr.append(len(chk2_p))
            for q in chk3_by_sp[s]:
                chk3_q.append(q)
            chk3_ptr.append(len(chk3_q))
        has_chk2 = len(chk2_p) > 0
        has_chk3 = len(chk3_all) > 0

    pack_r = ns < 1023
    tables = {}
    if use_tbl_buf:
        tables["K_TBL"] = np.ascontiguousarray(model.K, np.uint64)
        if pack_r:
            tables["R_PACK"] = np.asarray([r0[q] | (r1[q] << 10) | (sub1[q] << 20) for q in range(nr)], np.uint32)
        else:
            tables["R0"] = np.asarray(r0, np.uint16)
            tables["R1"] = np.asarray(r1, np.uint16)
            tables["SUB1"] = np.asarray(sub1, np.uint8)
        if max_ord > 2:
            tables["R2"] = np.asarray(r2, np.uint16)
            tables["SUB2"] = np.asarray(sub2, np.uint8)
        tables["SD_PTR"] = np.asarray(sd_ptr, np.uint32)
        tables["SD_K"] = np.asarray(sd_k or [0], np.uint64)
        tables["SD_PB"] = np.asarray(sd_pb or [0], np.uint32)
        if has_gen:
            tables["GEN_PTR"] = np.asarray(gen_ptr, np.uint32)
            tables["GEN_Q"] = np.asarray(gen_q, np.uint16)
        tables["ST_PTR"] = np.asarray(st_ptr, np.uint32)
        tables["ST_SV"] = np.asarray(st_sv or [0], np.uint32)
        if guard:
            tables["T_SP"] = np.asarray(t_sp, np.uint64)
            if has_chk2:
                tables["CHK2_PTR"] = np.asarray(chk2_ptr, np.uint32)
                tables["CHK2_P"] = np.asarray(chk2_p, np.uint16)
                tables["CHK2_L"] = np.asarray(chk2_l, np.uint64)
            if has_chk3:
                tables["CHK3_PTR"] = np.asarray(chk3_ptr, np.uint32)
                tables["CHK3_Q"] = np.asarray(chk3_q, np.uint16)
                tables["CHK3_ALL"] = np.asarray(chk3_all, np.uint16)

        t_off, cur = {}, 0
        for nm, arr in tables.items():
            cur = ((cur + 7) // 8) * 8
            t_off[nm] = cur
            cur += arr.nbytes
        ctype = {np.dtype(np.uint64): "ulong", np.dtype(np.uint32): "uint",
                 np.dtype(np.uint16): "ushort", np.dtype(np.uint8): "uchar"}
        const_decls = ""
        tbl_binds = "\n".join(
            f"    constant {ctype[arr.dtype]}* {nm} = (constant {ctype[arr.dtype]}*)(tbl + {t_off[nm]}UL);"
            for nm, arr in tables.items()
        )
    else:
        parts = [f"constant ulong K_TBL[{nr}] = {{{', '.join(f'0x{int(k):016X}UL' for k in model.K)}}};"]
        if pack_r:
            parts.append(f"constant uint R_PACK[{nr}] = {{{', '.join(str(r0[q] | (r1[q] << 10) | (sub1[q] << 20)) for q in range(nr))}}};")
        else:
            parts.append(f"constant ushort R0[{nr}] = {{{', '.join(str(v) for v in r0)}}};")
            parts.append(f"constant ushort R1[{nr}] = {{{', '.join(str(v) for v in r1)}}};")
            parts.append(f"constant uchar SUB1[{nr}] = {{{', '.join(str(v) for v in sub1)}}};")
        if max_ord > 2:
            parts.append(f"constant ushort R2[{nr}] = {{{', '.join(str(v) for v in r2)}}};")
            parts.append(f"constant uchar SUB2[{nr}] = {{{', '.join(str(v) for v in sub2)}}};")
        parts.append(f"constant uint SD_PTR[{ns + 1}] = {{{', '.join(str(v) for v in sd_ptr)}}};")
        parts.append(f"constant ulong SD_K[{max(len(sd_k), 1)}] = {{{', '.join(f'0x{v:016X}UL' for v in (sd_k or [0]))}}};")
        parts.append(f"constant uint SD_PB[{max(len(sd_pb), 1)}] = {{{', '.join(str(v) for v in (sd_pb or [0]))}}};")
        if has_gen:
            parts.append(f"constant uint GEN_PTR[{ns + 1}] = {{{', '.join(str(v) for v in gen_ptr)}}};")
            parts.append(f"constant ushort GEN_Q[{len(gen_q)}] = {{{', '.join(str(v) for v in gen_q)}}};")
        parts.append(f"constant uint ST_PTR[{nr + 1}] = {{{', '.join(str(v) for v in st_ptr)}}};")
        parts.append(f"constant uint ST_SV[{max(len(st_sv), 1)}] = {{{', '.join(str(v) for v in (st_sv or [0]))}}};")
        if guard:
            parts.append(f"constant ulong T_SP[{ns}] = {{{', '.join(f'0x{v:016X}UL' for v in t_sp)}}};")
            if has_chk2:
                parts.append(f"constant uint CHK2_PTR[{ns + 1}] = {{{', '.join(str(v) for v in chk2_ptr)}}};")
                parts.append(f"constant ushort CHK2_P[{len(chk2_p)}] = {{{', '.join(str(v) for v in chk2_p)}}};")
                parts.append(f"constant ulong CHK2_L[{len(chk2_l)}] = {{{', '.join(f'0x{v:016X}UL' for v in chk2_l)}}};")
            if has_chk3:
                parts.append(f"constant uint CHK3_PTR[{ns + 1}] = {{{', '.join(str(v) for v in chk3_ptr)}}};")
                parts.append(f"constant ushort CHK3_Q[{len(chk3_q)}] = {{{', '.join(str(v) for v in chk3_q)}}};")
                parts.append(f"constant ushort CHK3_ALL[{len(chk3_all)}] = {{{', '.join(str(v) for v in chk3_all)}}};")
        const_decls = "\n".join(parts)
        tbl_binds = "    (void)tbl;"

    x_t = "long" if x_is_long else "int"
    u_cast = "(ulong)" if x_is_long else "(ulong)(uint)"
    if pack_r:
        def term_code(var, qexpr, rp="_rp"):
            tail = f" * {u_cast}(x[R2[{qexpr}]] - ({x_t})SUB2[{qexpr}])" if max_ord > 2 else ""
            return f"uint {rp} = R_PACK[{qexpr}]; ulong {var} = K_TBL[{qexpr}] * {u_cast}x[{rp} & 1023u] * {u_cast}(x[({rp} >> 10) & 1023u] - ({x_t})({rp} >> 20)){tail};"
    else:
        def term_code(var, qexpr, rp="_rp"):
            tail = f" * {u_cast}(x[R2[{qexpr}]] - ({x_t})SUB2[{qexpr}])" if max_ord > 2 else ""
            return f"ulong {var} = K_TBL[{qexpr}] * {u_cast}x[R0[{qexpr}]] * {u_cast}(x[R1[{qexpr}]] - ({x_t})SUB1[{qexpr}]){tail};"

    sb_decl = f"    ulong SB[{nsuper}];\n    for (uint i = 0u; i < {nsuper}u; i++) SB[i] = 0UL;" if nsuper else ""
    sb_init_add = f"        SB[q >> {block_shift + super_shift}u] += aq;" if nsuper else ""
    sb_upd_add = f"                SB[pb >> {16 + super_shift}u] += diff;" if nsuper else ""
    sb_gen_add = f"                    SB[gq >> {block_shift + super_shift}u] += gdiff;" if nsuper else ""

    if nsuper:
        sb_step = 1 << super_shift
        bscan = f"""        uint sb = 0u;
        while (sb + 1u < {nsuper}u) {{
            ulong v = SB[sb];
            if (r < v) break;
            r -= v;
            sb++;
        }}
        uint b = sb << {super_shift}u;
        uint bend = min(b + {sb_step}u, {nblocks}u) - 1u;
        while (b < bend) {{
            ulong v = B[b];
            if (r < v) break;
            r -= v;
            b++;
        }}"""
    else:
        bscan = f"""        uint b = 0u;
        while (b + 1u < {nblocks}u) {{
            ulong v = B[b];
            if (r < v) break;
            r -= v;
            b++;
        }}"""

    if unit_stoich:
        dv_setup = "            ulong neg = (ulong)(long)(dv >> 31);"
        apply_dv = lambda expr: f"((({expr}) ^ neg) - neg)"
    else:
        dv_setup = "            ulong udv = (ulong)(long)dv;"
        apply_dv = lambda expr: f"(({expr}) * udv)"

    if skip_zero_partner:
        sd_body = f"""                uint pb = SD_PB[p];
                {x_t} xp = x[pb & 0xFFFFu];
                if (xp != 0) {{
                    ulong diff = {apply_dv(f"SD_K[p] * {u_cast}xp")};
                    B[pb >> 16] += diff;
{sb_upd_add}
                    dsum += diff;
                }}"""
    else:
        sd_body = f"""                uint pb = SD_PB[p];
                ulong diff = {apply_dv(f"SD_K[p] * {u_cast}x[pb & 0xFFFFu]")};
                B[pb >> 16] += diff;
{sb_upd_add}
                dsum += diff;"""

    gen_block = ""
    if has_gen:
        gen_block = f"""            uint gp0 = GEN_PTR[sp], gp1 = GEN_PTR[sp + 1u];
            if (gp0 < gp1) {{
                for (uint gp = gp0; gp < gp1; gp++) {{
                    uint gq = GEN_Q[gp];
                    x[sp] = x_old;
                    {{ {term_code("_oa", "gq", "_rp1")}
                    x[sp] = x_new;
                    {term_code("_na", "gq", "_rp2")}
                    ulong gdiff = _na - _oa;
                    B[gq >> {block_shift}u] += gdiff;
{sb_gen_add}
                    tot += gdiff; }}
                }}
            }}"""

    guard_init = ""
    guard_top = ""
    guard_step_pre = ""
    guard_step_x = f"            {x_t} x_new = x_old + ({x_t})dv;"
    guard_post = ""
    if guard:
        def chk3_expr(qvar, pad):
            if pack_r:
                r0e, r1e, s1e = f"(_crp & 1023u)", f"((_crp >> 10) & 1023u)", f"({x_t})(_crp >> 20)"
                rpre = f"uint _crp = R_PACK[{qvar}]; "
            else:
                r0e, r1e, s1e = f"R0[{qvar}]", f"R1[{qvar}]", f"({x_t})SUB1[{qvar}]"
                rpre = ""
            r2e = f"R2[{qvar}]" if max_ord > 2 else f"{ns}u"
            s2e = f"({x_t})SUB2[{qvar}]" if max_ord > 2 else "0"
            return (
                f"{pad}{{ {rpre}{x_t} _x0 = x[{r0e}]; {x_t} _x1 = x[{r1e}]; {x_t} _x2 = x[{r2e}]; "
                f"{x_t} _s1 = {s1e}; {x_t} _s2 = {s2e}; "
                f"if (_x0 > 0 && _x1 > _s1 && _x2 > _s2) {{ "
                f"ulong _f1 = {u_cast}_x0 * {u_cast}(_x1 - _s1); "
                f"ulong _f2 = {u_cast}(_x2 - _s2); "
                f"ulong _hi1 = mulhi(_f1, _f2); ulong _pr = _f1 * _f2; "
                f"ulong _kq = K_TBL[{qvar}]; ulong _hi2 = mulhi(_kq, _pr); ulong _tm = _kq * _pr; "
                f"if (_hi1 != 0UL || _hi2 != 0UL || _tm >= 0x4000000000000000UL) h |= 0x4000000000000000UL; }} }}"
            )

        gi_lines = [f"    ulong h = {'0x4000000000000000UL' if init_k0_ovf else '0UL'};",
                    f"    for (uint k = 0u; k < {ns}u; k++) h |= T_SP[k] - (ulong)(long)x[k];"]
        if has_chk2:
            gi_lines.append(f"""    for (uint s0 = 0u; s0 < {ns}u; s0++) {{
        ulong _xs = {u_cast}x[s0];
        uint _c0 = CHK2_PTR[s0], _c1 = CHK2_PTR[s0 + 1u];
        for (uint _p = _c0; _p < _c1; _p++) h |= CHK2_L[_p] - _xs * {u_cast}x[CHK2_P[_p]];
    }}""")
        if has_chk3:
            gi_lines.append(f"    for (uint _ci = 0u; _ci < {len(chk3_all)}u; _ci++) {{ uint _cq = CHK3_ALL[_ci];")
            gi_lines.append(chk3_expr("_cq", "        "))
            gi_lines.append("    }")
        gi_lines.append(f"    {{ ulong _sc = 0UL; for (uint _bi = 0u; _bi < {nblocks}u; _bi++) {{ ulong _bv = B[_bi]; h |= _bv; _sc += _bv; h |= _sc; }} }}")
        guard_init = "\n".join(gi_lines)
        guard_top = f"        if (h >= 0x4000000000000000UL) {{ ev = {int(OVERFLOW)}L; break; }}"
        guard_step_pre = "        ulong _h_cnt = 0UL;"
        if x_is_long:
            guard_step_x = (
                "            long x_new = x_old + (long)dv;\n"
                "            _h_cnt |= T_SP[sp] - (ulong)x_new;"
            )
        else:
            guard_step_x = (
                "            long _xn64 = (long)x_old + (long)dv;\n"
                "            _h_cnt |= T_SP[sp] - (ulong)_xn64;\n"
                "            int x_new = (int)_xn64;"
            )
        gp_lines = ["        h = _h_cnt;"]
        if has_chk2 or has_chk3:
            gp_lines.append("        for (uint k = sp0; k < sp1; k++) {")
            gp_lines.append("            uint sp = ST_SV[k] & 0xFFFFu;")
            if has_chk2:
                gp_lines.append(f"            ulong _xs = {u_cast}x[sp];")
                gp_lines.append("            uint _c0 = CHK2_PTR[sp], _c1 = CHK2_PTR[sp + 1u];")
                gp_lines.append(f"            for (uint _p = _c0; _p < _c1; _p++) h |= CHK2_L[_p] - _xs * {u_cast}x[CHK2_P[_p]];")
            if has_chk3:
                gp_lines.append("            uint _g0 = CHK3_PTR[sp], _g1 = CHK3_PTR[sp + 1u];")
                gp_lines.append("            for (uint _p = _g0; _p < _g1; _p++) { uint _cq = CHK3_Q[_p];")
                gp_lines.append(chk3_expr("_cq", "                "))
                gp_lines.append("            }")
            gp_lines.append("        }")
        gp_lines.append(f"        {{ ulong _sc = 0UL; for (uint _bi = 0u; _bi < {nblocks}u; _bi++) {{ ulong _bv = B[_bi]; h |= _bv; _sc += _bv; h |= _sc; }} }}")
        guard_post = "\n".join(gp_lines)

    x_load_line = f"    for (uint k = 0u; k < {ns}u; k++) x[k] = ({x_t})X[base + (long)k];"
    x_store_line = f"    for (uint k = 0u; k < {ns}u; k++) X[base + (long)k] = (int)x[k];"
    msl = f"""#include <metal_stdlib>
using namespace metal;
{_metal_agx_clock_defs()}
{const_decls}

kernel void kern(
    device int* X [[buffer(0)]],
    device ulong* S [[buffer(1)]],
    device long* EV [[buffer(2)]],
    device ulong* MX [[buffer(3)]],
    constant uchar* tbl [[buffer(4)]],
    constant uchar* scl [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{{
    long nwalkers = *(constant long*)(scl + 8UL);
    if ((long)gid >= nwalkers) return;
    long tauticks = *(constant long*)(scl + 24UL);
    float clkscale_eff = *(constant float*)(scl + 32UL);
{tbl_binds}
    long base = (long)gid * {ns}L;
    {x_t} x[{ns + 1}];
{x_load_line}
    x[{ns}] = 1;
    ulong B[{nblocks}];
    for (uint i = 0u; i < {nblocks}u; i++) B[i] = 0UL;
{sb_decl}
    ulong tot = 0UL;
    for (uint q = 0u; q < {nr}u; q++) {{
        {term_code("aq", "q")}
        B[q >> {block_shift}u] += aq;
{sb_init_add}
        tot += aq;
    }}
{guard_init}
    ulong s = S[gid];
    long t = 0L, ev = 0L;
    ulong mx = 0UL;
    while (true) {{
{guard_top}
        if (tot == 0UL) break;
        if (tot >= 0x4000000000000000UL) {{ ev = {int(OVERFLOW)}L; break; }}
        if (tot > mx) mx = tot;
        s += 0x9E3779B97F4A7C15UL;
        ulong z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z1 = z ^ (z >> 31UL);
        s += 0x9E3779B97F4A7C15UL;
        float _clkt = (_nlog_rawE(z1 >> 40UL) / _u64_to_f32_lt62(tot)) * clkscale_eff;
        t += _f32_clock_ticks(_clkt);
        if (t > tauticks) break;
        z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z2 = z ^ (z >> 31UL);
        ulong r = mulhi(z2, tot);
{bscan}
        uint j = b << {block_shift}u;
        uint jend = min(j + {bs}u, {nr}u) - 1u;
        while (j < jend) {{
            {term_code("aq", "j")}
            if (r < aq) break;
            r -= aq;
            j++;
        }}
        uint sp0 = ST_PTR[j], sp1 = ST_PTR[j + 1u];
{guard_step_pre}
        for (uint k = sp0; k < sp1; k++) {{
            uint sv = ST_SV[k];
            uint sp = sv & 0xFFFFu;
            int dv = (int)(short)(sv >> 16);
            {x_t} x_old = x[sp];
{guard_step_x}
            x[sp] = x_new;
{dv_setup}
            uint dp0 = SD_PTR[sp], dp1 = SD_PTR[sp + 1u];
            ulong dsum = 0UL;
            for (uint p = dp0; p < dp1; p++) {{
{sd_body}
            }}
            tot += dsum;
{gen_block}
        }}
{guard_post}
        ev += 1L;
    }}
{x_store_line}
    S[gid] = s; EV[gid] += ev; if (mx > MX[gid]) MX[gid] = mx;
}}
"""
    return msl, tables


def _can_use_metal_block_incr_fn(model):
    if not model.has_functions or model.nfn < 1 or model.nr < 1 or model.ns >= 65535 or model.nr >= 65535:
        return False
    if max((len(r) for r in model.reactants), default=0) > 3:
        return False
    sv = np.asarray(model.sv)
    if sv.size and (int(sv.min()) < -32768 or int(sv.max()) > 32767):
        return False
    return True


def _metal_block_incr_fn_msl(model):
    """Metal MSL for medium/large functional networks (nr > 64 or ns > 64, has_functions, guard=False):
    exact block-incremental propensity maintenance with incremental 64-bit `long` observable tracking,
    exact IEEE-754 Soft-FP64 out-of-table fallback, #pragma clang fp contract(off), and O(changed)
    functional-rate delta propagation."""
    import ast, re
    from ._py2msl import Transpiler, F64, I64
    from .nf import _f64_msl

    ns, nr, nfn = int(model.ns), int(model.nr), int(model.nfn)
    nobs = len(model.obs_w)
    max_ord = max((len(r) for r in model.reactants), default=0)

    deg_cnt = 0
    for q, rs in enumerate(model.reactants):
        if int(model.rfun[q]) < 0:
            if len(rs) == 1:
                deg_cnt += 1
            elif len(rs) == 2 and rs[0] != rs[1]:
                deg_cnt += 2
    avg_deg = deg_cnt / max(ns, 1)

    block_shift, super_shift = _metal_block_incr_layout(nr, avg_deg, guard=False)
    bs = 1 << block_shift
    nblocks = (nr + bs - 1) // bs
    nsuper = (nblocks + (1 << super_shift) - 1) >> super_shift if super_shift > 0 else 0
    if nsuper <= 1:
        super_shift = 0
        nsuper = 0
    unit_stoich = all(abs(int(v)) <= 1 for v in model.sv)
    skip_zero_partner = (avg_deg >= 8.0 and nr >= 1000)

    r0, r1, r2, sub1, sub2 = [], [], [], [], []
    sp_lin = [{} for _ in range(ns)]
    sp_gen = [[] for _ in range(ns)]
    fn_rx = [[] for _ in range(nfn)]
    rfun_arr = [int(model.rfun[q]) for q in range(nr)]

    for q in range(nr):
        rs = list(model.reactants[q])
        s_list, m_list = [], []
        prev, m = -1, 0
        for s in rs:
            m = m + 1 if s == prev else 0
            prev = s
            s_list.append(int(s))
            m_list.append(int(m))
        while len(s_list) < 3:
            s_list.append(ns)
            m_list.append(0)
        r0.append(s_list[0]); r1.append(s_list[1]); r2.append(s_list[2])
        sub1.append(m_list[1]); sub2.append(m_list[2])

        fk = rfun_arr[q]
        if fk >= 0:
            fn_rx[fk].append(q)
            for s in sorted(set(rs)):
                sp_gen[s].append(q)
            continue

        Kq = int(model.K[q])
        blk = q >> block_shift
        if len(rs) == 1:
            s = rs[0]
            key = (ns, blk)
            sp_lin[s][key] = (sp_lin[s].get(key, 0) + Kq) & 0xFFFFFFFFFFFFFFFF
        elif len(rs) == 2 and rs[0] != rs[1]:
            s0, s1 = rs[0], rs[1]
            sp_lin[s0][(s1, blk)] = (sp_lin[s0].get((s1, blk), 0) + Kq) & 0xFFFFFFFFFFFFFFFF
            sp_lin[s1][(s0, blk)] = (sp_lin[s1].get((s0, blk), 0) + Kq) & 0xFFFFFFFFFFFFFFFF
        elif len(rs) > 0:
            for s in sorted(set(rs)):
                sp_gen[s].append(q)

    sd_ptr, sd_k, sd_pb = [0], [], []
    gen_ptr, gen_q = [0], []
    for s in range(ns):
        for (partner, blk), ksum in sorted(sp_lin[s].items()):
            if ksum != 0:
                sd_k.append(ksum)
                sd_pb.append(partner | (blk << 16))
        sd_ptr.append(len(sd_k))
        for q in sp_gen[s]:
            gen_q.append(q)
        gen_ptr.append(len(gen_q))

    has_gen = len(gen_q) > 0
    fn_ptr, fn_q = [0], []
    for fk in range(nfn):
        fn_q.extend(fn_rx[fk])
        fn_ptr.append(len(fn_q))

    st_ptr, st_sv = [0], []
    for q in range(nr):
        net = {}
        for p in range(model.sp[q], model.sp[q + 1]):
            v = int(model.sv[p])
            if v != 0:
                s = int(model.si[p])
                net[s] = net.get(s, 0) + v
        for s, v in sorted(net.items()):
            if v != 0:
                st_sv.append(s | ((v & 0xFFFF) << 16))
        st_ptr.append(len(st_sv))

    # Incremental observable weights per species (exact 64-bit long)
    obs_ptr, obs_o, obs_wt = [0], [], []
    obs_init_ptr, obs_init_s, obs_init_w = [0], [], []
    for o in range(nobs):
        w = model.obs_w[o]
        for s in np.nonzero(w)[0]:
            obs_init_s.append(int(s))
            obs_init_w.append(int(w[s]))
        obs_init_ptr.append(len(obs_init_s))
    for s in range(ns):
        for o in range(nobs):
            wv = int(model.obs_w[o][s])
            if wv != 0:
                obs_o.append(o)
                obs_wt.append(wv)
        obs_ptr.append(len(obs_o))
    has_obs = len(obs_o) > 0

    pack_r = ns < 1023
    tables = {
        "FT": np.ascontiguousarray(model.FT, np.uint64),
        "K_TBL": np.ascontiguousarray(model.K, np.uint64),
        "RFUN": np.asarray(rfun_arr, np.int16),
    }
    if pack_r:
        tables["R_PACK"] = np.asarray([r0[q] | (r1[q] << 10) | (sub1[q] << 20) for q in range(nr)], np.uint32)
    else:
        tables["R0"] = np.asarray(r0, np.uint16)
        tables["R1"] = np.asarray(r1, np.uint16)
        tables["SUB1"] = np.asarray(sub1, np.uint8)
    if max_ord > 2:
        tables["R2"] = np.asarray(r2, np.uint16)
        tables["SUB2"] = np.asarray(sub2, np.uint8)
    tables["SD_PTR"] = np.asarray(sd_ptr, np.uint32)
    tables["SD_K"] = np.asarray(sd_k or [0], np.uint64)
    tables["SD_PB"] = np.asarray(sd_pb or [0], np.uint32)
    if has_gen:
        tables["GEN_PTR"] = np.asarray(gen_ptr, np.uint32)
        tables["GEN_Q"] = np.asarray(gen_q, np.uint16)
    tables["FN_PTR"] = np.asarray(fn_ptr, np.uint32)
    tables["FN_Q"] = np.asarray(fn_q or [0], np.uint16)
    tables["ST_PTR"] = np.asarray(st_ptr, np.uint32)
    tables["ST_SV"] = np.asarray(st_sv or [0], np.uint32)
    if has_obs:
        tables["OBS_PTR"] = np.asarray(obs_ptr, np.uint32)
        tables["OBS_O"] = np.asarray(obs_o, np.uint16)
        tables["OBS_W"] = np.asarray(obs_wt, np.int64)
        tables["OBS_IPTR"] = np.asarray(obs_init_ptr, np.uint32)
        tables["OBS_IS"] = np.asarray(obs_init_s, np.uint16)
        tables["OBS_IW"] = np.asarray(obs_init_w, np.int64)

    t_off, cur = {}, 0
    for nm, arr in tables.items():
        cur = ((cur + 7) // 8) * 8
        t_off[nm] = cur
        cur += arr.nbytes
    tbl_as = "constant" if cur <= 65536 else "const device"
    ctype = {np.dtype(np.uint64): "ulong", np.dtype(np.int64): "long", np.dtype(np.uint32): "uint",
             np.dtype(np.uint16): "ushort", np.dtype(np.int16): "short", np.dtype(np.uint8): "uchar"}
    tbl_binds = "\n".join(
        f"    {tbl_as} {ctype[arr.dtype]}* {nm} = ({tbl_as} {ctype[arr.dtype]}*)(tbl + {t_off[nm]}UL);"
        for nm, arr in tables.items()
    )

    fscale_bits = _f64_msl.f64_bits(float(model.fscale))
    flim_bits = _f64_msl.f64_bits(4.0e18)
    half_bits = _f64_msl.f64_bits(0.5)

    used_dmath = set()

    def _py_expr_to_msl(expr_py: str) -> list[str]:
        tree = ast.parse(expr_py)
        tp = Transpiler({"math": math, "F": F, "T": T, "NAN": math.nan, "INF": math.inf}, {},
                        float_type=F64, soft_f64=True)
        types = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if node.id.startswith("_o"):
                    types[node.id] = I64
                elif node.id not in ("math", "float", "min", "max", "abs", "NAN", "INF"):
                    types[node.id] = F64
        out = []
        for stmt in tree.body:
            tp._emit_stmt(stmt, types, out, indent=0, declared=set(types.keys()))
        used_dmath.update(tp._soft_f64_dmath)
        return out

    def obs_src(o):
        return f"float(_o{o})"

    def emit_fallback_fn(k, dst_var, pad):
        py_lines = model.rate_code([k], obs_src)
        msl_lines = _py_expr_to_msl("\n".join(py_lines))
        vars_needed = {ln.split("=")[0].strip() for ln in msl_lines if ln.split("=")[0].strip().isidentifier()}
        used_obs = sorted({int(m.group(1)) for ln in py_lines for m in re.finditer(r"\b_o(\d+)\b", ln)})
        out = [f"{pad}{{"]
        for o in used_obs:
            out.append(f"{pad}  long _o{o} = _obs[{o}];")
        if vars_needed:
            out.append(pad + "  f64_t " + ", ".join(sorted(vars_needed)) + ";")
        out.extend(pad + "  " + ln for ln in msl_lines)
        out.append(f"{pad}  g{k} = f64_mul(g{k}, {fscale_bits});")
        out.append(f"{pad}  {dst_var} = f64_ge(g{k}, {flim_bits}) ? 0x4000000000000000UL : (f64_gt(g{k}, 0UL) ? f64_to_u64(f64_add(g{k}, {half_bits})) : 0UL);")
        out.append(f"{pad}}}")
        return out

    def emit_eval_fns(dst_arr, pad):
        out = []
        for k in range(nfn):
            dst = f"{dst_arr}[{k}]"
            if int(model.ft_obs[k]) < 0:
                out.extend(emit_fallback_fn(k, dst, pad))
            elif int(model.ft_obs2[k]) < 0:
                o1, l1, off = int(model.ft_obs[k]), int(model.ft_len[k]), int(model.ft_off[k])
                out.append(f"{pad}{{ long _q = _obs[{o1}]; if ((ulong)_q < {l1}UL) {{ {dst} = FT[{off}UL + (ulong)_q]; }} else {{")
                out.extend(emit_fallback_fn(k, dst, pad + "    "))
                out.append(f"{pad}  }} }}")
            else:
                o1, o2 = int(model.ft_obs[k]), int(model.ft_obs2[k])
                l1, l2, off = int(model.ft_len[k]), int(model.ft_len2[k]), int(model.ft_off[k])
                out.append(f"{pad}{{ long _q = _obs[{o1}]; long _r = _obs[{o2}]; if (((ulong)_q < {l1}UL) && ((ulong)_r < {l2}UL)) {{")
                out.append(f"{pad}    {dst} = FT[{off}UL + (ulong)_q * {l2}UL + (ulong)_r];")
                out.append(f"{pad}  }} else {{")
                out.extend(emit_fallback_fn(k, dst, pad + "    "))
                out.append(f"{pad}  }} }}")
        return "\n".join(out)

    if pack_r:
        def ff_code(var, qexpr, rp="_rp"):
            tail = f" * (ulong)(uint)(x[R2[{qexpr}]] - (int)SUB2[{qexpr}])" if max_ord > 2 else ""
            return f"uint {rp} = R_PACK[{qexpr}]; ulong {var} = (ulong)(uint)x[{rp} & 1023u] * (ulong)(uint)(x[({rp} >> 10) & 1023u] - (int)({rp} >> 20)){tail};"
    else:
        def ff_code(var, qexpr, rp="_rp"):
            tail = f" * (ulong)(uint)(x[R2[{qexpr}]] - (int)SUB2[{qexpr}])" if max_ord > 2 else ""
            return f"ulong {var} = (ulong)(uint)x[R0[{qexpr}]] * (ulong)(uint)(x[R1[{qexpr}]] - (int)SUB1[{qexpr}]){tail};"

    def term_code(var, qexpr, rp="_rp"):
        return (f"{ff_code(var + '_ff', qexpr, rp)} "
                f"int {var}_fk = (int)RFUN[{qexpr}]; "
                f"ulong {var} = (({var}_fk < 0) ? K_TBL[{qexpr}] : kf[{var}_fk]) * {var}_ff;")

    sb_decl = f"    ulong SB[{nsuper}];\n    for (uint i = 0u; i < {nsuper}u; i++) SB[i] = 0UL;" if nsuper else ""
    sb_init_add = f"        SB[q >> {block_shift + super_shift}u] += aq;" if nsuper else ""
    sb_upd_add = f"                SB[pb >> {16 + super_shift}u] += diff;" if nsuper else ""
    sb_gen_add = f"                    SB[gq >> {block_shift + super_shift}u] += gdiff;" if nsuper else ""
    sb_fn_add = f"                    SB[fq >> {block_shift + super_shift}u] += fdiff;" if nsuper else ""

    if nsuper:
        sb_step = 1 << super_shift
        bscan = f"""        uint sb = 0u;
        while (sb + 1u < {nsuper}u) {{
            ulong v = SB[sb];
            if (r < v) break;
            r -= v;
            sb++;
        }}
        uint b = sb << {super_shift}u;
        uint bend = min(b + {sb_step}u, {nblocks}u) - 1u;
        while (b < bend) {{
            ulong v = B[b];
            if (r < v) break;
            r -= v;
            b++;
        }}"""
    else:
        bscan = f"""        uint b = 0u;
        while (b + 1u < {nblocks}u) {{
            ulong v = B[b];
            if (r < v) break;
            r -= v;
            b++;
        }}"""

    if unit_stoich:
        dv_setup = "            ulong neg = (ulong)(long)(dv >> 31);"
        apply_dv = lambda expr: f"((({expr}) ^ neg) - neg)"
    else:
        dv_setup = "            ulong udv = (ulong)(long)dv;"
        apply_dv = lambda expr: f"(({expr}) * udv)"

    if skip_zero_partner:
        sd_body = f"""                uint pb = SD_PB[p];
                int xp = x[pb & 0xFFFFu];
                if (xp != 0) {{
                    ulong diff = {apply_dv("SD_K[p] * (ulong)(uint)xp")};
                    B[pb >> 16] += diff;
{sb_upd_add}
                    dsum += diff;
                }}"""
    else:
        sd_body = f"""                uint pb = SD_PB[p];
                ulong diff = {apply_dv("SD_K[p] * (ulong)(uint)x[pb & 0xFFFFu]")};
                B[pb >> 16] += diff;
{sb_upd_add}
                dsum += diff;"""

    gen_block = ""
    if has_gen:
        gen_block = f"""            uint gp0 = GEN_PTR[sp], gp1 = GEN_PTR[sp + 1u];
            if (gp0 < gp1) {{
                for (uint gp = gp0; gp < gp1; gp++) {{
                    uint gq = GEN_Q[gp];
                    x[sp] = x_old;
                    {{ {term_code("_oa", "gq", "_rp1")}
                    x[sp] = x_new;
                    {term_code("_na", "gq", "_rp2")}
                    ulong gdiff = _na - _oa;
                    B[gq >> {block_shift}u] += gdiff;
{sb_gen_add}
                    tot += gdiff; }}
                }}
            }}"""

    obs_init_code = ""
    obs_upd_code = ""
    if has_obs:
        obs_init_code = f"""    long _obs[{max(nobs, 1)}];
    for (uint o = 0u; o < {nobs}u; o++) {{
        long _acc = 0L;
        for (uint p = OBS_IPTR[o], pe = OBS_IPTR[o + 1u]; p < pe; p++) _acc += (long)x[OBS_IS[p]] * OBS_IW[p];
        _obs[o] = _acc;
    }}"""
        obs_upd_code = """            for (uint op = OBS_PTR[sp], ope = OBS_PTR[sp + 1u]; op < ope; op++) {
                _obs[OBS_O[op]] += (long)dv * OBS_W[op];
                obs_dirty = true;
            }"""
    else:
        obs_init_code = f"    long _obs[{max(nobs, 1)}]; _obs[0] = 0L; (void)_obs;"

    fn_recompute_all = emit_eval_fns("nkf", "            ")
    fn_init_eval = emit_eval_fns("kf", "    ")
    kf_or_init = " | ".join(f"kf[{k}]" for k in range(nfn))
    kf_or_step = " | ".join(f"nkf[{k}]" for k in range(nfn))
    from ._py2msl import soft_f64_dmath_msl
    soft_f64_defs = _f64_msl.F64_CLOCK_MSL + "\n" + _f64_msl.F64_MATH_MSL + "\n" + soft_f64_dmath_msl(used_dmath)

    msl = f"""#include <metal_stdlib>
#pragma clang fp contract(off)
using namespace metal;
{_metal_agx_clock_defs()}
{soft_f64_defs}

kernel void kern(
    device int* X [[buffer(0)]],
    device ulong* S [[buffer(1)]],
    device long* EV [[buffer(2)]],
    device ulong* MX [[buffer(3)]],
    {tbl_as} uchar* tbl [[buffer(4)]],
    constant uchar* scl [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{{
    long nwalkers = *(constant long*)(scl + 8UL);
    if ((long)gid >= nwalkers) return;
    long tauticks = *(constant long*)(scl + 24UL);
    float clkscale_eff = *(constant float*)(scl + 32UL);
{tbl_binds}
    long base = (long)gid * {ns}L;
    int x[{ns + 1}];
    for (uint k = 0u; k < {ns}u; k++) x[k] = X[base + (long)k];
    x[{ns}] = 1;
{obs_init_code}
    ulong kf[{nfn}];
{fn_init_eval}
    ulong B[{nblocks}];
    for (uint i = 0u; i < {nblocks}u; i++) B[i] = 0UL;
{sb_decl}
    ulong tot = 0UL;
    bool kf_ovf = (({kf_or_init}) >= 0x4000000000000000UL);
    if (!kf_ovf) {{
        for (uint q = 0u; q < {nr}u; q++) {{
            {term_code("aq", "q")}
            B[q >> {block_shift}u] += aq;
{sb_init_add}
            tot += aq;
        }}
    }}
    ulong s = S[gid];
    long t = 0L, ev = 0L;
    ulong mx = 0UL;
    while (true) {{
        if (kf_ovf) {{ ev = {int(OVERFLOW)}L; break; }}
        if (tot == 0UL) break;
        if (tot >= 0x4000000000000000UL) {{ ev = {int(OVERFLOW)}L; break; }}
        if (tot > mx) mx = tot;
        s += 0x9E3779B97F4A7C15UL;
        ulong z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z1 = z ^ (z >> 31UL);
        s += 0x9E3779B97F4A7C15UL;
        float _clkt = (_nlog_rawE(z1 >> 40UL) / _u64_to_f32_lt62(tot)) * clkscale_eff;
        t += _f32_clock_ticks(_clkt);
        if (t > tauticks) break;
        z = s;
        z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
        ulong z2 = z ^ (z >> 31UL);
        ulong r = mulhi(z2, tot);
{bscan}
        uint j = b << {block_shift}u;
        uint jend = min(j + {bs}u, {nr}u) - 1u;
        while (j < jend) {{
            {term_code("aq", "j")}
            if (r < aq) break;
            r -= aq;
            j++;
        }}
        uint sp0 = ST_PTR[j], sp1 = ST_PTR[j + 1u];
        bool obs_dirty = false;
        for (uint k = sp0; k < sp1; k++) {{
            uint sv = ST_SV[k];
            uint sp = sv & 0xFFFFu;
            int dv = (int)(short)(sv >> 16);
            int x_old = x[sp];
            int x_new = x_old + dv;
            x[sp] = x_new;
{obs_upd_code}
{dv_setup}
            uint dp0 = SD_PTR[sp], dp1 = SD_PTR[sp + 1u];
            ulong dsum = 0UL;
            for (uint p = dp0; p < dp1; p++) {{
{sd_body}
            }}
            tot += dsum;
{gen_block}
        }}
        if (obs_dirty) {{
            ulong nkf[{nfn}];
{fn_recompute_all}
            if (({kf_or_step}) >= 0x4000000000000000UL) {{
                kf_ovf = true;
            }} else {{
                for (uint fk = 0u; fk < {nfn}u; fk++) {{
                    ulong nv = nkf[fk];
                    ulong ov = kf[fk];
                    if (nv != ov) {{
                        ulong dkf = nv - ov;
                        kf[fk] = nv;
                        for (uint fp = FN_PTR[fk], fpe = FN_PTR[fk + 1u]; fp < fpe; fp++) {{
                            uint fq = FN_Q[fp];
                            {ff_code("_ff", "fq", "_frp")}
                            ulong fdiff = dkf * _ff;
                            B[fq >> {block_shift}u] += fdiff;
{sb_fn_add}
                            tot += fdiff;
                        }}
                    }}
                }}
            }}
        }}
        ev += 1L;
    }}
    for (uint k = 0u; k < {ns}u; k++) X[base + (long)k] = x[k];
    S[gid] = s; EV[gid] += ev; if (mx > MX[gid]) MX[gid] = mx;
}}
"""
    return msl, tables


def _build_metal_generated_pair(backend, model, guard=False, counts=True):
    """Build a direct Metal _MetalPair for generated kernels when applicable."""
    from . import species_kernel as sk
    from ._backend import _MetalPair
    if sk.CLOCK != "int" or model.nr < 1:
        return None
    tables = {}
    if model.has_functions:
        if model.nfn >= 1:
            if (not guard) and (model.ns > 64 or model.nr > 64) and _can_use_metal_block_incr_fn(model):
                try:
                    msl, tables = _metal_block_incr_fn_msl(model)
                except Exception:
                    return None
            elif model.ns <= 64 and model.nr <= 128:
                try:
                    msl = _metal_small_fn_msl(model, guard=guard, counts=counts)
                    tables = {"FT": np.ascontiguousarray(model.FT, np.uint64)}
                except Exception:
                    return None
            else:
                return None
        else:
            return None
    elif model.nr <= 32:
        msl = _metal_small_msl(model, guard=guard, counts=counts, include_sched=False)
    elif _can_use_metal_block_incr(model):
        msl, tables = _metal_block_incr_msl(model, guard=guard, counts=counts)
    else:
        return None
    sig = [
        ("X", "array", "int", "i"),
        ("S", "array", "ulong", "Q"),
        ("EV", "array", "long", "q"),
        ("MX", "array", "ulong", "Q"),
        ("tbl", "array", "uchar", "B"),
        ("scl", "bytes", "uchar", "B"),
    ]
    scalars = {"tau": "float", "nwalkers": "long", "clkscale": "float", "tauticks": "long", "clkscale_eff": "float"}
    invs = float(F(2.0 ** -model.scale_bits))
    has_small_sched = (not model.has_functions) and (not guard) and (model.nr <= 32)
    pair = _MetalPair(backend, msl, (None, None, []), ("kern", sig, ["X", "S", "EV", "MX"]), tables, scalars,
                      const_invs=invs)
    pair._gen_model = model if has_small_sched else None
    pair._gen_msl = True if has_small_sched else None
    pair._gen_sig = sig
    pair._gen_sched_kernels = None
    pair._gen_tot_buf = None
    return pair


def _launch_gen_scheduled(pair, blocks, tpb, arrays, scalars, chunks=1,
                          gpu_sort=False, schedule="static", refill_k=64, persistent_blocks=None):
    """Run Metal GpuEngineG with opt-in 256-bucket CLZ LPT gpu_sort and/or persistent refill."""
    from . import _metal
    from ._backend import MetalSortWorkspace, build_metal_sort_ops
    nw = int(scalars["nwalkers"])
    use_refill = (schedule == "refill")
    do_sort = bool(gpu_sort and nw > 32)
    if pair._gen_msl is None:
        # Fallback for block-incr / functional / guarded models without small_sched entry points
        pair.launch_walk(blocks, tpb, arrays, scalars, repeat=chunks)
        return
    if pair._gen_sched_kernels is None:
        sched_msl = _metal_small_msl(pair._gen_model, guard=False, include_sched=True)
        p_sig = [("X", "array", "int", "i"), ("TOT", "array", "ulong", "Q"), ("scl", "bytes", "uchar", "B")]
        o_sig = list(pair._gen_sig) + [("ORD", "array", "uint", "I")]
        r_sig = list(pair._gen_sig) + [("CTR", "array", "uint", "I"), ("ORD", "array", "uint", "I")]
        pair._gen_sched_kernels = (
            _metal.MetalKernel(sched_msl, "kern_prop", p_sig),
            _metal.MetalKernel(sched_msl, "kern_ord", o_sig),
            _metal.MetalKernel(sched_msl, "kern_refill", r_sig),
        )
    k_prop, k_ord, k_refill = pair._gen_sched_kernels
    if pair._sort_ws is None:
        pair._sort_ws = MetalSortWorkspace(nw)
    pair._sort_ws.ensure(nw)
    if do_sort and (pair._gen_tot_buf is None or pair._gen_tot_buf.shape[0] < nw):
        if pair._gen_tot_buf is not None:
            pair._gen_tot_buf.release()
        pair._gen_tot_buf = _metal.device_array(nw, np.uint64, storage_mode=_metal.STORAGE_PRIVATE, zero=False)
    with pair._launch_lock:
        pair._write_scalars(scalars)
        sview = pair._scalar_view.copy()
        ops = []
        if do_sort:
            ops.append({"kernel": k_prop, "blocks": int(blocks), "tpb": int(tpb),
                        "args": (arrays["X"], pair._gen_tot_buf, sview)})
            ops.extend(build_metal_sort_ops("tot", pair._gen_tot_buf, nw, pair._sort_ws))
        base_args = (arrays["X"], arrays["S"], arrays["EV"], arrays["MX"], pair.tbl, sview)
        if use_refill:
            wb = persistent_blocks if persistent_blocks is not None else min(64, max(1, int(blocks) // 2))
            if int(chunks) == 1:
                cv = pair._sort_ws.ctr._mapped_view()
                cv[0] = 0; cv[1] = max(1, int(refill_k)); cv[2] = 1 if do_sort else 0; cv[3] = 0
                ops.append({"kernel": k_refill, "blocks": int(wb), "tpb": int(tpb),
                            "args": base_args + (pair._sort_ws.ctr, pair._sort_ws.order)})
                _metal.dispatch_batch(ops, single_encoder=True)
            else:
                if ops:
                    _metal.dispatch_batch(ops, single_encoder=True)
                for _ in range(int(chunks)):
                    cv = pair._sort_ws.ctr._mapped_view()
                    cv[0] = 0; cv[1] = max(1, int(refill_k)); cv[2] = 1 if do_sort else 0; cv[3] = 0
                    _metal.dispatch_batch([{"kernel": k_refill, "blocks": int(wb), "tpb": int(tpb),
                                            "args": base_args + (pair._sort_ws.ctr, pair._sort_ws.order)}],
                                          single_encoder=True)
        elif do_sort:
            ops.append({"kernel": k_ord, "blocks": int(blocks), "tpb": int(tpb),
                        "args": base_args + (pair._sort_ws.order,), "repeat": int(chunks)})
            _metal.dispatch_batch(ops, single_encoder=True)
        else:
            pair.launch_walk(blocks, tpb, arrays, scalars, repeat=chunks)


class CpuEngineG:
    def __init__(self, model, style="auto", block_size=None, simd=False, guard=False, counts=True):
        style, block_size = _resolved_style(model, style, block_size, "cpu")
        self.guard, self.counts = bool(guard), bool(counts)
        if self.guard:
            style, block_size = "stored", None
        self.m, self.style, self.block_size = model, style, block_size
        self.FT = np.ascontiguousarray(model.FT)
        mulhi = cpu_intrinsics()[1]
        key = _key(model, style, "cpu", block_size, mulhi is not None, False, self.guard, self.counts, True)
        self._key = key
        if key in _CACHE:
            self._run, self.compile_seconds = _CACHE[key], 0.0
            self._setup_simd(simd)
            return
        t0 = time.perf_counter()
        w = nb.njit(error_model="numpy")(make_walker(model, style, block_size=block_size, mulhi=mulhi,
                                                    guard=self.guard, counts=self.counts, det=True))

        @nb.njit(parallel=True, error_model="numpy")
        def run(X, S, EV, MX, tau, FT):
            for i in nb.prange(X.shape[0]):
                s, ev, mx = w(X, i, S[i], tau, FT)
                S[i] = s
                EV[i] += ev
                if mx > MX[i]:
                    MX[i] = mx
        self._run = run
        x = np.ascontiguousarray(np.tile(model.x0, (2, 1)), dtype=np.int32)
        _on_big_stack(lambda: run(x, seeds_for(2, 1), np.zeros(2, np.int64), np.zeros(2, np.uint64), 0.0,
                                  np.ascontiguousarray(model.FT)))
        self.compile_seconds = time.perf_counter() - t0
        _CACHE[key] = run
        self._setup_simd(simd)
        return

    def _setup_simd(self, simd):
        self.simd = None
        if simd is False:
            self.simd_reason = "off"
            return
        if self.guard:
            self.simd_reason = "not applicable (guard=True uses the guarded scalar walker)"
            if simd:
                raise ValueError("simd=True: " + self.simd_reason)
            return
        from . import _simd
        if not _simd.usable(self.m):
            self.simd_reason = ("not applicable (needs mass action, the integer clock and at most %d reactions; "
                                "EZG_SIMD=0 turns it off)" % _simd.MAX_REACTIONS)
            if simd:
                raise ValueError("simd=True: " + self.simd_reason)
            return
        key = (self._key, bool(simd))
        if key not in _SIMD:
            try:
                w = _simd.SimdWalker(self.m)
                if not self._simd_matches(w):
                    raise RuntimeError("the SIMD walker did not reproduce the scalar walker")
                use = True if simd else self._simd_faster(w)
                _SIMD[key] = (w if use else None, "on" if use else "slower than the scalar walker on this machine")
            except Exception as e:
                if simd:
                    raise
                _SIMD[key] = (None, "unavailable (%s: %s)" % (type(e).__name__, e))
        self.simd, self.simd_reason = _SIMD[key]

    def _probe(self, n, tau, seed):
        X = np.ascontiguousarray(np.tile(self.m.x0, (n, 1)), dtype=np.int32)
        return [X, seeds_for(n, seed), np.zeros(n, np.int64), np.zeros(n, np.uint64)]

    PROBE_EVENTS = 128                 # events per walker the exactness check must see (after a warm-up)

    def _start_states(self, n, seed):
        """Start states for the checks: x0, or x0 with a few molecules added where nothing can fire at x0, then
        advanced by the scalar walker, so the checks see evolved states rather than the start alone."""
        m = self.m
        X = np.ascontiguousarray(np.tile(np.asarray(m.x0), (n, 1)), dtype=np.int32)
        if not float(m.propensities(m.x0)[0].sum()) > 0:
            X = X + np.random.default_rng(seed).integers(0, 4, X.shape).astype(np.int32)
        st = [X, seeds_for(n, seed), np.zeros(n, np.int64), np.zeros(n, np.uint64)]
        self._rounds(st, 32)
        st[2][:] = 0
        st[3][:] = 0
        return st

    def _rounds(self, st, events, run=None, taus=None, max_rounds=24):
        """Advance the walkers by about `events` events each, in rounds whose length follows their current total
        rate (a model that speeds up does not overshoot by orders of magnitude). With `taus`, replay those round
        lengths instead. Returns the round lengths and the seconds spent in `run`."""
        run = run or (lambda X, S, EV, MX, tau: self._run(X, S, EV, MX, tau, self.FT))
        out, sec = [], 0.0
        if taus is not None:
            for tau in taus:
                t0 = time.perf_counter(); run(*st, tau); sec += time.perf_counter() - t0
            return taus, sec
        X, EV = st[0], st[2]
        start = EV.copy()
        for _ in range(max_rounds):
            ok = EV >= 0
            if not ok.any():
                break
            done = float(np.mean(EV[ok] - start[ok]))
            if done < 0 or done >= events:
                break
            rate = np.asarray(self.m.propensities(X[ok]), np.float64).sum(1)
            rate = rate[np.isfinite(rate) & (rate > 0)]
            if not len(rate):
                break
            tau = 0.5 * (events - done) / float(np.median(rate))
            t0 = time.perf_counter(); run(*st, tau); sec += time.perf_counter() - t0
            out.append(tau)
        return out, sec

    def _simd_matches(self, w):
        """Both walkers on the same 37 walkers (a partial batch of lanes), from evolved states, over the same rounds:
        identical in every array, and at least PROBE_EVENTS events per walker seen. Raises if the model could not
        be made to fire that often (an exactness check that runs no events checks nothing)."""
        base = self._start_states(37, 20261007)
        A = [a.copy() for a in base]
        B = [a.copy() for a in base]
        taus, _ = self._rounds(A, self.PROBE_EVENTS)
        self._rounds(B, None, run=lambda X, S, EV, MX, tau: w.run(X, S, EV, MX, tau), taus=taus)
        if (A[2] < 0).any() or float(np.mean(A[2])) < self.PROBE_EVENTS / 2:
            raise RuntimeError("the exactness check could not run %d events per walker" % self.PROBE_EVENTS)
        return all(np.array_equal(a, b) for a, b in zip(A, B))

    def _simd_faster(self, w):
        """Time both walkers on a few million events, all threads, from evolved states, over the same rounds; keep
        the SIMD one if it is clearly faster."""
        T = max(1, nb.get_num_threads())
        n = 8 * 16 * T
        base = self._start_states(n, 7)
        A = [a.copy() for a in base]
        B = [a.copy() for a in base]
        events = 3.0e6 / n
        taus, t_scalar = self._rounds(A, events)
        if not taus or (A[2] < 0).any():
            raise RuntimeError("the timing probe overflowed or stopped before completing")
        _, t_simd = self._rounds(B, None, run=lambda X, S, EV, MX, tau: w.run(X, S, EV, MX, tau), taus=taus)
        if (B[2] < 0).any():
            raise RuntimeError("the timing probe overflowed or stopped before completing")
        self.simd_timing = (t_simd, t_scalar)
        return t_simd < 0.95 * t_scalar

    def segment(self, X, seed, tau, chunks=1, count=False):
        """Run every row of X (n, ns) for time tau; returns the dict ezgillespz.make_engine describes (check out["flag"]).
        seed picks the random numbers of every walker: the same seed, X and tau give the same walkers. In a loop of
        segments use a new seed for each call (seed + step): reusing one replays the same numbers every step and
        gives the wrong law, with no error (audit 1 Dec A4)."""
        _inputs.segment_args(X, self.m.ns, tau, chunks)
        X = np.ascontiguousarray(X, dtype=np.int32).copy(); n = len(X)
        x0max = X.max(axis=1) if X.shape[1] else np.zeros(n, np.int32)
        S = seeds_for(n, seed); EV = np.zeros(n, np.int64); MX = np.zeros(n, np.uint64)
        t0 = time.perf_counter()
        with parallel_chunks(n):
            for _ in range(chunks):
                if self.simd is not None:
                    self.simd.run(X, S, EV, MX, tau / chunks)
                else:
                    self._run(X, S, EV, MX, tau / chunks, self.FT)
        dt = time.perf_counter() - t0
        _sk.count_wraps(x0max, X, EV, _gain(self.m))                     # flag "count" (audit 1 Dec 2026 A2)
        return {"X": X, "events": EV, "max_total": MX, "seconds": dt, "init_seconds": 0.0, "flag": _sk.flag_of(EV)}


class GpuEngineG:
    """Generated-code kernel on a GPU (CUDA or Metal; see ezgillespz._backend).

    One function is written per model.  CUDA compiles it with Numba; Metal compiles direct MSL (or transpiles
    fallback cases).  Either way the walker keeps a walker's counts in registers (or block-incremental L1 state)
    and reads the rates as literals.  ``guard=True`` enables the exact wrap guard on both CUDA
    and Metal. ``reuse_workspace=True`` retains one exact-walker-count set of input and accumulator buffers
    between calls; outputs remain host snapshots and ``release()`` drops the retained buffers. The default
    allocates per segment.
    """

    def __init__(self, model, style="auto", tpb=128, backend=None, block_size=None, guard=False, counts=True,
                 reuse_workspace=False, gpu_sort=False, schedule="static", refill_k=64, persistent_blocks=None):
        from ._backend import GpuKernelSpec, KernelSpec, get_backend
        self.backend = backend or get_backend("auto")
        if self.backend is None:
            from ._backend import no_gpu_error
            raise no_gpu_error()
        if not isinstance(schedule, str) or schedule not in ("static", "refill"):
            raise ValueError(f"schedule must be 'static' or 'refill', got {schedule!r}")
        if isinstance(refill_k, bool) or int(refill_k) != refill_k or int(refill_k) < 1:
            raise ValueError(f"refill_k must be a whole number >= 1, got {refill_k!r}")
        if persistent_blocks is not None and (
                isinstance(persistent_blocks, bool) or int(persistent_blocks) != persistent_blocks
                or int(persistent_blocks) < 1):
            raise ValueError(f"persistent_blocks must be a whole number >= 1 or None, got {persistent_blocks!r}")
        self.guard, self.counts = bool(guard), bool(counts)
        if self.backend.name == "metal" and style == "auto":
            style, block_size = "stored", None
        elif self.guard and style == "auto":
            style, block_size = "stored", None
        else:
            style, block_size = _resolved_style(model, style, block_size, "gpu")
        self.m, self.style, self.tpb, self.block_size = model, style, tpb, block_size
        self.gpu_sort = bool(gpu_sort)
        self.schedule = schedule
        self.refill_k = int(refill_k)
        self.persistent_blocks = None if persistent_blocks is None else int(persistent_blocks)
        self._init_workspace(reuse_workspace)

        _native_popc, native_mulhi = getattr(self.backend, "integer_intrinsics", lambda: (None, None))()
        native_clz = getattr(self.backend, "clz_intrinsic", lambda: None)()
        self.det = self.backend.name != "metal"           # Metal: float32 kernels, its translator keeps math.*
        key = _key(model, style, self.backend.name, block_size, native_mulhi is not None, native_clz is not None,
                   self.guard, self.counts, self.det)
        if key in _CACHE:
            self._kernels, self.compile_seconds = _CACHE[key], 0.0      # was self._kern: a second engine for the same model failed
        else:
            t0 = time.perf_counter()

            pair = None
            if self.backend.name == "metal" and style == "stored":
                pair = _build_metal_generated_pair(self.backend, model, guard=self.guard, counts=self.counts)
            if pair is not None:
                self._kernels = pair
            else:
                if self.guard and self.backend.name == "metal":
                    raise NotImplementedError(
                        "guard=True on Metal requires a direct-MSL generated kernel "
                        "(CLOCK='int', style='stored', supported network size/order)"
                    )
                nlog_fn = make_nlog_clz(native_clz) if native_clz is not None else _nlog
                w = make_walker(model, style, self.backend.device_function(nlog_fn), block_size, native_mulhi,
                                guard=self.guard, counts=self.counts, det=self.det,
                                djit=self.backend.device_function, dkey=self.backend.name)
                constants = {k: v for k, v in w.__ezg_env__.items() if k != "walker"}   # the rate literals
                walk = KernelSpec(
                    "kern", self.backend.device_function(w), scalars={"tau": np.float64},
                    tables=[("FT", np.ascontiguousarray(model.FT))],
                    arrays={"X": (np.int32, model.ns), "S": (np.uint64, None),
                            "EV": (np.int64, None), "MX": (np.uint64, None)},
                    subs={"i": None, "s": "S"},
                    writeback=[("set", "S", 0), ("add", "EV", 1), ("max", "MX", 2)],
                    constants=constants, module_globals=dict(globals()), nofma=bool(model.has_functions))
                self._kernels = self.backend.build(GpuKernelSpec(key, None, self.backend.finish_spec(walk)))
            self.compile_seconds = time.perf_counter() - t0
            _CACHE[key] = self._kernels

        has_sched_opts = (self.gpu_sort or self.schedule != "static"
                          or self.refill_k != 64 or self.persistent_blocks is not None)
        if has_sched_opts and not (self.backend.name == "metal" and getattr(self._kernels, "_gen_msl", None)):
            warnings.warn(
                "gpu_sort/schedule/refill_k/persistent_blocks only take effect on Metal for small (nr <= 32), "
                "unguarded, non-functional stored-style models; ignoring these options",
                UserWarning,
                stacklevel=2,
            )

    def bytes_per_walker(self):
        return self.m.ns * 4 + 8 + 8 + 8

    def segment(self, X, seed, tau, chunks=1, count=False):
        """Run every row of X (n, ns) for time tau; returns the dict ezgillespz.make_engine describes (check out["flag"]).
        seed picks the random numbers of every walker: the same seed, X and tau give the same walkers. In a loop of
        segments use a new seed for each call (seed + step): reusing one replays the same numbers every step and
        gives the wrong law, with no error (audit 1 Dec A4)."""
        _inputs.segment_args(X, self.m.ns, tau, chunks)
        # The retained workspace is mutable. Serialize reuse, release and host snapshots per engine.
        with self._workspace_lock:
            return self._segment(X, seed, tau, chunks, count)

    def _init_workspace(self, reuse_workspace):
        import threading

        self.reuse_workspace = bool(reuse_workspace)
        self._workspace = None
        self._workspace_lock = threading.RLock()

    def release(self):
        """Drop the one retained segment workspace, if ``reuse_workspace=True``."""
        with self._workspace_lock:
            self._workspace = None
            self._metal_scratch = None

    @staticmethod
    def _copy_into(dst, src):
        src = np.ascontiguousarray(src)
        if hasattr(dst, "copy_to_device"):
            dst.copy_to_device(src)
        else:
            dst.copy_from(src)

    def _workspace_for(self, n, X, seed):
        be = self.backend
        is_metal = (be.name == "metal")
        if self.reuse_workspace and self._workspace is not None and self._workspace["n"] == n:
            ws = self._workspace
            self._copy_into(ws["X"], X)
            if is_metal:
                ws["S"].copy_from(seeds_for(n, seed))
                ws["EV"].zero()
                ws["MX"].zero()
            else:
                self._copy_into(ws["S"], seeds_for(n, seed))
                if hasattr(ws["EV"], "zero"):
                    ws["EV"].zero()
                    ws["MX"].zero()
                else:
                    self._copy_into(ws["EV"], ws["zero_EV"])
                    self._copy_into(ws["MX"], ws["zero_MX"])
            return ws

        # Build replacements locally. If allocation fails, the previous shape remains releasable.
        if is_metal:
            from . import _metal as _mt
            dS = _mt.device_array(n, np.uint64, zero=False)
            dS.copy_from(seeds_for(n, seed))
            ws = {"n": n,
                  "X": be.to_device(X), "S": dS,
                  "EV": be.device_array(n, np.int64), "MX": be.device_array(n, np.uint64)}
        else:
            zero_EV = np.zeros(n, np.int64)
            zero_MX = np.zeros(n, np.uint64)
            ws = {"n": n,
                  "X": be.to_device(X), "S": be.to_device(seeds_for(n, seed)),
                  "EV": be.to_device(zero_EV), "MX": be.to_device(zero_MX),
                  "zero_EV": zero_EV, "zero_MX": zero_MX}
        if self.reuse_workspace:
            self._workspace = ws
        return ws

    def _segment(self, X, seed, tau, chunks=1, count=False):
        be = self.backend
        n = len(X)
        X = np.ascontiguousarray(X, dtype=np.int32)
        ws = self._workspace_for(n, X, seed)
        dX, dS, dEV, dMX = ws["X"], ws["S"], ws["EV"], ws["MX"]
        blocks = (n + self.tpb - 1) // self.tpb
        arrays = dict(X=dX, S=dS, EV=dEV, MX=dMX)
        be.synchronize()
        t0 = time.perf_counter()
        if (be.name == "metal"
                and (getattr(self, "gpu_sort", False) or getattr(self, "schedule", "static") != "static")
                and hasattr(self._kernels, "_gen_msl")):
            _launch_gen_scheduled(
                self._kernels, blocks, self.tpb, arrays, {"tau": tau / chunks, "nwalkers": n},
                chunks=chunks, gpu_sort=getattr(self, "gpu_sort", False),
                schedule=getattr(self, "schedule", "static"),
                refill_k=getattr(self, "refill_k", 64),
                persistent_blocks=getattr(self, "persistent_blocks", None),
            )
        elif chunks > 1 and be.name == "metal":
            self._kernels.launch_walk(blocks, self.tpb, arrays, {"tau": tau / chunks, "nwalkers": n}, repeat=chunks)
        else:
            for _ in range(chunks):
                self._kernels.launch_walk(blocks, self.tpb, arrays, {"tau": tau / chunks, "nwalkers": n})
        be.synchronize()
        dt = time.perf_counter() - t0
        take = lambda d: d.take_host() if (not self.reuse_workspace and hasattr(d, "take_host")) else d.copy_to_host()
        Xo, EV = take(dX), take(dEV)
        if be.name != "metal":        # Metal's walker counts in int32 (no int64 registers): not this test (KNOWN_ISSUES)
            _sk.count_wraps(X.max(axis=1) if X.shape[1] else np.zeros(n, np.int32), Xo, EV, _gain(self.m))
        return {"X": Xo, "events": EV, "max_total": take(dMX),
                "seconds": dt, "init_seconds": 0.0, "flag": _sk.flag_of(EV)}

    def _inplace_scratch(self, n):
        """Persistent Metal shared-memory scratch buffers (S, EV, MX) of capacity >= n."""
        sc = getattr(self, "_metal_scratch", None)
        if sc is not None and sc["cap"] >= n:
            return sc
        cap = max(int(n), 256)
        if sc is not None:
            cap = max(cap, int(sc["cap"] * 1.25))
        be = self.backend
        dS = be.device_array(cap, np.uint64)
        dEV = be.device_array(cap, np.int64)
        dMX = be.device_array(cap, np.uint64)
        sc = {"cap": cap, "S": dS, "EV": dEV, "MX": dMX,
              "S_v": dS._mapped_view(), "EV_v": dEV._mapped_view(), "MX_v": dMX._mapped_view()}
        self._metal_scratch = sc
        return sc

    def run_metal_inplace(self, dX, n, seed, tau, chunks=1):
        """Zero-copy unified-memory Metal segment: mutates `dX` (MetalArray, rows >= n) in place and
        returns mapped views of events/max_total with zero memmove copies and zero per-segment allocs."""
        _inputs.segment_args(None, self.m.ns, tau, chunks)
        if isinstance(n, bool) or int(n) != n or int(n) < 0:
            raise ValueError("run_metal_inplace: n must be a whole number >= 0, got %r" % (n,))
        n = int(n)
        chunks = int(chunks)
        if hasattr(dX, "shape"):
            if len(dX.shape) == 2 and (dX.shape[1] != self.m.ns or dX.shape[0] < n):
                raise ValueError(
                    "run_metal_inplace: dX must have shape (>= %d, %d), got %s" % (n, self.m.ns, dX.shape)
                )
            if len(dX.shape) == 1 and dX.shape[0] < n * self.m.ns:
                raise ValueError(
                    "run_metal_inplace: 1D dX must have length >= %d, got %d" % (n * self.m.ns, dX.shape[0])
                )
        with self._workspace_lock:
            sc = self._inplace_scratch(n)
            if n == 0:
                return {"events": sc["EV_v"][:0], "max_total": sc["MX_v"][:0], "seconds": 0.0, "init_seconds": 0.0}
            sc["S_v"][:n] = np.random.default_rng(_inputs.check_seed(seed)).integers(1, 2 ** 63 - 1, size=n, dtype=np.int64).view(np.uint64)
            sc["EV_v"][:n] = 0
            sc["MX_v"][:n] = 0
            blocks = (n + self.tpb - 1) // self.tpb
            arrays = dict(X=dX, S=sc["S"], EV=sc["EV"], MX=sc["MX"])
            t0 = time.perf_counter()
            if chunks > 1 and self.backend.name == "metal":
                self._kernels.launch_walk(blocks, self.tpb, arrays, {"tau": tau / chunks, "nwalkers": n}, repeat=chunks)
            else:
                for _ in range(chunks):
                    self._kernels.launch_walk(blocks, self.tpb, arrays, {"tau": tau / chunks, "nwalkers": n})
            dt = time.perf_counter() - t0
            return {"events": sc["EV_v"][:n], "max_total": sc["MX_v"][:n], "seconds": dt, "init_seconds": 0.0}
