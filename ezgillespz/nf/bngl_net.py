"""
A model's reaction network made here, without BioNetGen: the rules applied to the species until nothing new appears.

    from ezgillespz.nf import bngl_net
    text = bngl_net.network_text(open("model.bngl").read())       # .net text, as NetModel reads it

bngl_reader reads the rules and the Rust rule engine (rbe) applies them. The network is the one BioNetGen 2's
generate_network makes: the same species, reactions, factors and observables, in another order and with a species'
molecules written in another order. validation/nf/bngl_net_check.py compares the two on the corpus.

Raises bngl_reader.Unsupported for a model that must go to BioNetGen, Growing for one whose network has no end in reach.
"""
import collections
import itertools
import re
import time

from . import bngl_reader, rbengine as rb

MAX_ITER = 100                  # rounds of rule application, generate_network's own default


class Growing(ValueError):
    """The network was still growing when a limit was reached; the message says which."""


def _bng2_counts_double(rule):
    """True for a rule whose reactions BioNetGen 2 may count twice (KNOWN_ISSUES #67): two alike reactants that make a
    molecule with several components of one name. Such a model is left to BioNetGen, so that a file gives one network
    whether or not this module can be used."""
    return (len(rule.reactants) == 2 and any(len({c[0] for c in comps}) < len(comps) for _, comps in rule.new_mols)
            and bool(rb._pattern_isos(*rule.reactants)))


def network_text(text, timeout=None, limits=None):
    """The .net text for a BNGL model without its actions. timeout: seconds after which Growing is raised.
    limits: the ones the model's generate_network sets, {"max_iter": n, "max_agg": n, "max_stoich": {molecule: n}}. A
    network that stays inside them is the whole network; one that meets a limit is Unsupported, since where it is cut
    off then depends on BioNetGen's order of work."""
    root = bngl_reader.xml_tree(text)
    from . import rbe_bridge
    try:
        model = rb.Model(root)
        if any(_bng2_counts_double(r) for r in model.rules):
            raise bngl_reader.Unsupported("a rule that joins two alike reactants through a new molecule")
        eng, model = rbe_bridge.engine(None, allow=("rate law Function",), model=model)
        return _expand(eng, model, root, timeout, limits or {})
    except (Growing, bngl_reader.Unsupported):
        raise
    except (ValueError, RuntimeError) as e:             # the engine's own refusals
        raise bngl_reader.Unsupported(str(e)) from None


def _within(keys, limits):
    """Unsupported if one of the species (canonical keys) has more molecules than max_agg or max_stoich allows."""
    if "max_agg" not in limits and "max_stoich" not in limits:
        return
    for key in keys:
        n = collections.Counter(re.findall(r"(\w+)\(", key))
        if sum(n.values()) > limits.get("max_agg", float("inf")) or any(n[t] > k for t, k in limits.get("max_stoich", {}).items()):
            raise bngl_reader.Unsupported("a network that its generate_network cuts off")


def _expand(eng, model, root, timeout, limits):
    t0 = time.monotonic()
    ids, src, amount = [], None, {}
    for cx, conc, _ in model.seeds:
        i = eng.add_species(rb.to_bngl(cx))
        if i in amount:
            raise bngl_reader.Unsupported("a species is listed twice")
        amount[i] = conc
        ids.append(i)
        if cx.mols[0][0] == rb.SOURCE:
            src = i
    law = [r.ratelaw["name"] if r.ratelaw["type"] == "Function" else r.k for r in model.rules]
    two = [len(r.reactants) == 2 for r in model.rules]
    match = [([], []) for _ in model.rules]             # per rule, per reactant pattern: the species it matches
    factor = {}                                         # (reactants, products, rate law) -> factor, in the order met
    new, n_iter = list(ids), 0
    _within(eng.keys_of(new), limits)
    while new:
        n_iter += 1
        if n_iter > limits.get("max_iter", MAX_ITER):
            if "max_iter" in limits:
                raise bngl_reader.Unsupported("a network that its generate_network cuts off")
            raise Growing("it had %d species after %d rounds of its rules, and more were appearing" % (len(ids), MAX_ITER))
        known = len(ids)
        fresh = [([], []) for _ in model.rules]
        for i in new:
            for r, p, _ in eng.centre_counts(i):
                fresh[r][p].append(i)
        found = {}
        for r, ((a0, b0), (a1, b1)) in enumerate(zip(match, fresh)):
            if two[r]:                                  # every ordered pair with a new species in it
                pairs = itertools.chain(itertools.product(a1, b0 + b1), itertools.product(a0, b1))
            else:
                pairs = ((i,) for i in a1)
            for n, reac in enumerate(pairs):
                if timeout is not None and n % 64 == 0 and time.monotonic() - t0 > timeout:
                    raise Growing("it was not finished after %g s, at %d species" % (timeout, known + len(found)))
                left = tuple(sorted(x for x in reac if x != src))
                for prods, f in sorted(eng.reactions(r, list(reac))):
                    right = tuple(x for x in prods if x != src)
                    for x in right:
                        if x not in amount and x not in found:
                            found[x] = None
                    if left != right:                   # BioNetGen leaves out a reaction that changes nothing
                        key = (left, right, law[r])
                        factor[key] = factor.get(key, 0.0) + f
            a0 += a1
            b0 += b1
        new = list(found)
        _within(eng.keys_of(new), limits)
        ids += new
        amount.update((x, "0") for x in new)

    ids = [i for i in ids if i != src]
    at = {i: k + 1 for k, i in enumerate(ids)}
    out = ["# Made by ezgillespz's own BNGL reader (ezgillespz.nf.bngl_net)", "begin parameters"]
    e = root.find("model")
    out += ["%d %s %s" % (k + 1, p.get("id"), p.get("expr")) for k, p in enumerate(e.find("ListOfParameters"))]
    out += ["end parameters", "begin functions"]
    out += ["%d %s() %s" % (k + 1, f.get("id"), f.find("Expression").text) for k, f in enumerate(e.find("ListOfFunctions"))]
    out += ["end functions", "begin species"]
    out += ["%d %s%s %s" % (at[i], "$" if eng.is_fixed(i) else "", key, amount[i]) for i, key in zip(ids, eng.keys_of(ids))]
    out += ["end species", "begin reactions"]
    side = lambda xs: ",".join(str(at[x]) for x in xs) or "0"
    for k, ((a, b, name), f) in enumerate(factor.items()):
        out.append("%d %s %s %s" % (k + 1, side(a), side(b), name if f == 1.0 else "%r*%s" % (f, name)))
    out += ["end reactions", "begin groups"]
    names = eng.observable_names()
    if names:
        import numpy as np
        w = np.asarray(eng.observable_values(0)).reshape(-1, len(names))[ids]
        for o, name in enumerate(names):
            items = ["%d" % (k + 1) if w[k, o] == 1 else "%d*%d" % (w[k, o], k + 1) for k in np.flatnonzero(w[:, o])]
            out.append("%d %s %s" % (o + 1, name, ",".join(items)))
    return "\n".join(out + ["end groups", ""])
