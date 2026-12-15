"""Hands a BioNetGen model (read from its XML file by rbengine.Model) to the Rust engine (module rbe)."""
import json
from . import rbengine as rb


def pattern_json(p):
    mols = []
    for t, comps in p.mols:
        cs = []
        for name, state, bond in comps:
            b = bond if isinstance(bond, str) else "b%d" % bond[1]
            cs.append({"name": name, "state": state, "bond": b})
        mols.append({"mtype": t, "comps": cs})
    out = {"mols": mols, "bonds": [[list(a), list(b)] for a, b in p.bonds]}
    if getattr(p, "rel", None):
        out["rel"] = [p.rel[0], int(p.rel[1])]
    return out


def _site(s):
    """(site as [a, b, c], is it on a new molecule)"""
    if s[0] == "n":
        return [s[1], s[2], 0], True
    return list(s), False


def rule_json(r, model=None, env=None):
    ops = []
    for op in r.ops:
        k = op[0]
        if k == "state":
            a, an = _site(op[1])
            ops.append({"kind": "state", "a": a, "an": an, "b": None, "state": op[2]})
        elif k in ("add", "del"):
            (a, an), (b, bn) = _site(op[1]), _site(op[2])
            ops.append({"kind": k, "a": a, "an": an, "b": b, "bn": bn, "state": None})
        elif k == "newmol":
            ops.append({"kind": "newmol", "a": [op[1], 0, 0], "b": None, "state": None})
        elif k == "delmol":
            ops.append({"kind": "delmol", "a": [op[1][1], op[1][2], 0], "b": None, "state": None})
        elif k == "delsp":
            ops.append({"kind": "delsp", "a": [op[1][1], 0, 0], "b": None, "state": None})
        else:
            raise ValueError("operation %s not supported (rule %s)" % (k, r.name))
    centre = []
    for x in r.centre:
        if x[0] == "m":
            centre.append({"k": "m", "p": x[1], "m": x[2]})
        elif x[0] == "s":
            centre.append({"k": "s", "p": x[1]})
        else:
            centre.append({"k": "c", "p": x[0], "m": x[1], "c": x[2]})
    return {"name": r.name, "k": r.k, "reactants": [pattern_json(p) for p in r.reactants], "nprod": len(r.products),
            "ops": ops, "centre": centre, "centre_group": r.centre_group,
            "new_mols": [{"mtype": t, "states": [c[1] for c in comps],
                          "inherit": [[ci, list(st)] for ci, st in sorted(inh.items())]}
                         for (t, comps), inh in zip(r.new_mols, getattr(r, "inherit", [{}] * len(r.new_mols)))],
            "product_checks": [{"rep": ([rep[1], 0, 0] if rep[0] == "n" else [rep[1], rep[2], 0]), "new": rep[0] == "n",
                                "include": [pattern_json(p) for p in inc], "exclude": [pattern_json(p) for p in exc]}
                               for rep, inc, exc in getattr(r, "product_checks", [])],
            "delete_molecules": bool(r.delete_molecules),
            "include": [[pi, [pattern_json(p) for p in ps]] for pi, ps in sorted(r.include.items())],
            "exclude": [[pi, [pattern_json(p) for p in ps]] for pi, ps in sorted(r.exclude.items())],
            "local": _local(model, r, env), "arrh": _arrh(model, r, env)}


def _arrh(model, r, env):
    """An Arrhenius rate law as {phi, ea}: k = exp(-(ea + phi dG)) for each reaction, dG the change of the energy
    patterns' free energy. BioNetGen names a reversible rule's reverse half _reverse_<name> and gives it 1 - phi
    (RateLaw::evaluate_local), so phi here is already the one for this direction."""
    if model is None or r.ratelaw["type"] != "Arrhenius":
        return None
    from . import local_law
    ks = r.ratelaw["constants"]
    try:
        if len(ks) != 2:
            raise local_law.LocalError("%d constants (phi and Ea expected)" % len(ks))
        if ks[1] in model.functions:
            raise local_law.LocalError("its activation energy %s is a function" % ks[1])
        phi, ea = local_law._number(ks[0], env), local_law._number(ks[1], env)
    except local_law.LocalError as e:
        model.unsupported = sorted(set(getattr(model, "unsupported", [])) | {"Arrhenius rate law (rule %s): %s" % (r.name, e)})
        return None
    if r.name.startswith("_reverse_"):
        phi = 1.0 - phi
    return {"phi": phi, "ea": ea}


def energy_json(model, env):
    """The energy patterns: pattern, free energy per match, automorphisms (BioNetGen's weight of a pattern in a species
    is its matches divided by its automorphisms, EnergyPattern::update)."""
    from . import local_law
    out = []
    for p, expr, eid in getattr(model, "energy", []):
        try:
            gf = local_law._number(expr, env)
        except local_law.LocalError as e:
            model.unsupported = sorted(set(getattr(model, "unsupported", [])) | {"energy pattern %s: %s" % (eid, e)})
            continue
        seen, todo = {0}, [0]                      # connected by its listed bonds? (the energy classes assume so)
        while todo:
            i = todo.pop()
            for (a, b) in p.bonds:
                for x, y in ((a[0], b[0]), (b[0], a[0])):
                    if x == i and y not in seen:
                        seen.add(y); todo.append(y)
        if len(seen) != len(p.mols):
            model.unsupported = sorted(set(getattr(model, "unsupported", [])) | {"energy pattern %s is not connected by its bonds" % eid})
        out.append({"pattern": pattern_json(p), "gf": gf, "aut": len(rb._pattern_isos(p, p))})
    return out


def _local(model, r, env):
    if model is None:
        return None
    from . import local_law
    if not local_law.is_local(r):
        return None
    try:
        return local_law.rule_local_json(model, r, env)
    except local_law.LocalError as e:
        model.unsupported = sorted(set(getattr(model, "unsupported", [])) | {"local rate law: %s" % e})
        return None


def model_json(model):
    types = [{"name": t, "comps": [c for c, _ in comps]} for t, comps in model.mol_types.items()]
    obs = [{"name": n, "kind": t, "patterns": [pattern_json(p) for p in ps]} for n, t, ps in model.observables]
    env = None
    energy = any(r.ratelaw["type"] == "Arrhenius" for r in model.rules)
    if energy or any(r.ratelaw["type"] in ("Function", "FunctionProduct") for r in model.rules):
        from . import local_law
        env = local_law.params(model)
    out = {"mol_types": types, "rules": [rule_json(r, model, env) for r in model.rules], "observables": obs,
           "fixed": list(getattr(model, "fixed", []))}
    if energy:                                     # energy patterns matter only to Arrhenius rules
        out["energy"] = energy_json(model, env)
        # a reaction changes only energy pattern matches touching its centre, all within (molecules - 1) bonds of it
        out["e_radius"] = max([len(p.mols) for p, _, _ in getattr(model, "energy", [])] + [1])
    return json.dumps(out)


def engine(xml_path, allow=(), model=None):
    """(rbe.Engine, rbengine.Model). allow: names of unsupported-feature groups to let through (e.g. "rate laws" for
    the engine-only checks, which do not use rates). model: an object shaped as rbengine.Model (mol_types, rules,
    observables, seeds, fixed, params, unsupported) built elsewhere - used
    instead of reading xml_path."""
    import rbe
    if getattr(rbe, "KEY_SP_SHIFT", 22) != 27:
        raise RuntimeError("the installed rbe engine uses an older dictionary key layout (rule << 54 | species << 27 | species "
                           "is rbe 0.5.0's); install rbe 0.5.0 or later (nfengine/README.md)")
    if model is None:
        model = rb.Model(xml_path)
    if getattr(rbe, "FEATURES", 0) < 1 and (any(r.new_mols or r.delete_molecules or any(o[0] in ("delmol", "delsp") for o in r.ops)
                                                 or r.include or r.exclude for r in model.rules) or model.fixed):
        raise RuntimeError("the installed rbe engine does not know synthesis, deletion, include/exclude or fixed species; "
                           "install rbe 0.5.0 or later")
    text = model_json(model)                       # (local rate laws it cannot express are added to model.unsupported)
    if getattr(rbe, "FEATURES", 0) < 3 and '"local": {' in text:
        raise RuntimeError("the installed rbe engine does not know local rate laws (local functions); install rbe 0.5.1")
    if getattr(rbe, "FEATURES", 0) < 5 and '"arrh": {' in text:
        raise RuntimeError("the installed rbe engine does not know energy patterns (Arrhenius rate laws); install rbe 0.6.0")
    bad = [u for u in model.unsupported if not any(u.startswith(a) for a in allow)]
    if bad:
        raise ValueError("model uses features the engine does not support yet: %s" % bad)
    return rbe.Engine(text), model
