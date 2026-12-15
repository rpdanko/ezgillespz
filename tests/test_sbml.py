"""SBML import with exact events (ezgillespz.sbml): small SBML models against their exact master-equation answers
(a state event, a time event, a rule, a functional law, concentrations), the event walker as the generated walker plus
inserted lines, GPU = CPU walker for walker, unsupported constructs refused by name, and -- when the SBML Test Suite is
present (EZGILLESPZ_SBML_SUITE = path to sbml-test-suite/cases/stochastic) -- its 39 stochastic cases (the DSMTS).

Needs python-libsbml (pip install ezgillespz[sbml]); skipped without it."""
import difflib, math, os

import numpy as np
import pytest

pytest.importorskip("libsbml")

import ezgillespz as gg
from ezgillespz import codegen_kernel as cg
from ezgillespz import sbml

# ---------------------------------------------------------------------------------------------- the models
_HEAD = ('<?xml version="1.0" encoding="UTF-8"?>\n<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" '
         'level="3" version="2">\n<model id="%s">\n')
_MATH = '<math xmlns="http://www.w3.org/1998/Math/MathML">%s</math>'


def _ci(x):
    return "<ci>%s</ci>" % x


def _cn(v):
    return "<cn>%r</cn>" % v


def _ap(op, *args):
    return "<apply><%s/>%s</apply>" % (op, "".join(args))


def _reaction(rid, reactant, product, law):
    r = ('<listOfReactants><speciesReference species="%s" stoichiometry="1" constant="true"/></listOfReactants>' % reactant) if reactant else ""
    p = ('<listOfProducts><speciesReference species="%s" stoichiometry="1" constant="true"/></listOfProducts>' % product) if product else ""
    return '<reaction id="%s" reversible="false">%s%s<kineticLaw>%s</kineticLaw></reaction>' % (rid, r, p, _MATH % law)


K_IN, MU, CAP, T_EV = 10.0, 0.5, 25, 6.0


def reset_model(extra_rules="", extra_event=""):
    """Immigration-death (rate 10, death 0.5 per molecule), X0 = 3. State event: when X >= 25, X = 0. Time event at
    t = 6: X = floor(X / 2)."""
    return (_HEAD % "reset" +
            '<listOfCompartments><compartment id="cell" size="1" constant="true"/></listOfCompartments>'
            '<listOfSpecies><species id="X" compartment="cell" initialAmount="3" hasOnlySubstanceUnits="true" '
            'boundaryCondition="false" constant="false"/></listOfSpecies>'
            '<listOfParameters><parameter id="k" value="%r" constant="true"/><parameter id="mu" value="%r" constant="true"/>'
            '</listOfParameters>' % (K_IN, MU) + extra_rules +
            '<listOfReactions>' + _reaction("birth", None, "X", _ci("k")) + _reaction("death", "X", None, _ap("times", _ci("mu"), _ci("X"))) +
            '</listOfReactions><listOfEvents>'
            '<event id="reset" useValuesFromTriggerTime="true"><trigger initialValue="true" persistent="true">%s</trigger>'
            '<listOfEventAssignments><eventAssignment variable="X">%s</eventAssignment></listOfEventAssignments></event>'
            % (_MATH % _ap("geq", _ci("X"), _cn(CAP)), _MATH % _cn(0)) +
            '<event id="halve" useValuesFromTriggerTime="true"><trigger initialValue="true" persistent="true">%s</trigger>'
            '<listOfEventAssignments><eventAssignment variable="X">%s</eventAssignment></listOfEventAssignments></event>'
            % (_MATH % _ap("geq", "<csymbol encoding=\"text\" definitionURL=\"http://www.sbml.org/sbml/symbols/time\">t</csymbol>", _cn(T_EV)),
               _MATH % _ap("floor", _ap("divide", _ci("X"), _cn(2)))) + extra_event +
            '</listOfEvents></model></sbml>\n')


VMAX, KM, KIN_C, VOL = 3.0, 5.0, 1.5, 2.0


def mm_model():
    """Concentrations in a compartment of size 2: production cell * 1.5, degradation cell * deg * X with deg an
    assignment rule Vmax / (Km + X) (X a concentration). In amounts a: 3 per time in, 6 a / (10 + a) out."""
    return (_HEAD % "mm" +
            '<listOfCompartments><compartment id="cell" size="%r" constant="true"/></listOfCompartments>' % VOL +
            '<listOfSpecies><species id="X" compartment="cell" initialConcentration="0" hasOnlySubstanceUnits="false" '
            'boundaryCondition="false" constant="false"/></listOfSpecies>'
            '<listOfParameters><parameter id="kin" value="%r" constant="true"/><parameter id="Vmax" value="%r" constant="true"/>'
            '<parameter id="Km" value="%r" constant="true"/><parameter id="deg" constant="false"/></listOfParameters>' % (KIN_C, VMAX, KM) +
            '<listOfRules><assignmentRule variable="deg">%s</assignmentRule></listOfRules>' % (
                _MATH % _ap("divide", _ci("Vmax"), _ap("plus", _ci("Km"), _ci("X")))) +
            '<listOfReactions>' + _reaction("prod", None, "X", _ap("times", _ci("cell"), _ci("kin"))) +
            _reaction("degr", "X", None, _ap("times", _ci("cell"), _ci("deg"), _ci("X"))) +
            '</listOfReactions></model></sbml>\n')


# ---------------------------------------------------------------------------------------------- exact answers
def _propagate(p, Q, t):
    """p expm(Q t) by uniformization (Q a generator; error < 1e-13)."""
    if t <= 0:
        return p.copy()
    lam = float(-np.diag(Q).min()) * 1.05 + 1e-12
    P = np.eye(len(Q)) + Q / lam
    m = lam * t
    out, term, w = np.zeros_like(p), p.copy(), math.exp(-m)
    k, acc = 0, 0.0
    while acc < 1.0 - 1e-14 or k < m:
        out += w * term
        acc += w
        k += 1
        term = term @ P
        w *= m / k
        if k > m + 50 * math.sqrt(m + 1) + 100:
            break
    return out


def reset_exact(times):
    """Mean and sd of X at each time: a chain on 0..24 (a birth from 24 lands on 0), halved at t = 6 (before the
    output there, as in SBML)."""
    N = CAP
    Q = np.zeros((N, N))
    for i in range(N):
        Q[i, (i + 1) % N] += K_IN
        if i:
            Q[i, i - 1] += MU * i
        Q[i, i] -= Q[i].sum()
    p, t0, out = np.zeros(N), 0.0, []
    p[3] = 1.0
    halved = False
    for t in times:
        if not halved and t >= T_EV:
            p = _propagate(p, Q, T_EV - t0)
            q = np.zeros(N)
            for i in range(N):
                q[i // 2] += p[i]
            p, t0, halved = q, T_EV, True
        p = _propagate(p, Q, t - t0)
        t0 = t
        x = np.arange(N)
        m = float(p @ x)
        out.append((m, math.sqrt(max(float(p @ x ** 2) - m * m, 0.0))))
    return out


def mm_exact(times, N=160):
    Q = np.zeros((N, N))
    for a in range(N):
        if a + 1 < N:
            Q[a, a + 1] = KIN_C * VOL
        if a:
            Q[a, a - 1] = VOL * VMAX * (a / VOL) / (KM + a / VOL)
        Q[a, a] = -Q[a].sum()
    p, t0, out = np.zeros(N), 0.0, []
    p[0] = 1.0
    for t in times:
        p = _propagate(p, Q, t - t0)
        t0 = t
        x = np.arange(N)
        m = float(p @ x)
        out.append((m, math.sqrt(max(float(p @ x ** 2) - m * m, 0.0))))
    return out


TIMES = [float(t) for t in range(0, 11)]


def _check(sm, exact, var, n, seed, T):
    sbml.prepare(sm, T)
    worst = 0.0
    for (t, X), (mu, sd) in zip(sbml.simulate(sm, n, TIMES, device="cpu", seed=seed), exact):
        z, y = sbml.dsmts_z(sm.values(X, var), mu, sd)
        worst = max(worst, abs(z))
        assert abs(z) < 4.0 and abs(y) < 6.0, (t, z, y, mu, sd)
    return worst


# ---------------------------------------------------------------------------------------------- tests
def test_reads_the_models():
    sm = sbml.load_sbml(reset_model())
    assert sm.state == ["X"] and len(sm.state_events) == 1 and len(sm.time_events) == 1
    assert [r[3] for r in sm.reactions] == ["mass action", "mass action"]
    sm = sbml.load_sbml(mm_model())
    assert [r[3] for r in sm.reactions] == ["mass action", "function"]
    assert np.allclose(sm.values(np.array([[0], [4]], np.int32), "deg"), [VMAX / KM, VMAX / (KM + 2.0)])


def test_state_and_time_events_match_the_exact_cme():
    """A state event (X >= 25 -> 0) and a time event (t = 6: X -> floor(X/2)) against the exact chain."""
    _check(sbml.load_sbml(reset_model()), reset_exact(TIMES), "X", 20000, 3, TIMES[-1])


def test_rule_concentrations_and_functional_law_match_the_exact_cme():
    _check(sbml.load_sbml(mm_model()), mm_exact(TIMES), "X", 20000, 5, TIMES[-1])


def test_event_walker_is_the_generated_walker_plus_inserted_lines():
    """The event walker cannot drift from codegen_kernel's walker: removing the inserted lines gives it back."""
    sm = sbml.load_sbml(reset_model())
    sbml.prepare(sm, 10.0)
    base = cg.walker_source(sm.model).split("\n")
    ev = sbml.event_source(sm.model, [sbml.trigger_code(e.trigger, sm) for e in sm.state_events]).split("\n")
    assert base[-1] == "    return s, ev, mx" and ev[-1] == "    return s, ev, mx, t, stop"
    ops = difflib.SequenceMatcher(None, base[:-1], ev[:-1], autojunk=False).get_opcodes()
    assert all(op in ("equal", "insert") for op, *_ in ops), [o for o in ops if o[0] not in ("equal", "insert")]
    assert sum(i2 - i1 for op, i1, i2, _, _ in ops if op == "equal") == len(base) - 1


def test_triggers_become_integer_comparisons():
    sm = sbml.load_sbml(reset_model())
    rel = lambda op, v: ("rel", op, ("name", "X"), ("num", v))
    assert sbml.trigger_code(rel(">", 30.5), sm) == "int(x0 >= 31)"
    assert sbml.trigger_code(rel(">=", 30.5), sm) == "int(x0 >= 31)"
    assert sbml.trigger_code(rel("<", 7.0), sm) == "int(x0 <= 6)"
    assert sbml.trigger_code(rel("<=", 7.2), sm) == "int(x0 <= 7)"
    assert sbml.trigger_code(rel("==", 7.5), sm) == "0"
    assert sbml.trigger_code(("rel", "<", ("num", 10.0), ("name", "X")), sm) == "int(x0 >= 11)"
    both = ("and", [rel(">", 3.0), ("not", rel(">=", 9.0))])
    assert sbml.trigger_code(both, sm) == "((int(x0 >= 4)) & ((1 - (int(x0 >= 9)))))"


def test_unsupported_constructs_are_refused_by_name():
    rate_rule = '<listOfRules><rateRule variable="k">%s</rateRule></listOfRules>' % (_MATH % _cn(1.0))
    with pytest.raises(sbml.SbmlError, match="rateRule"):
        sbml.load_sbml(reset_model(extra_rules=rate_rule).replace('id="k" value="10.0" constant="true"', 'id="k" value="10.0" constant="false"'))
    delayed = ('<event id="late" useValuesFromTriggerTime="true"><trigger initialValue="true" persistent="true">%s</trigger>'
               '<delay>%s</delay><listOfEventAssignments><eventAssignment variable="X">%s</eventAssignment>'
               '</listOfEventAssignments></event>' % (_MATH % _ap("geq", _ci("X"), _cn(20)), _MATH % _cn(1.0), _MATH % _cn(0)))
    with pytest.raises(sbml.SbmlError, match="(?i)delay"):
        sbml.load_sbml(reset_model(extra_event=delayed))


def _one_compartment(size, a0, law, st=2):
    """One concentration species A (hasOnlySubstanceUnits false) in compartment C of the given size, one reaction
    st A -> 0 with the given law (C, k, A as names; k = 0.7)."""
    return (_HEAD % "syn" +
            '<listOfCompartments><compartment id="C" spatialDimensions="3" size="%r" constant="true"/></listOfCompartments>'
            '<listOfSpecies><species id="A" compartment="C" initialAmount="%d" hasOnlySubstanceUnits="false" '
            'boundaryCondition="false" constant="false"/></listOfSpecies>'
            '<listOfParameters><parameter id="k" value="0.7" constant="true"/><parameter id="Km" value="3.0" constant="true"/>'
            '</listOfParameters><listOfReactions><reaction id="dim" reversible="false"><listOfReactants>'
            '<speciesReference species="A" stoichiometry="%d" constant="true"/></listOfReactants><kineticLaw>%s</kineticLaw>'
            '</reaction></listOfReactions></model></sbml>\n' % (size, a0, st, law))


def test_law_that_fires_without_its_reactants_is_refused_by_name():
    """'C*k*A*A' for 2A -> 0 (A a concentration) is k/C > 0 at one A: no CTMC on the integers, and law / (A (A-1))
    would be inf * 0 = NaN in the kernel. Refused, naming the reaction (found by a
    conformance suite's syn_dimer). The falling-factorial form and a saturating law are still accepted."""
    dimer = _ap("times", _ci("C"), _ci("k"), _ci("A"), _ci("A"))
    with pytest.raises(sbml.SbmlError, match="reaction dim: law > 0 where its reactants are not all present"):
        sbml.load_sbml(_one_compartment(4.0, 30, _MATH % dimer))
    zeroth = _ap("times", _ci("C"), _ci("k"))                      # 1 A -> 0 at a rate that ignores A
    with pytest.raises(sbml.SbmlError, match="reaction dim: law > 0"):
        sbml.load_sbml(_one_compartment(4.0, 30, _MATH % zeroth, st=1))
    ff = _ap("times", _ci("C"), _ci("k"), _ci("A"), _ap("minus", _ci("A"), _ap("divide", _cn(1), _ci("C"))))
    sm = sbml.load_sbml(_one_compartment(4.0, 30, _MATH % ff))
    assert [r[3] for r in sm.reactions] == ["mass action"]
    assert sm.reactions[0][4] == pytest.approx(0.7 / 4.0, rel=1e-12)           # k A (A-1) / C = c * A (A-1)
    mm = _ap("divide", _ap("times", _ci("C"), _ci("k"), _ci("A")), _ap("plus", _ci("Km"), _ci("A")))
    sm = sbml.load_sbml(_one_compartment(2.0, 40, _MATH % mm, st=1))
    assert [r[3] for r in sm.reactions] == ["function"]


def _gpu_or_skip():
    if not gg.gpu_available():
        pytest.skip("needs a CUDA or Metal GPU (or NUMBA_ENABLE_CUDASIM=1)")


@pytest.mark.parametrize("which", ["reset", "mm"])
def test_gpu_equals_cpu(which):
    """The same walkers on the GPU and the CPU from the same seeds: the state-event kernel (reset) and the plain
    generated kernel with a functional law (mm)."""
    _gpu_or_skip()
    n = 256 if os.environ.get("NUMBA_ENABLE_CUDASIM") == "1" else 4096
    times = [0.0, 2.0, 6.0, 8.0]
    sm = sbml.load_sbml(reset_model() if which == "reset" else mm_model())
    sbml.prepare(sm, times[-1])
    cpu = [X.copy() for _t, X in sbml.simulate(sm, n, times, device="cpu", seed=11)]
    gpu = [X.copy() for _t, X in sbml.simulate(sm, n, times, device="gpu", seed=11)]
    assert all(np.array_equal(a, b) for a, b in zip(cpu, gpu))


# ---------------------------------------------------------------------------------------------- the test suite
SUITE = os.environ.get("EZGILLESPZ_SBML_SUITE", "")


def _case(d):
    import csv
    cdir = os.path.join(SUITE, d)
    st = {}
    for line in open(os.path.join(cdir, d + "-settings.txt")):
        if ":" in line:
            k, v = line.split(":", 1)
            st[k.strip()] = [x.strip() for x in v.split(",") if x.strip()]
    with open(os.path.join(cdir, d + "-results.csv"), newline="") as fh:
        rows = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(fh)]
    return cdir, st, rows


@pytest.mark.skipif(not os.path.isdir(SUITE), reason="SBML Test Suite not given (EZGILLESPZ_SBML_SUITE)")
def test_sbml_test_suite_stochastic_cases():
    """The 39 stochastic cases at n = 1000 (the DSMTS unit-test size), with the suite's ranges (mean (-3, 3), sd
    (-5, 5)). A correct simulator fails a few of the 2652 tests by chance; more than 3 % of either kind fails this."""
    fails_z = fails_y = total = 0
    for c in range(1, 40):
        d = "%05d" % c
        cdir, st, rows = _case(d)
        sm = sbml.load_sbml(os.path.join(cdir, d + "-sbml-l3v2.xml"))
        t0, dur, steps = float(st["start"][0]), float(st["duration"][0]), int(st["steps"][0])
        times = [t0 + dur * i / steps for i in range(steps + 1)]
        sbml.prepare(sm, times[-1])
        for (t, X), row in zip(sbml.simulate(sm, 1000, times, device="cpu", seed=c), rows):
            for v in st["variables"]:
                x = sm.values(X, v, concentration=v in st.get("concentration", []), t=t)
                z, y = sbml.dsmts_z(x, row[v + "-mean"], row[v + "-sd"])
                total += 1
                fails_z += not (-3 <= z <= 3)
                fails_y += not (-5 <= y <= 5)
    assert total == 2652
    assert fails_z <= 0.03 * total and fails_y <= 0.03 * total, (fails_z, fails_y)
