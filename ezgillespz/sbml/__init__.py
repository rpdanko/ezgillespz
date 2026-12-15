"""
ezgillespz.sbml -- SBML models on the package's exact kernels, with exact time and state events.

libsbml reads the model and it becomes an ordinary BioNetGen network (ezgillespz.NetModel), so every engine of the
package runs it unchanged. Kinetic laws are read as propensities (the discrete stochastic reading of the SBML Test
Suite's stochastic cases); a law that is mass action becomes a rate constant, any other becomes a functional rate
law. Time events cut the run at their times and apply their assignments to every walker. State events are fired by
the walker itself, right after the reaction that makes the trigger true (EventEngine: the generated kernel with the
trigger checks inserted, integer comparisons of counts, GPU = CPU walker for walker). Both are exact: the process is
Markov in the counts.

Needs python-libsbml (pip install ezgillespz[sbml]).

    from ezgillespz import sbml
    sm = sbml.load_sbml("model.xml")          # a path or an SBML string
    print(sm.report())                        # how each reaction and event was read
    sbml.prepare(sm, T=50.0)                  # the fixed-point scale for a run to T
    for t, X in sbml.simulate(sm, 100000, [0, 10, 20, 50], device="gpu", seed=1):
        print(t, sm.values(X, "P").mean())

Supported: species (amounts or concentrations, boundary and constant species), global and local parameters,
compartment sizes, initial assignments, function definitions, assignment rules, events whose trigger is "time >= T"
or a comparison of species amounts (linear, integer coefficients; and/or/not), non-unit integer stoichiometry.
Not supported yet (each raises SbmlError naming it): time in kinetic laws, rate and algebraic rules, event delays,
priorities and non-persistent triggers, events that assign parameters, variable compartments, non-integer
stoichiometry, fast reactions, SBML packages (comp, distrib, multi, ...).
A kinetic law that is > 0 where its reactants are not all present (e.g. 'C*k*A*A' for 2A -> ..., k/C at one A)
is refused too: it would fire without its reactants. Write a dimer as A * (A - 1/size) in concentrations.
Not detected (no error): an event set off by another event's assignments at the same instant (a cascade) does
not fire then; after any event, a trigger that is already true fires only once it has gone false and true again.

Checked against the SBML Test Suite's stochastic cases 00001-00039 (the DSMTS; Evans, Gillespie & Wilkinson,
Bioinformatics 24:285, 2008) with the suite's own pass rule; tests/test_sbml.py.
"""
from .importer import SbmlError, SbmlModel, Event, load_sbml, evaluate
from .sim import prepare, simulate, dsmts_z
from .events import EventEngine, trigger_code, event_source

__all__ = ["SbmlError", "SbmlModel", "Event", "load_sbml", "evaluate", "prepare", "simulate", "dsmts_z",
           "EventEngine", "trigger_code", "event_source"]
