"""Test utilities for samplers of continuous-time Markov jump processes (needs scipy: pip install ezgillespz[testing]).

lawfuzz_gate  a law check of any sampler f(spec, N, seed) -> int array (N, 2, K) against the exact laws of 20 frozen
              random mass-action models, with planted-fault controls (seconds). gate('pkg') checks this package's
              exact CPU kernel. See ezgillespz/testing/lawfuzz_gate.py for the sampler contract and the verdict.
lawtest       the goodness-of-fit and two-sample tests the gate uses (chi-square with exact / permutation fallbacks, Holm).
"""
__all__ = ["gate", "load_pack", "run_pkg", "spec_net"]


def __getattr__(name):
    # lazy, so that `python -m ezgillespz.testing.lawfuzz_gate` does not import the module twice
    if name in __all__:
        from . import lawfuzz_gate
        return getattr(lawfuzz_gate, name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
