"""An event budget for choose_scale's CPU pilots.

A pilot that overflows the fixed-point range is repeated at coarser scales (network.choose_scale), and a coarser pilot
can run for a very long time: the walkers stop only when the total rate reaches 2^62 at that scale or a count passes
2^31 - 1, and neither bounds the number of events (A -> 2A, k 60, x0 2000, tau 20: the first pilot alone fires
~1.4e8 events per walker). This module gives the pilot walkers a stop after `cap` events.

The package's own walkers are not touched. module(kind, cap) returns a copy of the package module (network for
CpuEngine2, compact_kernel for CpuEngine5) exec'd from its own source with one edit in each CPU walker: after a
firing,

    if ev >= PCAP:
        ev = EVCAP
        break

PCAP is a module global of the copy (a compile-time constant to Numba), so a walker that stays under the cap makes the
same draws, the same firings and returns the same counters as the package's walker: the copy is that walker plus a
branch that is never taken (tests/test_pilotcap.py compares them walker for walker). A capped walker stops with events = EVCAP
exactly (one segment, one chunk); the engines' flag_of reads that as one of the old classes, so callers test
`events == EVCAP`, which choose_scale does. Only CPU engines are patched; a pilot engine passed by the caller
(make_engine) is never capped.
"""
import sys, types

VERSION = "pilotcap 2: event-capped copies of the CPU pilot walkers (walk2, walk5)"

EVCAP = -(1 << 50)          # a capped walker's events; below OVERFLOW / BADSEL / OVERCAP, above COUNTOVER's class line

_CHECK = ("            if ev >= PCAP:\n"
          "                ev = EVCAP\n"
          "                break\n")

_MODULES = {}


def _sub_once(text, old, new, what):
    n = text.count(old)
    if n != 1:
        raise RuntimeError("pilotcap: anchor %r found %d times in %s (the kernel source changed?)" % (old.strip()[:60], n, what))
    return text.replace(old, new)


def _patch_span(src, start, end, old, new, what):
    a = src.index(start)
    b = src.index(end, a + len(start))
    return src[:a] + _sub_once(src[a:b], old, new, what) + src[b:]


def patch_source(kind):
    """The package module's source with the cap in every CPU walker of that kind."""
    from . import network as nw, compact_kernel as ck
    if kind == "network":
        src = open(nw.__file__, encoding="utf-8").read()
        fire = "            ev += 1\n"
        src = _patch_span(src, "    def walk2(i, X, W, P, s, tau,", "\ndef cpu_kernels", fire + "        W[i, top] = tot\n",
                          fire + _CHECK + "        W[i, top] = tot\n", "network.walk2")
        return src
    if kind == "compact":
        src = open(ck.__file__, encoding="utf-8").read()
        old = ("            if ovf == 1:                                        # a group's rate left the fixed-point range\n"
               "                ev = OVERFLOW\n"
               "                tot = UZERO\n"
               "                break\n"
               "        return s, ev, mx, tot, n\n")
        return _patch_span(src, "    def walk5(", "\ndef ", old, old.replace("        return s, ev, mx, tot, n\n", "")
                           + _CHECK + "        return s, ev, mx, tot, n\n", "compact_kernel.walk5")
    raise ValueError("pilotcap covers 'network' (CpuEngine2) and 'compact' (CpuEngine5)")


def module(kind, cap):
    """The capped copy of the package module `kind` ('network' or 'compact'), one per (kind, cap), cached."""
    cap = int(cap)
    if cap < 1:
        raise ValueError("pilotcap: the event cap must be at least 1, got %d" % cap)
    key = (kind, cap)
    if key not in _MODULES:
        from . import network as nw, compact_kernel as ck
        orig = nw if kind == "network" else ck
        src = patch_source(kind)
        name = "%s_pilotcap_%d" % (orig.__name__, cap)
        mod = types.ModuleType(name)
        mod.__file__ = orig.__file__                    # paths relative to the module resolve as in the original
        mod.__package__ = orig.__package__
        mod.__dict__.update({"PCAP": cap, "EVCAP": EVCAP, "_SOURCE": src, "PILOTCAP": {"kind": kind, "cap": cap}})
        sys.modules[name] = mod
        exec(compile(src, "<%s>" % name, "exec"), mod.__dict__)
        _MODULES[key] = mod
    return _MODULES[key]


def capped(events):
    """True when any walker of a one-chunk segment stopped at the cap."""
    import numpy as np
    return bool((np.asarray(events) == EVCAP).any())
