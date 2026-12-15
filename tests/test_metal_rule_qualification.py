"""Bounded real-Metal qualification for the root-rule walker.

This is deliberately separate from the compact walk-batching tests: GpuEngineR
does not opt into Metal dispatch batching.  These cases characterize whether
the existing root-rule Metal kernel agrees with its own CPU oracle.
"""
import os
import platform

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import _metal
from ezgillespz._backend import get_backend
from ezgillespz import rule_kernel as rk


RUN_METAL_QUAL = os.environ.get("EZGILLESPZ_RUN_METAL_RULE_QUAL") == "1"
pytestmark = pytest.mark.skipif(not RUN_METAL_QUAL,
                                reason="set EZGILLESPZ_RUN_METAL_RULE_QUAL=1 for explicit real-device qualification")


def _assert_same(context, key, expected, actual, cpu_events, metal_events):
    if np.array_equal(expected, actual):
        return
    mismatch = np.argwhere(expected != actual)
    first = tuple(int(i) for i in mismatch[0]) if mismatch.shape[0] else ()
    want = expected[first].item() if first else expected.item()
    got = actual[first].item() if first else actual.item()
    event_mismatch = np.flatnonzero(cpu_events != metal_events)
    first_event = (int(event_mismatch[0]), int(cpu_events[event_mismatch[0]]),
                   int(metal_events[event_mismatch[0]])) if event_mismatch.size else "none"
    raise AssertionError(
        f"{context}: first mismatch in {key} at {first}: CPU={want!r}, Metal={got!r}; "
        f"first event-count mismatch (walker, CPU, Metal)={first_event}"
    )


@pytest.mark.parametrize("model_name,rules,species", [
    ("bcr", "generated", "scan"),
    ("egfr", "incr", "bitmap"),
])
@pytest.mark.parametrize("chunks", [1, 4])
def test_root_rule_metal_matches_cpu_across_chained_slot_segments(model_name, rules, species, chunks):
    """Compare returned state and counters after two chained segments."""
    assert _metal.is_available(), "explicit Metal qualification requested, but no real Metal device is available"
    rm = rk.RuleModel.load(os.path.join(gg.MODELS_DIR, "rules"), model_name)
    m = rm.net
    tau = 300.0 / m.propensities(m.x0)[0].sum()
    rk.choose_scale(rm, tau, 6)
    X = np.tile(m.x0, (64, 1)).astype(np.int32)
    cpu = rk.CpuEngineR(rm, m.ns, rules=rules, species=species)
    metal = rk.GpuEngineR(rm, m.ns, rules=rules, species=species, backend=get_backend("metal"))
    assert metal.backend.name == "metal"
    cstate = cpu.pack(X.copy())
    mstate = metal.pack(X.copy())

    for segment in range(2):
        c = cpu.segment_slots(*cstate, 41 + segment, tau, chunks=chunks, count=True)
        g = metal.segment_slots(*mstate, 41 + segment, tau, chunks=chunks, count=True)
        context = (f"model={model_name} rules={rules} species={species} chunks={chunks} segment={segment} "
                   f"seed={41 + segment} tau={tau!r} walkers={len(X)} scale_bits={rm.scale_bits} "
                   f"device={_metal.device_name()} backend={metal.backend.name} "
                   f"python={platform.python_version()} source={gg.__file__}")
        assert c["flag"] == g["flag"] is None, f"{context}: flags CPU={c['flag']!r}, Metal={g['flag']!r}"
        assert int(c["events"].sum()) > 0, f"{context}: trajectory exercised no events"
        for key in ("SID", "CNT", "N", "events", "max_total", "counts"):
            _assert_same(context, key, c[key], g[key], c["events"], g["events"])
        cstate = c["SID"], c["CNT"], c["N"]
        mstate = g["SID"], g["CNT"], g["N"]

    assert np.array_equal(cpu.unpack(*cstate), metal.unpack(*mstate))
