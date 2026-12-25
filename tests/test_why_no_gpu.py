"""gg.why_no_gpu() and gg.gpu_available() answer one question: a reason is given exactly when no GPU is found, and it is
about the backend EZG_BACKEND names. The backends' own checks are replaced, so this runs on any machine."""
import pytest

import ezgillespz as gg
from ezgillespz import _backend, _hip

BACKENDS = {"cuda": _backend.CudaBackend, "metal": _backend.MetalBackend, "hip": _hip.HipBackend}
SEES = {"": ("cuda", "metal"), "auto": ("cuda", "metal"), "cuda": ("cuda",), "metal": ("metal",), "hip": ("hip",),
        "amd": ("hip",), "ROCm": ("hip",), "cpu": ()}
NAMED = {"metal": "Metal", "hip": "AMD", "amd": "AMD", "ROCm": "AMD", "cpu": "EZG_BACKEND=cpu"}


@pytest.mark.parametrize("env", SEES)
@pytest.mark.parametrize("present", [(), ("cuda",), ("metal",), ("hip",), ("cuda", "hip")], ids="+".join)
def test_a_reason_exactly_when_no_gpu(monkeypatch, env, present):
    monkeypatch.setenv("EZG_BACKEND", env)
    for name, cls in BACKENDS.items():
        monkeypatch.setattr(cls, "is_available", staticmethod(lambda ok=name in present: ok))
    found = any(b in present for b in SEES[env])
    assert gg.gpu_available() is found
    why = gg.why_no_gpu()
    if found:
        assert why is None
    else:
        assert isinstance(why, str) and NAMED.get(env, "") in why
        assert why in str(_backend.no_gpu_error())
