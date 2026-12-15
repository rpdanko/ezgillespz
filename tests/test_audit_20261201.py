"""Audit of 1 December 2026: A2 a count passing 2^31 - 1 is flagged by default on
every make_engine kind, A3 every kind returns out["flag"]. (A1, parameters without eval: tests/test_net_reader.py.)"""
import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import network as nw, species_kernel as sk, compact_kernel as ck

A = 2 ** 31 - 10
_WRAP = ("begin parameters\n 1 k 1000\nend parameters\nbegin species\n 1 A() %d\nend species\n"
         "begin reactions\n 1 0 1 k\nend reactions\n" % A)
_BD = ("begin parameters\n 1 k1 1e6\n 2 k2 1\nend parameters\nbegin species\n 1 A() 0\nend species\n"
       "begin reactions\n 1 0 1 k1\n 2 1 0 k2\nend reactions\n")
_PAIR = ("begin parameters\n 1 k 1000\n 2 c 1e-6\nend parameters\nbegin species\n 1 A() %d\n 2 B() 5\nend species\n"
         "begin reactions\n 1 0 1 k\n 2 1,2 1,2 c\nend reactions\n" % A)     # a pair channel on A, net change none


def _model(text, bits):
    m = nw.NetModel(text, "probe")
    m.set_scale(bits)
    return m


@pytest.mark.parametrize("kind", gg.ENGINES)
@pytest.mark.parametrize("chunks", [1, 4])
def test_count_past_int32_is_flagged_on_every_kind(kind, chunks):
    m = _model(_WRAP, 20)
    out = gg.make_engine(m, kind, "cpu").segment(np.full((8, 1), A, np.int64), 1, 1.0, chunks=chunks)
    assert out["flag"] == "count"
    assert (out["events"] <= sk.COUNTOVER // 2).all()    # what a flagged walker's X holds is not a count


@pytest.mark.parametrize("kind", gg.ENGINES)
def test_count_past_int32_flagged_with_a_partner_reaction(kind):
    m = _model(_PAIR, 20)
    out = gg.make_engine(m, kind, "cpu").segment(np.tile(m.x0, (4, 1)), 3, 1.0)
    assert out["flag"] == "count"


@pytest.mark.parametrize("kind", gg.ENGINES)
def test_unflagged_runs_carry_flag_none(kind):
    m = _model(_BD, 30)
    out = gg.make_engine(m, kind, "cpu").segment(np.zeros((16, 1), np.int64), 1, 2.0)
    assert "flag" in out and out["flag"] is None
    assert (out["events"] > 0).all() and (out["X"] > 0).all()


def test_prepare_says_a_count_passes_int32():
    m = nw.NetModel(_WRAP, "probe")
    with pytest.raises(OverflowError, match=r"2\^31 - 1"):
        nw.choose_scale(m, 1.0)


def test_flag_of_orders_count_first():
    for f in (sk.flag_of, ck.flag_of):
        assert f(np.array([3, sk.COUNTOVER + 5])) == "count"
        assert f(np.array([3, 4])) is None
        assert f(np.array([sk.OVERFLOW * 4000])) != "count"           # OVERFLOW repeated over chunks is no count
    assert ck.flag_of(np.array([ck.OVERCAP])) == "capacity"


def test_count_wraps_is_exact_on_its_two_cases():
    X0max = np.array([10, 10, 10, 2 ** 31 - 1])
    X = np.array([[5], [-3], [7], [2]])                   # row 1: stored negative; row 3: came back past 2^32
    EV = np.array([100, 100, 100, 2 ** 31 + 1], np.int64)
    sk.count_wraps(X0max, X, EV, 1)
    assert list(EV[:3]) == [100, sk.COUNTOVER, 100] and EV[3] == sk.COUNTOVER
    EV = np.array([sk.OVERFLOW], np.int64)                # an earlier flag is kept
    sk.count_wraps(np.array([0]), np.array([[-1]]), EV, 1)
    assert EV[0] == sk.OVERFLOW


try:
    from ezgillespz._cuda import CUDA_IMPORT_ERROR, cuda as _cuda
    _HAVE_CUDA = CUDA_IMPORT_ERROR is None and bool(_cuda.is_available())
except Exception:
    _HAVE_CUDA = False


@pytest.mark.skipif(not _HAVE_CUDA, reason="no CUDA GPU")
@pytest.mark.parametrize("chunks", [1, 4])
def test_count_past_int32_is_flagged_on_the_compact_gpu(chunks):
    """On CUDA the compact engine returns its counts through the device gather (only int32 slot counts cross the
    bus), so the A2 check runs there, not on a host copy of BX: a wrapping walker must still flag "count"."""
    m = _model(_WRAP, 20)
    out = gg.make_engine(m, "compact", "gpu").segment(np.full((8, 1), A, np.int64), 1, 1.0, chunks=chunks)
    assert out["flag"] == "count"
    assert (out["events"] <= sk.COUNTOVER // 2).all()
    m = _model(_BD, 30)
    out = gg.make_engine(m, "compact", "gpu").segment(np.zeros((16, 1), np.int64), 1, 2.0, chunks=chunks)
    assert out["flag"] is None and (out["events"] > 0).all()
