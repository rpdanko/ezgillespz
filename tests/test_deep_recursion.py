"""Many functional rates: numba's SSA pass recurses along the generated walker's chain of blocks (Hawse_full.net, 125
reactions with 88 functional rates, ended in RecursionError at Python's default limit of 1,000). See ezgillespz/_deep.py."""
import sys
import threading

import numba as nb
import numpy as np
import pytest

from ezgillespz import _deep


needs_311 = pytest.mark.skipif(sys.version_info < (3, 11), reason="on Python 3.10 the limit stays as it is")


def chain(n):
    """A function whose variable v is set at the top and read below n branches: the SSA search walks all of them."""
    L = ["def f(x, w):", "    v = 1", "    if x < 0:", "        v = 2"]
    for k in range(n):
        L += ["    if x > %d:" % k, "        w[0] = %d" % k]
    env = {}
    exec("\n".join(L + ["    return v"]), env)
    return env["f"]


def test_limit_is_raised_and_restored():
    old = sys.getrecursionlimit()
    with _deep.deep_recursion(force=True):
        assert sys.getrecursionlimit() == max(old, _deep.LIMIT)
        with _deep.deep_recursion(force=True):
            pass
        assert sys.getrecursionlimit() == max(old, _deep.LIMIT)
    assert sys.getrecursionlimit() == old
    with pytest.raises(ZeroDivisionError):
        with _deep.deep_recursion(force=True):
            1 // 0
    assert sys.getrecursionlimit() == old


def test_overlapping_threads_restore_once():
    old, a_in, b_out = sys.getrecursionlimit(), threading.Event(), threading.Event()

    def first():
        with _deep.deep_recursion(force=True):
            a_in.set(); b_out.wait(10)
    t = threading.Thread(target=first); t.start(); a_in.wait(10)
    with _deep.deep_recursion(force=True):
        pass
    assert sys.getrecursionlimit() == max(old, _deep.LIMIT)          # the first compile is still running
    b_out.set(); t.join()
    assert sys.getrecursionlimit() == old


@needs_311
def test_a_long_chain_of_branches_compiles():
    from ezgillespz import codegen_kernel as cg
    w = np.zeros(1, np.int64)
    if sys.getrecursionlimit() <= 1000:
        with pytest.raises(RecursionError):
            nb.njit(chain(700))(3, w)
    f = nb.njit(chain(700))
    assert cg._on_big_stack(lambda: f(3, w)) == 1 and w[0] == 2


@needs_311
def test_first_gpu_launch_is_covered():
    """The CUDA kernel compiles at its first launch: a stand-in kernel that recurses 3,000 deep there."""
    from ezgillespz._backend import _CudaPair

    def down(n):
        return n and down(n - 1)

    class Kernel:
        def __getitem__(self, shape):
            return lambda *args: down(3000)
    old = sys.getrecursionlimit()
    pair = _CudaPair(None, Kernel(), {}, [], [])
    if old < 3000:
        with pytest.raises(RecursionError):
            down(3000)
    pair.launch_walk(1, 1, {}, {})
    assert sys.getrecursionlimit() == old


@pytest.mark.parametrize("parse_first", [True, False])
def test_a_bngl_parse_and_a_compile_share_the_limit(monkeypatch, parse_first):
    """A BNGL parse in one thread and a compile in another overlap: the one that ends first leaves the limit up for the
    other, and the last one restores it. The parser used to save and restore the limit on its own."""
    pytest.importorskip("antlr4")
    from ezgillespz.nf import bngl_front
    from ezgillespz.nf.bngl_antlr.BNGParser import BNGParser
    old, prog = sys.getrecursionlimit(), BNGParser.prog
    inside, leave = threading.Event(), threading.Event()

    def held(self):
        tree = prog(self)
        inside.set(); leave.wait(10)
        return tree
    monkeypatch.setattr(BNGParser, "prog", held)
    t = threading.Thread(target=bngl_front.parse, args=("m.bngl", "begin parameters\nk 1\nend parameters\n"))
    block = _deep.deep_recursion(force=True)
    if parse_first:
        t.start(); assert inside.wait(30)
        block.__enter__()
        leave.set(); t.join()
        assert sys.getrecursionlimit() == max(old, _deep.LIMIT)
        block.__exit__(None, None, None)
    else:
        block.__enter__()
        t.start(); assert inside.wait(30)
        block.__exit__(None, None, None)
        assert sys.getrecursionlimit() == max(old, _deep.LIMIT)
        leave.set(); t.join()
    assert sys.getrecursionlimit() == old
