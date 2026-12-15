"""The waiting-time clock: an integer-only -ln that is bit-identical on every device (implementation guide §3.4)."""
import os, shutil, subprocess, sys, tempfile
import numpy as np
import numba as nb
import pytest

from ezgillespz import species_kernel as sk


@nb.njit
def _all(f, ks, out):
    for i in range(ks.shape[0]):
        out[i] = f(ks[i])


def _values(fn, ks):
    out = np.empty(len(ks), np.float32)
    _all(nb.njit(fn), ks, out)
    return out


def test_integer_clock_is_the_default_and_accurate():
    assert sk.CLOCK == "int" and sk._nlog is sk._nlog_int
    rng = np.random.default_rng(1)
    ks = np.concatenate([np.arange(4096), (1 << 24) - 1 - np.arange(4096), rng.integers(0, 1 << 24, 200000)]).astype(np.int64)
    a = _values(sk._nlog_int, ks).astype(np.float64)
    exact = -np.log((2.0 * ks + 1.0) / 2.0 ** 25)
    beyond = np.abs(a - exact) - np.abs(exact.astype(np.float32).astype(np.float64) - exact)
    assert beyond.max() < 3e-9                      # within 3e-9 of exact beyond single precision's own rounding
    assert (a > 0).all() and abs(a.mean() - exact.mean()) < 1e-9


def test_libm_clock_can_be_restored():
    code = "from ezgillespz import species_kernel as sk; print(sk.CLOCK, sk._nlog is sk._nlog_libm)"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, RK_CLOCK="libm"), cwd=root,
                         capture_output=True, text=True, check=True).stdout.split()
    assert out == ["libm", "True"]


@pytest.mark.skipif(shutil.which("clang++") is None or sys.platform == "win32",
                    reason="needs clang++ on an LP64 platform (MSL's long is 64 bits; Windows' is 32)")
def test_metal_translation_of_the_clock_is_bit_identical():
    """The MSL the Metal backend emits for the clock, compiled as C++ (same integer semantics), must reproduce the
    CPU's waiting time for every one of the 2^24 inputs. Catches transpiler slips without a Mac."""
    import ast
    from ezgillespz._py2msl import Transpiler, function_ast, U64
    from ezgillespz._metal import MetalDevFn
    src = "def k(z):\n    return nlog(z)\n"
    tp = Transpiler(dict(vars(sk)), {"nlog": MetalDevFn(sk._nlog_int)}, float_type="float")
    fn = ast.parse(src).body[0]
    pt = {"z": U64}
    body = tp._emit_static_fn(fn, pt, tp._infer_fn(fn, pt), name="k", ret_t="float")
    prog = ("typedef unsigned long ulong;\n#define constant const\n#include <cstdio>\n"
            + "".join(tp.const_array_defs()) + "".join(tp._emitted_fns) + body
            + "int main(int c, char** v) { FILE* f = fopen(v[1], \"wb\");"
              " for (ulong z = 0; z < (1UL << 24); z++) { float e = k(z); fwrite(&e, 4, 1, f); } fclose(f); return 0; }\n")
    with tempfile.TemporaryDirectory() as d:
        cpp, exe, out = (os.path.join(d, n) for n in ("c.cpp", "c", "c.bin"))
        open(cpp, "w").write(prog)
        subprocess.run(["clang++", "-O2", "-std=c++14", "-w", cpp, "-o", exe], check=True)
        subprocess.run([exe, out], check=True)
        msl = np.fromfile(out, np.float32)
    cpu = _values(sk._nlog_int, np.arange(1 << 24, dtype=np.int64))
    assert (msl.view(np.uint32) == cpu.view(np.uint32)).all()


def test_clz_clock_is_the_integer_clock():
    """The GPU clock (species_kernel.make_nlog_clz) finds the leading bit with one count of leading zeros instead of a
    cascade of shifts: the same exponent for all 2^24 inputs, and the same value, bit for bit."""
    k = np.arange(1 << 24, dtype=np.int64)
    x = 2 * k + 1
    y, e = x.copy(), np.zeros_like(x)
    for sh in (16, 8, 4, 2):                                   # the cascade in _nlog_int
        big = y >= (1 << sh)
        y = np.where(big, y >> sh, y)
        e += np.where(big, sh, 0)
    e += (y >= 2)
    assert (e == np.frexp(x.astype(np.float64))[1] - 1).all()     # 63 - clz64(x) = floor(log2 x)
    f = sk.make_nlog_clz(lambda v: np.int64(64 - int(v).bit_length()))     # clz64 on a host
    ks = np.concatenate([np.arange(3000), (1 << 24) - 1 - np.arange(3000),
                         np.random.default_rng(2).integers(0, 1 << 24, 20000)])
    a = np.array([sk._nlog_int(int(v)) for v in ks], np.float32)
    b = np.array([f(int(v)) for v in ks], np.float32)
    assert (a.view(np.uint32) == b.view(np.uint32)).all()
