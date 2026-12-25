"""
Deterministic double-precision elementary functions for the kernels' rate laws.

The CPU kernels call the C library's exp and log, the GPU kernels NVIDIA's libdevice; the two can differ in the last
bit, and the GPU compiler fuses a multiply and an add into one rounding where the CPU rounds twice. Either difference
can change a fixed-point rate by one unit, after which the CPU and GPU trajectories part ways. These functions are
written in plain IEEE operations (+ - * /, sqrt, floor, frexp, ldexp, all exactly rounded or exact on both), so with
fused multiply-add switched off for the kernels that use them (fn_kernel.nofma) the CPU and the GPU compute the same
bits. Accuracy: exp, log, sin, cos, atan within about 1 ulp (fdlibm's algorithms); pow with a non-integer exponent
through exp(y log x), relative error up to about |y ln x| x 2^-53; integer powers by repeated squaring.

exp, log, sin, cos and atan below are translations of fdlibm (e_exp.c, e_log.c, the k_sin.c and k_cos.c kernels,
s_atan.c), with its coefficient tables. fdlibm's notice:

    Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
    Developed at SunPro, a Sun Microsystems, Inc. business.
    Permission to use, copy, modify, and distribute this software is freely granted, provided that this notice
    is preserved.

Plain Python functions: rule_kernel and coop_rule_kernel compile them with the kernel (CPU: njit, GPU: device
functions); they also run as they are in Python (the host's reference for the kernels' numbers).
"""
import math
import numpy as np

_i32 = int          # in the kernels' copies np.int32 (fn_kernel.module_source); Python's ldexp wants an int
INF = float("inf")
NAN = float("nan")

# ---- exp (fdlibm e_exp.c)
_O_THR = 7.09782712893383973096e+02
_U_THR = -7.45133219101941108420e+02
_LN2HI = 6.93147180369123816490e-01
_LN2LO = 1.90821492927058770002e-10
_INVLN2 = 1.44269504088896338700e+00
_P1 = 1.66666666666666019037e-01
_P2 = -2.77777777770155933842e-03
_P3 = 6.61375632143793436117e-05
_P4 = -1.65339022054652515390e-06
_P5 = 4.13813679705723846039e-08


def dexp(x):
    if x != x:
        return x
    if x > _O_THR:
        return INF
    if x < _U_THR:
        return 0.0
    ax = x if x >= 0.0 else -x
    k = 0
    hi = 0.0
    lo = 0.0
    if ax > 0.34657359027997264:                       # |x| > 0.5 ln2: reduce, x = k ln2 + r
        if ax < 1.0397207708399179:                    # |x| < 1.5 ln2
            k = 1 if x >= 0.0 else -1
        else:
            k = int(math.floor(_INVLN2 * x + 0.5))
        hi = x - k * _LN2HI
        lo = k * _LN2LO
        x = hi - lo
    elif ax < 3.725290298461914e-09:                   # |x| < 2^-28
        return 1.0 + x
    t = x * x
    c = x - t * (_P1 + t * (_P2 + t * (_P3 + t * (_P4 + t * _P5))))
    if k == 0:
        return 1.0 - ((x * c) / (c - 2.0) - x)
    y = 1.0 - ((lo - (x * c) / (2.0 - c)) - hi)
    return math.ldexp(y, _i32(k))


# ---- log (fdlibm e_log.c)
_LG1 = 6.666666666666735130e-01
_LG2 = 3.999999999940941908e-01
_LG3 = 2.857142874366239149e-01
_LG4 = 2.222219843214978396e-01
_LG5 = 1.818357216161805012e-01
_LG6 = 1.531383769920937332e-01
_LG7 = 1.479819860511658591e-01
_SQRTH = 0.70710678118654752440


def dlog(x):
    if x != x:
        return x
    if x < 0.0:
        return NAN
    if x == 0.0:
        return -INF
    if x == INF:
        return INF
    m, e = math.frexp(x)                               # x = m 2^e, m in [0.5, 1)
    if m < _SQRTH:
        m = m * 2.0
        e = e - 1
    f = m - 1.0                                        # x = 2^e (1 + f), 1 + f in [sqrt(1/2), sqrt(2))
    s = f / (2.0 + f)
    dk = float(e)
    z = s * s
    w = z * z
    t1 = w * (_LG2 + w * (_LG4 + w * _LG6))
    t2 = z * (_LG1 + w * (_LG3 + w * (_LG5 + w * _LG7)))
    r = t2 + t1
    hfsq = 0.5 * f * f
    if e == 0:
        return f - (hfsq - s * (hfsq + r))
    return dk * _LN2HI - ((hfsq - (s * (hfsq + r) + dk * _LN2LO)) - f)


def dlog10(x):
    return dlog(x) / 2.302585092994045684


def dlog2(x):
    return dlog(x) / 0.6931471805599453094


def dpow(x, y):
    """x^y: whole-number exponents up to 1024 in magnitude by repeated squaring, others through exp(y ln x)."""
    if y == 0.0:
        return 1.0
    if x != x or y != y:
        return NAN
    if y == math.floor(y) and -1024.0 <= y <= 1024.0:
        n = int(y)
        neg = n < 0
        if neg:
            n = -n
        r = 1.0
        b = x
        while n > 0:
            if n & 1:
                r = r * b
            b = b * b
            n = n >> 1
        return 1.0 / r if neg else r
    if x < 0.0:
        return NAN
    if x == 0.0:
        return 0.0 if y > 0.0 else INF
    return dexp(y * dlog(x))


# ---- sin, cos (fdlibm kernels, Cody-Waite reduction by pi/2 in three parts)
_S1 = -1.66666666666666324348e-01
_S2 = 8.33333333332248946124e-03
_S3 = -1.98412698298579493134e-04
_S4 = 2.75573137070700676789e-06
_S5 = -2.50507602534068634195e-08
_S6 = 1.58969099521155010221e-10
_C1 = 4.16666666666666019037e-02
_C2 = -1.38888888888741095749e-03
_C3 = 2.48015872894767294178e-05
_C4 = -2.75573143513906633035e-07
_C5 = 2.08757232129817482790e-09
_C6 = -1.13596475577881948265e-11
_INVPIO2 = 6.36619772367581382433e-01
_PIO2_1 = 1.57079632673412561417e+00
_PIO2_2 = 6.07710050630396597660e-11
_PIO2_3 = 2.02226624871116645580e-21


def _ksin(x):
    z = x * x
    return x + x * z * (_S1 + z * (_S2 + z * (_S3 + z * (_S4 + z * (_S5 + z * _S6)))))


def _kcos(x):
    z = x * x
    return 1.0 - 0.5 * z + z * z * (_C1 + z * (_C2 + z * (_C3 + z * (_C4 + z * (_C5 + z * _C6)))))


def _quadrant(x):
    n = math.floor(x * _INVPIO2 + 0.5)
    r = ((x - n * _PIO2_1) - n * _PIO2_2) - n * _PIO2_3
    return int(n) & 3, r


def dsin(x):
    if x != x or x == INF or x == -INF:
        return NAN
    q, r = _quadrant(x)
    if q == 0:
        return _ksin(r)
    if q == 1:
        return _kcos(r)
    if q == 2:
        return -_ksin(r)
    return -_kcos(r)


def dcos(x):
    if x != x or x == INF or x == -INF:
        return NAN
    q, r = _quadrant(x)
    if q == 0:
        return _kcos(r)
    if q == 1:
        return -_ksin(r)
    if q == 2:
        return -_kcos(r)
    return _ksin(r)


def dtan(x):
    return dsin(x) / dcos(x)


# ---- hyperbolic functions through exp
def dsinh(x):
    ax = x if x >= 0.0 else -x
    if ax < 0.25:                                      # the series, where (e - 1/e) / 2 loses digits
        z = x * x
        return x + x * z * (1.0 / 6.0 + z * (1.0 / 120.0 + z * (1.0 / 5040.0 + z * (1.0 / 362880.0 + z / 39916800.0))))
    e = dexp(ax)
    v = 0.5 * (e - 1.0 / e)
    return v if x >= 0.0 else -v


def dcosh(x):
    e = dexp(x if x >= 0.0 else -x)
    return 0.5 * (e + 1.0 / e)


def dtanh(x):
    ax = x if x >= 0.0 else -x
    if ax > 22.0:
        return 1.0 if x > 0.0 else -1.0
    if ax < 0.25:
        return dsinh(x) / dcosh(x)
    e = dexp(2.0 * ax)
    v = (e - 1.0) / (e + 1.0)
    return v if x >= 0.0 else -v


# ---- atan (fdlibm s_atan.c) and the functions built on it
_ATANHI0 = 4.63647609000806093515e-01
_ATANHI1 = 7.85398163397448278999e-01
_ATANHI2 = 9.82793723247329054082e-01
_ATANHI3 = 1.57079632679489655800e+00
_ATANLO0 = 2.26987774529616870924e-17
_ATANLO1 = 3.06161699786838301793e-17
_ATANLO2 = 1.39033110312309984516e-17
_ATANLO3 = 6.12323399573676603587e-17
_AT0 = 3.33333333333329318027e-01
_AT1 = -1.99999999998764832476e-01
_AT2 = 1.42857142725034663711e-01
_AT3 = -1.11111104054623557880e-01
_AT4 = 9.09088713343650656196e-02
_AT5 = -7.69187620504482999495e-02
_AT6 = 6.66107313738753120669e-02
_AT7 = -5.83357013379057348645e-02
_AT8 = 4.97687799461593236017e-02
_AT9 = -3.65315727442169155270e-02
_AT10 = 1.62858201153657823623e-02


def datan(x):
    if x != x:
        return x
    neg = x < 0.0
    ax = -x if neg else x
    if ax >= 7.378697629483821e19:                     # 2^66
        v = _ATANHI3 + _ATANLO3
        return -v if neg else v
    idx = -1
    if ax < 0.4375:
        if ax < 3.725290298461914e-09:
            return x
    else:
        if ax < 1.1875:
            if ax < 0.6875:
                idx = 0
                ax = (2.0 * ax - 1.0) / (2.0 + ax)
            else:
                idx = 1
                ax = (ax - 1.0) / (ax + 1.0)
        else:
            if ax < 2.4375:
                idx = 2
                ax = (ax - 1.5) / (1.0 + 1.5 * ax)
            else:
                idx = 3
                ax = -1.0 / ax
    z = ax * ax
    w = z * z
    s1 = z * (_AT0 + w * (_AT2 + w * (_AT4 + w * (_AT6 + w * (_AT8 + w * _AT10)))))
    s2 = w * (_AT1 + w * (_AT3 + w * (_AT5 + w * (_AT7 + w * _AT9))))
    if idx < 0:
        v = ax - ax * (s1 + s2)
    else:
        if idx == 0:
            hi, lo = _ATANHI0, _ATANLO0
        elif idx == 1:
            hi, lo = _ATANHI1, _ATANLO1
        elif idx == 2:
            hi, lo = _ATANHI2, _ATANLO2
        else:
            hi, lo = _ATANHI3, _ATANLO3
        v = hi - ((ax * (s1 + s2) - lo) - ax)
    return -v if neg else v


def dasin(x):
    if x != x or x > 1.0 or x < -1.0:
        return NAN
    if x == 1.0 or x == -1.0:
        return x * 1.57079632679489661923
    return datan(x / math.sqrt((1.0 - x) * (1.0 + x)))


def dacos(x):
    if x != x or x > 1.0 or x < -1.0:
        return NAN
    if x == -1.0:
        return 3.14159265358979323846
    return 2.0 * datan(math.sqrt((1.0 - x) / (1.0 + x)))


def dasinh(x):
    ax = x if x >= 0.0 else -x
    v = dlog(ax + math.sqrt(ax * ax + 1.0))
    return v if x >= 0.0 else -v


def dacosh(x):
    if x < 1.0:
        return NAN
    return dlog(x + math.sqrt(x * x - 1.0))


def datanh(x):
    if x != x or x > 1.0 or x < -1.0:
        return NAN
    return 0.5 * dlog((1.0 + x) / (1.0 - x))


def dsign(x):
    return 1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0)


def dfloor(x):
    # float-valued floor: Numba's math.floor returns int64, which wraps to -2^63 for x >= 2^63 (sweep 29 Nov K1);
    # every float with |x| >= 2^52 is already a whole number, and inf / NaN come back as they are
    if not (math.fabs(x) < 4503599627370496.0):
        return x
    return float(math.floor(x))


def dceil(x):
    if not (math.fabs(x) < 4503599627370496.0):
        return x
    return float(math.ceil(x))


def drint(x):
    # floor(x + 0.5) as before (x + 0.5 rounded first, as the host's np.floor(x + 0.5)), float-valued
    y = x + 0.5
    if not (math.fabs(y) < 4503599627370496.0):
        return y
    return float(math.floor(y))


def dsqrt(x):
    # NaN for x < 0 in the kernels (IEEE) and on the host (Python's math.sqrt raises): one value on both (K2)
    return NAN if x < 0.0 else math.sqrt(x)


def dmin2(a, b):
    return a if a < b else b                           # (a NaN gives b, as fmin; NaN in b gives b)


def dmax2(a, b):
    return a if a > b else b


NAMES = ("dexp", "dlog", "dlog10", "dlog2", "dpow", "_ksin", "_kcos", "_quadrant", "dsin", "dcos", "dtan",
         "dsinh", "dcosh", "dtanh", "datan", "dasin", "dacos", "dasinh", "dacosh", "datanh", "dsign", "dfloor", "dceil", "drint",
         "dsqrt", "dmin2", "dmax2")


def module_text(deco="jit"):
    """dmath as module text with each function wrapped by `deco` (a name the namespace defines), so that the compiled
    functions call each other's compiled forms (nf.fn_kernel.module_source does the same for its kernels)."""
    import inspect
    parts = ["import math", "import numpy as np", "INF = math.inf", "NAN = math.nan"]
    for name, val in list(globals().items()):
        if name.startswith("_") and name.upper() == name and isinstance(val, float):
            parts.append("%s = %r" % (name, val))
    for name in NAMES:
        parts.append(inspect.getsource(globals()[name]))          # _i32: set by the caller (compiled)
        parts.append("%s = %s(%s)" % (name, deco, name))
    return "\n".join(parts) + "\n"


_COMPILED = {}


def compiled(jit, key=None):
    """{name: function} for NAMES, compiled with `jit` (numba.njit, numba.cuda.jit(device=True), a backend's
    device_function). key: cache the result under it (compilation itself is lazy: only the functions a kernel calls
    are compiled, when it is)."""
    if key is not None and key in _COMPILED:
        return _COMPILED[key]
    import inspect
    import os
    # ldexp's exponent: int32 for CUDA's libdevice (and njit); a Python int on numba's CUDA simulator, whose device
    # functions run as Python (math.ldexp refuses numpy integers)
    ns = {"jit": jit, "_i32": int if os.environ.get("NUMBA_ENABLE_CUDASIM") == "1" else np.int32}
    exec(module_text("jit"), ns)
    out = {name: ns[name] for name in NAMES}
    for name in NAMES:
        fn = getattr(out[name], "fn", None)
        if fn is not None and not getattr(fn, "__ezg_src__", None):
            fn.__ezg_src__ = inspect.getsource(globals()[name])
    if key is not None:
        _COMPILED[key] = out
    return out
