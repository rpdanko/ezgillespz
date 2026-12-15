"""Exact IEEE-754 double-precision (float64) arithmetic in Metal Shading Language.

Apple Silicon GPUs do not support hardware `double` in MSL. Network-free kernels use
float64 in two places where float32 drift breaks exact CPU-vs-GPU parity:
  1. The resumable segment clock (`t`, `TAU`, `CH`, `tmiss`), which accumulates across
     events and dictionary-miss launches.
  2. Functional rate laws (`fn_kernel.py` + `dmath.py`), which evaluate IEEE-754
     double-precision elementary functions without fused multiply-add.

Every primitive below operates on raw IEEE-754 binary64 bit patterns stored in `ulong`
(`typedef ulong f64_t;`) with exact round-to-nearest-even semantics, signed zero,
subnormals, infinities, and NaNs — guaranteeing 0-ULP, bit-for-bit identity with CPU
IEEE-754 `double` and zero FMA contraction.

Slow/special-case paths are marked `noinline` so the hot SSA loop and functional-law
evaluators stay register-lean and achieve high occupancy on Apple Silicon AGX.
"""

from __future__ import annotations

import struct


def f64_bits(v: float) -> str:
    """MSL `ulong` hex literal for the exact IEEE-754 binary64 bits of float `v`."""
    bits = struct.unpack("<Q", struct.pack("<d", float(v)))[0]
    return f"0x{bits:016X}UL"


# Minimal core required by ALL NF kernels (segment clock + TAU/CH comparisons/subtractions).
F64_CLOCK_MSL = r"""
typedef ulong f64_t;

constant ulong F64_SIGN = 0x8000000000000000UL;
constant ulong F64_EXP  = 0x7FF0000000000000UL;
constant ulong F64_MANT = 0x000FFFFFFFFFFFFFUL;
constant ulong F64_INF  = 0x7FF0000000000000UL;
constant ulong F64_QNAN = 0x7FF8000000000000UL;

static inline bool f64_isnan(f64_t a) {
    return (a & ~F64_SIGN) > F64_INF;
}

static inline f64_t f64_neg(f64_t a) {
    return a ^ F64_SIGN;
}

static inline f64_t f64_fabs(f64_t a) {
    return a & ~F64_SIGN;
}

static inline ulong _f64_shr_sticky(ulong x, int sh) {
    if (sh <= 0) return x;
    if (sh >= 64) return x != 0UL ? 1UL : 0UL;
    ulong rem = x << (uint)(64 - sh);
    return (x >> (uint)sh) | (rem != 0UL ? 1UL : 0UL);
}

static inline f64_t _f64_pack(ulong sign, int exp, ulong sig) {
    if (exp >= 2047) return sign | F64_INF;
    if (exp <= 0) {
        sig = _f64_shr_sticky(sig, 1 - exp);
        exp = 0;
    }
    uint grs = (uint)(sig & 7UL);
    ulong mant = sig >> 3;
    if (grs > 4U || (grs == 4U && (mant & 1UL) != 0UL)) {
        mant += 1UL;
    }
    if (exp == 0) {
        if (mant >= (1UL << 52)) {
            exp = 1;
        }
        return sign | ((ulong)(uint)exp << 52) | (mant & F64_MANT);
    }
    if (mant >= (1UL << 53)) {
        mant >>= 1;
        exp += 1;
        if (exp >= 2047) return sign | F64_INF;
    }
    return sign | ((ulong)(uint)exp << 52) | (mant & F64_MANT);
}

static inline f64_t f64_from_f32(float x) {
    uint u = as_type<uint>(x);
    ulong sign = ((ulong)(u >> 31)) << 63;
    uint e = (u >> 23) & 0xFFU;
    uint m = u & 0x7FFFFFU;
    if (e - 1U < 254U) {
        return sign | ((ulong)(e + 896U) << 52) | ((ulong)m << 29);
    }
    if (e == 0xFFU) {
        if (m == 0U) return sign | F64_INF;
        return sign | F64_QNAN | ((ulong)m << 29);
    }
    if (m == 0U) return sign;
    uint lz = clz(m) - 8U;
    ulong exp64 = (ulong)(897U - lz);
    ulong mant64 = ((ulong)m << (lz + 29U)) & F64_MANT;
    return sign | (exp64 << 52) | mant64;
}

static __attribute__((noinline, const)) f64_t f64_add(f64_t a, f64_t b) {
    ulong sa = a & F64_SIGN;
    ulong sb = b & F64_SIGN;
    uint ea = (uint)((a >> 52) & 0x7FFUL);
    uint eb = (uint)((b >> 52) & 0x7FFUL);
    ulong ma = a & F64_MANT;
    ulong mb = b & F64_MANT;
    int iea = (int)ea, ieb = (int)eb;
    ulong siga, sigb;
    if (ea - 1U < 2046U && eb - 1U < 2046U) {
        siga = (ma | (1UL << 52)) << 3;
        sigb = (mb | (1UL << 52)) << 3;
    } else {
        if (f64_isnan(a) || f64_isnan(b)) return F64_QNAN;
        if (ea == 2047U) {
            if (eb == 2047U && sa != sb) return F64_QNAN;
            return a;
        }
        if (eb == 2047U) return b;
        bool za = (ea == 0U && ma == 0UL);
        bool zb = (eb == 0U && mb == 0UL);
        if (za && zb) return (sa & sb);
        if (za) return b;
        if (zb) return a;
        if (iea == 0) {
            int lz = (int)clz(ma) - 11;
            iea = 1 - lz;
            siga = ma << (uint)(lz + 3);
        } else {
            siga = (ma | (1UL << 52)) << 3;
        }
        if (ieb == 0) {
            int lz = (int)clz(mb) - 11;
            ieb = 1 - lz;
            sigb = mb << (uint)(lz + 3);
        } else {
            sigb = (mb | (1UL << 52)) << 3;
        }
    }
    if (iea < ieb || (iea == ieb && siga < sigb)) {
        ulong ts = sa; sa = sb; sb = ts;
        int te = iea; iea = ieb; ieb = te;
        ulong tm = siga; siga = sigb; sigb = tm;
    }
    sigb = _f64_shr_sticky(sigb, iea - ieb);
    if (sa == sb) {
        ulong s = siga + sigb;
        if (s >= (1UL << 56)) {
            s = (s >> 1) | (s & 1UL);
            iea += 1;
        }
        return _f64_pack(sa, iea, s);
    } else {
        ulong d = siga - sigb;
        if (d == 0UL) return 0UL;
        int lz = (int)clz(d) - 8;
        if (lz > 0) {
            d <<= (uint)lz;
            iea -= lz;
        }
        return _f64_pack(sa, iea, d);
    }
}

// Fast 0-ULP bit-exact IEEE-754 addition of non-negative f64 `a` and non-negative f32 `b`.
// Slow fallback is out-of-line (`f64_add` is noinline) so k_walk keeps minimal register pressure.
static inline f64_t f64_add_pos_f32(f64_t a, float b) {
    uint u = as_type<uint>(b);
    uint eb_f = (u >> 23) & 0xFFU;
    uint ea = (uint)(a >> 52);
    if (eb_f - 1U < 254U) {
        uint eb = eb_f + 896U;
        ulong mb = (ulong)(u & 0x7FFFFFU) << 29;
        if (a == 0UL) return ((ulong)eb << 52) | mb;
        if (ea - 1U < 2046U) {
            ulong ma = (a & F64_MANT) | (1UL << 52);
            mb |= (1UL << 52);
            if (ea < eb) {
                uint te = ea; ea = eb; eb = te;
                ulong tm = ma; ma = mb; mb = tm;
            }
            uint diff = ea - eb;
            if (diff == 0U) {
                ulong s = ma + mb;
                ulong m = (s >> 1) + (s & ((s >> 1) & 1UL));
                ea += 1U;
                return (ea >= 2047U) ? F64_INF : (((ulong)ea << 52) | (m & F64_MANT));
            }
            if (diff >= 54U) return ((ulong)ea << 52) | (ma & F64_MANT);
            ulong shifted = mb >> diff;
            ulong rem = mb << (64U - diff);
            ulong s = ma + shifted;
            if (s >= (1UL << 53)) {
                ulong m = s >> 1;
                ea += 1U;
                if ((s & 1UL) != 0UL && (rem != 0UL || (m & 1UL) != 0UL)) {
                    m += 1UL;
                    if (m >= (1UL << 53)) { m >>= 1; ea += 1U; }
                }
                return (ea >= 2047U) ? F64_INF : (((ulong)ea << 52) | (m & F64_MANT));
            } else {
                if (rem > 0x8000000000000000UL || (rem == 0x8000000000000000UL && (s & 1UL) != 0UL)) {
                    s += 1UL;
                    if (s >= (1UL << 53)) { s >>= 1; ea += 1U; }
                }
                return (ea >= 2047U) ? F64_INF : (((ulong)ea << 52) | (s & F64_MANT));
            }
        }
    }
    return f64_add(a, f64_from_f32(b));
}

static inline f64_t f64_sub(f64_t a, f64_t b) {
    return f64_add(a, b ^ F64_SIGN);
}

static inline bool f64_eq(f64_t a, f64_t b) {
    if (f64_isnan(a) || f64_isnan(b)) return false;
    if (((a | b) & ~F64_SIGN) == 0UL) return true;
    return a == b;
}

static inline bool f64_ne(f64_t a, f64_t b) {
    return !f64_eq(a, b);
}

static inline bool f64_lt(f64_t a, f64_t b) {
    if (f64_isnan(a) || f64_isnan(b)) return false;
    if (((a | b) & ~F64_SIGN) == 0UL) return false;
    bool na = (a & F64_SIGN) != 0UL;
    bool nb = (b & F64_SIGN) != 0UL;
    if (na != nb) return na;
    return na ? (a > b) : (a < b);
}

static inline bool f64_le(f64_t a, f64_t b) {
    if (f64_isnan(a) || f64_isnan(b)) return false;
    if (((a | b) & ~F64_SIGN) == 0UL) return true;
    bool na = (a & F64_SIGN) != 0UL;
    bool nb = (b & F64_SIGN) != 0UL;
    if (na != nb) return na;
    return na ? (a >= b) : (a <= b);
}

static inline bool f64_gt(f64_t a, f64_t b) { return f64_lt(b, a); }
static inline bool f64_ge(f64_t a, f64_t b) { return f64_le(b, a); }
"""

# Full IEEE-754 double-precision math primitives (included when functional rate laws are present).
F64_MATH_MSL = r"""
static __attribute__((noinline, const)) f64_t f64_mul(f64_t a, f64_t b) {
    ulong sign = (a ^ b) & F64_SIGN;
    uint ea = (uint)((a >> 52) & 0x7FFUL);
    uint eb = (uint)((b >> 52) & 0x7FFUL);
    int iea = (int)ea, ieb = (int)eb;
    ulong ma = a & F64_MANT;
    ulong mb = b & F64_MANT;
    if (ea - 1U < 2046U && eb - 1U < 2046U) {
        ma |= (1UL << 52);
        mb |= (1UL << 52);
    } else {
        if (f64_isnan(a) || f64_isnan(b)) return F64_QNAN;
        bool za = (ea == 0U && ma == 0UL);
        bool zb = (eb == 0U && mb == 0UL);
        if (ea == 2047U || eb == 2047U) {
            if (za || zb) return F64_QNAN;
            return sign | F64_INF;
        }
        if (za || zb) return sign;
        if (iea == 0) {
            int lz = (int)clz(ma) - 11;
            iea = 1 - lz;
            ma <<= (uint)lz;
        } else {
            ma |= (1UL << 52);
        }
        if (ieb == 0) {
            int lz = (int)clz(mb) - 11;
            ieb = 1 - lz;
            mb <<= (uint)lz;
        } else {
            mb |= (1UL << 52);
        }
    }
    ma <<= 10;
    mb <<= 10;
    ulong lo = ma * mb;
    ulong hi = mulhi(ma, mb);
    int exp = iea + ieb - 1023;
    ulong sig;
    if (hi >= (1UL << 61)) {
        exp += 1;
        sig = (hi >> 6) | ((((hi & 0x3FUL) | lo) != 0UL) ? 1UL : 0UL);
    } else {
        sig = (hi >> 5) | ((((hi & 0x1FUL) | lo) != 0UL) ? 1UL : 0UL);
    }
    return _f64_pack(sign, exp, sig);
}

static __attribute__((noinline, const)) f64_t f64_div(f64_t a, f64_t b) {
    ulong sign = (a ^ b) & F64_SIGN;
    uint ea = (uint)((a >> 52) & 0x7FFUL);
    uint eb = (uint)((b >> 52) & 0x7FFUL);
    int iea = (int)ea, ieb = (int)eb;
    ulong ma = a & F64_MANT;
    ulong mb = b & F64_MANT;
    if (ea - 1U < 2046U && eb - 1U < 2046U) {
        ma |= (1UL << 52);
        mb |= (1UL << 52);
    } else {
        if (f64_isnan(a) || f64_isnan(b)) return F64_QNAN;
        bool za = (ea == 0U && ma == 0UL);
        bool zb = (eb == 0U && mb == 0UL);
        if (ea == 2047U) {
            if (eb == 2047U) return F64_QNAN;
            return sign | F64_INF;
        }
        if (eb == 2047U) return sign;
        if (zb) return za ? F64_QNAN : (sign | F64_INF);
        if (za) return sign;
        if (iea == 0) {
            int lz = (int)clz(ma) - 11;
            iea = 1 - lz;
            ma <<= (uint)lz;
        } else {
            ma |= (1UL << 52);
        }
        if (ieb == 0) {
            int lz = (int)clz(mb) - 11;
            ieb = 1 - lz;
            mb <<= (uint)lz;
        } else {
            mb |= (1UL << 52);
        }
    }
    int exp = iea - ieb + 1023;
    if (ma < mb) {
        ma <<= 1;
        exp -= 1;
    }
    ulong a_hi = ma >> 10;
    ulong a_lo = ma << 54;
    float fb29 = (float)(uint)(mb >> 29);
    float fa29 = (float)(uint)(ma >> 29);
    float inv_b29 = 1.0f / fb29;
    float inv_b = inv_b29 * 1.862645149230957e-09f;
    ulong q = (ulong)(fa29 * inv_b29 * 18014398509481984.0f);
    ulong p_lo = q * mb;
    ulong p_hi = mulhi(q, mb);
    ulong d_lo = a_lo - p_lo;
    ulong d_hi = a_hi - p_hi - (a_lo < p_lo ? 1UL : 0UL);
    long r1 = (long)((d_hi << 36) | (d_lo >> 28));
    q = (ulong)((long)q + (long)((float)r1 * inv_b * 268435456.0f));
    p_lo = q * mb;
    p_hi = mulhi(q, mb);
    d_lo = a_lo - p_lo;
    d_hi = a_hi - p_hi - (a_lo < p_lo ? 1UL : 0UL);
    long r2 = (long)((d_hi << 56) | (d_lo >> 8));
    q = (ulong)((long)q + (long)((float)r2 * inv_b * 256.0f));
    p_lo = q * mb;
    p_hi = mulhi(q, mb);
    while (p_hi > a_hi || (p_hi == a_hi && p_lo > a_lo)) {
        q -= 1UL;
        p_lo = q * mb;
        p_hi = mulhi(q, mb);
    }
    while (true) {
        ulong rem_lo = a_lo - p_lo;
        ulong rem_hi = a_hi - p_hi - (a_lo < p_lo ? 1UL : 0UL);
        if (rem_hi == 0UL && rem_lo < mb) {
            ulong sig = (q << 1) | (rem_lo != 0UL ? 1UL : 0UL);
            return _f64_pack(sign, exp, sig);
        }
        q += 1UL;
        p_lo = q * mb;
        p_hi = mulhi(q, mb);
    }
}

static __attribute__((noinline, const)) f64_t f64_sqrt(f64_t a) {
    uint ea = (uint)((a >> 52) & 0x7FFUL);
    int iea = (int)ea;
    ulong ma = a & F64_MANT;
    if ((a & F64_SIGN) == 0UL && ea - 1U < 2046U) {
        ma |= (1UL << 52);
    } else {
        if (f64_isnan(a)) return F64_QNAN;
        if ((a & ~F64_SIGN) == 0UL) return a;
        if ((a & F64_SIGN) != 0UL) return F64_QNAN;
        if (ea == 2047U) return a;
        int lz = (int)clz(ma) - 11;
        iea = 1 - lz;
        ma <<= (uint)lz;
    }
    int eu = iea - 1023;
    if ((eu & 1) != 0) {
        ma <<= 1;
        eu -= 1;
    }
    int exp = (eu >> 1) + 1023;
    ulong a_hi = ma >> 8;
    ulong a_lo = ma << 56;
    float fma = (float)(uint)(ma >> 29) * 536870912.0f;
    float fs = sqrt(fma);
    float inv_2s = 0.5f / fs;
    ulong q = (ulong)(fs * 268435456.0f);
    ulong p_lo = q * q;
    ulong p_hi = mulhi(q, q);
    ulong d_lo = a_lo - p_lo;
    ulong d_hi = a_hi - p_hi - (a_lo < p_lo ? 1UL : 0UL);
    long r1 = (long)((d_hi << 36) | (d_lo >> 28));
    q = (ulong)((long)q + (long)((float)r1 * inv_2s));
    p_lo = q * q;
    p_hi = mulhi(q, q);
    d_lo = a_lo - p_lo;
    d_hi = a_hi - p_hi - (a_lo < p_lo ? 1UL : 0UL);
    long r2 = (long)((d_hi << 56) | (d_lo >> 8));
    q = (ulong)((long)q + (long)((float)r2 * inv_2s * 9.5367431640625e-07f));
    p_lo = q * q;
    p_hi = mulhi(q, q);
    while (p_hi > a_hi || (p_hi == a_hi && p_lo > a_lo)) {
        q -= 1UL;
        p_lo = q * q;
        p_hi = mulhi(q, q);
    }
    while (true) {
        ulong q1 = q + 1UL;
        ulong n_lo = q1 * q1;
        ulong n_hi = mulhi(q1, q1);
        if (n_hi > a_hi || (n_hi == a_hi && n_lo > a_lo)) {
            ulong sig = (q << 1) | ((p_lo != a_lo || p_hi != a_hi) ? 1UL : 0UL);
            return _f64_pack(0UL, exp, sig);
        }
        q = q1;
        p_lo = n_lo;
        p_hi = n_hi;
    }
}

static inline f64_t f64_floor(f64_t a) {
    if (f64_isnan(a)) return F64_QNAN;
    int e = (int)((a >> 52) & 0x7FFUL) - 1023;
    if (e >= 52) return a;
    ulong sign = a & F64_SIGN;
    if (e < 0) {
        if ((a & ~F64_SIGN) == 0UL) return a;
        return sign != 0UL ? 0xBFF0000000000000UL : 0UL;
    }
    ulong mask = (1UL << (uint)(52 - e)) - 1UL;
    ulong frac = a & mask;
    ulong res = a & ~mask;
    if (sign != 0UL && frac != 0UL) {
        res += (1UL << (uint)(52 - e));
    }
    return res;
}

static inline f64_t f64_ceil(f64_t a) {
    if (f64_isnan(a)) return F64_QNAN;
    int e = (int)((a >> 52) & 0x7FFUL) - 1023;
    if (e >= 52) return a;
    ulong sign = a & F64_SIGN;
    if (e < 0) {
        if ((a & ~F64_SIGN) == 0UL) return a;
        return sign != 0UL ? F64_SIGN : 0x3FF0000000000000UL;
    }
    ulong mask = (1UL << (uint)(52 - e)) - 1UL;
    ulong frac = a & mask;
    ulong res = a & ~mask;
    if (sign == 0UL && frac != 0UL) {
        res += (1UL << (uint)(52 - e));
    }
    return res;
}

struct Ret_f64_frexp {
    f64_t f0;
    long f1;
};

static inline Ret_f64_frexp f64_frexp(f64_t a) {
    int ea = (int)((a >> 52) & 0x7FFUL);
    ulong ma = a & F64_MANT;
    if ((a & ~F64_SIGN) == 0UL || ea == 2047) {
        return (Ret_f64_frexp){a, 0L};
    }
    ulong sign = a & F64_SIGN;
    if (ea == 0) {
        int lz = (int)clz(ma) - 11;
        ea = 1 - lz;
        ma = (ma << (uint)lz) & F64_MANT;
    }
    f64_t m = sign | (1022UL << 52) | ma;
    return (Ret_f64_frexp){m, (long)(ea - 1022)};
}

static inline f64_t f64_ldexp(f64_t a, int k) {
    int ea = (int)((a >> 52) & 0x7FFUL);
    ulong ma = a & F64_MANT;
    if ((a & ~F64_SIGN) == 0UL || ea == 2047 || k == 0) return a;
    ulong sign = a & F64_SIGN;
    ulong sig;
    if (ea == 0) {
        int lz = (int)clz(ma) - 11;
        ea = 1 - lz;
        sig = ma << (uint)(lz + 3);
    } else {
        sig = (ma | (1UL << 52)) << 3;
    }
    return _f64_pack(sign, ea + k, sig);
}

static inline f64_t f64_from_u64(ulong x) {
    if (x == 0UL) return 0UL;
    if (x <= 0xFFFFFFFFUL) {
        uint ux = (uint)x;
        uint msb = 31U - clz(ux);
        return ((ulong)(1023U + msb) << 52) | (((ulong)ux << (52U - msb)) & F64_MANT);
    }
    int msb = 63 - (int)clz(x);
    int exp = 1023 + msb;
    ulong sig = (msb <= 55) ? (x << (uint)(55 - msb)) : _f64_shr_sticky(x, msb - 55);
    return _f64_pack(0UL, exp, sig);
}

static inline f64_t f64_from_i64(long x) {
    if (x == 0L) return 0UL;
    ulong sign = (x < 0L) ? F64_SIGN : 0UL;
    ulong ux = (x < 0L) ? (ulong)(-(x + 1L)) + 1UL : (ulong)x;
    return sign | f64_from_u64(ux);
}

static inline long f64_to_i64(f64_t a) {
    if (f64_isnan(a)) return 0L;
    ulong sign = a & F64_SIGN;
    int e = (int)((a >> 52) & 0x7FFUL) - 1023;
    if (e < 0) return 0L;
    if (e >= 63) return sign != 0UL ? (-9223372036854775807L - 1L) : 9223372036854775807L;
    ulong m = (a & F64_MANT) | (1UL << 52);
    ulong v = (e >= 52) ? (m << (uint)(e - 52)) : (m >> (uint)(52 - e));
    return sign != 0UL ? -(long)v : (long)v;
}

static inline ulong f64_to_u64(f64_t a) {
    if (f64_isnan(a) || (a & F64_SIGN) != 0UL) return 0UL;
    int e = (int)((a >> 52) & 0x7FFUL) - 1023;
    if (e < 0) return 0UL;
    if (e >= 64) return 0xFFFFFFFFFFFFFFFFUL;
    ulong m = (a & F64_MANT) | (1UL << 52);
    return (e >= 52) ? (m << (uint)(e - 52)) : (m >> (uint)(52 - e));
}

// Exact 0-ULP bit-for-bit equivalent of f64_to_u64(f64_floor(f64_add(xf, 0.5))) for xf < 2^60.
// Avoids a noinline f64_add call on every functional rate evaluation.
static inline ulong f64_round_u64_lt60(f64_t xf) {
    if ((xf & F64_SIGN) != 0UL || xf < 0x3FDFFFFFFFFFFFFFUL) return 0UL;
    if (xf < 0x3FF0000000000000UL) return 1UL;
    uint e = (uint)((xf >> 52) & 0x7FFUL) - 1023U;
    ulong m = (xf & F64_MANT) | (1UL << 52);
    if (e >= 52U) {
        return (e == 52U) ? (m + (m & 1UL)) : (m << (e - 52U));
    }
    return (m + (1UL << (51U - e))) >> (52U - e);
}

static inline float f64_to_f32(f64_t a) {
    ulong sign = a & F64_SIGN;
    uint s32 = (uint)(sign >> 32);
    int ea = (int)((a >> 52) & 0x7FFUL);
    ulong ma = a & F64_MANT;
    if (ea == 2047) {
        if (ma != 0UL) return as_type<float>(s32 | 0x7FC00000U);
        return as_type<float>(s32 | 0x7F800000U);
    }
    if (ea == 0 && ma == 0UL) return as_type<float>(s32);
    int exp = ea - (1023 - 127);
    ulong sig = (ea == 0) ? 0UL : ((ma | (1UL << 52)) >> 26);
    ulong rem = (ma & ((1UL << 26) - 1UL));
    sig |= (rem != 0UL ? 1UL : 0UL);
    if (exp >= 255) return as_type<float>(s32 | 0x7F800000U);
    if (exp <= 0) {
        sig = _f64_shr_sticky(sig, 1 - exp);
        exp = 0;
    }
    uint grs = (uint)(sig & 7UL);
    uint m32 = (uint)(sig >> 3);
    if (grs > 4U || (grs == 4U && (m32 & 1U) != 0U)) m32 += 1U;
    if (exp == 0) {
        if (m32 >= (1U << 23)) exp = 1;
        return as_type<float>(s32 | ((uint)exp << 23) | (m32 & 0x7FFFFFU));
    }
    if (m32 >= (1U << 24)) {
        m32 >>= 1;
        exp += 1;
        if (exp >= 255) return as_type<float>(s32 | 0x7F800000U);
    }
    return as_type<float>(s32 | ((uint)exp << 23) | (m32 & 0x7FFFFFU));
}
"""
