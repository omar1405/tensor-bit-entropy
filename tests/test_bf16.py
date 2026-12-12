"""FP32 to BF16 rounding against an exact integer reference.

The reference does not use the bit trick of the implementation. It lists the
exact magnitude of every BF16 number as an integer multiple of 2^-149, finds
the two neighbours of the FP32 magnitude with a binary search and picks the
nearer one, the even pattern on a tie. Infinity takes the place of 2^128 in
that list, which is the IEEE 754 overflow rule for round-to-nearest.
"""
import bisect

import numpy as np
import pytest

from tbe.formats import bf16_to_fp32, convert_words, fp32_to_bf16

# Magnitude of BF16 pattern p (sign cleared), p = 0 .. 0x7F80, in units of 2^-149.
# Pattern 0x7F80 (infinity) stands for 2^128.
BF16_MAG = []
for _p in range(0x7F80 + 1):
    _e, _m = _p >> 7, _p & 0x7F
    BF16_MAG.append((_m if _e == 0 else _m | 0x80) << (max(_e, 1) - 1 + 16))


def reference(x: int) -> int:
    s, e, m = x >> 31, (x >> 23) & 0xFF, x & 0x7FFFFF
    if e == 0xFF:
        if m == 0:
            return (s << 15) | 0x7F80
        return (x >> 16) | 0x0040                   # NaN: keep sign and payload, set quiet bit
    mag = m if e == 0 else (m | 0x800000) << (e - 1)
    hi = bisect.bisect_left(BF16_MAG, mag)
    if hi == len(BF16_MAG):                         # cannot happen: max FP32 < 2^128
        raise AssertionError
    if BF16_MAG[hi] == mag:
        p = hi
    else:
        lo = hi - 1
        d_lo, d_hi = mag - BF16_MAG[lo], BF16_MAG[hi] - mag
        if d_lo < d_hi:
            p = lo
        elif d_hi < d_lo:
            p = hi
        else:
            p = lo if lo % 2 == 0 else hi
    return (s << 15) | p


def check(words):
    w = np.asarray(words, dtype=np.uint32)
    got = fp32_to_bf16(w)
    exp = np.array([reference(int(v)) for v in w], dtype=np.uint16)
    bad = np.flatnonzero(got != exp)
    assert bad.size == 0, f"{bad.size} mismatches, first: {int(w[bad[0]]):#010x} -> {int(got[bad[0]]):#06x}, expected {int(exp[bad[0]]):#06x}"


def test_reference_table_is_monotonic():
    assert all(b > a for a, b in zip(BF16_MAG, BF16_MAG[1:]))
    assert BF16_MAG[0x7F80] == 1 << (128 + 149)
    assert BF16_MAG[0x3F80] == 1 << 149            # 1.0


def test_named_cases():
    cases = {
        0x00000000: 0x0000, 0x80000000: 0x8000,     # zeros keep their sign
        0x3F800000: 0x3F80, 0xBF800000: 0xBF80,     # +-1.0
        0x3F808000: 0x3F80,                         # tie, even stays
        0x3F818000: 0x3F82,                         # tie, odd rounds up to even
        0x3F807FFF: 0x3F80, 0x3F808001: 0x3F81,     # just below and above a tie
        0x3FFFFFFF: 0x4000,                         # mantissa carry into the exponent
        0x00000001: 0x0000, 0x00008000: 0x0000,     # smallest subnormal, subnormal tie to even
        0x00008001: 0x0001, 0x00018000: 0x0002,
        0x007FFFFF: 0x0080,                         # subnormal rounds up to the smallest normal
        0x7F7FFFFF: 0x7F80, 0xFF7FFFFF: 0xFF80,     # largest finite rounds to infinity
        0x7F7F7FFF: 0x7F7F, 0x7F7F8000: 0x7F80,     # overflow threshold: tie goes to infinity
        0x7F800000: 0x7F80, 0xFF800000: 0xFF80,     # infinities
        0x7FC00000: 0x7FC0, 0xFFC00000: 0xFFC0,     # quiet NaN
        0x7F800001: 0x7FC0,                         # payload only in the low bits: still NaN
        0x7FA00000: 0x7FE0,                         # signalling NaN becomes quiet
        0x7FFFFFFF: 0x7FFF, 0xFFFFFFFF: 0xFFFF,     # NaN is not rounded (no wrap to zero)
    }
    w = np.array(list(cases), dtype=np.uint32)
    assert [int(v) for v in fp32_to_bf16(w)] == list(cases.values())
    check(w)


def test_nan_stays_nan_and_inf_stays_inf():
    rng = np.random.default_rng(1)
    m = rng.integers(1, 1 << 23, 20000, dtype=np.uint64).astype(np.uint32)
    s = rng.integers(0, 2, 20000, dtype=np.uint64).astype(np.uint32)
    nan = (s << np.uint32(31)) | np.uint32(0x7F800000) | m
    out = fp32_to_bf16(nan)
    assert ((out & 0x7F80) == 0x7F80).all() and ((out & 0x007F) != 0).all()
    assert np.array_equal(out >> 15, s)
    check(nan[:3000])


@pytest.mark.slow
def test_all_ties_and_their_neighbours():
    """Every upper half with the lower half at, just below and just above 0x8000."""
    hi = np.arange(1 << 16, dtype=np.uint32) << np.uint32(16)
    for lo in (0x8000, 0x7FFF, 0x8001, 0x0000, 0x0001, 0xFFFF):
        check(hi | np.uint32(lo))


def test_subnormal_range():
    rng = np.random.default_rng(2)
    sub = rng.integers(0, 1 << 23, 50000, dtype=np.uint64).astype(np.uint32)
    check(sub)
    check(sub | np.uint32(0x80000000))
    check(np.arange(0x007F0000, 0x00810000, 7, dtype=np.uint32))     # across the normal boundary


def test_overflow_range():
    check(np.arange(0x7F7F0000, 0x7F800000, 13, dtype=np.uint32))
    check(np.arange(0xFF7F0000, 0xFF800000, 13, dtype=np.uint32))


@pytest.mark.slow
def test_random_words():
    rng = np.random.default_rng(3)
    check(rng.integers(0, 1 << 32, 200_000, dtype=np.uint64).astype(np.uint32))


def test_result_is_the_nearest_value():
    """Independent of the reference: the error is at most half a BF16 step."""
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1, 100_000).astype(np.float32)
    w = x.view(np.uint32)
    r = bf16_to_fp32(fp32_to_bf16(w)).view(np.float32)
    step = np.abs(bf16_to_fp32(fp32_to_bf16(w) + np.uint16(1)).view(np.float32).astype(np.float64)
                  - r.astype(np.float64))
    assert (np.abs(r.astype(np.float64) - x.astype(np.float64)) <= step / 2).all()


def test_exact_when_low_bits_are_zero():
    rng = np.random.default_rng(5)
    hi = rng.integers(0, 1 << 16, 50000, dtype=np.uint64).astype(np.uint16)
    hi = hi[(hi & 0x7F80) != 0x7F80]                # skip NaN, whose quiet bit is forced
    assert np.array_equal(fp32_to_bf16(bf16_to_fp32(hi)), hi)


def test_convert_words():
    x = np.random.default_rng(6).normal(0, 3, 5000).astype(np.float32)
    w = x.view(np.uint32)
    assert np.array_equal(convert_words(w, "fp32", "bf16"), fp32_to_bf16(w))
    assert np.array_equal(convert_words(w, "fp32", "fp16"), x.astype(np.float16).view(np.uint16))
    assert np.array_equal(convert_words(w, "fp32", "fp32"), w)
    b = fp32_to_bf16(w)
    assert np.array_equal(convert_words(b, "bf16", "fp32"), b.astype(np.uint32) << 16)
    h = x.astype(np.float16)
    assert np.array_equal(convert_words(h.view(np.uint16), "fp16", "fp32"), h.astype(np.float32).view(np.uint32))
    with pytest.raises(ValueError):
        convert_words(b, "bf16", "fp16")
