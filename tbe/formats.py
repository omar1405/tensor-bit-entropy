"""Floating-point word formats and bit-field helpers.

A tensor is handled as an array of unsigned words (the raw bit patterns):

    format   word     sign   exponent   mantissa
    fp32     uint32   1      8          23
    fp16     uint16   1      5          10
    bf16     uint16   1      8          7

numpy has no bfloat16 type, so BF16 data is always a uint16 array.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FloatFormat:
    """Layout of one binary floating-point format, most significant bit first:
    sign (1 bit), exponent (`exp_bits`), mantissa (`man_bits`)."""

    name: str
    width: int
    exp_bits: int
    man_bits: int

    @property
    def word_dtype(self):
        return np.dtype("<u4") if self.width == 32 else np.dtype("<u2")

    @property
    def exp_mask(self) -> int:
        return (1 << self.exp_bits) - 1

    @property
    def man_mask(self) -> int:
        return (1 << self.man_bits) - 1

    @property
    def code(self) -> int:
        """Value of the FORMAT parameter of the RTL modules."""
        return {"fp32": 0, "fp16": 1, "bf16": 2}[self.name]


FP32 = FloatFormat("fp32", 32, 8, 23)
FP16 = FloatFormat("fp16", 16, 5, 10)
BF16 = FloatFormat("bf16", 16, 8, 7)
FORMATS = {f.name: f for f in (FP32, FP16, BF16)}


def get_format(fmt) -> FloatFormat:
    """Accept a FloatFormat or its name ("fp32", "fp16", "bf16")."""
    if isinstance(fmt, FloatFormat):
        return fmt
    try:
        return FORMATS[str(fmt).lower()]
    except KeyError:
        raise ValueError(f"unknown format {fmt!r}; use one of {sorted(FORMATS)}") from None


def default_format(dtype) -> FloatFormat | None:
    """Format implied by a numpy dtype, or None when there is no natural choice.
    Unsigned integer arrays are taken as raw words: uint32 as FP32, uint16 as BF16."""
    dtype = np.dtype(dtype)
    if dtype.kind == "f" and dtype.itemsize == 4:
        return FP32
    if dtype.kind == "f" and dtype.itemsize == 2:
        return FP16
    if dtype.kind == "u" and dtype.itemsize == 4:
        return FP32
    if dtype.kind == "u" and dtype.itemsize == 2:
        return BF16
    return None


def to_words(arr, fmt) -> np.ndarray:
    """Flat array of raw words for `arr` in format `fmt`.

    float32 and float16 arrays are reinterpreted (not converted) and must match
    the width of `fmt`. Unsigned integer arrays of the right width are taken as
    bit patterns."""
    fmt = get_format(fmt)
    a = np.asarray(arr)
    if a.dtype.itemsize * 8 != fmt.width or a.dtype.kind not in "fui":
        raise ValueError(f"cannot view dtype {a.dtype} as {fmt.name} words")
    if a.dtype.kind == "f" and fmt is BF16:
        raise ValueError("float16 data is FP16, not BF16; convert the FP32 source with fp32_to_bf16")
    little = a.astype(a.dtype.newbyteorder("<"), copy=False)
    return np.ascontiguousarray(little).reshape(-1).view(fmt.word_dtype)


def split_fields(words, fmt):
    """Split raw words into (sign, exponent, mantissa) unsigned arrays."""
    fmt = get_format(fmt)
    w = np.asarray(words).astype(fmt.word_dtype, copy=False)
    sign = (w >> (fmt.width - 1)).astype(np.uint8)
    exp = ((w >> fmt.man_bits) & fmt.exp_mask).astype(np.uint16)
    man = (w & fmt.man_mask).astype(np.uint32)
    return sign, exp, man


def join_fields(sign, exp, man, fmt) -> np.ndarray:
    """Inverse of split_fields."""
    fmt = get_format(fmt)
    s = np.asarray(sign).astype(np.uint64)
    e = np.asarray(exp).astype(np.uint64)
    m = np.asarray(man).astype(np.uint64)
    if (s > 1).any() or (e > fmt.exp_mask).any() or (m > fmt.man_mask).any():
        raise ValueError("field value out of range")
    w = (s << np.uint64(fmt.width - 1)) | (e << np.uint64(fmt.man_bits)) | m
    return w.astype(fmt.word_dtype)


def classify(words, fmt) -> dict:
    """Count zeros, subnormals, normals, infinities and NaNs."""
    fmt = get_format(fmt)
    _, exp, man = split_fields(words, fmt)
    e0, e1, m0 = exp == 0, exp == fmt.exp_mask, man == 0
    return {
        "zero": int(np.count_nonzero(e0 & m0)),
        "subnormal": int(np.count_nonzero(e0 & ~m0)),
        "normal": int(np.count_nonzero(~e0 & ~e1)),
        "inf": int(np.count_nonzero(e1 & m0)),
        "nan": int(np.count_nonzero(e1 & ~m0)),
    }


def fp32_to_bf16(words32) -> np.ndarray:
    """Convert FP32 words to BF16 words with round-to-nearest-even.

    BF16 is the upper 16 bits of an FP32 word, so the conversion rounds away
    the lower 16 mantissa bits. A carry out of the mantissa moves into the
    exponent, which is the correct result, including overflow to infinity and
    subnormal-to-normal carries. NaN stays NaN: the sign and the upper payload
    bits are kept and the quiet bit is set, with no rounding.
    """
    x = np.asarray(words32).astype(np.uint32, copy=False)
    hi = (x >> np.uint32(16)).astype(np.uint32)
    lo = x & np.uint32(0xFFFF)
    round_up = (lo > 0x8000) | ((lo == 0x8000) & ((hi & 1) == 1))
    out = hi + round_up.astype(np.uint32)
    is_nan = ((x & np.uint32(0x7F800000)) == 0x7F800000) & ((x & np.uint32(0x007FFFFF)) != 0)
    out = np.where(is_nan, hi | np.uint32(0x0040), out)
    return out.astype(np.uint16)


def bf16_to_fp32(words16) -> np.ndarray:
    """Widen BF16 words to FP32 words. Exact."""
    return np.asarray(words16).astype(np.uint32) << np.uint32(16)


def convert_words(words, src, dst) -> np.ndarray:
    """Convert raw words between formats. Supported: any format to itself,
    fp32 to bf16 (round-to-nearest-even), fp32 to fp16 (numpy cast, also
    round-to-nearest-even), bf16 to fp32 and fp16 to fp32 (exact)."""
    src, dst = get_format(src), get_format(dst)
    w = np.asarray(words).astype(src.word_dtype, copy=False)
    if src is dst:
        return w
    if src is FP32 and dst is BF16:
        return fp32_to_bf16(w)
    if src is FP32 and dst is FP16:
        with np.errstate(over="ignore", invalid="ignore"):
            return w.view("<f4").astype("<f2").view("<u2")
    if src is BF16 and dst is FP32:
        return bf16_to_fp32(w)
    if src is FP16 and dst is FP32:
        return w.view("<f2").astype("<f4").view("<u4")
    raise ValueError(f"conversion {src.name} to {dst.name} is not supported")


def words_to_float(words, fmt) -> np.ndarray:
    """Numeric values of raw words, as float32."""
    fmt = get_format(fmt)
    w = np.asarray(words).astype(fmt.word_dtype, copy=False)
    if fmt is FP32:
        return w.view("<f4")
    if fmt is FP16:
        return w.view("<f2").astype(np.float32)
    return bf16_to_fp32(w).view("<f4")
