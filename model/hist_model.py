"""Bit-exact Python model of the RTL blocks.

    stream_histogram     saturating counts of a symbol stream, per frame
    field_split          sign / exponent / mantissa of FP32, FP16, BF16 words
    fp_field_histogram   field_split followed by stream_histogram

The model works on whole frames. It defines the values the RTL must output;
the cycle timing is checked by the testbenches.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tbe.formats import get_format, split_fields  # noqa: E402

FIELD_SIGN, FIELD_EXP, FIELD_MAN, FIELD_SIGN_EXP = 0, 1, 2, 3
FORMAT_BY_CODE = {0: "fp32", 1: "fp16", 2: "bf16"}


def histogram_counts(symbols, sym_w: int, cnt_w: int) -> np.ndarray:
    """Counts of one frame, saturated at 2^cnt_w - 1. Index = symbol."""
    s = np.asarray(symbols, dtype=np.int64).reshape(-1)
    if s.size and (s.min() < 0 or s.max() >= (1 << sym_w)):
        raise ValueError("symbol out of range")
    counts = np.bincount(s, minlength=1 << sym_w)
    return np.minimum(counts, (1 << cnt_w) - 1).astype(np.int64)


def frame_readouts(frames, sym_w: int, cnt_w: int, clear: bool = True) -> list:
    """Readout of every frame. With clear=False the counters keep counting
    across frames (each one still saturates at 2^cnt_w - 1)."""
    out, total = [], np.zeros(1 << sym_w, dtype=np.int64)
    top = (1 << cnt_w) - 1
    for f in frames:
        c = np.bincount(np.asarray(f, dtype=np.int64).reshape(-1), minlength=1 << sym_w)
        total = c if clear else total + c
        out.append(np.minimum(total, top).astype(np.int64))
    return out


def field_split(words, fmt):
    """(sign, exponent, mantissa) of raw words. `fmt` is a name or an RTL FORMAT code."""
    fmt = FORMAT_BY_CODE.get(fmt, fmt)
    return split_fields(words, fmt)


def symbol_width(fmt, field: int) -> int:
    """SYM_W of fp_field_histogram for a format and FIELD value."""
    f = get_format(FORMAT_BY_CODE.get(fmt, fmt))
    return {FIELD_SIGN: 1, FIELD_EXP: f.exp_bits, FIELD_MAN: f.man_bits,
            FIELD_SIGN_EXP: f.exp_bits + 1}[field]


def field_symbols(words, fmt, field: int) -> np.ndarray:
    """Symbols that fp_field_histogram counts for FIELD = `field`."""
    f = get_format(FORMAT_BY_CODE.get(fmt, fmt))
    sign, exp, man = split_fields(words, f)
    if field == FIELD_SIGN:
        return sign.astype(np.int64)
    if field == FIELD_EXP:
        return exp.astype(np.int64)
    if field == FIELD_MAN:
        return man.astype(np.int64)
    if field == FIELD_SIGN_EXP:
        return (sign.astype(np.int64) << f.exp_bits) | exp.astype(np.int64)
    raise ValueError(f"FIELD must be 0 to 3, got {field}")
