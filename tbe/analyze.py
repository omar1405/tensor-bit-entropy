"""Per-tensor and whole-file bit-field statistics.

For each tensor the words are split into sign, exponent and mantissa, and a
histogram of each field gives its entropy. The "ideal bits per value" is the
sum of the three field entropies: the average size an ideal entropy coder
would reach if it coded each field on its own, with a table built for that
tensor. It is compared with the raw word width.

Mantissa estimate. A plug-in entropy over 2^23 symbols cannot exceed
log2(number of values), so for FP32 it would understate the mantissa of any
tensor with fewer than tens of millions of values. For mantissas wider than
16 bits the mantissa is therefore cut into chunks of at most 8 bits (most
significant first) and the chunk entropies are added. That sum is never below
the plug-in value. FP16 and BF16 mantissas use the plug-in value directly.
"""
from __future__ import annotations

import numpy as np

from . import entropy as E
from .formats import classify, convert_words, get_format, split_fields

CHUNK_BITS = 8
PLUGIN_MAX_BITS = 16
SMALL_SAMPLE_FACTOR = 16


def mantissa_chunks(fmt) -> list[tuple[int, int]]:
    """(shift, bits) of each mantissa chunk, most significant chunk first."""
    fmt = get_format(fmt)
    out, hi = [], fmt.man_bits
    while hi > 0:
        bits = min(CHUNK_BITS, hi)
        out.append((hi - bits, bits))
        hi -= bits
    return out


class FieldHistograms:
    """Histograms of every field of one tensor, or of several tensors pooled.

    sign, exp, sign_exp, chunks[i] and bytes[i] are dense count arrays.
    man is dense for mantissas of up to 16 bits; for wider mantissas it holds
    only the counts of the values that occur, until `add` pools two objects,
    which switches it to a dense array of 2^man_bits counters."""

    def __init__(self, fmt):
        self.fmt = get_format(fmt)
        f = self.fmt
        self.n = 0
        self.sign = np.zeros(2, np.int64)
        self.exp = np.zeros(1 << f.exp_bits, np.int64)
        self.sign_exp = np.zeros(2 << f.exp_bits, np.int64)
        self.chunks = [np.zeros(1 << b, np.int64) for _, b in mantissa_chunks(f)]
        self.bytes = [np.zeros(256, np.int64) for _ in range(f.width // 8)]
        self.man = np.zeros(0, np.int64)
        self._man_values = None          # symbol values matching self.man when it is sparse
        self.classes = {"zero": 0, "subnormal": 0, "normal": 0, "inf": 0, "nan": 0}

    @classmethod
    def from_words(cls, words, fmt):
        h = cls(fmt)
        f = h.fmt
        w = np.asarray(words).reshape(-1).astype(f.word_dtype, copy=False)
        h.n = int(w.size)
        sign, exp, man = split_fields(w, f)
        h.sign = E.histogram(sign, 1)
        h.exp = E.histogram(exp, f.exp_bits)
        h.sign_exp = E.histogram((sign.astype(np.uint32) << f.exp_bits) | exp, f.exp_bits + 1)
        h.chunks = [E.histogram((man >> s) & ((1 << b) - 1), b) for s, b in mantissa_chunks(f)]
        h.bytes = [E.histogram((w >> (8 * i)) & 0xFF, 8) for i in range(f.width // 8)]
        if f.man_bits <= E.DENSE_MAX_BITS:
            h.man = E.histogram(man, f.man_bits)
        else:
            h._man_values, counts = np.unique(man, return_counts=True)
            h.man = counts.astype(np.int64)
        h.classes = classify(w, f)
        return h

    def _dense_man(self) -> np.ndarray:
        if self._man_values is None and self.man.size == (1 << self.fmt.man_bits):
            return self.man
        dense = np.zeros(1 << self.fmt.man_bits, np.int64)
        if self._man_values is not None:
            dense[self._man_values] = self.man
        return dense

    def add(self, other: "FieldHistograms") -> None:
        """Pool the counts of `other` into this object."""
        if other.fmt is not self.fmt:
            raise ValueError("cannot pool histograms of different formats")
        self.n += other.n
        self.sign = self.sign + other.sign
        self.exp = self.exp + other.exp
        self.sign_exp = self.sign_exp + other.sign_exp
        self.chunks = [a + b for a, b in zip(self.chunks, other.chunks)]
        self.bytes = [a + b for a, b in zip(self.bytes, other.bytes)]
        dense = self._dense_man()
        if other._man_values is not None:
            dense[other._man_values] += other.man
        elif other.man.size:
            dense = dense + other.man
        self.man, self._man_values = dense, None
        for k, v in other.classes.items():
            self.classes[k] += v


def _field(prefix, counts, topk) -> dict:
    return {
        f"{prefix}_entropy": E.shannon_entropy(counts),
        f"{prefix}_min_entropy": E.min_entropy(counts),
        f"{prefix}_distinct": E.distinct(counts),
        f"{prefix}_topk_mass": E.topk_mass(counts, topk),
    }


def stats(h: FieldHistograms, name="", shape=(), topk=8, huffman=False) -> dict:
    """Flat record of statistics for one set of histograms."""
    f = h.fmt
    rec = {"name": name, "format": f.name, "shape": "x".join(str(int(d)) for d in shape),
           "n_values": h.n, "raw_bits": f.width, "topk": int(topk)}
    rec.update(_field("sign", h.sign, topk))
    rec.update(_field("exp", h.exp, topk))
    rec["exp_mode"] = int(np.argmax(h.exp)) if h.n else 0
    man = _field("man", h.man, topk)
    plugin = man["man_entropy"]
    chunked = float(sum(E.shannon_entropy(c) for c in h.chunks))
    use_plugin = f.man_bits <= PLUGIN_MAX_BITS
    rec["man_entropy"] = plugin if use_plugin else chunked
    rec["man_estimator"] = "plugin" if use_plugin else "chunked"
    rec["man_plugin_entropy"] = plugin
    rec["man_chunked_entropy"] = chunked
    rec["man_min_entropy"] = man["man_min_entropy"]
    rec["man_distinct"] = man["man_distinct"]
    rec["man_topk_mass"] = man["man_topk_mass"]
    joint = E.shannon_entropy(h.sign_exp)
    rec["sign_exp_joint_entropy"] = joint
    rec["sign_exp_mutual_info"] = max(rec["sign_entropy"] + rec["exp_entropy"] - joint, 0.0)
    for i in range(4):
        rec[f"byte{i}_entropy"] = E.shannon_entropy(h.bytes[i]) if i < len(h.bytes) else ""
    ideal = rec["sign_entropy"] + rec["exp_entropy"] + rec["man_entropy"]
    rec["ideal_bits"] = ideal
    rec["ideal_ratio"] = ideal / f.width
    rec["saving_pct"] = 100.0 * (1.0 - ideal / f.width)
    alphabet = max(1 << f.exp_bits, 1 << (f.man_bits if use_plugin else min(f.man_bits, CHUNK_BITS)))
    rec["small_sample"] = bool(h.n < SMALL_SAMPLE_FACTOR * alphabet)
    if huffman:
        rec["exp_huffman_bits"] = E.huffman_average_length(h.exp)
        rec["exp_huffman_overhead"] = rec["exp_huffman_bits"] - rec["exp_entropy"]
    else:
        rec["exp_huffman_bits"] = rec["exp_huffman_overhead"] = ""
    for k, v in h.classes.items():
        rec[f"n_{k}"] = v
    return rec


def analyze_tensor(data, fmt, name="", shape=None, topk=8, huffman=False, as_format=None):
    """Statistics of one tensor.

    `data` holds raw words (unsigned integers) or floats matching `fmt`.
    With `as_format`, the words are first converted to that format (see
    formats.convert_words). Returns (record, FieldHistograms)."""
    from .formats import to_words

    fmt = get_format(fmt)
    arr = np.asarray(data)
    if shape is None:
        shape = arr.shape
    words = to_words(arr, fmt)
    if as_format is not None and get_format(as_format) is not fmt:
        words = convert_words(words, fmt, as_format)
        fmt = get_format(as_format)
    h = FieldHistograms.from_words(words, fmt)
    return stats(h, name=name, shape=shape, topk=topk, huffman=huffman), h


def rollup(records, hists, topk=8, huffman=False) -> dict:
    """Whole-file figures.

    Returns {"pooled": [...], "total": {...}}. Each pooled record adds the
    histograms of every tensor of one format, as if one code table served the
    whole file. `weighted_ideal_bits` is the mean of the per-tensor ideal bits
    weighted by tensor size, as if every tensor had its own tables (the tables
    themselves are not counted)."""
    pools, order = {}, []
    for rec, h in zip(records, hists):
        key = h.fmt.name
        if key not in pools:
            pools[key] = FieldHistograms(h.fmt)
            order.append(key)
        pools[key].add(h)
    pooled = []
    for key in order:
        mine = [r for r in records if r["format"] == key]
        n = sum(r["n_values"] for r in mine)
        rec = stats(pools[key], name=f"[pooled {key}]", topk=topk, huffman=huffman)
        rec["tensors"] = len(mine)
        rec["weighted_ideal_bits"] = (sum(r["n_values"] * r["ideal_bits"] for r in mine) / n) if n else 0.0
        pooled.append(rec)
    raw = sum(r["n_values"] * r["raw_bits"] for r in records)
    per_tensor = sum(r["n_values"] * r["ideal_bits"] for r in records)
    one_table = sum(r["n_values"] * r["ideal_bits"] for r in pooled)
    total = {
        "tensors": len(records),
        "n_values": sum(r["n_values"] for r in records),
        "raw_bits_total": raw,
        "ideal_bits_total_per_tensor": per_tensor,
        "ideal_bits_total_pooled": one_table,
        "ideal_ratio_per_tensor": per_tensor / raw if raw else 0.0,
        "ideal_ratio_pooled": one_table / raw if raw else 0.0,
    }
    return {"pooled": pooled, "total": total}


def analyze_tensors(tensors, topk=8, huffman=False, as_format=None) -> dict:
    """Analyze an iterable of readers.Tensor. Returns
    {"tensors": [records], "pooled": [...], "total": {...}, "histograms": [...]}."""
    records, hists = [], []
    for t in tensors:
        target = None
        if as_format is not None and t.fmt.name == "fp32":
            target = as_format
        rec, h = analyze_tensor(t.words, t.fmt, name=t.name, shape=t.shape, topk=topk,
                                huffman=huffman, as_format=target)
        records.append(rec)
        hists.append(h)
    out = rollup(records, hists, topk=topk, huffman=huffman)
    out["tensors"] = records
    out["histograms"] = hists
    return out
