"""Histogram statistics: Shannon entropy, min-entropy, top-k mass, Huffman.

Every function takes a 1-D array of non-negative symbol counts. Zero counts are
ignored, so the same functions work for dense histograms and for the count
vector returned by numpy.unique.
"""
from __future__ import annotations

import heapq

import numpy as np

DENSE_MAX_BITS = 16


def histogram(symbols, nbits: int) -> np.ndarray:
    """Counts of each symbol value.

    For alphabets of up to 2^16 symbols the result is dense: index = symbol.
    For wider symbols it holds only the counts of the symbols that occur
    (sorted by symbol value), which is all the entropy functions need."""
    s = np.asarray(symbols).reshape(-1)
    if nbits <= DENSE_MAX_BITS:
        return np.bincount(s.astype(np.int64, copy=False), minlength=1 << nbits).astype(np.int64)
    return np.unique(s, return_counts=True)[1].astype(np.int64)


def _nonzero(counts) -> np.ndarray:
    c = np.asarray(counts, dtype=np.int64).reshape(-1)
    if (c < 0).any():
        raise ValueError("counts must be non-negative")
    return c[c > 0]


def shannon_entropy(counts) -> float:
    """Shannon entropy in bits per symbol of the empirical distribution
    (the plug-in estimate): H = -sum p log2 p. Empty input gives 0."""
    c = _nonzero(counts)
    n = int(c.sum())
    if n == 0:
        return 0.0
    # log2(n) - (1/n) sum c log2 c: one subtraction of similar magnitudes
    # at the end instead of one per symbol.
    h = np.log2(n) - float((c * np.log2(c)).sum()) / n
    return max(float(h), 0.0)


def min_entropy(counts) -> float:
    """Min-entropy in bits: -log2 of the probability of the most common symbol."""
    c = _nonzero(counts)
    n = int(c.sum())
    if n == 0:
        return 0.0
    return max(float(np.log2(n) - np.log2(int(c.max()))), 0.0)


def distinct(counts) -> int:
    """Number of symbols that occur at least once."""
    return int(_nonzero(counts).size)


def topk_mass(counts, k: int) -> float:
    """Fraction of all values covered by the k most common symbols."""
    c = _nonzero(counts)
    n = int(c.sum())
    if n == 0 or k <= 0:
        return 0.0
    if k >= c.size:
        return 1.0
    top = np.partition(c, c.size - k)[c.size - k:]
    return float(int(top.sum()) / n)


def huffman_lengths(counts) -> np.ndarray:
    """Code length in bits of every symbol in a binary Huffman code built on
    `counts`. Symbols with a zero count get length 0 (no code word). A
    histogram with a single symbol gets a 1-bit code, because a code word
    cannot be empty."""
    c = np.asarray(counts, dtype=np.int64).reshape(-1)
    lengths = np.zeros(c.size, dtype=np.int64)
    live = np.flatnonzero(c > 0)
    if live.size == 0:
        return lengths
    if live.size == 1:
        lengths[live[0]] = 1
        return lengths
    # Heap of (weight, tie-break id, node). Leaves are 0..n-1, merged nodes follow.
    n = live.size
    parent = np.full(2 * n - 1, -1, dtype=np.int64)
    heap = [(int(c[s]), i, i) for i, s in enumerate(live)]
    heapq.heapify(heap)
    nxt = n
    while len(heap) > 1:
        w0, _, a = heapq.heappop(heap)
        w1, _, b = heapq.heappop(heap)
        parent[a] = parent[b] = nxt
        heapq.heappush(heap, (w0 + w1, nxt, nxt))
        nxt += 1
    # Depth of each node: the root is the last one made; walk down in creation order.
    depth = np.zeros(2 * n - 1, dtype=np.int64)
    for node in range(2 * n - 3, -1, -1):
        depth[node] = depth[parent[node]] + 1
    lengths[live] = depth[:n]
    return lengths


def huffman_average_length(counts) -> float:
    """Average code length in bits per symbol of the Huffman code for `counts`."""
    c = np.asarray(counts, dtype=np.int64).reshape(-1)
    n = int(c.sum())
    if n == 0:
        return 0.0
    return float(int((c * huffman_lengths(c)).sum()) / n)
