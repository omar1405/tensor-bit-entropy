"""Entropy functions against closed forms, and the Huffman code against an
independent construction."""
import math

import numpy as np
import pytest

from tbe import entropy as E


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8, 100, 256, 1000, 65536])
def test_uniform_is_log2_n(n):
    counts = np.full(n, 37)
    assert E.shannon_entropy(counts) == pytest.approx(math.log2(n), abs=1e-12)
    assert E.min_entropy(counts) == pytest.approx(math.log2(n), abs=1e-12)
    assert E.distinct(counts) == n
    for k in (1, 2, n):
        assert E.topk_mass(counts, k) == pytest.approx(min(k, n) / n)


@pytest.mark.parametrize("nbins", [1, 2, 256])
def test_constant_is_zero(nbins):
    counts = np.zeros(nbins, dtype=np.int64)
    counts[nbins // 2] = 12345
    assert E.shannon_entropy(counts) == 0.0
    assert E.min_entropy(counts) == 0.0
    assert E.distinct(counts) == 1
    assert E.topk_mass(counts, 1) == 1.0


@pytest.mark.parametrize("a,b", [(1, 1), (1, 3), (1, 9), (1, 999), (250, 750), (7, 5)])
def test_two_point(a, b):
    p = a / (a + b)
    h = -p * math.log2(p) - (1 - p) * math.log2(1 - p)
    counts = [0, a, 0, 0, b]
    assert E.shannon_entropy(counts) == pytest.approx(h, abs=1e-12)
    assert E.min_entropy(counts) == pytest.approx(-math.log2(max(p, 1 - p)), abs=1e-12)
    assert E.distinct(counts) == 2
    assert E.topk_mass(counts, 1) == pytest.approx(max(p, 1 - p))


def test_dyadic_distribution():
    counts = [8, 4, 2, 2]                 # 1/2, 1/4, 1/8, 1/8
    assert E.shannon_entropy(counts) == pytest.approx(1.75, abs=1e-12)
    assert E.min_entropy(counts) == pytest.approx(1.0, abs=1e-12)
    assert E.topk_mass(counts, 2) == pytest.approx(0.75)
    assert list(E.huffman_lengths(counts)) == [1, 2, 3, 3]
    assert E.huffman_average_length(counts) == pytest.approx(1.75)


def test_empty_and_zero_counts():
    assert E.shannon_entropy([]) == 0.0
    assert E.shannon_entropy([0, 0, 0]) == 0.0
    assert E.min_entropy([0, 0]) == 0.0
    assert E.distinct([0, 0]) == 0
    assert E.topk_mass([0, 0], 3) == 0.0
    assert E.huffman_average_length([0, 0]) == 0.0
    assert list(E.huffman_lengths([0, 0])) == [0, 0]


def test_zero_bins_do_not_change_the_entropy():
    rng = np.random.default_rng(1)
    c = rng.integers(1, 1000, 50)
    padded = np.concatenate([c, np.zeros(500, dtype=np.int64)])
    rng.shuffle(padded)
    assert E.shannon_entropy(padded) == pytest.approx(E.shannon_entropy(c), abs=1e-12)


def test_entropy_matches_direct_formula():
    rng = np.random.default_rng(2)
    for _ in range(50):
        c = rng.integers(0, 10000, int(rng.integers(2, 400)))
        p = c[c > 0] / c.sum()
        assert E.shannon_entropy(c) == pytest.approx(float(-(p * np.log2(p)).sum()), abs=1e-9)


def test_large_counts_keep_precision():
    assert E.shannon_entropy([10**12, 10**12]) == pytest.approx(1.0, abs=1e-12)
    assert E.shannon_entropy([10**15, 1]) < 1e-10


def test_negative_counts_rejected():
    with pytest.raises(ValueError):
        E.shannon_entropy([3, -1])


def test_histogram_dense_and_sparse_agree():
    rng = np.random.default_rng(3)
    s = rng.integers(0, 1 << 12, 5000)
    dense = E.histogram(s, 12)
    assert dense.size == 1 << 12 and dense.sum() == s.size
    assert np.array_equal(dense, np.bincount(s, minlength=1 << 12))
    wide = (s.astype(np.uint32) << 11) | 5          # 23-bit symbols
    sparse = E.histogram(wide, 23)
    assert sparse.sum() == s.size
    assert E.shannon_entropy(sparse) == pytest.approx(E.shannon_entropy(dense), abs=1e-12)
    assert E.distinct(sparse) == E.distinct(dense)


def test_topk_mass_matches_sorting():
    rng = np.random.default_rng(4)
    c = rng.integers(0, 500, 300)
    order = np.sort(c)[::-1]
    for k in (1, 2, 8, 50, 299, 300, 1000):
        assert E.topk_mass(c, k) == pytest.approx(order[:k].sum() / c.sum())
    assert E.topk_mass(c, 0) == 0.0


# ----------------------------------------------------------------- Huffman
def huffman_cost_reference(counts):
    """Total code length by the textbook method: keep a sorted list and merge
    the two smallest weights; the cost is the sum of all merged weights."""
    w = sorted(int(c) for c in counts if c > 0)
    if len(w) == 1:
        return w[0]
    cost = 0
    while len(w) > 1:
        a, b = w[0], w[1]
        cost += a + b
        w = sorted(w[2:] + [a + b])
    return cost


def test_huffman_single_symbol_gets_one_bit():
    assert list(E.huffman_lengths([0, 9, 0])) == [0, 1, 0]
    assert E.huffman_average_length([0, 9, 0]) == 1.0


def test_huffman_fibonacci_weights_make_a_chain():
    assert list(E.huffman_lengths([1, 1, 2, 3, 5, 8])) == [5, 5, 4, 3, 2, 1]


def test_huffman_uniform_power_of_two():
    assert list(E.huffman_lengths([5] * 16)) == [4] * 16


@pytest.mark.parametrize("seed", range(40))
def test_huffman_is_optimal_and_within_one_bit(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 300))
    c = rng.integers(0, 2000, n)
    if seed % 3 == 0:
        c = (rng.geometric(0.05, n) ** 2)          # heavy skew
    if np.count_nonzero(c) < 2:
        c[:2] = 1
    lengths = E.huffman_lengths(c)
    live = c > 0
    assert (lengths[~live] == 0).all() and (lengths[live] >= 1).all()
    # Kraft equality: a full binary tree
    assert sum(2.0 ** -int(l) for l in lengths[live]) == pytest.approx(1.0, abs=1e-12)
    total = int((c * lengths).sum())
    assert total == huffman_cost_reference(c)
    h, avg = E.shannon_entropy(c), E.huffman_average_length(c)
    assert h - 1e-12 <= avg < h + 1.0
