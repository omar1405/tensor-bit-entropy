"""The Python model of the RTL blocks (model/hist_model.py)."""
import numpy as np
import pytest

import hist_model as M
from tbe.formats import FORMATS


def brute(symbols, nbins, top):
    c = [0] * nbins
    for s in symbols:
        if c[int(s)] < top:
            c[int(s)] += 1
    return c


@pytest.mark.parametrize("sym_w,cnt_w", [(1, 1), (2, 3), (4, 2), (8, 4), (8, 32), (11, 16)])
def test_counts_match_a_saturating_loop(sym_w, cnt_w):
    rng = np.random.default_rng(sym_w * 100 + cnt_w)
    s = np.concatenate([rng.integers(0, 1 << sym_w, 3000), np.full(40, (1 << sym_w) - 1)])
    got = M.histogram_counts(s, sym_w, cnt_w)
    assert got.size == 1 << sym_w
    assert list(got) == brute(s, 1 << sym_w, (1 << cnt_w) - 1)
    assert got.max() <= (1 << cnt_w) - 1


def test_out_of_range_symbol_rejected():
    with pytest.raises(ValueError):
        M.histogram_counts([0, 4], 2, 8)


def test_frame_readouts_clear_and_keep():
    frames = [[0, 0, 1], [1, 1, 1, 1], [3] * 20]
    assert [list(c) for c in M.frame_readouts(frames, 2, 3)] == [[2, 1, 0, 0], [0, 4, 0, 0], [0, 0, 0, 7]]
    assert [list(c) for c in M.frame_readouts(frames, 2, 3, clear=False)] == \
        [[2, 1, 0, 0], [2, 5, 0, 0], [2, 5, 0, 7]]
    # saturating increments equal the minimum of the running total and the limit
    rng = np.random.default_rng(1)
    frames = [rng.integers(0, 4, 30) for _ in range(5)]
    total = [0] * 4
    for f, got in zip(frames, M.frame_readouts(frames, 2, 4, clear=False)):
        for s in f:
            total[s] = min(total[s] + 1, 15)
        assert list(got) == total


@pytest.mark.parametrize("name,widths", [("fp32", (1, 8, 23, 9)), ("fp16", (1, 5, 10, 6)), ("bf16", (1, 8, 7, 9))])
def test_field_symbols(name, widths):
    fmt = FORMATS[name]
    assert tuple(M.symbol_width(name, f) for f in range(4)) == widths
    assert M.symbol_width(fmt.code, 1) == widths[1]             # RTL FORMAT code works too
    rng = np.random.default_rng(fmt.code)
    w = rng.integers(0, 1 << fmt.width, 5000, dtype=np.uint64)
    for field in range(4):
        got = M.field_symbols(w, name, field)
        ref = [(int(x) >> (fmt.width - 1),
                (int(x) >> fmt.man_bits) & fmt.exp_mask,
                int(x) & fmt.man_mask,
                int(x) >> fmt.man_bits)[field] for x in w]
        assert list(got) == ref
        assert got.max() < (1 << widths[field])
    s, e, m = M.field_split(w, fmt.code)
    assert np.array_equal(s, M.field_symbols(w, name, 0)) and np.array_equal(m, M.field_symbols(w, name, 2))
    with pytest.raises(ValueError):
        M.field_symbols(w, name, 4)
