"""Field split and join for FP32, FP16 and BF16."""
import numpy as np
import pytest

from tbe import formats as F

ALL16 = np.arange(1 << 16, dtype=np.uint16)


def special32():
    vals = [0x00000000, 0x80000000, 0x00000001, 0x007FFFFF, 0x00800000, 0x3F800000,
            0xBF800000, 0x7F7FFFFF, 0x7F800000, 0xFF800000, 0x7F800001, 0x7FC00000,
            0xFFFFFFFF, 0x12345678, 0xDEADBEEF]
    return np.array(vals, dtype=np.uint32)


def rand32(n=1_000_000, seed=5):
    return np.random.default_rng(seed).integers(0, 1 << 32, n, dtype=np.uint64).astype(np.uint32)


def test_format_tables():
    assert (F.FP32.width, F.FP32.exp_bits, F.FP32.man_bits) == (32, 8, 23)
    assert (F.FP16.width, F.FP16.exp_bits, F.FP16.man_bits) == (16, 5, 10)
    assert (F.BF16.width, F.BF16.exp_bits, F.BF16.man_bits) == (16, 8, 7)
    for f in F.FORMATS.values():
        assert 1 + f.exp_bits + f.man_bits == f.width
    assert [F.FORMATS[n].code for n in ("fp32", "fp16", "bf16")] == [0, 1, 2]
    assert F.get_format("BF16") is F.BF16
    with pytest.raises(ValueError):
        F.get_format("fp64")


@pytest.mark.parametrize("name", ["fp16", "bf16"])
def test_round_trip_all_16_bit_patterns(name):
    f = F.FORMATS[name]
    s, e, m = F.split_fields(ALL16, f)
    assert s.max() == 1 and e.max() == f.exp_mask and m.max() == f.man_mask
    assert np.array_equal(F.join_fields(s, e, m, f), ALL16)
    # every (sign, exponent, mantissa) triple occurs exactly once
    key = (s.astype(np.int64) << 15) | (e.astype(np.int64) << f.man_bits) | m
    assert np.array_equal(np.sort(key), np.arange(1 << 16))


def test_round_trip_fp32():
    w = np.concatenate([special32(), rand32()])
    s, e, m = F.split_fields(w, "fp32")
    assert np.array_equal(F.join_fields(s, e, m, "fp32"), w)


def test_fp16_fields_give_back_the_value():
    """Rebuild each float16 from its fields with plain arithmetic."""
    s, e, m = (x.astype(np.float64) for x in F.split_fields(ALL16, "fp16"))
    value = ALL16.view(np.float16).astype(np.float64)
    normal = np.where(e > 0, (1 + m / 1024) * 2.0 ** (e - 15), (m / 1024) * 2.0 ** -14)
    ref = np.where(s == 1, -normal, normal)
    finite = e < 31
    assert np.array_equal(ref[finite], value[finite])
    assert np.array_equal(np.isinf(value), (e == 31) & (m == 0))
    assert np.array_equal(np.isnan(value), (e == 31) & (m != 0))
    assert np.array_equal(np.signbit(value), s == 1)


def test_bf16_fields_give_back_the_value():
    s, e, m = (x.astype(np.float64) for x in F.split_fields(ALL16, "bf16"))
    with np.errstate(invalid="ignore"):
        value = F.words_to_float(ALL16, "bf16").astype(np.float64)
    normal = np.where(e > 0, (1 + m / 128) * 2.0 ** (e - 127), (m / 128) * 2.0 ** -126)
    ref = np.where(s == 1, -normal, normal)
    finite = e < 255
    assert np.array_equal(ref[finite], value[finite])
    assert np.array_equal(np.isinf(value), (e == 255) & (m == 0))
    assert np.array_equal(np.isnan(value), (e == 255) & (m != 0))


def test_fp32_fields_give_back_the_value():
    w = np.concatenate([special32(), rand32(200_000, seed=6)])
    s, e, m = (x.astype(np.float64) for x in F.split_fields(w, "fp32"))
    with np.errstate(invalid="ignore"):
        value = w.view(np.float32).astype(np.float64)
    normal = np.where(e > 0, (1 + m / 2 ** 23) * 2.0 ** (e - 127), (m / 2 ** 23) * 2.0 ** -126)
    ref = np.where(s == 1, -normal, normal)
    finite = e < 255
    assert np.array_equal(ref[finite], value[finite])
    assert np.array_equal(np.isnan(value), (e == 255) & (m != 0))


def test_join_rejects_out_of_range_fields():
    with pytest.raises(ValueError):
        F.join_fields([2], [0], [0], "bf16")
    with pytest.raises(ValueError):
        F.join_fields([0], [32], [0], "fp16")
    with pytest.raises(ValueError):
        F.join_fields([0], [0], [128], "bf16")


def test_to_words_views_floats_without_conversion():
    x = np.array([1.0, -2.5, 0.0, np.inf], dtype=np.float32)
    assert list(F.to_words(x, "fp32")) == [0x3F800000, 0xC0200000, 0, 0x7F800000]
    h = np.array([1.0, -2.0], dtype=np.float16)
    assert list(F.to_words(h, "fp16")) == [0x3C00, 0xC000]
    assert F.to_words(x.reshape(2, 2), "fp32").shape == (4,)
    # big-endian input holds the same values
    assert np.array_equal(F.to_words(x.astype(">f4"), "fp32"), F.to_words(x, "fp32"))
    # unsigned words pass through
    raw = np.array([0x3F80, 0xBF80], dtype=np.uint16)
    assert np.array_equal(F.to_words(raw, "bf16"), raw)


def test_to_words_rejects_wrong_types():
    with pytest.raises(ValueError):
        F.to_words(np.zeros(4, dtype=np.float64), "fp32")
    with pytest.raises(ValueError):
        F.to_words(np.zeros(4, dtype=np.float32), "fp16")
    with pytest.raises(ValueError):
        F.to_words(np.zeros(4, dtype=np.float16), "bf16")


def test_default_format():
    assert F.default_format(np.float32) is F.FP32
    assert F.default_format(np.float16) is F.FP16
    assert F.default_format(np.uint32) is F.FP32
    assert F.default_format(np.uint16) is F.BF16
    assert F.default_format(np.float64) is None
    assert F.default_format(np.int64) is None


def test_classify():
    words = np.array([0x0000, 0x8000, 0x0001, 0x007F, 0x0080, 0x3F80, 0x7F7F, 0x7F80, 0xFF80, 0x7FC0],
                     dtype=np.uint16)
    assert F.classify(words, "bf16") == {"zero": 2, "subnormal": 2, "normal": 3, "inf": 2, "nan": 1}
    c = F.classify(ALL16, "fp16")
    assert c == {"zero": 2, "subnormal": 2 * 1023, "normal": 2 * 30 * 1024, "inf": 2, "nan": 2 * 1023}
    assert sum(c.values()) == 1 << 16


def test_words_to_float():
    assert list(F.words_to_float(np.array([0x3F80, 0xC000], dtype=np.uint16), "bf16")) == [1.0, -2.0]
    assert list(F.words_to_float(np.array([0x3C00], dtype=np.uint16), "fp16")) == [1.0]
    assert list(F.words_to_float(np.array([0x40490FDB], dtype=np.uint32), "fp32")) == [np.float32(np.pi)]
