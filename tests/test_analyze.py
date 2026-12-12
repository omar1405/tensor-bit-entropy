"""Per-tensor statistics, roll-ups, output files and the command line."""
import csv
import json
import math
import pathlib
import re

import numpy as np
import pytest

from tbe import analyze as A
from tbe.__main__ import demo_tensors, main
from tbe.formats import fp32_to_bf16, to_words
from tbe.readers import Tensor, write_safetensors
from tbe.report import COLUMNS, text_table, write_csv, write_json
from tbe.synth import synthetic

ROOT = pathlib.Path(__file__).resolve().parents[1]
ALL16 = np.arange(1 << 16, dtype=np.uint16)


def test_mantissa_chunks():
    assert A.mantissa_chunks("fp32") == [(15, 8), (7, 8), (0, 7)]
    assert A.mantissa_chunks("fp16") == [(2, 8), (0, 2)]
    assert A.mantissa_chunks("bf16") == [(0, 7)]


@pytest.mark.parametrize("name,e,m", [("fp16", 5, 10), ("bf16", 8, 7)])
def test_all_patterns_use_every_bit(name, e, m):
    rec, h = A.analyze_tensor(ALL16, name, name="all")
    assert rec["n_values"] == 65536 and rec["raw_bits"] == 16
    assert rec["sign_entropy"] == pytest.approx(1.0)
    assert rec["exp_entropy"] == pytest.approx(e)
    assert rec["man_entropy"] == pytest.approx(m)
    assert rec["man_estimator"] == "plugin"
    assert rec["ideal_bits"] == pytest.approx(16.0)
    assert rec["ideal_ratio"] == pytest.approx(1.0) and rec["saving_pct"] == pytest.approx(0.0)
    assert rec["sign_exp_joint_entropy"] == pytest.approx(e + 1)
    assert rec["sign_exp_mutual_info"] == pytest.approx(0.0, abs=1e-9)
    assert rec["byte0_entropy"] == pytest.approx(8.0) and rec["byte1_entropy"] == pytest.approx(8.0)
    assert rec["byte2_entropy"] == "" and rec["byte3_entropy"] == ""
    assert (rec["exp_distinct"], rec["man_distinct"], rec["sign_distinct"]) == (1 << e, 1 << m, 2)
    assert rec["exp_min_entropy"] == pytest.approx(e)
    assert rec["exp_topk_mass"] == pytest.approx(8 / (1 << e))
    assert h.n == 65536 and h.exp.sum() == 65536


@pytest.mark.parametrize("name,dtype", [("fp32", np.float32), ("fp16", np.float16)])
def test_constant_tensor_has_zero_entropy(name, dtype):
    rec, _ = A.analyze_tensor(np.full((8, 9), 1.5, dtype=dtype), name)
    for k in ("sign_entropy", "exp_entropy", "man_entropy", "ideal_bits", "sign_exp_joint_entropy",
              "byte0_entropy", "byte1_entropy", "man_plugin_entropy", "man_chunked_entropy"):
        assert rec[k] == 0.0
    assert rec["shape"] == "8x9" and rec["n_values"] == 72
    assert rec["exp_distinct"] == 1 and rec["exp_topk_mass"] == 1.0 and rec["saving_pct"] == 100.0
    assert rec["n_normal"] == 72 and rec["n_zero"] == 0
    assert rec["exp_mode"] == (127 if name == "fp32" else 15)


def test_two_values_one_bit():
    x = np.array([1.0, -1.0] * 512, dtype=np.float32)            # only the sign differs
    rec, _ = A.analyze_tensor(x, "fp32")
    assert rec["sign_entropy"] == pytest.approx(1.0)
    assert rec["exp_entropy"] == 0.0 and rec["man_entropy"] == 0.0
    assert rec["ideal_bits"] == pytest.approx(1.0)
    assert rec["byte3_entropy"] == pytest.approx(1.0) and rec["byte0_entropy"] == 0.0
    x = np.array([1.0, 2.0, 4.0, 8.0] * 256, dtype=np.float32)   # four exponents, equally often
    rec, _ = A.analyze_tensor(x, "fp32")
    assert rec["exp_entropy"] == pytest.approx(2.0) and rec["exp_distinct"] == 4
    assert rec["ideal_bits"] == pytest.approx(2.0)


def test_fp32_chunked_mantissa():
    # 2^16 mantissas with the top 16 bits counting and the low 7 bits zero:
    # the chunks are independent, so chunked and plug-in agree at 16 bits.
    man = np.arange(1 << 16, dtype=np.uint32) << 7
    rec, _ = A.analyze_tensor(np.uint32(0x3F800000) | man, "fp32")
    assert rec["man_estimator"] == "chunked"
    assert rec["man_plugin_entropy"] == pytest.approx(16.0)
    assert rec["man_chunked_entropy"] == pytest.approx(16.0)
    assert rec["man_entropy"] == pytest.approx(16.0)
    assert rec["man_distinct"] == 1 << 16
    # Half zeros, half random: zeros clear all chunks together, so the chunked
    # sum is above the plug-in value, never below.
    rng = np.random.default_rng(1)
    w = rng.integers(0, 1 << 32, 1 << 16, dtype=np.uint64).astype(np.uint32)
    w[::2] = 0
    rec, _ = A.analyze_tensor(w, "fp32")
    assert rec["man_chunked_entropy"] > rec["man_plugin_entropy"] + 1.0
    assert rec["man_entropy"] == rec["man_chunked_entropy"]


def test_plugin_mantissa_is_bounded_by_sample_size():
    x = synthetic("gaussian", 4096)
    rec, _ = A.analyze_tensor(x, "fp32")
    assert rec["man_plugin_entropy"] <= math.log2(4096) + 1e-9
    assert rec["man_chunked_entropy"] >= rec["man_plugin_entropy"]
    assert 20.0 < rec["man_entropy"] <= 23.0


def test_known_gaussian_figures():
    """A Gaussian has a mantissa close to full entropy and a skewed exponent."""
    x = synthetic("gaussian", 1 << 18)
    for fmt, words, man_bits in (("fp32", to_words(x, "fp32"), 23),
                                 ("bf16", fp32_to_bf16(to_words(x, "fp32")), 7)):
        rec, _ = A.analyze_tensor(words, fmt)
        assert rec["sign_entropy"] == pytest.approx(1.0, abs=1e-3)
        assert 2.3 < rec["exp_entropy"] < 2.8
        assert man_bits - 0.1 < rec["man_entropy"] <= man_bits
        assert rec["sign_exp_mutual_info"] < 0.01
        assert rec["small_sample"] is False


def test_small_sample_flag():
    assert A.analyze_tensor(np.zeros(100, np.float32), "fp32")[0]["small_sample"] is True
    assert A.analyze_tensor(np.zeros(4096, np.float32), "fp32")[0]["small_sample"] is False
    assert A.analyze_tensor(np.zeros(16383, np.float16), "fp16")[0]["small_sample"] is True
    assert A.analyze_tensor(np.zeros(16384, np.float16), "fp16")[0]["small_sample"] is False


def test_huffman_columns():
    x = synthetic("laplace", 50000)
    rec, _ = A.analyze_tensor(x, "fp32", huffman=True)
    assert rec["exp_entropy"] <= rec["exp_huffman_bits"] < rec["exp_entropy"] + 1
    assert rec["exp_huffman_overhead"] == pytest.approx(rec["exp_huffman_bits"] - rec["exp_entropy"])
    assert A.analyze_tensor(x, "fp32")[0]["exp_huffman_bits"] == ""


def test_as_format_matches_explicit_conversion():
    x = synthetic("uniform", 30000)
    a, _ = A.analyze_tensor(x, "fp32", as_format="bf16")
    b, _ = A.analyze_tensor(fp32_to_bf16(to_words(x, "fp32")), "bf16")
    assert a == b and a["format"] == "bf16"
    c, _ = A.analyze_tensor(x, "fp32", as_format="fp16")
    d, _ = A.analyze_tensor(x.astype(np.float16), "fp16")
    assert c == d


def make_tensors():
    x = synthetic("gaussian", 20000)
    y = synthetic("relu", 5000)
    return [Tensor("a", A.get_format("fp32"), (200, 100), to_words(x, "fp32")),
            Tensor("b", A.get_format("fp32"), (5000,), to_words(y, "fp32")),
            Tensor("c", A.get_format("fp16"), (5000,), to_words(y.astype(np.float16), "fp16"))]


def test_rollup():
    res = A.analyze_tensors(make_tensors(), topk=4, huffman=True)
    recs, pooled, total = res["tensors"], res["pooled"], res["total"]
    assert [r["name"] for r in pooled] == ["[pooled fp32]", "[pooled fp16]"]
    assert pooled[0]["n_values"] == 25000 and pooled[0]["tensors"] == 2
    assert pooled[1]["n_values"] == 5000 and pooled[1]["tensors"] == 1
    w = (20000 * recs[0]["ideal_bits"] + 5000 * recs[1]["ideal_bits"]) / 25000
    assert pooled[0]["weighted_ideal_bits"] == pytest.approx(w)
    # pooling a single tensor changes nothing
    for k in ("sign_entropy", "exp_entropy", "man_entropy", "ideal_bits"):
        assert pooled[1][k] == pytest.approx(recs[2][k])
    # pooled histograms are the sums
    both, _ = A.analyze_tensor(np.concatenate([t.words for t in make_tensors()[:2]]), "fp32", topk=4)
    for k in ("sign_entropy", "exp_entropy", "man_entropy", "man_plugin_entropy", "man_distinct",
              "sign_exp_joint_entropy", "byte2_entropy", "exp_topk_mass", "n_zero"):
        assert pooled[0][k] == pytest.approx(both[k]), k
    assert total["tensors"] == 3 and total["n_values"] == 30000
    assert total["raw_bits_total"] == 25000 * 32 + 5000 * 16
    assert total["ideal_bits_total_per_tensor"] == pytest.approx(sum(r["n_values"] * r["ideal_bits"] for r in recs))
    assert total["ideal_ratio_per_tensor"] == pytest.approx(total["ideal_bits_total_per_tensor"] / total["raw_bits_total"])
    assert total["ideal_ratio_pooled"] == pytest.approx(
        (25000 * pooled[0]["ideal_bits"] + 5000 * pooled[1]["ideal_bits"]) / total["raw_bits_total"])


def test_analyze_tensors_as_format_only_touches_fp32():
    res = A.analyze_tensors(make_tensors(), as_format="bf16")
    assert [r["format"] for r in res["tensors"]] == ["bf16", "bf16", "fp16"]


def test_csv_json_and_table(tmp_path):
    res = A.analyze_tensors(make_tensors(), huffman=True)
    write_csv(res, tmp_path / "o.csv")
    write_json(res, tmp_path / "o.json")
    rows = list(csv.DictReader(open(tmp_path / "o.csv", newline="")))
    assert list(rows[0].keys()) == COLUMNS and len(rows) == 5
    assert rows[0]["name"] == "a" and rows[3]["name"] == "[pooled fp32]"
    assert float(rows[1]["exp_entropy"]) == pytest.approx(res["tensors"][1]["exp_entropy"], abs=1e-6)
    assert rows[2]["byte2_entropy"] == "" and rows[0]["tensors"] == "" and rows[3]["tensors"] == "2"
    assert set(COLUMNS) >= set(res["tensors"][0].keys())
    j = json.load(open(tmp_path / "o.json"))
    assert set(j) == {"tensors", "pooled", "total"} and len(j["tensors"]) == 3
    assert j["tensors"][0]["exp_entropy"] == res["tensors"][0]["exp_entropy"]
    text = text_table(res)
    assert "[pooled fp16]" in text and "3 tensors, 30,000 values" in text
    assert "... 2 more tensors" in text_table(res, limit=1)


# ------------------------------------------------------------- command line
@pytest.mark.slow
def test_cli_analyze_all_inputs(tmp_path, capsys):
    x = synthetic("gaussian", 6000).reshape(60, 100)
    np.save(tmp_path / "x.npy", x)
    np.savez(tmp_path / "m.npz", w=x, h=x.astype(np.float16), i=np.arange(3))
    x.tofile(tmp_path / "x.bin")
    write_safetensors(tmp_path / "m.safetensors", {"layer.weight": ("fp32", x), "layer.bias": ("fp32", x[0])})
    out = tmp_path / "out"
    rc = main(["analyze", str(tmp_path / "m.safetensors"), str(tmp_path / "x.npy"), str(tmp_path / "m.npz"),
               "--as", "bf16", "--huffman", "--topk", "4", "--csv", str(tmp_path / "o.csv"),
               "--json", str(tmp_path / "o.json"), "--plots", str(out)])
    text = capsys.readouterr().out
    assert rc == 0
    assert "m.safetensors:layer.weight" in text and "skipped m.npz:i" in text and "Huffman" in text
    rows = list(csv.DictReader(open(tmp_path / "o.csv", newline="")))
    assert [r["format"] for r in rows] == ["bf16", "bf16", "bf16", "bf16", "fp16", "bf16", "fp16"]
    for f in ("exponent_histogram.png", "layer_entropy.png", "bits_per_value.png"):
        assert (out / f).stat().st_size > 5000
    assert main(["analyze", str(tmp_path / "x.bin"), "--raw", "--format", "fp32"]) == 0
    assert "6,000" in capsys.readouterr().out


def test_cli_filters_and_errors(tmp_path, capsys):
    x = synthetic("laplace", 3000)
    np.savez(tmp_path / "m.npz", big=x, small=x[:10])
    assert main(["analyze", str(tmp_path / "m.npz"), "--min-size", "100"]) == 0
    text = capsys.readouterr().out
    assert "skipped small: fewer than 100 values" in text and "1 tensors" in text
    assert main(["analyze", str(tmp_path / "m.npz"), "--include", "^sm"]) == 0
    assert "10 values" in capsys.readouterr().out
    assert main(["analyze", str(tmp_path / "m.npz"), "--include", "nothing"]) == 1
    (tmp_path / "x.bin").write_bytes(bytes(8))
    assert main(["analyze", str(tmp_path / "x.bin")]) == 2            # needs --format
    assert main(["analyze", str(tmp_path / "missing.npy")]) == 2
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(b"\x00")
    assert main(["analyze", str(bad)]) == 2


def test_cli_convert(tmp_path, capsys):
    x = synthetic("gaussian", 500).reshape(5, 100)
    np.save(tmp_path / "x.npy", x)
    assert main(["convert", str(tmp_path / "x.npy"), str(tmp_path / "b.npy")]) == 0
    b = np.load(tmp_path / "b.npy")
    assert b.dtype == np.uint16 and b.shape == (5, 100)
    assert np.array_equal(b.ravel(), fp32_to_bf16(x.view(np.uint32).ravel()))
    np.save(tmp_path / "h.npy", x.astype(np.float16))
    assert main(["convert", str(tmp_path / "h.npy"), str(tmp_path / "c.npy")]) == 1


@pytest.mark.slow
def test_cli_demo(tmp_path, capsys):
    assert main(["demo", "--out", str(tmp_path), "--n", "20000"]) == 0
    assert "gaussian/bf16" in capsys.readouterr().out
    rows = list(csv.DictReader(open(tmp_path / "synthetic.csv", newline="")))
    assert len(rows) == 15                      # 4 distributions x 3 formats + 3 pooled rows
    assert main(["analyze", str(tmp_path / "synthetic_layers.safetensors"), "--as", "bf16"]) == 0
    assert "17 tensors" in capsys.readouterr().out


def test_synthetic_tensors_are_reproducible():
    for kind in ("gaussian", "laplace", "uniform", "relu"):
        a, b = synthetic(kind, 1000), synthetic(kind, 1000)
        assert a.dtype == np.float32 and np.array_equal(a, b)
    assert np.count_nonzero(synthetic("relu", 10000) == 0) > 4500
    with pytest.raises(ValueError):
        synthetic("cauchy", 10)


@pytest.mark.slow
def test_readme_demo_table_matches_the_tool():
    """The synthetic-tensor table in the README is what the tool prints now."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(r"<!-- DEMO-TABLE:BEGIN -->\n(.*?)<!-- DEMO-TABLE:END -->", text, re.S)
    assert m, "README.md has no DEMO-TABLE markers"
    rows = [l for l in m.group(1).splitlines() if l.startswith("| ") and "---" not in l][1:]
    res = A.analyze_tensors(demo_tensors(1 << 20), huffman=True)
    recs = {r["name"]: r for r in res["tensors"]}
    assert len(rows) == len(recs) == 12
    for line in rows:
        cells = [c.strip() for c in line.strip("|").split("|")]
        kind, fmt = cells[0].lower().split()[0], cells[1].lower()
        rec = recs[f"{ {'post-relu': 'relu'}.get(kind, kind) }/{fmt}".replace(" ", "")]
        got = [float(c.replace("%", "")) for c in cells[2:]]
        want = [rec["sign_entropy"], rec["exp_entropy"], rec["man_entropy"], rec["ideal_bits"],
                rec["raw_bits"], 100 * rec["ideal_ratio"], rec["exp_huffman_bits"]]
        # The README rounds to 1, 2 or 3 decimals, and a numpy release may
        # change a random stream slightly: allow 0.02 bits, 0.1 percent.
        for g, w, tol in zip(got, want, (0.02, 0.02, 0.02, 0.02, 0.0, 0.1, 0.02)):
            assert g == pytest.approx(w, abs=tol), line
