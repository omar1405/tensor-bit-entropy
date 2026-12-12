"""File readers. The safetensors files are built here byte by byte, so the
reader is not checked against the package's own writer alone."""
import json
import struct

import numpy as np
import pytest

from tbe import readers as R
from tbe.formats import fp32_to_bf16


def build_safetensors(path, header: dict, buffer: bytes, pad=0):
    raw = json.dumps(header).encode("utf-8") + b" " * pad
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + buffer)


@pytest.fixture
def arrays():
    rng = np.random.default_rng(1)
    f32 = rng.normal(0, 1, (3, 5)).astype("<f4")
    f16 = rng.normal(0, 1, (4, 2, 2)).astype("<f2")
    bf16 = fp32_to_bf16(rng.normal(0, 1, 7).astype("<f4").view("<u4"))
    i64 = np.arange(6, dtype="<i8")
    return f32, f16, bf16, i64


def test_safetensors_hand_built(tmp_path, arrays):
    f32, f16, bf16, i64 = arrays
    scalar = np.array(2.5, dtype="<f4")
    # Buffer order differs from header order, to check that offsets are used.
    parts = [("ints", i64.tobytes()), ("b", bf16.tobytes()), ("w", f32.tobytes()),
             ("s", scalar.tobytes()), ("h", f16.tobytes())]
    offs, pos = {}, 0
    for name, blob in parts:
        offs[name] = [pos, pos + len(blob)]
        pos += len(blob)
    header = {
        "__metadata__": {"format": "pt", "note": "hand built"},
        "h": {"dtype": "F16", "shape": [4, 2, 2], "data_offsets": offs["h"]},
        "w": {"dtype": "F32", "shape": [3, 5], "data_offsets": offs["w"]},
        "b": {"dtype": "BF16", "shape": [7], "data_offsets": offs["b"]},
        "ints": {"dtype": "I64", "shape": [6], "data_offsets": offs["ints"]},
        "s": {"dtype": "F32", "shape": [], "data_offsets": offs["s"]},
        "empty": {"dtype": "F32", "shape": [0, 4], "data_offsets": [0, 0]},
    }
    path = tmp_path / "m.safetensors"
    build_safetensors(path, header, b"".join(b for _, b in parts), pad=5)
    tensors, skipped = R.read_safetensors(path)
    got = {t.name: t for t in tensors}
    assert set(got) == {"h", "w", "b", "s", "empty"}
    assert skipped == [("ints", "unsupported dtype I64")]
    assert got["w"].fmt.name == "fp32" and got["w"].shape == (3, 5)
    assert np.array_equal(got["w"].words, f32.view("<u4").ravel())
    assert got["h"].fmt.name == "fp16" and got["h"].shape == (4, 2, 2)
    assert np.array_equal(got["h"].words, f16.view("<u2").ravel())
    assert got["b"].fmt.name == "bf16" and np.array_equal(got["b"].words, bf16)
    assert got["s"].shape == () and list(got["s"].words) == [0x40200000]
    assert got["empty"].words.size == 0 and got["empty"].shape == (0, 4)
    # tensors come back in buffer order
    assert [t.name for t in tensors if t.words.size] == ["b", "w", "s", "h"]
    assert R.read_file(path)[0][0].name == tensors[0].name


def test_safetensors_writer_round_trip(tmp_path, arrays):
    f32, f16, bf16, _ = arrays
    path = tmp_path / "rt.safetensors"
    R.write_safetensors(path, {"a": ("fp32", f32), "b": ("fp16", f16), "c": ("bf16", bf16)},
                        metadata={"k": "v"})
    blob = path.read_bytes()
    (n,) = struct.unpack("<Q", blob[:8])
    header = json.loads(blob[8:8 + n])
    assert header["__metadata__"] == {"k": "v"}
    assert header["a"] == {"dtype": "F32", "shape": [3, 5], "data_offsets": [0, 60]}
    assert header["c"]["dtype"] == "BF16" and (8 + n) % 8 == 0
    tensors, skipped = R.read_safetensors(path)
    assert skipped == [] and [t.name for t in tensors] == ["a", "b", "c"]
    assert np.array_equal(tensors[0].words.view("<f4").reshape(3, 5), f32)
    assert np.array_equal(tensors[1].words.view("<f2").reshape(4, 2, 2), f16)
    assert np.array_equal(tensors[2].words, bf16)


@pytest.mark.parametrize("case", ["short", "huge_len", "bad_json", "not_object", "past_end",
                                  "size_mismatch", "missing_key", "negative"])
def test_safetensors_malformed(tmp_path, case):
    path = tmp_path / "bad.safetensors"
    good = {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}
    if case == "short":
        path.write_bytes(b"\x01\x02\x03")
    elif case == "huge_len":
        path.write_bytes(struct.pack("<Q", 1 << 40) + b"{}")
    elif case == "bad_json":
        path.write_bytes(struct.pack("<Q", 4) + b"{no}" + bytes(8))
    elif case == "not_object":
        path.write_bytes(struct.pack("<Q", 2) + b"[]" + bytes(8))
    elif case == "past_end":
        build_safetensors(path, good, bytes(4))
    elif case == "size_mismatch":
        build_safetensors(path, {"w": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}}, bytes(8))
    elif case == "missing_key":
        build_safetensors(path, {"w": {"dtype": "F32", "shape": [2]}}, bytes(8))
    elif case == "negative":
        build_safetensors(path, {"w": {"dtype": "F32", "shape": [2], "data_offsets": [-8, 0]}}, bytes(8))
    with pytest.raises(ValueError):
        R.read_safetensors(path)


def test_npy(tmp_path):
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, (10, 3)).astype(np.float32)
    np.save(tmp_path / "x.npy", x)
    (t,), skipped = R.read_file(tmp_path / "x.npy")
    assert skipped == [] and t.fmt.name == "fp32" and t.shape == (10, 3) and t.name == "x.npy"
    assert np.array_equal(t.words, x.view(np.uint32).ravel())

    np.save(tmp_path / "h.npy", x.astype(np.float16))
    (t,), _ = R.read_file(tmp_path / "h.npy")
    assert t.fmt.name == "fp16"

    u = fp32_to_bf16(x.view(np.uint32))
    np.save(tmp_path / "u.npy", u)
    (t,), _ = R.read_file(tmp_path / "u.npy")
    assert t.fmt.name == "bf16" and np.array_equal(t.words, u.ravel())
    (t,), _ = R.read_file(tmp_path / "u.npy", fmt="fp16")       # override
    assert t.fmt.name == "fp16"

    np.save(tmp_path / "d.npy", x.astype(np.float64))
    tensors, skipped = R.read_file(tmp_path / "d.npy")
    assert tensors == [] and skipped == [("d.npy", "unsupported dtype float64")]
    tensors, skipped = R.read_file(tmp_path / "h.npy", fmt="bf16")
    assert tensors == [] and "FP16" in skipped[0][1]


def test_npz(tmp_path):
    rng = np.random.default_rng(3)
    a = rng.normal(0, 1, 100).astype(np.float32)
    b = rng.normal(0, 1, (5, 5)).astype(np.float16)
    c = np.arange(4, dtype=np.int64)
    np.savez(tmp_path / "m.npz", a=a, b=b, c=c)
    tensors, skipped = R.read_file(tmp_path / "m.npz")
    assert [(t.name, t.fmt.name, t.shape) for t in tensors] == [("a", "fp32", (100,)), ("b", "fp16", (5, 5))]
    assert skipped == [("c", "unsupported dtype int64")]
    assert np.array_equal(tensors[1].words, b.view(np.uint16).ravel())


def test_raw(tmp_path):
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1, 64).astype("<f4")
    p = tmp_path / "x.bin"
    x.tofile(p)
    (t,), _ = R.read_file(p, fmt="fp32")
    assert t.shape == (64,) and np.array_equal(t.words, x.view("<u4"))
    (t,), _ = R.read_file(p, fmt="bf16", raw=True)
    assert t.shape == (128,) and np.array_equal(t.words, x.view("<u2"))
    with pytest.raises(ValueError):
        R.read_file(p)                                # unknown suffix, no format
    with pytest.raises(ValueError):
        R.read_file(tmp_path / "x.bin", raw=True)     # raw without a format
    odd = tmp_path / "odd.bin"
    odd.write_bytes(bytes(7))
    with pytest.raises(ValueError):
        R.read_raw(odd, "fp32")
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    (t,), _ = R.read_raw(empty, "fp16")
    assert t.words.size == 0
