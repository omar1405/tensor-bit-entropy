"""Tensor file readers: .npy, .npz, raw binary and .safetensors.

Every reader returns a list of Tensor objects holding raw little-endian words
and a list of (name, reason) for the entries it skipped. Large files are
memory-mapped, so a tensor is only read when it is analyzed.

The safetensors parser follows the published file layout and uses no external
library: an 8-byte little-endian unsigned header length N, N bytes of JSON,
then one byte buffer. Each JSON entry gives a dtype, a shape and the
[begin, end) byte offsets of the tensor in the buffer.
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass

import numpy as np

from .formats import BF16, FP16, FP32, FloatFormat, default_format, get_format

SAFETENSORS_FORMATS = {"F32": FP32, "F16": FP16, "BF16": BF16}
SAFETENSORS_NAMES = {v.name: k for k, v in SAFETENSORS_FORMATS.items()}
MAX_HEADER_BYTES = 100 * 1000 * 1000


@dataclass
class Tensor:
    name: str
    fmt: FloatFormat
    shape: tuple
    words: np.ndarray       # flat array of raw words, possibly memory-mapped


def _from_array(name, arr, fmt):
    """Tensor for a numpy array, or a (name, reason) pair when it is skipped."""
    f = get_format(fmt) if fmt is not None else default_format(arr.dtype)
    if f is None or arr.dtype.itemsize * 8 != f.width or arr.dtype.kind not in "fui":
        return None, (name, f"unsupported dtype {arr.dtype}")
    if arr.dtype.kind == "f" and f is BF16:
        return None, (name, "float16 data is FP16, not BF16")
    little = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
    words = np.ascontiguousarray(little).reshape(-1).view(f.word_dtype)
    return Tensor(name, f, tuple(arr.shape), words), None


def read_npy(path, fmt=None):
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    t, skip = _from_array(os.path.basename(str(path)), arr, fmt)
    return ([t] if t else []), ([skip] if skip else [])


def read_npz(path, fmt=None):
    tensors, skipped = [], []
    with np.load(path, allow_pickle=False) as z:
        for name in z.files:
            t, skip = _from_array(name, z[name], fmt)
            if t:
                tensors.append(t)
            else:
                skipped.append(skip)
    return tensors, skipped


def read_raw(path, fmt):
    """Headerless little-endian file of FP32, FP16 or BF16 words."""
    f = get_format(fmt)
    size = os.path.getsize(path)
    nbytes = f.width // 8
    if size % nbytes:
        raise ValueError(f"{path}: size {size} is not a multiple of {nbytes} bytes")
    if size == 0:
        words = np.zeros(0, f.word_dtype)
    else:
        words = np.memmap(path, dtype=f.word_dtype, mode="r")
    return [Tensor(os.path.basename(str(path)), f, (size // nbytes,), words)], []


def read_safetensors_header(path):
    """Return (header dict, offset of the byte buffer, size of the byte buffer)."""
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        head = fh.read(8)
        if len(head) != 8:
            raise ValueError(f"{path}: too short to be a safetensors file")
        (n,) = struct.unpack("<Q", head)
        if n > MAX_HEADER_BYTES or 8 + n > size:
            raise ValueError(f"{path}: invalid safetensors header length {n}")
        raw = fh.read(n)
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: safetensors header is not valid JSON") from exc
    if not isinstance(header, dict):
        raise ValueError(f"{path}: safetensors header is not a JSON object")
    return header, 8 + n, size - 8 - n


def read_safetensors(path):
    header, base, buf_size = read_safetensors_header(path)
    entries = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        try:
            dtype = info["dtype"]
            shape = tuple(int(d) for d in info["shape"])
            begin, end = (int(x) for x in info["data_offsets"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"{path}: malformed entry for tensor {name!r}") from None
        if not 0 <= begin <= end <= buf_size or any(d < 0 for d in shape):
            raise ValueError(f"{path}: tensor {name!r} offsets [{begin}, {end}) are outside the file")
        entries.append((begin, name, dtype, shape, end))
    tensors, skipped = [], []
    for begin, name, dtype, shape, end in sorted(entries):
        fmt = SAFETENSORS_FORMATS.get(dtype)
        if fmt is None:
            skipped.append((name, f"unsupported dtype {dtype}"))
            continue
        count = int(np.prod(shape, dtype=np.int64)) if shape else 1
        if count * (fmt.width // 8) != end - begin:
            raise ValueError(f"{path}: tensor {name!r} has {end - begin} bytes, "
                             f"shape {list(shape)} needs {count * (fmt.width // 8)}")
        if count == 0:
            words = np.zeros(0, fmt.word_dtype)
        else:
            words = np.memmap(path, dtype=fmt.word_dtype, mode="r", offset=base + begin, shape=(count,))
        tensors.append(Tensor(name, fmt, shape, words))
    return tensors, skipped


def write_safetensors(path, tensors, metadata=None) -> None:
    """Write a safetensors file. `tensors` maps a name to (format, array):
    float32, float16 or raw-word arrays, as accepted by formats.to_words.
    Used by the demo and the tests, so that no external library is needed."""
    from .formats import to_words

    header, blobs, pos = {}, [], 0
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    for name, (fmt, arr) in tensors.items():
        f = get_format(fmt)
        data = to_words(np.asarray(arr), f).tobytes()
        header[name] = {"dtype": SAFETENSORS_NAMES[f.name], "shape": list(np.asarray(arr).shape),
                        "data_offsets": [pos, pos + len(data)]}
        blobs.append(data)
        pos += len(data)
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)            # pad so that the buffer starts 8-byte aligned
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
        for b in blobs:
            fh.write(b)


def read_file(path, fmt=None, raw=False):
    """Read any supported file. `fmt` overrides the format implied by the dtype
    for .npy/.npz and is required for raw files (raw=True or an unknown suffix)."""
    p = str(path)
    low = p.lower()
    if raw:
        if fmt is None:
            raise ValueError("raw files need a format (fp32, fp16 or bf16)")
        return read_raw(p, fmt)
    if low.endswith(".safetensors"):
        return read_safetensors(p)
    if low.endswith(".npz"):
        return read_npz(p, fmt)
    if low.endswith(".npy"):
        return read_npy(p, fmt)
    if fmt is None:
        raise ValueError(f"{p}: unknown file type; pass --raw with a format to read it as raw binary")
    return read_raw(p, fmt)
