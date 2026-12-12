"""Command line: python -m tbe {analyze,demo,convert} ..."""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

import numpy as np

from . import __version__
from .analyze import analyze_tensors
from .formats import FORMATS, fp32_to_bf16, to_words
from .readers import Tensor, read_file, write_safetensors
from .report import text_table, write_csv, write_json
from .synth import LABELS, demo_layers, synthetic


def make_plots(result, outdir, title=None) -> list:
    from . import plots

    out = pathlib.Path(outdir)
    files = []
    pooled = result["pooled"]
    pools = {}
    for rec, h in zip(result["tensors"], result["histograms"]):
        pools.setdefault(rec["format"], np.zeros_like(h.exp))
        pools[rec["format"]] = pools[rec["format"]] + h.exp
    panels = [(f"{r['name'][1:-1]}: {r['n_values']:,} values", pools[r["format"]], r["exp_entropy"])
              for r in pooled]
    if panels:
        plots.plot_exponent_histogram(panels, out / "exponent_histogram.png", title=title)
        files.append(out / "exponent_histogram.png")
    if result["tensors"]:
        plots.plot_layer_entropy(result["tensors"], out / "layer_entropy.png")
        files.append(out / "layer_entropy.png")
        recs = result["tensors"] if len(result["tensors"]) <= 24 else pooled
        plots.plot_bits_stack(recs, out / "bits_per_value.png")
        files.append(out / "bits_per_value.png")
    return files


def cmd_analyze(a) -> int:
    tensors, skipped = [], []
    for path in a.files:
        t, s = read_file(path, fmt=a.format, raw=a.raw)
        prefix = f"{pathlib.Path(path).name}:" if len(a.files) > 1 else ""
        for x in t:
            x.name = prefix + x.name
        tensors += t
        skipped += [(prefix + n, why) for n, why in s]
    if a.include:
        pat = re.compile(a.include)
        tensors = [t for t in tensors if pat.search(t.name)]
    small = [t for t in tensors if t.words.size < a.min_size]
    tensors = [t for t in tensors if t.words.size >= a.min_size]
    skipped += [(t.name, f"fewer than {a.min_size} values") for t in small]
    if not tensors:
        print("no tensors to analyze", file=sys.stderr)
        for n, why in skipped:
            print(f"  skipped {n}: {why}", file=sys.stderr)
        return 1
    result = analyze_tensors(tensors, topk=a.topk, huffman=a.huffman, as_format=getattr(a, "as"))
    print(text_table(result, limit=None if a.all else 60))
    if a.huffman:
        for r in result["pooled"]:
            print(f"{r['name']} exponent: Huffman {r['exp_huffman_bits']:.4f} bits, "
                  f"entropy {r['exp_entropy']:.4f} bits, overhead {r['exp_huffman_overhead']:.4f}")
    for n, why in skipped:
        print(f"skipped {n}: {why}")
    if a.csv:
        write_csv(result, a.csv)
        print(f"wrote {a.csv}")
    if a.json:
        write_json(result, a.json)
        print(f"wrote {a.json}")
    if a.plots:
        for f in make_plots(result, a.plots):
            print(f"wrote {f}")
    return 0


def demo_tensors(n) -> list:
    """The four synthetic distributions, each as FP32, FP16 and BF16 words."""
    out = []
    for kind in LABELS:
        x = synthetic(kind, n)
        w32 = to_words(x, "fp32")
        with np.errstate(over="ignore"):
            w16 = to_words(x.astype(np.float16), "fp16")
        out.append(Tensor(f"{kind}/fp32", FORMATS["fp32"], x.shape, w32))
        out.append(Tensor(f"{kind}/fp16", FORMATS["fp16"], x.shape, w16))
        out.append(Tensor(f"{kind}/bf16", FORMATS["bf16"], x.shape, fp32_to_bf16(w32)))
    return out


def cmd_demo(a) -> int:
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    result = analyze_tensors(demo_tensors(a.n), topk=a.topk, huffman=True)
    print(text_table(result))
    write_csv(result, out / "synthetic.csv")
    write_json(result, out / "synthetic.json")
    layers = demo_layers()
    path = out / "synthetic_layers.safetensors"
    write_safetensors(path, {k: ("fp32", v) for k, v in layers.items()},
                      metadata={"note": "synthetic tensors, fixed seed"})
    print(f"\nwrote {out / 'synthetic.csv'}, {out / 'synthetic.json'} and {path}")
    print(f"next: python -m tbe analyze {path.as_posix()} --as bf16 --huffman --plots {out.as_posix()}")
    return 0


def cmd_convert(a) -> int:
    tensors, skipped = read_file(a.input)
    if len(tensors) != 1 or tensors[0].fmt.name != "fp32":
        print("convert needs one float32 .npy file", file=sys.stderr)
        return 1
    t = tensors[0]
    np.save(a.output, fp32_to_bf16(t.words).reshape(t.shape))
    print(f"wrote {a.output}: {t.words.size:,} BF16 words as uint16")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tbe", description=__doc__)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    an = sub.add_parser("analyze", help="per-field entropy of the tensors in one or more files")
    an.add_argument("files", nargs="+", help=".safetensors, .npy, .npz or raw binary files")
    an.add_argument("--format", choices=sorted(FORMATS),
                    help="word format of raw files, or an override for .npy/.npz "
                         "(default: float32 and uint32 are fp32, float16 is fp16, uint16 is bf16)")
    an.add_argument("--raw", action="store_true", help="read the files as headerless little-endian words")
    an.add_argument("--as", choices=["bf16", "fp16"], dest="as",
                    help="convert FP32 tensors to this format first (round-to-nearest-even)")
    an.add_argument("--topk", type=int, default=8, help="k of the top-k symbol mass (default 8)")
    an.add_argument("--huffman", action="store_true",
                    help="also build a Huffman code on each exponent histogram")
    an.add_argument("--include", metavar="REGEX", help="only tensors whose name matches")
    an.add_argument("--min-size", type=int, default=1, help="skip tensors with fewer values (default 1)")
    an.add_argument("--all", action="store_true", help="print every tensor (default: the first 60)")
    an.add_argument("--csv", help="write per-tensor and pooled rows to this CSV file")
    an.add_argument("--json", help="write tensors, pooled rows and totals to this JSON file")
    an.add_argument("--plots", metavar="DIR", help="write PNG plots to this folder (needs matplotlib)")
    an.set_defaults(fn=cmd_analyze)

    de = sub.add_parser("demo", help="analyze the built-in synthetic tensors")
    de.add_argument("--out", default="build/demo", help="output folder (default build/demo)")
    de.add_argument("--n", type=int, default=1 << 20, help="values per tensor (default 1048576)")
    de.add_argument("--topk", type=int, default=8)
    de.set_defaults(fn=cmd_demo)

    co = sub.add_parser("convert", help="convert a float32 .npy file to BF16 words (uint16 .npy)")
    co.add_argument("input")
    co.add_argument("output")
    co.set_defaults(fn=cmd_convert)

    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
