#!/usr/bin/env python3
"""Generate the figures in docs/img/ and the demo table in README.md.

    python scripts/make_figures.py            # everything
    python scripts/make_figures.py --no-rtl   # skip the two figures that run the RTL
    python scripts/make_figures.py --check    # exit 1 if the README demo table is out of date

The software figures use the synthetic tensors of tbe.synth (fixed seeds).
The RTL figures run the testbenches with Icarus Verilog and plot what the
RTL wrote: nothing in them comes from the Python model except the reference
dots in rtl_vs_numpy.png.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "model"))

from tbe import plots as P  # noqa: E402
from tbe.__main__ import demo_tensors  # noqa: E402
from tbe.analyze import analyze_tensors  # noqa: E402
from tbe.entropy import shannon_entropy  # noqa: E402
from tbe.formats import FORMATS, fp32_to_bf16, to_words  # noqa: E402
from tbe.readers import Tensor  # noqa: E402
from tbe.synth import LABELS, demo_layers, synthetic  # noqa: E402

IMG = ROOT / "docs" / "img"
BUILD = ROOT / "build"
BEGIN, END = "<!-- DEMO-TABLE:BEGIN -->", "<!-- DEMO-TABLE:END -->"
SHORT = {"gaussian": "Gaussian", "laplace": "Laplace", "uniform": "Uniform", "relu": "Post-ReLU"}


# ------------------------------------------------------------ software figures
def demo_result():
    return analyze_tensors(demo_tensors(1 << 20), huffman=True)


def demo_table(result) -> str:
    rows = ["| Distribution | Format | Sign | Exponent | Mantissa | Ideal bits | Raw bits | Ideal / raw | Exponent, Huffman |",
            "|---|---|--:|--:|--:|--:|--:|--:|--:|"]
    for r in result["tensors"]:
        kind, fmt = r["name"].split("/")
        rows.append(f"| {SHORT[kind]} | {fmt.upper()} | {r['sign_entropy']:.3f} | {r['exp_entropy']:.3f} "
                    f"| {r['man_entropy']:.3f} | {r['ideal_bits']:.2f} | {r['raw_bits']} "
                    f"| {100 * r['ideal_ratio']:.1f} % | {r['exp_huffman_bits']:.3f} |")
    return "\n".join(rows)


def update_readme(result, check=False) -> bool:
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text:
        sys.exit("README.md has no DEMO-TABLE markers")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    new = f"{head}{BEGIN}\n{demo_table(result)}\n{END}{tail}"
    if check:
        return new == text
    readme.write_text(new, encoding="utf-8", newline="\n")
    return True


def fig_bits_per_value(result):
    """Main figure: ideal bits per value by field, 4 distributions x 3 formats."""
    plt = P._plt()
    recs = {r["name"]: r for r in result["tensors"]}
    fig, ax = plt.subplots(figsize=(10.4, 4.6))
    xs, labels, centres = [], [], []
    x = 0.0
    for kind in LABELS:
        start = x
        for fmt in ("fp32", "fp16", "bf16"):
            r = recs[f"{kind}/{fmt}"]
            bottom = 0.0
            for key in ("man", "exp", "sign"):
                v = r[f"{key}_entropy"]
                ax.bar(x, v, bottom=bottom, width=0.72, color=P.FIELD_COLORS[key],
                       edgecolor="white", linewidth=0.6)
                bottom += v
            ax.bar(x, r["raw_bits"], width=0.72, fill=False, edgecolor=P.INK2, linewidth=0.9, linestyle="--")
            ax.text(x, r["raw_bits"] + 0.5, f"{bottom:.1f}", ha="center", va="bottom", fontsize=8.5, color=P.INK)
            xs.append(x)
            labels.append(fmt.upper())
            x += 1.0
        centres.append((start + x - 1) / 2)
        x += 0.7
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.5, color=P.INK)
    for c, kind in zip(centres, LABELS):
        ax.text(c, -4.6, LABELS[kind], ha="center", va="top", fontsize=9.5, color=P.INK)
    ax.set_ylim(0, 38.5)
    ax.set_xlim(-0.8, xs[-1] + 0.8)
    ax.set_ylabel("bits per value")
    ax.set_title("Entropy of each bit field against the stored width (1,048,576 values per tensor)",
                 loc="left", fontsize=11, color=P.INK)
    from matplotlib.patches import Patch
    handles = [Patch(color=P.FIELD_COLORS[k], label=P.FIELD_LABELS[k] + " entropy") for k in ("sign", "exp", "man")]
    handles.append(Patch(fill=False, edgecolor=P.INK2, linestyle="--", label="stored width"))
    ax.legend(handles=handles, frameon=False, fontsize=8.5, ncol=4, loc="upper right", labelcolor=P.INK2)
    P.style(ax)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.92, bottom=0.17)
    P.save(fig, IMG / "bits_per_value.png")


def fig_exponent_histogram(result):
    hists = {r["name"]: h for r, h in zip(result["tensors"], result["histograms"])}
    recs = {r["name"]: r for r in result["tensors"]}
    panels = [(f"{SHORT[k]}, as BF16", hists[f"{k}/bf16"].exp, recs[f"{k}/bf16"]["exp_entropy"]) for k in LABELS]
    P.plot_exponent_histogram(panels, IMG / "exponent_histogram.png")


def fig_layer_entropy():
    layers = demo_layers()
    tensors = [Tensor(k, FORMATS["fp32"], v.shape, to_words(v, "fp32")) for k, v in layers.items()]
    res = analyze_tensors(tensors, as_format="bf16")
    P.plot_layer_entropy(res["tensors"], IMG / "layer_entropy.png",
                         title="Exponent entropy per tensor, synthetic layers as BF16")


# ---------------------------------------------------------- architecture diagram
def fig_architecture():
    plt = P._plt()
    from matplotlib.patches import FancyBboxPatch, Polygon

    fig, ax = plt.subplots(figsize=(12, 8.2))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 82)
    ax.axis("off")
    tint = {P.BLUE: "#e6f0fc", P.ORANGE: "#fdebe1", P.GREEN: "#dff6f0", P.YELLOW: "#fdf3d9",
            P.PURPLE: "#f0e9fb", P.INK2: "#f4f4f4"}

    def box(x0, y0, x1, y1, text, color, fs=9, sub=None, weight="normal"):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.8",
                                    facecolor=tint[color], edgecolor=color, linewidth=1.3))
        cy = (y0 + y1) / 2
        if sub:
            ax.text((x0 + x1) / 2, cy + 1.7, text, ha="center", va="center", fontsize=fs, color=P.INK, weight=weight)
            ax.text((x0 + x1) / 2, cy - 1.9, sub, ha="center", va="center", fontsize=7.6, color=P.INK2,
                    linespacing=1.25)
        else:
            ax.text((x0 + x1) / 2, cy, text, ha="center", va="center", fontsize=fs, color=P.INK, weight=weight,
                    linespacing=1.25)

    def reg(x, y0, y1, name):
        ax.add_patch(FancyBboxPatch((x, y0), 3.2, y1 - y0, boxstyle="square,pad=0", facecolor=tint[P.BLUE],
                                    edgecolor=P.BLUE, linewidth=1.3))
        ax.add_patch(Polygon([[x + 0.6, y0], [x + 1.6, y0 + 1.5], [x + 2.6, y0]], closed=False, fill=False,
                             edgecolor=P.BLUE, linewidth=1.0))
        ax.text(x + 1.6, (y0 + y1) / 2 + 0.4, name, ha="center", va="center", fontsize=8.5, color=P.INK)

    def wire(points, color=P.INK, arrow=True, ls="-", lw=1.2):
        xs, ys = zip(*points)
        if arrow and len(points) >= 2:
            ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls, solid_capstyle="round")
            ax.annotate("", xy=points[-1], xytext=points[-2],
                        arrowprops=dict(arrowstyle="-|>", color=color, linewidth=lw, linestyle=ls,
                                        shrinkA=0, shrinkB=0, mutation_scale=11))
        else:
            ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_capstyle="round")

    def dot(x, y):
        ax.plot([x], [y], marker="o", markersize=3.6, color=P.INK)

    def label(x, y, text, ha="center", va="center", fs=7.8, color=P.INK2, **kw):
        ax.text(x, y, text, ha=ha, va=va, fontsize=fs, color=color, linespacing=1.25, **kw)

    # ------------------------------------------------ top: fp_field_histogram
    label(1, 80.3, "fp_field_histogram", ha="left", fs=10.5, color=P.INK, weight="bold")
    label(1, 71.5, "words\ns_tdata", ha="left", fs=8.5, color=P.INK)
    wire([(9.5, 71.5), (16, 71.5)])
    box(16, 66.5, 40, 76.5, "field_split", P.GREEN, sub="FP32, FP16 or BF16 word\nskid + output register", fs=10)
    for y, name in ((74.6, "sign, 1 bit"), (71.5, "exponent, 8 or 5 bits"), (68.4, "mantissa, 23, 10 or 7 bits")):
        wire([(40, y), (62, y)])
        label(51, y + 1.0, name, fs=7.4)
    box(62, 66.5, 76, 76.5, "FIELD\nselect", P.GREEN, fs=9.5)
    wire([(76, 71.5), (86, 71.5)])
    label(81, 73.0, "symbols", fs=7.4)
    box(86, 66.5, 106, 76.5, "stream_histogram", P.ORANGE, sub="detail below", fs=10)
    wire([(106, 71.5), (111, 71.5)])
    label(111.6, 71.5, "counts\nm_tdata", ha="left", fs=8.5, color=P.INK)
    ax.plot([1, 119], [63.2, 63.2], color=P.GRID, linewidth=1.0)

    # ------------------------------------------------ bottom: stream_histogram
    label(1, 60.6, "stream_histogram", ha="left", fs=10.5, color=P.INK, weight="bold")
    for x, name in ((25.6, "stage 1"), (47, "stage 2"), (74, "stage 3"), (93.6, "stage 4"), (106.6, "stage 5")):
        label(x, 46.6, name, fs=7.8)

    # address path
    label(1, 36, "symbols\ns_tdata", ha="left", fs=8.5, color=P.INK)
    wire([(9.5, 36), (13, 36)])
    ax.add_patch(Polygon([[13, 31], [13, 41], [18, 38.5], [18, 33.5]], closed=True, facecolor=tint[P.GREEN],
                         edgecolor=P.GREEN, linewidth=1.3))
    box(6, 19.5, 22, 25.5, "sweep counter", P.PURPLE, fs=8.5)
    wire([(15.5, 25.5), (15.5, 32.3)])
    wire([(18, 36), (24, 36)])
    reg(24, 30, 42, "a1")
    wire([(27.2, 36), (36, 36)])
    label(31.6, 37.3, "read\naddress", va="bottom", fs=7.2)

    # RAM
    box(36, 28, 58, 44, "counter RAM", P.ORANGE, fs=10, sub="2^SYM_W x CNT_W bits\nregistered address\nand output")
    wire([(58, 36), (66, 36)])
    label(59.2, 34.6, "count", ha="left", va="top", fs=7.2)

    # stage 3: forwarding mux and incrementer
    ax.add_patch(Polygon([[66, 30], [66, 42], [72, 39], [72, 33]], closed=True, facecolor=tint[P.GREEN],
                         edgecolor=P.GREEN, linewidth=1.3))
    label(69, 36, "3:1", fs=8, color=P.INK)
    wire([(72, 36), (77, 36)])
    box(77, 31.5, 88, 40.5, "+ 1", P.GREEN, fs=10, sub="saturating")
    wire([(88, 36), (92, 36)])
    reg(92, 30, 42, "d4")
    wire([(95.2, 36), (105, 36)])
    reg(105, 30, 42, "d5")

    # d4: forward (1 or 2 clocks ahead) and write-back, one net
    dot(99, 36)
    wire([(99, 36), (99, 24), (70.5, 24), (70.5, 32.25)])
    label(84.5, 25.2, "forward: same symbol 1 or 2 clocks ahead", va="bottom", fs=7.4)
    dot(99, 24)
    wire([(99, 24), (99, 4.5), (47, 4.5), (47, 28)])
    label(73, 5.7, "write: address a4, count d4", va="bottom", fs=7.4)

    # d5: forward (3 clocks ahead)
    wire([(108.2, 36), (112, 36), (112, 51), (69, 51), (69, 40.5)])
    label(90.5, 52.2, "forward: same symbol 3 clocks ahead", va="bottom", fs=7.4)

    # address compare -> mux select
    box(52, 10, 86, 18.5, "address compare (in stage 1, registered)", P.PURPLE, fs=8.3,
        sub="a1 = a2, a3 or a4 selects the newest count")
    wire([(67.5, 18.5), (67.5, 30.75)], color=P.PURPLE, ls=(0, (4, 2)))

    # readout
    dot(62, 36)
    wire([(62, 36), (62, 57), (74, 57)])
    box(74, 53.6, 92, 60.4, "output skid buffer", P.YELLOW, fs=8.5)
    wire([(92, 57), (99, 57)])
    label(99.6, 57, "m_tdata, m_tuser,\nm_tlast", ha="left", fs=8.5, color=P.INK)
    label(61.2, 47.5, "readout", ha="right", fs=7.4)

    # control
    box(4, 4.5, 40, 13.5, "frame control", P.PURPLE, fs=9,
        sub="clear sweep, accumulate,\ndrain (3 clocks), readout sweep")
    wire([(14, 13.5), (14, 19.5)], color=P.PURPLE, ls=(0, (4, 2)))

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    IMG.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG / "architecture.svg")
    P.save(fig, IMG / "architecture.png")


# ------------------------------------------------------------------ RTL figures
def fig_rmw_waveform():
    """Waveform-style plot of the RTL trace for a short adversarial stream."""
    import run_tests as R

    plt = P._plt()
    syms = [5, 5, 5, 9, 5, 9, 9, 2, 5, 5, 2, 7, 7, 7, 7]
    gaps = [0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 0, 0, 0]
    trace = BUILD / "fig_rmw.trace.txt"
    res = R.Result()
    ok = R.run_hist(res, "fig_rmw", 4, 3, [np.array(syms)], gaps=np.array(gaps), seed=1, trace=trace)
    if not ok:
        sys.exit("the RTL run for the waveform figure failed")
    rows = np.loadtxt(trace, dtype=np.int64)
    cyc, fire, sdat, we, a4, d4, hit1, fwd = (rows[:, i] for i in (0, 2, 3, 5, 6, 7, 8, 9))
    t0 = int(cyc[np.flatnonzero(fire)[0]])
    sel = (cyc >= t0 - 1) & (cyc <= t0 + len(syms) + sum(gaps) + 5)
    cyc, fire, sdat, we, a4, d4, hit1, fwd = (v[sel] for v in (cyc, fire, sdat, we, a4, d4, hit1, fwd))
    x = cyc - t0
    # the forwarding flags of a write are those of the clock before it (stage 3)
    src = np.where(np.roll(hit1, 1) == 1, 2, np.where(np.roll(fwd, 1) == 1, 1, 0))

    fig, ax = plt.subplots(figsize=(11.4, 3.9))
    names = ["symbol accepted\n(s_tdata)", "count taken from", "RAM write address\n(a4)", "RAM write count\n(d4)"]
    ys = [3, 2, 1, 0]
    src_txt = ["RAM", "fwd", "d4"]
    src_col = [P.BLUE, P.YELLOW, P.ORANGE]
    sym_col = {5: P.BLUE, 9: P.GREEN, 2: P.PURPLE, 7: P.ORANGE}

    def cell(xx, yy, text, face, edge, color=P.INK):
        ax.add_patch(plt.Rectangle((xx - 0.46, yy - 0.34), 0.92, 0.68, facecolor=face, edgecolor=edge, linewidth=1.0))
        ax.text(xx, yy, text, ha="center", va="center", fontsize=8.5, color=color)

    for i in range(len(x)):
        if fire[i]:
            c = sym_col[int(sdat[i])]
            cell(x[i], ys[0], str(int(sdat[i])), c + "30", c)
        if we[i]:
            c = sym_col[int(a4[i])]
            s = int(src[i])
            cell(x[i], ys[1], src_txt[s], src_col[s] + "38", src_col[s])
            cell(x[i], ys[2], str(int(a4[i])), c + "30", c)
            sat = int(d4[i]) == 7
            cell(x[i], ys[3], str(int(d4[i])), c + "30", c)
            if sat:
                ax.text(x[i], ys[3] - 0.55, "sat", ha="center", va="top", fontsize=7.5, color=P.INK2)
    for yy in ys:
        ax.plot([x.min() - 0.6, x.max() + 0.6], [yy - 0.34, yy - 0.34], color=P.GRID, linewidth=0.8, zorder=0)
    ax.annotate("", xy=(4, 2.55), xytext=(0, 2.55),
                arrowprops=dict(arrowstyle="<->", color=P.INK2, linewidth=0.9, shrinkA=0, shrinkB=0))
    ax.text(2, 2.6, "4 clocks from accept to write", ha="center", va="bottom", fontsize=7.6, color=P.INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels(names, fontsize=8.5, color=P.INK)
    ax.set_xticks(np.arange(x.min(), x.max() + 1))
    ax.set_xlim(x.min() - 0.7, x.max() + 0.7)
    ax.set_ylim(-0.95, 3.6)
    ax.set_xlabel("clock (0 = first symbol accepted)")
    ax.set_title("RTL trace: equal symbols 1, 2 and 3 clocks apart take the count from the forwarding path "
                 "(SYM_W = 4, CNT_W = 3)", loc="left", fontsize=10, color=P.INK)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(P.GRID)
    ax.tick_params(length=0)
    fig.tight_layout()
    P.save(fig, IMG / "rmw_waveform.png")


def fig_rtl_vs_numpy():
    """Exponent histograms read out of the RTL against numpy.bincount."""
    import hist_model as M
    import run_tests as R

    plt = P._plt()
    n = 1 << 16
    frames = [fp32_to_bf16(to_words(synthetic(k, n), "fp32")).astype(np.uint64) for k in LABELS]
    words = np.concatenate(frames)
    last = np.zeros(words.size, dtype=np.int64)
    last[np.arange(1, len(frames) + 1) * n - 1] = 1
    fin, fout = BUILD / "fig_top.in.hex", BUILD / "fig_top.out.hex"
    R.write_vectors(fin, words, last, np.zeros(words.size, dtype=np.int64), 16)
    out = R.simulate("tb_fp_field_histogram", R.TOP_FILES,
                     {"FORMAT": 2, "FIELD": 1, "CNT_W": 32, "N_SYM": words.size, "N_FRAMES": len(frames),
                      "IN_FILE": fin.as_posix(), "OUT_FILE": fout.as_posix()}, "fig_top")
    got = R.read_hist_out(fout, 256)
    if "PASS" not in out or got is None:
        sys.exit("the RTL run for the histogram figure failed\n" + out[-800:])
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.3), sharey=True)
    for ax, kind, f, rtl in zip(axes, LABELS, frames, got):
        ref = np.bincount(M.field_symbols(f, "bf16", 1), minlength=256)
        same = bool(np.array_equal(rtl, ref))
        nz = np.flatnonzero(rtl)
        ax.bar(nz, rtl[nz], width=1.0, color=P.ORANGE, label="RTL readout")
        rz = np.flatnonzero(ref)
        ax.plot(rz, ref[rz], linestyle="none", marker="o", markersize=2.6, color=P.INK, label="numpy.bincount")
        ax.set_yscale("log")
        lo, hi = nz.min(), nz.max()
        ax.set_xlim(max(lo - 6, -2), min(hi + 6, 257))
        ax.set_title(SHORT[kind], loc="left", fontsize=10, color=P.INK)
        ax.set_title(f"H = {shannon_entropy(rtl):.2f} bits, " + ("all 256 bins equal" if same else "MISMATCH"),
                     loc="right", fontsize=8, color=P.INK2)
        ax.set_xlabel("BF16 exponent field value")
        P.style(ax)
    axes[0].set_ylabel("count (65,536 words per frame)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", labelcolor=P.INK2)
    fig.tight_layout()
    P.save(fig, IMG / "rtl_vs_numpy.png")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-rtl", action="store_true", help="skip the figures that need iverilog")
    ap.add_argument("--check", action="store_true", help="only check the README demo table")
    a = ap.parse_args()
    result = demo_result()
    if a.check:
        if not update_readme(result, check=True):
            sys.exit("README.md demo table is out of date: run python scripts/make_figures.py")
        return 0
    IMG.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(exist_ok=True)
    update_readme(result)
    fig_bits_per_value(result)
    fig_exponent_histogram(result)
    fig_layer_entropy()
    fig_architecture()
    if not a.no_rtl:
        fig_rmw_waveform()
        fig_rtl_vs_numpy()
    print(f"figures written to {IMG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
