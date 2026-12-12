"""Plots: exponent histogram, per-layer exponent entropy, bits-per-value stack.

matplotlib is imported here only, so the analysis itself needs numpy alone.
"""
from __future__ import annotations

import numpy as np

BLUE, ORANGE, GREEN, YELLOW, PURPLE = "#257de0", "#f47230", "#00b894", "#f2a600", "#8e5cd9"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FIELD_COLORS = {"sign": PURPLE, "exp": ORANGE, "man": BLUE}
FIELD_LABELS = {"sign": "sign", "exp": "exponent", "man": "mantissa"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "svg.fonttype": "none"})
    return plt


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, path):
    import pathlib
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150)
    import matplotlib.pyplot as plt
    plt.close(fig)


def _short(name, width=34):
    return name if len(name) <= width else "..." + name[-(width - 3):]


def plot_exponent_histogram(panels, path, title=None):
    """`panels` is a list of (label, exponent counts, exponent entropy).
    One panel each, exponent code on x, share of values on a log y axis."""
    plt = _plt()
    n = len(panels)
    cols = min(n, 2) if n != 3 else 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 2.7 * rows + 0.5), squeeze=False)
    for ax, (label, counts, h) in zip(axes.ravel(), panels):
        c = np.asarray(counts, dtype=float)
        share = c / max(c.sum(), 1.0)
        x = np.arange(c.size)
        nz = share > 0
        ax.bar(x[nz], share[nz], width=1.0, color=ORANGE)
        ax.set_yscale("log")
        ax.set_ylim(max(share[nz].min() / 3, 1e-8) if nz.any() else 1e-8, 1.5)
        lo, hi = (x[nz].min(), x[nz].max()) if nz.any() else (0, c.size - 1)
        pad = max(4, (hi - lo) // 8)
        ax.set_xlim(max(lo - pad, -1), min(hi + pad, c.size))
        ax.set_title(label, loc="left", fontsize=10, color=INK)
        ax.set_title(f"H = {h:.2f} of {int(np.log2(c.size))} bits, {int(nz.sum())} codes used",
                     loc="right", fontsize=8.5, color=INK2)
        ax.set_xlabel("exponent field value")
        ax.set_ylabel("share of values")
        style(ax)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    save(fig, path)


def plot_layer_entropy(records, path, max_layers=40, title=None):
    """Horizontal bars: exponent entropy of each tensor, largest tensors first
    when there are more than `max_layers`."""
    plt = _plt()
    recs = list(records)
    note = ""
    if len(recs) > max_layers:
        keep = sorted(range(len(recs)), key=lambda i: -recs[i]["n_values"])[:max_layers]
        recs = [recs[i] for i in sorted(keep)]
        note = f" (the {max_layers} largest of {len(list(records))} tensors)"
    names = [_short(r["name"]) for r in recs]
    y = np.arange(len(recs))[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 0.27 * len(recs) + 1.5))
    vals = [r["exp_entropy"] for r in recs]
    ax.barh(y, vals, height=0.68, color=ORANGE)
    full = max((5 if r["format"] == "fp16" else 8) for r in recs) if recs else 8
    ax.axvline(full, color=INK2, linewidth=0.9, linestyle="--")
    ax.text(full, len(recs) - 0.35, f"field width, {full} bits ", ha="right", va="bottom",
            fontsize=8, color=INK2)
    for yy, v in zip(y, vals):
        ax.text(v + 0.06, yy, f"{v:.2f}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8, color=INK)
    ax.set_xlim(0, full + 0.6)
    ax.set_ylim(-0.7, len(recs) + 0.3)
    ax.set_xlabel("exponent entropy (bits per value)")
    ax.set_title((title or "Exponent entropy per tensor") + note, loc="left", fontsize=11, color=INK)
    style(ax, grid="x")
    fig.tight_layout()
    save(fig, path)


def plot_bits_stack(records, path, title=None, labels=None):
    """Stacked bars: ideal bits per value split into sign, exponent and
    mantissa, with the raw word width drawn as an outline."""
    plt = _plt()
    recs = list(records)
    labels = labels or [_short(r["name"], 22) for r in recs]
    x = np.arange(len(recs))
    fig, ax = plt.subplots(figsize=(max(6.4, 0.62 * len(recs) + 2.2), 4.2))
    bottom = np.zeros(len(recs))
    for key in ("man", "exp", "sign"):
        vals = np.array([r[f"{key}_entropy"] for r in recs], dtype=float)
        ax.bar(x, vals, bottom=bottom, width=0.64, color=FIELD_COLORS[key],
               label=FIELD_LABELS[key], edgecolor="white", linewidth=0.6)
        bottom += vals
    raw = np.array([r["raw_bits"] for r in recs], dtype=float)
    ax.bar(x, raw, width=0.64, fill=False, edgecolor=INK2, linewidth=0.9, linestyle="--",
           label="raw width")
    for xx, b, r in zip(x, bottom, raw):
        ax.text(xx, r + 0.4, f"{b:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35 if len(recs) > 6 else 0,
                       ha="right" if len(recs) > 6 else "center", fontsize=8, color=INK)
    ax.set_ylim(0, raw.max() * 1.16 if len(recs) else 1)
    ax.set_ylabel("bits per value")
    ax.set_title(title or "Ideal bits per value by field", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper right", labelcolor=INK2)
    style(ax)
    fig.tight_layout()
    save(fig, path)
