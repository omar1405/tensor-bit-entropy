"""Text table, CSV and JSON output of analysis results."""
from __future__ import annotations

import csv
import json

COLUMNS = [
    "name", "format", "shape", "n_values", "raw_bits",
    "sign_entropy", "exp_entropy", "man_entropy", "ideal_bits", "ideal_ratio", "saving_pct",
    "sign_exp_joint_entropy", "sign_exp_mutual_info",
    "sign_min_entropy", "exp_min_entropy", "man_min_entropy",
    "sign_distinct", "exp_distinct", "man_distinct",
    "topk", "sign_topk_mass", "exp_topk_mass", "man_topk_mass", "exp_mode",
    "man_estimator", "man_plugin_entropy", "man_chunked_entropy",
    "byte0_entropy", "byte1_entropy", "byte2_entropy", "byte3_entropy",
    "exp_huffman_bits", "exp_huffman_overhead",
    "n_zero", "n_subnormal", "n_normal", "n_inf", "n_nan", "small_sample",
    "tensors", "weighted_ideal_bits",
]


def _cell(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        return f"{v:.6f}"
    return v


def write_csv(result, path) -> None:
    """One row per tensor, then one `[pooled <format>]` row per format."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(COLUMNS)
        for rec in list(result["tensors"]) + list(result["pooled"]):
            w.writerow([_cell(rec.get(c, "")) for c in COLUMNS])


def write_json(result, path) -> None:
    out = {k: result[k] for k in ("tensors", "pooled", "total")}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")


def text_table(result, limit=None) -> str:
    """Fixed-width summary for the terminal."""
    recs = list(result["tensors"])
    shown = recs if limit is None or len(recs) <= limit else recs[:limit]
    width = min(max([len(r["name"]) for r in shown + result["pooled"]] + [6]), 44)
    head = (f"{'tensor':<{width}}  fmt   {'values':>11}  {'sign':>5} {'exp':>6} {'mant':>6}  "
            f"{'ideal':>6} {'raw':>3}  {'ratio':>6}")
    lines = [head, "-" * len(head)]

    def row(r):
        name = r["name"] if len(r["name"]) <= width else "..." + r["name"][-(width - 3):]
        flag = " *" if r.get("small_sample") else ""
        return (f"{name:<{width}}  {r['format']:<4}  {r['n_values']:>11,}  {r['sign_entropy']:>5.3f} "
                f"{r['exp_entropy']:>6.3f} {r['man_entropy']:>6.3f}  {r['ideal_bits']:>6.3f} "
                f"{r['raw_bits']:>3}  {r['ideal_ratio']:>6.3f}{flag}")

    lines += [row(r) for r in shown]
    if len(shown) < len(recs):
        lines.append(f"... {len(recs) - len(shown)} more tensors (see the CSV or JSON output)")
    lines.append("-" * len(head))
    lines += [row(r) for r in result["pooled"]]
    t = result["total"]
    lines.append("")
    lines.append(f"{t['tensors']} tensors, {t['n_values']:,} values, {t['raw_bits_total'] / 8e6:,.3f} MB raw")
    lines.append(f"ideal size, one table per tensor: {100 * t['ideal_ratio_per_tensor']:.2f} % of raw")
    lines.append(f"ideal size, one table per file:   {100 * t['ideal_ratio_pooled']:.2f} % of raw")
    if any(r.get("small_sample") for r in recs):
        lines.append("* fewer values than 16 times the largest alphabet: the entropy is biased low")
    return "\n".join(lines)
