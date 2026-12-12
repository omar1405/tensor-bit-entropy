#!/usr/bin/env python3
"""Check that the regression detects broken RTL.

Each mutant is a copy of rtl/ with one small edit: a forwarding path removed,
a priority swapped, the saturation dropped, a timing constant changed. The
quick regression must fail on every one of them.

    python scripts/mutation_check.py

Exits non-zero if a mutant survives or an edit no longer applies.
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "mutants"

# (name, file, text to find, replacement)
MUTANTS = [
    ("no_forward_distance_1", "stream_histogram.v",
     "hit1_2 <= v1 & v2 & (a1 == a2);", "hit1_2 <= 1'b0;"),
    ("no_forward_distance_2", "stream_histogram.v",
     "hit2_2 <= v1 & v3 & (a1 == a3);", "hit2_2 <= 1'b0;"),
    ("no_forward_distance_3", "stream_histogram.v",
     "hit3_2 <= v1 & v4 & (a1 == a4);", "hit3_2 <= 1'b0;"),
    ("forward_ignores_valid_1", "stream_histogram.v",
     "hit1_2 <= v1 & v2 & (a1 == a2);", "hit1_2 <= v1 & (a1 == a2);"),
    ("forward_ignores_valid_3", "stream_histogram.v",
     "hit3_2 <= v1 & v4 & (a1 == a4);", "hit3_2 <= v1 & (a1 == a4);"),
    ("forward_priority_swapped", "stream_histogram.v",
     "fwd_d3 <= hit2_2 ? d4 : d5;", "fwd_d3 <= hit3_2 ? d5 : d4;"),
    ("stage3_priority_swapped", "stream_histogram.v",
     "hit1_3 ? d4 : (fwd_3 ? fwd_d3 : ram_qr)", "fwd_3 ? fwd_d3 : (hit1_3 ? d4 : ram_qr)"),
    ("no_saturation", "stream_histogram.v",
     "inc[CNT_W-1:0] | {CNT_W{inc[CNT_W]}}", "inc[CNT_W-1:0]"),
    ("sweep_starts_one_clock_early", "stream_histogram.v",
     "if (drain_cnt == 2'd2) begin", "if (drain_cnt == 2'd1) begin"),
    ("sweep_starts_one_clock_late", "stream_histogram.v",
     "if (drain_cnt == 2'd2) begin", "if (drain_cnt == 2'd3) begin"),
    ("no_clear_on_readout", "stream_histogram.v",
     "((CLEAR != 0) | (state == ST_INIT))", "(state == ST_INIT)"),
    ("clear_when_not_asked", "stream_histogram.v",
     "((CLEAR != 0) | (state == ST_INIT))", "1'b1"),
    ("no_clear_after_reset", "stream_histogram.v",
     "((CLEAR != 0) | (state == ST_INIT))", "(CLEAR != 0)"),
    ("sweep_ignores_backpressure", "stream_histogram.v",
     "wire ce = ~((state == ST_READ) & sk_valid);", "wire ce = 1'b1;"),
    ("skid_overwritten", "stream_histogram.v",
     "        if (~sk_valid) begin\n            sk_cnt  <= ram_qr;",
     "        begin\n            sk_cnt  <= ram_qr;"),
    ("ready_through_readout", "stream_histogram.v",
     "                        ready_r   <= 1'b0;\n                        drain_cnt <= 2'd0;",
     "                        drain_cnt <= 2'd0;"),
    ("last_flag_one_bin_early", "stream_histogram.v",
     "l1 <= &sw_cnt;", "l1 <= &(sw_cnt + 1'b1);"),
    ("split_wrong_exponent_lsb", "field_split.v",
     "assign m_exp_tdata   = word_r[W-2:MAN_W];", "assign m_exp_tdata   = word_r[W-3:MAN_W-1];"),
    ("split_sign_from_bit_0", "field_split.v",
     "assign m_sign_tdata  = word_r[W-1];", "assign m_sign_tdata  = word_r[0];"),
    ("split_no_skid", "field_split.v",
     "            if (s_fire)        sk_valid <= 1'b1;", "            if (s_fire)        sk_valid <= 1'b0;"),
    ("split_loads_without_all_free", "field_split.v",
     "wire all_free = (~sign_v | m_sign_tready) & (~exp_v | m_exp_tready) & (~man_v | m_man_tready);",
     "wire all_free = (~sign_v | m_sign_tready) & (~exp_v | m_exp_tready);"),
    ("top_counts_wrong_field", "fp_field_histogram.v",
     "            assign sym_d = {sign_d, exp_d};", "            assign sym_d = {exp_d[0], sign_d, exp_d[EXP_W-1:1]};"),
]


def main() -> int:
    survived, broken = [], []
    for name, fname, find, repl in MUTANTS:
        d = OUT / name
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(ROOT / "rtl", d)
        text = (d / fname).read_text()
        if text.count(find) != 1:
            broken.append(name)
            print(f"[BROKEN ] {name}: the text to edit was found {text.count(find)} times")
            continue
        (d / fname).write_text(text.replace(find, repl), newline="\n")
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_tests.py"), "--quick", "-x", "--rtl", str(d)],
                           capture_output=True, text=True)
        if r.returncode == 0:
            survived.append(name)
            print(f"[SURVIVED] {name}", flush=True)
        else:
            first = next((l.split()[1].rstrip(":") for l in r.stdout.splitlines() if l.startswith("[FAIL]")), "?")
            print(f"[detected] {name}: first failing simulation {first}", flush=True)
    total = len(MUTANTS)
    print(f"\n{total - len(survived) - len(broken)}/{total} mutants detected")
    if survived:
        print("survived: " + ", ".join(survived))
    return 0 if not survived and not broken else 1


if __name__ == "__main__":
    sys.exit(main())
