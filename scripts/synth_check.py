#!/usr/bin/env python3
"""Open-source synthesis check of every configuration in ppa/configs.txt.

    python scripts/synth_check.py

For each line it checks the format (NAME TOP CLK_NS PARAMS), that the top
module is in ppa/files.txt, has a port named clk and has every parameter
named in PARAMS. Then it runs Yosys synth_xilinx (UltraScale+) with those
parameters and prints the cell counts. A configuration that has a counter
memory must map it to block RAM, and no configuration may use a DSP block.

This is a sanity check only. The numbers in the README come from the vendor
tools (see ppa/README.md).
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"


def read_configs():
    """List of (name, top, clock_ns, {param: value}). Raises ValueError on a bad line."""
    out = []
    for n, line in enumerate((ROOT / "ppa" / "configs.txt").read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 4:
            raise ValueError(f"configs.txt line {n}: expected 4 columns, got {len(parts)}")
        name, top, clk, params = parts
        float(clk)
        kv = {}
        if params != "-":
            for item in params.split(","):
                k, v = item.split("=")
                kv[k] = v
        out.append((name, top, float(clk), kv))
    return out


def read_files():
    return [l.strip() for l in (ROOT / "ppa" / "files.txt").read_text().splitlines()
            if l.strip() and not l.lstrip().startswith("#")]


def module_info(files):
    """{module: (parameter names, port names)} from the RTL sources."""
    info = {}
    for f in files:
        text = re.sub(r"//.*", "", (ROOT / f).read_text())
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        for m in re.finditer(r"\bmodule\s+(\w+)(.*?)\bendmodule\b", text, re.S):
            body = m.group(2)
            params = set(re.findall(r"\bparameter\s+(?:integer\s+)?(?:\[[^\]]*\]\s*)?(\w+)\s*=", body))
            ports = set(re.findall(r"\b(?:input|output|inout)\s+(?:wire\s+|reg\s+)?(?:\[[^\]]*\]\s*)?(\w+)", body))
            info[m.group(1)] = (params, ports)
    return info


def validate():
    """Check configs.txt against files.txt and the RTL. Returns the configs."""
    files = read_files()
    for f in files:
        if not (ROOT / f).is_file():
            raise ValueError(f"files.txt: {f} does not exist")
    info = module_info(files)
    configs = read_configs()
    names = [c[0] for c in configs]
    if len(set(names)) != len(names):
        raise ValueError("configs.txt: duplicate configuration names")
    for name, top, clk, kv in configs:
        if top not in info:
            raise ValueError(f"{name}: top module {top} is not in ppa/files.txt")
        params, ports = info[top]
        if "clk" not in ports:
            raise ValueError(f"{name}: {top} has no port named clk")
        for k in kv:
            if k not in params:
                raise ValueError(f"{name}: {top} has no parameter {k}")
        if not 2.0 <= clk <= 2.5:
            raise ValueError(f"{name}: clock period {clk} ns is outside 2.0 to 2.5")
    return configs


def synth(name, top, kv):
    files = " ".join(read_files())
    chparam = "".join(f" -set {k} {v}" for k, v in kv.items())
    stat = BUILD / f"synth_{name}.txt"
    script = (f"read_verilog {files}; " + (f"chparam{chparam} {top}; " if kv else "")
              + f"synth_xilinx -family xcup -top {top}; tee -o {stat.as_posix()} stat")
    r = subprocess.run(["yosys", "-q", "-p", script], capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0 or not stat.exists():
        return None, r.stdout[-600:] + r.stderr[-600:]
    cells = {}
    for line in stat.read_text().splitlines():
        m = re.match(r"\s+(\d+)\s+(\$?\w+)\s*$", line)
        if m:
            cells[m.group(2)] = cells.get(m.group(2), 0) + int(m.group(1))
    return cells, ""


def main() -> int:
    BUILD.mkdir(exist_ok=True)
    try:
        configs = validate()
    except ValueError as exc:
        print(f"error: {exc}")
        return 1
    print(f"{'config':<15} {'top':<19} {'LUT':>5} {'FF':>5} {'CARRY':>5} {'RAMB36':>6} {'RAMB18':>6} "
          f"{'LUTRAM':>6} {'DSP':>4}")
    bad = 0
    for name, top, _clk, kv in configs:
        cells, err = synth(name, top, kv)
        if cells is None:
            print(f"{name:<15} {top:<19} synthesis failed\n{err}")
            bad += 1
            continue
        lut = sum(v for k, v in cells.items() if re.fullmatch(r"LUT\d", k))
        ff = sum(v for k, v in cells.items() if re.fullmatch(r"FD[RSCP]E", k))
        carry = sum(v for k, v in cells.items() if k.startswith("CARRY"))
        b36 = sum(v for k, v in cells.items() if k.startswith("RAMB36"))
        b18 = sum(v for k, v in cells.items() if k.startswith("RAMB18"))
        lutram = sum(v for k, v in cells.items() if re.match(r"RAM\d+[MX]", k))
        dsp = sum(v for k, v in cells.items() if k.startswith("DSP"))
        note = ""
        if top != "field_split" and b36 + b18 == 0:
            note, bad = "  <- no block RAM", bad + 1
        if dsp:
            note, bad = note + "  <- unexpected DSP", bad + 1
        print(f"{name:<15} {top:<19} {lut:>5} {ff:>5} {carry:>5} {b36:>6} {b18:>6} {lutram:>6} {dsp:>4}{note}")
    print("Yosys synth_xilinx -family xcup, a sanity check only (not a place-and-route result).")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
