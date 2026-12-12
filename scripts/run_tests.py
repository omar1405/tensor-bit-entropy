#!/usr/bin/env python3
"""RTL regression: run the testbenches over many configurations and compare
every output with the Python model (model/hist_model.py).

    python scripts/run_tests.py            # full regression
    python scripts/run_tests.py --quick    # short subset
    python scripts/run_tests.py -k exhaustive   # only tests whose name contains the text

Needs iverilog and vvp on PATH. Vectors are generated with fixed seeds.
Exits non-zero on any mismatch or testbench error.
"""
from __future__ import annotations

import argparse
import itertools
import pathlib
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model"))
import hist_model as M  # noqa: E402
from tbe.formats import fp32_to_bf16, to_words  # noqa: E402
from tbe.synth import synthetic  # noqa: E402

RTL, TB, BUILD = ROOT / "rtl", ROOT / "tb", ROOT / "build"
STRICT = False          # --strict: compiler warnings count as errors
HIST_FILES = ["stream_histogram.v"]
SPLIT_FILES = ["field_split.v"]
TOP_FILES = ["field_split.v", "stream_histogram.v", "fp_field_histogram.v"]


# ----------------------------------------------------------------- simulator
def simulate(tb, files, params, tag):
    """Compile and run one testbench. Returns the simulator's stdout."""
    vvp = BUILD / f"{tag}.vvp"
    cmd = ["iverilog", "-g2005", "-Wall", "-Wno-timescale", "-o", str(vvp), "-s", tb]
    for k, v in params.items():
        cmd.append(f'-P{tb}.{k}="{v}"' if isinstance(v, str) else f"-P{tb}.{k}={v}")
    cmd += [str(RTL / f) for f in files] + [str(TB / f"{tb}.v")]
    c = subprocess.run(cmd, capture_output=True, text=True)
    msgs = (c.stdout + c.stderr).strip()
    if c.returncode != 0 or (msgs and STRICT):
        return "COMPILE ERROR\n" + msgs
    if msgs:
        print(msgs)
    r = subprocess.run(["vvp", "-n", str(vvp)], capture_output=True, text=True, cwd=ROOT)
    return r.stdout + r.stderr


def write_vectors(path, data, last, gaps, data_w):
    """One hex word per line: {gap[7:0], last, data}."""
    d = np.asarray(data, dtype=np.uint64)
    word = (np.asarray(gaps, dtype=np.uint64) << np.uint64(data_w + 1)) \
        | (np.asarray(last, dtype=np.uint64) << np.uint64(data_w)) | d
    digits = (data_w + 9 + 3) // 4
    with open(path, "w", newline="\n") as fh:
        fh.write("\n".join(f"{int(w):0{digits}x}" for w in word))
        fh.write("\n")


def make_gaps(rng, n, mode):
    """Idle clocks before each symbol. Modes: 0 (none), a percentage (that
    share of symbols waits 1 to 4 clocks), or "burst" (runs of symbols with
    no gap, then one long pause)."""
    if mode == 0:
        return np.zeros(n, dtype=np.int64)
    if mode == "burst":
        g = np.zeros(n, dtype=np.int64)
        pos = 0
        while pos < n:
            pos += int(rng.integers(1, 12))
            if pos < n:
                g[pos] = int(rng.integers(5, 40))
        return g
    wait = rng.random(n) < mode / 100.0
    return np.where(wait, rng.integers(1, 5, n), 0).astype(np.int64)


def frames_to_stream(frames):
    data = np.concatenate([np.asarray(f, dtype=np.int64) for f in frames])
    last = np.zeros(data.size, dtype=np.int64)
    last[np.cumsum([len(f) for f in frames]) - 1] = 1
    return data, last


def read_hist_out(path, depth):
    """Parse "<bin> <count> <last>" lines into a list of per-frame count arrays."""
    rows = [l.split() for l in open(path) if l.strip()]
    if len(rows) % depth:
        return None
    frames = []
    try:
        for i in range(0, len(rows), depth):
            chunk = rows[i:i + depth]
            bins = [int(r[0], 16) for r in chunk]
            lasts = [int(r[2]) for r in chunk]
            if bins != list(range(depth)) or lasts != [0] * (depth - 1) + [1]:
                return None
            frames.append(np.array([int(r[1], 16) for r in chunk], dtype=np.int64))
    except ValueError:          # an X or Z in the output
        return None
    return frames


# ------------------------------------------------------------ symbol patterns
def pat_random(rng, sym_w, n):
    return rng.integers(0, 1 << sym_w, n)


def pat_skewed(rng, sym_w, n):
    """Geometric distribution around a random centre: a few symbols dominate."""
    centre = int(rng.integers(0, 1 << sym_w))
    off = rng.geometric(0.35, n) - 1
    sgn = rng.integers(0, 2, n) * 2 - 1
    return (centre + sgn * off) % (1 << sym_w)


def pat_run(rng, sym_w, n):
    return np.full(n, int(rng.integers(0, 1 << sym_w)))


def pat_alternate(rng, sym_w, n):
    a = int(rng.integers(0, 1 << sym_w))
    b = (a + 1 + int(rng.integers(0, max((1 << sym_w) - 1, 1)))) % (1 << sym_w)
    return np.array([a, b] * (n // 2 + 1))[:n]


def pat_distance(rng, sym_w, n, d):
    """One symbol repeated every d positions, with other symbols in between.
    The fillers repeat at the same distance. Needs at least d symbols; with a
    smaller alphabet the distance is the alphabet size."""
    d = min(d, 1 << sym_w)
    base = rng.permutation(1 << sym_w)[:d] if sym_w <= 16 else np.arange(d)
    return np.tile(base, n // d + 1)[:n]


def pat_small_alphabet(rng, sym_w, n, k=3):
    """Random draws from k symbols: every mix of repeat distances."""
    k = min(k, 1 << sym_w)
    pool = rng.permutation(1 << sym_w)[:k]
    return pool[rng.integers(0, k, n)]


def mixed_frames(rng, sym_w, scale=1):
    """A set of frames that covers the adversarial patterns for one width."""
    n = 120 * scale
    frames = [pat_random(rng, sym_w, 3 * n), pat_skewed(rng, sym_w, 3 * n),
              pat_run(rng, sym_w, n), pat_alternate(rng, sym_w, n)]
    frames += [pat_distance(rng, sym_w, n // 2, d) for d in range(1, 7)]
    frames += [pat_small_alphabet(rng, sym_w, n, k) for k in (2, 3, 5)]
    frames += [pat_random(rng, sym_w, 1), pat_random(rng, sym_w, 2), pat_run(rng, sym_w, 3)]
    return [np.asarray(f, dtype=np.int64) for f in frames]


# ------------------------------------------------------------------- tests
class Result:
    def __init__(self):
        self.runs = self.passed = self.frames = self.symbols = 0
        self.failed = []
        self.fail_fast = False
        self.t = time.time()

    def add(self, name, ok, frames, symbols, note=""):
        now = time.time()
        note = f", {now - self.t:.1f} s{note}"
        self.t = now
        self.runs += 1
        self.passed += bool(ok)
        self.frames += frames
        self.symbols += symbols
        if not ok:
            self.failed.append(name)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {frames} frames, {symbols} symbols{note}", flush=True)
        if not ok and self.fail_fast:
            raise StopIteration


def run_hist(res, name, sym_w, cnt_w, frames, gap=0, stall=0, clear=1, seed=1, rst_after=0, gaps=None,
             trace=None):
    rng = np.random.default_rng(seed)
    data, last = frames_to_stream(frames)
    if gaps is None:
        gaps = make_gaps(rng, data.size, gap)
    fin, fout = BUILD / f"{name}.in.hex", BUILD / f"{name}.out.hex"
    write_vectors(fin, data, last, gaps, sym_w)
    params = {"SYM_W": sym_w, "CNT_W": cnt_w, "CLEAR": clear, "N_SYM": data.size, "N_FRAMES": len(frames),
              "STALL_PCT": stall, "SEED": seed, "RST_AFTER": rst_after,
              "IN_FILE": fin.as_posix(), "OUT_FILE": fout.as_posix()}
    if trace:
        params.update(TRACE=1, TRACE_FILE=pathlib.Path(trace).as_posix())
    out = simulate("tb_stream_histogram", HIST_FILES, params, name)
    exp_frames = [np.asarray(f) for f in frames]
    if rst_after:
        # The reset lands inside one frame: its symbols before the reset are
        # lost, and so are the counts of earlier frames when CLEAR = 0.
        bounds = np.cumsum([len(f) for f in frames])
        k = int(np.searchsorted(bounds, rst_after, side="right"))
        start = bounds[k - 1] if k else 0
        exp_frames[k] = exp_frames[k][rst_after - start:]
        exp = M.frame_readouts(exp_frames[:k], sym_w, cnt_w, bool(clear)) \
            + M.frame_readouts(exp_frames[k:], sym_w, cnt_w, bool(clear))
    else:
        exp = M.frame_readouts(exp_frames, sym_w, cnt_w, bool(clear))
    ok = "PASS" in out and "FAIL" not in out and "ERROR" not in out
    got = read_hist_out(fout, 1 << sym_w) if fout.exists() else None
    note = ""
    if got is None or len(got) != len(exp):
        ok = False
        note = "  (output malformed or wrong number of frames)"
    else:
        bad = [i for i, (g, e) in enumerate(zip(got, exp)) if not np.array_equal(g, e)]
        if bad:
            ok = False
            i = bad[0]
            j = int(np.flatnonzero(got[i] != exp[i])[0])
            note = f"  ({len(bad)} frames differ; frame {i} bin {j}: got {got[i][j]}, expected {exp[i][j]})"
    res.add(name, ok, len(frames), int(data.size), note)
    if not ok:
        print(out[-1500:])
    return ok


def exhaustive_frames(alphabet, length, gap_values):
    """Every sequence of `length` symbols from `alphabet`, with every
    combination of the given gaps between consecutive symbols."""
    frames, gaps = [], []
    for seq in itertools.product(alphabet, repeat=length):
        for g in itertools.product(gap_values, repeat=length - 1):
            frames.append(np.array(seq, dtype=np.int64))
            gaps.append(np.array((0,) + g, dtype=np.int64))
    return frames, np.concatenate(gaps)


def hist_tests(res, quick, select):
    def want(name):
        return select is None or select in name

    # 1. Exhaustive: all orders of two symbols and all gaps of 0 to 4 clocks.
    #    Five symbols span the whole forwarding window (distances 1 to 4).
    lengths = (1, 2, 3, 4) if quick else (1, 2, 3, 4, 5)
    name = "hist_exhaustive_2sym"
    if want(name):
        frames, gaps = [], []
        for n in lengths:
            f, g = exhaustive_frames((0, 1), n, (0, 1, 2, 3, 4))
            frames += f
            gaps.append(g)
        run_hist(res, name, 1, 2, frames, gaps=np.concatenate(gaps), seed=1)
    # 2. Exhaustive: all sequences of three symbols, gaps of 0 or 1 clock.
    name = "hist_exhaustive_3sym"
    if want(name):
        frames, gaps = exhaustive_frames((0, 1, 2), 4 if quick else 6, (0, 1))
        run_hist(res, name, 2, 2, frames, gaps=gaps, seed=2)
    name = "hist_exhaustive_3sym_stall"
    if want(name) and not quick:
        frames, gaps = exhaustive_frames((1, 2, 3), 5, (0, 1))
        run_hist(res, name, 2, 3, frames, gaps=gaps, stall=40, seed=3)

    # 3. Every repeat distance from 1 to 8, with no gaps and with gaps.
    for gap in (0, 30):
        name = f"hist_distance_gap{gap}"
        if want(name):
            rng = np.random.default_rng(10 + gap)
            frames = [pat_distance(rng, 8, 96, d) for d in range(1, 9)]
            frames += [pat_alternate(rng, 8, 200), pat_run(rng, 8, 300)]
            run_hist(res, name, 8, 32, frames, gap=gap, seed=10 + gap)

    # 4. Saturation: counters much narrower than the run lengths.
    sat = [(4, 3), (1, 1)] if quick else [(4, 3), (1, 1), (3, 2), (6, 5), (2, 8)]
    for sym_w, cnt_w in sat:
        name = f"hist_saturate_s{sym_w}_c{cnt_w}"
        if want(name):
            rng = np.random.default_rng(100 + sym_w)
            top = (1 << cnt_w) - 1
            frames = [pat_run(rng, sym_w, 3 * top + 5), pat_alternate(rng, sym_w, 4 * top + 6),
                      pat_run(rng, sym_w, top), pat_run(rng, sym_w, top + 1),
                      pat_small_alphabet(rng, sym_w, 8 * top + 9, 3),
                      pat_random(rng, sym_w, (top + 2) << sym_w)]
            run_hist(res, name, sym_w, cnt_w, frames, gap=20, stall=20, seed=100 + sym_w)

    # 5. Parameter corners with mixed adversarial frames, gaps and stalls.
    widths = [(1, 1), (2, 5), (3, 8), (5, 16), (8, 32), (11, 32), (11, 7)]
    modes = [(0, 0), (30, 0), (0, 50), (25, 25), ("burst", 10), (60, 80)]
    if quick:
        widths, modes = [(1, 1), (3, 8), (8, 32)], [(0, 0), (25, 25)]
    for i, ((sym_w, cnt_w), (gap, stall)) in enumerate(itertools.product(widths, modes)):
        name = f"hist_s{sym_w}_c{cnt_w}_gap{gap}_stall{stall}"
        if want(name):
            rng = np.random.default_rng(1000 + i)
            run_hist(res, name, sym_w, cnt_w, mixed_frames(rng, sym_w), gap=gap, stall=stall, seed=1000 + i)

    # 6. One-symbol frames back to back: the shortest possible frames.
    name = "hist_single_symbol_frames"
    if want(name):
        rng = np.random.default_rng(7)
        frames = [pat_random(rng, 4, 1) for _ in range(40)]
        run_hist(res, name, 4, 8, frames, gap=0, stall=0, seed=7)
        run_hist(res, name + "_stall", 4, 8, frames, gap=0, stall=60, seed=8)

    # 7. CLEAR = 0: counts accumulate over frames and saturate.
    for sym_w, cnt_w in ([(5, 6)] if quick else [(5, 6), (8, 32)]):
        name = f"hist_noclear_s{sym_w}_c{cnt_w}"
        if want(name):
            rng = np.random.default_rng(50 + sym_w)
            frames = [pat_skewed(rng, sym_w, 150) for _ in range(6)] + [pat_run(rng, sym_w, 70)]
            run_hist(res, name, sym_w, cnt_w, frames, gap=15, stall=30, clear=0, seed=50 + sym_w)

    # 8. Reset in the middle of a frame (during accumulation).
    for clear in (1, 0):
        name = f"hist_reset_midframe_clear{clear}"
        if want(name):
            rng = np.random.default_rng(60 + clear)
            frames = [pat_skewed(rng, 5, 200) for _ in range(4)]
            run_hist(res, name, 5, 8, frames, gap=10, stall=0, clear=clear, seed=60 + clear, rst_after=470)

    # 9. Widest configuration: 65,536 bins, counts above 2^16, 32-bit counters.
    name = "hist_s16_c32_large"
    if want(name) and not quick:
        rng = np.random.default_rng(16)
        frames = [np.concatenate([pat_run(rng, 16, 70000), pat_random(rng, 16, 60000)]),
                  pat_skewed(rng, 16, 30000), pat_small_alphabet(rng, 16, 3000, 4)]
        run_hist(res, name, 16, 32, frames, gap=0, stall=0, seed=16)
    name = "hist_s16_c4_stall"
    if want(name) and not quick:
        rng = np.random.default_rng(17)
        frames = [pat_skewed(rng, 16, 20000), pat_random(rng, 16, 5000)]
        run_hist(res, name, 16, 4, frames, gap=20, stall=30, seed=17)
    name = "hist_s12_c32_quick"
    if want(name) and quick:
        rng = np.random.default_rng(18)
        run_hist(res, name, 12, 32, [pat_skewed(rng, 12, 4000), pat_random(rng, 12, 4000)], seed=18)


def special_words(fmt):
    """Zeros, subnormals, extremes, infinities and NaNs of a format."""
    w, e, m = fmt.width, fmt.exp_bits, fmt.man_bits
    emax, mmax = (1 << e) - 1, (1 << m) - 1
    vals = []
    for s in (0, 1):
        for ee in (0, 1, emax // 2, emax - 1, emax):
            for mm in (0, 1, mmax // 2 + 1, mmax):
                vals.append((s << (w - 1)) | (ee << m) | mm)
    return np.array(vals, dtype=np.uint64)


def split_tests(res, quick, select):
    from tbe.formats import FORMATS
    stalls = [(0, 0, 0), (40, 40, 40)] if quick else [(0, 0, 0), (40, 40, 40), (70, 0, 20), (0, 60, 0), (10, 30, 80)]
    for fname, (ss, se, sm) in itertools.product(("fp32", "fp16", "bf16"), stalls):
        name = f"split_{fname}_stall{ss}_{se}_{sm}"
        if select is not None and select not in name:
            continue
        fmt = FORMATS[fname]
        rng = np.random.default_rng(300 + fmt.code * 10 + ss + se + sm)
        if fmt.width == 16:
            # every 16-bit pattern, in a random order
            words = rng.permutation(1 << 16).astype(np.uint64)
            if quick:
                words = words[:8192]
        else:
            words = rng.integers(0, 1 << 32, 6000 if quick else 60000, dtype=np.uint64)
        words = np.concatenate([special_words(fmt), words])
        last = (rng.random(words.size) < 0.02).astype(np.int64)
        last[-1] = 1
        gaps = make_gaps(rng, words.size, 0 if (ss, se, sm) == (0, 0, 0) else 25)
        fin, fout = BUILD / f"{name}.in.hex", BUILD / f"{name}.out.hex"
        write_vectors(fin, words, last, gaps, fmt.width)
        params = {"FORMAT": fmt.code, "N_SYM": words.size, "STALL_S": ss, "STALL_E": se, "STALL_M": sm,
                  "SEED": 300 + ss, "IN_FILE": fin.as_posix(), "OUT_FILE": fout.as_posix()}
        out = simulate("tb_field_split", SPLIT_FILES, params, name)
        ok = "PASS" in out and "FAIL" not in out and "ERROR" not in out
        note = ""
        got = {"S": [], "E": [], "M": []}
        if fout.exists():
            for line in open(fout):
                tag, d, l = line.split()
                try:
                    got[tag].append((int(d, 16), int(l)))
                except ValueError:          # an X or Z in the output
                    got[tag].append((-1, -1))
        sign, exp, man = M.field_split(words, fname)
        for tag, ref in (("S", sign), ("E", exp), ("M", man)):
            expect = list(zip((int(v) for v in ref), (int(v) for v in last)))
            if got[tag] != expect:
                ok = False
                note = f"  (stream {tag} differs from the model)"
        res.add(name, ok, int(last.sum()), int(words.size), note)
        if not ok:
            print(out[-1500:])


def top_words(rng, fmt, kind, n):
    """Raw words of a synthetic tensor in the given format."""
    x = synthetic(kind, n, seed=int(rng.integers(1, 1 << 30)))
    w32 = to_words(x, "fp32")
    if fmt == "fp32":
        return w32.astype(np.uint64)
    if fmt == "bf16":
        return fp32_to_bf16(w32).astype(np.uint64)
    with np.errstate(over="ignore"):
        return to_words(x.astype(np.float16), "fp16").astype(np.uint64)


def top_tests(res, quick, select):
    from tbe.formats import FORMATS
    cases = [(f, fld) for f in ("fp32", "fp16", "bf16") for fld in (0, 1, 2, 3)
             if not (f == "fp32" and fld == 2)]         # 2^23 bins: not simulated
    if quick:
        cases = [("bf16", 1), ("fp16", 3), ("fp32", 1), ("bf16", 2)]
    modes = [(0, 0), (25, 30)]
    for (fname, field), (gap, stall) in itertools.product(cases, modes):
        if quick and (gap, stall) != (25, 30) and (fname, field) != ("bf16", 1):
            continue
        name = f"top_{fname}_field{field}_gap{gap}_stall{stall}"
        if select is not None and select not in name:
            continue
        fmt = FORMATS[fname]
        seed = 500 + fmt.code * 40 + field * 4 + (1 if gap else 0)
        rng = np.random.default_rng(seed)
        n = 1500 if quick else 6000
        frames = [top_words(rng, fname, kind, n) for kind in ("gaussian", "laplace", "uniform", "relu")]
        frames += [special_words(fmt), top_words(rng, fname, "relu", 2), top_words(rng, fname, "gaussian", 1),
                   rng.integers(0, 1 << fmt.width, n, dtype=np.uint64)]
        cnt_w = 32 if field else 12       # the sign counters saturate at 4095
        words = np.concatenate(frames)
        last = np.zeros(words.size, dtype=np.int64)
        last[np.cumsum([len(f) for f in frames]) - 1] = 1
        gaps = make_gaps(rng, words.size, gap)
        fin, fout = BUILD / f"{name}.in.hex", BUILD / f"{name}.out.hex"
        write_vectors(fin, words, last, gaps, fmt.width)
        params = {"FORMAT": fmt.code, "FIELD": field, "CNT_W": cnt_w, "N_SYM": words.size,
                  "N_FRAMES": len(frames), "STALL_PCT": stall, "SEED": seed,
                  "IN_FILE": fin.as_posix(), "OUT_FILE": fout.as_posix()}
        out = simulate("tb_fp_field_histogram", TOP_FILES, params, name)
        sym_w = M.symbol_width(fname, field)
        exp = M.frame_readouts([M.field_symbols(f, fname, field) for f in frames], sym_w, cnt_w)
        ok = "PASS" in out and "FAIL" not in out and "ERROR" not in out
        got = read_hist_out(fout, 1 << sym_w) if fout.exists() else None
        note = ""
        if got is None or len(got) != len(exp) or any(not np.array_equal(g, e) for g, e in zip(got, exp)):
            ok = False
            note = "  (readout differs from the model)"
        res.add(name, ok, len(frames), int(words.size), note)
        if not ok:
            print(out[-1500:])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="short subset (under a minute)")
    ap.add_argument("-k", dest="select", help="only run tests whose name contains this text")
    ap.add_argument("-x", dest="fail_fast", action="store_true", help="stop at the first failure")
    ap.add_argument("--strict", action="store_true", help="treat compiler warnings as errors")
    ap.add_argument("--rtl", help="take the RTL from this folder (used by scripts/mutation_check.py)")
    a = ap.parse_args()
    global RTL, STRICT
    STRICT = a.strict
    if a.rtl:
        RTL = pathlib.Path(a.rtl).resolve()
    BUILD.mkdir(exist_ok=True)
    t0 = time.time()
    res = Result()
    res.fail_fast = a.fail_fast
    try:
        hist_tests(res, a.quick, a.select)
        split_tests(res, a.quick, a.select)
        top_tests(res, a.quick, a.select)
    except StopIteration:
        print("stopped at the first failure")
    print(f"\n{res.passed}/{res.runs} simulations passed: {res.frames} frames, "
          f"{res.symbols} symbols, {time.time() - t0:.0f} s")
    if res.failed:
        print("failed: " + ", ".join(res.failed))
    return 0 if res.runs and not res.failed else 1


if __name__ == "__main__":
    sys.exit(main())
