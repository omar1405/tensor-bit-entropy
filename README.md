# Tensor bit entropy

[![ci](https://github.com/omar1405/tensor-bit-entropy/actions/workflows/ci.yml/badge.svg)](https://github.com/omar1405/tensor-bit-entropy/actions/workflows/ci.yml) ![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue) ![Verilog-2005](https://img.shields.io/badge/Verilog-2005-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

A tool that measures how much information each bit field of a floating-point tensor carries: sign, exponent and mantissa, for FP32, FP16 and bfloat16. It comes with a command line, plots, and a streaming histogram core for FPGAs that counts one symbol per clock.

![Entropy of each field against the stored width](docs/img/bits_per_value.png)

It is a known result that the exponents of trained neural-network weights are far from uniform while the mantissas are close to random [1]. This repository is a measurement tool for that effect. It does not define a storage format.

## Features

- Reads `.safetensors` (parsed directly, no extra library), `.npy`, `.npz` and raw binary files.
- Per field: Shannon entropy, min-entropy, number of distinct symbols and top-k mass. Also byte-plane entropies and the joint entropy of sign and exponent.
- Ideal bits per value (the sum of the field entropies) against the stored width, per tensor and pooled over a file.
- Optional Huffman code on the exponent histogram, to compare a real code with the entropy.
- FP32 to bfloat16 and FP16 conversion with round-to-nearest-even, so an FP32 file can be analysed as if stored in 16 bits.
- CSV and JSON output, and three plots.
- `stream_histogram`: a block-RAM histogram core in Verilog that takes one symbol per clock, including runs of equal symbols.

## Results on synthetic tensors

The table and the figures use reproducible synthetic tensors (fixed seeds, 1,048,576 values each). Entropies are in bits per value.

<!-- DEMO-TABLE:BEGIN -->
| Distribution | Format | Sign | Exponent | Mantissa | Ideal bits | Raw bits | Ideal / raw | Exponent, Huffman |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| Gaussian | FP32 | 1.000 | 2.545 | 22.970 | 26.52 | 32 | 82.9 % | 2.591 |
| Gaussian | FP16 | 1.000 | 2.541 | 9.970 | 13.51 | 16 | 84.4 % | 2.586 |
| Gaussian | BF16 | 1.000 | 2.545 | 6.971 | 10.52 | 16 | 65.7 % | 2.591 |
| Laplace | FP32 | 1.000 | 2.833 | 22.971 | 26.80 | 32 | 83.8 % | 2.864 |
| Laplace | FP16 | 1.000 | 2.827 | 9.971 | 13.80 | 16 | 86.2 % | 2.860 |
| Laplace | BF16 | 1.000 | 2.833 | 6.972 | 10.80 | 16 | 67.5 % | 2.864 |
| Uniform | FP32 | 1.000 | 2.205 | 22.928 | 26.13 | 32 | 81.7 % | 2.250 |
| Uniform | FP16 | 1.000 | 2.202 | 9.928 | 13.13 | 16 | 82.1 % | 2.247 |
| Uniform | BF16 | 1.000 | 2.203 | 6.929 | 10.13 | 16 | 63.3 % | 2.248 |
| Post-ReLU | FP32 | 0.000 | 2.271 | 14.408 | 16.68 | 32 | 52.1 % | 2.290 |
| Post-ReLU | FP16 | 0.000 | 2.270 | 5.979 | 8.25 | 16 | 51.6 % | 2.290 |
| Post-ReLU | BF16 | 0.000 | 2.271 | 4.450 | 6.72 | 16 | 42.0 % | 2.291 |
<!-- DEMO-TABLE:END -->

![Exponent histograms](docs/img/exponent_histogram.png)

In every case the exponent needs under 3 of its 8 bits (5 for FP16), and the mantissa is within a fraction of a bit of its full width, except after a ReLU, where half the values are exactly zero.

<!-- REAL-CHECKPOINT-RESULTS -->

To run the same analysis on a checkpoint you already have:

```bash
python -m tbe analyze model.safetensors --huffman --csv out.csv --plots out/
python -m tbe analyze weights.npy --as bf16      # FP32 file, analysed as bfloat16
```

![Per-tensor entropy](docs/img/layer_entropy.png)

## How it works

**Software.** `tbe/formats.py` splits each word into its fields with integer masks. `tbe/entropy.py` computes the statistics from `numpy.bincount` histograms. `tbe/readers.py` reads the file formats; a `.safetensors` file is an 8-byte header length, a JSON header and the raw tensors, so it is read with the standard library and numpy only.

**Hardware.** `stream_histogram` keeps 2^SYM_W counters in a RAM. Reading a counter, adding one and writing it back takes several clocks, so a symbol that repeats within three clocks would read a stale count. The core compares each symbol's address with the three ahead of it and forwards the newer count, so it accepts one symbol per clock for any input. On `tlast` it sends the counts in order and clears them. `fp_field_histogram` puts `field_split` in front to count one field of FP32, FP16 or bfloat16 words.

![Histogram core](docs/img/architecture.png)

## Interface and parameters

| Module | Parameters | Input | Output |
|---|---|---|---|
| `stream_histogram` | `SYM_W`, `CNT_W`, `CLEAR`, `BLOCK_RAM` | AXI4-Stream of symbols, `s_tlast` ends a frame | AXI4-Stream of counts, bin index on `m_tuser` |
| `field_split` | `FORMAT` (0 FP32, 1 FP16, 2 BF16) | AXI4-Stream of words | sign, exponent and mantissa |
| `fp_field_histogram` | `FORMAT`, `FIELD`, `CNT_W`, `CLEAR`, `BLOCK_RAM` | AXI4-Stream of words | AXI4-Stream of counts |

Counters saturate at 2^CNT_W − 1. Reset is synchronous and active high.

## Performance

- One symbol per clock inside a frame, with no stall for repeated symbols.
- After the last symbol of a frame, the first count appears 8 clocks later. The input is closed for 2^SYM_W + 6 clocks while the counts are read out and cleared.

## PPA

<!-- PPA-TABLE:BEGIN -->
| Config | Parameters | LUT | FF | BRAM | DSP | Fmax (MHz) | Dynamic power (mW) |
|---|---|--:|--:|--:|--:|--:|--:|
| `hist_s8_c32` | SYM_W=8, CNT_W=32 | 127 | 244 | 0.5 | 0 | 597 | 22 |
| `hist_s11_c32` | SYM_W=11, CNT_W=32 | 136 | 265 | 2 | 0 | 511 | 30 |
| `hist_s16_c32` | SYM_W=16, CNT_W=32 | 372 | 421 | 58 | 0 | 286 | 162 |
| `hist_s8_c16` | SYM_W=8, CNT_W=16 | 97 | 164 | 0.5 | 0 | 589 | 13 |
| `split_bf16` | FORMAT=2 | 14 | 38 | 0 | 0 | 775 | 1 |
| `bf16_exp` | FORMAT=2, FIELD=1, CNT_W=32 | 135 | 264 | 0.5 | 0 | 597 | 23 |
| `bf16_sign_exp` | FORMAT=2, FIELD=3, CNT_W=32 | 138 | 274 | 0.5 | 0 | 583 | 22 |
| `fp16_man` | FORMAT=1, FIELD=2, CNT_W=32 | 143 | 282 | 1 | 0 | 567 | 22 |

- **Vivado**: Vivado 2025.2, part `xczu7ev-ffvc1156-2-e` (ZCU104), out-of-context, placed and routed. Fmax is the lowest of three limits: the worst logic path, 1 / (clock period − WNS); the minimum clock period of the cells used, from the pulse-width checks of the timing report (637 MHz for a RAMB36, 600 MHz for an UltraRAM); and the 775 MHz limit of the clock buffer (DS925, speed grade -2), which an out-of-context run does not contain. BRAM counts RAMB36 tiles (a RAMB18 is 0.5); UltraRAM blocks are listed beside it.
- **Dynamic power** is Vivado's vectorless estimate at the constrained clock, so compare it between configurations, not against measurements.
- n/a means the run is missing or failed. Raw tool reports are not committed; the parsed CSV files are in [`ppa/results/`](ppa/results/).
<!-- PPA-TABLE:END -->

![LUTs, flip-flops and Fmax per configuration](docs/img/ppa.png)

Seven of the eight configurations meet their clock constraint: the histograms up to 11-bit symbols run at 511 to 597 MHz, below the 637 MHz minimum clock period of the block RAM. The 16-bit histogram is the exception: its 65,536-entry table of 32-bit counters takes 58 block RAMs, and it reaches 286 MHz against the 400 MHz constraint. The field splitter alone is 14 LUTs and reaches the 775 MHz clock-buffer limit.

## Verification

- **Python:** 139 pytest cases. Entropy of known distributions against closed forms, field splits on all 65,536 16-bit patterns, the safetensors reader against files the tests write, and FP32 to bfloat16 rounding against an integer reference, with ties, subnormals, infinities and NaN.
- **RTL:** 97 simulations covering 69,415 frames and 2,158,408 symbols. Streams include long runs of one symbol, alternating pairs and every repeat distance from 1 to 4, with random input gaps and output stalls. Counts are compared with `numpy.bincount`.
- **Mutation check:** `make mutants` confirms that the quick regression fails on 22 deliberately broken copies of the RTL.

Not tested: the core has been simulated and synthesized, not run on a board. No real checkpoint is included or downloaded.

## Running it

Needs Python 3.10+ with numpy, matplotlib and pytest, Icarus Verilog and Verilator. `make synth` also needs Yosys.

```bash
make lint       # Verilator -Wall
make quick      # short subset
make test       # Python tests and the full RTL regression
make demo       # analyse the synthetic tensors
make figures    # docs/img/*.png and the table above
```

On Windows use `make PY=python`.

## Repository layout

```
tbe/        the Python package and command line
rtl/        stream_histogram, field_split, fp_field_histogram
model/      Python model of the hardware
tb/, tests/ testbenches and pytest cases
scripts/    regression, figures, mutation check, synthesis check, PPA report
ppa/        FPGA flow inputs, scripts and parsed results
```

## References

1. M. Hershcovitch et al., "ZipNN: Lossless Compression for AI Models," arXiv:2411.05239, 2024.
2. IEEE Std 754-2019, *IEEE Standard for Floating-Point Arithmetic*.

## License

MIT. See [LICENSE](LICENSE).
