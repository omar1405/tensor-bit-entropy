# tensor-bit-entropy: tests, lint, figures, synthesis check and PPA report.
# Needs python3 (numpy, matplotlib, pytest), iverilog/vvp and verilator; yosys
# for `make synth`. The OSS CAD Suite has all the tools.
# On Windows use: make PY=python

PY    ?= python3
VLINT := verilator --lint-only -Wall
HIST  := rtl/stream_histogram.v
SPLIT := rtl/field_split.v
TOP   := rtl/field_split.v rtl/stream_histogram.v rtl/fp_field_histogram.v

.PHONY: all test quick pytest sim lint demo figures mutants synth ppa-report clean
all: lint test

test: pytest sim ## everything: Python tests, then the full RTL regression

pytest:          ## tests of the Python package and the hardware model
	$(PY) -m pytest -q tests

sim:             ## full RTL regression against the model (Icarus Verilog)
	$(PY) scripts/run_tests.py

quick:           ## short subset of both
	$(PY) -m pytest -q tests -m "not slow"
	$(PY) scripts/run_tests.py --quick

lint:            ## Verilator -Wall on every module, over the parameter corners
	$(VLINT) --top-module stream_histogram $(HIST)
	$(VLINT) --top-module stream_histogram -GSYM_W=1 -GCNT_W=1 -GCLEAR=0 -GBLOCK_RAM=0 $(HIST)
	$(VLINT) --top-module stream_histogram -GSYM_W=16 -GCNT_W=32 $(HIST)
	for f in 0 1 2; do \
	    $(VLINT) --top-module field_split -GFORMAT=$$f $(SPLIT) || exit 1; \
	    for d in 0 1 2 3; do \
	        $(VLINT) --top-module fp_field_histogram -GFORMAT=$$f -GFIELD=$$d $(TOP) || exit 1; \
	    done; \
	done

demo:            ## analyze the synthetic tensors, write CSV, JSON and a safetensors file to build/demo
	$(PY) -m tbe demo --out build/demo

figures:         ## docs/img/*.png and the demo table in README.md (runs the RTL for two figures)
	$(PY) scripts/make_figures.py

mutants:         ## check that the quick regression fails on 22 broken copies of the RTL
	$(PY) scripts/mutation_check.py

synth:           ## Yosys synth_xilinx check of every configuration in ppa/configs.txt
	$(PY) scripts/synth_check.py

ppa-report:      ## README table and docs/img/ppa.png from ppa/results/*.csv
	$(PY) scripts/ppa_report.py

clean:
	rm -rf build .pytest_cache
