# One target per pipeline stage, in dependency order. Every recipe is a single
# call to a script under scripts/; logic lives in src/abbind/.

PY ?= ./.venv/bin/python

.PHONY: help install checksums data figures report e1 e2 e3 e4 e5 e6 experiments test \
        smoke lint clean clean-cache

help:
	@grep -E '^[a-z0-9-]+:' Makefile

install:
	$(PY) -m pip install -e '.[dev]'

# --- data ---------------------------------------------------------------------

# Writes config/raw_checksums.txt on the first run; verifies it afterwards.
checksums:
	$(PY) scripts/verify_raw.py

# Both preparation stages. Idempotent: outputs are overwritten, never appended.
data: checksums
	$(PY) scripts/prepare_data.py

# --- experiments --------------------------------------------------------------

e1:
	$(PY) scripts/run_experiment.py --experiment e1

e2:
	$(PY) scripts/run_experiment.py --experiment e2

e3:
	$(PY) scripts/run_experiment.py --experiment e3

e4:
	$(PY) scripts/run_experiment.py --experiment e4

e5:
	$(PY) scripts/run_experiment.py --experiment e5

e6:
	$(PY) scripts/run_experiment.py --experiment e6

experiments: e1 e2 e3 e4 e5 e6

# --- outputs ------------------------------------------------------------------

figures:
	$(PY) scripts/make_figures.py

# Reads the experiment tables and applies the pre-registered thresholds and the
# BH correction. Safe to run early: an experiment whose tables are absent is
# skipped rather than failing the stage.
report:
	$(PY) scripts/make_report.py

# --- checks -------------------------------------------------------------------

lint:
	./.venv/bin/ruff check src tests scripts

test:
	$(PY) -m pytest

# Miniature end-to-end run over synthetic fixtures: fails when a dependency is
# missing or two stages stop fitting together.
smoke:
	$(PY) -m pytest -m smoke

# --- housekeeping -------------------------------------------------------------

clean:
	find data/interim data/processed reports/figures reports/tables -type f \
		! -name .gitkeep -delete

# Separate from clean on purpose: the embedding cache is the only expensive
# artefact here, and deleting it should be a decision rather than a side effect.
clean-cache:
	find cache -type f ! -name .gitkeep -delete
