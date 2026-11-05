# One target per pipeline stage. Targets only: every recipe is a single
# invocation of a script under scripts/, so the Makefile records the order of
# the pipeline and nothing else. Logic lives in src/abbind/ (§3, §16).
#
# Stages are listed in dependency order. Nothing here runs yet --- every script
# it calls raises NotImplementedError until the module behind it is written.

PY ?= python3.12

.PHONY: help install checksums manifest astar abbibench embeddings features \
        data e1 e2 e3 e4 experiments figures test smoke clean clean-cache

help:
	@grep -E '^[a-z0-9-]+:' Makefile

install:
	$(PY) -m pip install -e '.[dev]'

# --- data preparation ---------------------------------------------------------

checksums:
	$(PY) scripts/verify_raw.py

manifest:
	$(PY) scripts/build_manifest.py

astar:
	$(PY) scripts/prepare_astar.py

abbibench:
	$(PY) scripts/prepare_abbibench.py

embeddings:
	$(PY) scripts/build_embeddings.py

features:
	$(PY) scripts/build_features.py

data: checksums manifest astar abbibench embeddings features

# --- experiments (§8.5) -------------------------------------------------------

e1:
	$(PY) scripts/run_experiment.py --experiment e1

e2:
	$(PY) scripts/run_experiment.py --experiment e2

e3:
	$(PY) scripts/run_experiment.py --experiment e3

e4:
	$(PY) scripts/run_experiment.py --experiment e4

experiments: e1 e2 e3 e4

# --- outputs ------------------------------------------------------------------

# Regenerates every figure and every table in reports/ (§17, §34). No figure in
# the dossier may come from anywhere else.
figures:
	$(PY) scripts/make_figures.py

# --- checks -------------------------------------------------------------------

test:
	$(PY) -m pytest

# The miniature end-to-end run over tests/fixtures. Its job is to fail when a
# dependency is missing or two stages stop fitting together --- the failure §34
# says a CI smoke run would have caught.
smoke:
	$(PY) -m pytest -m smoke

# --- housekeeping -------------------------------------------------------------

# Derived data only. Keeps .gitkeep so the layout survives.
clean:
	find data/interim data/processed reports/figures reports/tables -type f ! -name .gitkeep -delete

# Separate from `clean` on purpose: the embedding cache is the only expensive
# artefact in the project (~67,453 unique heavy chains), and it is invalidated
# by its own key when anything that determines it changes (§30). Deleting it
# should be a decision, never a side effect of tidying up.
clean-cache:
	find cache -type f ! -name .gitkeep -delete
