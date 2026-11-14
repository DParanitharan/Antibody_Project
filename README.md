# Antibody-antigen binding-affinity change prediction

Given a wild-type antibody-antigen complex of known structure and one or more amino-acid changes on
the heavy or light chain, predict the change in binding affinity and rank the candidate variants
within each complex.

Mutations are antibody-side. Multi-mutants are included. The ranking is **within** a complex, and
that single fact shapes the feature layer: every candidate inside one complex shares the same
antigen, the same wild-type antibody, the same structure and the same assay, so a feature that does
not vary between candidates cannot change their ranking.

ZB4171 (NUS) mini-project, critical assessment category. Worked as a pair.

## What this is, and is not

It is a critical assessment. Five independent groups report that this task is hard: AbAgym finds ML
"only marginally better than random", AB-Bind reports r of 0.16 to 0.45, AbRank reports "significant
limitations under realistic generalization settings", FLAb finds no model correlating with all
properties, and AIntibody's best AI antibody reached 95 pM against 113 pM for 1990s phage display.
Nothing here promises to beat that.

The evaluation is pre-registered in `config/preregistration.md`, written before any model was
fitted. Read it before any results table.

## Getting the data

Neither dataset is redistributed here.

The A\*STAR mutation-scanning file `NEW_Dataset.xlsx` is used with permission and is not public.
AbBiBench is public, CC-BY-4.0, from `AbBibench/Antibody_Binding_Benchmark_Dataset` on HuggingFace.

Place them so `data/raw/` holds `NEW_Dataset.xlsx` and an `AbBiBench/` directory containing
`binding_affinity/` with 17 CSVs, `complex_structure/` with 13 PDBs, and `metadata.json`. Then run
`make checksums`, which records a SHA256 per file on the first run and verifies them afterwards.

A\*STAR ships no structures, so the nine deep complexes are fetched from RCSB on first use and
cached under `cache/pdb/`.

## Running it

    make install     # pinned environment
    make data        # both preparation stages
    make e2          # the science metric, rungs R5a and R5b
    make figures     # every exploratory figure
    make test        # 186 tests
    make lint

`make experiments` runs all six: E1 AbBiBench depth, E2 A\*STAR breadth, E3 transfer, E4 the
evolutionary-normality diagnostic, E5 the LambdaMART top-k reference, E6 the antigen-side arm.
`make help` lists every target.

## Layout

`config/` holds checked-in, hand-authored inputs: run settings, the pre-registration, and the
curation manifest that gates which systems may enter modelling. `data/raw/` is read-only source
data. `data/interim/` and `data/processed/` are regenerated and never committed. `cache/` holds
fetched structures and the embedding cache, keyed so a changed setting makes stale entries stop
matching. `src/abbind/` holds all logic, with one module per feature block under `features/` and one
per experiment under `experiments/`. `scripts/` holds thin entry points. `reports/figures/` and
`reports/tables/` are generated and never hand-edited.

## How the data is cut

A\*STAR starts at 1,401 rows. Keeping only rows whose every mutation is on the antibody, using each
row's own chain letters rather than assuming H and L, gives 434 rows across 24 structures once
`1mlc` is quarantined. Seven rows in two shallow structures fail the position-frame check and are
rejected with their reason recorded. Ten rows pinned at `4i77`'s tightest measurable affinity are a
detection limit rather than a measurement and are purged. Collapsing repeated
(structure, mutation) keys by mean leaves 362 rows, and the curation gate admits 298 across nine
structures.

Those nine structures are not nine independent units. `1mhp` and `2b2x` share 93% of their distinct
affinity values at matching multiplicity, so they are one measurement table entered twice; `1bj1`
and `1cz8` have a byte-identical antigen and five mutations that are exact reverses of each other,
so they are one system deposited twice. Merging both pairs gives **seven** independent units at
R5a and six antigen groups at R5b. That is the sample size of the headline metric.

AbBiBench contributes 98,531 rows from six admitted systems: the four polarity-verified influenza
libraries after purging detection-floor rows, plus two pure light-chain libraries added to repair a
mismatch where the source varies only the heavy chain while A\*STAR is 61% light-involving.

## Two things worth knowing before reading any number

The measurement noise floor is 0.268 pKd, estimated from 42 repeated keys that disagree. The median
improving mutation is smaller than two of those standard deviations, which is a hard ceiling on what
can be demonstrated.

Nearly half the usable A\*STAR rows sit in one fold, and 96% of that fold's labels are tied. Ties
barely lower the achievable rank correlation, but they remove the ordering information the metric
needs, so that fold carries far less signal than its row count suggests.

## Reproducibility

Every result table carries, as columns, the settings hash, the commit, the branch and a hash over
every raw input file, and is written atomically. The commit is read by parsing `.git` directly
rather than by invoking git, so an exported tree with no git binary still stamps correctly. Seeds
and every run setting are fixed in `config/default.yaml` — including the per-experiment fold
counts, subsample caps and search sizes, so `make e1` replays the run that wrote the committed
tables rather than a different one with the same name. Every key in that file is read by code: one
test deletes each key in turn and fails if loading still succeeds, and another fails if a parsed
setting is never referenced outside the loader.

Not yet satisfied: there is no lockfile beyond the exact pins in `pyproject.toml`, and CI does not
install the language models, so the embedding and likelihood paths are exercised locally rather than
in CI.

Pre-registered and **not** implemented, recorded as amendments in `config/preregistration.md` rather
than left to be discovered: retrieval (label-peeking) features and the science/product feature-set
split they would have created, conformal prediction intervals, the additive-from-singles baseline,
and tree-family transfer in E3.

Two items on that list were later built rather than left declared, and the amendments say so: the
elastic-net arm of E1 (A-22) and the nearest-neighbour peeking baseline at R1, R2 and R3 (A-24).
