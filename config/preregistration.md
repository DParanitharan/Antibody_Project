# Pre-registration

**Written before any model was fitted.** The metric, the split, the baselines and the success
threshold are fixed in advance, committed, and not revised once results exist. If a number below is
changed later, the change is recorded as an amendment at the bottom of this file with its date and
reason — never by editing the original line.

Fixed on 2026-11-09.

---

## 1. The prediction task

Given a wild-type antibody-antigen complex of known structure and a set of one or more amino-acid
changes on the heavy or light chain, predict the change in binding affinity and **rank the candidate
variants within each complex**.

Antibody-side mutations are the primary scope. An antigen-side arm is reported separately and is
never pooled with the antibody-side result.

## 2. Primary metric

**Within-complex Spearman rank correlation, tie-corrected (midrank), aggregated as an unweighted
mean over groups.**

- Tie-corrected because ties reach **48.6%** (`2b2x`) and **47.1%** (`1mhp`). The achievable maximum
  is therefore below 1.0 in those structures and **the per-structure ceiling is reported alongside
  the observed value**.
- **Kendall tau-b** is reported next to Spearman on every structure with >10% ties.
- Aggregation is **unweighted over groups**, not weighted by depth. Fixed in advance because depths
  run from 94 to 10 and the two choices differ materially. The claim is per-complex
  generalisation, not per-row accuracy.
- **Pooled or global correlation across complexes is banned** and appears nowhere in the results.
- Pearson is diagnostic only — the task is ranking and Pearson is outlier-sensitive.

## 3. Product metric

**Top-k enrichment within complex**, on structures with at least 20 test candidates. At rung R5+k the
k adaptation rows are drawn from the same pool, so the threshold is **>= 20 + k**.

Top-k is never used to select hyperparameters.

## 4. Minimum effect size that counts as a result

**A gain of 0.10 in aggregated within-complex Spearman over the best rank-scoreable baseline.**

Justification, fixed in advance: the best available prior for the transfer signal is a
leave-one-system-out mean of **+0.140 with sd 0.304** (Darren's measurement over 17 AbBiBench
systems). At n = 7 groups that sd puts the detection threshold near 0.1. Measured hyperparameter
noise on this data is **+/- 0.03**.

| Observed gain | How it is reported |
| --- | --- |
| >= 0.10 | a result |
| 0.03 to 0.10 | **explicitly within noise** — reported, not claimed |
| < 0.03 | hyperparameter noise, not reported as a difference |

**Non-significance is not absence.** At n = 7 and n = 6 the study is underpowered by construction,
and a null is reported as a null that *could have been detected only if it exceeded 0.10* — never as
evidence of no effect.

## 5. Splits, and the rung ladder

Grouping is on the **(antigen cluster, antibody cluster)** pair, computed from sequence by **5-mer
Jaccard at 0.80** — a shift-invariant measure, because a positional one scores the known
`1bj1`/`1cz8` duplicate at 0.72 and misses it. A runtime assertion fails the run if any group
straddles a fold.

| Rung | Dataset | Train -> test | n | Role |
| --- | --- | --- | --- | --- |
| **R1** random | AbBiBench | random split | 4 systems | control. **Never tuned on** |
| **R2** unseen combination | AbBiBench | unseen mutation combination | 4 systems | **the only tuning rung** |
| **R3** unseen order | AbBiBench | low-order -> higher-order | per frame | extrapolation probe |
| **R5a** unseen complex | A\*STAR | leave-one-system-out | **7** | **the science metric** |
| **R5b** unseen antigen | A\*STAR | leave-one-antigen-group-out | **6** | the stricter number only |
| **R5+k** transfer | AbBiBench -> A\*STAR | k in {0, 5, 10} target rows | k=5: 8, k=10: 6 | the deliverable |
| **R6** | — | alias for R5+0 | — | left end of the transfer curve |

R4 (unseen antigen subtype on AbBiBench) is **not a rung**: every feature is byte-identical across
the two subtypes, so the score is pinned to the label correlation. It is reported as a **data
ceiling, Spearman(H1, H3) = 0.2077**.

R5a's n = 7 is fixed by this chain, each step measured: 24 structures -> 10 at depth >= 10 after
collapsing duplicate keys -> 9 after purging `4i77`'s detection ceiling -> 8 after merging
`1mhp`+`2b2x` (one measurement table entered twice, 93% shared labels at matching multiplicity) -> 7
after merging `1bj1`+`1cz8` (one system entered twice, antigen Jaccard 1.000).

**R3's threshold:** a Spearman of **>= 0.20** on held-out higher-order variants counts as successful
extrapolation. R3 is reported in **both** reference frames (from-germline and from-matured), stated
explicitly wherever a mutation count appears, because the frame silently redefines the count feature,
the count-only baseline and R3's own split.

## 6. What is frozen, and what is never frozen

| Component | Frozen? |
| --- | --- |
| **Feature set**, per space | **FROZEN after E1/R2.** Selecting it on the test data is the leak |
| Model family | **NOT frozen.** All three reported side by side at every rung |
| Model complexity, every family | **NEVER frozen.** Re-tuned inside each fold, on training rows only |
| Within-complex normalisation, any dimensionality reduction | **NEVER frozen.** In-fold, training rows only |

Model families are **never selected on A\*STAR**. A penalty tuned at 73,736 rows is wrong at 373, and
the family that wins at 70,000 rows is routinely the loser at 400.

**Registered predictions**, recorded so the family comparison is a pre-specified hypothesis rather
than post-hoc selection: **M1 elastic net** wins the transfer arm (E3), **M2 random forest** wins on
A\*STAR (E2), **M3 gradient boosting** wins on AbBiBench (E1).

## 7. Baselines, split by what a rank metric can score

A rank metric cannot score a constant, and grouping makes this conditional: a predictor that
varies globally can be constant *within* a complex.

| Rank-scoreable everywhere | Rank-scoreable only where labels exist (R1, R2, R3, R5+k) | Not rank-scoreable |
| --- | --- | --- |
| zero-shot PLM log-likelihood ratio · BLOSUM62 · physicochemical delta | nearest neighbour · additive-from-singles | predict-no-change · per-system mean |

- **Mutation count** is rank-scoreable only where the count varies — **6 of the 10** deep structures.
- The two not-rank-scoreable baselines are reported on **error metrics only**, never on Spearman.
- **R5a is reported against Darren's measured A\*STAR antibody-side baseline of Spearman 0.285**
  (AUC 0.727), the only measured prior that exists for this data.

## 8. Controls

- **Label shuffle** at every rung, inside the CV structure: must collapse to chance.
- **Identity-only** features: must not predict. Meaningful at R1-R3 only; constant at R5.
- **Mutation count** as a positive control, where it varies: must beat chance.
- **Zero-shot ablation is two-way**, not three: every model arm is run with and without the
  language-model likelihood features, and both are reported.

## 9. Uncertainty and multiplicity

- **Paired Wilcoxon signed-rank over structures.** At n = 7 the minimum two-sided p is **0.0156**;
  at n = 6 it is **0.031**. Both clear 0.05 **only on unanimity**, which is stated wherever a
  p-value appears.
- **Bootstrap CI on the aggregated Spearman** at R5a and R5b, over groups.
- **Conformal prediction intervals at R2 and R5+k only** — the rungs where the target complex has
  labels defining a scale. At R5a/R5b the interval is undefined, and the claim needs uncertainty on
  the metric rather than per-prediction intervals.
- **Benjamini-Hochberg across a declared family** of 3 families x 5 feature arms x 4 primary rungs
  = **60 tests, at q = 0.05**. Declared here, in advance, so the correction is not chosen after
  seeing which comparisons were favourable.

## 10. The noise floor, and what it ceilings

| Dataset | Replicate SD | Source |
| --- | --- | --- |
| A\*STAR | **0.268 pKd** | 42 duplicate `(PDB, Condition)` keys carrying conflicting labels |
| AbBiBench | **0.047 -logKd** | published (Tite-Seq) |

A\*STAR's floor is the **pure-error** term of a lack-of-fit decomposition, estimated from
replicates. Pooling over all 55 duplicate keys instead of the 42 conflicting ones gives **0.2277**;
the 13 keys that agree to the last digit are copies, not replicates, and are excluded. Both figures
are reported.

The median improving mutation is **0.466 pKd**, which sits **below two replicate SDs**
(2 x 0.268 = 0.536). This is a hard ceiling on what E2 can demonstrate and it belongs in the
limitations section, not in a footnote.

## 11. Difficulty baselines from the literature

Fixed here so that no result is presented against an imagined state of the art:

| Source | Reported |
| --- | --- |
| AbAgym | ML "only marginally better than random" |
| AB-Bind | r = 0.16-0.45 |
| AbRank | "significant limitations under realistic generalization settings" |
| FLAb | "no models correlate with all properties" |
| AIntibody | best AI antibody 95 pM against 113 pM for 1990s phage display |

Five groups, different data, the same answer. This project is a **critical assessment** and does not
promise state-of-the-art accuracy.

## 12. Declared in advance: what would falsify the central claim

The central claim is that deep characterisation of a few systems transfers to a complex never seen.
It is **falsified** if R5+k fails to exceed R5+0 by 0.10 in aggregated within-complex Spearman. That
outcome is a publishable finding and is reported as the headline if it occurs.

---

## Amendments

Each entry gives the date, what differs from the plan above, and why. The
original lines are left as written.

### 2026-11-10 — remediation pass, recorded before any number was revised

An audit of the code against this document found deviations that had not been
declared. They are listed here rather than fixed silently. **The tables in
`reports/` were produced before this pass and carry the previous settings hash;
every item marked (changes results) requires a re-run before those tables and
this document agree.**

**Specified and not implemented.** Each was planned, none was built, and the
absence was not previously recorded:

| # | Item | Effect |
| --- | --- | --- |
| A-1 | **Retrieval (label-peeking) features**, §6 and §7 | The science/product feature-set split does not exist. Every rung, including R1, R2, R3 and R5+k, runs on the no-peek set. This makes the peeking rungs **harder** than specified, not easier |
| A-2 | **Nearest-neighbour** and **additive-from-singles** baselines, §7 | The peeking baseline column is empty at every rung. Reported baselines are the three rank-scoreable-everywhere ones plus mutation count |
| A-3 | **Conformal prediction intervals** at R2 and R5+k, §9 | No per-prediction uncertainty is reported anywhere. The bootstrap CI on the aggregated Spearman at R5a/R5b is reported as specified |
| A-4 | **Error metrics** for predict-no-change and per-system mean, §7 | Neither baseline was built, so no error metric is reported. The `rmse` column has been removed from result tables: predictions are on a within-group normalised scale and the labels are not, so it compared two different units (changes results) |
| A-5 | **Tree-family transfer** in E3 | E3 runs the elastic-net formulation only. The pooled-training-with-upweighting arm for random forest and gradient boosting was not built, so no comparison between the exact and the crude formulation exists |
| A-6 | **Elastic net in E1** | E1 ran two families, random forest and gradient boosting. §6 requires all three at every rung. The linear family therefore has no R1, R2 or R3 result, and no claim about extrapolation may cite it |

**Specified one way, run another:**

| # | Item | As specified | As run |
| --- | --- | --- | --- |
| A-7 | AbBiBench admitted set | 4 systems, 2 antibodies | **6 systems, 4 antibodies** — `aayl50_LC` and `aayl52_LC` were admitted to repair E3's heavy-chain-only source. R1/R2 therefore cover 6 systems, not 4 |
| A-8 | AbBiBench replicate noise floor, §10 | 0.047 -logKd | Published for the **four Tite-Seq systems only**. The two light-chain libraries carry `assay: unknown` in the manifest and have no replicate estimate. The floor does not cover 24,795 of the 98,531 admitted rows |
| A-9 | BH family, §9 | 3 x 5 x 4 = 60 tests | The realised grid is **twelve arms wide** and the declared family cannot be reconstructed from the counts given. The correction pools **every** paired test that ran, which is the conservative reading; the per-rung tables are the weaker correction |
| A-10 | R5+k structure counts, §5 | k=5: 8, k=10: 6 | **7 / 7 / 6** at k = 0 / 5 / 10. Grouping is by system, which gives at most 7 folds |
| A-11 | R3 threshold, §5 | per-system, pre-registered | A **single global** threshold of 4 mutations. In the germline frame `4fqi_h3` contributes **zero** training rows, so its R3 number comes from a model trained on the other systems. Only the **germline** frame was prepared; the matured-frame secondary was not run |

**Changed in this pass, because the specification was not being met:**

| # | Change | Why |
| --- | --- | --- |
| A-12 | **R2's split is now deterministic** (changes results) | The fold assignment keyed on Python's `hash()` of a set of strings, which is salted per process. The same seed gave a different split on every run, so R2 — the product metric and the only tuning rung — was not reproducible. Numbers produced before this fix are one valid draw, not *the* draw |
| A-13 | **Top-k is now tie-aware** (changes results) | Precision at k scored against a set of k rows chosen by row order, so under tied labels the metric depended on how the frame happened to be sorted. It now scores against the k-th largest label, and chance accounts for the tied block |
| A-14 | **Top-k is gated at `min_depth_topk` candidates** (changes results) | §3 fixes the floor at 20 test candidates. It was declared and never enforced; a shallower group now reports no top-k instead of one computed from too few candidates |
| A-15 | **The antigen-side arm is grouped by antigen cluster** (changes results) | E6 grouped by PDB accession, giving 13 folds. Three of those structures are anti-lysozyme with a byte-identical antigen, and three further pairs cluster at the same 0.80 threshold the antibody side uses, so leave-one-accession-out trained on the antigen it tested. The correct count is **8 independent antigen groups**, and every E6 number stated over 13 groups is over-counted |
| A-16 | **E3's transfer strength is selected in fold** (changes results) | `lam` was fixed at 1.0 against §6, which freezes nothing but the feature set. It is now chosen by leave-one-out over the k purchased rows, and the chosen value is recorded per fold |
| A-17 | **E3 imputes the target from the source's statistics** (changes results) | Target feature medians were computed across all target rows, including held-out complexes. The source is the training data, so its statistics now fill the target |
| A-18 | **A cell scored on fewer groups than its siblings cannot win the headline** | Where a model collapsed to a constant, those folds score `nan` and are skipped, so one arm was reported as a mean over two folds of six with a correspondingly tight interval. The count of unscored groups is now a column, and the headline is taken among fully scored cells only |
| A-19 | **Every result table names its commit and its data** | Tables carried only the settings hash. The commit, branch and a hash over every raw input are now columns, as §66 of the engineering principles requires |
| A-20 | **Run settings moved into `config/default.yaml`** | Fold counts, subsample caps, search sizes and the reduction set were command-line arguments, so no `make` target could reproduce the committed tables. They are now committed per experiment |

### 2026-11-10 (second pass) — six of the declared gaps closed before the re-run

Amendments A-6, A-11 and A-14 above are **superseded**: those items were built
rather than left declared. The rest of the first block stands.

| # | Change | Why |
| --- | --- | --- |
| A-21 | **The bootstrap unit is the group, not the (fold, group) row** | A k-fold rung scores every group once per fold, so R1/R2/R3 were resampling three measurements of six systems as eighteen independent facts, narrowing every interval by about root three. Rows are now averaged per group first. This also makes `n_groups` report **6** at R1/R2, which is the honest count |
| A-22 | **E1 runs all three families** (supersedes A-6) | §6 requires it. It had been skipped on cost; a pure-L2 penalty is now solved as ridge rather than by coordinate descent — the identical model to 1e-11, 190x faster — so the linear family costs minutes |
| A-23 | **R3's threshold is per system, and a system that cannot be tested is excluded** (supersedes A-11) | Under one global threshold the two light-chain libraries, whose variants stop at three mutations, supplied **3,000 of R3's ~3,663 training rows and zero test rows**, and `4fqi_h3` trained on none of its own. R3 was cross-system transfer under another name. The threshold is now the median of each system's own mutation counts, with minimum train and test row counts; systems that fail are excluded from the rung entirely |
| A-24 | **A nearest-neighbour peeking baseline is reported at R1, R2 and R3** | The bar the literature actually sets — a split on which a nearest-neighbour lookup matches a fitted model is a split that rewards memorising near-duplicates. Computed in fold, within complex, by the number of positions two variants disagree on |
| A-25 | **The antigen-side arm is gated by the manifest** | §1 and the README both claim a checked-in manifest gates modelling. The antigen arm was gated on depth alone. Thirteen rows added, carrying each structure's antigen group, so the 13-accession / 8-group merge is on the record |
| A-26 | **`predicted_ranks_of_true_top_k` is tie-aware** (completes A-14) | It still selected "the true top k" by row order while precision and enrichment had been corrected |
| A-27 | **E2 and E6 key their checkpoints by settings** | Both resumed from a fixed directory. With stale checkpoints on disk a re-run under changed settings would have silently returned the previous run's numbers — for the science metric and for the antigen arm, the two places it would have mattered most |

**Still declared, not built:** retrieval features and the science/product feature-set
split (A-1), conformal intervals (A-3), the additive-from-singles baseline (A-2),
and tree-family transfer in E3 (A-5).

### 2026-11-11 — found mid-re-run, before any number was revised

| # | Change | Why |
| --- | --- | --- |
| A-28 | **An unconverged coordinate-descent fit is not an admissible candidate** | At `alpha=0.001` with an L1 component, elastic net on the 480- and 960-dimensional embedding arms finished 20,000 iterations roughly 100x short of its own duality-gap tolerance. Where that iterate lands is a property of the stopping rule rather than of the penalty, so it is not the model §6 names — yet it was scored against candidates that had converged, and could win a fold. The large-sample alpha ladder is now `0.01, 0.1, 1.0, 10.0`, and any candidate whose solver stops early is disqualified from selection, at the inner-fold step and at the final fit. Measured on the real cached embedding features at both 4,000 and 6,000 rows, all sixteen candidates converge and the whole grid costs **3.1 s**, against the ~130 s the two excluded points alone consumed per fit pair. The base arms, which carry about twenty features, had converged at `0.001`; they are discarded all the same, because **a rung must be searched over one model space**. E1's checkpoints were therefore deleted and E1 restarted. E2 and E6 are unaffected: at 287 rows they use the small-sample ladder, and neither log contains a single convergence warning |

**Cost of finding this late:** the first re-run of E1 was abandoned 3 h 25 m in, at
16 of 36 arm-rungs. Nothing downstream of it had been written, so no reported
number was ever derived from an unconverged fit.

### 2026-11-11 — found after the re-run, while checking its logs

| # | Change | Why |
| --- | --- | --- |
| A-29 | **The transfer pull is solved in closed form, not by coordinate descent** (extends A-28 to E3) | `fit_transfer` minimises a pure L2 pull toward the source coefficients, but reached for `ElasticNet(l1_ratio=0)` and called `.fit` directly, so it bypassed A-28's guard entirely — the variable was even named `ridge`. At the pre-registered lambdas the solver stopped as much as **3.3 million times** short of its own duality-gap tolerance (gap 3.56e+03 against tolerance 1.08e-03). It now uses the same `_PureL2` wrapper A-22 introduced, which is the identical model to within 1e-6 wherever coordinate descent converges at all. **This moved real numbers:** 97 of 252 rows of `e3_transfer_summary` changed, to a maximum of 0.348 Spearman, and one per-fold correlation moved by 1.5 — a sign flip. Every E3 number before this amendment should be treated as void |
| A-30 | **One undefined p-value can no longer void the whole family** | At R2 the elastic net shrinks the LLR coefficient to zero, so `tabular+llr` and `tabular` became the identical model: all 18 paired differences were exactly zero and the signed-rank statistic did not exist. `np.argsort` sorts that NaN last, and the monotonicity pass runs it through `np.minimum.accumulate`, which propagated it over **every one of the 198 tests** — the pooled correction reported `0 survive` while printing no error. An undefined p-value is no evidence of a difference, so it now enters the family at p = 1 rather than leaving it: dropping it would shrink the denominator and weaken the correction for every other test. The `p_value` column still reports it as undefined, so the degeneracy stays visible. The latent bug predates this re-run; it took A-28 restoring the linear family to expose it |

**Why A-30 mattered so much:** it was the difference between *no result* and the
real one. The pooled family now reports **61 of 198 tests surviving BH at
q=0.05**, all at E1's R1 and R2 plus one antigen-arm test, and the linear family
A-28 restored supplies **20 of the 61** — so the family dropped on solver
grounds in the first place was carrying findings, not padding. The `llr_only`
arm survives with a *negative* mean difference at both rungs: significantly
worse than the tabular reference, which is a result in its own right.

| # | Change | Why |
| --- | --- | --- |
| A-31 | **The declared family is also reported on A-21's unit, as a sensitivity analysis** | A-21 moved the *bootstrap* unit to the group because R1/R2 were "resampling three measurements of six systems as eighteen independent facts". The paired signed-rank test was never moved with it: it still pairs over (fold, group), so the interval for a rung treats it as 6 units while the test treats it as 18. The primary test stays as pre-registered — swapping it after its p-values were seen is exactly what a declared family exists to prevent — and `report_bh_family_group_unit.csv` now reports the same 198 tests with the folds averaged within each group first. For R5a, R5b and the antigen arm each group sits in one fold, so the collapse is a no-op and those rows are identical; only E1's R1, R2 and R3 change |

**What the sensitivity analysis says:** **0 of 198** survive, against 61 under the
primary test. That is not a null result — it is a **power ceiling**. At six
systems the smallest p-value a paired signed-rank test can return is
**0.03125**, while BH over 198 tests requires the smallest p to fall below
**0.05/198 = 2.5e-04**. No effect of any size can clear that bar. The two
readings should be reported together: the pooled correction is informative about
the *ordering* of the arms and uninformative about their *significance* at this
sample size, and R5a/R5b — which rest on bootstrap intervals over whole
held-out systems, not on this test — are unaffected either way.
