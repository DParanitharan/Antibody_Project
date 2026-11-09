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

None.
