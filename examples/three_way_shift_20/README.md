# Localizing a change in three-way dependence among 20 features

**A batch comparison on simulated data.** All 20 individual marginals and all 190 pairwise distributions stay fixed in the pure interaction experiment. A conditional probability still moves by 40 percentage points. Search all 1,140 triples, confirm one on independent observations, and inspect the four contexts where the change occurs.

[Six-page use case note](Three_Way_Shift.pdf) · [Vector figure](results/three_way_20.pdf) · [All comparisons](results/summary.csv) · [Locked design](PLAN.md)

![Conditional probabilities, exact recovery and held-out risk paths](results/three_way_20.png)

The note maps the 20 simulated features to a query, catalog and embedding-score example. Page 4 shows the PO-risk paths, page 5 checks a centered baseline, and page 6 proposes a replay protocol. Build the paper with two runs of `pdflatex Three_Way_Shift.tex` from this directory.

## Companion note on feature updates

[Which features should we refresh?](Refresh_and_Shift.pdf) · [LaTeX source](Refresh_and_Shift.tex)

Pages 1–3 separate an outcome-sensitive PO-risk diagnostic from the measured value of hourly feature refreshes in MIND and KuaiRand-Pure. Pages 4–5 connect the 20-feature simulation to query–item diagnostics. Page 6 describes the limits of causal interpretation and a possible role for a causal forest under a prespecified design. The replay shares reflect reductions in held-out log loss. The repository code here reproduces the simulation only. Compile the companion twice with pdfLaTeX from this directory.

## What changed?

Write A = X3, B = X11, U = X17. All features take values −1 or +1. The other 17 features and A and B are independent fair signs. In batch s (−1 reference, +1 new), draw

$$P_s(U=+1\mid A=a,B=b) = (1+s\delta ab)/2.$$

In either batch, summing over either partner sets the conditional probability back to one half. The joint law is symmetric in the three signs, with mass $(1+s\delta abu)/8$. When A and B agree, the chance of U being positive rises by δ. When they disagree, it falls by δ. The four changes average to zero. Even knowing every bivariate distribution misses this change.

With δ = 0.40 the observed held-out rates for (A,B) = (+1,+1) moved from 30.0% to 69.9%. For (+1,−1) they moved from 70.1% to 30.0%. These are pooled rates across 200 matched runs at the planted cells. See [all four cells](results/rates.csv). No case is a causal intervention.

## Can we find the triple without its name?

Each run draws 9,600 rows. Each batch supplies 2,400 discovery and 2,400 independent confirmation rows. Both methods rank all triples by absolute standardized change on discovery, then test their own single winner once on confirmation using a two-sided large-sample 5% cutoff. No second choice after a failure.

For signs x, y, z, compute the log-linear three-factor coefficient $b_s=\sum xyz\log p_s(x,y,z)/8$, summed over eight cells. Its change in the pure experiment is $2\operatorname{atanh}(\delta)$. For independent batches with positive counts, the delta-method variance estimate of the difference is $\sum_{s,x,y,z}1/(64n_{sxyz})$. An empty cell rules that triple out for that split. The raw baseline instead standardizes the change in the sample mean of XYZ. Each method has its own null. A change in a product mean can occur with no change in the three-factor coefficient.

**Exact recovery** requires selecting the planted triple and passing independent confirmation. Counts below use 500 paired datasets per row. Added/lost count exact recoveries relative to the product baseline. Intervals are pointwise 95% Wilson Monte Carlo intervals.

| Setting | Product | Three-factor | Three-factor rate [95%] | Added / lost |
|---|---:|---:|---:|---:|
| 3 pp | 25 | 24 | 4.8% [3.2, 7.0] | 0 / 1 |
| 5 pp | 244 | 245 | 49.0% [44.6, 53.4] | 2 / 1 |
| 8 pp | 483 | 482 | 96.4% [94.4, 97.7] | 1 / 2 |
| 20 pp | 500 | 500 | 100% [99.2, 100] | 0 / 0 |
| 40 pp | 500 | 500 | 100% [99.2, 100] | 0 / 0 |
| 8 pp + unrelated lower-order changes | 12 | 480 | 96.0% [93.9, 97.4] | 468 / 0 |
| 8 pp + noisy copy, exact | 383 | 386 | 77.2% [73.3, 80.7] | 5 / 2 |
| Same copy, accepting either partner | 484 | 486 | 97.2% [95.4, 98.3] | 2 / 0 |

**Negative controls.** The three-factor alert rate is measured where every candidate has unchanged three-factor interaction.

| Setting | Product alerts | Three-factor alerts | Three-factor 95% MC |
|---|---:|---:|---:|
| Identical independent signs | 28/500 | 24/500 | 3.2–7.0% |
| Strong but stable interaction | 26/500 | 23/500 | 3.1–6.8% |
| A pair changes | 23/500 | 20/500 | 2.6–6.1% |
| A pair and an independent marginal both change | 500/500 | 19/500 | 2.4–5.9% |

In the last row the raw product really changes. Draw the triple from $(1+\rho_s xy)(1+m_s z)/8$, with $(\rho,m)$ moving from (0.2,−0.3) to (0.6,0.3). Z is independent of (X,Y) within either batch. The raw mean moves from −0.06 to +0.18. Taking logs separates the pair and marginal terms. In the mixed experiment this distractor uses X6, X9 and X14 and coexists with the true 8 pp signal.

With a 2% sign-flip copy of X3, the proxy also participates in a real interaction. Report the group and check feature lineage before choosing a column. One of 500 proxy runs had an empty cell somewhere in the confirmation scan. No selected winner had an empty confirmation cell. The tests are asymptotic, and sparse tables warrant special care. A selection on discovery followed by a single independent test does not give simultaneous inference for the full ranking, the two methods combined or the paths.

## Does a simpler adjustment do just as well?

**Yes for this particular distractor.** We added a separate comparison after seeing the main experiment. The validation uses 500 fresh paired simulations per setting with seed namespace [270120627, 2, i]. It centers each sign by its own batch mean before forming the triple product. The standard error accounts for estimation of those means. See the [second lock](CENTER_LOCK.sha256) and [recount](results/center_summary.csv).

| Fresh comparison out of 500 | Raw product | Centered | Log-linear |
|---|---:|---:|---:|
| Identical distributions, alerts | 24 | 24 | 24 |
| 5 pp, exact | 245 | 245 | 245 |
| 8 pp, exact | 492 | 494 | 494 |
| Pair plus independent marginal, alerts | 500 | 21 | 19 |
| 8 pp + unrelated lower-order changes, exact | 17 | 494 | 494 |
| 8 pp + copy, exact | 378 | 377 | 376 |
| 8 pp + copy, either partner | 491 | 494 | 494 |

The mixed-case successes of the two adjusted procedures coincide on every run. A centered product cancels this distractor because the independent third sign has zero mean after centering. More general pairwise log-linear models can have nonzero central third moments. There is no general equivalence claim or empirical basis here for preferring the log-linear fit over centering. Use the probability table to explain the change.

## Reading the PO-risk paths

Panels C and D use the original `pair_api.dr_response` and three-fold training pseudo-outcomes. At each prefix we restrict the model to the two previous features forming the strongest discovery triple with the response. With fewer than two features we use all available ones. This is a sparse approximation to conditioning on the entire prefix. We compare a saturated four-cell fit with its development-weighted additive projection using identical validation pseudo-outcomes. This probability-scale gain and the log-linear screen answer different questions.

* **Rotate the response.** The forward path spikes at X17 (step 17). Reversing the order puts the spike at X3 (step 18). The last member completes the relationship. All three members merit inspection.
* **Fix X17.** Both partners are available after 11 predictors in forward order and 17 in reverse. The held-out loss reduction then reaches about 0.1588, close to the population gain $\delta^2=0.16$. The paths end at the same fit.

The experiment evaluates marginal three-feature tables across batches. Higher-order interactions, hidden features and alternate data-generating mechanisms can produce other interpretations. No global permutation of batch labels is used. This implementation is a binary log-linear example. [Sejdinovic, Gretton and Bergsma](https://arxiv.org/abs/1306.2281) study a distinct kernel test of Lancaster interaction.

## Reproduce locally

Python 3.12.16. From this directory in a fresh virtual environment run

```bash
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python summarize.py results
python recount_center.py
python center_check.py fresh_replay.csv
python study20.py confirm rerun
python summarize.py rerun --plot
```

The sensitivity check took 3.70 seconds separately. The first summary reads the compressed run records and writes the three human-readable CSVs. Use an unused directory name for each rerun. The published confirmation used 4 processes, 28.29 seconds on the original host excluding plotting. Replaying these seeds verifies the saved result only. The locked design, simulator, cell learner and DR code are recorded in [LOCK.sha256](LOCK.sha256). The smoke namespace is separate. No input downloads, credentials or model weights are needed.

Run logs include [per-replicate decisions](results/trial.csv.gz), [per-step risk](results/path.csv.gz), [validation counts](results/cells.csv.gz) and [mean paths](results/paths_mean.csv). The raw and three-factor screens share the same rows and draws. For efficiency both score vectors are computed on both halves, but only the discovery index selects which held-out score is used. Cross-scenario seeds are paired. The figures reuse the first 200 of the 500 simulations for each indicated setting.
