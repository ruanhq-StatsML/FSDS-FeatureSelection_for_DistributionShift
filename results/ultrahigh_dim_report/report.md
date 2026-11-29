# Ultra-high-dimensional feature attribution under distribution shift: consolidated results

All numbers below are regenerated from the raw result files by `python/make_ultrahigh_dim_report.py` (see "Sources").
Setting unless stated: p = 10000 to 50000 features, n = 500 to 2000 per batch, no PCA on X, weak sparse non-linear drift.

## Take-away

1. **Detecting that something changed works; saying which features changed mostly does not.** At p = 15000, n = 750 with 38 drifting features,
   a global permutation test has about 83% power at the base drift strength and 30% at a quarter of it (type I error 0%),
   but localisation is weak: at the base drift strength the best method (slope-change z) reaches 14.7x chance AUPRC, SGShift 4.7x, and PermuCATE 1.4x.
2. **Variable screening is a recall device, not a localisation device.** Conditional SIS with a two-batch union recovers 52% of the drift support at n = 1000, rho = 0.5
   (plain SIS: 23%), and cuts FSDS time about 4x. But the AUC after screening equals the AUC of the retained / not-retained indicator alone
   (largest gap 0.005), so screening is what produced the gain, not the second stage.
3. **A few dominant drift features change the picture.** When 5 of 38 drifting features carry 5x loadings the same screens retain 60 to 77% of them (vs 6 to 10% of the weak ones).
4. **In the hardest setting our FSDS (PermuCATE) is not better than SGShift.** Over 15 paired replicates it is at or below SGShift and a plain slope-change z on both AUC and AUPRC (Section 4).
5. **On a second DGP (AR(1) design, linear coefficient drift, Gaussian noise) the ordering is more extreme.** SGShift localises well
   (AUC 0.771, AUPRC 172.8x chance at x1) and PermuCATE stays at chance (AUC 0.515, 2.2x).
   This DGP matches SGShift's linear working model by construction, so read it as a boundary check, not as a general ranking (Section 4b).

6. **On a highly non-linear DGP nobody localises** (oscillating signal terms plus products; Section 4c). At x1 every method is within 0.04 of AUC 0.5,
   PermuCATE ties SGShift on AUC and AUPRC, and only the slope-change z is slightly above chance (AUC 0.542 at x1, 0.592 at x4). The PermuCATE advantage one might expect from a non-parametric outcome model does not appear at n = 750.

## Pipeline, stage by stage

| stage | what it does | works when | fails when | evidence |
|---|---|---|---|---|
| 0 detect | batch-level permutation test on slope-change z (max / HC / sum of squares) | any shift of at least the base size at n = 750 | below about a quarter of base size | Fig. 1 |
| 1 screen | conditional SIS per batch, union at equal budget K | linear or monotone drift, rho <= 0.5, n >= 1000 | non-linear drift (recall 0.04 to 0.08, chance 0.03), rho >= 0.8, weak drift | Fig. 2 left, `screening_fsds/README.md` |
| 2 FSDS on retained set | cross-fitted PermuCATE on the K retained columns | always runs (4x faster than on all p) | adds at most r*q/2 AUC over the retention indicator | Fig. 2 right |
| 3 localise | rank features by importance | dominant drift features | weak sparse drift: AUPRC about 1 to 15x chance | Fig. 3, Section 5 |

Why stage 2 cannot move the AUC: with retention rate r of the drift set, screening ratio q = K/p and within-set AUC W,
AUC = r(1-q) + r*q*W + (1-r)(1-q)/2 = 0.5 + (r-q)/2 + r*q*(W-0.5), so the part FSDS controls (the last term) is at most r*q/2 (about 0.004 at r = 0.5, q = 0.05).

## 1. Detection (Fig. 1)

![detection](fig1_detection.png)

Power at level 0.05, 30 replicates per shift ratio:

|    sr |   Max |z| |   Higher criticism |   Sum of squares |   Oracle (knows D) |
|------:|----------:|-------------------:|-----------------:|-------------------:|
|  0    |      0    |               0    |             0    |               0.03 |
|  0.25 |      0.13 |               0.3  |             0.33 |               0.57 |
|  1    |      0.83 |               0.83 |             0.8  |               1    |
|  4    |      0.97 |               1    |             0.93 |               1    |
| 16    |      0.97 |               1    |             1    |               1    |

Higher criticism matches or beats Max at the weakest non-null drift, as expected in the sparse-weak regime. The oracle (knows D) is the ceiling.

## 2. Screening and the FSDS AUC decomposition (Fig. 2)

![screening](fig2_screening.png)

Recall of the drift support, p = 10000, K = 500, drift sd = 1.0 (mean over replicates):

|             |   csis_union |   sis_union |
|:------------|-------------:|------------:|
| (0.2, 500)  |         0.46 |        0.42 |
| (0.2, 1000) |         0.58 |        0.56 |
| (0.2, 2000) |         0.63 |        0.56 |
| (0.5, 500)  |         0.31 |        0.2  |
| (0.5, 1000) |         0.52 |        0.23 |
| (0.5, 2000) |         0.61 |        0.29 |
| (0.8, 500)  |         0.15 |        0.06 |
| (0.8, 1000) |         0.38 |        0.12 |
| (0.8, 2000) |         0.52 |        0.15 |

AUC of FSDS after screening versus the retention indicator alone (p = 10000, K = 500, mean over replicates):

| method        |   fsds_auc |   mech_auc |
|:--------------|-----------:|-----------:|
| sis_union     |      0.595 |      0.592 |
| csis_union    |      0.739 |      0.734 |
| drift_aware   |      0.754 |      0.751 |
| csis_np_union |      0.754 |      0.749 |

## 3. What the screens cannot see

* Non-linear drift: linear screens retain 4 to 8% of drifting coordinates (chance 3%); FSDS on their output is no better than no screening (0.50 to 0.53 vs 0.55 AUC).
  A centred-square scan recovers the even shapes (recall 0.28) but is matched to that DGP. See `results/screening_fsds/README.md`.
* Weak drift (sd = 0.2): all screens collapse to recall about 0.2 at K = 500.
* Covariate-shift decoys: in the messy DGP 10% of features carry covariate shift only; the best screens pick them at 0.08 to 0.09 (chance 0.10), i.e. they are not fooled by covariate shift alone.

## 4. Localisation, paired comparison (Fig. 3)

![localisation](fig3_localisation.png)

| setting | method | AUC | AUPRC lift (chance = 1) |
|---|---|---|---|
| clean_sr1 | PermuCATE (FSDS) | 0.503 | 1.4 |
| clean_sr1 | SGShift (BIC, spec.) | 0.535 | 4.2 |
| clean_sr1 | SGShift (BIC, misspec.) | 0.523 | 4.1 |
| clean_sr1 | SGShift (lambda-free path) | 0.538 | 4.7 |
| clean_sr1 | slope-change z | 0.621 | 14.7 |
| messy_sr0.25 | PermuCATE (FSDS) | 0.519 | 1.3 |
| messy_sr0.25 | SGShift (BIC, spec.) | 0.506 | 1.8 |
| messy_sr0.25 | SGShift (BIC, misspec.) | 0.500 | 1.6 |
| messy_sr0.25 | SGShift (lambda-free path) | 0.513 | 2.3 |
| messy_sr0.25 | slope-change z | 0.556 | 2.2 |

Paired differences, PermuCATE minus competitor (mean over 15 replicates, 95% t-interval):

| setting | metric | vs SGShift path | vs slope-change z |
|---|---|---|---|
| clean x1 | AUC | -0.036 [-0.067, -0.004] | -0.119 [-0.164, -0.073] |
| clean x1 | AUPRC lift | -3.388 [-6.019, -0.757] | -13.339 [-18.713, -7.965] |
| messy x0.25 | AUC | +0.007 [-0.020, +0.034] | -0.037 [-0.076, +0.002] |
| messy x0.25 | AUPRC lift | -0.959 [-2.506, +0.589] | -0.826 [-1.402, -0.250] |

## 4b. Second DGP: AR(1) design with linear coefficient drift (Fig. 4)

X is Gaussian with AR(1) correlation 0.5 along the column index (neighbours of a signal column are correlated decoys), Y is linear in 75 signal columns with Gaussian noise,
and drift is an additive change in the coefficients of 38 of them. P(X) is identical in both batches. Same p, n, K, replicates and seeds (`paired_attribution.py`, settings `ar1_sr1`, `ar1_sr0.25`).

![localisation ar1](fig4_localisation_ar1.png)

| setting | method | AUC | AUPRC lift (chance = 1) |
|---|---|---|---|
| ar1_sr1 | PermuCATE (FSDS) | 0.515 | 2.2 |
| ar1_sr1 | SGShift (BIC, spec.) | 0.774 | 172.1 |
| ar1_sr1 | SGShift (BIC, misspec.) | 0.744 | 139.7 |
| ar1_sr1 | SGShift (lambda-free path) | 0.771 | 172.8 |
| ar1_sr1 | slope-change z | 0.801 | 26.9 |
| ar1_sr0.25 | PermuCATE (FSDS) | 0.502 | 1.6 |
| ar1_sr0.25 | SGShift (BIC, spec.) | 0.745 | 97.2 |
| ar1_sr0.25 | SGShift (BIC, misspec.) | 0.636 | 50.6 |
| ar1_sr0.25 | SGShift (lambda-free path) | 0.741 | 106.4 |
| ar1_sr0.25 | slope-change z | 0.631 | 4.2 |

Paired differences, PermuCATE minus competitor (15 replicates, 95% t-interval):

| setting | metric | vs SGShift path | vs slope-change z |
|---|---|---|---|
| x1 | AUC | -0.256 [-0.288, -0.224] | -0.287 [-0.313, -0.260] |
| x1 | AUPRC lift | -170.585 [-190.468, -150.702] | -24.727 [-31.366, -18.089] |
| x0.25 | AUC | -0.239 [-0.279, -0.199] | -0.129 [-0.168, -0.090] |
| x0.25 | AUPRC lift | -104.863 [-120.945, -88.781] | -2.656 [-4.401, -0.910] |

Reading: here AUPRC is not low for the L1 methods, because a linear working model is exactly right. The slope-change z has the highest AUC at x1 but a far lower AUPRC than SGShift: its AUPRC lift is 0.16 of SGShift's. A plausible reason is that marginal slope changes also fire on the AR(1) neighbours of drifting columns while the multivariate fit separates them (not tested here: scores were not saved).
PermuCATE with random-forest outcome models cannot learn a 75-sparse linear signal in 15000 columns at n = 750, so its importance is uninformative (same failure as in the first DGP).
Taken with Section 4, SGShift is at or above PermuCATE in both DGPs; the margin is small when the drift is non-linear and weak, and very large when it is linear.

## 4c. Third DGP: highly non-linear drift (Fig. 5)

Same AR(1) design, signal-set size (75), drift-set size (38), n, p and replicates as 4b, but each signal column enters through an oscillating term amp*cos(w x + phi), w = 2 or 3
(nearly orthogonal to x and x^2) plus random pairwise products. Drift in half of the signal columns is a phase flip or a frequency change (2 <-> 3), and the products involving a drifting column are removed,
so the marginal linear and quadratic slopes barely move. Settings `nl_sr1`, `nl_sr0.25`, `nl_sr4` in `paired_attribution.py` (the x4 setting is added because nothing is visible at x1).

![localisation nonlinear](fig5_localisation_nonlinear.png)

| method | AUC x0.25 | AUC x1 | AUC x4 | AUPRC lift x0.25 | AUPRC lift x1 | AUPRC lift x4 |
|---|---|---|---|---|---|---|
| PermuCATE (FSDS) | 0.505 | 0.497 | 0.512 | 1.2 | 1.7 | 3.7 |
| SGShift (BIC, spec.) | 0.498 | 0.505 | 0.530 | 1.1 | 1.3 | 2.1 |
| SGShift (BIC, misspec.) | 0.501 | 0.502 | 0.520 | 1.2 | 1.1 | 1.9 |
| SGShift (lambda-free path) | 0.499 | 0.504 | 0.532 | 1.1 | 1.2 | 2.1 |
| slope-change z | 0.514 | 0.542 | 0.592 | 1.2 | 1.5 | 4.6 |

Paired differences, PermuCATE minus competitor (15 replicates, 95% t-interval):

| setting | metric | vs SGShift path | vs slope-change z |
|---|---|---|---|
| x0.25 | AUC | +0.006 [-0.022, +0.034] | -0.009 [-0.043, +0.025] |
| x0.25 | AUPRC lift | +0.100 [-0.049, +0.249] | -0.017 [-0.177, +0.144] |
| x1 | AUC | -0.007 [-0.029, +0.015] | -0.045 [-0.078, -0.012] |
| x1 | AUPRC lift | +0.451 [-0.509, +1.412] | +0.185 [-0.601, +0.971] |
| x4 | AUC | -0.020 [-0.051, +0.011] | -0.080 [-0.133, -0.027] |
| x4 | AUPRC lift | +1.604 [-0.628, +3.836] | -0.939 [-3.511, +1.632] |

Reading: with oscillating, nearly marginal-free drift at n = 750 and p = 15000, no method has usable power to localise; AUPRC lift is at most about 5x chance for every method, in line with the low-AUPRC expectation.
PermuCATE is not distinguishable from SGShift (all intervals include 0 on AUPRC; AUC differences within about 0.03), and the slope-change z is the only method with a consistent, small AUC gain at x1 and x4.
Its edge is probably the quadratic term catching part of the frequency-2 change; this was not isolated. Untested here: larger n, a flexible non-linear screen, and tuned outcome models.

## 5. Dominant drift features (`results/dominant_features_scan.txt`)

| setting | retained (lin screen): dominant / weak | retained (+ non-linear screen): dominant / weak | AUC of simple z: dominant / weak |
|---|---|---|---|
| no dominance, x1 | 0.13 / 0.10 | 0.27 / 0.17 | 0.60 / 0.64 |
| 5 features x5, x1 | 0.60 / 0.06 | 0.77 / 0.10 | 0.81 / 0.57 |
| 5 features x10, x1 | 0.67 / 0.06 | 0.83 / 0.06 | 0.84 / 0.52 |
| 5 features x5, x0.25 | 0.53 / 0.06 | 0.73 / 0.09 | 0.69 / 0.53 |
| 5 features x10, x0.25 | 0.60 / 0.06 | 0.80 / 0.05 | 0.72 / 0.50 |

Caveat: a large loading itself implies a large marginal signal, so retention of dominant features is partly mechanical.

## 6. Ceiling of any within-set ranker (`results/within_set_ceiling.txt`)

Given the oracle candidate set, the simple |z| ranker reaches AUC 0.632 / 0.570 / 0.515 at shift x1 / x0.25 / x0.0625. This bounds what a second stage can gain at these sample sizes.

## 7. Other benchmark families (summaries kept in their own files)

* Messy DGP at p/n = 20 and 100 (concept plus covariate shift on 10% of features): covariate-shift detectors (FSL-Net, DataFix, domain RF) reach AUC 0.74 to 0.75 at p/n = 20 because the shift is also marginal;
  PermuCATE, LOCO-R and SGShift stay near 0.50 to 0.53 (`ultrahigh_dim_summary.md`). Under pure concept drift (quant formulation) every method is at 0.50 by p/n >= 4 (`quant_concept_pn_scan.md`).
* Real X with injected drift (TDSRec, PBMC3k, Isolet, MNIST, HAR, Bioresponse): PermuCATE 0.03 to 0.07 AUC below SGShift and z pooled; AUPRC vs SGShift not distinguishable (`results/realx_summary.md`, `results/tdsrec_report.md`).
* Natural TDSRec day-to-day drift (click label): no detectable concept drift, no method beats random feature removal (`results/tdsrec/natural/summary.md`).

## Scope and limits

* Single DGP family (sparse weak non-linear drift on Gaussian-copula X), 5 to 30 replicates per cell; the grid and the non-linear run are toys, not a theorem.
* The generic non-linear screen (finer-bin NIS, distance correlation) was only run in the messy p/n=10 setting (`screening_messy/summary.md`, DC-SIS recall 0.33 vs conditional SIS 0.52), not in the full grid.
* Online-adaptation benchmarks (TDSRec) were not run and are outside this report.

## Sources

`detect_weak_shift/n750/results.csv`, `screening_fsds/grid/grid_{{small,large}}.csv`, `screening_fsds/fsds_p10000_decomp/*.csv`,
`paired_attribution_ap/results.csv`, `paired_attribution_ar1/results.csv`, `paired_attribution_nl/results.csv`, `dominant_features_scan.txt`, `within_set_ceiling.txt`, `screening_messy/summary.md`, `ultrahigh_dim_summary.md`, `quant_concept_pn_scan.md`.
