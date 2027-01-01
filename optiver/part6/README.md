# Optiver Window Attribution

**Does moving the observation window closer to the forecast improve volatility prediction? Which features carry that difference?**

This is a reproducible study of 14 instruments from the Optiver realized volatility training data. The project has a data contract, a command-line pipeline, installable Python APIs, held-out explanations and separate distribution-shift diagnostics. All runtime inputs are local.

## Results at a glance

| Forecast using | Test keys | RMSPE ↓ | MAE, bp ↓ |
| --- | ---: | ---: | ---: |
| Stock-specific constant, estimated on training rows | 10,712 | 0.46952 | 20.39 |
| First 300 seconds | 10,712 | 0.26996 | 9.99 |
| Last 300 seconds | 10,712 | 0.25817 | 9.14 |

On this fixed grouped holdout, the late view improves RMSPE by **4.37% relative**. The 95% paired time-cluster interval for late minus early RMSPE is [−0.01700, −0.00631]. Both views predict the same next ten minutes. The later view ends closer to the target. This comparison alone cannot establish concept drift.

![Forecast diagnostics](figures/01_forecast.png)

## Install and run

Tested on Python 3.12. In the checkout or unpacked source folder, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[drift,plots,test]'
python -m pytest -q
optiver-attr --help
```

Use the original 14 Part 6 Parquet files and the original competition train.csv. The full raw market data and labels are excluded from the source distribution. For a complete local run

```bash
P6="$HOME/Downloads/optiver-features-6"
optiver-attr run --input "$P6" --labels "$P6/train.csv" --output results
```

For a quicker walkthrough, run individual stages and reuse their outputs. The four baseline views run independently.

```bash
optiver-attr prepare --input "$P6" --labels "$P6/train.csv"
optiver-attr fit --view all
optiver-attr audit
optiver-attr cfperm --permutations 99
optiver-attr fsds
optiver-attr report
```

The source release contains a small smoke test for each key invariant. The optional CFPerm run requires CPU time for 100 causal forest fits. Data preparation checks the SHA-256 digest of each expected Part 6 file using the packaged manifest. For a new universe, supply a new data adapter, re-establish the split and update the cohort checks.

## Study design

1. Use stock IDs 96–105 and 107–110. Key the target by (stock_id, time_id). The 600-second prefix holds one record per eligible trade second. Do not concatenate the 200-, 400- and 600-second replicas.
2. Construct two 300-second views. Each view drops its first second because a lagged quote would fall outside the view. Eligible times are 1–299 and 301–599. All 22 features are re-aggregated separately. No stored forward RV, RV ratio, trailing pre-window RV or rolling column enters these forecasts. No stock or time ID is fed to XGBoost.
3. Intersect valid keys for identical targets. Of 53,619 labeled keys, 53,547 have both views. A deterministic permutation of 3,830 distinct time IDs assigns 2,681 / 383 / 766 IDs to train / validation / test. This gives 37,479 / 5,356 / 10,712 paired keys. All stocks and both views of one time ID stay together. This is a grouped holdout. The anonymous IDs do not guarantee chronology.
4. Fit separate XGBoost regressors in basis points. Sample weights proportional to 1/y² target the squared percentage error. Validation determines the tree count. Report test RMSPE, MAE in bp and RMSE in bp. Prediction files store the original target units. The comparison uses 3,000 bootstrap draws of entire time IDs, conditional on this split and the fitted models.
5. Use 12 permutations per feature, fixed donor schedules within each view and identical keys in both views. Exact XGBoost TreeSHAP contributions sum to the raw prediction including its base value. The test covers local additivity.

![Held-out importance](figures/02_importance.png)

## Why the permutation baseline matters

| Donor pool | WAP trade RV | Spread | Joint pressure block |
| --- | ---: | ---: | ---: |
| Other times, same stock | 0.17024 | 0.14911 | 0.00106 |
| Other stocks, same time ID | 0.04145 | 0.13460 | 0.00084 |
| All held-out rows | 0.19954 | 0.23189 | 0.00124 |

Values are increases in late-view RMSPE. Within-stock shuffles preserve the empirical distribution by security but disrupt common market timing. Within-time shuffles preserve the contemporaneous cross-section but move values across securities with different liquidity scales. Global shuffles break both. All three can create off-support combinations. None identifies a causal effect. SHAP attribution also depends on correlations among predictors.

![Donor pools](figures/03_permutation.png)

A common donor row moves all four pressure features together. Retraining after removing mean, signed and peak pressure and the high-pressure fraction changes late RMSPE by **−0.00084** [−0.00157, −0.00011]. This exploratory ablation was added after seeing model results. The small improvement is conditional on one split, one seed and a retuned tree count. The remaining features include depth and volume. A model can rely on pressure while alternatives recover similar information.

## Two distinct shift diagnostics

![Paired shift attribution](figures/04_shift.png)

The implementation adapts the author's [CFPerm source](https://github.com/ruanhq-StatsML/CFPerm/blob/eef77b2e27f3ec011dd11bc118ed29e5c976c406/Python/src/CFPerm_alternative_utils.py) and [FSDS concept-drift module](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/blob/c3a7f8155354966913d0281560eabfd5bd32b98b/python/gen_fsds/conceptdrift.py). Adaptations are checked into drift.py. These analyses use labels for attribution only and never feed back into the fitted prediction pipeline.

- **CFPerm** stacks the two views, repeats each key's outcome, and uses a window indicator. A 48-tree CausalForestDML with a random forest outcome nuisance and logistic propensity model uses three grouped nuisance folds. The model is refit on 99 assignment perturbations. Each time ID receives one swap flag shared by all its stocks. The plus-one tail and max-reference tail are descriptive. The two views have unequal lead times, so exchangeability may fail. The largest excess normalized importance was max_move (0.402 observed, 0.185 swap mean). This does not imply a causal effect.
- **FSDS CD-LOCO** trains outcome and propensity nuisances on group A, learns a doubly robust pseudo-outcome regression on group B, then compares squared loss on group C with each feature removed and refitted on B. The A/B/C sets contain 42,838 / 42,832 / 21,424 stacked rows. The baseline nuisance functions are held fixed in feature-removal fits. The top three point estimates were net_move, volume and peak_pressure. Sampling uncertainty is large. The cluster standard errors are conditional on fixed fits, and the feature-specific forest seeds also introduce variation.

## 200-second reproduction

The original notebook sorted the 200-second view by stock and time ID, then retained the first half of the rows. This leaves 609,734 rows covering stocks 96–100 and part of 101. The last key (101, 29676) is incomplete.

- **posted** keeps the ten columns whose names contain future. They can use returns after the trade second, bounded by the 200-second prefix. Use only as a diagnostic at prefix close. Test RMSPE is 0.32134 per trade row and 0.29055 after averaging predictions within each of 4,534 keys.
- **clean200** removes the incomplete key and aggregates the 22 descriptive features without forward columns. Test RMSPE is 0.27251 on the same 4,534 test keys. These 200-second results cover a different stock subset from the 300-second study.

## Code map

| File | Responsibility |
| --- | --- |
| src/optiver_attribution/dataset.py | Input integrity, local aggregation, support and paired keys |
| src/optiver_attribution/model.py | Weighted XGBoost, permutation VIMP, exact TreeSHAP |
| src/optiver_attribution/audit.py | Donor sensitivity, block ablation, paired bootstrap and reload checks |
| src/optiver_attribution/drift.py | Grouped CFPerm, FSDS CD-LOCO |
| src/optiver_attribution/report.py | Figures, multi-page PDF and comparisons |
| tests/ | Group separation, edge cases and prediction consistency |

All results are retrospective. The most useful next validation would be an independently dated market sample. The scores do not establish live trading performance.
