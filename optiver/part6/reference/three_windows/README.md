# Optiver — Can an execution desk reuse an early-window volatility model?

On 14 stocks the frozen early model has **14.94 bp RMSE** when given late-window inputs. A forest fitted to late windows has **13.82 bp RMSE** on those same keys. The early forest itself scores 16.93 bp on early inputs. The comparison with early data asks about deterioration. The comparison between two models on late data asks about potential gains from retraining.

| Contrast | Domain AUC | Equal-duration AUC | CFPerm leader | Stocks flagged by RFPerm | FSDS features after correction |
|---|---:|---:|---|---:|---:|
| A → B | .767 | .509 | Trade-second WAP RV | 0/14 | 0/19 |
| B → C | .694 | .515 | Trade-second mid RV | 0/14 | 0/19 |
| A → C | .843 | .530 | Trade-second mid RV | 0/14 | 0/19 |

## What a trader can observe

The C models use seconds 301–599 for a forecast of the next bucket. The following rows are held-out observations with high predicted volatility. High and low refer to per-stock development medians. A volume proxy is the average traded size per second, including seconds without a trade in the denominator. Pressure is the mean of trade size divided by the previous second's combined top bid and ask depth over trade seconds.

| Pressure | Volume rate | Count | Median displayed depth | Median pressure | Mean subsequent RV (bp) |
|---|---|---:|---:|---:|---:|
| Low | Low | 973 | 217 | .44 | 49.15 |
| Low | High | 1,092 | 282 | .52 | 52.07 |
| High | Low | 834 | 183 | .94 | 50.15 |
| High | High | 2,690 | 270 | .97 | 62.47 |

Two cohorts have similar pressure but different absolute liquidity. A desk could use the time remaining and expected volume to set a participation target, then use ask-side depth, spread and replenishment to size child orders. These descriptive groups differ on other variables. Volume rate does not measure share turnover. The data contain neither float nor the desk's own fills. These results cannot establish realized savings or the effect of changing an order.

## Reading the output

- [Summary](summary.csv) compares one-sided RFPerm, held-out domain AUC, model transfer and retraining. The gain is frozen MSE minus refit MSE in bp² with conditional, time-clustered 95% intervals. The same fitted C models appear in AC and BC.
- [Attribution](feature_attribution.csv) includes OOD pooled weights, RF domain weights, MMD-LOCO, conditional permutation PO scores, CFPerm excess relative to swaps and FSDS CD-LOCO. The ranks use the named scores separately. Do not compare their numerical magnitudes across methods.
- [Subsets](subset_attribution.csv) is a complete grid of 1,710 contrasts. Each subgroup uses the within-stock development median of the average of both views. The joint screen means high pressure and low depth versus the complement. These are retrospective strata. A real-time strategy must use only the currently available view.
- [Policy groups](policy_groups.csv) uses the current view alone and divides observations by training OOB prediction, pressure and volume rate medians for each stock. A value of 1 means at or above that threshold. Rows marked all pool the two volume groups. Spread and future RV are in bp. Depth, pressure and volume rate are medians.
- [Native RFPerm](rfperm.csv) contains 84 individual tests. [Native post-hoc splits](native_posthoc.csv) are exploratory development-set comparisons using the leading OOD driver. Their intervals capture variation over repeated permutations only.
- CSVs here use the precision emitted in the job logs. A printed zero for a very small probability can reflect rounding. The [verified artifact](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53173581349/artifacts/18415123311) includes full-precision attribution tables and stock-specific thresholds.

## Protocol and interpretation

Only the 600-second copies were used. Trade seconds 1–100, 101–300 and 301–599 give 52,697 common stock-time keys, including 10,558 test keys. Equal-span controls use 1–100, 101–200 and 301–400 with 51,505 common keys and 10,319 test keys. The control changes both observed coverage and eligibility. All three views of a key have the same target. The split reserves 766 time IDs across stocks and does not establish calendar-time ordering. No future RV or target-derived inputs enter the design.

The 19 features remove maxima and the 60-second tail. Volume, orders and path length are rates. RV and signed net movement are scaled by the square root of 100 divided by the span. Trade-second RV excludes quote-only seconds. Flow imbalance is the absolute signed volume divided by total volume. Its mean changes from .475 to .308 in AC and from .469 to .474 in the equal-span check. Cancellation of signed volume over longer spans is one possible explanation.

1. The upstream OOD wrapper runs on 64 disjoint development blocks, weighted by matched key counts. Its train/test split is grouped by time ID. A squared-distance kernel shortcut is checked against the upstream implementation. There are 20 conditional permutations. A separate holdout forest measures domain AUC.
2. The paired CFPerm adapter fits 48-tree causal forests with grouped nuisance folds on development IDs. It swaps entire time IDs 99 times in the main analysis and 19 times in the control. Reference tails describe these swaps. Temporal ordering and unequal information sets limit exchangeability.
3. FSDS uses grouped CD-LOCO. Held-out per-pair scores average the two sides. The supplementary Ridge importance is the squared-loss increase from a within-stock independent development donor, integrated analytically. Delta VIMP compares later versus earlier importance. Delta X measures raw changes. Clustered z tests use Bonferroni correction separately by method and design across 57 feature or 285 subset comparisons. Intervals are pointwise and conditional on trained models. The controls share data with the primary analysis.
4. No FSDS feature or subset survived adjustment. The supplementary change in spread importance for the high versus low trade-second WAP RV strata was +84.06 bp² in AC and +100.27 bp² at equal span. The analogous wide versus narrow spread contrast was +84.49 and +99.99 bp². Neither quantity measures trading costs. The high-pressure plus low-depth subset showed no corrected Ridge importance shift.
5. Native RFPerm compares training OOB errors with new-window errors on disjoint test IDs separately by stock. The R package uses 150 trees. There are 4,999 permutations with a plus-one reference and Holm adjustment across 14 stocks per contrast. It tests for an increase. The frozen-versus-refit comparison uses paired test cases and has a different estimand.

## Short live demo

Download the [prepared inputs](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53172642111/artifacts/18414796361) while the artifact is available. Unzip into `data/`. With pandas and pyarrow, convert the two files to CSV once.

```python
import pandas as pd
for view in ["A", "C"]:
    d = pd.read_parquet(f"data/main_{view}.parquet")
    d.to_csv(f"data/main_{view}.csv", index=False)
```

Run the author's R package on stock 96 with disjoint development and test time IDs. The live example uses fewer permutations for speed. The complete study uses 4,999.

```r
library(RFPerm)
make_batch <- function(view, test) {
  d <- read.csv(paste0("data/main_", view, ".csv"))
  d <- d[d$stock_id == 96 & (d$split == "test") == test, ]
  X <- d[setdiff(names(d), c("time_id", "stock_id", "split", "target"))]
  data.frame(X, Y = 1e4 * d$target)
}
set.seed(20270197)
p <- RFPerm::perm_oobtest(make_batch("A", FALSE), make_batch("C", TRUE),
                          B = 499L, scaling = FALSE)
print(p)
```

## Reproduction

- [Data audit](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53172642111) and [batch construction](../../ci/three_inputs.py)
- [RFPerm run](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53173723861) and [native package call](../../ci/three_rf.R)
- [OOD wrapper](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53173100668) and [grouped wrapper code](../../ci/three_ood.py)
- [CFPerm](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53172782757) and [swap refits](../../ci/three_cf.py)
- [FSDS](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53172976280) and [held-out localization](../../ci/three_fsds.py)
- [Validation](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53173581349) and [validation script](../../ci/three_report.py)
