# Part 6 weighting and window length

[Example](../../examples/run_rf.py) · [Registry](../../../../python/benchmark_config.py) · [Weights and intervals](weighting.csv) · [Matched weight run](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53245659031) · [Registry replay](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53246212698)

| One change per fit | Early RMSPE | Late RMSPE | Early MAE (bp) | Late MAE (bp) |
|---|---:|---:|---:|---:|
| Duration, equal pressure, weighted RF | 0.26417 | 0.25049 | 9.55 | 8.84 |
| Omit RF sample weights | 0.33129 | 0.31137 | 9.04 | 8.40 |
| Equal visible quote segments | 0.26491 | 0.24976 | 9.55 | 8.82 |
| Volume-weighted pressure | 0.26420 | 0.25032 | 9.55 | 8.84 |

All four fits use the same 96-tree parameters and seed 20270101. The same 10,712 test keys and 766 time IDs are used in both views. The analysis script reports alternative minus default RMSPE and a paired time-ID bootstrap interval over 5,000 draws. The registry version reproduced the default predictions on every test key. The optional RF_CONFIG parameters select the 96-tree specification. The registry retains its original defaults when these parameters are omitted.

Book weights apply to level features. Each quote segment is bounded by updates and the 30-second bar edges. Pressure weights affect only mean pressure and mean signed pressure among matched trade seconds. Relative-error RF weights use the inverse square of the training target scaled by the squared training median. The better RMSPE comes with higher MAE in both windows.

## Same-key sensitivity check for the earlier OOD study

[Earlier attribution](../three_windows/README.md) · [Input ZIP](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53172642111/artifacts/18414796361) · [Reproduction script](../../ci/same_keys.py)

This supplementary domain classifier uses the earlier 19 transaction-based features, 51,505 shared keys, 10,319 test keys, 766 test time IDs and the identical A window at seconds 1–100. Only the C window length changes. The local check used scikit-learn 1.8.0 and float32 inputs. It fits the separate domain classifier from the OOD analysis. It does not rerun the attribution methods.

| C seconds | Domain AUC | Mean A flow imbalance | Mean C flow imbalance |
|---|---:|---:|---:|
| 301–400 | 0.52953 | 0.46851 | 0.47422 |
| 301–599 | 0.83867 | 0.46851 | 0.30215 |

Window length substantially affects domain separability even after matching keys. Longer spans also contain later market observations. An AUC difference alone cannot establish a change in the conditional target relationship.
