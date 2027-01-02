# Same-bar stock attention on 14 stocks

[Training script](../../ci/aligned_benchmark.py) · [Model](../../../../python/aligned_attention.py) · [Run](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53224224009) · [Scores](scores.csv) · [Paired contrasts](deltas.csv)

Each forecast uses one history of 10 fixed 30-second bars with 21 factors. Both views predict the same next 10-minute target. For every time ID and bar, four attention heads mix the active stock tokens. The adapter adds its output to the original factors. Per-stock time and variable encoders then predict once at window close. The model does not use an explicit stock embedding.

| Variant | Early RMSPE | Late RMSPE | Early MAE (bp) | Late MAE (bp) |
| --- | ---: | ---: | ---: | ---: |
| Dual encoder, grouped batches | 0.27574 | 0.25786 | 10.11 | 9.13 |
| Same adapter, self only | 0.27555 | 0.25838 | 10.16 | 9.11 |
| Same adapter, active stock peers | 0.26315 | 0.24911 | 9.44 | 8.99 |

Cross-stock mixing reduced RMSPE by 4.50% early and 3.59% late relative to the 24,950-parameter self-only control. The control has the same weights at initialization and same adapter structure. With self-only attention, the softmax has a single possible key. Both variants use the same time-group batches and the same validation rule. The 19,329-parameter plain dual encoder was also retrained with grouped batches. Earlier results using shuffled individual histories need not match exactly.

The supervised split retained 37,479 train, 5,356 validation and 10,712 test pairs per view, grouped by time ID. A batch contains 18 whole time IDs. The run used seed 20270101, five epochs, AdamW at 0.002 and validation RMSPE checkpoint selection. This was a random grouped holdout. The results do not establish chronological generalization, the cause of co-movement or the value of each pair of stocks.

A negative delta in deltas.csv favors cross-stock mixing. The 95% percentile intervals use 2,000 paired resamples of the 766 test time IDs. They treat time IDs as exchangeable units and condition on the fitted models. They omit seed and retraining uncertainty.

## Alignment audit

Bar boundaries match across stocks. To keep one-step inputs inside the view, the first bar uses seconds 1 to 29 or 301 to 329. All subsequent bars retain 30 possible seconds each. The source contains trade-second features. Zero active share cannot establish whether quotes were available. Those bars skip stock mixing and keep their own imputed features. The fixed stock order excludes 106. Input, output and split alignment are explicit, including checks against the frozen reference keys.

Features eligible for peer attention are derived independently for each view. The early model never uses late-window activity to determine which stocks a query may attend to. The supervised cohort still requires usable history in both views, so estimates are conditional on that original cohort. Of the 10,724 possible test positions, early has 7 context-only stocks and 5 missing stock histories, late has 5 context-only and 7 missing. Each split count is listed below.

```text
early fit (2681, 10, 14, 21) supervised 37479 peer_only 29 missing 26 empty_bar 54372
early validation (383, 10, 14, 21) supervised 5356 peer_only 3 missing 3 empty_bar 7377
early test (766, 10, 14, 21) supervised 10712 peer_only 7 missing 5 empty_bar 15004
late fit (2681, 10, 14, 21) supervised 37479 peer_only 24 missing 31 empty_bar 56055
late validation (383, 10, 14, 21) supervised 5356 peer_only 3 missing 3 empty_bar 7767
late test (766, 10, 14, 21) supervised 10712 peer_only 5 missing 7 empty_bar 15456
```

## Run with local inputs

From the repository root, supply the original Part 6 feature shards in input/ and the frozen early.parquet, late.parquet and time_split.csv in data/. These inputs can also be prepared locally with optiver_attribution.dataset.prepare and the original train.csv.

```bash
PYTHONPATH=python:optiver/part6/src python optiver/part6/ci/aligned_benchmark.py --view both
```
