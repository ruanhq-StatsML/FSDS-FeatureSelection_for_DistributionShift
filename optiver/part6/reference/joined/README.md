# What do quotes add in bars without trades?

The two views use the first or last 300 seconds of the same observed interval. Both predict the same next-window volatility. For all deltas below, positive means lower test RMSPE with the full joined data.

![Two paired estimates for each model and view](changes.svg)

With the original seed, the dual encoder improved from 0.27581 to 0.25830 in the first half and from 0.25826 to 0.24183 in the second. In the comparison that only restores features in no-trade bars, the reductions were 0.00557 and 0.00378. Across the three seeds these reductions averaged 0.00429 and 0.00426. All 18 paired model, view and seed comparisons favored the full inputs.

## Frozen comparison

| Model | 300 s | Original | Masked | Full | Original − full | Masked − full | 95% interval for masked − full |
|---|---|---:|---:|---:|---:|---:|---:|
| RF, registry | First | 0.36030 | 0.33717 | 0.32540 | +0.03490 | +0.01177 | [+0.00862, +0.01489] |
| RF, weighted | First | 0.28711 | 0.27141 | 0.26417 | +0.02294 | +0.00724 | [+0.00473, +0.00962] |
| Transformer + iTransformer | First | 0.27581 | 0.26387 | 0.25830 | +0.01751 | +0.00557 | [+0.00430, +0.00685] |
| RF, registry | Last | 0.33769 | 0.31462 | 0.30447 | +0.03322 | +0.01015 | [+0.00623, +0.01399] |
| RF, weighted | Last | 0.27353 | 0.25689 | 0.25049 | +0.02304 | +0.00641 | [+0.00369, +0.00900] |
| Transformer + iTransformer | Last | 0.25826 | 0.24561 | 0.24183 | +0.01642 | +0.00378 | [+0.00213, +0.00539] |

The original run uses the trade-based panel from Part 6. Both new arms count boundary trades, average quote levels over time and compute book movements on all available quote updates. These changes also affect bars containing trades. The two new arms differ only in the explicit quote features of bars with available quotes and no trade.

The masked arm sets four movement channels (mid RV, peak absolute WAP move, absolute mid path, net mid move) to zero and six state channels (depth, spread, mean absolute and signed imbalance, absolute WAP bias and depth loss) to missing. Fit-only medians by 30-second slot and channel fill missing entries in each arm. All models are refitted, including the neural network's train-only scaling. Adjacent active bars can still use past quotes. This measures incremental predictive value under this preprocessing pipeline. It does not identify a causal effect of quote changes.

## Conditioning on trading activity

| 300 s | Test histories | At least one bar with quotes and no trade | Such bars | Bars with neither input |
|---|---:|---:|---:|---:|
| First | 10712 | 5763 | 14797 | 0 |
| Last | 10712 | 5811 | 15343 | 15 |

| Model | 300 s | No such bar | At least one | One or two | Three or more |
|---|---|---:|---:|---:|---:|
| RF, registry | First | +0.00900 | +0.01376 | +0.02257 | +0.00290 |
| RF, weighted | First | +0.00152 | +0.01155 | +0.00795 | +0.01630 |
| Transformer + iTransformer | First | +0.00190 | +0.00835 | +0.00378 | +0.01434 |
| RF, registry | Last | +0.00957 | +0.01066 | +0.01847 | +0.00196 |
| RF, weighted | Last | +0.00275 | +0.00907 | +0.00284 | +0.01652 |
| Transformer + iTransformer | Last | +0.00089 | +0.00590 | +0.00279 | +0.00967 |

Cells show masked minus full RMSPE. Membership is determined separately in each view, prior to looking at errors. Even the no-silence subgroup can change because it shares fitted models and preprocessing with the other groups. The last two subgroups partition histories with at least one such bar.

The dual encoder benefited most in the group with at least three no-trade bars containing quotes. The first-half estimate was +0.01434 (95% interval +0.01033 to +0.01829, n = 2,293). The second-half estimate was +0.00967 (+0.00435 to +0.01456, n = 2,411). These are exploratory comparisons. The registry RF did not show the same pattern.

The [exploratory breakdown](silent_subgroups.csv) also distinguishes histories in which at least one no-trade bar contains a mid-price movement from histories with quotes in no-trade bars but no such movement. Run [the subgroup script](../../ci/silent_subgroups.py) with the joined-bars ZIP and the joined-vs-original ZIP. These groups describe where errors changed. Separating individual channels would require additional ablations.

## Sensitivity of masked minus full to training randomness

| Model | 300 s | 20270101 | 20270102 | 20270103 | Mean |
|---|---|---:|---:|---:|---:|
| RF, registry | First | +0.01177 | +0.01136 | +0.01184 | +0.01166 |
| RF, weighted | First | +0.00724 | +0.00790 | +0.00718 | +0.00744 |
| Transformer + iTransformer | First | +0.00557 | +0.00373 | +0.00355 | +0.00429 |
| RF, registry | Last | +0.01015 | +0.01014 | +0.01033 | +0.01020 |
| RF, weighted | Last | +0.00641 | +0.00732 | +0.00710 | +0.00694 |
| Transformer + iTransformer | Last | +0.00378 | +0.00461 | +0.00439 | +0.00426 |

The first seed reproduces the historical settings. The two additional paired seeds check sensitivity to initialization and tree sampling using the same frozen data. The reported 95% percentile intervals condition on the models fitted with the first seed. They use 5,000 paired bootstrap draws of the 766 test time IDs with all available stocks retained in each selected ID. They exclude training uncertainty and use no multiplicity adjustment.

## Reproduction

- The frozen cohort contains 14 stocks and 53,547 stock/time pairs. The training, validation and test sets have 37,479, 5,356 and 10,712 observations, respectively. All stocks in each time ID stay together. This is a grouped holdout with anonymous time IDs. Chronological ordering is unknown.
- Each input has 10 clock-time bars and the original 21 features. The extra full-book WAP RV column and the two data-availability flags are excluded. The registry forest uses 150 trees. The weighted forest uses 96 trees and inverse-squared-target weights. The two attention branches are concatenated before the regression head. Validation selects the epoch among five candidates.
- [Joined data run](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53238038148) · [Frozen inputs](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53160564651) · [Historical model code](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/blob/23bf14e53416fe0b2ea5c466525771e25010b9ba/optiver/part6/src/timeseries_config.py)
- [Training code](../../ci/replay_joined.py) · [Paired comparison](../../ci/compare_joined.py) · [Run and downloadable predictions](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53238768487)
- [Score changes](comparison.csv) · [Seed sensitivity](seeds.csv) · [Coverage](coverage.csv) · [Subgroups](subgroups.csv) · [First vs last](timing.csv) · [Training scores and epochs](fits.csv)

The Actions workflow requires the pinned input artifacts. Aggregate tables are retained here independently of artifact expiry.
