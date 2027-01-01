# Optiver • Time and feature attribution

**Which 30 seconds of a stock's trading history contributed to its volatility forecast?**

This package fits two random forests to the same 53,547 stock-bucket targets for 14 stocks. Each forest sees ten 30-second bins with 21 signals per bin. A single prediction has a 10 × 21 matrix of signed TreeSHAP values. A second decomposition treats an entire bin as one player. Both reconcile to the fitted prediction in basis points.

![Time contributions](figures/rf_time.png)

[Held-out results](reference/) · [Forest implementation](src/optiver_attribution/forest.py) · [Whole-bin Shapley](src/optiver_attribution/time_groups.py) · [Verified build and run](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53163007073)

The [30-day build artifact](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53163007073/artifacts/18411680136) includes the wheel, standalone source ZIP, fitted models and signed local attribution matrices. Sign in to GitHub to download the artifact. For a clean portfolio repository, extract only the inner source ZIP. It contains code, tests, figures and summary tables.

## Extend an existing ModelRegistry

The single [timeseries_config.py](src/timeseries_config.py) module accepts a configured model factory or its exported dictionary. Keep your existing model implementation and configuration local. To combine the two sets of entries without editing either file, use

```python
from benchmark_config import MODEL_REGISTRY as original
from timeseries_config import ModelRegistry, train

MODEL_REGISTRY = ModelRegistry(original).as_r_style_dict()
rf = MODEL_REGISTRY["rf_regressor"]       # existing tabular RF
seq = MODEL_REGISTRY["itransformer"]      # multivariate sequence, scalar target

rf_fit, rf_pred = train(rf, X_tab_train, y_train, X_tab_test)
seq_fit, pred = train(seq, X_train, y_train, X_test, epochs=5, loss="rmspe")
more = seq["predict"](seq_fit, X_new)
```

If your benchmark_config.py already creates ModelRegistry(**config) from the local model_registry_class module and calls as_r_style_dict(), you can instead replace its registry import with `from timeseries_config import ModelRegistry, train`. The wrapper delegates the original constructor arguments to that module.

The merged registry adds 12 scalar regression adapters. It keeps `rf_regressor` for the original tabular RF and calls the sequence RF `ts_rf_regressor`. A direct merge rejects name collisions. When a trusted Python file is used as the source, existing keys take precedence and a conflicting new key gets the prefix `scalar_`.

```python
from timeseries_config import ModelRegistry, train

# This runs the trusted local file with its own imports and dependencies.
models = ModelRegistry.from_file("model_registry_timeseries(2).py").as_r_style_dict()
print(sorted(models))
fit, pred = train(models["patchtst"], X_train, y_train, X_test,
                  patch_len=4, stride=2, epochs=5, loss="rmspe")
```

The file may expose a `ModelRegistry` factory, `default_model_registry`, or an exported dictionary. Existing multi-horizon forecasters and online detectors retain their own target, calibration and output conventions. For example, a native `patchtst_forecaster` can coexist with `patchtst`, which predicts a single scalar from a multivariate history. The loader executes Python code on your machine, so only pass a trusted module.

## Run a scalar time-series model

Use [timeseries_config.py](src/timeseries_config.py) with NumPy, PyTorch and scikit-learn, or install the checkout with `python -m pip install -e '.[timeseries]'`. The earlier 0.2.0 wheel predates this interface.

```python
from timeseries_config import TS_MODEL_REGISTRY, train

model0 = TS_MODEL_REGISTRY["patchtst"]
fitted, y_pred = train(
    model0, X_train, y_train, X_test, val=(X_val, y_val),
    patch_len=4, stride=2, loss="rmspe", epochs=5, seed=20270101,
)
y_next = model0["predict"](fitted, X_next)
```

| Standalone key | Method | Main settings |
| --- | --- | --- |
| `naive` | Last observed target | Use indices to select historical target values |
| `seasonal_naive` | Target one season ago | Supply period in bins and indices |
| `ts_ridge` | Ridge on a standardized, flattened panel | ridge_alpha |
| `rf_regressor` | Random forest on a flattened panel | ntree, n_jobs |
| `dlinear` | Moving-average trend and residual with separate linear projections | Positive odd kernel |
| `tcn` | Causal dilated temporal convolutions | kernel, layers, width, causal_attention, heads |
| `gru`, `lstm` | Recurrent encoders | width, layers |
| `transformer` | Attention over time bins | width, heads, n_layers, adapter_size, activation |
| `patchtst` | Shared patch encoder for each channel and a scalar regression head | patch_len, stride, width, heads, n_layers, adapter_size, activation, causal_attention |
| `itransformer` | Attention over channels | width, heads, n_layers, adapter_size, activation |
| `transformer_itransformer` | Concatenated time and channel representations | width, heads, n_layers, adapter_size, activation |

### Configure encoder depth and adapter width

```python
from timeseries_config import TS_MODEL_REGISTRY, train

model = TS_MODEL_REGISTRY["patchtst"]  # or transformer, itransformer, transformer_itransformer
config = dict(n_layers=2, adapter_size=16, activation="gelu")
fit, pred = train(model, X_train, y_train, X_test, **config)

# Keep the adapter fixed and select depth using the validation split.
fit, pred = train(model, X_train, y_train, X_test,
                  val=(X_val, y_val), loss="rmspe",
                  n_layers="logspace", adapter_size=16, activation="silu")
print(fit["n_layers"], fit["adapter_size"], fit["val_score"])
print(fit["search_results"])
```

- `n_layers` counts encoder blocks per axis. The old keyword `layers` is an alias. Supply only one of them. The default stays at one for reproducibility.
- With `adapter_size=16`, two linear maps project the hidden representation to 16 units and then one scalar, with activation and dropout in between. PatchTST shares the adapter across channels before its channel readout. Omitting the size preserves the original linear head.
- One `activation` controls the encoder feed-forward layers and the adapter hidden layer. Choose `gelu` (default), `relu`, `silu` or `tanh`. The output stays linear. Neither the attention softmax nor recurrent gates are changed.
- `n_layers="logspace"` uses `np.logspace(0, 3, num=4, base=2)`, yielding 1, 2, 4 and 8. For `adapter_size="logspace"`, the grid runs from a quarter of the model width to the full width in three steps (8, 16, 32 at width 32). You may pass a numeric list or NumPy array to either option. Grid entries are rounded and deduplicated. Two grids give a Cartesian product.
- More than one candidate requires `val=(X_val, y_val)`. Each fit starts with the same seed and training-only scaling. The lowest validation MSE or RMSPE determines the checkpoint and architecture. Ties prefer fewer trainable parameters and then fewer layers. Only the chosen model sees `X_test`. Set aside the validation and test time IDs before calling the registry.

### Two blocks or a depth search?

This [paired pilot](reference/ts_depth.csv) uses 14 stocks in the late window with 10 time bins and 21 features. Sampling whole time IDs from the frozen splits gave 5,372 fit, 1,342 validation and 2,684 test keys across 384, 96 and 192 time IDs. Medians and normalization use only the sampled training keys. Each candidate used three epochs, seed 20270101, width 32, four heads, a 16-unit adapter, GELU and RMSPE loss.

| Model | Validation at 2 | Best validation | Selected depth | Test at 2 | Test at selected depth |
| --- | ---: | ---: | ---: | ---: | ---: |
| transformer | 0.25463 | 0.25441 | 4 | 0.27693 | 0.27586 |
| itransformer | 0.30082 | 0.30082 | 2 | 0.31962 | 0.31962 |
| patchtst | 0.27460 | 0.27460 | 2 | 0.28965 | 0.28965 |

Lower RMSPE is better. Test scores are reported only for the fixed two-block model and the validation winner. With this budget, the four-block Transformer uses 35,809 parameters versus 18,721 for two blocks, with a 0.00107 difference in test RMSPE. Two blocks make a reasonable starting point. A single seed and short training schedule do not establish a generally optimal depth. These pilot scores use a smaller sample than the full benchmarks below.

[Panel verification](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53174663676) · [Comparison](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53174981389) · [Reproduction code](ci/ts_depth_check.py) · [Registry tests](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53174885884)

### Pass a batch of windows directly

Use `X[batch, sliding_window_size, n_dim]` in chronological order and one target per window. The registry infers the window length and channel count. All three scalar heads return one prediction per example. The calls below accept NumPy arrays or detached CPU tensors.

```python
from timeseries_config import train

fit_i, pred_i = train("itransformer", X_train, y_train, X_test)
fit_p, pred_p = train("patchtst", X_train, y_train, X_test, causal_attention=True)
fit_t, pred_t = train("tcn", X_train, y_train, X_test, causal_attention=True)
```

The optional switch defaults to `False`. In TCN it adds one residual attention block after the convolutions. In PatchTST it masks later patches inside each encoder layer. Each patch becomes observable at its last real sample. The scalar head uses all patches in the observed window. In iTransformer the tokens are variables, so restrict the time axis by ending each input window at the forecast origin. A triangular mask on the variable axis would impose a channel order.

For direct PyTorch use both building blocks preserve the input shape. The block below also accepts different window lengths across calls.

```python
import torch
from timeseries_config import CausalBlock, CausalAttentionBlock

x = torch.randn(32, 10, 21)
block = torch.nn.Sequential(CausalBlock(21, dilation=2), CausalAttentionBlock(21, heads=3))
h = block(x)  # [32, 10, 21]
```

For kernel 3 and dilation 2, the convolution at index 5 reads indices 1, 3 and 5. To forecast before observing index 5, end the input at index 4. A single masked attention layer has the same final query as its unmasked counterpart with identical weights in evaluation mode. The tests therefore check earlier hidden states too. The benchmark scores below use the original default settings.

### Select available history with indices

For a wide DataFrame, each row is one forecast case. Pass the positions of the observed lag columns from oldest to newest. The adapter keeps the resolved training names and uses them in that same order for validation and inference. Other columns are ignored. A missing selected column raises an error. Never include the current or future target in these inputs.

```python
indices = [2, 3, 4, 5]  # e.g. y_lag4, y_lag3, y_lag2, y_lag1
fit, p = train("seasonal_naive", df_train, X_test=df_test,
               indices=indices, period=2)
print(fit["history_columns"])  # df_train.columns[indices].tolist()
# Returns y_lag2 by name even if the columns of df_test are reordered.
```

For an array shaped (examples, time, variables), the same argument selects channels. Pass one channel for a persistence model or any ordered list for a learned model. An integer keeps a length-one channel axis. The original target_channel option remains supported. Pass only one selector.

```python
fit, p = train("naive", X_train, X_test=X_test, indices=2)
```

The two persistence adapters can omit y_train. Learned models require one training label per example. On wide frames, selecting adjacent columns does not create lags. Build each history from observed data before using it as a model input.

For PatchTST a history of 10 bins with patch length 4 and stride 2 gives four patches starting at bins 0, 2, 4 and 6. For other lengths, a partial final patch is extended by repeating the last observed value. The two persistence baselines require a history of the target itself in the original target units. No Optiver predictor is assumed to be that history.

- Supply X in (samples, time bins, features) order. A 2-D X denotes one channel. Targets can have shape (N,) or (N, 1). Omit X_test to return just the fitted object.
- Split upstream. Missing inputs use training channel means. Neural networks and ridge also scale by the training channel deviations. Only the validation set selects the neural checkpoint.
- Default MSE supports signed targets. For strictly positive targets, `loss="rmspe"` optimizes mean squared relative error. Neural predictions are returned on the original scale. The forest and ridge use inverse-square sample weights.
- To pass a merged key by name use `train("ts_rf_regressor", X, y, registry=models)`. The adapter form `train(models["ts_rf_regressor"], X, y)` is equivalent.
- For trajectory importance pass the adapter to [rank_model](src/optiver_attribution/registry_vimp.py) with `flatten=False`. That helper refits using default training options.

### Paired test scores

| Model | Earlier RMSPE | Later RMSPE | Earlier MAE (bp) | Later MAE (bp) |
| --- | ---: | ---: | ---: | ---: |
| RF, 96 trees, weighted | 0.28711 | 0.27353 | 10.71 | 10.04 |
| Transformer | 0.27599 | 0.25900 | 10.69 | 9.22 |
| iTransformer | 0.28107 | 0.26564 | 10.73 | 9.66 |
| Time and channel branches | 0.27581 | 0.25826 | 10.76 | 9.47 |
| Ridge, weighted | 0.29061 | 0.26814 | 10.74 | 9.51 |
| DLinear | 0.41864 | 0.40163 | 15.86 | 14.89 |
| TCN | 0.28349 | 0.26461 | 10.44 | 9.70 |
| PatchTST | 0.28721 | 0.27192 | 10.88 | 9.68 |

Each window contains 10,712 held-out keys. The six neural networks in this table ran for five epochs with validation checkpoint selection. A best_epoch of zero denotes the closed-form ridge fit. The results use one seed. The two-branch model has a small advantage over the time-only model in RMSPE on this split. The time-only model has lower MAE in both windows.

All twelve scalar adapters passed training, inference and reproducibility checks on small synthetic panels. The merged-registry checks use an independent local fixture. No private registry is included here.

[Scores](reference/ts_scalar.csv) · [Initial attention run](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53165883839) · [Four-model follow-up](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53168493031) · [Registry and column-selection tests](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53168795813)

## Reproduce the study

Use Python 3.12. From this directory or the unpacked standalone source, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[forest,test]'
python -m pytest -q
P6="$HOME/Downloads/optiver-features-6"
optiver-attr forest --input "$P6" --labels "$P6/train.csv" --output results
python examples/inspect_forecast.py results --view late --index 6958
```

The input directory should contain stock_096.parquet through stock_110.parquet, excluding stock_106.parquet. The 14 Part 6 file checksums are included. No raw order, trade or label files are in the source package. The run uses the local train.csv. For the experiment's direct dependency versions, use requirements-replay.txt. To inspect the release without training, point the example at the extracted run folder. It reads only NumPy arrays and Parquet tables. Only deserialize model files from trusted sources.

## Held-out results

| Window relative to forecast | RMSPE | MAE (bp) | Spread (bp) | Trade RV (bp) | Pressure block (bp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [−600, −300) | 0.28711 | 10.71 | 9.681 | 4.387 | 0.099 |
| [−300, 0) | 0.27353 | 10.04 | 9.927 | 4.609 | 0.107 |

Late minus early RMSPE was −0.01358 with a 95% paired time-cluster bootstrap interval of [−0.01854, −0.00881]. This 4.73% relative improvement is conditional on one grouped split and the fitted models. A later observation also shortens the delay to the target.

In the later window both decompositions assign the highest mean absolute time contribution to [−270, −240) seconds. Among the four pressure channels taken together, the largest mean absolute TreeSHAP sum occurs during [−30, 0). Correlated neighboring measurements can shift credit between bins. Neither result identifies a causal duration.

The last three columns are mean absolute contributions, computed after summing signed values across time and any features belonging to a group. The pressure block includes mean pressure, signed pressure, maximum pressure and the fraction above one. Values describe the fitted model. They cannot measure execution costs or the duration of a price impact.

![Attribution by signal and time](figures/rf_cells.png)

## A local audit

The late test key (105, 2956) had the largest absolute pressure-block contribution. This is a deliberately extreme example. Its prediction was 169.286 bp, its observed target was 164.469 bp and the tree baseline was 20.264 bp. The pressure block contributed +0.643 bp and the spread contributed +84.934 bp. Time and feature sums are two views of the same contributions. Never add those two summaries together.

```python
import numpy as np
from optiver_attribution.forest import explain_forest

base, predictions, phi = explain_forest(fitted_forest, X_test, steps=10)
by_time = phi.sum(axis=2)
by_factor = phi.sum(axis=1)
np.testing.assert_allclose(base + by_time.sum(1), predictions, atol=1e-7)
time_importance = np.abs(by_time).mean(axis=0)
factor_importance = np.abs(by_factor).mean(axis=0)
```

Each local.npz stores phi, starts, features, stock_id, time_id and the test design matrix. The row order matches predictions.parquet. The per-bin grouped Shapley values have their own base in time_group_local.parquet. The model files include the training medians and feature ordering.

## What is being compared?

- Both halves predict the identical next ten-minute target from train.csv. Each is a separate fit. The early window ends five minutes farther from the target. The grouped test contains 10,712 keys across 766 time IDs. A single seed assigns all stocks at each time ID jointly to train, validation or test. No calendar ordering is assumed. The forest hyperparameters were fixed, so validation is unused for these fits.
- Only records from the 600-second source enter the panels. Seconds 0 and 300 are excluded to avoid a one-second return crossing the start of a view. All other boundaries keep the first second of the next bin. Records are trade seconds, so the WAP and midpoint RVs omit moves on seconds without trades. The sum of observed returns is also restricted to trade seconds.
- Empty bars have zero activity, volume, orders, trade-second RV and movement sums. The remaining unavailable values use a training-only median by bin and channel. Activity stays visible to the model. Features exclude identifiers, forward RV and rolling columns from earlier views.
- Each 96-tree random forest uses maximum depth 8, minimum leaf size 14, half of the inputs per split and a bootstrap sample of 65% of the training size. The training weights are proportional to inverse squared target volatility. Training targets and SHAP values use bp.
- The tree-path-dependent TreeSHAP implementation explains the 210 inputs. It sums signed values within each bin before taking absolute values. Whole-bin Shapley uses a second reference. Omitted bins come jointly from one of eight fixed training histories. The package averages over those histories, computes contributions using tree paths, and checks three predictions per view against all 1,024 coalitions. Exactness applies to this finite background. Mixing histories can produce unusual trajectories. References and grouping can both change the ranking.

## Code guide

| Module | Responsibility |
| --- | --- |
| dataset.py | Input checks, target joins and split construction |
| forest.py | Time bins, model fitting and local signed contributions |
| time_groups.py | Whole-bin Shapley values and exhaustive reference calculation |
| forest_audit.py | Matched holdout, reconstruction checks and time-cluster bootstrap |
| forest_plot.py | Clock-time plot and feature heatmaps |
| examples/inspect_forecast.py | Read one prediction with both axes of its SHAP matrix |

The [aggregate baseline study](BASELINES.md) documents the 200-second reproduction, XGBoost, CFPerm and FSDS. Those are separate commands. The forest command does not shuffle columns or run the drift pipeline.

## Permutation importance and the registry interface

The [factor ranking](reference/rf_vimp_ranking.csv) uses one row per factor and view. The [96-tree RF diagnostics](reference/rf_vimp.csv) also include ten time blocks and the four-channel pressure block, with global, within-stock and within-time shuffles. The [150-tree comparison](reference/registry_vimp.csv) uses global shuffles.

![Held-out importance for the original 96-tree forests](figures/rf_vimp.svg)

Each held-out permutation moves one entire ten-bin trajectory between rows. For a time block all 21 inputs move together. The pressure block uses one donor for four channels across all ten bins. Each value is the mean increase in RMSPE over 12 repeats. Ranking is separate by block type. Negative scores are retained. Standard deviations describe variation across shuffles. They are not sampling confidence intervals.

To score the saved 96-tree models, install the current checkout and run `python -m optiver_attribution.forest_vimp results` on trusted forest outputs. The original 0.2.0 build artifact predates these extra modules.

To use another regressor, pass a mapping containing `name`, `fit(X, Y, seed=...)` and `predict(fitted, X_new)`. The following example assumes paired, preprocessed panels of shape (samples, 10, 21), one positive scalar target per sample and a list of channel names in panel order.

```python
from optiver_attribution.registry_vimp import rank_model

model0 = MODEL_REGISTRY["rf_regressor"]
fitted, table = rank_model(
    model0, X_train, y_train_bp, X_test, y_test_bp, feature_names,
    seed=20270101, repeats=12,
)
print(table.query("kind == 'factor'").sort_values("rank"))
```

By default the adapter flattens just the two trailing axes before calling the model. Set `flatten=False` for an adapter that accepts multivariate sequences and returns a single number per row. The scoring code keeps time bins in the original order in both cases.

The 150-tree models reached RMSPE of 0.36030 (early) and 0.33769 (late). The ten highest-ranked channels were in identical order across windows. The [registry check](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53165256202) and the [original RF importance run](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53164872934) use the same time split.

The 150-tree comparison uses a standalone scikit-learn implementation on the same 37,479 training and 10,712 test cases per view. The checks verify exact equality of the test predictors, keys and targets against the saved forest panels. It uses 70 candidate features at each split, a minimum leaf size of 97, unrestricted tree depth, default bootstrap size and no response weighting. Several training decisions differ simultaneously. The comparison cannot isolate the effect of tree count or weighting.
