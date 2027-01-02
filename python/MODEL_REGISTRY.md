# ModelRegistry

Use [timeseries_config.py](timeseries_config.py) as a single importable module. The three collections have independent names and share one registration interface. All data construction, business definitions and splitting stay with the caller.

| Collection | Input | Adapter contract |
| --- | --- | --- |
| `modeling` | Your feature matrix and targets | `fit(X, y, seed=...)`, `predict(fitted, X_new)` |
| `ts_forecast` | Observed histories [N,T,D] with one scalar label per row | Same calls, with optional validation, architecture grids and native PyTorch builders |
| `post_train` | Training records, a policy and an optional optimizer | `model_config`, `model_fit`, `inference` |

Put the module on the Python path. Install NumPy and PyTorch. The ridge and RF entries use scikit-learn. Grouped reports use pandas. The companion [model_registry_class.py](model_registry_class.py) also imports XGBoost. Pass `base={}` to skip discovery of this companion. Pass an existing dictionary or a factory with `as_r_style_dict()` to keep its configuration.

## Use a fixed split

```python
from timeseries_config import ModelRegistry, TS_MODEL_REGISTRY, train, correlation_report

reg = ModelRegistry(ntree=150)  # When using the companion module
# Or use reg = ModelRegistry(base=MODEL_REGISTRY, post_train=POST_TRAIN_REGISTRY)
print(list(reg["ts_forecast"]))

fit_rf, p_rf = reg.train("modeling", "rf_regressor", F_train, y_train, F_test)
fit_ts, p_ts = reg.train(
    "ts_forecast", "tstruct", X_train, y_train, X_test,
    val=(X_valid, y_valid), n_layers=[1, 2], adapter_size=16, activation="silu",
    width=32, k_structure=4, epochs=6, seed=42,
)
print(fit_ts["search_results"])
print(correlation_report(y_test, p_ts, by=cohort_test,
                         metrics={"mean_error": lambda y, p: (p - y).mean()}))

# Original single-call interface
fit, pred = train(TS_MODEL_REGISTRY["patchtst"], X_train, y_train, X_test,
                  pretrain_method="olio", pretrain_epochs=1, n_layers=2)
```

Keep the same held-out rows, target horizon and feature cutoff across candidates. Split training, validation and test upstream. Purge overlaps with future labels where required. Use training rows to fit transforms and validation rows for model selection. Inspect the test report after selection. The registry cannot infer whether input factors already contain future observations.

For a wide frame, pass `indices=[...]` to select ordered lag columns by position. For [N,T,D], these positions select channels. Arrays are paired by row. For a single business segment or a whole test set omit `by`. Pass a group vector or a frame of group keys for per-segment results. The report returns n, Pearson, Spearman, MAE and optional metrics. Constant vectors and single observations have undefined correlation. The report rejects non-finite scores and unmatched pandas indexes. Compare raw factors to the same target using the same function.

## Add a method

Register a normal fit/predict adapter using `reg.register("modeling", "name", fit=fit_fn, predict=predict_fn)`. The same call supports an existing adapter object or dictionary as its third argument. For a new sequence encoder reuse the common optimization and validation code.

```python
from torch import nn

def build_last(shape, *, width, **options):
    steps, features = shape
    return nn.Sequential(nn.Flatten(), nn.Linear(steps * features, width),
                         nn.SiLU(), nn.Linear(width, 1), nn.Flatten(0))

reg.register_torch("history_mlp", build_last)
state, pred = reg.train("ts_forecast", "history_mlp", X_train, y_train, X_test,
                        width=32, epochs=3)
```

The constructor gets `shape=(T,D)`, `width`, `heads`, `n_layers`, `dropout`, `adapter_size`, `activation` and any extra keys passed as `model_kwargs`. Use the settings relevant to the builder. Output is [B] including B=1. Each registry owns its additions. Duplicate names in a collection are rejected. The module-level `TS_MODEL_REGISTRY` stays unchanged.

For post-training, supply your own adapters. No policy, tokenizer or model weights are downloaded.

```python
reg.register("post_train", "rloo", model_config=make_config,
             model_fit=fit_policy, inference=generate)
result, texts = reg.train(
    "post_train", "rloo", records, model=policy, optimizer=optimizer,
    seed=42, learning_rate=1e-6, X_test=prompts,
    inference_kwargs={"tokenizer": tokenizer, "max_new_tokens": 128},
)
```

The post-training adapter receives `model_config(seed=..., **options)`, then `model_fit(config, records, model=..., optimizer=...)`. Inference runs only if prompts are supplied. Omit the optimizer when the adapter creates one. The example uses the caller's RLOO implementation. The integration test uses a small gradient update to verify forwarding.

Use `reg.as_r_style_dict("post_train")` to export one collection. The legacy `reg.as_r_style_dict()` combines modeling and forecasting, reserves `rf_regressor` for tabular RF and assigns `ts_rf_regressor` to the sequence RF. `ModelRegistry.from_file(...)` executes a trusted local registry. Keep files from untrusted sources out of this interface.

## Forecasting entries

The 12 earlier adapters remain available as `naive`, `seasonal_naive`, `ts_ridge`, `rf_regressor`, `dlinear`, `tcn`, `gru`, `lstm`, `transformer`, `patchtst`, `itransformer`, and `transformer_itransformer`. The default neural depth is 1. Set `n_layers=2` or use `"logspace"` with validation for depths 1, 2, 4, 8 on supported encoders. The supervised objective defaults to MSE. Use `loss="rmspe"` for positive labels on supported predictors.

| Added key | Upstream code | Local behavior |
| --- | --- | --- |
| `tstruct` | [TStruct](https://github.com/yangzeli/TStruct/tree/5b9eb393a092c14d28d08395b63de809accd115a) | Temporal structure encoder and low-rank PCAHead, left padding for a partial patch, scalar readout. Set patch_len, rank and k_structure. |
| `cpformer` | [CPformer](https://github.com/sanzexstha/cpformer/tree/e722ea9560074f8418a7ee5ef6988a69004d404c) | Multi-scale attention with overlap mask and within-scale sparsity. Dense mask storage. Optional patch_sizes. |
| `ctlite` | [CTLite](https://github.com/SSMa913/NICLab-CTLite/tree/5d6d2fa5bc6cfd7edbfa86dbeddbf33af2837740) | Original continuous-time core with a new scalar head. NaNs stay masked. Default times are t/T, query_time=1. Optional time_channel points to sorted relative times in [0, query_time] after channel selection. |
| `kgo` | [KGO](https://github.com/azencot-group/KGO/tree/010abf780ff0d0d7df769a48ac0bb041ea74c69a) | Scalar adaptation with patch GRU replacing xLSTM, KoPE, KoFM and AUG. Default auxiliary CRPS weight 0.1 in scaled target units. Fixed quadrature for point predictions. |
| `tvts` | [TVTS](https://github.com/AONE-NLP/TVTS-main/tree/d480c6bcc1617894310d2eaafaaff5a00fd119dd) | Local checkout plus einops. Set source_config for M, k_neighbors, num_blocks, e_layers or d_ff. |
| `orangetree` | [OrangeTree](https://github.com/Tang-Yiqi/OrangeTree/tree/e2c1cde7f97210e5c0d4ca6fc62493a73389231f) | Local checkout plus PyYAML. Set source_config for tree options, including BranchNum and KRate. |

[OliO](https://github.com/eai-lab/OliO/tree/caa0c46fda2bb06f95a6bf6ef2da80b14b943f2c) is a training option for PatchTST and iTransformer. Shifted views are cropped and left-padded inside a single training history. No validation or test input enters pretraining. At least two windows, two time steps and a batch size of two are required. The projection and shift heads are discarded before supervised fitting. Inspect `state["pretrain_losses"]`.

All six adapters use one scalar response per history. Their readouts and training loops serve that contract. The tests cover integration and numerical behavior. They do not measure benchmark performance.

## Optional sources and tests

TVTS and OrangeTree load Python from a trusted local checkout only. Their source is not distributed here. Use the pinned revisions linked above. The loader does not verify your local revision. Save the model state_dict for external modules and recreate the architecture with the same checkout when restoring.

```python
fit, p = train("tvts", X_train, y_train, X_test, source_dir="/path/to/TVTS-main")
fit, p = train("orangetree", X_train, y_train, X_test, source_dir="/path/to/OrangeTree")
```

From the repository root, run `PYTHONPATH=python python -m pytest -q python/tests/registry`. Set `TVTS_SOURCE_DIR` and `ORANGETREE_SOURCE_DIR` to run both external integration tests. See [the CPU workflow](../.github/workflows/model-registry.yml) for the exact dependencies.

## Aligned cross-sectional attention

[aligned_attention.py](aligned_attention.py) supports a panel of sequences with missing stocks. Start with X of shape [row, bar, factor]. Each row must have one (stock_id, time_id) key. Build bars from identical clock boundaries across stocks, with one consistent feature order. A position in an event list is not a clock time. The fixed stock universe can contain nonconsecutive identifiers.

```python
from timeseries_config import ModelRegistry
from aligned_attention import register, pack_panel

registry = register(ModelRegistry(base={}))
# make_split receives aligned histories, keys, and the bar availability mask.
# Each row's target is the scalar forecast after the last bar.
def make_split(x, keys, active):
    return pack_panel(x, keys, stocks=universe, active=active)

tr = make_split(x_fit, keys_fit, active_fit)
va = make_split(x_val, keys_val, active_val)
te = make_split(x_test, keys_test, active_test)
fit, prediction = registry.train(
    "ts_forecast", "aligned_attention", tr, y_fit, te,
    val=(va, y_val), cross_stock=True, batch_size=18, epochs=5,
    width=32, heads=4, n_layers=1, loss="rmspe",
)
result = keys_test.copy()
result["prediction"] = prediction
```

The optional module also exposes `train(tr, y_fit, te, val=(va, y_val))` without a registry. Use whole, disjoint time IDs for the three splits. For signed targets use `loss="mse"`. Batch size counts time IDs. A NaN label excludes a row from supervision while keeping its visible features as potential context.

A panel has axes [time ID, bar, stock, feature]. Only the first two axes are flattened for the stock attention pass. Each active stock can see itself and the other active stocks at that bar. An inactive bar has no cross-sectional update and keeps its own imputed history. Each stock then gets a temporal encoder, a variable encoder and one common readout. The encoders use the full completed history for a single forecast at window close. Predictions return in the original key order. No explicit stock embeddings are used.

With `cross_stock=False` each query can see only itself through the same projection modules. With `cross_stock=None` the model bypasses the entire attention adapter. Use the [paired benchmark](../optiver/part6/ci/aligned_benchmark.py) for an example with incomplete panels and held-out time groups.
