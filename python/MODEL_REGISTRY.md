# ModelRegistry

## Train and predict

```python
from functools import partial
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
from nn_config import train, inference

cfg = dict(n_layers=2, batch_size=16, lr=1e-3)
fit = train("patchtst", X_train, y_train, n_epoch=3,
            optimizer=AdamW, lr_scheduler=partial(StepLR, step_size=1, gamma=.5),
            config=cfg)
Y_pred = inference(fit, X_test)
```

For forecasting, pass `X[N,T,D]` and `y[N]`. The trainer creates minibatches of
shape `[B,T,D]`. It learns scaling from training windows and returns predictions
in the original units. Use `fit["history"]` and `fit["lr_history"]` for the neural
model's per-epoch objective and learning rate. A supplied validation set selects
the best checkpoint. Each architecture candidate gets a fresh optimizer and scheduler.
The scheduler advances once per epoch. Explicit arguments override `config`.
The `epochs` keyword is still supported.

To write the loop yourself, import `train_epoch` from `timeseries_config` or
`nn_config`. Call `train_epoch(model, X, y, optimizer, batch_size=16)` on tensors
in model units. This runs one shuffled pass and returns its mean loss. For the
standardized pipeline use `train` and `inference` directly.

```python
# Existing model registry entries and method keys both work.
from nn_config import ModelRegistry, POST_TRAIN_REGISTRY

reg = ModelRegistry(base={}, post_train=POST_TRAIN_REGISTRY)
fit = train(reg["ts_forecast"]["itransformer"], X_train, y_train, n_epoch=3, config=cfg)
Y_pred = inference(fit, X_test)

# A rollout factory receives (epoch, current_policy) and supplies fresh batches.
fit = train("rloo", make_rollouts, model=policy, n_epoch=3, config=dict(lr=1e-5))
logits = inference(fit, prompts)
```

Post-training uses prepared batches with a caller-owned policy. For multiple
epochs, SFT and offline pairwise methods also accept reusable batches. Import
`train_epoch` from `posttraining_config` for one post-training epoch.
`reg.train(family, name, ...)` and `reg.inference(family, name, fit, X_new)`
also work with registered callbacks. The original `predict(entry, fit, X_new)`
continues to support custom return types. Passing `X_test` to `train` returns
`(fit, Y_pred)`.

Keep [nn_config.py](nn_config.py), [timeseries_config.py](timeseries_config.py) and [posttraining_config.py](posttraining_config.py) together. Each family references the original dictionary. Register a new entry once with `NN_MODEL_REGISTRY[family][name] = entry` using the callbacks below. The original dictionaries, `train_ts` and `post_train` remain available.

| Dictionary | Entry | Input |
|---|---|---|
| `TS_MODEL_REGISTRY` | `name`, `fit`, `predict` | Historical panel `[N, T, D]` and one target per row |
| `POST_TRAIN_REGISTRY` | `name`, `model_config`, `model_fit`, `inference` | Caller-supplied PyTorch policy and a batch or iterable of batches |

### PostTrainer and the four component dictionaries

Run the [complete CPU example](examples/posttraining_demo.py) from the repository root with

```bash
cd python
python -m examples.posttraining_demo
```

The example uses PyTorch, NumPy, SciPy and scikit-learn. It fits the repository's
[`historical_po_score`](llm_eval/fsds_scores.py) once on two simulated audit waves of
512 rows each. It then samples 4 short responses per prompt from an 8-token policy.
It compares RLOO, NAPO, the combined estimator with and without risk, and runs DPO on
strict preference pairs. It also performs a second update with fresh rollouts.
Use it to check the calculations. It does not measure the quality of a language model.

```python
from posttraining_config import PostTrainer

# table maps prompt IDs to historical scores. batch includes precomputed rewards.
trainer = PostTrainer(policy, method="fsds_rloo_napo", risk_table=table, eta=.5)
adv = trainer.advantages(batch)
trainer.fit(batch)
logits = trainer.inference(X_new)
print(trainer.step, trainer.history)
```

Use `risk_fn=my_fsds_risk_function` instead of `risk_table=table` for your own
callback. A trainer keeps its optimizer, global update count and loss history across
calls. One mapping is one update. An iterable supplies one batch per update. Use fresh
on-policy samples for RLOO. A supplied optimizer keeps its own learning rate.

| Argument | Registry | Built-ins and callback signature |
|---|---|---|
| `reward` | `REWARD_REGISTRY` | `exact_match`, `negative_abs_error`. A function of `(responses, references)` returns scores `[B,G]` |
| `preference` | `PREFERENCE_REGISTRY` | `best_worst`, `hard_negative`. A function of `(rewards)` returns a dict of 1-D integer indices `group_id`, `chosen`, `rejected`. The last two indices are local to their group |
| `advantage` | `ADVANTAGE_REGISTRY` | `reinforce`, `rloo`, `grpo`, `napo`, `rloo_napo`. A function of `(rewards, **context)` receives the valid token mask and optional entropy, and returns `[B,G]` |
| `risk` | `RISK_REGISTRY` | `none`, `po_risk` or a registered function of `(prompt_id)` returning historical scores `[B]` in the same order |

Pass a key or callable for each component. Each registry is a plain Python dict.
Register a new function once before constructing the trainer. For example,

```python
from posttraining_config import RISK_REGISTRY

RISK_REGISTRY["fsds"] = my_fsds_risk_function
trainer = PostTrainer(policy, method="grpo", reward="exact_match",
                      advantage="rloo_napo", risk="fsds", eta=.5)
```

* With `reward="exact_match"`, supply `responses[B,G]` and `references[B]` in the
  token batch. Omit `reward` to use existing `rewards[B,G]`. The trainer does not
  perform text decoding. The response order must match the prompt-major token rows.
* For `dpo`, `simpo`, `te_dpo` or `lcpo`, set `preference="best_worst"` to build
  pairs from grouped scores. Provide `X`, `Y` and, except for SimPO, a frozen
  `ref_logp[B*G]` per response. A hard negative is the highest strictly lower score.
  Tied groups are excluded. A batch with no strict pair raises before the update.
* Set `risk="po_risk"` to use `batch["po_risk"]` directly. With `risk_table` or a
  callback, supply `prompt_id[B]`. Use frozen historical scores. Grouped methods
  weight the advantage after centering. DPO and SimPO weight the pair loss after
  pair selection. These options preserve the original token and response reductions.
* For a controlled comparison, keep `method="grpo"` and swap only `advantage` or
  `risk`, starting each run from a fresh copy of the same policy. The standalone
  `method="rloo"` uses an on-policy sequence loss. The `fsds_rloo_napo` preset
  uses the clipped objective and requires a risk source.

### Stateless call with prepared batches

```python
import torch
from posttraining_config import POST_TRAIN_REGISTRY, train

policy = torch.nn.Linear(4, 2)
X = torch.eye(4)
train_data = dict(X = X, Y = torch.tensor([0, 1, 1, 0]))
model0 = POST_TRAIN_REGISTRY['sft']
fit_obj, logits = train(model0, train_data, X, model = policy, lr = 0.01)
more_logits = model0['inference'](fit_obj, X)
```

Each batch causes one in-place optimizer step. By default the adapter creates AdamW with zero weight decay. A supplied optimizer keeps its own learning rate. The result contains `model`, `optimizer`, `config` and a loss `history`. Omitting the test input returns only the fitted object. Inference returns logits by default. Set `inference_kwargs = dict(generate = True, max_new_tokens = 32)` for a policy with a compatible `generate` method.

For an ordinary batch, supply `X` as a tensor or keyword dictionary and `Y` as integer labels. Logits must have shape `[N, C]` or `[N, T, C]` and labels `[N]` or `[N, T]`. Set ignored labels to `-100`. For a causal LM, shift tokens before the call and mask prompt and padding labels. Place inputs on the policy device. The adapters consume prepared data and losses. Sampling, reference scoring, reward estimation and critic training stay with the caller.

| Key | Additional batch fields or structure |
|---|---|
| `sft` | Ordinary batch, cross-entropy on valid tokens |
| `dpo` | Paired `chosen` and `rejected` batches, each with frozen summed response `ref_logp[N]` |
| `simpo` | Paired `chosen` and `rejected` batches, length-normalized log probabilities |
| `ppo` | Clipped actor objective with frozen `advantages[N]` or `[N,T]` and per-token `old_logp` |
| `rloo` | Fresh on-policy responses, `rewards[B,G]` and a leave-one-out baseline |
| `grpo` | Group-standardized rewards and per-token clipped ratios using `old_logp` |
| `gspo` | Group-standardized rewards and one length-normalized clipped ratio per response using `old_logp` |
| [`te_dpo`](https://arxiv.org/abs/2612.03195) | DPO pairs, squared error of mean chosen-token entropy against `entropy_target`, scaled by `entropy_weight` |
| [`h_dpo`](https://arxiv.org/abs/2612.30134) | Heteroscedastic DPO pairs, positive frozen `pair_scale[N]` supplied by the caller |
| [`lcpo`](https://arxiv.org/abs/2612.30352) | DPO pairs, hinge on the batch mean of the level constraint using `gamma` and `penalty` |
| [`cpw`](https://arxiv.org/abs/2612.30959) | CPW+ loss on DPO pairs with externally calibrated `weights[N]` and `verifier_margin[N]` |
| [`mpg_dpo`](https://arxiv.org/abs/2611.22210) | DPO on labeled pairs retained by the Boolean `selected[N]` mask. Optional `mpg_select_pair(lcb, ucb)` selects indices from supplied bounds before labeling |
| [`dapo`](https://arxiv.org/abs/2503.14476) | Token-averaged objective with lower and upper clip widths .20 and .28. Provide varying rewards per group after dynamic sampling and length penalties |
| [`napo`](https://aclanthology.org/2026.emnlp-main.1821/) | Binary rewards and frozen rollout `entropy[N,T]` in nats. Use the first `early_frac` of valid tokens for all-wrong groups and GRPO for the rest |
| [`mcpo`](https://arxiv.org/abs/2611.14015) | Margin-credit objective using the top-two probability difference `margin[N,T]`. Preserve the response mean advantage |
| [`saepo`](https://arxiv.org/abs/2611.29936) | Binary rewards and frozen `sae_features[N,T,D]` from the caller's sparse autoencoder |
| [`rlpgr`](https://arxiv.org/abs/2612.36261) | Binary rewards and graph-derived token adjustments `pdg_delta[N,T]` from {−.5, 0, .5, 1} |
| [`prefix_credit`](https://arxiv.org/abs/2612.50673) | On-policy centered update with `descendant_count[N,T]` from the actual sampling tree. Mask the fully shared stem, score counts from 1 to G−1. No `old_logp` needed |
| `napo_mcpo` | Local combination using both NAPO entropy and MCPO margins |
| `fsds_rloo_napo` | Local combination using binary rewards, entropy and one historical risk per prompt. See below |

For grouped objectives, supply `rewards[B,G]` and flatten responses in prompt-major order with `N = B*G` and at least two responses per prompt. Each clipped objective requires frozen `old_logp` matching the label shape. The clipped objectives have no explicit reference KL penalty. These are loss adapters for prepared batches. Sampling, calibration, fitting the SAE, building graphs and estimating historical risk remain upstream.

### Reuse an existing post-training registry

```python
post = NN_MODEL_REGISTRY['post_train']
extra = reg.as_r_style_dict('post_train')
post.update({key: value for key, value in extra.items() if key not in post})
model0 = post['fsds_rloo_napo']
defaults = model0['model_config']()
fit_obj = train(model0, train_data, model = policy, lam = 1., eta = 1.,
                risk_fn = my_fsds_risk_function)
```

Here `reg` is an existing factory whose adapters have the three post-training callbacks. For an existing dictionary use it directly as `extra`. The example keeps built-in entries on a name collision.

Pass either `po_risk[B]` in each batch or a callback `risk_fn(prompt_id)` that returns one score per prompt in batch order. With the callback, supply `prompt_id[B]` in each batch. Use a frozen historical or cross-fitted score to avoid using a rollout's own outcome in its weight. Mixed groups get leave-one-out advantages, all-wrong groups get `eta` times the negative advantage and all-correct groups get zero. Multiply by `exp(-lam * max(risk, 0))` before applying the clipped objective. These combined methods are configurable experiments.

## Existing factory API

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

For an additional post-training method, supply your own adapter.

```python
reg.register("post_train", "custom_rloo", model_config=make_config,
             model_fit=fit_policy, inference=generate)
result, texts = reg.train(
    "post_train", "custom_rloo", records, model=policy, optimizer=optimizer,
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
