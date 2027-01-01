"""Scalar regression from (sample, time, channel) sequences.

    from timeseries_config import TS_MODEL_REGISTRY, train
    model = TS_MODEL_REGISTRY["itransformer"]
    fitted, prediction = train(model, X_train, y_train, X_test, epochs=5)
    more = model["predict"](fitted, X_new)

No implicit split. Provide training windows only to fit. For Optiver, group the
windows by time_id upstream. Validation is optional and never used for scaling.
"""
from collections.abc import Mapping
from copy import deepcopy
from functools import partial

import numpy as np
import torch
from torch import nn

__all__ = ["ModelRegistry", "TS_MODEL_REGISTRY", "train"]


def _panel(X):
    a = np.asarray(X, dtype=np.float32)
    if a.ndim == 2:
        a = a[:, :, None]
    if a.ndim != 3 or min(a.shape) < 1 or np.isinf(a).any():
        raise ValueError("Expected [N,T,F] or univariate [N,T] without infinities")
    return a


def _target(y, n, loss):
    y = np.asarray(y, dtype=np.float64)
    if y.shape not in ((n,), (n, 1)) or not np.isfinite(y).all():
        raise ValueError("Expected one finite target per window")
    if loss not in ("mse", "rmspe") or (loss == "rmspe" and (y <= 0).any()):
        raise ValueError("Use mse for real targets or rmspe for positive targets")
    return y.reshape(-1)


def _transform(state, X):
    a = _panel(X)
    if a.shape[1:] != state["shape"]:
        raise ValueError("Time and channel dimensions must match training")
    a = np.where(np.isnan(a), state["mean"], a)
    if state["name"] == "rf_regressor":
        return a.reshape(len(a), -1)
    return ((a - state["mean"]) / state["scale"]).astype(np.float32)


class _Axis(nn.Module):
    def __init__(self, length, features, width, heads, layers, dropout, inverted):
        super().__init__()
        self.inverted = inverted
        tokens, inputs = (features, length) if inverted else (length, features)
        self.project = nn.Linear(inputs, width)
        self.identity = nn.Parameter(.02 * torch.randn(1, tokens, width))
        layer = nn.TransformerEncoderLayer(
            width, heads, 2 * width, dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False
        )

    def forward(self, x):
        if self.inverted:
            x = x.transpose(1, 2)
        return self.encoder(self.project(x) + self.identity).mean(1)


class _Network(nn.Module):
    def __init__(self, name, shape, width, heads, layers, dropout):
        super().__init__()
        self.recurrent = name in ("gru", "lstm")
        if self.recurrent:
            block = nn.GRU if name == "gru" else nn.LSTM
            self.rnn = block(shape[1], width, layers, batch_first=True,
                             dropout=dropout if layers > 1 else 0.)
            out = width
        else:
            axes = (False, True) if name == "transformer_itransformer" else (name == "itransformer",)
            self.axes = nn.ModuleList(
                _Axis(*shape, width, heads, layers, dropout, inv) for inv in axes
            )
            out = len(axes) * width
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(out, 1))

    def forward(self, x):
        h = self.rnn(x)[0][:, -1] if self.recurrent else torch.cat([a(x) for a in self.axes], 1)
        return self.head(h).squeeze(-1)


def _predict(state, X):
    a = _transform(state, X)
    model = state["model"]
    if state["name"] == "rf_regressor":
        return model.predict(a)
    model.eval()
    with torch.inference_mode():
        out = [model(x.to(state["device"])).cpu().numpy()
               for x in torch.from_numpy(a).split(state["batch_size"])]
    y = np.concatenate(out).astype(float) * state["y_scale"] + state["y_mean"]
    return np.exp(y) if state["loss"] == "rmspe" else y


def _fit(name, X, Y, seed=20270101, *, loss="mse", val=None, epochs=6,
         batch_size=256, lr=.002, width=32, heads=4, layers=1, dropout=.1,
         device="cpu", ntree=150, n_jobs=1):
    a = _panel(X)
    y = _target(Y, len(a), loss)
    if np.isnan(a).all(axis=(0, 1)).any():
        raise ValueError("A training channel contains no observations")
    mean = np.nanmean(a, axis=(0, 1), dtype=np.float64)
    std = np.nanstd(a, axis=(0, 1), dtype=np.float64)
    state = dict(name=name, shape=a.shape[1:], mean=mean, scale=np.where(std>1e-8, std, 1.),
                 loss=loss, device=device, batch_size=batch_size)
    x = _transform(state, a)
    if name == "rf_regressor":
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(n_estimators=ntree, max_features=max(1, round(x.shape[1]/3)),
            min_samples_leaf=max(1, round(np.sqrt(len(x))/2)), random_state=seed, n_jobs=n_jobs)
        w = (np.median(y) / y)**2 if loss == "rmspe" else None
        state["model"] = model.fit(x, y, sample_weight=w)
        return state

    if min(epochs, batch_size, width, heads, layers) < 1 or lr <= 0:
        raise ValueError("Training sizes and learning rate must be positive")
    if name not in ("gru", "lstm") and width % heads:
        raise ValueError("width must be divisible by heads")
    if val is not None:
        xv, yv = val
        yv = _target(yv, len(xv), loss)
    z = np.log(y) if loss == "rmspe" else y
    state.update(y_mean=float(z.mean()), y_scale=float(z.std()) or 1.)
    target = torch.tensor((z-state["y_mean"])/state["y_scale"], dtype=torch.float32)
    data = torch.from_numpy(x)
    best, best_weights = np.inf, None
    with torch.random.fork_rng(devices=[] if str(device)=="cpu" else None):
        torch.manual_seed(int(seed))
        model = _Network(name, state["shape"], width, heads, layers, dropout).to(device)
        state["model"] = model
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        for epoch in range(1, epochs+1):
            model.train()
            for ids in torch.randperm(len(x)).split(batch_size):
                opt.zero_grad(set_to_none=True)
                residual = model(data[ids].to(device)) - target[ids].to(device)
                if loss == "rmspe":
                    residual = torch.expm1(residual * state["y_scale"])
                error = residual.square().mean()
                if not torch.isfinite(error):
                    raise FloatingPointError("Non-finite loss")
                error.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
            if val is not None:
                pred = _predict(state, xv)
                score = np.mean((pred/yv-1)**2 if loss=="rmspe" else (pred-yv)**2)
                if score < best:
                    best, best_weights = score, deepcopy(model.state_dict())
                    state["best_epoch"] = epoch
        if val is not None:
            if best_weights is None:
                raise FloatingPointError("Non-finite validation loss")
            model.load_state_dict(best_weights)
        model.eval()
    return state


TS_MODEL_REGISTRY = {
    name: {"name": name, "fit": partial(_fit, name), "predict": _predict}
    for name in ("rf_regressor", "gru", "lstm", "transformer",
                 "itransformer", "transformer_itransformer")
}


class ModelRegistry:
    """Extend an existing factory or its exported dictionary without mutating it.

    ModelRegistry(base) accepts either DEFAULT_MODEL_FACTORY or MODEL_REGISTRY.
    ModelRegistry(ntree=...) delegates construction to the local model_registry_class.
    """

    def __init__(self, base=None, **config):
        if base is None:
            from model_registry_class import ModelRegistry as OriginalRegistry
            base = OriginalRegistry(**config)
        elif config:
            raise TypeError("Configure the original factory before passing it as base")
        self.base = base

    def as_r_style_dict(self):
        original = self.base if isinstance(self.base, Mapping) else self.base.as_r_style_dict()
        models = dict(original)
        for name, adapter in TS_MODEL_REGISTRY.items():
            key = "ts_rf_regressor" if name == "rf_regressor" else name
            if key in models:
                raise KeyError(f"Refusing to overwrite existing model {key!r}")
            models[key] = dict(adapter, name=key)
        return models


def train(model, X_train, y_train, X_test=None, *, seed=20270101, registry=None, **kwargs):
    """Fit an adapter and optionally predict. Pass registry= for merged string keys."""
    if isinstance(model, str):
        entries = TS_MODEL_REGISTRY if registry is None else registry
        model = entries[model]
    fitted = model["fit"](X_train, y_train, seed=seed, **kwargs)
    if X_test is None:
        return fitted
    return fitted, model["predict"](fitted, X_test)
