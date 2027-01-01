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
from torch.nn import functional as F

__all__ = ["ModelRegistry", "TS_MODEL_REGISTRY", "train", "CausalBlock", "CausalAttentionBlock"]


def _history_spec(X, indices):
    """Resolve positions once. A frame contains one row of lagged values per sample."""
    if indices is None:
        return {}
    width = X.shape[-1] if hasattr(X, "shape") else np.shape(X)[-1]
    if isinstance(indices, slice):
        positions = np.arange(width)[indices]
    else:
        raw = np.asarray(indices)
        if raw.ndim > 1 or raw.dtype.kind not in "iu":
            raise ValueError("indices must be an integer, an integer list or a slice")
        positions = np.arange(width)[raw.reshape(-1)]
    if not len(positions) or len(np.unique(positions)) != len(positions):
        raise ValueError("indices must select distinct, nonempty history columns")
    info = {"indices": positions.tolist(), "input_ndim": np.ndim(X)}
    if hasattr(X, "columns"):
        if not X.columns.is_unique:
            raise ValueError("DataFrame column names must be unique")
        info["history_columns"] = X.columns[positions].tolist()
    return info


def _history(X, state):
    if "indices" not in state:
        return X
    if "history_columns" in state:
        if not hasattr(X, "columns") or not X.columns.is_unique:
            raise ValueError("Predict with a DataFrame containing unique training column names")
        return X.loc[:, state["history_columns"]]
    if np.ndim(X) != state["input_ndim"]:
        raise ValueError("The input rank differs from training")
    return np.take(X, state["indices"], axis=-1)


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
    if state["name"] in ("naive", "seasonal_naive"):
        return a
    if state["name"] == "rf_regressor":
        return a.reshape(len(a), -1)
    # Keep the same tensor strides for equivalent windows from different frame layouts.
    return ((a - state["mean"]) / state["scale"]).astype(np.float32, order="C")


_ENCODERS = {"transformer", "itransformer", "transformer_itransformer", "patchtst"}
_ACTIVATIONS = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh}


def _regression_head(inputs, adapter_size, activation, dropout):
    """One linear map by default. A positive size adds a hidden projection."""
    if adapter_size is None:
        return nn.Sequential(nn.Dropout(dropout), nn.Linear(inputs, 1))
    return nn.Sequential(
        nn.Linear(inputs, adapter_size), _ACTIVATIONS[activation](),
        nn.Dropout(dropout), nn.Linear(adapter_size, 1),
    )


class _Axis(nn.Module):
    def __init__(self, length, features, width, heads, layers, dropout, inverted, activation):
        super().__init__()
        self.inverted = inverted
        tokens, inputs = (features, length) if inverted else (length, features)
        self.project = nn.Linear(inputs, width)
        self.identity = nn.Parameter(.02 * torch.randn(1, tokens, width))
        layer = nn.TransformerEncoderLayer(
            width, heads, 2 * width, dropout=dropout, activation=_ACTIVATIONS[activation](),
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False
        )

    def forward(self, x):
        if self.inverted:
            x = x.transpose(1, 2)
        return self.encoder(self.project(x) + self.identity).mean(1)


def _causal_mask(length, device=None):
    """True blocks future keys in MultiheadAttention and TransformerEncoder."""
    return torch.ones(length, length, dtype=torch.bool, device=device).triu(1)


class _PatchTST(nn.Module):
    """Shared channel-independent patch encoder, then a scalar regression head."""

    def __init__(self, shape, width, heads, layers, dropout, patch_len, stride,
                 causal_attention=False, adapter_size=None, activation="gelu"):
        super().__init__()
        length, channels = shape
        if not 1 <= stride <= patch_len <= length:
            raise ValueError("Need 1 <= stride <= patch_len <= history length")
        self.patch_len, self.stride = patch_len, stride
        self.right_pad = (patch_len - length) % stride
        count = 1 + (length + self.right_pad - patch_len) // stride
        self.register_buffer("causal_mask", _causal_mask(count) if causal_attention else None,
                             persistent=False)
        self.project = nn.Linear(patch_len, width)
        self.position = nn.Parameter(.02 * torch.randn(1, count, width))
        block = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=2*width,
            dropout=dropout, activation=_ACTIVATIONS[activation](), batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            block, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False
        )
        self.channel_head = _regression_head(count * width, adapter_size, activation, dropout)
        self.readout = nn.Linear(channels, 1)

    def patches(self, x):
        u = x.transpose(1, 2)
        if self.right_pad:
            u = F.pad(u, (0, self.right_pad), mode="replicate")
        return u.unfold(-1, self.patch_len, self.stride)

    def encode(self, x):
        """[B, C, patches, width]. Each patch is available at its right endpoint."""
        patches = self.patches(x)
        b, c, n, p = patches.shape
        tokens = self.project(patches.reshape(b*c, n, p)) + self.position
        return self.encoder(tokens, mask=self.causal_mask).reshape(b, c, n, -1)

    def forward(self, x):
        b, _, c = x.shape
        h = self.encode(x).reshape(b*c, -1)
        return self.readout(self.channel_head(h).reshape(b, c)).squeeze(-1)


class _DLinear(nn.Module):
    """Moving-average trend and residual projections for a single target."""

    def __init__(self, shape, kernel):
        super().__init__()
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError("DLinear needs a positive odd kernel")
        self.kernel = kernel
        size = shape[0] * shape[1]
        self.trend, self.residual = nn.Linear(size, 1), nn.Linear(size, 1)

    def forward(self, x):
        x = x.transpose(1, 2)
        k = self.kernel // 2
        trend = F.avg_pool1d(F.pad(x, (k, k), mode="replicate"), self.kernel, stride=1)
        return (self.trend(trend.flatten(1)) +
                self.residual((x - trend).flatten(1))).squeeze(-1)


class CausalBlock(nn.Module):
    """[B, T, D] in and out. Output t reads t, t-d, ..., t-(k-1)d."""

    def __init__(self, n_dim, kernel=3, dilation=1, dropout=.1):
        super().__init__()
        self.left = (kernel - 1) * dilation
        self.conv = nn.Conv1d(n_dim, n_dim, kernel, dilation=dilation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = F.pad(x.transpose(1, 2), (self.left, 0))
        h = self.conv(h).transpose(1, 2)
        return x + self.dropout(F.gelu(h))


class CausalAttentionBlock(nn.Module):
    """Masked temporal self-attention. Both input and output have shape [B, T, D]."""

    def __init__(self, n_dim, heads=1, dropout=.1):
        super().__init__()
        self.norm = nn.LayerNorm(n_dim)
        self.attn = nn.MultiheadAttention(n_dim, heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm(x)
        mask = _causal_mask(x.size(1), x.device)
        delta, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        return x + self.dropout(delta)


class _TCN(nn.Module):
    def __init__(self, shape, width, kernel, layers, dropout, *, heads=4,
                 causal_attention=False):
        super().__init__()
        if kernel < 2:
            raise ValueError("TCN kernel must be at least 2")
        length, channels = shape
        levels = max(1, int(np.ceil(np.log2(1 + (length - 1) / (kernel - 1)))))
        self.input = nn.Conv1d(channels, width, 1)
        self.blocks = nn.Sequential(*[
            CausalBlock(width, kernel, 2**level, dropout)
            for _ in range(layers) for level in range(levels)
        ])
        self.attention = (CausalAttentionBlock(width, heads, dropout)
                          if causal_attention else nn.Identity())
        self.readout = nn.Linear(width, 1)

    def encode(self, x):
        hidden = self.input(x.transpose(1, 2)).transpose(1, 2)
        return self.attention(self.blocks(hidden))

    def forward(self, x):
        return self.readout(self.encode(x)[:, -1]).squeeze(-1)


class _Network(nn.Module):
    def __init__(self, name, shape, width, heads, layers, dropout, adapter_size, activation):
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
                _Axis(*shape, width, heads, layers, dropout, inv, activation) for inv in axes
            )
            out = len(axes) * width
        self.head = _regression_head(out, adapter_size, activation, dropout)

    def forward(self, x):
        h = self.rnn(x)[0][:, -1] if self.recurrent else torch.cat([a(x) for a in self.axes], 1)
        return self.head(h).squeeze(-1)


def _predict(state, X):
    a = _transform(state, _history(X, state))
    if state["name"] in ("naive", "seasonal_naive"):
        # Return an observed lag in original target units, with no future values.
        return a[:, -state["lag"], state["target_channel"]].astype(float)
    model = state["model"]
    if state["name"] == "ts_ridge":
        return model.predict(a.reshape(len(a), -1))
    if state["name"] == "rf_regressor":
        return model.predict(a)
    model.eval()
    with torch.inference_mode():
        out = [model(x.to(state["device"])).cpu().numpy()
               for x in torch.from_numpy(a).split(state["batch_size"])]
    y = np.concatenate(out).astype(float) * state["y_scale"] + state["y_mean"]
    return np.exp(y) if state["loss"] == "rmspe" else y


def _candidates(value, field, width):
    """Integer sizes or a rounded, unique log grid. A scalar is never rounded."""
    if value is None:
        return [1] if field == "n_layers" else [None]
    if isinstance(value, str):
        if value != "logspace":
            raise ValueError(f"{field} expects a positive integer, a grid or 'logspace'")
        if field == "n_layers":
            value = np.logspace(0, 3, num=4, base=2)
        else:
            value = np.logspace(max(0, np.log2(width)-2), np.log2(width), num=3, base=2)
    a = np.asarray(value)
    if (a.ndim > 1 or not a.size or a.dtype.kind not in "iuf" or
            not np.isfinite(a).all() or (a < 1).any() or
            (a.ndim == 0 and a.dtype.kind == "f" and not float(a).is_integer())):
        raise ValueError(f"{field} must contain finite positive sizes")
    return sorted({int(round(v)) for v in a.reshape(-1)})


def _fit(name, X, Y=None, seed=20270101, *, n_layers=None, layers=None,
         adapter_size=None, activation="gelu", **kwargs):
    """Select on validation only. The test input never reaches this function."""
    if layers is not None and n_layers is not None:
        raise ValueError("Specify only one of layers and n_layers")
    if not isinstance(activation, str) or activation.lower() not in _ACTIVATIONS:
        raise ValueError(f"activation must be one of {tuple(_ACTIVATIONS)}")
    activation = activation.lower()
    width = kwargs.get("width", 32)
    if not isinstance(width, (int, np.integer)) or width < 1:
        raise ValueError("width must be a positive integer")
    depths = _candidates(n_layers if n_layers is not None else layers, "n_layers", width)
    sizes = _candidates(adapter_size, "adapter_size", width)
    if name not in _ENCODERS:
        if adapter_size is not None or activation != "gelu" or len(depths) > 1:
            raise ValueError("Adapter, activation and grid options require a Transformer or PatchTST")
        if n_layers is not None and name not in ("tcn", "gru", "lstm"):
            raise ValueError(f"n_layers is not supported by {name}")
        return _fit_one(name, X, Y, seed, layers=depths[0], **kwargs)
    if len(depths)*len(sizes) > 1 and kwargs.get("val") is None:
        raise ValueError("Provide val=(X_val, y_val) for architecture search")
    winner, best_key, results = None, None, []
    for depth in depths:
        for size in sizes:
            fit = _fit_one(name, X, Y, seed, layers=depth, adapter_size=size,
                           activation=activation, **kwargs)
            n_params = sum(p.numel() for p in fit["model"].parameters() if p.requires_grad)
            config = dict(n_layers=depth, adapter_size=size, activation=activation,
                          n_parameters=n_params)
            fit.update(config)
            score = fit.get("val_score")
            results.append(dict(**config, best_epoch=fit.get("best_epoch"), val_score=score))
            key = (score if score is not None else 0., n_params, depth)
            if best_key is None or key < best_key:
                winner, best_key = fit, key
            del fit
    winner["search_results"] = results
    return winner


def _fit_one(name, X, Y=None, seed=20270101, *, loss="mse", val=None, epochs=6,
         batch_size=256, lr=.002, width=32, heads=4, layers=1, dropout=.1,
         device="cpu", ntree=150, n_jobs=1, patch_len=None, stride=None,
         kernel=3, ridge_alpha=.25, target_channel=None, period=None, indices=None,
         causal_attention=False, adapter_size=None, activation="gelu"):
    if not isinstance(causal_attention, (bool, np.bool_)):
        raise ValueError("causal_attention must be a boolean")
    if causal_attention and name not in ("tcn", "patchtst"):
        if name == "itransformer":
            raise ValueError("iTransformer tokens are variables. Supply only observed history.")
        raise ValueError("causal_attention is available for tcn and patchtst")
    selection = _history_spec(X, indices)
    if indices is not None and target_channel is not None:
        raise ValueError("Pass either indices or target_channel")
    a = _panel(_history(X, selection))
    if Y is None and name not in ("naive", "seasonal_naive"):
        raise ValueError("y_train is required for learned models")
    y = _target(Y, len(a), loss) if Y is not None else None
    if np.isnan(a).all(axis=(0, 1)).any():
        raise ValueError("A training channel contains no observations")
    mean = np.nanmean(a, axis=(0, 1), dtype=np.float64)
    std = np.nanstd(a, axis=(0, 1), dtype=np.float64)
    state = dict(name=name, shape=a.shape[1:], mean=mean, scale=np.where(std>1e-8, std, 1.),
                 loss=loss, device=device, batch_size=batch_size, **selection)
    x = _transform(state, a)
    if name in ("naive", "seasonal_naive"):
        if target_channel is None:
            if a.shape[2] != 1:
                raise ValueError("Select one observed target channel via indices or target_channel")
            target_channel = 0
        if not isinstance(target_channel, (int, np.integer)) or not 0 <= target_channel < a.shape[2]:
            raise ValueError("Invalid target_channel")
        lag = 1 if name == "naive" else period
        if not isinstance(lag, (int, np.integer)) or not 1 <= lag <= a.shape[1]:
            raise ValueError("Supply a seasonal period from 1 to the history length")
        state.update(target_channel=int(target_channel), lag=int(lag))
        return state
    if name == "ts_ridge":
        from sklearn.linear_model import Ridge
        weights = (np.median(y)/y)**2 if loss == "rmspe" else None
        state["model"] = Ridge(alpha=ridge_alpha).fit(
            x.reshape(len(x), -1), y, sample_weight=weights
        )
        return state
    if name == "rf_regressor":
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(n_estimators=ntree, max_features=max(1, round(x.shape[1]/3)),
            min_samples_leaf=max(1, round(np.sqrt(len(x))/2)), random_state=seed, n_jobs=n_jobs)
        w = (np.median(y) / y)**2 if loss == "rmspe" else None
        state["model"] = model.fit(x, y, sample_weight=w)
        return state

    if min(epochs, batch_size, width, heads, layers) < 1 or lr <= 0:
        raise ValueError("Training sizes and learning rate must be positive")
    uses_attention = causal_attention or name in _ENCODERS
    if uses_attention and width % heads:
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
        if name == "patchtst":
            patch_len = min(4, a.shape[1]) if patch_len is None else patch_len
            stride = max(1, patch_len // 2) if stride is None else stride
            model = _PatchTST(state["shape"], width, heads, layers, dropout, patch_len, stride,
                              causal_attention=causal_attention, adapter_size=adapter_size,
                              activation=activation)
            state.update(patch_len=patch_len, stride=stride)
        elif name == "dlinear":
            model = _DLinear(state["shape"], kernel)
        elif name == "tcn":
            model = _TCN(state["shape"], width, kernel, layers, dropout,
                         heads=heads, causal_attention=causal_attention)
        else:
            model = _Network(name, state["shape"], width, heads, layers, dropout,
                             adapter_size, activation)
        model = model.to(device)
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
            state["val_score"] = float(np.sqrt(best) if loss == "rmspe" else best)
        model.eval()
    return state


TS_MODEL_REGISTRY = {
    name: {"name": name, "fit": partial(_fit, name), "predict": _predict}
    for name in ("naive", "seasonal_naive", "ts_ridge", "rf_regressor",
                 "dlinear", "tcn", "gru", "lstm", "transformer", "patchtst",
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
        self._prefix_on_conflict = False

    @classmethod
    def from_file(cls, path, **config):
        """Load a trusted local Python registry, including files with parentheses.

        This executes the selected file locally. Its dependencies must be installed.
        Native forecasters and detectors keep their original calling conventions.
        """
        from pathlib import Path
        from runpy import run_path

        path = Path(path).expanduser().resolve(strict=True)
        if path.suffix != ".py":
            raise ValueError("Expected a trusted Python registry file")
        namespace = run_path(str(path))
        exported = {}
        if not config:
            for key in ("MODEL_REGISTRY", "TS_MODEL_REGISTRY"):
                if isinstance(namespace.get(key), Mapping):
                    for name, item in namespace[key].items():
                        if name in exported and item is not exported[name]:
                            raise KeyError(f"Conflicting native exports for {name!r}")
                        exported[name] = item
        if exported:
            obj = cls(exported)
        else:
            for key in ("ModelRegistry", "default_model_registry"):
                if callable(namespace.get(key)):
                    obj = cls(namespace[key](**config))
                    break
            else:
                raise ValueError("No model registry mapping or factory in the selected file")
        obj._prefix_on_conflict = True
        return obj

    def as_r_style_dict(self):
        original = self.base if isinstance(self.base, Mapping) else self.base.as_r_style_dict()
        models = dict(original)
        for name, adapter in TS_MODEL_REGISTRY.items():
            key = "ts_rf_regressor" if name == "rf_regressor" else name
            if key in models and self._prefix_on_conflict:
                key = "scalar_" + key
            if key in models:
                raise KeyError(f"Refusing to overwrite existing model {key!r}")
            models[key] = dict(adapter, name=key)
        return models


def train(model, X_train, y_train=None, X_test=None, *, seed=20270101,
          registry=None, indices=None, n_layers=None, adapter_size=None,
          activation=None, **kwargs):
    """Fit an adapter and optionally predict. Pass registry= for merged string keys.

    For the scalar adapters, indices selects lag columns on a wide frame
    (oldest to newest), or channels on a 3-D panel. The two persistence
    adapters also work without labels. Native registry calls are forwarded.

    For Transformer variants and PatchTST, n_layers controls encoder depth
    and adapter_size adds a shared two-linear-layer regression head. Use
    activation="gelu" (default), "relu", "silu" or "tanh" in both the feed-
    forward network and adapter. The scalar output stays linear.
    Pass "logspace" or a positive grid to n_layers or adapter_size together
    with val=(X_val, y_val). search_results contains validation MSE or RMSPE.
    Omitted settings retain one encoder block and the legacy linear head.

    causal_attention=True adds a masked attention block to tcn or masks
    attention across patchtst patches. Always end the input at forecast time.
    """
    if isinstance(model, str):
        entries = TS_MODEL_REGISTRY if registry is None else registry
        if model == "ts_rf" and model not in entries:
            model = "rf_regressor" if registry is None else "ts_rf_regressor"
        model = entries[model]
    if indices is not None:
        kwargs["indices"] = indices
    if n_layers is not None:
        kwargs["n_layers"] = n_layers
    if adapter_size is not None:
        kwargs["adapter_size"] = adapter_size
    if activation is not None:
        kwargs["activation"] = activation
    fitted = model["fit"](X_train, y_train, seed=seed, **kwargs)
    if X_test is None:
        return fitted
    return fitted, model["predict"](fitted, X_test)
