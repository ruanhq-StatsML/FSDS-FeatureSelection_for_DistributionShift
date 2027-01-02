"""Shared model registry with scalar forecasting from (sample, time, channel) sequences.

    from timeseries_config import ModelRegistry, TS_MODEL_REGISTRY, train
    reg = ModelRegistry(base=existing_models, post_train=policy_adapters)
    reg.register_torch("my_net", build)
    fitted, pred = reg.train("ts_forecast", "my_net", X_train, y_train, X_test)

    model = TS_MODEL_REGISTRY["itransformer"]
    fitted = train(model, X_train, y_train, n_epoch=5)
    more = inference(fitted, X_new)

Split windows upstream. Only training histories enter scaling and pretraining.
Use ModelRegistry(base=..., post_train=...) for task-specific model collections.
"""
import math
from collections.abc import Mapping
from copy import deepcopy
from functools import partial

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["ModelRegistry", "TS_MODEL_REGISTRY", "train", "train_epoch", "inference",
           "correlation_report", "CausalBlock", "CausalAttentionBlock"]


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
    if torch.is_tensor(X):
        X = X.detach().float().cpu().numpy()
    a = np.asarray(X, dtype=np.float32)
    if a.ndim == 2:
        a = a[:, :, None]
    if a.ndim != 3 or min(a.shape) < 1 or np.isinf(a).any():
        raise ValueError("Expected [N,T,F] or univariate [N,T] without infinities")
    return a


def _target(y, n, loss):
    if torch.is_tensor(y):
        y = y.detach().cpu().numpy()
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
    if state["name"] == "ctlite":
        # Preserve the observation mask and keep clock coordinates unscaled.
        out = ((a - state["mean"]) / state["scale"]).astype(np.float32, order="C")
        j = state["time_channel"]
        if j is not None:
            clock = a[..., j]
            if (not np.isfinite(clock).all() or (clock < 0).any() or
                    (clock > state["query_time"]).any() or (np.diff(clock, axis=1) < 0).any()):
                raise ValueError("time_channel must be sorted, finite and within [0, query_time]")
            out[..., j] = clock
        return out
    a = np.where(np.isnan(a), state["mean"], a)
    if state["name"] in ("naive", "seasonal_naive"):
        return a
    if state["name"] == "rf_regressor":
        return a.reshape(len(a), -1)
    # Keep the same tensor strides for equivalent windows from different frame layouts.
    return ((a - state["mean"]) / state["scale"]).astype(np.float32, order="C")


_ATTENTION = {"transformer", "itransformer", "transformer_itransformer",
               "patchtst", "cpformer", "tvts"}
_ENCODERS = _ATTENTION | {"tstruct", "ctlite", "kgo", "orangetree"}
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


def inference(state, X):
    """Apply the fitted history selection, scaling and output transform to new windows."""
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
    if any(item.ndim != 1 for item in out) or sum(map(len, out)) != len(a):
        raise ValueError("forward must return one scalar per sample with shape [B]")
    y = np.concatenate(out).astype(float) * state["y_scale"] + state["y_mean"]
    return np.exp(y) if state["loss"] == "rmspe" else y


def train_epoch(model, X, y, optimizer, *, batch_size=256, log_scale=None, crps_weight=0.):
    """One pass over [N,T,D] tensors, returning mean loss per sample.

    X and y are in model units. The default is MSE. train() passes log_scale
    when fitting normalized log targets for the relative-error objective.
    """
    device = next(model.parameters()).device
    X = torch.as_tensor(X, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)
    if X.ndim != 3 or min(X.shape) < 1 or y.shape not in ((len(X),), (len(X), 1)):
        raise ValueError("Expected X [N,T,D] and y [N] or [N,1]")
    y = y.reshape(-1)
    model.train()
    total = torch.zeros((), device=device)
    for ids in torch.randperm(len(X)).split(batch_size):
        optimizer.zero_grad(set_to_none=True)
        xb, yb = X[ids].to(device), y[ids].to(device)
        if crps_weight:
            point, aux = model.training_terms(xb, yb)
        else:
            point, aux = model(xb), None
        if point.shape != yb.shape:
            raise ValueError("forward must return one scalar per sample with shape [B]")
        residual = point - yb
        if log_scale is not None:
            residual = torch.expm1(residual * log_scale)
        error = residual.square().mean()
        if aux is not None:
            error = error + crps_weight * aux
        if not torch.isfinite(error):
            raise FloatingPointError("Non-finite loss")
        error.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        total += error.detach() * len(ids)
    return total.item() / len(X)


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
    if name in ("ctlite", "orangetree") and depths != [1]:
        raise ValueError(f"{name} does not use configurable n_layers")
    if name not in _ENCODERS and kwargs.get("_builder") is None:
        if adapter_size is not None or activation != "gelu" or len(depths) > 1:
            raise ValueError("Adapter, activation and grid options require a configurable encoder")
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


def _fit_one(name, X, Y=None, seed=20270101, *, loss="mse", val=None, epochs=None,
         n_epoch=None, optimizer=None, lr_scheduler=None,
         batch_size=256, lr=.002, width=32, heads=4, layers=1, dropout=.1,
         device="cpu", ntree=150, n_jobs=1, patch_len=None, stride=None,
         kernel=3, ridge_alpha=.25, target_channel=None, period=None, indices=None,
         causal_attention=False, adapter_size=None, activation="gelu",
         patch_sizes=None, k_structure=4, rank=None, rates=(0., 1., 4., 16.),
         time_channel=None, query_time=1., source_dir=None, source_config=None,
         pretrain_method=None, pretrain_epochs=1, crps_weight=.1,
         _builder=None, model_kwargs=None):
    if epochs is not None and n_epoch is not None:
        raise ValueError("Specify only one of n_epoch and epochs")
    epochs = n_epoch if n_epoch is not None else (6 if epochs is None else epochs)
    if isinstance(epochs, bool) or not isinstance(epochs, (int, np.integer)) or epochs < 1:
        raise ValueError("n_epoch must be a positive integer")
    if (optimizer is not None or lr_scheduler is not None) and name in ("naive", "seasonal_naive", "ts_ridge", "rf_regressor"):
        raise ValueError("Optimizer and scheduler options require a torch model")
    if pretrain_method is not None and (pretrain_method != "olio" or name not in ("patchtst", "itransformer")):
        raise ValueError("Use pretrain_method='olio' with patchtst or itransformer")
    if time_channel is not None and name != "ctlite":
        raise ValueError("time_channel is available for ctlite")
    if patch_sizes is not None and name != "cpformer":
        raise ValueError("patch_sizes is available for cpformer")
    if name == "cpformer" and patch_len is not None:
        raise ValueError("Use patch_sizes for cpformer")
    if (source_dir is not None or source_config is not None) and name not in _EXTERNAL_SOURCES:
        raise ValueError("source_dir and source_config require a local-source adapter")
    if model_kwargs is not None and _builder is None:
        raise ValueError("model_kwargs requires register_torch")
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
    if name == "ctlite":
        if rank is not None and (isinstance(rank, (bool, np.bool_)) or not isinstance(rank, (int, np.integer))):
            raise ValueError("rank must be a positive integer up to the number of channels")
        if time_channel is not None:
            if (isinstance(time_channel, (bool, np.bool_)) or not isinstance(time_channel, (int, np.integer))
                    or a.shape[-1] < 2 or not 0 <= time_channel < a.shape[-1]):
                raise ValueError("time_channel must select a clock alongside at least one value channel")
        elif query_time < (a.shape[1] - 1) / a.shape[1]:
            raise ValueError("query_time must not precede the last history timestamp")
        if not np.isfinite(query_time) or query_time < 0:
            raise ValueError("query_time must be finite and nonnegative")
        state.update(time_channel=time_channel, query_time=float(query_time))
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
    uses_attention = causal_attention or name in _ATTENTION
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
        if _builder is not None:
            model = _builder(state["shape"], width=width, heads=heads, n_layers=layers,
                             dropout=dropout, adapter_size=adapter_size, activation=activation,
                             **(model_kwargs or {}))
            if not isinstance(model, nn.Module):
                raise TypeError("Expected a torch.nn.Module from build")
        elif name == "cpformer":
            model = _CPformer(state["shape"], width, heads, layers, dropout, patch_sizes,
                              adapter_size, activation)
            state["patch_sizes"] = model.patch_sizes
        elif name == "tstruct":
            model = _TStruct(state["shape"], width, layers, dropout, patch_len, k_structure,
                             4 if rank is None else rank, adapter_size, activation)
            state.update(patch_len=model.patch_len, k_structure=k_structure)
        elif name == "ctlite":
            model = _CTLite(state["shape"], width, rank, rates, time_channel, query_time,
                            adapter_size, activation, dropout)
        elif name == "kgo":
            if not np.isfinite(crps_weight) or crps_weight < 0:
                raise ValueError("crps_weight must be finite and nonnegative")
            model = _KGO(state["shape"], width, layers, dropout, patch_len, adapter_size, activation)
            state.update(patch_len=model.patch_len, crps_weight=crps_weight)
        elif name in _EXTERNAL_SOURCES:
            model = _ExternalForecast(name, state["shape"], width, heads, layers, dropout,
                                      adapter_size, activation, source_dir, source_config)
        elif name == "patchtst":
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
        if pretrain_method == "olio":
            state["pretrain_method"] = "olio"
            state["pretrain_losses"] = _olio_pretrain(
                model, name, data, epochs=pretrain_epochs, batch_size=batch_size,
                lr=lr, device=device, seed=seed)
        # Each model (including each grid candidate) owns new optimization state.
        factory = torch.optim.AdamW if optimizer is None else optimizer
        if not callable(factory):
            raise TypeError("Pass an optimizer factory such as torch.optim.AdamW")
        opt = factory(model.parameters(), lr=lr)
        if lr_scheduler is not None and not callable(lr_scheduler):
            raise TypeError("Pass lr_scheduler as a factory taking the new optimizer")
        schedule = lr_scheduler(opt) if lr_scheduler is not None else None
        if schedule is not None and (getattr(schedule, "optimizer", opt) is not opt
                                     or not callable(getattr(schedule, "step", None))):
            raise ValueError("lr_scheduler must use the same optimizer")
        state.update(history=[], lr_history=[])
        for epoch in range(1, epochs+1):
            state["lr_history"].append(float(opt.param_groups[0]["lr"]))
            score = train_epoch(model, data, target, opt, batch_size=batch_size,
                                log_scale=state["y_scale"] if loss == "rmspe" else None,
                                crps_weight=crps_weight if name == "kgo" else 0.)
            state["history"].append(score)
            if val is not None:
                pred = inference(state, xv)
                score = np.mean((pred/yv-1)**2 if loss=="rmspe" else (pred-yv)**2)
                if score < best:
                    best, best_weights = score, deepcopy(model.state_dict())
                    state["best_epoch"] = epoch
            if isinstance(schedule, torch.optim.lr_scheduler.ReduceLROnPlateau):
                schedule.step(float(score))
            elif schedule is not None:
                schedule.step()
        if val is not None:
            if best_weights is None:
                raise FloatingPointError("Non-finite validation loss")
            model.load_state_dict(best_weights)
            state["val_score"] = float(np.sqrt(best) if loss == "rmspe" else best)
        model.eval()
    return state


TS_MODEL_REGISTRY = {
    name: {"name": name, "fit": partial(_fit, name), "predict": inference}
    for name in ("naive", "seasonal_naive", "ts_ridge", "rf_regressor",
                 "dlinear", "tcn", "gru", "lstm", "transformer", "patchtst",
                 "itransformer", "transformer_itransformer", "tstruct", "cpformer",
                 "ctlite", "kgo", "tvts", "orangetree")
}


def _export(source):
    if isinstance(source, Mapping):
        return dict(source)
    return dict(source.as_r_style_dict())


class ModelRegistry:
    """One instance owns three independent namespaces.

    Supply base and post_train as exported dictionaries or factories.
    The default looks for the original model_registry_class module.
    Use base={} to skip native model discovery.
    """

    def __init__(self, base=None, *, post_train=None, **config):
        if base is None:
            try:
                if __package__:
                    from .model_registry_class import ModelRegistry as OriginalRegistry
                else:
                    from model_registry_class import ModelRegistry as OriginalRegistry
            except ModuleNotFoundError as exc:
                # Never hide missing dependencies inside an installed factory.
                expected = f"{__package__}.model_registry_class" if __package__ else "model_registry_class"
                if exc.name != expected or config:
                    raise
                base = {}
            else:
                base = OriginalRegistry(**config)
        elif config:
            raise TypeError("Configure the original factory before passing it as base")
        self.base = base
        self._prefix_on_conflict = False
        self._groups = {"modeling": _export(base),
                        "ts_forecast": {k: dict(v) for k, v in TS_MODEL_REGISTRY.items()},
                        "post_train": {}}
        if post_train is not None:
            for name, item in _export(post_train).items():
                self.register("post_train", name, item)

    def __getitem__(self, family):
        from types import MappingProxyType
        return MappingProxyType(self._groups[family.lower()])

    def register(self, family, name, adapter=None, **functions):
        """Add one adapter. Pass an object, a mapping or the named callables."""
        family = family.lower()
        group = self._groups[family]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("A nonempty model name is required")
        if name in group:
            raise KeyError(f"{family}/{name} is already registered")
        if adapter is not None and functions:
            raise TypeError("Supply an adapter or named callables")
        keys = (("model_config", "model_fit", "inference") if family == "post_train"
                else ("fit", "predict"))
        if functions and functions.keys() - set(keys):
            raise TypeError(f"Unknown fields {sorted(functions.keys() - set(keys))}")
        obj = adapter if adapter is not None else functions
        fields = {k: obj.get(k) if isinstance(obj, Mapping) else getattr(obj, k, None)
                  for k in keys}
        if not all(callable(f) for f in fields.values()):
            raise TypeError("Expected callable fields " + ", ".join(keys))
        group[name] = dict(name=name, **fields)
        return self

    def register_torch(self, name, build):
        """Add build((T,D), **options) -> nn.Module. Forward maps [B,T,D] to [B].

        Build receives width, heads, n_layers, dropout, adapter_size and activation.
        Pass other constructor settings in model_kwargs at training time.
        """
        if not callable(build):
            raise TypeError("build must be callable")
        return self.register("ts_forecast", name, fit=partial(_fit, name, _builder=build),
                             predict=inference)

    def train(self, family, name, X_train, y_train=None, X_test=None, *,
              seed=None, inference_kwargs=None, **kwargs):
        """Fit one adapter. For post_train pass model= and optional optimizer=."""
        entry = self[family][name]
        if family.lower() != "post_train":
            if inference_kwargs is not None:
                raise TypeError("inference_kwargs is reserved for post_train")
            return train(entry, X_train, y_train, X_test, seed=seed, **kwargs)
        if y_train is not None:
            raise ValueError("Post-training expects targets inside train_data. Use X_test= for prompts.")
        if "model" not in kwargs:
            raise TypeError("Pass model= for post_train")
        if (callable(X_train) or callable(kwargs.get("optimizer"))
                or any(k in kwargs for k in ("n_epoch", "lr_scheduler", "config"))):
            if __package__:
                from .posttraining_config import train as post_train
            else:
                from posttraining_config import train as post_train
            return post_train(entry, X_train, X_test, seed=seed,
                              inference_kwargs=inference_kwargs, **kwargs)
        fit_kwargs = {"model": kwargs.pop("model")}
        if "optimizer" in kwargs:
            fit_kwargs["optimizer"] = kwargs.pop("optimizer")
        config = entry["model_config"](seed=20270101 if seed is None else seed, **kwargs)
        fitted = entry["model_fit"](config, X_train, **fit_kwargs)
        if X_test is None:
            return fitted
        return fitted, entry["inference"](fitted, X_test, **(inference_kwargs or {}))

    def inference(self, family, name, fit_obj, X_new, **kwargs):
        entry = self[family][name]
        fn = entry["inference" if family.lower() == "post_train" else "predict"]
        return fn(fit_obj, X_new, **kwargs)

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

    def as_r_style_dict(self, family=None):
        """Export a family, or keep the legacy flat modeling + sequence dictionary."""
        if family is not None:
            return dict(self[family])
        models = dict(self["modeling"])
        for name, adapter in self["ts_forecast"].items():
            key = "ts_rf_regressor" if name == "rf_regressor" else name
            if key in models and self._prefix_on_conflict:
                key = "scalar_" + key
            if key in models:
                raise KeyError(f"Refusing to overwrite existing model {key!r}")
            models[key] = dict(adapter, name=key)
        return models


def train(method=None, X_train=None, y_train=None, X_test=None, *, n_epoch=None,
          optimizer=None, lr_scheduler=None, config=None, seed=None, registry=None, **kwargs):
    """Fit an adapter and optionally predict. Pass registry= for merged string keys.

    Neural models accept X [N,T,D], y [N], optimizer(params, lr=...) and
    lr_scheduler(optimizer) factories. Explicit keywords override config.
    Fit history holds one training objective and learning rate per epoch.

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
    if method is None:
        method = kwargs.pop("model", None)  # previous keyword
    if isinstance(method, str):
        entries = TS_MODEL_REGISTRY if registry is None else registry
        if isinstance(entries, ModelRegistry):
            entries = entries["ts_forecast"]
        if method == "ts_rf" and method not in entries:
            method = "ts_rf_regressor" if "ts_rf_regressor" in entries else "rf_regressor"
        method = entries[method]
    options = dict(config or {})
    if n_epoch is not None or "epochs" in kwargs:
        options.pop("n_epoch", None)
        options.pop("epochs", None)
    options.update(kwargs)
    for key, value in (("n_epoch", n_epoch), ("optimizer", optimizer),
                       ("lr_scheduler", lr_scheduler), ("seed", seed)):
        if value is not None:
            options[key] = value
    options.setdefault("seed", 20270101)
    fitted = method["fit"](X_train, y_train, **options)
    if X_test is None:
        return fitted
    return fitted, method["predict"](fitted, X_test)


def correlation_report(y, prediction, *, by=None, metrics=None):
    """Compare aligned holdout rows, in input group order. A constant has NaN correlation.

    Use by= for one grouping vector or a DataFrame of grouping keys. Rows are
    paired by position. Reject mismatched pandas indexes instead of realigning.
    Each additional metric is a scalar function of (y_true, y_pred).
    """
    import pandas as pd

    def vector(x):
        a = np.asarray(x, dtype=float)
        if a.ndim == 2 and a.shape[1] == 1:
            a = a[:, 0]
        if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
            raise ValueError("Expected a nonempty, finite scalar vector")
        return a

    actual, pred = vector(y), vector(prediction)
    if len(actual) != len(pred):
        raise ValueError("Mismatched lengths")
    indexes = [x.index for x in (y, prediction, by) if isinstance(x, (pd.Series, pd.DataFrame))]
    if any(not idx.equals(indexes[0]) for idx in indexes[1:]):
        raise ValueError("Mismatched pandas indexes")
    metrics = dict(metrics or {})
    if set(metrics) & {"n", "pearson", "spearman", "mae"}:
        raise ValueError("Choose distinct metric names")
    if by is None:
        groups = [("all", np.arange(len(pred)))]
        index_names = ["group"]
    else:
        keys = by if isinstance(by, pd.DataFrame) else pd.DataFrame({"group": np.asarray(by)})
        if not keys.shape[1] or len(keys) != len(actual) or not keys.columns.is_unique:
            raise ValueError("Supply one group assignment per row with distinct column names")
        keys = keys.reset_index(drop=True)
        index_names = list(keys.columns)
        rows = keys.groupby(index_names, sort=False, dropna=False, observed=True).indices
        groups = sorted(rows.items(), key=lambda item: item[1][0])

    def corr(u, v):
        if len(u) < 2 or np.ptp(u) == 0 or np.ptp(v) == 0:
            return np.nan
        return float(np.corrcoef(u, v)[0, 1])

    labels, records = [], []
    for label, ids in groups:
        labels.append(label)
        a, p = actual[ids], pred[ids]
        records.append(dict(n=len(a), pearson=corr(a, p),
                            spearman=corr(pd.Series(a).rank().values, pd.Series(p).rank().values),
                            mae=np.mean(np.abs(a - p)),
                            **{k: metric(a, p) for k, metric in metrics.items()}))
    index = (pd.MultiIndex.from_tuples(labels, names=index_names) if len(index_names) > 1
             else pd.Index(labels, name=index_names[0]))
    return pd.DataFrame(records, index=index)


# TStruct, adapted from yangzeli/TStruct@5b9eb393a092c14d28d08395b63de809accd115a
# models/TStruct.py and layers/{Embed,Invertible}.py. MIT notice below.
# Changes include selectable activation, short histories and a scalar readout.
# Temporal Structure Encoder
class _TStructureLayer(nn.Module):
    def __init__(self, d_model, d_ff, n_p, enc_in, k_structure, attn_dropout=0, dropout=0.3, e_layers=1, activation="gelu"):
        super(_TStructureLayer, self).__init__()
        self.d_model = d_model
        self.k_structure = k_structure
        self.enc_in = enc_in
        self.n_p = n_p
        self.proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.use_residual = (e_layers > 1)

        self.ts_structure = nn.Parameter(torch.randn(k_structure, n_p, n_p))
        nn.init.orthogonal_(self.ts_structure)

        self.channel_query = nn.Parameter(torch.randn(enc_in, k_structure))
        nn.init.normal_(self.channel_query, mean=0, std=1.0)

        self.instance_query = nn.Sequential(
            nn.Linear(d_model, max(1, d_model // 4)),
            nn.Tanh(),
            nn.Linear(max(1, d_model // 4), k_structure)
        )

        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            _ACTIVATIONS[activation](),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        B, C, n, d = x.shape
        residual = x

        x_flat = x.reshape(-1, d) # (B*C*n, d)
        z_flat = self.proj(x_flat) # (B*C*n, d)
        z = z_flat.view(B, C, n, d)

        static_coef = self.channel_query.unsqueeze(0).expand(B, -1, -1) # (B, C, k_structure)

        x_summary = x.mean(dim=2)
        dynamic_coef = self.instance_query(x_summary) # (B, C, k_structure)

        final_coef = static_coef  +  dynamic_coef # (B, C, k_structure)

        norm_coef = torch.softmax(final_coef, dim=-1)

        norm_coef_flat = norm_coef.view(B*C, self.k_structure) # (B*C, k)
        ts_structure = self.ts_structure
        structure_flat = ts_structure.view(self.k_structure, -1) # (k, n*n)
        ts = torch.matmul(norm_coef_flat, structure_flat).view(B*C, n, n)

        ts = torch.softmax(ts, dim=-1) # (B*C, n, n)
        ts = self.attn_dropout(ts)


        z_in = z.reshape(B*C, n, d)
        x_enc = torch.bmm(ts, z_in)  # (B*C, n, d)


        x_enc = x_enc.view(B, C, n, d)

        if self.use_residual:
            x_enc = x_enc + residual

        x_enc = x_enc.reshape(-1, d)
        x_enc = self.mlp(x_enc) + x_enc

        x_enc = x_enc.view(B, C, n, d)

        return x_enc

# Parameter-efficient Channel Adaptation Head _PCAHead
class _PCAHead(nn.Module):
    def __init__(self, d_model, n_p, pred_len, k_structure, r=4,  head_dropout=0.1):
        super().__init__()
        self.in_features = n_p * d_model
        self.out_features = pred_len
        self.r = r

        # Base Projection (Shared)
        self.base_head = nn.Linear(self.in_features, self.out_features, bias=False)

        # Low Rank Adaptations (K structure)
        self.lr_A = nn.Parameter(torch.randn(k_structure, self.in_features, r))
        self.lr_B = nn.Parameter(torch.randn(k_structure, r, self.out_features))
        self._reset_parameters()

        self.dropout = nn.Dropout(head_dropout)

    def _reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_head.weight, a=5**0.5)
        nn.init.kaiming_uniform_(self.lr_A, a=5**0.5)
        nn.init.zeros_(self.lr_B)

    def forward(self, x_enc, channel_coeff):

        B, C, n, d = x_enc.shape
        x_flat = x_enc.reshape(B, C, -1)  # [B, C, d_in]
        out = self.base_head(x_flat)
        coefficients = torch.softmax(channel_coeff, dim=-1)
        coefficients = self.dropout(coefficients)
        K, In, r = self.lr_A.shape
        W_down = (coefficients @ self.lr_A.view(K, -1)).view(C, In, r)
        Out = self.out_features
        W_up = (coefficients @ self.lr_B.view(K, -1)).view(C, r, Out)
        x_perm = x_flat.permute(1, 0, 2)
        delta = torch.bmm(x_perm, W_down)
        delta = torch.bmm(delta, W_up)
        delta = delta.permute(1, 0, 2)
        return out + delta



class _TStruct(nn.Module):
    def __init__(self, shape, width, layers, dropout, patch_len, k_structure,
                 rank, adapter_size, activation):
        super().__init__()
        length, channels = shape
        p = max(1, min(16, length // 4)) if patch_len is None else patch_len
        k = k_structure
        for key, val in (("patch_len", p), ("k_structure", k), ("rank", rank)):
            if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)) or val < 1:
                raise ValueError(f"{key} must be a positive integer")
        if p > length:
            raise ValueError("patch_len exceeds history length")
        self.patch_len = int(p)
        self.left = (-length) % p
        n = (length + self.left) // p
        self.patch = nn.Sequential(nn.Linear(p, width, bias=False), nn.Dropout(dropout))
        self.encoder = nn.Sequential(*[
            _TStructureLayer(width, 4*width, n, channels, k, dropout=dropout,
                             e_layers=layers, activation=activation)
            for _ in range(layers)])
        self.head = _PCAHead(width, n, 1, k, r=rank, head_dropout=dropout)
        self.channel_coeff = nn.Parameter(torch.randn(channels, k))
        self.readout = _regression_head(channels, adapter_size, activation, dropout)

    def forecast(self, x):
        mu = x.mean(1)
        scale = (x.var(1, correction=int(x.size(1) > 1)) + 1e-7).sqrt()
        history = ((x - mu[:, None]) / scale[:, None]).transpose(1, 2)
        if self.left:
            history = F.pad(history, (self.left, 0), mode="replicate")
        latent = self.encoder(self.patch(history.unflatten(2, (-1, self.patch_len))))
        return self.head(latent, self.channel_coeff).squeeze(-1) * scale + mu

    def forward(self, x):
        return self.readout(self.forecast(x)).squeeze(-1)


# CTLite, SSMa913/NICLab-CTLite@5d6d2fa5bc6cfd7edbfa86dbeddbf33af2837740.
# Original ctlite/model.py core, renamed to keep the standalone namespace small.
# The scalar head, missingness and timestamp adapter below are local additions.
class _CTLiteCore(nn.Module):

    def __init__(self, channels, rank, width, rates):
        nn.Module.__init__(self)
        self.n = channels
        if not 1 <= rank <= self.n or width < 1:
            raise ValueError('Rank must be in [1, channels]; width must be positive')
        if len(rates) < 2 or rates[0] != 0 or any((not math.isfinite(x) or x < 0 for x in rates)):
            raise ValueError('Keep at least two finite nonnegative scales, including zero')
        if any((a >= b for a, b in zip(rates, rates[1:]))):
            raise ValueError('Decay rates must be strictly increasing')
        self.register_buffer('rates', torch.tensor(rates, dtype=torch.float32))
        self.k = len(rates)
        self.weights = nn.Parameter(torch.zeros(self.n, 2 * self.k + 2))
        self.bias = nn.Parameter(torch.zeros(self.n))
        self.log_damping = nn.Parameter(torch.full((self.n,), 1.0))
        self.borrow_in = nn.Parameter(torch.randn(self.n, rank) / math.sqrt(self.n))
        self.borrow_out = nn.Parameter(torch.zeros(rank, self.n))
        self.gate = nn.Parameter(torch.zeros(self.n, 3))
        self.shared = nn.Sequential(nn.Linear(2 * self.k + 5, width), nn.Tanh(), nn.Linear(width, 1))
        nn.init.zeros_(self.shared[-1].weight)
        nn.init.zeros_(self.shared[-1].bias)

    def encode(self, x, x_mark, x_mask):
        """Return multiscale levels/slopes and channel reliability from history."""
        m = (x_mask > 0).to(x.dtype)
        x = torch.where(m.bool(), x, torch.zeros_like(x))
        t = x_mark[..., 0] if x_mark.ndim == 3 else x_mark
        # Center times at the latest observed history timestamp across channels.
        observed = m.any(-1)
        origin = t.masked_fill(~observed, -1000000.0).amax(1).clamp_min(0)
        tr = t - origin[:, None]
        # The lower exponent bound is numerical protection, not a time horizon.
        w = torch.exp((self.rates[None, :, None] * tr[:, None]).clamp(-60, 0))
        mass = torch.bmm(w, m).clamp_min(1e-06)
        means = torch.bmm(w, x) / mass
        mt = torch.bmm(w * tr[:, None], m) / mass
        mtt = torch.bmm(w * tr[:, None].square(), m) / mass
        mtx = torch.bmm(w * tr[:, None], x) / mass
        variance = (mtt - mt.square()).clamp_min(0)
        # Ridge stabilization and effective-count shrinkage limit unsupported slopes.
        slope = (mtx - mt * means) / (variance + 0.001)
        neff = mass.square() / torch.bmm(w.square(), m).clamp_min(1e-06)
        slope = slope * ((neff - 1).clamp_min(0) / (neff + 1))
        last_t, idx = t[:, :, None].expand_as(m).masked_fill(~m.bool(), -1000000.0).max(1)
        valid = m.any(1).to(x.dtype)
        last = x.gather(1, idx[:, None]).squeeze(1) * valid
        age = (origin[:, None] - last_t).clamp(0, 1) * valid + (1 - valid)
        count = m.sum(1)
        return dict(last=last, means=means.transpose(1, 2), slope=slope.transpose(1, 2), count=count, age=age, valid=valid, origin=origin)

    def decode(self, z, y_mark):
        """Predict at query timestamps using bounded local and cross-variable terms."""
        q = y_mark[..., 0] if y_mark.ndim == 3 else y_mark
        dt = (q - z['origin'][:, None]).clamp_min(0)
        damp = F.softplus(self.log_damping)[None, None, :]
        elapsed = dt[:, :, None] + z['age'][:, None, :]
        horizon = -torch.expm1(-elapsed * damp) / damp
        last = z['last'][:, None, :]
        means = z['means'][:, None, :, :].expand(-1, q.shape[1], -1, -1)
        delta = means - last[:, :, :, None]
        slope = z['slope'][:, None, :, :] * horizon[:, :, :, None]
        features = torch.cat([delta, slope, last.expand(-1, q.shape[1], -1)[..., None], (last * torch.expm1(-elapsed * damp))[..., None]], -1)
        pred = last + (features * self.weights[None, None]).sum(-1) + self.bias
        reliability = torch.stack([z['age'], 1 / (z['count'] + 1), z['valid']], -1)
        shared_inputs = torch.cat([features, reliability[:, None].expand(-1, q.shape[1], -1, -1)], -1)
        pred = pred + self.shared(shared_inputs).squeeze(-1)
        confidence = z['valid'] * torch.exp(-z['age'] * F.softplus(self.log_damping)[None])
        context = z['last'] * confidence @ self.borrow_in @ self.borrow_out
        gate = torch.sigmoid((reliability * self.gate[None]).sum(-1))
        pred = pred + context[:, None, :] * gate[:, None, :] * torch.exp(-dt[:, :, None] * damp)
        return pred

    def forward(self, x, x_mark, x_mask, y_mark, **unused):
        """Predict [batch, query time, channel]; targets never enter the model."""
        return self.decode(self.encode(x, x_mark, x_mask), y_mark)


class _CTLite(nn.Module):
    """Mask incomplete histories. An optional clock column contains relative time."""

    def __init__(self, shape, width, rank, rates, time_channel, query_time,
                 adapter_size, activation, dropout):
        super().__init__()
        self.time_channel = time_channel
        self.query_time = query_time
        d = shape[1] - int(time_channel is not None)
        self.core = _CTLiteCore(d, min(4, d) if rank is None else rank, width, rates)
        self.readout = _regression_head(d, adapter_size, activation, dropout)

    def forward(self, x):
        if self.time_channel is None:
            times = torch.arange(x.size(1), device=x.device, dtype=x.dtype) / x.size(1)
            times = times.expand(len(x), -1)
        else:
            j = self.time_channel
            times = x[..., j]
            x = torch.cat((x[..., :j], x[..., j+1:]), dim=-1)
        mask = torch.isfinite(x)
        q = times.new_full((len(x), 1), self.query_time)
        channels = self.core(x.nan_to_num(), times, mask, q)
        return self.readout(channels[:, 0]).squeeze(-1)


# CPformer, adapted from https://github.com/sanzexstha/cpformer
# e722ea9560074f8418a7ee5ef6988a69004d404c (Apache-2.0).
# Changes: native PyTorch MHA, compact FFN, short-history defaults, a scalar
# regression adapter and no plotting or file I/O. See the bundled license.
def _cp_attention_mask(counts, patch_sizes):
    """True blocks attention. ETTh1.sh uses local_window=3 and stride=7."""
    index = torch.cat([torch.arange(n) for n in counts])
    size = torch.cat([torch.full((n,), p) for n, p in zip(counts, patch_sizes)])
    start = index * size
    end = start + size
    overlaps = (start[:, None] < end[None, :]) & (end[:, None] > start[None, :])
    distance = (index[:, None] - index[None, :]).abs()
    # Upstream interprets the stride as the gap between attended offsets.
    within = (distance <= 1) | (distance % 8 == 0)
    return ~torch.where(size[:, None] == size[None, :], within, overlaps)


class _CPBlock(nn.Module):
    """Masked attention followed by the upstream depthwise convolutional FFN."""

    def __init__(self, width, heads, dropout, activation):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        hidden = 2 * width
        self.ffn = nn.Sequential(
            nn.Conv1d(width, hidden, 1), _ACTIVATIONS[activation](), nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.Conv1d(hidden, width, 1), nn.Dropout(dropout),
        )

    def forward(self, x, mask):
        attended, _ = self.attention(x, x, x, attn_mask=mask, need_weights=False)
        x = self.norm1(x + self.drop(attended))
        return self.norm2(x + self.ffn(x.transpose(1, 2)).transpose(1, 2))


class _CPformer(nn.Module):
    """Cross-patch forecasting on observed histories [B,T,D], with a scalar readout.

    Channels share an encoder. Only the final adapter mixes channels. Attention
    is bidirectional inside the observed history, with a dense boolean mask.
    """

    def __init__(self, shape, width, heads, layers, dropout, patch_sizes=None,
                 adapter_size=None, activation="gelu"):
        super().__init__()
        length, channels = shape
        if patch_sizes is None:
            base = min(length, 96)
            patch_sizes = sorted({max(1, base // 4), max(1, base // 2), base})
        try:
            sizes = tuple(patch_sizes)
        except TypeError as exc:
            raise ValueError("patch_sizes must be a sequence of integers") from exc
        if not sizes or any(
            isinstance(p, bool) or not isinstance(p, (int, np.integer)) or not 1 <= p <= length
            for p in sizes
        ) or len(set(sizes)) != len(sizes):
            raise ValueError("patch_sizes must be distinct integers in [1, history length]")
        self.patch_sizes = tuple(map(int, sizes))
        self.counts = tuple((length + p - 1) // p for p in self.patch_sizes)
        self.register_buffer("attention_mask", _cp_attention_mask(self.counts, self.patch_sizes),
                             persistent=False)
        self.gain = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.projections = nn.ModuleList(nn.Linear(p, width) for p in self.patch_sizes)
        self.pre_norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList(
            _CPBlock(width, heads, dropout, activation) for _ in range(layers)
        )
        self.post_norm = nn.LayerNorm(width)
        self.scale_heads = nn.ModuleList(nn.Linear(n * width, 1) for n in self.counts)
        self.fuse = nn.Linear(len(self.counts), 1)
        self.readout = _regression_head(channels, adapter_size, activation, dropout)

    def forward(self, x):
        b, t, d = x.shape
        # RevIN statistics depend only on this window and this channel.
        mean = x.mean(dim=1, keepdim=True).detach()
        scale = (x.var(dim=1, keepdim=True, unbiased=False) + 1e-5).sqrt().detach()
        z = ((x - mean) / scale * self.gain + self.bias).transpose(1, 2)
        tokens = []
        for p, n, project in zip(self.patch_sizes, self.counts, self.projections):
            patches = F.pad(z, (0, n * p - t)).reshape(b * d, n, p)
            tokens.append(project(patches))
        h = self.pre_norm(torch.cat(tokens, dim=1))
        for block in self.blocks:
            h = block(h, self.attention_mask)
        parts = self.post_norm(h).split(self.counts, dim=1)
        forecasts = [head(part.flatten(1)) for head, part in zip(self.scale_heads, parts)]
        combined = self.fuse(torch.cat(forecasts, dim=1)).reshape(b, d)
        restored = (combined - self.bias) / (self.gain + 1e-10)
        restored = restored * scale[:, 0] + mean[:, 0]
        return self.readout(restored).squeeze(-1)


# Scalar adaptation of azencot-group/KGO at 010abf780ff0d0d7df769a48ac0bb041ea74c69a.
# See the embedded MIT notice for attribution and upstream source files.


class _KGOGate(nn.Module):
    """AUG with one target horizon. Return two probabilities per input channel."""

    def __init__(self, length, dropout):
        super().__init__()
        hidden = max(length // 4, 16)
        self.router = nn.Sequential(
            nn.Linear(length, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 2),
        )
        self.temperature = nn.Parameter(torch.ones(()))

    def forward(self, x):
        logits = self.router(x.transpose(1, 2))
        if self.training:
            return F.gumbel_softmax(logits, tau=self.temperature.clamp(.5, 2.), dim=-1)
        return logits.softmax(-1)


class _KGOLatents(nn.Module):
    """KoPE with two latent states per channel, z_N and z_N K."""

    def __init__(self, width):
        super().__init__()
        self.before = nn.LayerNorm(width)
        self.after = nn.LayerNorm(width)
        self.K = nn.Parameter(nn.init.orthogonal_(torch.empty(width, width)))

    def forward(self, last):
        # Retain the first transition even for scalar regression. Using just K^0
        # would make the point forecast independent of the learned operator.
        k = self.K / torch.linalg.matrix_norm(self.K, ord=2).clamp_min(1.)
        z = self.before(last)
        return self.after(torch.stack((z, z @ k), dim=-2)).flatten(-2)


class _KGOFlow(nn.Module):
    """KoFM for one scalar target. Lift, transport, reconstruct in a single step."""

    def __init__(self, width):
        super().__init__()
        d = min(width, 32)
        self.condition = nn.Linear(width, d)
        self.lift = nn.Linear(1, d)
        self.norm_in = nn.LayerNorm(d, eps=1e-6)
        self.lift_params = nn.Sequential(nn.SiLU(), nn.Linear(d, 3 * d))
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.A = nn.Parameter(.01 * torch.randn(d, d))
        self.b = nn.Parameter(torch.zeros(d))
        self.norm_out = nn.LayerNorm(d, eps=1e-6)
        self.recon_params = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.decode = nn.Linear(d, 1)
        # Fixed standard-normal midpoint quantiles integrate the scalar mean.
        # Forecasts are independent of the batch partition and the global RNG.
        q = (torch.arange(16, dtype=torch.float32) + .5) / 16
        self.register_buffer("noise", (2. ** .5) * torch.erfinv(2 * q - 1))

    def _transport(self, z, dt):
        if dt is None:
            return z @ torch.matrix_exp(self.A) + self.b
        # Eq. (4) with the 32 transport bins used by the upstream implementation.
        grid = torch.linspace(0., 1., 32, device=z.device, dtype=z.dtype)
        idx = (dt * 31).round().long().clamp(0, 31)
        exp_a = torch.matrix_exp(grid[:, None, None] * self.A)
        return (z.unsqueeze(-2) @ exp_a[idx]).squeeze(-2) + grid[idx][..., None] * self.b

    def forward(self, context, target=None, draws=8):
        c = self.condition(context).unsqueeze(1)
        shift, scale, gate = self.lift_params(c).chunk(3, -1)
        out_shift, out_scale = self.recon_params(c).chunk(2, -1)

        def generate(values, dt=None):
            z = self.lift(values.unsqueeze(-1))
            h = self.norm_in(z) * (1 + scale) + shift
            z = self._transport(z + gate * self.mlp(h), dt)
            return self.decode(self.norm_out(z) * (1 + out_scale) + out_shift).squeeze(-1)

        # Only this pure-noise path supplies the point prediction, during both fit and predict.
        point_samples = generate(self.noise.expand(len(context), -1))
        if target is None:
            return point_samples, None
        # Flow matching uses training labels to create interpolants for the CRPS loss only.
        eps = context.new_empty(len(context), draws).normal_()
        tau = torch.rand_like(eps)
        tau = tau.masked_fill(torch.rand_like(tau) < .5, 0.)
        x_tau = (1 - tau) * eps + tau * target.reshape(-1, 1)
        return point_samples, generate(x_tau, 1 - tau)


def _kgo_crps(samples, target):
    """Eq. (6) for [batch, draws], with a finite fallback for all-zero target batches."""
    target = target.reshape(-1)
    perm = torch.randperm(samples.shape[1], device=samples.device)
    energy = (samples - target[:, None]).abs().mean() - .5 * (samples - samples[:, perm]).abs().mean()
    q = torch.arange(1, 10, dtype=samples.dtype, device=samples.device) / 10.
    error = target[None, :] - torch.quantile(samples, q, dim=1)
    pinball = torch.maximum(q[:, None] * error, (q[:, None] - 1) * error)
    scale = target.abs().mean()
    scale = torch.where(scale > 1e-6, scale, torch.ones_like(scale))
    return .5 * energy + pinball.mean() / scale


class _KGO(nn.Module):
    """KGO scalar adapter for [B,T,D] inputs and an independently scaled scalar y.

    Replaces the original xLSTM with a per-channel patch GRU. Combines two
    KoPE states and context statistics via a learned channel readout before
    scalar KoFM. AUG uses the same channel weights. The registry scales y
    separately because it need not be one of the observed variables.
    """

    def __init__(self, shape, width, layers, dropout, patch_len=None,
                 adapter_size=None, activation="gelu"):
        super().__init__()
        length, channels = shape
        if width < 2:
            raise ValueError("KGO requires width >= 2 for latent normalization")
        p = min(4, length) if patch_len is None else patch_len
        if isinstance(p, (bool, np.bool_)) or not isinstance(p, (int, np.integer)) or not 1 <= p <= length:
            raise ValueError("KGO patch_len must be an integer in [1, history length]")
        self.patch_len = int(p)
        self.pad_left = (-length) % self.patch_len
        self.patch = nn.Linear(self.patch_len, width)
        self.encoder = nn.GRU(width, width, layers, batch_first=True,
                              dropout=dropout if layers > 1 else 0.)
        self.kope = _KGOLatents(width)
        self.readout = nn.Linear(2 * width + 2, width)
        self.channel_logits = nn.Parameter(torch.zeros(channels))
        self.gate = _KGOGate(length, dropout)
        self.det = _regression_head(width, adapter_size, activation, dropout)
        self.flow = _KGOFlow(width)

    def _streams(self, x, target=None):
        raw = x.transpose(1, 2)
        mean = raw.mean(-1, keepdim=True)
        scale = (raw.var(-1, keepdim=True, unbiased=False) + 1e-5).sqrt()
        u = (raw - mean) / scale
        if self.pad_left:
            u = F.pad(u, (self.pad_left, 0), mode="replicate")
        patches = u.flatten(0, 1).unfold(-1, self.patch_len, self.patch_len)
        last = self.encoder(self.patch(patches))[1][-1].reshape(len(x), x.size(-1), -1)
        features = torch.cat([self.kope(last), mean, scale], -1)
        weights = self.channel_logits.softmax(0)[None, :, None]
        c = (weights * self.readout(features)).sum(1)
        gates = (weights * self.gate(x)).sum(1)
        deterministic = gates[:, 1:] * self.det(c)
        prob, train_prob = self.flow(c, target)
        samples = gates[:, :1] * prob + deterministic
        aux = None if train_prob is None else gates[:, :1] * train_prob + deterministic
        return samples, aux

    def forward(self, x):
        return self._streams(x)[0].mean(1)

    def training_terms(self, x, y):
        samples, aux = self._streams(x, y)
        return samples.mean(1), _kgo_crps(aux, y)

    def crps_loss(self, x, y):
        return self.training_terms(x, y)[1]



# OliO adaptations of modules/oilo_v1_triangular_causal{,_channel_individual}.py
# and exp/exp_pretrain.py from https://github.com/eai-lab/OliO/tree/caa0c46fda2bb06f95a6bf6ef2da80b14b943f2c
#
# MIT License
#
# Copyright (c) 2026 Kwangryeol Park and Seulki Lee
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


class _OliOHead(nn.Module):
    """Shared across PatchTST channels, separate per iTransformer variable."""

    def __init__(self, width, groups):
        super().__init__()
        dim = max(8, min(128, width))
        self.projectors = nn.ModuleList(
            nn.Sequential(nn.Linear(width, 2*width), nn.BatchNorm1d(2*width),
                          nn.ReLU(), nn.Linear(2*width, dim))
            for _ in range(groups)
        )
        self.position = nn.Parameter(.02 * torch.randn(groups, dim))
        self.raw_K = nn.Parameter(.02 * torch.randn(groups, dim, dim))
        self.bias = nn.Parameter(torch.zeros(groups, dim))

    def project(self, h):
        return torch.stack([head(h[:, j]) for j, head in enumerate(self.projectors)],
                           dim=1) + self.position

    def forward(self, h0, h1, tau):
        z0, z1 = self.project(h0), self.project(h1)
        generator = torch.triu(self.raw_K, diagonal=1)

        def distance(source, target, shift):
            weight = torch.matrix_exp(generator * shift)
            pred = torch.einsum("gij,bgj->bgi", weight, source) + shift * self.bias
            return 1 - F.cosine_similarity(pred, target.detach(), dim=-1).mean()

        return .5 * (distance(z0, z1, tau) + distance(z1, z0, -tau))


def _olio_views(x, tau, max_tau):
    """Two contiguous, shifted crops from each row, left-padded to encoder length."""
    length = x.shape[1] - max_tau
    pair = torch.cat((x[:, :length], x[:, tau:tau+length]), dim=0)
    return F.pad(pair, (0, 0, max_tau, 0))


def _olio_pretrain(model, name, data, *, epochs, batch_size, lr, device, seed):
    """Warm-start only the encoder on training histories. Discard the shift head."""
    if name not in ("patchtst", "itransformer"):
        raise ValueError("OliO requires patchtst or itransformer")
    n, length, channels = data.shape
    if min(n, length, batch_size) < 2:
        raise ValueError("OliO needs >=2 training rows, >=2 time steps and batch_size >=2")
    if isinstance(epochs, bool) or not isinstance(epochs, (int, np.integer)) or epochs < 1:
        raise ValueError("OliO pretrain_epochs must be a positive integer")

    # The upstream loader provides L+max_tau rows. Here every input is already
    # a full history, so reserve a short tail *within* it, never borrow a row.
    max_tau = max(1, min(8, length // 8))
    shared = name == "patchtst"
    backbone = model if shared else model.axes[0]
    head = _OliOHead(backbone.project.out_features, 1 if shared else channels).to(device)
    optimizer = torch.optim.Adam([*model.parameters(), *head.parameters()], lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs,
                                                          eta_min=min(1e-6, lr))
    rng = torch.Generator().manual_seed(int(seed))
    losses = []
    model.train()
    for _ in range(epochs):
        total, seen = 0., 0
        for ids in torch.randperm(n, generator=rng).split(batch_size):
            if len(ids) < 2:  # Each view has its own BatchNorm pass.
                continue
            tau = int(torch.randint(1, max_tau + 1, (), generator=rng))
            views = _olio_views(data[ids].to(device), tau, max_tau)
            optimizer.zero_grad(set_to_none=True)
            if shared:
                # Pool patches, fold channels into the batch for the shared head.
                h = model.encode(views).mean(2).flatten(0, 1).unsqueeze(1)
            else:
                tokens = backbone.project(views.transpose(1, 2)) + backbone.identity
                h = backbone.encoder(tokens)
            loss = head(*h.chunk(2, dim=0), tau)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite OliO pretraining loss")
            loss.backward()
            optimizer.step()
            total += loss.detach().item() * len(ids)
            seen += len(ids)
        losses.append(total / seen)
        schedule.step()
    return losses


# Optional integrations. Only execute trusted local copies of these projects.
# The commit IDs document the tested APIs. No network access or checkout edits.
_EXTERNAL_SOURCES = {
    "tvts": ("AONE-NLP/TVTS-main", "d480c6bcc1617894310d2eaafaaff5a00fd119dd",
             "models.TVTS", "Model", "layers"),
    "orangetree": ("Tang-Yiqi/OrangeTree", "e2c1cde7f97210e5c0d4ca6fc62493a73389231f",
                   "core.OrangeTree", "OrangeTree", "core"),
}


def _load_forecaster(name, source_dir):
    """Resolve the upstream absolute from-imports in a private module cache.

    Both checkouts use generic names like core and layers. A per-module import
    hook avoids changing sys.path, sys.modules or the process-wide import hook.
    Like importing any local Python code, this requires a trusted checkout.
    """
    import builtins
    from pathlib import Path
    from types import ModuleType

    repo, commit, entry, class_name, package = _EXTERNAL_SOURCES[name]
    if not source_dir:
        raise ValueError(f"{name} needs source_dir pointing to a trusted checkout of {repo} @ {commit}")
    root = Path(source_dir).expanduser().resolve()
    cache = {}

    def local_import(module, globals=None, locals=None, fromlist=(), level=0):
        if not level and fromlist and module.startswith(package + "."):
            return load(module)
        return builtins.__import__(module, globals, locals, fromlist, level)

    def load(module):
        if module not in cache:
            path = root.joinpath(*module.split(".")).with_suffix(".py")
            if not path.is_file():
                raise FileNotFoundError(f"Check source_dir for {repo} @ {commit}. Missing {path}")
            obj = cache[module] = ModuleType(module)
            obj.__file__ = str(path)
            obj.__package__ = module.rpartition(".")[0]
            obj.__builtins__ = dict(vars(builtins), __import__=local_import)
            exec(compile(path.read_bytes(), str(path), "exec"), vars(obj))
        return cache[module]

    return getattr(load(entry), class_name), root


class _ExternalForecast(nn.Module):
    """Use a local TVTS or OrangeTree model for one step, then mix the channels."""

    def __init__(self, name, shape, width, heads, layers, dropout, adapter_size, activation,
                 source_dir, source_config=None):
        super().__init__()
        from types import SimpleNamespace

        self.name = name
        length, channels = shape
        constructor, root = _load_forecaster(name, source_dir)
        if source_config is not None and not isinstance(source_config, Mapping):
            raise ValueError("source_config must be a mapping")
        options = dict(source_config or {})
        if name == "tvts":
            if length < 2:
                raise ValueError("TVTS requires at least two observed time steps")
            params = dict(M=min(128, length // 2 + 1), num_blocks=3, k_neighbors=1,
                          d_ff=2 * width, e_layers=1)
            unknown = options.keys() - params.keys()
            if unknown:
                raise ValueError(f"Unknown TVTS source_config keys {sorted(unknown)}")
            params.update(options)
            if any(type(v) is not int or v < 1 for v in params.values()):
                raise ValueError("TVTS source_config values must be positive integers")
            if params["k_neighbors"] > channels:
                raise ValueError("TVTS k_neighbors cannot exceed the selected channel count")
            config = SimpleNamespace(
                seq_len=length, enc_in=channels, pred_len=1, model_id="tvts", is_training=True,
                hidden_size=width, d_model=width, n_heads=heads, num_hidden_layers=layers,
                dropout=dropout, factor=1, output_attention=False,
                activation="relu" if activation == "relu" else "gelu", **params,
            )
            self.backbone = constructor(config)
        else:
            import yaml

            path = root / "config" / "model" / "OrangeTree.yaml"
            params = yaml.safe_load(path.read_text(encoding="utf-8"))
            if layers != 1:
                raise ValueError("OrangeTree derives depth from BranchNum and patch count")
            unknown = options.keys() - (params.keys() - {"name", "HiddenSize", "dropout"})
            if unknown:
                raise ValueError(f"Unknown or reserved OrangeTree source_config keys {sorted(unknown)}")
            params["SamplingNum"] = min(length, params["SamplingNum"])
            params.update(options, HiddenSize=width, dropout=dropout)
            if not params["TopK"] or params["BranchNum"] < 2 or params["DecoderBranchNum"] < 2:
                raise ValueError("OrangeTree requires TopK=True and branching factors >= 2")
            if not 1 <= params["PatchStride"] <= params["PatchLen"] <= length:
                raise ValueError("OrangeTree needs 1 <= PatchStride <= PatchLen <= history length")
            if params["SamplingNum"] < 1 or not 0 < params["KRate"] <= 1:
                raise ValueError("OrangeTree requires SamplingNum >= 1 and 0 < KRate <= 1")
            self.backbone = constructor(dict(model=params, dataset=dict(ChannelNum=channels),
                                             device=torch.device("cpu")))
        self.readout = _regression_head(channels, adapter_size, activation, dropout)

    def forward(self, x):
        if self.name == "orangetree":
            # These upstream device attributes are ordinary Python values.
            self.backbone.device = self.backbone.TSFModules.device = x.device
            out = self.backbone(x, 1)
        else:
            for block in self.backbone.blocks:
                if block.gft is not None and block.gft.device != x.device:
                    block.gft = block.igft = block.L = block.func_H = None
            out = self.backbone(x)
        if out.shape != (x.size(0), 1, x.size(2)):
            raise ValueError(f"Expected {self.name} output [batch, 1, channels], got {out.shape}")
        return self.readout(out[:, 0]).squeeze(-1)


# Third-party notices for the standalone file. OliO notice appears above.

# MIT License
#
# Copyright (c) 2026 Yangze Li
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# MIT License
#
# Copyright (c) 2026 CTLite contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# This license applies to CTLite software. Included datasets retain their own
# licenses and attribution requirements, listed in THIRD_PARTY_NOTICES.md.

# Adapted from Marshanski et al., Koopman Generative Operators (2026).
# https://github.com/azencot-group/KGO/tree/010abf780ff0d0d7df769a48ac0bb041ea74c69a/ProbTS/probts/model/nn/prob/KGO
# KoPE.py, KoFM.py, AUG.py, KGO.py, loss.py and PatchEmbedding.py.
# The original authors credit https://github.com/thuml/Sundial for the
# adaptive layer normalization in KoFM.
#
# MIT License
#
# Copyright (c) 2026 The Sequential Learning Group
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# CPformer by the sanzexstha/cpformer contributors
# https://github.com/sanzexstha/cpformer/tree/e722ea9560074f8418a7ee5ef6988a69004d404c
#
# The CPformer adapter in timeseries_config.py is derived from the upstream
# mcformer, mscale_enc, TS_Segment, MultiScaleDozerAttention, EncoderLayer
# and RevIN implementations. It uses PyTorch multi-head attention, a compact
# feed-forward network, adaptive patch lengths for short histories and a scalar
# regression readout. It omits the upstream experiment harness and plotting.
# The default mask settings follow scripts/ETTh1.sh.
#
#                                  Apache License
#                            Version 2.0, January 2004
#                         http://www.apache.org/licenses/
#
#    TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION
#
#    1. Definitions.
#
#       "License" shall mean the terms and conditions for use, reproduction,
#       and distribution as defined by Sections 1 through 9 of this document.
#
#       "Licensor" shall mean the copyright owner or entity authorized by
#       the copyright owner that is granting the License.
#
#       "Legal Entity" shall mean the union of the acting entity and all
#       other entities that control, are controlled by, or are under common
#       control with that entity. For the purposes of this definition,
#       "control" means (i) the power, direct or indirect, to cause the
#       direction or management of such entity, whether by contract or
#       otherwise, or (ii) ownership of fifty percent (50%) or more of the
#       outstanding shares, or (iii) beneficial ownership of such entity.
#
#       "You" (or "Your") shall mean an individual or Legal Entity
#       exercising permissions granted by this License.
#
#       "Source" form shall mean the preferred form for making modifications,
#       including but not limited to software source code, documentation
#       source, and configuration files.
#
#       "Object" form shall mean any form resulting from mechanical
#       transformation or translation of a Source form, including but
#       not limited to compiled object code, generated documentation,
#       and conversions to other media types.
#
#       "Work" shall mean the work of authorship, whether in Source or
#       Object form, made available under the License, as indicated by a
#       copyright notice that is included in or attached to the work
#       (an example is provided in the Appendix below).
#
#       "Derivative Works" shall mean any work, whether in Source or Object
#       form, that is based on (or derived from) the Work and for which the
#       editorial revisions, annotations, elaborations, or other modifications
#       represent, as a whole, an original work of authorship. For the purposes
#       of this License, Derivative Works shall not include works that remain
#       separable from, or merely link (or bind by name) to the interfaces of,
#       the Work and Derivative Works thereof.
#
#       "Contribution" shall mean any work of authorship, including
#       the original version of the Work and any modifications or additions
#       to that Work or Derivative Works thereof, that is intentionally
#       submitted to Licensor for inclusion in the Work by the copyright owner
#       or by an individual or Legal Entity authorized to submit on behalf of
#       the copyright owner. For the purposes of this definition, "submitted"
#       means any form of electronic, verbal, or written communication sent
#       to the Licensor or its representatives, including but not limited to
#       communication on electronic mailing lists, source code control systems,
#       and issue tracking systems that are managed by, or on behalf of, the
#       Licensor for the purpose of discussing and improving the Work, but
#       excluding communication that is conspicuously marked or otherwise
#       designated in writing by the copyright owner as "Not a Contribution."
#
#       "Contributor" shall mean Licensor and any individual or Legal Entity
#       on behalf of whom a Contribution has been received by Licensor and
#       subsequently incorporated within the Work.
#
#    2. Grant of Copyright License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       worldwide, non-exclusive, no-charge, royalty-free, irrevocable
#       copyright license to reproduce, prepare Derivative Works of,
#       publicly display, publicly perform, sublicense, and distribute the
#       Work and such Derivative Works in Source or Object form.
#
#    3. Grant of Patent License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       worldwide, non-exclusive, no-charge, royalty-free, irrevocable
#       (except as stated in this section) patent license to make, have made,
#       use, offer to sell, sell, import, and otherwise transfer the Work,
#       where such license applies only to those patent claims licensable
#       by such Contributor that are necessarily infringed by their
#       Contribution(s) alone or by combination of their Contribution(s)
#       with the Work to which such Contribution(s) was submitted. If You
#       institute patent litigation against any entity (including a
#       cross-claim or counterclaim in a lawsuit) alleging that the Work
#       or a Contribution incorporated within the Work constitutes direct
#       or contributory patent infringement, then any patent licenses
#       granted to You under this License for that Work shall terminate
#       as of the date such litigation is filed.
#
#    4. Redistribution. You may reproduce and distribute copies of the
#       Work or Derivative Works thereof in any medium, with or without
#       modifications, and in Source or Object form, provided that You
#       meet the following conditions:
#
#       (a) You must give any other recipients of the Work or
#           Derivative Works a copy of this License; and
#
#       (b) You must cause any modified files to carry prominent notices
#           stating that You changed the files; and
#
#       (c) You must retain, in the Source form of any Derivative Works
#           that You distribute, all copyright, patent, trademark, and
#           attribution notices from the Source form of the Work,
#           excluding those notices that do not pertain to any part of
#           the Derivative Works; and
#
#       (d) If the Work includes a "NOTICE" text file as part of its
#           distribution, then any Derivative Works that You distribute must
#           include a readable copy of the attribution notices contained
#           within such NOTICE file, excluding those notices that do not
#           pertain to any part of the Derivative Works, in at least one
#           of the following places: within a NOTICE text file distributed
#           as part of the Derivative Works; within the Source form or
#           documentation, if provided along with the Derivative Works; or,
#           within a display generated by the Derivative Works, if and
#           wherever such third-party notices normally appear. The contents
#           of the NOTICE file are for informational purposes only and
#           do not modify the License. You may add Your own attribution
#           notices within Derivative Works that You distribute, alongside
#           or as an addendum to the NOTICE text from the Work, provided
#           that such additional attribution notices cannot be construed
#           as modifying the License.
#
#       You may add Your own copyright statement to Your modifications and
#       may provide additional or different license terms and conditions
#       for use, reproduction, or distribution of Your modifications, or
#       for any such Derivative Works as a whole, provided Your use,
#       reproduction, and distribution of the Work otherwise complies with
#       the conditions stated in this License.
#
#    5. Submission of Contributions. Unless You explicitly state otherwise,
#       any Contribution intentionally submitted for inclusion in the Work
#       by You to the Licensor shall be under the terms and conditions of
#       this License, without any additional terms or conditions.
#       Notwithstanding the above, nothing herein shall supersede or modify
#       the terms of any separate license agreement you may have executed
#       with Licensor regarding such Contributions.
#
#    6. Trademarks. This License does not grant permission to use the trade
#       names, trademarks, service marks, or product names of the Licensor,
#       except as required for reasonable and customary use in describing the
#       origin of the Work and reproducing the content of the NOTICE file.
#
#    7. Disclaimer of Warranty. Unless required by applicable law or
#       agreed to in writing, Licensor provides the Work (and each
#       Contributor provides its Contributions) on an "AS IS" BASIS,
#       WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
#       implied, including, without limitation, any warranties or conditions
#       of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
#       PARTICULAR PURPOSE. You are solely responsible for determining the
#       appropriateness of using or redistributing the Work and assume any
#       risks associated with Your exercise of permissions under this License.
#
#    8. Limitation of Liability. In no event and under no legal theory,
#       whether in tort (including negligence), contract, or otherwise,
#       unless required by applicable law (such as deliberate and grossly
#       negligent acts) or agreed to in writing, shall any Contributor be
#       liable to You for damages, including any direct, indirect, special,
#       incidental, or consequential damages of any character arising as a
#       result of this License or out of the use or inability to use the
#       Work (including but not limited to damages for loss of goodwill,
#       work stoppage, computer failure or malfunction, or any and all
#       other commercial damages or losses), even if such Contributor
#       has been advised of the possibility of such damages.
#
#    9. Accepting Warranty or Additional Liability. While redistributing
#       the Work or Derivative Works thereof, You may choose to offer,
#       and charge a fee for, acceptance of support, warranty, indemnity,
#       or other liability obligations and/or rights consistent with this
#       License. However, in accepting such obligations, You may act only
#       on Your own behalf and on Your sole responsibility, not on behalf
#       of any other Contributor, and only if You agree to indemnify,
#       defend, and hold each Contributor harmless for any liability
#       incurred by, or claims asserted against, such Contributor by reason
#       of your accepting any such warranty or additional liability.
#
#    END OF TERMS AND CONDITIONS
#
#    APPENDIX: How to apply the Apache License to your work.
#
#       To apply the Apache License to your work, attach the following
#       boilerplate notice, with the fields enclosed by brackets "[]"
#       replaced with your own identifying information. (Don't include
#       the brackets!)  The text should be enclosed in the appropriate
#       comment syntax for the file format. We also recommend that a
#       file or class name and description of purpose be included on the
#       same "printed page" as the copyright notice for easier
#       identification within third-party archives.
#
#    Copyright [yyyy] [name of copyright owner]
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
