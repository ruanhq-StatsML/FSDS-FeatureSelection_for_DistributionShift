"""Same-bar attention, followed by single-stock temporal and factor encoders.
Rows of X[N,T,F] must share bar boundaries. Use NaN labels for peers without a
supervised target. Predictions are returned in original (stock_id,time_id) order.
"""
from copy import deepcopy
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
from torch import nn


@dataclass(frozen=True)
class Panel:
    x: np.ndarray               # [time_id, bar, stock, factor]
    present: np.ndarray         # [time_id, stock]
    active: np.ndarray          # [time_id, bar, stock]
    times: np.ndarray
    stocks: np.ndarray
    row_time: np.ndarray
    row_stock: np.ndarray

    def restore(self, values):
        if values.shape[:2] != self.present.shape:
            raise ValueError("Expected time and stock axes first")
        return values[self.row_time, self.row_stock]

    def targets(self, y):
        y = np.asarray(y, float)
        n = len(self.row_time)
        if y.shape not in ((n,), (n, 1)) or np.isinf(y).any():
            raise ValueError("One target per original row, or NaN for peer-only rows")
        out = np.full(self.present.shape, np.nan)
        out[self.row_time, self.row_stock] = y.reshape(-1)
        return out


def pack_panel(X, keys, *, stocks=None, active=None):
    """Place every history by identifiers. Pass the same stock order on all splits."""
    x = np.asarray(X, np.float32)
    if x.ndim != 3 or min(x.shape) < 1 or len(keys) != len(x) or np.isinf(x).any():
        raise ValueError("Expected nonempty [N,T,F] matching the key rows")
    pair = keys[["time_id", "stock_id"]]
    if pair.isna().any().any() or pair.duplicated().any():
        raise ValueError("Missing or duplicate (time_id, stock_id)")
    t = pd.Index(np.sort(pair.time_id.unique()))
    s = pd.Index(np.sort(pair.stock_id.unique()) if stocks is None else stocks)
    if s.hasnans or not s.is_unique:
        raise ValueError("Stock universe must be unique and complete")
    i, j = t.get_indexer(pair.time_id), s.get_indexer(pair.stock_id)
    if (j < 0).any():
        raise ValueError("Unknown stock_id outside the specified universe")
    n, steps, features = x.shape
    if active is None:
        active = np.isfinite(x).any(-1)
    active = np.asarray(active)
    if active.dtype.kind != "b" or active.shape != (n, steps):
        raise ValueError("active must be boolean [N,T]")
    if (active & ~np.isfinite(x).any(-1)).any():
        raise ValueError("An active bar must have at least one observed feature")
    grid = np.full((len(t), steps, len(s), features), np.nan, np.float32)
    valid = np.zeros(grid.shape[:3], bool)
    present = np.zeros((len(t), len(s)), bool)
    grid[i, :, j, :] = x
    valid[i, :, j] = active
    present[i, j] = True
    return Panel(grid, present, valid, t.to_numpy(), s.to_numpy(), i, j)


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


class AlignedAttention(nn.Module):
    """One prediction per stock at the close of the observed window.

    True mixes active stocks (including self), False is a matched self-only
    control, and None bypasses the adapter. No stock IDs enter as features.
    """
    def __init__(self, steps, features, *, width=32, heads=4, layers=1, dropout=.1,
                 cross_stock=True):
        super().__init__()
        if cross_stock is not None and type(cross_stock) is not bool:
            raise ValueError("cross_stock must be True, False or None")
        if min(steps, features, width, heads, layers) < 1 or width % heads:
            raise ValueError("Positive sizes and width divisible by heads required")
        self.cross_stock = cross_stock
        self.axes = nn.ModuleList(
            _Axis(steps, features, width, heads, layers, dropout, inv)
            for inv in (False, True))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * width, 1))
        if cross_stock is not None:
            self.embed = nn.Linear(features, width)
            self.attn = nn.MultiheadAttention(width, heads, dropout=0., batch_first=True)
            self.delta = nn.Sequential(nn.Linear(width, features), nn.Dropout(dropout))

    def cross_section(self, x, active):
        if x.ndim != 4 or active.shape != x.shape[:3] or active.dtype != torch.bool:
            raise ValueError("Expected X [G,T,S,F] and active bool [G,T,S]")
        if self.cross_stock is None:
            return x
        g, t, s, f = x.shape
        valid = active.reshape(g * t, s)
        # One batch per (time_id, bar) with S stock tokens. Never mix rows or bars.
        h = self.embed(x.reshape(g * t, s, f).masked_fill(~valid[..., None], 0.))
        if self.cross_stock:
            # Completely empty bars use a dummy context, discarded below.
            mask = ~valid & valid.any(dim=1, keepdim=True)
            z = self.attn(h, h, h, key_padding_mask=mask, need_weights=False)[0]
        else:
            one = h.reshape(g * t * s, 1, -1)
            z = self.attn(one, one, one, need_weights=False)[0].reshape_as(h)
        delta = self.delta(z).masked_fill(~valid[..., None], 0.)
        return x + delta.reshape(g, t, s, f)

    def forward(self, x, active):
        g, t, s, f = x.shape
        mixed = self.cross_section(x, active)
        histories = mixed.transpose(1, 2).reshape(g * s, t, f)
        hidden = torch.cat([axis(histories) for axis in self.axes], dim=1)
        return self.head(hidden).reshape(g, s)


def _inputs(panel, state):
    if (not np.array_equal(state["stocks"], panel.stocks) or
            panel.x.shape[1:] != state["shape"]):
        raise ValueError("Stock order, bars and channels must match training")
    filled = np.where(np.isnan(panel.x), state["median"][None, :, None], panel.x)
    x = ((filled - state["mean"]) / state["scale"]).astype(np.float32)
    x *= panel.present[:, None, :, None]
    return torch.from_numpy(x), torch.from_numpy(panel.active)


def _predict_grid(state, inputs):
    model, device = state["model"], state["device"]
    model.eval()
    x, active = inputs
    with torch.inference_mode():
        parts = [model(u.to(device), m.to(device)).cpu().numpy() for u, m in
                 zip(x.split(state["batch_size"]), active.split(state["batch_size"]))]
    pred = np.concatenate(parts).astype(float) * state["y_scale"] + state["y_mean"]
    if state["loss"] == "rmspe":
        pred = np.exp(pred)
    if not np.isfinite(pred).all():
        raise FloatingPointError("Non-finite predictions")
    return pred


def predict(state, panel):
    return panel.restore(_predict_grid(state, _inputs(panel, state)))


def _labels(panel, y, loss):
    target = panel.targets(y)
    mask = np.isfinite(target)
    if not mask.any() or (loss == "rmspe" and (target[mask] <= 0).any()):
        raise ValueError("Need labeled rows and strictly positive values for RMSPE")
    return target, mask


def _separate(left, right):
    if np.intersect1d(left.times, right.times).size:
        raise ValueError("A time_id cannot occur in multiple splits")


def fit(panel, y, seed=20270101, *, val=None, epochs=5, batch_size=18, width=32,
        heads=4, layers=1, n_layers=None, dropout=.1, cross_stock=True, lr=.002,
        loss="rmspe", device="cpu"):
    """Batch size counts time IDs. NaN labels contribute context only."""
    if loss not in ("rmspe", "mse") or min(batch_size, epochs, lr) <= 0:
        raise ValueError("Check loss, epochs, batch_size and lr")
    if n_layers is not None:
        layers = n_layers
    actual, keep = _labels(panel, y, loss)
    rows = panel.x.transpose(0, 2, 1, 3)[keep]
    med = np.nanmedian(rows, axis=0)
    if not np.isfinite(med).all():
        raise ValueError("Need training observations for every bar and channel")
    filled = np.where(np.isnan(rows), med[None], rows)
    std = filled.std((0, 1), dtype=float)
    z = np.log(actual[keep]) if loss == "rmspe" else actual[keep]
    state = dict(stocks=panel.stocks.copy(), shape=panel.x.shape[1:], median=med,
                 mean=filled.mean((0, 1), dtype=float), scale=np.where(std > 1e-8, std, 1.),
                 y_mean=z.mean(), y_scale=z.std() or 1., loss=loss,
                 batch_size=batch_size, device=device, seed=seed, cross_stock=cross_stock,
                 n_layers=layers, history=[])
    scaled = np.zeros_like(actual, dtype=np.float32)
    scaled[keep] = (z - state["y_mean"]) / state["y_scale"]
    target, mask = torch.from_numpy(scaled), torch.from_numpy(keep)
    x, active = _inputs(panel, state)
    groups = torch.where(mask.any(1))[0]
    if val is not None:
        valid, yv = val
        _separate(panel, valid)
        truth, score_mask = _labels(valid, yv, loss)
        val_inputs = _inputs(valid, state)
    with torch.random.fork_rng(devices=[] if str(device) == "cpu" else None):
        torch.manual_seed(int(seed))
        rng = torch.Generator().manual_seed(int(seed))
        model = AlignedAttention(x.shape[1], x.shape[-1], width=width, heads=heads,
                                 layers=layers, dropout=dropout, cross_stock=cross_stock).to(device)
        state["model"] = model
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        best = np.inf
        for epoch in range(1, epochs + 1):
            model.train()
            order = groups[torch.randperm(len(groups), generator=rng)]
            for ids in order.split(batch_size):
                opt.zero_grad(set_to_none=True)
                output = model(x[ids].to(device), active[ids].to(device))
                diff = (output - target[ids].to(device))[mask[ids].to(device)]
                if loss == "rmspe":
                    diff = torch.expm1(diff * float(state["y_scale"]))
                error = diff.square().mean()
                if not torch.isfinite(error):
                    raise FloatingPointError("Non-finite training loss")
                error.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
            if val is not None:
                pred = _predict_grid(state, val_inputs)[score_mask]
                obs = truth[score_mask]
                score = float(np.sqrt(np.mean((pred/obs-1)**2)) if loss == "rmspe"
                              else np.mean((pred-obs)**2))
                if not np.isfinite(score):
                    raise FloatingPointError("Non-finite validation loss")
                state["history"].append(score)
                if score < best:
                    best, weights = score, deepcopy(model.state_dict())
                    state.update(best_epoch=epoch, val_score=best)
        if val is not None:
            model.load_state_dict(weights)
        model.eval()
    return state


def train(panel, y, test=None, **options):
    """Fit and optionally evaluate on disjoint test times."""
    if test is not None:
        _separate(panel, test)
        if options.get("val") is not None:
            _separate(options["val"][0], test)
    state = fit(panel, y, **options)
    return state if test is None else (state, predict(state, test))


def register(registry):
    """Optional bridge to ModelRegistry. Leaves the original keys available."""
    return registry.register("ts_forecast", "aligned_attention", fit=fit, predict=predict)
