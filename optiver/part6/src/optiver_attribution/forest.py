"""Random forest on clock-time panels. All arrays follow (key, time, channel)."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from .dataset import T, aggregate, digest
from .model import KEY, SEED, metrics

EMPTY_ZERO = [
    "active_share",
    "volume",
    "orders",
    "trade_rv",
    "mid_rv",
    "abs_path",
    "net_move",
    "max_move",
]
PRESSURE = ["pressure", "signed_pressure", "peak_pressure", "high_pressure_rate"]
STARTS = {"early": 0, "late": 300}


def build_panel(folder, keys, view):
    """Use each 600-second row at most once. Suppress cross-half returns."""
    begin = STARTS[view]
    mf = pd.read_csv(Path(__file__).with_name("manifest.csv")).query("part == 6")
    parts = []
    for stock in mf.itertuples():
        file = Path(folder) / stock.file
        if digest(file) != stock.sha256:
            raise ValueError(f"Part 6 checksum mismatch for {stock.file}")
        x = pd.read_parquet(file, filters=[("window_seconds", "=", 600)])
        if len(x) != stock.window_600 or x.duplicated(KEY + [T]).any():
            raise ValueError("Expected unique trade seconds in the 600s prefix")
        bars = []
        for k in range(10):
            start = begin + 30 * k
            # aggregate uses strict inequalities. Keep t=30, 60, ... within the view.
            bar = aggregate(x, start - int(k > 0), start + 30).drop(columns="end60_rv")
            features = bar.columns.drop(KEY).tolist()
            bars.append(bar.set_index(KEY).add_prefix(f"b{k:02d}__"))
        parts.append(pd.concat(bars, axis=1))
    wide = pd.concat(parts).reindex(pd.MultiIndex.from_frame(keys[KEY]))
    panel = wide.to_numpy(dtype=np.float32).reshape(len(keys), 10, len(features))
    if np.isnan(panel[:, :, features.index("active_share")]).all(axis=1).any():
        raise ValueError("A paired key is missing all ten bars")
    for name in EMPTY_ZERO:
        j = features.index(name)
        panel[:, :, j] = np.nan_to_num(panel[:, :, j], nan=0.0)
    return panel, features


def summarize(phi):
    """Local signed sums, followed by absolute value and averaging over keys."""
    return {
        "time": np.mean(np.abs(phi.sum(axis=2)), axis=0),
        "factor": np.mean(np.abs(phi.sum(axis=1)), axis=0),
        "cells": np.mean(np.abs(phi), axis=0),
    }


def explain_forest(model, x, steps=10):
    import shap

    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    pred = model.predict(x)
    base = float(np.asarray(explainer.expected_value).item())
    phi = np.asarray(explainer.shap_values(x)).reshape(len(x), steps, -1)
    np.testing.assert_allclose(base + phi.sum((1, 2)), pred, atol=1e-6, rtol=1e-6)
    return base, pred, phi


def run_forest(folder, data, output, view):
    import joblib

    root = Path(output) / ("rf_" + view)
    root.mkdir(exist_ok=True, parents=True)
    d = pd.read_parquet(Path(data) / (view + ".parquet")).reset_index(drop=True)
    if d.duplicated(KEY).any() or d.groupby("time_id").split.nunique().max() != 1:
        raise ValueError("Label keys or time split violated")
    fit = d.split.eq("fit").to_numpy()
    test = d.split.eq("test").to_numpy()
    x, features = build_panel(folder, d, view)
    print("PANEL", view, x.shape, flush=True)
    medians = np.nanmedian(x[fit], axis=0)
    if not np.isfinite(medians).all():
        raise ValueError("Need a training observation for every time and channel")
    x = np.where(np.isnan(x), medians[None, :, :], x).reshape(len(d), -1)
    y = d.target.to_numpy(float) * 1e4
    weights = (np.median(y[fit]) / y[fit]) ** 2
    model = RandomForestRegressor(
        n_estimators=96,
        max_depth=8,
        min_samples_leaf=14,
        max_features=0.5,
        max_samples=0.65,
        random_state=SEED,
        n_jobs=4,
    )
    model.fit(x[fit], y[fit], sample_weight=weights)
    print("FITTED", view, flush=True)
    joblib.dump(
        dict(model=model, medians=medians, features=features, view=view),
        root / "forest.joblib",
        compress=3,
    )
    base, pred, phi = explain_forest(model, x[test])
    report = summarize(phi)
    p = phi[:, :, [features.index(col) for col in PRESSURE]].sum(2)
    scores = {
        **metrics(y[test], pred),
        "base_bp": base,
        "features": features,
        "max_additivity_error": float(np.max(np.abs(base + phi.sum((1, 2)) - pred))),
        "pressure_group_bp": float(np.mean(np.abs(p.sum(1)))),
        "empty_bar_share": float(
            (
                x[test].reshape(len(pred), 10, -1)[:, :, features.index("active_share")]
                == 0
            ).mean()
        ),
    }
    print("RFSTATS|" + json.dumps(scores), flush=True)
    (root / "metrics.json").write_text(json.dumps(scores, indent=2))
    ticks = np.arange(10) * 30 + STARTS[view] - 600
    rows = d.loc[test, KEY + ["target"]].reset_index(drop=True)
    rows["prediction_bp"] = pred
    rows["base_bp"] = base
    rows.to_parquet(root / "predictions.parquet", index=False)
    np.savez_compressed(
        root / "local.npz",
        phi=phi,
        features=np.array(features),
        starts=ticks,
        x_test=x[test],
        stock_id=rows.stock_id.to_numpy(),
        time_id=rows.time_id.to_numpy(),
    )
    times = pd.DataFrame(
        dict(
            start=ticks,
            end=ticks + 30,
            tree_bp=report["time"],
            pressure_bp=np.abs(p).mean(0),
        )
    )
    factor = pd.DataFrame(dict(feature=features, tree_bp=report["factor"])).sort_values(
        "tree_bp", ascending=False
    )
    cells = pd.DataFrame(report["cells"], columns=features).assign(start=ticks)
    for name, df in [("time", times), ("factor", factor), ("cells", cells)]:
        df.to_csv(root / (name + ".csv"), index=False)
        print("RFTAB|" + name + "|" + df.to_json(orient="records"), flush=True)
    rng = np.random.default_rng(SEED + 62)
    background = rng.choice(np.flatnonzero(fit), size=8, replace=False)
    np.savez_compressed(
        root / "background.npz", x=x[background], keys=d.loc[background, KEY].to_numpy()
    )
    k = int(np.argmax(np.abs(p.sum(1))))
    print(
        "RFLOCAL|"
        + json.dumps(
            dict(
                index=k,
                stock=int(rows.stock_id[k]),
                time=int(rows.time_id[k]),
                target=float(y[test][k]),
                prediction=float(pred[k]),
                base=base,
                pressure=float(p[k].sum()),
                bars=phi[k].sum(axis=1).tolist(),
                factors=dict(zip(features, phi[k].sum(axis=0).tolist())),
            )
        ),
        flush=True,
    )
    return scores
