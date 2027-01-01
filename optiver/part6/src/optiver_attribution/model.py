"""Time-grouped XGBoost, held-out permutation importance and exact TreeSHAP."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import xgboost as xgb

KEY = ["stock_id", "time_id"]
SEED = 20270101


def rmspe(y, p):
    y = np.asarray(y, float)
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("RMSPE requires strictly positive, finite targets")
    return float(np.sqrt(np.mean((np.asarray(p, float) / y - 1) ** 2)))


def metrics(y, p):
    return dict(
        rmspe=rmspe(y, p),
        mae_bp=float(np.mean(np.abs(y - p))),
        rmse_bp=float(np.sqrt(np.mean((y - p) ** 2))),
        n=int(len(y)),
    )


def design(d, view):
    if view not in ("early", "late", "posted", "clean200"):
        raise ValueError(view)
    if d.groupby("time_id").split.nunique().max() != 1:
        raise ValueError("time_id crossed a fold")
    if view != "posted" and d.duplicated(KEY).any():
        raise ValueError("repeated label key")
    X = d.drop(columns=KEY + ["target", "split", "seconds_in_bucket"], errors="ignore")
    if view == "posted":
        if len(X.columns) != 10 or not all(c.startswith("future_") for c in X):
            raise ValueError("posted diagnostic expects only ten in-prefix forward RVs")
    elif any(
        (
            "future" in c
            or c in ("rv_ratio", "window_seconds", "index")
            or c.startswith("Unnamed")
        )
        for c in X
    ):
        raise ValueError("unsafe input")
    return X.astype("float32")


def explain(model, X, y, stock, nrep=12, seed=SEED):
    """Permute across held-out times within each stock. Model output is in bp."""
    if nrep < 2:
        raise ValueError("need at least two repeats")
    rng = np.random.default_rng(seed)
    bst = model.get_booster()
    limit = model.best_iteration + 1
    a = X.to_numpy(dtype=np.float32, copy=True)

    def predict(arr):
        return bst.inplace_predict(
            arr, iteration_range=(0, limit), validate_features=False
        )

    p = predict(a)
    # Exact TreeSHAP on the selected trees, including a final baseline column.
    contrib = bst.predict(
        xgb.DMatrix(X), pred_contribs=True, iteration_range=(0, limit)
    )
    np.testing.assert_allclose(contrib.sum(axis=1), p, rtol=2e-4, atol=2e-4)
    base = rmspe(y, p)
    groups = [np.flatnonzero(stock == k) for k in np.unique(stock)]
    imp = np.zeros((X.shape[1], nrep))
    for b in range(nrep):
        idx = np.arange(len(y))
        for g in groups:
            idx[g] = rng.permutation(g)
        for j in range(X.shape[1]):
            old = a[:, j].copy()
            a[:, j] = old[idx]
            imp[j, b] = rmspe(y, predict(a)) - base
            a[:, j] = old
    stat = pd.DataFrame(
        dict(
            feature=X.columns,
            vimp=imp.mean(1),
            perm_sd=imp.std(1, ddof=1),
            abs_shap_bp=np.abs(contrib[:, :-1]).mean(0),
            signed_shap_bp=contrib[:, :-1].mean(0),
        )
    )
    for name in ("vimp", "abs_shap_bp"):
        stat[name + "_rank"] = (
            stat[name].rank(method="min", ascending=False).astype(int)
        )
    return stat, contrib


def train(data, output, view, nrep=12):
    root = Path(output) / view
    root.mkdir(exist_ok=True, parents=True)
    d = pd.read_parquet(Path(data) / (view + ".parquet")).reset_index(drop=True)
    X = design(d, view)
    y = d.target.to_numpy(dtype=float) * 1e4
    a, b, c = [
        np.flatnonzero(d.split.eq(k).to_numpy()) for k in ("fit", "validation", "test")
    ]
    assert len(a) + len(b) + len(c) == len(y) and min(len(a), len(b), len(c)) > 0
    assert (y > 0).all() and np.isfinite(y).all()
    w = (np.median(y[a]) / y) ** 2
    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        n_estimators=320,
        max_depth=5,
        learning_rate=0.055,
        subsample=0.9,
        colsample_bytree=0.9,
        max_bin=128,
        min_child_weight=18,
        reg_lambda=3,
        tree_method="hist",
        random_state=SEED,
        n_jobs=4,
        early_stopping_rounds=25,
    )
    model.fit(
        X.iloc[a],
        y[a],
        sample_weight=w[a],
        eval_set=[(X.iloc[b], y[b])],
        sample_weight_eval_set=[w[b]],
        verbose=False,
    )
    model.save_model(root / "model.ubj")
    p = model.predict(X.iloc[c])
    out = d.loc[c, KEY + ["target"]].copy()
    if view == "posted":
        out["seconds_in_bucket"] = d.loc[c, "seconds_in_bucket"]
    out["prediction"] = p / 1e4
    scores = dict(
        view=view,
        fit=len(a),
        val=len(b),
        test=metrics(y[c], p),
        n_trees=model.best_iteration + 1,
        val_rmspe=rmspe(y[b], model.predict(X.iloc[b])),
        n_features=X.shape[1],
    )
    if view == "posted":
        g = out.groupby(KEY)[["target", "prediction"]].mean()
        scores["mean_by_key"] = metrics(
            g.target.to_numpy() * 1e4, g.prediction.to_numpy() * 1e4
        )
    else:
        # Train-only RMSPE-optimal constant for each stock.
        tab = (
            pd.DataFrame(
                {
                    "sid": d.stock_id.iloc[a].to_numpy(),
                    "u": 1 / y[a],
                    "v": 1 / y[a] ** 2,
                }
            )
            .groupby("sid")
            .sum()
        )
        const = d.stock_id.iloc[c].map(tab.u / tab.v).to_numpy()
        scores["stock_constant"] = metrics(y[c], const)
        out["stock_constant"] = const / 1e4
    out.to_parquet(root / "predictions.parquet", index=False)
    stat, phi = explain(model, X.iloc[c], y[c], d.stock_id.to_numpy()[c], nrep=nrep)
    stat.to_csv(root / "importance.csv", index=False)
    pd.DataFrame(phi, columns=[*X.columns, "base_value"]).to_parquet(
        root / "treeshap_bp.parquet", index=False
    )
    (root / "metrics.json").write_text(json.dumps(scores, indent=2))
    print("METRIC7|" + json.dumps(scores), flush=True)
    for row in stat.to_csv(index=False, float_format="%.8g").splitlines():
        print("IMPORT7|" + row)
    return scores
