"""Same fitted models, three donor pools, joint pressure shuffle, and held-out refits."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from .model import KEY, SEED, design, rmspe

PRESSURE = ["pressure", "signed_pressure", "peak_pressure", "high_pressure_rate"]


def permutation_indices(frame, scheme, nrep=12):
    # Reuse the same donor index for all variables in a repeat, and for both halves.
    groups = {"within_stock": "stock_id", "within_time": "time_id", "global": None}
    key = groups[scheme]
    rng = np.random.default_rng(SEED)
    if key:
        blocks = [
            np.flatnonzero(frame[key].to_numpy() == v)
            for v in np.sort(frame[key].unique())
        ]
    else:
        blocks = [np.arange(len(frame))]
    for _ in range(nrep):
        idx = np.arange(len(frame))
        for g in blocks:
            idx[g] = rng.permutation(g)
        yield idx


def comparison(y, ref, alt, groups, n=3000):
    """Paired test-set cluster bootstrap. Positive = higher error in alt."""
    ids, ii = np.unique(groups, return_inverse=True)
    totals = np.stack(
        [
            np.bincount(ii),
            np.bincount(ii, (ref / y - 1) ** 2),
            np.bincount(ii, (alt / y - 1) ** 2),
        ],
        axis=1,
    )
    rng = np.random.default_rng(SEED + 1)
    s = totals[rng.integers(len(ids), size=(n, len(ids)))].sum(axis=1)
    draws = np.sqrt(s[:, 2] / s[:, 0]) - np.sqrt(s[:, 1] / s[:, 0])
    return dict(
        n=len(y),
        groups=len(ids),
        ref=rmspe(y, ref),
        alt=rmspe(y, alt),
        delta=rmspe(y, alt) - rmspe(y, ref),
        lo=float(np.quantile(draws, 0.025)),
        hi=float(np.quantile(draws, 0.975)),
    )


def audit(data, results, nrep=12):
    root = Path(results)
    records = []
    estimates = {}
    frames = {}
    for name in ("early", "late"):
        d = pd.read_parquet(Path(data) / (name + ".parquet")).reset_index(drop=True)
        X = design(d, name)
        a, b, c = [
            np.flatnonzero(d.split.eq(k).to_numpy())
            for k in ("fit", "validation", "test")
        ]
        rows = d.iloc[c].reset_index(drop=True)
        y = d.target.to_numpy(dtype=float) * 1e4
        pred = pd.read_parquet(root / name / "predictions.parquet").reset_index(
            drop=True
        )
        pd.testing.assert_frame_equal(rows[KEY + ["target"]], pred[KEY + ["target"]])
        frames[name] = pred
        bst = xgb.Booster(params={"nthread": 4})
        bst.load_model(root / name / "model.ubj")
        bst.set_param({"nthread": 4})
        stop = int(bst.attr("best_iteration")) + 1
        xx = X.iloc[c].to_numpy(dtype=np.float32, copy=True)

        def predict(x):
            return bst.inplace_predict(
                x, iteration_range=(0, stop), validate_features=False
            )

        p = predict(xx)
        np.testing.assert_allclose(p, pred.prediction.to_numpy() * 1e4, rtol=1e-5)
        base = rmspe(y[c], p)
        feats = {f: [j] for j, f in enumerate(X.columns)}
        feats["pressure_block"] = [X.columns.get_loc(k) for k in PRESSURE]
        for scheme in ["within_stock", "global", "within_time"]:
            draws = list(permutation_indices(rows, scheme, nrep))
            for f, cols in feats.items():
                z = []
                src = xx[:, cols].copy()
                for idx in draws:
                    xx[:, cols] = src[idx]
                    z.append(rmspe(y[c], predict(xx)) - base)
                xx[:, cols] = src
                records.append(
                    dict(
                        view=name,
                        scheme=scheme,
                        feature=f,
                        vimp=np.mean(z),
                        sd=np.std(z, ddof=1),
                    )
                )
        # Same hyperparameters and development validation policy as the full model.
        sub = X.drop(columns=PRESSURE)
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
        w = (np.median(y[a]) / y) ** 2
        model.fit(
            sub.iloc[a],
            y[a],
            sample_weight=w[a],
            eval_set=[(sub.iloc[b], y[b])],
            sample_weight_eval_set=[w[b]],
            verbose=False,
        )
        q = model.predict(sub.iloc[c])
        model.save_model(root / f"{name}_without_pressure.ubj")
        pred["without_pressure"] = q / 1e4
        estimates[name + "_drop_pressure"] = comparison(
            y[c], p, q, rows.time_id.to_numpy()
        )
    first, last = frames["early"], frames["late"]
    pd.testing.assert_frame_equal(first[KEY + ["target"]], last[KEY + ["target"]])
    estimates["late_minus_early"] = comparison(
        first.target.to_numpy(),
        first.prediction.to_numpy(),
        last.prediction.to_numpy(),
        last.time_id.to_numpy(),
    )
    combined = first[KEY + ["target"]].copy()
    for k, frame in frames.items():
        combined[k] = frame.prediction
        combined[k + "_without_pressure"] = frame.without_pressure
    combined.to_csv(root / "paired_predictions.csv", index=False)
    stats = pd.DataFrame(records)
    for view in ("early", "late"):
        orig = pd.read_csv(root / view / "importance.csv").set_index("feature")
        replica = stats.query("view==@view and scheme=='within_stock'").set_index(
            "feature"
        )
        if nrep == 12:
            np.testing.assert_allclose(
                replica.loc[orig.index, "vimp"], orig.vimp, atol=1e-6
            )
    stats.to_csv(root / "vimp_donors.csv", index=False)
    (root / "paired_metrics.json").write_text(json.dumps(estimates, indent=2))
    print("PAIRED7|" + json.dumps(estimates))
    for row in stats.to_csv(index=False, float_format="%.9g").splitlines():
        print("DONOR7|" + row)
    return stats, estimates
