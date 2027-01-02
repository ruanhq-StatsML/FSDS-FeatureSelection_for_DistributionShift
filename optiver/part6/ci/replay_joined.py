"""Frozen Part 6 comparison. Run via optiver-joined-replay.yml.

The historical modeling checkout must precede the current python directory on
PYTHONPATH. Only the original 21 variables enter the model. No future columns,
labels, key fields, extra WAP RV channel, or missingness flags are features.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor

import timeseries_config as ts
from joined_bars import FEATURES, KEY as BAR_KEY
from optiver_attribution.forest import build_panel as old_panel
from optiver_attribution.model import KEY, SEED, rmspe

TS_SHA256 = "03e2dc9fe2b75687b3cf01874b6afb1dd3b4ca9d27b160e91dfc2c55c013f122"
STATES = ["depth", "spread", "imbalance", "mean_obi", "wap_bias", "depth_loss"]
MOVES = ["mid_rv", "max_move", "abs_path", "net_move"]
MODEL = "transformer_itransformer"
SPLITS = ("fit", "validation", "test")


def frozen(view, data=Path("data"), reference=Path("reference")):
    cols = KEY + ["target", "split"]
    d = pd.read_parquet(data / f"{view}.parquet", columns=cols).reset_index(drop=True)
    other = "early" if view == "late" else "late"
    alt = pd.read_parquet(data / f"{other}.parquet", columns=cols).reset_index(drop=True)
    pd.testing.assert_frame_equal(d, alt, check_exact=True)
    assignment = pd.read_csv(data / "time_split.csv").set_index("time_id", verify_integrity=True)
    assert len(assignment) == 3830 and d.stock_id.nunique() == 14
    assert not d.duplicated(KEY).any() and d.target.gt(0).all() and len(d) == 53547
    np.testing.assert_array_equal(d.split, d.time_id.map(assignment.split))
    ix = [d.split.eq(tag).to_numpy() for tag in SPLITS]
    assert [m.sum() for m in ix] == [37479, 5356, 10712]
    assert [d.time_id[m].nunique() for m in ix] == [2681, 383, 766]
    ref = pd.read_parquet(reference / "predictions.parquet")
    pd.testing.assert_frame_equal(d.loc[ix[2], KEY+["target"]].reset_index(drop=True),
                                  ref[KEY+["target"]].reset_index(drop=True), check_exact=True)
    return d, ix, ref


def joined(view, d, folder=Path("joined")):
    # Freeze even the ORDER of the paired rows. Never intersect again on activity.
    cols = BAR_KEY + FEATURES + ["has_trade", "has_book", "view"]
    bars = pd.read_parquet(folder / f"{view}.parquet", columns=cols)
    assert bars["view"].eq(view).all()
    idx = pd.MultiIndex.from_arrays([np.repeat(d.stock_id.to_numpy(), 10),
                                     np.repeat(d.time_id.to_numpy(), 10),
                                     np.tile(np.arange(10), len(d))], names=BAR_KEY)
    b = bars.set_index(BAR_KEY, verify_integrity=True).loc[idx]
    assert b.index.equals(idx) and b.has_trade.eq(b.active_share.gt(0)).all()
    quiet = (b.has_book & ~b.has_trade).to_numpy().reshape(-1, 10)
    absent = (~b.has_book & ~b.has_trade).to_numpy().reshape(-1, 10)
    x = b[FEATURES].to_numpy(np.float32).reshape(len(d), 10, len(FEATURES))
    assert np.isfinite(x[quiet][:, [FEATURES.index(k) for k in STATES + MOVES]]).all()
    return x, quiet, absent


def hide_book(full, quiet):
    # Same empty-bar rule as forest.EMPTY_ZERO. No trade features are modified.
    x = full.copy()
    for field in STATES + MOVES:
        x[..., FEATURES.index(field)][quiet] = np.nan if field in STATES else 0.
    np.testing.assert_array_equal(full[~quiet], x[~quiet])
    keep = [i for i, f in enumerate(FEATURES) if f not in STATES + MOVES]
    np.testing.assert_array_equal(x[quiet][:, keep], full[quiet][:, keep])
    return x


def fill(x, fit):
    med = np.nanmedian(x[fit], axis=0)
    assert np.isfinite(med).all()
    return np.where(np.isnan(x), med[None, :, :], x)


def models(x, y, ix, seed):
    a, b, c = ix
    arr = x.reshape(len(x), -1)
    for name, params in [
        ("registry_rf", dict(n_estimators=150, max_features=70, min_samples_leaf=97)),
        ("weighted_rf", dict(n_estimators=96, max_depth=8, min_samples_leaf=14,
                             max_features=.5, max_samples=.65)),
    ]:
        model = RandomForestRegressor(**params, random_state=seed, n_jobs=4)
        w = (np.median(y[a]) / y[a]) ** 2 if name == "weighted_rf" else None
        model.fit(arr[a], y[a], sample_weight=w)
        model.n_jobs = 1
        yield name, model.predict(arr[c]), 0
    state, pred = ts.train(ts.TS_MODEL_REGISTRY[MODEL], x[a], y[a], x[c],
                           val=(x[b], y[b]), epochs=5, batch_size=256,
                           seed=seed, loss="rmspe")
    yield MODEL, pred, state["best_epoch"]


def main(view, arm):
    torch.set_num_threads(3)
    assert hashlib.sha256(Path(ts.__file__).read_bytes()).hexdigest() == TS_SHA256
    d, ix, ref = frozen(view)
    fit, _, test = ix
    y = d.target.to_numpy(float) * 1e4
    out = d.loc[test, KEY + ["target"]].reset_index(drop=True)
    if arm == "old":
        raw, names = old_panel("input", d, view)
        assert names == FEATURES
        x = fill(raw, fit)
        with np.load("reference/local.npz") as saved:
            np.testing.assert_array_equal(x[test].reshape(test.sum(), -1), saved["x_test"])
    else:
        raw, quiet, absent = joined(view, d)
        out["silent_bars"] = quiet[test].sum(1)
        out["missing_bars"] = absent[test].sum(1)
        x = fill(hide_book(raw, quiet) if arm == "masked" else raw, fit)
        print("COVERAGE", view, arm, int(quiet[test].sum()), int(quiet[test].any(1).sum()),
              int(absent[test].sum()), flush=True)
    assert x.shape == (53547, 10, 21) and np.isfinite(x).all()
    print("VERIFIED", view, arm, x.shape, "fit / validation / test", [m.sum() for m in ix],
          "test time IDs", out.time_id.nunique(), flush=True)
    root = Path("predictions")
    root.mkdir(exist_ok=True)
    scores = []
    # Primary benchmark uses the exact published seed. Extra seeds only measure
    # the sensitivity of the paired, within-new-data ablation.
    for seed in ([SEED] if arm == "old" else [SEED, SEED + 1, SEED + 2]):
        for name, pred, epoch in models(x, y, ix, seed):
            assert pred.shape == (10712,) and np.isfinite(pred).all() and (pred > 0).all()
            if arm == "old" and name == "weighted_rf":
                np.testing.assert_allclose(pred, ref.prediction_bp, rtol=1e-9)
            out[f"{name}_{seed}"] = pred
            score = dict(view=view, arm=arm, model=name, seed=seed, epoch=int(epoch),
                         rmspe=rmspe(y[test], pred), mae_bp=float(np.abs(pred-y[test]).mean()))
            scores.append(score)
            print("SCORE|" + json.dumps(score), flush=True)
        out.to_parquet(root / f"{view}_{arm}.parquet", index=False)
        pd.DataFrame(scores).to_csv(root / f"{view}_{arm}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("view", choices=["early", "late"])
    parser.add_argument("arm", choices=["old", "full", "masked"])
    args = parser.parse_args()
    main(args.view, args.arm)
