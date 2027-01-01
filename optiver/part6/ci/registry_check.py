"""Rebuild the paired RF design and evaluate a second sklearn configuration."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from optiver_attribution.forest import build_panel
from optiver_attribution.registry_vimp import rank_model
from optiver_attribution.model import KEY


def fit(x, y, seed=None):
    rf = RandomForestRegressor(n_estimators=150, max_features=70,
                               min_samples_leaf=97, random_state=seed, n_jobs=4)
    rf.fit(x, y)
    rf.n_jobs = 1
    return rf


def replay(view):
    out = Path("results")
    check = out / ("rf_" + view)
    d = pd.read_parquet(Path("data") / (view + ".parquet")).reset_index(drop=True)
    a, b = d.split.eq("fit").to_numpy(), d.split.eq("test").to_numpy()
    assert set(d.time_id[a]).isdisjoint(d.time_id[b])
    assert a.sum() == 37479 and b.sum() == 10712
    panel, names = build_panel("input", d, view)
    med = np.nanmedian(panel[a], axis=0)
    panel = np.where(np.isnan(panel), med[None, :, :], panel)
    assert np.isfinite(panel).all()
    ref = pd.read_parquet(check / "predictions.parquet")
    pd.testing.assert_frame_equal(d.loc[b, KEY+["target"]].reset_index(drop=True),
                                  ref[KEY+["target"]], check_exact=True)
    with np.load(check / "local.npz") as f:
        assert names == f["features"].tolist()
        np.testing.assert_array_equal(panel[b].reshape(b.sum(), -1), f["x_test"])
    y = d.target.to_numpy(float)*1e4
    print("PANELMATCH", view, panel.shape, flush=True)
    adapter = dict(name="rf_regressor", fit=fit, predict=lambda obj, x: obj.predict(x))
    fitted, tab = rank_model(adapter, panel[a], y[a], panel[b], y[b], names, workers=4)
    assert fitted.n_features_in_ == 210 and len(tab) == 32
    tab.insert(0,"view",view)
    tab.to_csv(out/("registry_" + view + ".csv"),index=False)
    for line in tab.to_csv(index=False,float_format="%.12g").splitlines():
        print("REGIMP|" + line)


if __name__ == "__main__":
    replay(os.environ["VIEW"])
