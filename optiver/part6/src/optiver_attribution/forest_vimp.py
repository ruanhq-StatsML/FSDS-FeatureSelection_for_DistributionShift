"""Held-out permutation VIMP for the paired temporal RF models.

Run with python -m optiver_attribution.forest_vimp results. Only use local
joblib files from a trusted forest run. Each block moves as one vector.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json

import joblib
import numpy as np
import pandas as pd

from .audit import permutation_indices
from .forest import PRESSURE
from .model import KEY, rmspe

SCHEMES = ("global", "within_stock", "within_time")


def blocks(features, steps):
    grid = np.arange(steps * len(features)).reshape(steps, len(features))
    for j, name in enumerate(features):
        yield "factor", name, grid[:, j]
    if set(PRESSURE).issubset(features):
        selected = [features.index(name) for name in PRESSURE]
        yield "group", "pressure_block", grid[:, selected].ravel()
    for i in range(steps):
        yield "time", f"bin_{i:02d}", grid[i]


def forest_vimp(root, repeats=12, workers=4):
    root = Path(root)
    if repeats < 2:
        raise ValueError("At least two repeats are required")
    records = []
    reference = None
    for view in ("early", "late"):
        path = root / ("rf_" + view)
        rows = pd.read_parquet(path / "predictions.parquet").reset_index(drop=True)
        if rows.duplicated(KEY).any():
            raise ValueError("Expected one prediction per stock and bucket")
        saved = joblib.load(path / "forest.joblib")
        model = saved["model"]
        model.n_jobs = 1
        with np.load(path / "local.npz") as z:
            x = np.ascontiguousarray(z["x_test"], dtype=np.float32)
            names = z["features"].tolist()
            ticks = z["starts"]
            for key in KEY:
                np.testing.assert_array_equal(z[key], rows[key].to_numpy())
        if names != saved["features"] or saved["view"] != view:
            raise ValueError("The model and test design do not match")
        if x.shape != (len(rows), len(names) * len(ticks)) or not np.isfinite(x).all():
            raise ValueError("Invalid panel")
        if reference is None:
            reference = rows[KEY + ["target"]]
            schedules = {s: list(permutation_indices(rows, s, repeats)) for s in SCHEMES}
            for scheme, col in zip(SCHEMES, (None, *KEY)):
                for idx in schedules[scheme]:
                    np.testing.assert_array_equal(np.sort(idx), np.arange(len(rows)))
                    if col:
                        np.testing.assert_array_equal(rows[col].to_numpy()[idx], rows[col])
        else:
            pd.testing.assert_frame_equal(reference, rows[KEY + ["target"]], check_exact=True)
        y = rows.target.to_numpy(float) * 1e4
        pred = model.predict(x)
        np.testing.assert_allclose(pred, rows.prediction_bp.to_numpy(), atol=1e-8, rtol=1e-9)
        baseline = rmspe(y, pred)
        np.testing.assert_allclose(baseline, json.loads((path / "metrics.json").read_text())["rmspe"])
        print("Verified", view, len(rows), baseline, flush=True)
        mdi = model.feature_importances_
        groups = list(blocks(names, len(ticks)))

        def score(args):
            scheme, (kind, name, cols) = args
            work = x.copy()
            source = x[:, cols].copy()
            values = []
            for r, donor in enumerate(schedules[scheme]):
                work[:, cols] = source[donor]
                error = rmspe(y, model.predict(work))
                values.append(dict(view=view, scheme=scheme, kind=kind, feature=name,
                                   start_s=int(ticks[int(name[-2:])]) if kind=="time" else None,
                                   repeat=r, baseline=baseline, permuted=error,
                                   delta=error-baseline, mdi_share=float(mdi[cols].sum())))
            return values

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(score, [(s,g) for s in SCHEMES for g in groups]):
                records.extend(result)
    raw = pd.DataFrame(records)
    keys = ["view", "kind", "feature", "start_s"]
    tab = raw.groupby(keys, dropna=False, sort=False).agg(
        baseline=("baseline", "first"), mdi_share=("mdi_share", "first"))
    for s in SCHEMES:
        d = raw[raw.scheme == s].groupby(keys, dropna=False, sort=False).delta
        tab[s], tab[s+"_sd"] = d.mean(), d.std()
    tab = tab.reset_index()
    assert tab.notna().drop(columns="start_s").all().all()
    assert len(raw) == len(tab) * repeats * len(SCHEMES)
    for kind in ("time","factor"):
        np.testing.assert_allclose(tab[tab.kind==kind].groupby("view").mdi_share.sum(), 1.)
    tab = tab.sort_values(["view","kind","global"],ascending=[True,True,False])
    raw.to_csv(root / "rf_vimp_draws.csv", index=False)
    tab.to_csv(root / "rf_vimp.csv", index=False)
    for line in tab.to_csv(index=False, float_format="%.12g").splitlines():
        print("VIMPRF|" + line)
    return tab


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    forest_vimp(args.root, args.repeats, args.workers)
