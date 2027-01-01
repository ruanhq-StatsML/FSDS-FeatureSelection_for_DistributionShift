"""Checks and contrasts on the two matched sets of held-out RF predictions."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .audit import comparison
from .time_groups import group_shap, enumerate_one
from .forest import STARTS
from .model import KEY


def verify_times(output):
    root = Path(output)
    frames = {}
    for view in STARTS:
        path = root / ("rf_" + view)
        # Only load the estimator created by this run or another trusted source.
        model = joblib.load(path / "forest.joblib")["model"]
        ref = np.load(path / "background.npz")
        local = np.load(path / "local.npz")
        rows = pd.read_parquet(path / "predictions.parquet")
        if view == "early":
            ref_keys = ref["keys"]
        else:
            np.testing.assert_array_equal(ref_keys, ref["keys"])
        np.testing.assert_array_equal(local["stock_id"], rows.stock_id)
        np.testing.assert_array_equal(local["time_id"], rows.time_id)
        assert set(rows.time_id).isdisjoint(ref["keys"][:, 1])
        x, bg = local["x_test"], ref["x"]
        base, phi = group_shap(model, x, bg)
        ix = [0, len(x) // 2, len(x) - 1]
        brute = np.stack([enumerate_one(model, x[i], bg) for i in ix])
        np.testing.assert_allclose(brute, phi[ix], rtol=1e-7, atol=1e-7)
        predicted = rows.prediction_bp.to_numpy()
        np.testing.assert_allclose(base + phi.sum(1), predicted, rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(
            rows.base_bp + local["phi"].sum((1, 2)), predicted, rtol=1e-6, atol=1e-6
        )
        local_out = rows[KEY].copy()
        local_out["base_bp"] = base
        for j, s in enumerate(local["starts"]):
            local_out[f"start_{s}"] = phi[:, j]
        local_out.to_parquet(path / "time_group_local.parquet", index=False)
        table = pd.read_csv(path / "time.csv")
        table["group_bp"] = np.abs(phi).mean(axis=0)
        table.to_csv(path / "time_comparison.csv", index=False)
        print("SCORE8|" + view + "|" + table.to_json(orient="records"), flush=True)
        print(
            "ORACLE8|" + view + "|",
            float(np.max(np.abs(phi[ix] - brute))),
            "base",
            base,
            flush=True,
        )
        frames[view] = rows
    a, b = frames["early"], frames["late"]
    pd.testing.assert_frame_equal(a[KEY + ["target"]], b[KEY + ["target"]])
    contrast = comparison(
        a.target.to_numpy() * 1e4,
        a.prediction_bp.to_numpy(),
        b.prediction_bp.to_numpy(),
        a.time_id.to_numpy(),
    )
    (root / "rf_contrast.json").write_text(json.dumps(contrast, indent=2))
    print("RFDELTA8|" + json.dumps(contrast))
    return contrast
