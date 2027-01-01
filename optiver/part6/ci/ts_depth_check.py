"""Small reproducible depth ablation on disjoint frozen Optiver time groups."""
import csv
import json
import sys

import numpy as np
import torch
from timeseries_config import TS_MODEL_REGISTRY, train

SEED = 20270101


def main(name):
    torch.set_num_threads(3)
    with np.load("late_panel.npz", allow_pickle=False) as pack:
        x, y = pack["x"], pack["y"]
        t, split, stock = pack["time_id"], pack["split"], pack["stock_id"]
    rng = np.random.default_rng(SEED)
    masks = []
    for role, count in [("fit", 384), ("validation", 96), ("test", 192)]:
        ids = rng.choice(np.unique(t[split == role]), size=count, replace=False)
        mask = np.isin(t, ids)
        assert np.all(split[mask] == role) and len(np.unique(stock[mask])) == 14
        masks.append(mask)
    a, b, c = masks
    assert np.max(np.sum(masks, axis=0)) == 1 and x.shape[1:] == (10, 21)
    med = np.nanmedian(x[a], axis=0)
    assert np.isfinite(med).all()
    x = np.where(np.isnan(x), med[None], x)
    cfg = dict(epochs=3, seed=SEED, width=32, heads=4, batch_size=128, dropout=.1,
               loss="rmspe", adapter_size=16, activation="gelu", val=(x[b],y[b]))
    adapter = TS_MODEL_REGISTRY[name]
    print("SHAPE", name, x[a].shape, x[b].shape, x[c].shape, flush=True)
    # The search never receives the test arrays. Select before evaluating both policies.
    tuned = train(adapter, x[a], y[a], n_layers="logspace", **cfg)
    fixed = tuned if tuned["n_layers"]==2 else train(adapter, x[a], y[a], n_layers=2, **cfg)
    trials = tuned["search_results"]
    assert [v["n_layers"] for v in trials] == [1,2,4,8]
    two = next(v for v in trials if v["n_layers"]==2)
    np.testing.assert_allclose(two["val_score"],fixed["val_score"],rtol=1.e-5)
    assert tuned["val_score"] == min(r["val_score"] for r in trials)
    rows = []
    for trial in trials:
        row = dict(model=name, n_train=int(a.sum()), n_val=int(b.sum()), n_test=int(c.sum()),
                   **trial, selected=trial["n_layers"]==tuned["n_layers"], test_rmspe=None)
        if row["selected"] or trial["n_layers"]==2:
            chosen = tuned if row["selected"] else fixed
            p = adapter["predict"](chosen, x[c])
            assert p.shape == y[c].shape and np.isfinite(p).all() and (p>0).all()
            row["test_rmspe"] = float(np.sqrt(np.mean((p/y[c]-1)**2)))
        rows.append(row)
        print("TRIAL|"+json.dumps(row),flush=True)
    with open(name+".csv", "w", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main(sys.argv[1])
