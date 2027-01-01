"""Paired smoke tests and Optiver benchmarks for the one-file registry."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from timeseries_config import TS_MODEL_REGISTRY, train
from optiver_attribution.forest import build_panel
from optiver_attribution.model import KEY, rmspe, SEED
from optiver_attribution.registry_vimp import rank_model


def smoke():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(72, 10, 4)).astype("float32")
    x[5, 3, 1] = np.nan
    y = np.exp(.1 * x[:, -1, 0])
    for name, adapter in TS_MODEL_REGISTRY.items():
        opts = dict(epochs=1, ntree=6, width=8, heads=2)
        if name in ("naive","seasonal_naive"):
            opts.update(target_channel=0, period=3)
        state, p = train(adapter, x[:50], y[:50], x[60:], val=(x[50:60], y[50:60]), **opts)
        np.testing.assert_allclose(state["mean"], np.nanmean(x[:50].astype(float), (0, 1)))
        assert p.shape == (12,) and np.isfinite(p).all()
        np.testing.assert_allclose(p, adapter["predict"](state, x[60:]))
        state2 = train(name, x[:50], y[:50], val=(x[50:60], y[50:60]), **opts)
        np.testing.assert_allclose(p, adapter["predict"](state2, x[60:]), atol=1e-6)
        try:
            adapter["predict"](state, x[60:, :-1])
        except ValueError:
            pass
        else:
            raise AssertionError("Mismatched lengths must fail")
        print("SMOKE", name, flush=True)
    _, tab = rank_model(TS_MODEL_REGISTRY["gru"], x[:60], y[:60], x[60:], y[60:],
                        list("abcd"), flatten=False, repeats=2)
    assert (tab.kind=="factor").sum()==4
    print("VIMP_ADAPTER_OK", flush=True)


def benchmark(view):
    d = pd.read_parquet(Path("data")/(view+".parquet")).reset_index(drop=True)
    x, names = build_panel("input", d, view)
    a, b, c = [d.split.eq(s).to_numpy() for s in ("fit","validation","test")]
    assert d.groupby("time_id").split.nunique().max()==1 and not d.duplicated(KEY).any()
    x = np.where(np.isnan(x),np.nanmedian(x[a],axis=0)[None,:,:],x)
    y = d.target.to_numpy(float)*1e4
    root = Path("results")/("rf_"+view)
    ref = pd.read_parquet(root/"predictions.parquet")
    pd.testing.assert_frame_equal(d.loc[c,KEY+["target"]].reset_index(drop=True),
                                  ref[KEY+["target"]], check_exact=True)
    with np.load(root/"local.npz") as z:
        np.testing.assert_array_equal(x[c].reshape(c.sum(),-1), z["x_test"])
    scores=[]
    for name in ("ts_ridge", "dlinear", "tcn", "patchtst"):
        state, p = train(TS_MODEL_REGISTRY[name], x[a], y[a], x[c], val=(x[b],y[b]),
                         epochs=5, batch_size=256, seed=SEED, loss="rmspe")
        assert p.shape==(c.sum(),) and np.isfinite(p).all()
        if name != "ts_ridge":
            assert p.min()>0
        scores.append(dict(view=view, name=name, n=len(p), best_epoch=state.get("best_epoch", 0),
                           rmspe=rmspe(y[c],p), mae_bp=float(np.abs(p-y[c]).mean())))
        print("TSRESULT",scores[-1],flush=True)
    pd.DataFrame(scores).to_csv("results/ts_"+view+".csv",index=False)


if __name__=="__main__":
    torch.set_num_threads(3)
    smoke()
    benchmark(os.environ["VIEW"])
